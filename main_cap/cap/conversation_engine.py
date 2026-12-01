"""
Conversation Engine — Phase 2 integration, extended in Phase 3 with the
Evaluation Engine's ONE integration point
(docs/architecture/ResumeDiscussion_v2.md, Chapters 7, 9-14; Phase 3 RFC —
AI Evaluation Engine, Revision 2, APPROVED AND FROZEN, Sections 1 and 9).

Wires the Phase 1/1.5 planning subsystem (`Planner`) together with Phase
2's Question Realizer and ConversationMemory, and now Phase 3's Evaluation
Engine, into a complete Resume Discussion session:

    Candidate Profile -> Planner -> QuestionRealizer -> InterviewQuestion
        -> Candidate Answer -> EvaluationRequest -> Evaluator
        -> EvaluationResult -> Evaluation Ledger

one turn per QuestionSpecification, in the Planner's own deterministic
order — nothing here reorders, filters, or second-guesses what the Planner
produces, and nothing here lets an evaluation outcome influence which
specification comes next (that remains the Adaptive Controller's future
job, still out of scope — see below).

STRICT SEPARATION (per this phase's explicit instruction): this module is
the ONE place in the whole system permitted to import both Conversation
Engine types (`ConversationMemory`, `Planner`, `InterviewQuestion`) and
Evaluation Engine types (`Evaluator`, `EvaluationRequest`,
`EvaluationResult`, the registry). `conversation_memory.py`,
`question_realizer.py`, `discussion_policy.py`, `planner.py`, and
`topic_pool.py` import NONE of the Evaluation Engine modules — verified by
test_evaluation_engine.py's import-graph assertions — so none of them ever
become "aware" that evaluation exists.

Adaptive follow-ups (opt-in, `start_conversation(..., enable_adaptive_followups=True)`,
which the live app uses): on a weak-but-real answer the session asks one deeper probe on
the same topic (`question_realizer.realize_followup`) before moving on, throttled per
project and per session. This is the only place an `EvaluationResult` changes what
happens next. With it off, `planner.advance(..., UnitStatus.COVERED)` is unconditional.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import re
import threading
import time
import uuid as _uuid

import question_realizer
from conversation_memory import ConversationMemory
from evaluation_engine import EvaluationLedger, build_request, evaluate
from evaluation_result import EvaluationResult
from evaluator import Evaluator
from evaluator_registry import UnknownEvaluatorError, get_active_evaluator, get_evaluator, register_evaluator
from heuristic_evaluator import HeuristicEvaluator
from interview_question import InterviewQuestion
from live_store import LocalCache, get_store
from planner import ConversationState, Planner
from question_specification import UnitStatus
from concept_analysis import concept_coverage_percent
from strong_answer import build_improved_answer, coaching_note
from tech_consistency_flag import check_tech_consistency
from topic_pool import ProfileLike

# Live conversations are kept in the live store (live_store.py: this
# process's memory, or Redis shared by every worker) as a small JSON record:
#
#     {"version", "profile", "evaluator": [name, version], "adaptive_followups",
#      "turns": [{"answer", "evaluation", "tech_consistency", "followup"}],
#      "current_question", "ended"}
#
# The planner, memory and ledger are not stored: they are rebuilt by
# replaying the record (`_rebuild`). That is exact because planning is
# deterministic (no `random`, crc32 not `hash()`; checked across hash seeds).
# The one decision that depends on a score -- whether an answer triggered an
# adaptive follow-up -- is stored per turn ("followup") and replayed as stored,
# never recomputed. `_cache` keeps the rebuilt objects
# per process, reused while the stored record's version is unchanged, so a
# single-process server never replays.
_cache = LocalCache()

# Interview budget (session 14, UX milestone): a real technical interview
# doesn't exhaust a candidate's entire topic pool -- capping the number of
# QUESTIONS ASKED (not touching Planner/TopicPool's own priority ordering
# at all) is enough. `TopicPool.select_next` always returns the current
# highest-priority UNASKED unit; simply not calling `plan_next` again once
# this many turns have been recorded means only the top-N priority units
# are ever scheduled -- lower-priority units are silently never asked, with
# zero change to planning heuristics. Single constant, easy to retune.
RESUME_DISCUSSION_QUESTION_BUDGET = 10

# Adaptive follow-up probing. Opt-in via start_conversation(..., enable_adaptive_
# followups=True) — default OFF preserves the original non-adaptive flow and every
# existing test. Throttled at three levels so it never badgers the candidate:
#   - at most ONE probe per project (source_id) — a project is never re-probed,
#     which is what stops "it probed one project 3 times in a row";
#   - at most this many probes over the whole session;
#   - and only ever on a weak-but-REAL answer (non-answers score <= 0.1 via the
#     evaluator's substance gate, so they fall below the probe band automatically).
MAX_FOLLOWUPS_PER_PROJECT = 1
MAX_FOLLOWUPS_PER_SESSION = 2


def _answer_warrants_followup(result) -> bool:
    """A follow-up ("can you go a bit deeper on X?") is worth asking only for a
    WEAK-BUT-REAL answer — on-topic but shallow or incomplete. A strong answer
    (>= 0.60) needs no probe, and a non-substantive answer (deflection / gibberish
    / one-liner) is floored to <= 0.10 by the evaluator's substance gate and so
    falls below this band; in both cases the interview simply moves on."""
    return 0.15 < result.overall_score < 0.60

logger = logging.getLogger(__name__)

# ── Background LLM re-grade (CAP_FACT_CHECK=1). The live flow keeps the fast,
# deterministic evidence score (the interview needs it at once); each real
# answer is also queued for a slower re-grade with the local-LLM fact check +
# rubric grade (resume_evidence_evaluator + fact_checker, ~5 s on a laptop GPU)
# while the candidate reads and answers the next question. ONE worker, so the
# GPU/RAM only ever runs one LLM call at a time; when Ollama is down the
# re-grade just equals the fast score. CAP_FACT_CHECK (below) decides whether it runs.
#
# A finished re-grade is written to the live store (`regrade:<id>:<turn index>`),
# not kept on the session, so end_conversation finds it whichever server ends
# the interview and after a restart. Futures are kept only so the process that
# queued them can wait for them at the end.
REGRADE_WAIT_SECONDS = float(os.environ.get("CAP_REGRADE_WAIT_SECONDS", "30"))
_regrade_pool: concurrent.futures.ThreadPoolExecutor | None = None
_regrader = None
_regrade_futures: dict[tuple[str, int], concurrent.futures.Future] = {}
_regrade_futures_lock = threading.Lock()


# CAP_FACT_CHECK: "auto" (default) re-grades only when the local Ollama server is up and has
# the model -- checked at most every AVAILABILITY_RECHECK_SECONDS, so a machine without Ollama
# does no extra work at all; "1" always queues (useful for testing the fallback); "0" never.
AVAILABILITY_RECHECK_SECONDS = 300.0
# ...but a "not available" answer is rechecked sooner, so starting Ollama after the app
# (or a first check that timed out while a model was loading) costs seconds, not 5 minutes.
UNAVAILABLE_RECHECK_SECONDS = 30.0
_availability = {"checked_at": None, "available": False}


def _llm_regrade_enabled() -> bool:
    mode = os.environ.get("CAP_FACT_CHECK", "auto").strip().lower()
    if mode in ("1", "true", "on"):
        return True
    if mode != "auto":
        return False
    now = time.monotonic()
    recheck = AVAILABILITY_RECHECK_SECONDS if _availability["available"] else UNAVAILABLE_RECHECK_SECONDS
    if _availability["checked_at"] is None or now - _availability["checked_at"] > recheck:
        try:
            from fact_checker import OllamaFactChecker
            _availability["available"] = OllamaFactChecker().available()
        except Exception:
            _availability["available"] = False
        _availability["checked_at"] = now
        logger.info("LLM re-grade %s (Ollama check)", "on" if _availability["available"] else "off")
    return _availability["available"]


def _get_regrader():
    """(pool, evaluator) for background re-grades, created on first use."""
    global _regrade_pool, _regrader
    if _regrader is None:
        from fact_checker import OllamaFactChecker
        from resume_evidence_evaluator import ResumeEvidenceEvaluator
        _regrader = ResumeEvidenceEvaluator(scoring="v2", fact_checker=OllamaFactChecker(),
                                            name="resume-evidence-evaluator-v2+llm")
        _regrade_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-regrade")
    return _regrade_pool, _regrader


def _regrade_key(conversation_id: str, index: int) -> str:
    return f"regrade:{conversation_id}:{index}"


def _run_regrade(regrader, request, conversation_id: str, index: int) -> None:
    # through evaluation_engine.evaluate, like the live grade: same non-answer gate,
    # so a re-grade can never escape that cap
    result = evaluate(regrader, request)
    get_store().put(_regrade_key(conversation_id, index), result.model_dump(mode="json"))


def _queue_regrade(conversation_id: str, session: dict, index: int, request, result) -> None:
    from resume_evidence_evaluator import ResumeEvidenceEvaluator
    evaluator = session["evaluator"]
    # Only re-grade what the same scoring family produced (scores must stay comparable),
    # and never non-answers (capped at 0.10; the LLM would only be skipped anyway).
    if (not _llm_regrade_enabled() or not isinstance(evaluator, ResumeEvidenceEvaluator)
            or evaluator.scoring != "v2" or result.overall_score <= 0.10):
        return
    try:
        pool, regrader = _get_regrader()
        future = pool.submit(_run_regrade, regrader, request, conversation_id, index)
        with _regrade_futures_lock:
            _regrade_futures[(conversation_id, index)] = future
    except Exception:  # optional enhancement: never break the interview
        logger.warning("could not queue LLM re-grade", exc_info=True)


def _final_results(conversation_id: str, results: list, wait: bool) -> tuple[list, int, list[int]]:
    """Ledger results with finished re-grades swapped in. With `wait`, gives this
    process's pending re-grades up to REGRADE_WAIT_SECONDS in total; anything
    unfinished keeps its fast score for now and is left running: its index is returned,
    and session_history.apply_late_regrades picks the result up when it lands. Without
    `wait` (an abandoned interview) queued re-grades are cancelled, so they don't hold
    the GPU back from the interview that replaced this one.
    Returns (results, number_regraded, indices still pending)."""
    results = list(results)
    with _regrade_futures_lock:
        mine = {i: _regrade_futures.pop((conversation_id, i)) for i in range(len(results))
                if (conversation_id, i) in _regrade_futures}
    deadline = time.monotonic() + (REGRADE_WAIT_SECONDS if wait else 0.0)
    for future in mine.values():
        try:
            future.result(timeout=max(0.0, deadline - time.monotonic()))
        except Exception:  # timeout or a failed re-grade: keep the fast result
            if not wait:
                future.cancel()
        except concurrent.futures.CancelledError:   # a BaseException in older Pythons
            pass
    # before reading the store: one that finishes in between must not count as neither
    pending = [i for i, future in mine.items() if wait and not future.done()]
    store = get_store()
    regraded = 0
    for index in range(len(results)):
        stored = store.get(_regrade_key(conversation_id, index))
        if stored is None:
            continue
        store.delete(_regrade_key(conversation_id, index))
        try:
            results[index] = EvaluationResult.model_validate(stored)
            regraded += 1
        except Exception:
            logger.warning("ignoring an unreadable LLM re-grade", exc_info=True)
    return results, regraded, pending


def take_late_regrade(conversation_id: str, index: int) -> dict | None:
    """The evaluation payload of a re-grade that finished after its interview ended
    (None while it hasn't), removed from the live store. The turn's own saved fields
    (improved_answer, coaching_note, ...) are not part of it."""
    store = get_store()
    stored = store.get(_regrade_key(conversation_id, index))
    if stored is None:
        return None
    store.delete(_regrade_key(conversation_id, index))
    try:
        return _result_payload(EvaluationResult.model_validate(stored))
    except Exception:
        logger.warning("ignoring an unreadable late LLM re-grade", exc_info=True)
        return None


# Session-integrity rules (full screen, no tab/window switching, no
# copy/cut/paste) are enforced in the browser -- a web page can detect a
# violation but never prevent one. The client reports the outcome on
# /end; these are the only violation types it can send.
INTEGRITY_VIOLATION_TYPES = frozenset({
    "tab_switch", "window_switch", "fullscreen_exit", "copy", "cut", "paste", "drop",
})


def sanitize_integrity(raw) -> dict:
    """Keep only known fields of the client-reported integrity record, so a
    malformed or tampered payload can't put arbitrary data into the
    session summary."""
    if not isinstance(raw, dict) or raw.get("terminated") is not True:
        return {"terminated": False}
    violation_type = raw.get("type")
    if violation_type not in INTEGRITY_VIOLATION_TYPES:
        violation_type = "unknown"
    at_turn = raw.get("at_turn")
    if isinstance(at_turn, bool) or not isinstance(at_turn, int) or at_turn < 0:
        at_turn = None
    return {
        "terminated": True,
        "type": violation_type,
        "label": str(raw.get("label") or "")[:120],
        "at_turn": at_turn,
        "occurred_at": str(raw.get("occurred_at") or "")[:40],
    }


def _question_payload(question: InterviewQuestion) -> dict:
    return {
        "text": question.question_text,
        "family": question.family,
        "reasoning_type": question.reasoning_type.value,
        "project_reference": question.project_reference,
        "is_followup": question.is_followup,
        "turn_number": question.turn_number,
        "category": question.specification.category.value,
        "source_id": question.specification.source_id,
    }


def _resolve_session_evaluator() -> Evaluator:
    """
    Resolve the evaluator ONCE, at session start, and the caller pins it
    for that session's full duration by storing the returned reference in
    session state — never re-resolving mid-session. This is the explicit
    risk mitigation from the frozen RFC (Section 10, "model-replacement-
    mid-session risk"): a session must never end up with turns scored by
    two different evaluator versions because the registry's active entry
    changed while the session was in flight.

    If nothing has been registered yet (a fresh process — e.g. the first
    call in a test run, or before any explicit app-startup wiring), a
    `HeuristicEvaluator` is registered and activated as the bootstrap
    default. This is NOT a hidden default that silently overrides an
    intentional choice — `evaluator_registry.register_evaluator(...,
    make_active=True)` called anywhere before this point (e.g. at
    application startup) always wins, since this function only runs the
    bootstrap path when the registry reports no active evaluator at all.
    """
    try:
        return get_active_evaluator()
    except UnknownEvaluatorError:
        default = HeuristicEvaluator()
        register_evaluator(default, make_active=True)
        return default


def _key(conversation_id: str) -> str:
    return f"conv:{conversation_id}"


def _profile_dict(profile: ProfileLike) -> dict:
    return profile.model_dump(mode="json") if hasattr(profile, "model_dump") else profile


def _first_question(planner: Planner, memory: ConversationMemory):
    spec = planner.plan_next(ConversationState())
    if spec is None:
        return None, None, None
    question, variant_idx = question_realizer.realize(spec, memory, turn_number=1)
    return spec, question, variant_idx


def _plan_after_answer(planner: Planner, memory: ConversationMemory, last_category):
    """The next specification once the current one is marked covered, or None
    when the budget is spent or the pool is empty. Shared by live answers and
    by replay, so both always take the same path."""
    # Budget check BEFORE asking the planner for another unit -- this is
    # the only way lower-priority units "never get scheduled" rather than
    # scheduled-then-discarded; select_next() itself is never told to stop
    # early, it simply isn't called again once the budget is spent.
    if memory.turn_count() >= RESUME_DISCUSSION_QUESTION_BUDGET:
        return None
    return planner.plan_next(ConversationState(
        last_category=last_category,
        # soft cooldown so one project/job doesn't take several turns in a row
        recent_source_ids=memory.recent_source_ids(),
    ))


def _wants_followup(session: dict, question: InterviewQuestion, memory: ConversationMemory, result) -> bool:
    """Throttles: one probe per project, MAX_FOLLOWUPS_PER_SESSION per session, within
    the question budget, and only on a weak-but-real answer."""
    source_id = question.specification.source_id
    return (session["record"].get("adaptive_followups", False)
            and session["followups_by_source"].get(source_id, 0) < MAX_FOLLOWUPS_PER_PROJECT
            and sum(session["followups_by_source"].values()) < MAX_FOLLOWUPS_PER_SESSION
            and memory.turn_count() < RESUME_DISCUSSION_QUESTION_BUDGET
            and _answer_warrants_followup(result))


def _realize_followup(followups_by_source: dict, question: InterviewQuestion, memory: ConversationMemory):
    """The deeper-probe follow-up on the SAME topic (the spec isn't advanced, so the next
    answer is evaluated against it). Counts are tracked by source_id, NOT via the pool's
    lifecycle: specs go unasked->covered and are never ACTIVE, so pool.mark_followup_used
    would reject them. Shared by live answers and by replay."""
    source_id = question.specification.source_id
    used = followups_by_source.get(source_id, 0)
    followups_by_source[source_id] = used + 1
    # The probe template embeds this as a noun phrase ("What more can you tell
    # me about {focus}?"), so it must be a short SUBJECT, never a full question
    # or sentence -- passing a sentence seed here produced garbled probes like
    # "...about Why did you use X in this project??". Use the project title's
    # head (e.g. "LinkLens -- URL Shortener..." -> "LinkLens"); when there is no
    # project reference, pass None and let realize_followup fall back to its own
    # safe generic ("that part of your work") rather than risk a sentence seed.
    ref = (question.project_reference or "").strip()
    focus = re.split(r"\s[—–-]\s", ref)[0].strip().rstrip("?.:,").strip() or None
    return question_realizer.realize_followup(
        question.specification, memory, memory.turn_count() + 1,
        followups_used_on_this_spec=used, angle="more_detail", focus_hint=focus,
    )


def _save(conversation_id: str, session: dict) -> None:
    record = session["record"]
    record["version"] += 1
    get_store().put(_key(conversation_id), record)
    _cache.put(conversation_id, record["version"], session)


def _pinned_evaluator(name: str) -> Evaluator:
    try:
        return get_evaluator(name)
    except UnknownEvaluatorError:
        logger.warning("Evaluator %r pinned to a live conversation is not registered in this "
                       "process; using the active one", name)
        return _resolve_session_evaluator()


def _rebuild(record: dict) -> dict | None:
    """Recreate a conversation's live objects from its record by replaying
    every answered turn through the same planning steps the live session took.
    Evaluations are restored from the record, never recomputed. Returns None
    if the replay doesn't reach the question the candidate is looking at
    (the profile or planning code changed since the record was written)."""
    planner = Planner(record["profile"])
    memory = ConversationMemory()
    ledger = EvaluationLedger()
    answer_history: dict[str, tuple[str, ...]] = {}
    followups_by_source: dict[str, int] = {}

    spec, question, variant_idx = _first_question(planner, memory)
    for turn in record["turns"]:
        if spec is None:
            return None
        spec_id = question.specification.id
        ledger.append(EvaluationResult.model_validate(turn["evaluation"]))
        answer_history[spec_id] = answer_history.get(spec_id, ()) + (turn["answer"],)
        memory.record_turn(question, variant_idx, answer_text=turn["answer"])
        if turn.get("followup"):   # the stored decision, never recomputed from a score
            question, variant_idx = _realize_followup(followups_by_source, question, memory)
            continue
        planner.advance(spec_id, UnitStatus.COVERED)
        spec = _plan_after_answer(planner, memory, spec.category)
        if spec is not None:
            question, variant_idx = question_realizer.realize(spec, memory, memory.turn_count() + 1)

    if not record["ended"] and (spec is None or question.question_text != record["current_question"]["text"]):
        logger.error("Replaying a live conversation did not reach its current question; dropping it")
        return None
    return {
        "planner": planner,
        "memory": memory,
        "current_question": question,
        "current_variant_idx": variant_idx,
        "last_category": spec.category if spec is not None else None,
        "ended": record["ended"],
        "evaluator": _pinned_evaluator(record["evaluator"][0]),
        "evaluation_ledger": ledger,
        "answer_history": answer_history,
        "followups_by_source": followups_by_source,
        "record": record,
    }


def _load(conversation_id: str) -> dict | None:
    """The live conversation's objects, from this process's cache when the
    stored record is unchanged, otherwise rebuilt from the record."""
    record = get_store().get(_key(conversation_id))
    if record is None:
        _cache.drop(conversation_id)
        return None
    session = _cache.get(conversation_id, record["version"])
    if session is None:
        session = _rebuild(record)
        if session is None:
            return None
        _cache.put(conversation_id, record["version"], session)
    return session


def start_conversation(profile: ProfileLike, enable_adaptive_followups: bool = False) -> tuple[dict, int]:
    """Start a new Resume Discussion conversation from a Candidate Profile
    (the real Pydantic model or its `.model_dump()` dict form). Planning runs
    on the dict form, the same form a replay starts from.

    `enable_adaptive_followups` (default False) turns on deeper-probe follow-ups
    on weak-but-real answers. Default off keeps the original flow and all
    existing behavior unchanged; the live app opts in."""
    profile = _profile_dict(profile)
    planner = Planner(profile)
    memory = ConversationMemory()
    session_evaluator = _resolve_session_evaluator()

    spec, question, variant_idx = _first_question(planner, memory)
    if spec is None:
        return {"error": "No discussion questions could be generated from this profile."}, 400

    conversation_id = f"conv_{_uuid.uuid4().hex[:12]}"
    session = {
        "planner": planner,
        "memory": memory,
        "current_question": question,
        "current_variant_idx": variant_idx,
        "last_category": spec.category,
        "ended": False,
        "evaluator": session_evaluator,
        "evaluation_ledger": EvaluationLedger(),
        "answer_history": {},  # spec_id -> tuple[str, ...] of raw answers given (Phase 3)
        "followups_by_source": {},  # source_id (project) -> adaptive follow-ups asked
        "record": {
            "version": 0,
            "profile": profile,
            "evaluator": [session_evaluator.name, session_evaluator.version],
            "adaptive_followups": enable_adaptive_followups,
            "turns": [],
            "current_question": _question_payload(question),
            "ended": False,
        },
    }
    _save(conversation_id, session)
    return {
        "status": "success",
        "conversation_id": conversation_id,
        "question": _question_payload(question),
        "total_questions": min(planner.total(), RESUME_DISCUSSION_QUESTION_BUDGET),
    }, 200


def evaluator_info(conversation_id: str) -> tuple[str, str] | None:
    """(name, version) of the evaluator pinned to this conversation, for
    session history — scores from different evaluators aren't comparable."""
    record = get_store().get(_key(conversation_id))
    if record is None:
        return None
    name, version = record["evaluator"]
    return name, version


def _repeated_reply(record: dict, turn_number: int | None) -> tuple[dict, int] | None:
    """The response to give instead of grading, when the browser says which question it is
    answering (`turn_number`) and that question is no longer the one on screen. None = the
    answer is for the current question, so grade it.

    Without this, an answer sent twice -- a connection that dropped after the server had
    graded it, so the page offered "send it again" -- was graded a second time as the
    answer to the NEXT question. A repeat of the last answer gets the same response again;
    anything else out of step is refused with the question the server is on."""
    if turn_number is None:
        return None
    last = record.get("last_reply")
    current = record["current_question"]
    if not record["ended"] and turn_number == current["turn_number"]:
        return None
    if last is not None and turn_number == last["turn_number"]:
        return last["payload"], 200
    if record["ended"]:
        return None
    return {"error": "That answer was for an earlier question.", "current_question": current}, 409


def advance_conversation(conversation_id: str, answer: str,
                         turn_number: int | None = None) -> tuple[dict, int]:
    """
    Submit an answer for the current question and receive the next one (or
    completion). Phase 3 addition: the answer is now evaluated — an
    `EvaluationRequest` is assembled (evaluation_engine.build_request) and
    passed to the session's pinned `Evaluator`, and the resulting
    `EvaluationResult` is appended to the session's Evaluation Ledger.

    The score changes the flow in exactly one place: with adaptive
    follow-ups on (the live app), a weak-but-real answer gets one probe on
    the same topic first (`_wants_followup`). Otherwise the specification
    is marked COVERED whatever the score was, and `ConversationMemory`
    still only ever receives answer-length metadata, never a score.

    `turn_number` is the question the answer is for, as the browser saw it;
    it makes re-sending an answer safe (`_repeated_reply`). None (older
    callers) skips the check.
    """
    with get_store().lock(_key(conversation_id)):
        session = _load(conversation_id)
        if session is None:
            return {"error": "Invalid or expired conversation"}, 404
        repeated = _repeated_reply(session["record"], turn_number)
        if repeated is not None:
            return repeated
        if session["ended"]:
            return {"status": "completed", "next_question": None, "is_completed": True}, 200
        try:
            return _advance(conversation_id, session, answer)
        except Exception:
            _cache.drop(conversation_id)   # objects may be half-updated; rebuild from the record next time
            raise


def _advance(conversation_id: str, session: dict, answer: str) -> tuple[dict, int]:

    planner: Planner = session["planner"]
    memory: ConversationMemory = session["memory"]
    current_question: InterviewQuestion = session["current_question"]
    variant_idx: int = session["current_variant_idx"]
    session_evaluator: Evaluator = session["evaluator"]
    ledger: EvaluationLedger = session["evaluation_ledger"]
    answer_history: dict[str, tuple[str, ...]] = session["answer_history"]

    spec_id = current_question.specification.id

    # Evaluate BEFORE recording turn metadata, so build_request sees this
    # spec's PRIOR answers only (not the one currently being evaluated).
    request = build_request(current_question, answer, memory, planner, answer_history)
    result = evaluate(session_evaluator, request)
    ledger.append(result)
    _queue_regrade(conversation_id, session, len(ledger) - 1, request, result)
    answer_history[spec_id] = answer_history.get(spec_id, ()) + (answer,)

    # Tech-consistency flag (informational only -- see tech_consistency_flag.py):
    # never touches overall_score/grade; a resume-grounded side check of whether
    # the described tech stack matches what the resume lists for this project.
    # None when not applicable. Kept in the record, one per turn, for the end feedback.
    tech_consistency = check_tech_consistency(request)

    memory.record_turn(current_question, variant_idx, answer_text=answer)
    record = session["record"]
    # ADAPTIVE FOLLOW-UP (opt-in): on a weak-but-real answer, probe deeper on the SAME
    # topic before covering it. The decision is stored with the turn so a replay takes
    # the same path. Default off -> never taken, and the flow below is unchanged.
    followup = _wants_followup(session, current_question, memory, result)
    record["turns"].append({"answer": answer, "evaluation": result.model_dump(mode="json"),
                            "tech_consistency": tech_consistency, "followup": followup})

    # Improved Answer / Coaching Note are derived here, at the one site
    # where the EvaluationResult, the InterviewQuestion (its grounding) AND
    # the raw candidate `answer` are all in scope. `_result_payload` stays a
    # pure field-selector and the ledger (results only) is untouched. See
    # strong_answer.py.
    #
    # UI-honesty fix (post-demo forensic investigation): `improved_answer`
    # (the candidate's own answer + one appended coaching sentence,
    # concatenated) is kept for any existing consumer, but the report now
    # additionally receives `coaching_note` -- that same appended sentence
    # on its own -- computed from the identical shared logic
    # (strong_answer._compute), so it can never disagree with what
    # `improved_answer` would have embedded. This lets the report show
    # "Your Answer" (the candidate's real, unmodified `answer`, already
    # available on this payload) and "Coaching Note" as two honest, separate
    # pieces instead of one blob under a label implying a rewritten answer.
    turn_evaluation = _result_payload(result)
    turn_evaluation["improved_answer"] = build_improved_answer(current_question, result, answer)
    turn_evaluation["coaching_note"] = coaching_note(current_question, result, answer)
    # Concept Coverage % for the dashboard, derived directly from
    # result.concept_coverage's own per-concept statuses (never a separate
    # re-scan of the answer text -- see concept_analysis.py's module
    # docstring for the bug this fixed). None when the turn has no concept
    # pool (e.g. experience/certification) — the dashboard averages only
    # non-null turns.
    turn_evaluation["concept_coverage_pct"] = concept_coverage_percent(result)
    turn_evaluation["tech_consistency"] = tech_consistency

    if followup:
        followup_q, followup_variant = _realize_followup(session["followups_by_source"], current_question, memory)
        session["current_question"] = followup_q
        session["current_variant_idx"] = followup_variant
        # same topic -> last_category unchanged; spec not advanced (probed again)
        record["current_question"] = _question_payload(followup_q)
        return _reply(conversation_id, session, current_question, {
            "status": "success",
            "next_question": _question_payload(followup_q),
            "is_completed": False,
            "turn_number": memory.turn_count() + 1,
            "evaluation": turn_evaluation,
        })

    # Move on: cover this topic and select the next one (original behavior).
    planner.advance(spec_id, UnitStatus.COVERED)
    next_spec = _plan_after_answer(planner, memory, session["last_category"])

    if next_spec is None:
        session["ended"] = record["ended"] = True
        return _reply(conversation_id, session, current_question, {
            "status": "success", "next_question": None, "is_completed": True,
            "turn_number": memory.turn_count(),
            "evaluation": turn_evaluation,
        })

    next_turn_number = memory.turn_count() + 1
    next_question, next_variant_idx = question_realizer.realize(next_spec, memory, next_turn_number)
    session["current_question"] = next_question
    session["current_variant_idx"] = next_variant_idx
    session["last_category"] = next_spec.category
    record["current_question"] = _question_payload(next_question)
    return _reply(conversation_id, session, current_question, {
        "status": "success",
        "next_question": _question_payload(next_question),
        "is_completed": False,
        "turn_number": next_turn_number,
        "evaluation": turn_evaluation,
    })


def _reply(conversation_id: str, session: dict, answered: InterviewQuestion, payload: dict) -> tuple[dict, int]:
    """Save the conversation together with the response to this answer, so a repeat of
    the same answer can be given the same response (`_repeated_reply`)."""
    session["record"]["last_reply"] = {"turn_number": answered.turn_number, "payload": payload}
    _save(conversation_id, session)
    return payload, 200


# Only attributes shown to the candidate; the rest are keyword-presence heuristics
# (easy to game, QWK ~0.10 alone). overall_score is unaffected by this filter.
DISPLAYED_DIMENSIONS = frozenset({"technical_depth", "completeness", "ownership", "resume_grounding"})


def _result_payload(result) -> dict:
    """Renders `EvaluationResult` fields directly — no evaluation logic
    lives here, only field selection (Goal 2: the UI/API layer must never
    contain evaluation logic, only render the result)."""
    return {
        "overall_score": result.overall_score,
        "grade": result.grade,
        "confidence": result.confidence,
        "confidence_rationale": result.confidence_rationale,
        "reasoning": result.reasoning,
        "dimensions": [
            {"name": d.name, "raw_score": d.raw_score, "confidence": d.confidence,
             "contributes_to_overall": d.contributes_to_overall}
            for d in result.dimensions if d.name in DISPLAYED_DIMENSIONS
        ],
        "strengths": [c.claim for c in result.strengths if c.dimension in DISPLAYED_DIMENSIONS or c.dimension is None],
        "weaknesses": [c.claim for c in result.weaknesses if c.dimension in DISPLAYED_DIMENSIONS or c.dimension is None],
        "missing_reasoning": [
            {"category": m.category, "explanation": m.explanation, "severity": m.severity}
            for m in result.missing_reasoning
        ],
        # Session 15: already computed by every Evaluator implementation
        # (TrainedEvaluator.evaluate() populates this per turn from
        # EvaluationRequest.expected_concepts) but never previously rendered
        # here -- this is the only per-turn field that names the SPECIFIC
        # technical concepts (not a fixed reasoning-category taxonomy) this
        # question was actually grounded in, needed for a question-specific
        # Improved Answer. Pure field selection, no new evaluation logic.
        "concept_coverage": [
            {"concept": c.concept, "status": c.status.value, "evidence": c.evidence}
            for c in result.concept_coverage
        ],
        "suggested_improvements": list(result.suggested_improvements),
        "recommended_topics": list(result.recommended_topics),
        "contradiction_detected": result.contradiction_detected,
    }


def end_conversation(conversation_id: str, integrity: dict | None = None,
                     wait_for_regrades: bool = False) -> tuple[dict, int]:
    """End a conversation and return a structured summary: Chapter 13's
    evaluation-free memory contents, PLUS (Phase 3) the full Evaluation
    Ledger — kept as two clearly separate sections of the payload, never
    merged, so the ConversationMemory-derived fields stay exactly as
    evaluation-free as Phase 2 approved.

    `integrity` is the client's session-integrity record (see
    `sanitize_integrity`); a terminated session is ended exactly like a
    completed one -- the session is discarded, so no further replies are
    accepted -- and the termination is recorded in the summary."""
    with get_store().lock(_key(conversation_id)):
        session = _load(conversation_id)
        if session is None:
            return {"error": "Invalid or expired conversation"}, 404
        get_store().delete(_key(conversation_id))
        _cache.drop(conversation_id)

    memory: ConversationMemory = session["memory"]
    ledger: EvaluationLedger = session["evaluation_ledger"]
    # `wait_for_regrades`: the /end route waits briefly for background LLM re-grades;
    # abandonment clean-up does not (nobody is waiting for that report).
    results, regraded, pending = _final_results(conversation_id, ledger.all(), wait_for_regrades)

    summary = {
        "status": "success",
        "total_questions": memory.turn_count(),
        "projects_discussed": sorted(memory.projects_discussed),
        "skills_discussed": sorted(memory.skills_discussed),
        "technologies_mentioned": sorted(memory.technologies_mentioned),
        "reasoning_types_covered": sorted(rt.value for rt in memory.reasoning_types_covered),
        "timeline": [
            {
                "turn_number": t.turn_number,
                "category": t.category,
                "family": t.family,
                "reasoning_type": t.reasoning_type.value,
                "is_followup": t.is_followup,
                "project_reference": t.project_reference,
            }
            for t in memory.timeline
        ],
        "evaluations": [_result_payload(r) for r in results],
        "regraded_turns": regraded,
        "pending_regrades": pending,
        "integrity": sanitize_integrity(integrity),
    }
    # Data-driven end-of-session feedback (interview_feedback.py): pure
    # summarization of the results above, no evaluation logic. Saved with the
    # session (session_history keeps everything but "evaluations").
    from interview_feedback import build_feedback
    summary["feedback"] = build_feedback(
        summary["evaluations"], summary["timeline"],
        [turn.get("tech_consistency") for turn in session["record"]["turns"]],
    )
    if summary["integrity"]["terminated"]:
        logger.warning(
            "Conversation %s terminated for an integrity violation: %s at turn %s",
            conversation_id, summary["integrity"]["type"], summary["integrity"]["at_turn"],
        )
    return summary, 200
