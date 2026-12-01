"""
Session history — writes interviews to the database as they happen.

Both interview types are saved turn by turn, so nothing already answered
is lost if the server restarts or the browser closes:

    Resume Discussion   conversation_engine runs the live session (planner,
                        evaluator, memory; kept in live_store); the /api/resume-
                        discussion-v2/* routes in app.py call the
                        `*_resume_discussion` functions below around it.
                        conversation_engine itself stays unaware of the DB.
    Tech Interview      /api/tech-interview/* (session_routes.py): the
                        question-bank interview (tech_interview/). The live
                        TechInterview is kept in live_store here; each main
                        question is saved as one turn when it closes
                        (follow-ups inside its evaluation).

Live state (which DB row a conversation records into, the live technical
interview) is kept in live_store: this process's memory by default, or Redis
(CAP_LIVE_STORE=redis), where it survives restarts and is shared by workers.

Session status:
    in_progress  -> completed   finished normally
                 -> terminated  ended by a session-integrity violation
                 -> abandoned   never finished: the server restarted (memory
                                store only), the user started another
                                interview, or it sat idle for STALE_AFTER

A user runs one interview at a time — starting a new one abandons any
other still in progress.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, Iterator, Optional

from sqlalchemy import select, update

import conversation_engine
from database import db
from live_store import LocalCache, get_store
from models import (
    SESSION_ABANDONED, SESSION_COMPLETED, SESSION_IN_PROGRESS, SESSION_TERMINATED,
    SESSION_TYPE_RESUME_DISCUSSION, SESSION_TYPE_TECHNICAL,
    InterviewSession, SessionTurn, utcnow,
)

logger = logging.getLogger(__name__)

STALE_AFTER = timedelta(hours=2)

# Attention metrics come from the browser; keep only these numeric fields.
_ATTENTION_FIELDS = (
    "totalWarnings", "faceAbsentWarnings", "totalDeviationMs",
    "livenessRechecks", "livenessFailures", "sessionMs", "attentionScore",
)
_ATTENTION_MAX = 24 * 60 * 60 * 1000.0     # a day in ms; every field is a count, a time or a score


# Live-store records owned by this module:
#   r1link:<conversation_id>  {"session_id", "user_id", "current_question"}
#       links a live conversation_engine conversation to its database row and
#       remembers the question on screen (the reply payload only carries the
#       *next* question);
#   r1by:<session id>         {"conversation_id"}   the reverse link, for abandonment;
#   tech:<session id>         {"version", "user_id", "state": TechInterview.to_state()}
#   late:<user id>            {"sessions": {session id: {"conversation_id" | None, "indices"}}}
#       re-grades still running when their interview ended (apply_late_regrades)
_tech_cache = LocalCache()


def _link_key(conversation_id: str) -> str:
    return f"r1link:{conversation_id}"


def _by_session_key(session_id: int) -> str:
    return f"r1by:{session_id}"


def _tech_key(session_id: int) -> str:
    return f"tech:{session_id}"


def _late_key(user_id: int) -> str:
    return f"late:{user_id}"


TECH_INTERVIEW_EVALUATOR = ("tech_interview_nli", "1")


def session_grade(average_score: Optional[float]) -> Optional[str]:
    """Session-level grade from the mean turn score. Same bands as the
    report screen (`rdOverallGrade` in index.html), so history shows the
    grade the candidate saw."""
    if average_score is None:
        return None
    if average_score >= 0.80:
        return "excellent"
    if average_score >= 0.60:
        return "good"
    if average_score >= 0.40:
        return "adequate"
    if average_score >= 0.25:
        return "weak"
    return "poor"


def _sanitize_attention(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict):
        return None
    clean = {}
    for key in _ATTENTION_FIELDS:
        value = raw.get(key)
        # NaN and Infinity get past json.loads but are not JSON: PostgreSQL refuses to store
        # them and the browser can't parse a response containing one
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            clean[key] = round(float(min(value, _ATTENTION_MAX)), 2)
    if "attentionScore" in clean:
        clean["attentionScore"] = min(clean["attentionScore"], 100.0)
    return clean or None


def _new_session(user_id: int, session_type: str, resume_id: Optional[int] = None,
                 evaluator: Optional[tuple[str, str]] = None,
                 linked_session_id: Optional[int] = None) -> InterviewSession:
    abandon_in_progress_sessions(user_id)
    now = utcnow()
    session = InterviewSession(
        user_id=user_id,
        resume_id=resume_id,
        linked_session_id=linked_session_id,
        session_type=session_type,
        status=SESSION_IN_PROGRESS,
        started_at=now,
        last_activity_at=now,
        evaluator_name=evaluator[0] if evaluator else None,
        evaluator_version=evaluator[1] if evaluator else None,
    )
    db.session.add(session)
    db.session.commit()
    return session


def _add_turn(session: InterviewSession, turn: SessionTurn) -> None:
    session.turns.append(turn)
    session.questions_answered = len(session.turns)
    session.last_activity_at = turn.answered_at
    db.session.commit()


def _score_from_turns(session: InterviewSession) -> None:
    scores = [t.overall_score for t in session.turns if t.overall_score is not None]
    session.overall_score = round(sum(scores) / len(scores), 4) if scores else None
    session.overall_grade = session_grade(session.overall_score)


def _finish(session: InterviewSession, status: str, *, summary: Optional[dict] = None,
            integrity: Optional[dict] = None, attention_metrics: Any = None) -> None:
    _score_from_turns(session)
    session.questions_answered = len(session.turns)
    session.status = status
    session.ended_at = session.last_activity_at = utcnow()
    if summary is not None:
        session.summary = summary
    if integrity is not None:
        session.integrity = integrity
    attention = _sanitize_attention(attention_metrics)
    if attention is not None:
        session.attention_metrics = attention
    db.session.commit()


# ── Abandonment ─────────────────────────────────────────────────────────────

def _drop_live_state(session_ids: set[int]) -> None:
    """Forget live conversations / technical interviews for these sessions,
    free the engine's live state for them and cancel their queued re-grades."""
    from tech_interview import llm_judge
    store = get_store()
    for session_id in session_ids:
        by_session = store.get(_by_session_key(session_id))
        if by_session is not None:
            conversation_id = by_session["conversation_id"]
            store.delete(_link_key(conversation_id))
            store.delete(_by_session_key(session_id))
            conversation_engine.end_conversation(conversation_id)
        store.delete(_tech_key(session_id))
        _tech_cache.drop(str(session_id))
        llm_judge.discard(session_id)


def _mark_abandoned(sessions: list[InterviewSession]) -> None:
    for session in sessions:
        _score_from_turns(session)
        session.status = SESSION_ABANDONED
        session.ended_at = session.last_activity_at or session.started_at
    if sessions:
        _drop_live_state({s.id for s in sessions})
        db.session.commit()


def abandon_in_progress_sessions(user_id: int) -> None:
    """A user runs one interview at a time: starting a new one (or
    reloading the page mid-interview and starting again) closes the old."""
    _mark_abandoned(list(db.session.scalars(select(InterviewSession).where(
        InterviewSession.user_id == user_id, InterviewSession.status == SESSION_IN_PROGRESS,
    ))))


def abandon_stale_sessions(user_id: int) -> None:
    cutoff = utcnow() - STALE_AFTER
    _mark_abandoned(list(db.session.scalars(select(InterviewSession).where(
        InterviewSession.user_id == user_id,
        InterviewSession.status == SESSION_IN_PROGRESS,
        InterviewSession.last_activity_at < cutoff,
    ))))


def abandon_all_open_sessions() -> int:
    """At startup: no live interview survives a restart, so every session
    still marked in progress is abandoned. Returns how many."""
    result = db.session.execute(
        update(InterviewSession)
        .where(InterviewSession.status == SESSION_IN_PROGRESS)
        .values(status=SESSION_ABANDONED, ended_at=InterviewSession.last_activity_at)
    )
    db.session.commit()
    return result.rowcount or 0


# ── Resume Discussion ───────────────────────────────────────────────────────

def begin_resume_discussion(conversation_id: str, user_id: int, resume_id: Optional[int],
                            first_question: dict) -> InterviewSession:
    session = _new_session(user_id, SESSION_TYPE_RESUME_DISCUSSION, resume_id,
                           conversation_engine.evaluator_info(conversation_id))
    store = get_store()
    store.put(_link_key(conversation_id), {"session_id": session.id, "user_id": user_id,
                                           "current_question": first_question})
    store.put(_by_session_key(session.id), {"conversation_id": conversation_id})
    return session


def owns_conversation(conversation_id: str, user_id: int) -> bool:
    live = get_store().get(_link_key(conversation_id))
    return live is not None and live["user_id"] == user_id


def record_resume_discussion_turn(conversation_id: str, answer: str, reply: dict,
                                  turn_number: Optional[int] = None) -> None:
    """Save the question just answered, the answer, and its evaluation.
    `reply` is conversation_engine.advance_conversation's payload. `turn_number` is the
    question the browser says it answered: an answer sent again after its first copy was
    saved is not saved twice, and one whose first copy was graded but never saved is."""
    store = get_store()
    live = store.get(_link_key(conversation_id))
    evaluation = reply.get("evaluation")
    if live is None or evaluation is None:
        return
    session = db.session.get(InterviewSession, live["session_id"])
    if session is None:  # deleted mid-interview
        store.delete(_link_key(conversation_id))
        return

    question = live["current_question"]
    if turn_number is not None and question.get("turn_number") != turn_number:
        return      # a repeat of an answer already saved
    number = question.get("turn_number") or len(session.turns) + 1
    if any(t.turn_number == number for t in session.turns):   # saved, but the link wasn't updated
        _next_question(conversation_id, live, reply)
        return
    _add_turn(session, SessionTurn(
        turn_number=number,
        question_text=question.get("text", ""),
        category=question.get("category"),
        family=question.get("family"),
        reasoning_type=question.get("reasoning_type"),
        project_reference=question.get("project_reference"),
        source_id=question.get("source_id"),
        is_followup=bool(question.get("is_followup")),
        answer_text=answer,
        answered_at=utcnow(),
        overall_score=evaluation.get("overall_score"),
        grade=evaluation.get("grade"),
        evaluation=evaluation,
    ))
    _next_question(conversation_id, live, reply)


def _next_question(conversation_id: str, live: dict, reply: dict) -> None:
    if reply.get("next_question"):
        live["current_question"] = reply["next_question"]
    get_store().put(_link_key(conversation_id), live)   # also refreshes its expiry


# Fields of a turn's evaluation that a background LLM re-grade replaces; everything
# else saved with the turn (improved_answer, coaching_note, tech_consistency, ...)
# was derived from the answer itself and is kept.
_REGRADE_FIELDS = ("overall_score", "grade", "confidence", "confidence_rationale", "reasoning")


def _apply_regrades(session: InterviewSession, evaluations: list) -> None:
    """Overwrite each saved turn's score with the end-of-session evaluation
    (which includes finished background LLM re-grades). Turns and evaluations
    line up one-to-one, in order -- one evaluation per answered turn."""
    turns = sorted(session.turns, key=lambda t: t.turn_number or 0)
    if len(turns) != len(evaluations):
        logger.warning("re-grade not saved: %d turns vs %d evaluations", len(turns), len(evaluations))
        return
    for turn, evaluation in zip(turns, evaluations):
        if evaluation.get("overall_score") != turn.overall_score:
            _apply_regrade(turn, evaluation)


def _apply_regrade(turn: SessionTurn, evaluation: dict) -> None:
    updated = dict(turn.evaluation or {})  # new dict, so the JSON column is marked dirty
    updated.update({k: evaluation.get(k) for k in _REGRADE_FIELDS if k in evaluation})
    updated["llm_regraded"] = True
    turn.evaluation = updated
    turn.overall_score = evaluation.get("overall_score")
    turn.grade = evaluation.get("grade")


# ── Re-grades that finish after the interview ───────────────────────────────
# /end waits REGRADE_WAIT_SECONDS for the LLM; on a slow machine the last answers can
# still be queued. Their results used to be thrown away. Now the session is noted here
# and the next page that reads sessions (list, detail, home) swaps in what has arrived.

def note_late_regrades(session: InterviewSession, indices: list[int],
                       conversation_id: Optional[str] = None) -> None:
    if not indices:
        return
    store, key = get_store(), _late_key(session.user_id)
    with store.lock(key):
        record = store.get(key) or {"sessions": {}}
        record["sessions"][str(session.id)] = {"conversation_id": conversation_id, "indices": list(indices)}
        store.put(key, record)


def apply_late_regrades(user_id: int) -> int:
    """Swap finished late re-grades into this user's saved sessions. Returns how many.
    Never breaks the page that calls it."""
    store, key = get_store(), _late_key(user_id)
    if store.get(key) is None:
        return 0
    try:
        with store.lock(key):
            record = store.get(key) or {"sessions": {}}
            applied = 0
            for session_id, late in list(record["sessions"].items()):
                session = db.session.get(InterviewSession, int(session_id))
                if session is None or session.user_id != user_id:
                    del record["sessions"][session_id]
                    continue
                remaining = []
                done = 0
                for index in late["indices"]:
                    outcome = _apply_late(session, index, late["conversation_id"])
                    if outcome is None:
                        remaining.append(index)
                    else:
                        done += 1
                if done:
                    _after_late(session, done)
                    applied += done
                if remaining:
                    late["indices"] = remaining
                else:
                    del record["sessions"][session_id]
            db.session.commit()
            if record["sessions"]:
                store.put(key, record)
            else:
                store.delete(key)
        return applied
    except Exception:
        db.session.rollback()
        logger.warning("could not apply late LLM re-grades", exc_info=True)
        return 0


def _apply_late(session: InterviewSession, index: int, conversation_id: Optional[str]) -> Optional[bool]:
    """None: not finished yet. True: taken from the live store (and applied if it fits)."""
    from tech_interview import llm_judge
    turns = sorted(session.turns, key=lambda t: t.turn_number or 0)
    turn = turns[index] if index < len(turns) else None
    if conversation_id is not None:
        evaluation = conversation_engine.take_late_regrade(conversation_id, index)
        if evaluation is None:
            return None
        if turn is not None:
            _apply_regrade(turn, evaluation)
        return True
    regrade = llm_judge.take(session.id, index)
    if regrade is None:
        return None
    if turn is not None and isinstance(turn.evaluation, dict) and "llm_grade" not in turn.evaluation:
        record = dict(turn.evaluation)
        _regrade_tech_record(record, regrade)
        _save_tech_record(turn, record)
    return True


def _after_late(session: InterviewSession, count: int) -> None:
    """The session's own score, and the parts of its summary computed from turn scores."""
    _score_from_turns(session)
    summary = dict(session.summary or {})      # new dict, so the JSON column is marked dirty
    turns = sorted(session.turns, key=lambda t: t.turn_number or 0)
    if session.session_type == SESSION_TYPE_TECHNICAL:
        from tech_interview.session import summarise
        summary.update(summarise([t.evaluation for t in turns], summary.get("mode", "standalone"),
                                 summary.get("questions_planned", len(turns))))
    else:
        from interview_feedback import build_feedback
        summary["regraded_turns"] = summary.get("regraded_turns", 0) + count
        summary["feedback"] = build_feedback([t.evaluation or {} for t in turns], summary.get("timeline", []),
                                             [(t.evaluation or {}).get("tech_consistency") for t in turns])
    session.summary = summary


def finish_resume_discussion(conversation_id: str, end_payload: dict, attention_metrics: Any) -> None:
    """`end_payload` is conversation_engine.end_conversation's summary."""
    store = get_store()
    live = store.get(_link_key(conversation_id))
    if live is None:
        return
    store.delete(_link_key(conversation_id))
    store.delete(_by_session_key(live["session_id"]))
    session = db.session.get(InterviewSession, live["session_id"])
    if session is None:
        return
    integrity = end_payload.get("integrity") or {"terminated": False}
    if end_payload.get("regraded_turns"):
        _apply_regrades(session, end_payload.get("evaluations") or [])
    # Per-turn evaluations already live in session_turns; keep the rest.
    summary = {k: v for k, v in end_payload.items() if k not in ("evaluations", "pending_regrades")}
    _finish(session, SESSION_TERMINATED if integrity.get("terminated") else SESSION_COMPLETED,
            summary=summary, integrity=integrity, attention_metrics=attention_metrics)
    note_late_regrades(session, end_payload.get("pending_regrades") or [], conversation_id)


# ── Technical Interview ─────────────────────────────────────────────────────

def own_in_progress_technical_session(session_id: Any, user_id: int) -> Optional[InterviewSession]:
    try:
        session_id = int(session_id)
    except (TypeError, ValueError):
        return None
    return db.session.scalar(select(InterviewSession).where(
        InterviewSession.id == session_id,
        InterviewSession.user_id == user_id,
        InterviewSession.session_type == SESSION_TYPE_TECHNICAL,
        InterviewSession.status == SESSION_IN_PROGRESS,
    ))


# ── Tech Interview (question bank) ──────────────────────────────────────────

def technical_history(user_id: int) -> tuple[set[str], dict[str, float]]:
    """Question ids this user has already been asked, and their mean score
    per bank topic id -- the selector avoids repeats and leans towards weak
    topics. Only turns from the question-bank interview carry a source_id."""
    rows = db.session.execute(
        select(SessionTurn.source_id, SessionTurn.overall_score, SessionTurn.evaluation)
        .join(InterviewSession)
        .where(InterviewSession.user_id == user_id,
               InterviewSession.session_type == SESSION_TYPE_TECHNICAL,
               SessionTurn.source_id.is_not(None))
    ).all()
    seen, per_topic = set(), {}
    for source_id, score, evaluation in rows:
        seen.add(source_id)
        topic_id = (evaluation or {}).get("topic_id")
        if topic_id and score is not None:
            per_topic.setdefault(topic_id, []).append(score)
    return seen, {t: sum(v) / len(v) for t, v in per_topic.items()}


def finished_resume_discussion(session_id: Any, user_id: int) -> Optional[int]:
    """`session_id` when it is this user's finished Resume Discussion that no Round 2 is
    linked to yet, else None -- what a Full Interview's Round 2 may be linked to."""
    if isinstance(session_id, bool) or not isinstance(session_id, int):
        return None
    found = db.session.scalar(select(InterviewSession.id).where(
        InterviewSession.id == session_id, InterviewSession.user_id == user_id,
        InterviewSession.session_type == SESSION_TYPE_RESUME_DISCUSSION,
        InterviewSession.status.in_((SESSION_COMPLETED, SESSION_TERMINATED))))
    if found is None:
        return None
    taken = db.session.scalar(select(InterviewSession.id).where(InterviewSession.linked_session_id == session_id))
    return None if taken is not None else found


def begin_tech_interview(user_id: int, interview: Any,
                         linked_session_id: Optional[int] = None) -> InterviewSession:
    session = _new_session(user_id, SESSION_TYPE_TECHNICAL, evaluator=TECH_INTERVIEW_EVALUATOR,
                           linked_session_id=linked_session_id)
    get_store().put(_tech_key(session.id), {"version": 0, "user_id": user_id, "state": None})
    save_tech_interview(session.id, interview)
    return session


@contextmanager
def tech_interview_lock(session_id: int) -> Iterator[None]:
    """Hold while loading, answering and saving one technical interview, so
    two requests for it can't overwrite each other (also across workers)."""
    with get_store().lock(_tech_key(session_id)):
        yield


def live_tech_interview(session_id: Any, user_id: int) -> Optional[tuple[InterviewSession, Any]]:
    """The user's in-progress question-bank interview and its live state:
    this process's cached object while the stored record is unchanged,
    otherwise rebuilt from the record (TechInterview.from_state)."""
    from tech_interview.session import TechInterview

    session = own_in_progress_technical_session(session_id, user_id)
    if session is None:
        return None
    record = get_store().get(_tech_key(session.id))
    if record is None or record["user_id"] != user_id or record["state"] is None:
        _tech_cache.drop(str(session.id))
        return None
    interview = _tech_cache.get(str(session.id), record["version"])
    if interview is None:
        interview = TechInterview.from_state(record["state"])
        _tech_cache.put(str(session.id), record["version"], interview)
    return session, interview


def save_tech_interview(session_id: int, interview: Any) -> None:
    """Store the interview's state after it changed (start, each answer)."""
    store = get_store()
    record = store.get(_tech_key(session_id))
    if record is None:   # finished, abandoned or deleted meanwhile
        return
    record["version"] += 1
    record["state"] = interview.to_state()
    store.put(_tech_key(session_id), record)
    _tech_cache.put(str(session_id), record["version"], interview)


def forget_tech_cache(session_id: int) -> None:
    """A request failed halfway: the cached interview may be half-updated while the stored
    record isn't, so the next request must rebuild it from the record."""
    _tech_cache.drop(str(session_id))


def record_tech_interview_turn(session: InterviewSession, record: dict, number: Optional[int] = None) -> None:
    """One closed main question (answer, follow-ups, grade) from TechInterview.submit.
    `number` is its place in the interview: a question whose turn was saved by a request
    that then failed is saved over, not twice."""
    number = number or len(session.turns) + 1
    existing = next((t for t in session.turns if t.turn_number == number), None)
    if existing is not None:
        existing.answer_text = record["answer"]
        _save_tech_record(existing, record)
        db.session.commit()
        return
    _add_turn(session, SessionTurn(
        turn_number=number,
        question_text=record["question"],
        category=record["topic"],
        family=record["subject"],
        reasoning_type=record["difficulty"],
        source_id=record["question_id"],
        answer_text=record["answer"],
        answered_at=utcnow(),
        overall_score=record["score"],
        grade=session_grade(record["score"]),
        evaluation=record,
    ))


def apply_tech_regrades(session: InterviewSession, interview: Any, regrades: dict[int, dict]) -> None:
    """Swap finished background LLM re-grades (tech_interview/llm_judge.py) into the
    interview's records (report + summary) and the saved turns. `regrades` maps the
    question index to llm_judge.blended(...)."""
    if not regrades:
        return
    turns = sorted(session.turns, key=lambda t: t.turn_number or 0)
    for index, regrade in regrades.items():
        if not 0 <= index < len(interview.records):
            continue
        record = interview.records[index]
        _regrade_tech_record(record, regrade)
        if index < len(turns) and (turns[index].evaluation or {}).get("question_id") == record["question_id"]:
            _save_tech_record(turns[index], record)
    db.session.commit()


def _regrade_tech_record(record: dict, regrade: dict) -> None:
    from tech_interview import llm_judge
    record["score"] = regrade["score"]
    record["llm_grade"] = regrade
    if "covered" not in regrade:
        return
    for key in ("covered", "partial", "missing"):   # the report's lists come from the re-grade
        record[key] = regrade[key]
    exchanges = [dict(e) for e in record.get("exchanges", [])]
    for i, e in enumerate(exchanges):
        llm = (regrade.get("followup_verdicts") or {}).get(str(i))
        if e.get("kind") == "followup" and llm is not None:
            e["fast_verdict"] = e.get("verdict")
            e["verdict"] = llm_judge.followup_verdict(e.get("verdict", "missing"), llm)
    record["exchanges"] = exchanges


def _save_tech_record(turn: SessionTurn, record: dict) -> None:
    turn.evaluation = dict(record)   # new dict, so the JSON column is marked dirty
    turn.overall_score = record["score"]
    turn.grade = session_grade(record["score"])


def finish_tech_interview(session: InterviewSession, summary: dict, attention_metrics: Any,
                          integrity: Any = None) -> int:
    """Returns how many answers the LLM is still re-grading (apply_late_regrades)."""
    clean = conversation_engine.sanitize_integrity(integrity)
    get_store().delete(_tech_key(session.id))
    _tech_cache.drop(str(session.id))
    _finish(session, SESSION_TERMINATED if clean["terminated"] else SESSION_COMPLETED,
            summary=summary, integrity=clean, attention_metrics=attention_metrics)
    from tech_interview import llm_judge
    late = llm_judge.pending(session.id)
    note_late_regrades(session, late)
    return len(late)


# ── Deletion ────────────────────────────────────────────────────────────────

def delete_session(session: InterviewSession) -> None:
    _drop_live_state({session.id})
    db.session.delete(session)
    db.session.commit()
