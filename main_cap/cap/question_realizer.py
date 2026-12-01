"""
Question Realizer — Phase 2 of ResumeDiscussion_v2 (Chapter 12).

Consumes ONLY a QuestionSpecification, ConversationMemory, and (for
follow-ups) an explicit angle/focus hint, and produces an InterviewQuestion.
It NEVER decides what to ask — that is the Planner's job (Chapter 10),
completely untouched here. Its only responsibility is phrasing: choosing a
family (via discussion_policy.py), choosing a non-repeating phrasing
variant within that family (deterministically — no `random`), choosing a
transition, and assembling the final `InterviewQuestion`.

This module is a pure function with respect to state: `realize()` and
`realize_followup()` never mutate `ConversationMemory` themselves — the
caller is responsible for calling `ConversationMemory.record_turn(...)`
after presenting the question, mirroring how `Planner.plan_next()` is
read-only and `Planner.advance()` is the explicit follow-up call (Chapter 9,
Phase 1's Planner/TopicPool split of read vs. mutate).

DETERMINISM (Phase 2, Section 4): every choice this module makes — family,
phrasing variant, transition, follow-up angle — is a pure function of the
QuestionSpecification's own id, its content, and ConversationMemory's
recorded history. No `random` module anywhere in this file. Variant
selection uses `zlib.crc32`, NOT Python's built-in `hash()` — `hash()` on
strings is salted per-process (PYTHONHASHSEED) and would make the exact
same session replay produce different wording on a different run, which
would violate Section 4's "same interview replay should always produce
identical output."
"""

from __future__ import annotations

import re
import zlib
from typing import Optional

import discussion_policy
from conversation_memory import ConversationMemory
from interview_question import InterviewQuestion
from question_families import PhrasingContext, ReasoningType, family_requires_short_seed, get_family
from question_specification import QuestionCategory, QuestionSpecification


def _stable_index(*parts: str, modulus: int) -> int:
    """A deterministic, process-independent index derived from `parts` —
    unlike `hash()`, `zlib.crc32` is not salted, so this produces the same
    value every run, on every machine, forever (the exact guarantee Section
    4's "same replay -> identical output" requirement needs)."""
    if modulus <= 0:
        return 0
    digest = zlib.crc32("::".join(parts).encode("utf-8"))
    return digest % modulus


def _build_context(spec: QuestionSpecification) -> PhrasingContext:
    grounding = spec.grounding
    if grounding.project is not None:
        return PhrasingContext(
            category=spec.category, text_seed=spec.text_seed,
            title=grounding.project.title, technologies=grounding.project.technologies,
            role="", company="", certification_name="", source_id=spec.source_id,
            text_seed_is_sentence=spec.text_seed_is_sentence,
        )
    if grounding.experience is not None:
        return PhrasingContext(
            category=spec.category, text_seed=spec.text_seed,
            title="", technologies=(), role=grounding.experience.role,
            company=grounding.experience.company, certification_name="",
            source_id=spec.source_id, text_seed_is_sentence=spec.text_seed_is_sentence,
        )
    return PhrasingContext(
        category=spec.category, text_seed=spec.text_seed,
        title="", technologies=(), role="", company="",
        certification_name=grounding.certification.name, source_id=spec.source_id,
        text_seed_is_sentence=spec.text_seed_is_sentence,
    )


def _project_reference(spec: QuestionSpecification) -> Optional[str]:
    return spec.grounding.project.title if spec.grounding.project is not None else None


# ═════════════════════════════════════════════════════════════════════════════
# Evidence-specific seed realization (product-quality fix, investigation
# Phase 1) — see module-level note below `realize()` for the full rationale.
# ═════════════════════════════════════════════════════════════════════════════

# A verbatim-rendered seed is recorded with this `family` value rather than
# a real, registered question_families.py name — it is intentionally NEVER
# passed to `question_families.register_family`, so it can never be chosen
# by `discussion_policy.select_family`'s own arc/registry logic, never
# appears in `families_for_category`, and never collides with a real
# family for `family_already_used_for_source`/`is_family_recently_used`
# bookkeeping (those checks are about phrasing-ANGLE repetition, which does
# not apply to a one-off, seed-specific sentence).
_SEED_VERBATIM_FAMILY = "interview_seed"

# seed_synthesis.py's five template families (metric_probe, tradeoff_probe,
# tech_probe, integration_probe, concept_probe) are not distinguishable by
# the time their output reaches here — CandidateProfile.projects[].
# interview_seeds is a plain list[str] (Chapter 8 schema), so the
# originating family is already lost. Every one of those five templates is
# an "explain/justify a concrete technical choice or fact" question, so a
# single constant reasoning type is an honest, if coarse, description —
# consistent with InterviewQuestion.reasoning_type's own documented
# contract ("derived from family, never independently chosen": here it's
# derived from THIS family, `_SEED_VERBATIM_FAMILY`, same as any other).
_SEED_VERBATIM_REASONING_TYPE = ReasoningType.APPLICATION

# Below this many characters, a "seed" is too degenerate to be worth
# rendering verbatim (e.g. a stray "?" or a single word) — deterministic,
# no ML, just a minimum-shape sanity floor. seed_synthesis.py's own
# shortest real template output ("Why did you use X in this project?" for
# a one-character tech name) is comfortably above this.
_MIN_VERBATIM_SEED_LENGTH = 12


def _is_candidate_facing_question_seed(spec: QuestionSpecification) -> bool:
    """True only when `spec.text_seed` is safe and appropriate to present
    to the candidate EXACTLY AS WRITTEN, with no family-template wrapping.

    Deliberately conservative — every condition here is a real signal
    already produced by an existing, reviewed system, never a new
    heuristic invented for this check:

    - `text_seed_is_sentence` is TopicPool's own explicit signal (Fix #2,
      see question_specification.py) that this text_seed is a complete,
      already-composed question sentence — set ONLY for units built from
      a project's `interview_seeds` (topic_pool.py's Priority-1 loop),
      themselves produced entirely by seed_synthesis.py's deterministic,
      evidence-grounded templates (metric_probe/tradeoff_probe/tech_probe/
      integration_probe/concept_probe) from resume_engine's own extracted
      technologies/concepts/metrics/comparison-language — never invented,
      never LLM-generated. Any OTHER text_seed (e.g. SKILL_IN_CONTEXT's
      bare technology name) has this flag False and is correctly rejected
      here.
    - Non-empty after stripping.
    - Ends in "?" — every one of seed_synthesis.py's five templates
      produces a sentence ending in "?"; a seed that doesn't is not
      trusted here even if `text_seed_is_sentence` is set, since it can no
      longer be confirmed to be phrased as a question.
    - At least `_MIN_VERBATIM_SEED_LENGTH` characters, ruling out a
      degenerate near-empty string.

    Grounding is automatic, not a separate check: this is `spec.text_seed`
    — a field that already went through TopicPool's traceability-validated
    construction — never any other text, so nothing here can surface an
    invented technology, metric, or claim.
    """
    if not spec.text_seed_is_sentence:
        return False
    seed = (spec.text_seed or "").strip()
    if len(seed) < _MIN_VERBATIM_SEED_LENGTH:
        return False
    if not seed.endswith("?"):
        return False
    return True


def _select_variant_index(spec: QuestionSpecification, family: str, variant_count: int,
                           memory: ConversationMemory) -> int:
    """Deterministic base index from (spec id, family), flipped to the
    other variant if it would exactly repeat the immediately preceding
    phrasing style — the Phase 1 pattern (Chapter 12.4's style rotation),
    applied at the variant level instead of the family level."""
    idx = _stable_index(spec.id, family, modulus=variant_count)
    if memory.last_phrasing_style() == (family, idx) and variant_count > 1:
        idx = (idx + 1) % variant_count
    return idx


def _render(spec: QuestionSpecification, family: str, memory: ConversationMemory) -> tuple[str, int]:
    definition = get_family(family)
    ctx = _build_context(spec)
    variant_idx = _select_variant_index(spec, family, len(definition.phrasing_variants), memory)
    text = definition.phrasing_variants[variant_idx](ctx)
    return text, variant_idx


_TITLE_CUT_RE = re.compile(r"\s+[—–-]\s+|\s*[:|(]")


def _short_project_name(title: str) -> str:
    """The name part of a project title: "Patient OS v2 — Multi-Source Health
    AI Copilot" -> "Patient OS v2"; capped at 6 words."""
    name = _TITLE_CUT_RE.split(title or "", maxsplit=1)[0].strip()
    return " ".join(name.split()[:6])


def _name_the_project(seed: str, spec: QuestionSpecification) -> str:
    """seed_synthesis writes seeds as "... in this project?". Once questions
    move between projects, "this project" no longer says which one ("Why did
    you use Python in this project?" asked about two projects reads as the
    same question twice), so name it: "... in FairEdge Data Agent?"."""
    project = spec.grounding.project
    name = _short_project_name(project.title) if project is not None else ""
    if not name:
        return seed
    return re.sub(r"\bthis project\b", name, seed, count=1)


def realize(spec: QuestionSpecification, memory: ConversationMemory,
            turn_number: int) -> tuple[InterviewQuestion, int]:
    """Realize a fresh (non-follow-up) turn for `spec`. Returns the
    InterviewQuestion and its variant index; the caller must call `memory.record_turn(question,
    variant_index)` afterward — this function does not mutate memory.

    Evidence-specific seed realization (product-quality fix): a validated
    candidate-facing seed (`_is_candidate_facing_question_seed`) is
    rendered VERBATIM instead of being routed through a generic family —
    this is what stops seed_synthesis.py's specific, evidence-grounded
    questions ("Why did you use Docker in this project?", "You mentioned
    '40% faster' — how was that measured?") from being silently discarded
    in favor of a generic architecture/deployment/scaling/failures
    template (investigation finding: `_seed_clause` previously discarded
    `text_seed` whenever `text_seed_is_sentence` was True, replacing it
    with the generic fallback "your approach").

    The one deliberate exception: the very FIRST turn on a source_id keeps
    using the "overview" family exactly as before, even when a valid seed
    exists — this is discussion_policy.py's own documented, pre-existing
    narrative-flow decision (a project's first-ever mention should sound
    like an opening overview, Chapter 12 Section 6), untouched by this fix.
    Every existing family/template remains the fallback for every other
    case: no valid seed, an unsafe/non-question seed, SKILL_IN_CONTEXT
    (never sentence-shaped), EXPERIENCE, CERTIFICATION, and PROJECT_OVERVIEW.
    """
    is_first_touch_on_source = memory.times_source_touched(spec.source_id) == 0
    # Integration fix: never two verbatim seed questions back to back -- a run
    # of "Why did you use X in ...?" reads as a checklist; alternating with the
    # family templates keeps the conversation varied.
    previous_was_seed = memory.last_family() == _SEED_VERBATIM_FAMILY
    use_verbatim_seed = (_is_candidate_facing_question_seed(spec) and not is_first_touch_on_source
                         and not previous_was_seed)

    if use_verbatim_seed:
        family = _SEED_VERBATIM_FAMILY
        text = _name_the_project(spec.text_seed.strip(), spec)
        reasoning_type = _SEED_VERBATIM_REASONING_TYPE
        variant_idx = 0
    else:
        family = discussion_policy.select_family(spec, memory)
        text, variant_idx = _render(spec, family, memory)
        reasoning_type = get_family(family).reasoning_type

    transition = discussion_policy.select_transition(spec, memory)
    full_text = f"{transition}{text}" if transition else text

    question = InterviewQuestion(
        question_text=full_text,
        transition_text=transition,
        specification=spec,
        family=family,
        reasoning_type=reasoning_type,
        project_reference=_project_reference(spec),
        is_followup=False,
        turn_number=turn_number,
        metadata=(
            ("category", spec.category.value),
            ("source_type", spec.source_type.value),
            ("source_id", spec.source_id),
        ),
    )
    return question, variant_idx


# ═════════════════════════════════════════════════════════════════════════════
# Follow-up infrastructure (Chapter 17 / Phase 2, Section 7)
# ═════════════════════════════════════════════════════════════════════════════
#
# INFRASTRUCTURE ONLY: this module never decides WHEN a follow-up should
# happen — that decision requires evaluating the candidate's answer, which
# is the Adaptive Controller's job (Chapter 18), explicitly out of scope
# for Phase 2. `realize_followup` is a pure function a later phase calls
# once it has already decided a follow-up is warranted; nothing in Phase 2's
# own conversation loop calls it automatically.

_FOLLOWUP_ANGLE_FAMILY = {
    # Angles that map directly onto an existing registered family (Section
    # 7's list overlaps heavily with question_families.py's families).
    "tradeoff_probing": "tradeoffs",
    "design_justification": "decision_making",
    "debugging_decisions": "debugging",
    "ownership": "ownership",
    "reflection": "reflection",
}

_FOLLOWUP_TEMPLATES: dict[str, tuple] = {
    # Angles with no direct family equivalent get their own tiny templates,
    # grounded ONLY in the specification's own text_seed/source_id — never
    # an invented detail (Chapter 17: "never invented").
    "clarification": (
        lambda ctx, focus: f"Could you clarify what you mean by {focus}?",
        lambda ctx, focus: f"When you say {focus}, what exactly does that involve?",
    ),
    "more_detail": (
        lambda ctx, focus: f"Can you go a bit deeper on {focus}?",
        lambda ctx, focus: f"What more can you tell me about {focus}?",
    ),
    "alternative_approaches": (
        lambda ctx, focus: f"Was there another way you could have approached {focus}?",
        lambda ctx, focus: f"What's an alternative you considered for {focus}, and why didn't you use it?",
    ),
}

FOLLOWUP_ANGLES: tuple[str, ...] = tuple(sorted(
    set(_FOLLOWUP_ANGLE_FAMILY) | set(_FOLLOWUP_TEMPLATES)
))

# Phase 5 follow-up fix (session handover): an angle mapped to a
# registered family (_FOLLOWUP_ANGLE_FAMILY) is structurally renderable
# for any category that family's own `applicable_categories` lists --
# but "structurally renderable" and "evidence-appropriate" are different
# questions. "tradeoff_probing" -> "tradeoffs" is still formally
# applicable to SKILL_IN_CONTEXT (the template renders fine for a bare
# technology name), yet SKILL_IN_CONTEXT's only evidence is that bare
# name co-occurring somewhere in a project's text -- no comparison
# language, no per-technology decision signal -- exactly the gap
# discussion_policy._ARC[SKILL_IN_CONTEXT] was already fixed to avoid for
# FRESH turns (Phase 5). This follow-up path is a second, independent
# selection mechanism that fix never touched, and it reproduces the
# identical bug (confirmed live: `realize_followup(linux_spec, ...,
# angle="tradeoff_probing")` still produced "What tradeoffs did you
# weigh around Linux in AI SOC Analyst?"). A narrow, evidenced exclusion
# -- NOT a global disable: "tradeoff_probing" remains fully selectable
# for every other category (PROJECT_DEEP_DIVE in particular, where
# seed_synthesis.py's own tradeoff_probe precondition already governs
# whether real evidence exists).
_FOLLOWUP_ANGLE_CATEGORY_EXCLUSIONS: dict[str, frozenset[QuestionCategory]] = {
    "tradeoff_probing": frozenset({QuestionCategory.SKILL_IN_CONTEXT}),
}


def _angle_available(angle: str, spec: QuestionSpecification) -> bool:
    """An angle is available for `spec` unless excluded by category (Phase
    5, _FOLLOWUP_ANGLE_CATEGORY_EXCLUSIONS -- evidence-appropriateness) or,
    Fix #2 (seed-substitution investigation), the angle maps onto a family
    that requires a short clause (question_families.family_requires_short_
    seed) while spec.text_seed_is_sentence is True. `realize_followup`
    confirmed live: `_FOLLOWUP_ANGLE_FAMILY`-mapped angles reach
    `question_families._seed_clause` through the exact same `_render()`
    fresh turns use (`realize()` and `realize_followup` share it), so a
    sentence-shaped text_seed can reach these families via a follow-up too
    -- the identical exclusion is required here, not just in
    discussion_policy.select_family."""
    if spec.category in _FOLLOWUP_ANGLE_CATEGORY_EXCLUSIONS.get(angle, frozenset()):
        return False
    mapped_family = _FOLLOWUP_ANGLE_FAMILY.get(angle)
    if spec.text_seed_is_sentence and mapped_family is not None and family_requires_short_seed(mapped_family):
        return False
    return True


def _followup_focus(spec: QuestionSpecification, focus_hint: Optional[str]) -> str:
    """The subject a follow-up is actually about — Phase 3's evaluator hint
    if supplied, otherwise the current specification's own seed/subject,
    never invented (Chapter 17).

    Fix #2 (seed-substitution investigation): `_FOLLOWUP_TEMPLATES`'
    angles ("clarification", "more_detail", "alternative_approaches") embed
    this return value the same way question_families._seed_clause embeds
    text_seed ("Could you clarify what you mean by {focus}?") -- the
    identical garbling risk, through a DIFFERENT function, if
    spec.text_seed_is_sentence and no explicit focus_hint was supplied.
    These angles have no registered-family equivalent for
    discussion_policy/family_requires_short_seed to exclude, so the guard
    lives here directly, mirroring _seed_clause's own fallback."""
    if focus_hint:
        return focus_hint
    if spec.text_seed_is_sentence:
        return "that part of your work"
    if spec.text_seed:
        return spec.text_seed.rstrip("?.").strip()
    return "that part of your work"


def select_followup_angle(spec: QuestionSpecification, memory: ConversationMemory,
                           followups_used_on_this_spec: int) -> str:
    """Deterministically pick a follow-up angle, rotating so consecutive
    follow-ups on the same spec don't repeat an angle, and preferring one
    not used in the immediately preceding turn overall. Restricted to
    angles available for `spec.category` (see
    _FOLLOWUP_ANGLE_CATEGORY_EXCLUSIONS) before any of that -- an
    unavailable angle is never a candidate in the first place, not
    filtered out after the fact."""
    available = tuple(a for a in FOLLOWUP_ANGLES if _angle_available(a, spec))
    if not available:  # pragma: no cover - defensive; template-only angles are always available
        available = FOLLOWUP_ANGLES
    idx = _stable_index(spec.id, str(followups_used_on_this_spec), modulus=len(available))
    angle = available[idx]
    if angle == memory.last_family() and len(available) > 1:
        angle = available[(idx + 1) % len(available)]
    return angle


def realize_followup(
    spec: QuestionSpecification,
    memory: ConversationMemory,
    turn_number: int,
    followups_used_on_this_spec: int = 0,
    angle: Optional[str] = None,
    focus_hint: Optional[str] = None,
) -> tuple[InterviewQuestion, int]:
    """Realize a follow-up turn for `spec`, staying on the SAME unit
    (Chapter 17: a follow-up is a continuation, not a new topic — the
    caller keeps using the same `spec`, there is no new specification)."""
    chosen_angle = angle or select_followup_angle(spec, memory, followups_used_on_this_spec)
    if not _angle_available(chosen_angle, spec):
        # An explicitly-requested angle (a future caller, not
        # select_followup_angle's own deterministic pick) is unavailable
        # for this category -- e.g. "tradeoff_probing" on a
        # SKILL_IN_CONTEXT spec. Never render an evidence-unsupported
        # question just because a caller asked for it explicitly; fall
        # back to the same deterministic, category-aware selection
        # everything else uses.
        chosen_angle = select_followup_angle(spec, memory, followups_used_on_this_spec)
    focus = _followup_focus(spec, focus_hint)
    ctx = _build_context(spec)

    if chosen_angle in _FOLLOWUP_ANGLE_FAMILY:
        family = _FOLLOWUP_ANGLE_FAMILY[chosen_angle]
        text, variant_idx = _render(spec, family, memory)
        reasoning_type = get_family(family).reasoning_type
    else:
        variants = _FOLLOWUP_TEMPLATES[chosen_angle]
        variant_idx = _stable_index(spec.id, chosen_angle, modulus=len(variants))
        text = variants[variant_idx](ctx, focus)
        # Follow-up-only angles don't map to a registered family; Recall is
        # the neutral default reasoning type for a plain clarifying ask.
        reasoning_type = ReasoningType.RECALL

    transition = ""  # a follow-up continues the same topic — no transition needed
    question = InterviewQuestion(
        question_text=text,
        transition_text=transition,
        specification=spec,
        family=chosen_angle,
        reasoning_type=reasoning_type,
        project_reference=_project_reference(spec),
        is_followup=True,
        turn_number=turn_number,
        metadata=(
            ("category", spec.category.value),
            ("source_type", spec.source_type.value),
            ("source_id", spec.source_id),
            ("followup_angle", chosen_angle),
        ),
    )
    return question, variant_idx
