"""
Session history API — the logged-in user's past and current interviews.

    GET    /api/insights                          home page: stats, score trend, "Focus next"
    GET    /api/sessions                         list, newest first (?type=resume_discussion|technical)
    GET    /api/sessions/<id>                     one session with every turn (question, answer, evaluation)
    DELETE /api/sessions/<id>

Question-bank Technical Interview (tech_interview/):
    GET    /api/tech-interview/options            subjects and lengths a practice round can use
    POST   /api/tech-interview/start              {mode: standalone | round2 (8 questions)}
                                                  standalone: optional length (default 10), subjects,
                                                  topics (weak topics to ask first)
                                                  round2: optional round1_session_id (links the two)
    POST   /api/tech-interview/<id>/answer        {answer, step?} -> next prompt (question, clarification
                                                  or follow-up); scores are not shown until the end
    POST   /api/tech-interview/<id>/end           {attention_metrics, integrity} -> report

Resume Discussion sessions are started/recorded/finished by the
/api/resume-discussion-v2/* routes in app.py (see session_history.py).
Another user's session id answers 404, never 403.
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request
from flask_login import current_user, login_required
from sqlalchemy import select

import conversation_engine
import insights
import session_history
from tech_interview import llm_judge
from tech_interview.bank import SUBJECT_LABELS, load_bank
from tech_interview.selector import select_questions
from tech_interview.session import TechInterview
from database import db
from models import SESSION_TYPE_RESUME_DISCUSSION, SESSION_TYPE_TECHNICAL, InterviewSession

sessions_bp = Blueprint("sessions", __name__)

_SESSION_TYPES = {SESSION_TYPE_RESUME_DISCUSSION, SESSION_TYPE_TECHNICAL}


def _own_session(session_id: int) -> InterviewSession | None:
    return db.session.scalar(select(InterviewSession).where(
        InterviewSession.id == session_id, InterviewSession.user_id == current_user.id,
    ))


@sessions_bp.get("/api/sessions")
@login_required
def list_sessions():
    session_history.abandon_stale_sessions(current_user.id)
    session_history.apply_late_regrades(current_user.id)
    query = select(InterviewSession).where(InterviewSession.user_id == current_user.id)
    session_type = request.args.get("type")
    if session_type:
        if session_type not in _SESSION_TYPES:
            return jsonify({"error": f"Unknown session type '{session_type}'."}), 400
        query = query.where(InterviewSession.session_type == session_type)
    sessions = db.session.scalars(query.order_by(InterviewSession.started_at.desc(), InterviewSession.id.desc()))
    return jsonify({"sessions": [s.to_dict() for s in sessions]}), 200


@sessions_bp.get("/api/insights")
@login_required
def get_insights():
    """Home page: stats, score trend, and "Focus next" (insights.py)."""
    session_history.abandon_stale_sessions(current_user.id)
    session_history.apply_late_regrades(current_user.id)
    return jsonify(insights.build_insights(current_user.id)), 200


@sessions_bp.get("/api/sessions/<int:session_id>")
@login_required
def get_session(session_id: int):
    session = _own_session(session_id)
    if session is None:
        return jsonify({"error": "Session not found."}), 404
    session_history.apply_late_regrades(current_user.id)
    data = session.to_dict(include_turns=True)
    # the other half of a Full Interview, whichever half this is
    other = (_own_session(session.linked_session_id) if session.linked_session_id is not None
             else db.session.scalar(select(InterviewSession).where(
                 InterviewSession.linked_session_id == session.id, InterviewSession.user_id == current_user.id)))
    data["linked_session"] = None if other is None else {
        "id": other.id, "session_type": other.session_type, "status": other.status,
        "overall_score": other.overall_score, "overall_grade": other.overall_grade}
    return jsonify({"session": data}), 200


@sessions_bp.delete("/api/sessions/<int:session_id>")
@login_required
def delete_session(session_id: int):
    session = _own_session(session_id)
    if session is None:
        return jsonify({"error": "Session not found."}), 404
    session_history.delete_session(session)
    return jsonify({"status": "deleted"}), 200


# ── Question-bank Technical Interview ───────────────────────────────────────

TECH_INTERVIEW_LENGTHS = {"standalone": 10, "round2": 8}
PRACTICE_LENGTHS = (5, 10, 15)      # what a standalone round may be set to
MAX_FOCUS_TOPICS = 10
MAX_ANSWER_CHARS = 5000


def _report(session: InterviewSession, interview: TechInterview) -> dict:
    """Shown once the interview ends: per-question scores, what was covered
    and missed, and the reference answer."""
    return {"session": session.to_dict(), "summary": interview.summary(),
            "questions": [{k: r[k] for k in ("number", "subject_label", "topic", "difficulty", "question",
                                             "answer", "score", "covered", "partial", "missing",
                                             "exchanges", "reference_answer")}
                          for r in ({**r, "number": i + 1} for i, r in enumerate(interview.records))]}


@sessions_bp.get("/api/tech-interview/options")
@login_required
def tech_interview_options():
    counts: dict[str, int] = {}
    for q in load_bank():
        counts[q.subject] = counts.get(q.subject, 0) + 1
    return jsonify({"subjects": [{"id": s, "label": SUBJECT_LABELS.get(s, s.upper()), "questions": n}
                                 for s, n in sorted(counts.items())],
                    "lengths": list(PRACTICE_LENGTHS), "default_length": TECH_INTERVIEW_LENGTHS["standalone"]}), 200


def _practice_options(data: dict, bank) -> tuple[dict, str | None]:
    """(selector arguments, error) for a standalone round. Unknown topics are ignored (a
    bank change must not break a saved "Focus next" button); bad subjects are an error."""
    length = data.get("length", TECH_INTERVIEW_LENGTHS["standalone"])
    if isinstance(length, bool) or length not in PRACTICE_LENGTHS:
        return {}, f"length must be one of {', '.join(map(str, PRACTICE_LENGTHS))}."
    subjects = data.get("subjects") or []
    known = {q.subject for q in bank}
    if not isinstance(subjects, list) or any(not isinstance(s, str) or s not in known for s in subjects):
        return {}, "subjects must be a list of question-bank subjects."
    topics = data.get("topics") or []
    if not isinstance(topics, list):
        return {}, "topics must be a list."
    topics = [t for t in topics if isinstance(t, str)][:MAX_FOCUS_TOPICS]
    return {"n": length, "subjects": subjects, "focus_topics": topics}, None


@sessions_bp.post("/api/tech-interview/start")
@login_required
def start_tech_interview():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "standalone")
    if mode not in TECH_INTERVIEW_LENGTHS:
        return jsonify({"error": f"Unknown mode '{mode}'."}), 400
    bank = load_bank()
    if not bank:
        return jsonify({"error": "The question bank is not available."}), 503
    options, linked = {"n": TECH_INTERVIEW_LENGTHS[mode]}, None
    if mode == "standalone":
        options, error = _practice_options(data, bank)
        if error:
            return jsonify({"error": error}), 400
    else:
        linked = session_history.finished_resume_discussion(data.get("round1_session_id"), current_user.id)
    seen, topic_scores = session_history.technical_history(current_user.id)
    questions = select_questions(bank, seen_ids=seen, topic_scores=topic_scores, **options)
    if not questions:
        return jsonify({"error": "No questions are available for that choice."}), 503
    interview = TechInterview(questions, mode=mode)
    session = session_history.begin_tech_interview(current_user.id, interview, linked_session_id=linked)
    return jsonify({"session": session.to_dict(), "prompt": interview.prompt()}), 201


@sessions_bp.post("/api/tech-interview/<int:session_id>/answer")
@login_required
def answer_tech_interview(session_id: int):
    data = request.get_json(silent=True) or {}
    answer, step = data.get("answer"), data.get("step")
    with session_history.tech_interview_lock(session_id):
        live = session_history.live_tech_interview(session_id, current_user.id)
        if live is None:
            return jsonify({"error": "Interview not found or already finished."}), 404
        session, interview = live
        # `step` is the one sent with the prompt being answered. An answer that arrives
        # twice (the connection dropped after the first copy was graded) gets the current
        # prompt back; without this it was graded as the answer to the next question.
        if isinstance(step, int) and not isinstance(step, bool) and step != interview.step:
            if step != interview.step - 1:
                return jsonify({"error": "That answer was for an earlier question.",
                                "prompt": interview.prompt()}), 409
            return jsonify({"prompt": interview.prompt(), "finished": interview.finished,
                            "questions_answered": len(interview.records), "repeated": True}), 200
        if interview.finished:
            return jsonify({"error": "All questions are answered; end the interview."}), 409
        if not isinstance(answer, str):
            return jsonify({"error": "'answer' must be a string."}), 400
        try:
            result = interview.submit(answer[:MAX_ANSWER_CHARS])
            if result["record"] is not None:
                index = len(interview.records) - 1
                session_history.record_tech_interview_turn(session, result["record"], index + 1)
            session_history.save_tech_interview(session.id, interview)
        except Exception:
            session_history.forget_tech_cache(session_id)
            raise
        if result["record"] is not None:   # background LLM re-grade (tech_interview/llm_judge.py)
            llm_judge.queue(session_id, index, interview.questions[index], result["record"])
    return jsonify({"prompt": result["prompt"], "finished": result["finished"],
                    "questions_answered": len(interview.records)}), 200


@sessions_bp.post("/api/tech-interview/<int:session_id>/end")
@login_required
def end_tech_interview(session_id: int):
    """Ends the interview (early or after the last question) and returns the report."""
    data = request.get_json(silent=True) or {}
    with session_history.tech_interview_lock(session_id):
        live = session_history.live_tech_interview(session_id, current_user.id)
        if live is None:
            return jsonify({"error": "Interview not found or already finished."}), 404
        session, interview = live
        regrades = llm_judge.collect(session.id, len(interview.records), conversation_engine.REGRADE_WAIT_SECONDS)
        session_history.apply_tech_regrades(session, interview, regrades)
        late = session_history.finish_tech_interview(session, interview.summary(),
                                                     data.get("attention_metrics"), data.get("integrity"))
    return jsonify({**_report(session, interview), "pending_regrades": late}), 200
