"""
Capstone Interview System - Flask API
Integrates with existing UI and all components
"""

from flask import Flask, request, jsonify, render_template
from sqlalchemy import text
from dotenv import load_dotenv
import os
import sys
import logging

# Must run before anything imports huggingface_hub / sentence_transformers.
import model_warmup
model_warmup.use_local_models_only()

import conversation_engine
import deployment_evaluator

# Load .env file (if it exists)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Startup note: GEMINI_API_KEY ────────────────────────────────────────────
# Post-Milestone-7-cutover: resume upload (`/api/classify-resume`) runs the
# deterministic Resume Intelligence Engine and does NOT require
# GEMINI_API_KEY. Gemini parsing remains in candidate_profile_generator.py
# only as a manual fallback (CAP_RESUME_PARSER=gemini), never
# reachable from a real request -- so an unset key here is expected in a
# normal deployment, not an error.
if not os.environ.get("GEMINI_API_KEY", "").strip():
    logger.info(
        "GEMINI_API_KEY not set -- fine for normal operation (resume "
        "parsing uses the deterministic engine); only needed for the "
        "legacy Gemini parser."
    )

# ── Startup wiring: production evaluator (trained model, falls back to
# HeuristicEvaluator automatically -- see deployment_evaluator.py) ──────────
deployment_evaluator.bootstrap_production_evaluator()

# The vendored MediaPipe/fonts in static/vendor are served by Flask using Python's mimetypes, which on
# Windows reads the registry; some machines map .mjs to text/plain, and browsers refuse to import an
# ES module with a non-JavaScript type (proctoring would then silently fall back to the CDN).
import mimetypes
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("font/woff2", ".woff2")

app = Flask(__name__, template_folder="templates", static_folder="static")
# Re-read templates from disk on each request instead of serving the copy Jinja
# compiled at startup, so a front-end edit (e.g. the typewriter speed in
# index.html) takes effect on the next page load without restarting the server.
# Negligible cost (a file stat per request); worth it for a dev/demo workflow.
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

# ── Accounts: SQLite database, login, profiles, resume storage ─────────────
# (see account_routes.py). Applies pending migrations on startup.
from account_routes import init_accounts
from flask_login import current_user
import live_store
import session_history
from session_routes import MAX_ANSWER_CHARS, sessions_bp
from speech_to_text import speech_bp
from database import db
from web_security import init_security, too_many
init_security(app)      # before the login guard below: a cross-site request is refused first
init_accounts(app)
app.register_blueprint(sessions_bp)
app.register_blueprint(speech_bp)

# With the default in-memory live store no live interview survives a restart,
# so any session the database still shows as in progress is now abandoned.
# With Redis (CAP_LIVE_STORE=redis) they survive and can be continued -- and
# other workers may be running them right now -- so nothing is abandoned here;
# idle ones are abandoned after session_history.STALE_AFTER instead.
with app.app_context():
    if live_store.is_shared():
        logger.info("Live interview state: shared store (%s); unfinished interviews are kept.",
                    live_store.get_store().name)
    else:
        _abandoned = session_history.abandon_all_open_sessions()
        if _abandoned:
            logger.info("Marked %d unfinished interview session(s) as abandoned after restart.", _abandoned)

# Every API route needs a logged-in user, except signing up and logging in.
# The page itself ("/") stays public -- it shows the login screen.
_PUBLIC_API_PATHS = {"/api/auth/login", "/api/auth/signup"}


@app.before_request
def _require_login_for_api():
    path = request.path
    if (path.startswith("/api/")
            and path not in _PUBLIC_API_PATHS
            and not current_user.is_authenticated):
        return jsonify({"error": "Please log in to continue."}), 401

# ═══════════════════════════════════════════════════════════════════════════
# WEB UI ROUTES
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def home():
    """Serve the web UI"""
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    """Is the process up? (Docker's health check: no dependencies, so a slow database
    doesn't restart the app.)"""
    return jsonify({"status": "ok"}), 200


@app.route("/health/ready", methods=["GET"])
def health_ready():
    """Can it run interviews? 503 when the database, live store or question bank can't be
    used. The local LLM is reported but optional: without it scores are the fast ones."""
    from tech_interview import llm_judge
    from tech_interview.bank import load_bank

    def works(check) -> bool:
        try:
            return bool(check())
        except Exception:
            logger.warning("readiness check failed", exc_info=True)
            return False

    def store_works():
        store = live_store.get_store()
        store.put("health:probe", {"ok": True}, ttl=10)
        return store.get("health:probe")

    checks = {
        "database": works(lambda: db.session.execute(text("SELECT 1")).scalar() == 1),
        "live_store": works(store_works),
        "question_bank": works(load_bank),
    }
    ready = all(checks.values())
    return jsonify({"status": "ready" if ready else "not ready", **checks,
                    "llm_regrade": works(llm_judge.enabled)}), 200 if ready else 503

# ── Candidate Profile sessions ───────────────────────────────────────────────
# Keyed by session: stores the full Candidate Profile generated by the
# deterministic Resume Intelligence Engine so downstream modules
# (discussion, interview, quiz) never need to re-parse the resume.
# Profile sessions: a resume's parsed Candidate Profile loaded for an
# interview, under a random session id. Kept in the live store (live_store.py)
# as {"profile", "user_id", "resume_id"}, so any worker can start the
# interview; expires with the other live state.

def _put_profile_session(session_id: str, profile: dict, user_id: int, resume_id: int) -> None:
    live_store.get_store().put(f"profile:{session_id}",
                               {"profile": profile, "user_id": user_id, "resume_id": resume_id})


def _profile_session(session_id: str) -> dict | None:
    return live_store.get_store().get(f"profile:{session_id}") if session_id else None


def _start_profile_session(resume) -> dict:
    """Put a saved resume's parsed Candidate Profile into the in-memory
    store the discussion/interview routes read, and return it in the exact
    format the frontend already expects (plus `session_id` and `resume`)."""
    import uuid

    from candidate_profile_generator import profile_to_frontend_format

    profile = resume.parsed_profile
    session_id = f"profile_{uuid.uuid4().hex[:12]}"
    _put_profile_session(session_id, profile, current_user.id, resume.id)

    result = profile_to_frontend_format(profile)
    result["session_id"] = session_id
    result["resume"] = resume.to_dict()
    logger.info("Candidate profile session %s from resume %s: domain=%s",
                session_id, resume.id, result.get("predicted_domain"))
    return result


@app.route("/api/classify-resume", methods=["POST"])
def classify_resume():
    """
    Upload a resume from the main page: it is parsed by the deterministic
    Resume Intelligence Engine (no LLM/API call) and saved to the user's
    account as their current resume -- so it is what they see next time,
    on any device -- then loaded for this session exactly like a saved
    resume (see `use_saved_resume`).

    Gemini-based parsing (`candidate_profile_generator.generate_candidate_
    profile`) still exists in that module as a manual fallback but is not
    reachable from here.
    """
    from account_routes import add_resume_for_user, uploads_exhausted
    from resume_store import ResumeUploadError

    if uploads_exhausted():
        return too_many("Too many resume uploads. Please try again later.")
    try:
        resume = add_resume_for_user(current_user, request.files.get("file"))
    except ResumeUploadError as e:
        logger.warning("Resume upload rejected: %s", e)
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"Resume classification error: {e}", exc_info=True)
        return jsonify({"error": "Your resume couldn't be read. Please try again or upload another file."}), 500
    return jsonify(_start_profile_session(resume)), 200


@app.route("/api/resumes/<int:resume_id>/use", methods=["POST"])
def use_saved_resume(resume_id):
    """Start from a resume already saved on the account (no upload, no
    re-parsing). Same response shape as /api/classify-resume."""
    from account_routes import own_resume

    resume = own_resume(resume_id)
    if resume is None:
        return jsonify({"error": "Resume not found."}), 404
    return jsonify(_start_profile_session(resume)), 200


@app.route("/api/candidate-profile/<session_id>", methods=["GET"])
def get_candidate_profile(session_id):
    """
    Retrieve a stored Candidate Profile by session ID (the user's own only).
    Downstream modules use this instead of re-parsing the resume.
    """
    record = _profile_session(session_id)
    if not record or record["user_id"] != current_user.id:
        return jsonify({"error": "Profile not found or session expired"}), 404
    return jsonify(record["profile"]), 200

# ═══════════════════════════════════════════════════════════════════════════
# RESUME DISCUSSION — CONVERSATION ENGINE (Phase 2 planning/realization,
# Phase 3 evaluation)
# ═══════════════════════════════════════════════════════════════════════════
#
# Round 1: Planner -> QuestionRealizer -> InterviewQuestion (conversation_engine.py),
# each answer graded by the active evaluator (evaluator_registry).

def _json_body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _text(data: dict, key: str) -> str:
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _failed(step: str, error: Exception):
    """The exception goes to the log only: its text can name files, SQL or resume content."""
    logger.error("Resume discussion v2 %s error: %s", step, error, exc_info=True)
    db.session.rollback()
    return jsonify({"error": "Something went wrong on the server. Please try again."}), 500


@app.route("/api/resume-discussion-v2/start", methods=["POST"])
def resume_discussion_v2_start():
    """Start a Phase 2 Conversation Engine session against a real,
    previously-generated Candidate Profile (the profile-session store the
    resume-upload flow fills)."""
    try:
        data = _json_body()
        profile_session_id = _text(data, "session_id")

        record = _profile_session(profile_session_id)
        profile = record["profile"] if record else None
        owner = (record["user_id"], record["resume_id"]) if record else None
        if not profile or owner is None or owner[0] != current_user.id:
            return jsonify({"error": "Candidate Profile not found. Upload a resume first."}), 404

        result, status = conversation_engine.start_conversation(profile, enable_adaptive_followups=True)
        if status == 200:
            # Saved to the user's session history from the first question on.
            session = session_history.begin_resume_discussion(
                result["conversation_id"], current_user.id, owner[1], result["question"],
            )
            result["saved_session_id"] = session.id   # Round 2 is linked to it (full interview)
        return jsonify(result), status

    except Exception as e:
        return _failed("start", e)


@app.route("/api/resume-discussion-v2/reply", methods=["POST"])
def resume_discussion_v2_reply():
    """Submit an answer and receive the next InterviewQuestion (which may be an adaptive
    follow-up on the same topic) plus that turn's evaluation. `turn_number` is the question
    being answered; sending the same answer again is then safe (the response is repeated,
    nothing is graded or saved twice)."""
    try:
        data = _json_body()
        conversation_id = _text(data, "session_id")
        # Same limit as Round 2. Past it, embedding and NLI over every sentence (and the
        # LLM's 4096-token context) cost minutes for text no spoken answer contains.
        answer = _text(data, "answer").strip()[:MAX_ANSWER_CHARS]
        turn_number = data.get("turn_number")
        if isinstance(turn_number, bool) or not isinstance(turn_number, int):
            turn_number = None
        if not session_history.owns_conversation(conversation_id, current_user.id):
            return jsonify({"error": "Invalid or expired conversation"}), 404

        result, status = conversation_engine.advance_conversation(conversation_id, answer, turn_number)
        if status == 200:
            session_history.record_resume_discussion_turn(conversation_id, answer, result, turn_number)
        return jsonify(result), status

    except Exception as e:
        return _failed("reply", e)


@app.route("/api/resume-discussion-v2/end", methods=["POST"])
def resume_discussion_v2_end():
    """End a conversation and return its summary: Phase 2's evaluation-free
    ConversationMemory fields, plus (Phase 3) the full Evaluation Ledger as
    a separate section -- see conversation_engine.end_conversation."""
    try:
        data = _json_body()
        conversation_id = _text(data, "session_id")
        if not session_history.owns_conversation(conversation_id, current_user.id):
            return jsonify({"error": "Invalid or expired conversation"}), 404

        result, status = conversation_engine.end_conversation(
            conversation_id, integrity=data.get("integrity"), wait_for_regrades=True,
        )
        if status == 200:
            session_history.finish_resume_discussion(conversation_id, result, data.get("attention_metrics"))
        return jsonify(result), status

    except Exception as e:
        return _failed("end", e)


# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # The local LLM (Ollama) is required: it measurably improves résumé-answer grading.
    # Checked before serving so a missing install fails loudly with instructions instead
    # of silently grading worse; `python install.py` sets it up. CAP_ALLOW_NO_LLM=1 starts
    # without it (fast scores only) on machines that can't run it.
    from llm_requirement import LLMNotReady, ensure_llm_ready
    try:
        ensure_llm_ready()
    except LLMNotReady as e:
        print(f"\nCannot start: {e}\n", file=sys.stderr)
        sys.exit(1)
    logger.info("Models: %s", "local cache only (no update checks)" if os.environ.get("HF_HUB_OFFLINE") == "1"
                else "may download / check huggingface.co")
    # Load every model now, in the background, so no user action waits for one.
    model_warmup.start_background_warmup()
    logger.info("Open your browser: http://localhost:5000")
    app.run(debug=False, port=5000, threaded=True, use_reloader=False)
