# 12 — Gotchas, doc drift, small issues (as of 99bdba9)

The items below are still open; most docstring drift, the answer cap, CSRF, linked rounds and the log growth were fixed 2026-12-01.

## Stale docstrings / docs (trust the code)
- `deployment_evaluator.py` lower docstring still describes the Hybrid wiring as the main path.
- `deployed_model_overall_single_v5_1088/README.md` references `deployed_model_overall_single_v3/` and `deployed_model_a2/` rollback tiers that no longer exist.
- `docs/architecture/ResumeDiscussion_v2.md` describes v1 behaviour (random jitter, 12/20 questions, SBERT dedup). `Experiment4_TrackB_APIFree.md` says "pilot only".
- Liveness: doc says head-turn only — correct; the blink code is still present but disabled (`index.html` ~6933).

## Behaviour traps
- **Bank is `lru_cache`d** → restart the app after editing `question_bank/*.json`.
- **Changing Round 1 planning/phrasing** breaks replay of in-flight conversations in Redis (they get dropped → 404); harmless after the 2 h TTL.
- `/api/resume-discussion-v2/reply|end` take the conversation id under the key `session_id`.
- Two grade scales: per-turn (.90/.75/.55/.30) vs session/report (.80/.60/.40/.25).
- Abandoning cancels queued re-grades; one already running still writes an orphan `regrade:*` / `techregrade:*` key that expires after 2 h.
- `evaluator_registry` is a module-global dict (not thread-safe; same name overwrites).
- Proctoring/integrity are client-side; backend only sanitises what the client sends.
- CSRF protection = SameSite=Lax + `web_security` refusing cross-site changes (no tokens); no email verification.
- Login cookies carry a password stamp: changing the password (or a cookie from before 2026-12-01) means logging in again.
- Playwright/`eval`-style tools hit the CSP (`script-src` has no `unsafe-eval`); use `page.evaluate`, not `wait_for_function`.
- `parser_tests/resumes/` contains real resumes (PII) in git.
- `CAP_RESUME_PARSER=gemini` is never consulted by `app.py`.
- Windows console: printing docstrings with non-ASCII chars needs `python -X utf8`.

## Known limits worth remembering
- Round 2 live move-on decision uses the fast grader only (66% on fresh); LLM blend only affects the final report.
- NLI grader checks that points are *stated*, not that facts are right; strict on short informal answers.
- 29/279 topics have no bank question; hard questions mostly held back (25 curated hard).
- Round 1 DeBERTa scores track length; evidence evaluator avoids that but can't verify correctness without the LLM.
