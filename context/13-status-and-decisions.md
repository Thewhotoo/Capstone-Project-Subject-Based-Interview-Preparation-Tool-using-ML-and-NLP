# 13 — Current status, decisions, open work (as of 2026-12-01, main = `4d2c898`)

## State right now
- main is clean, pushed, CI green at `99bdba9`. Local == GitHub main.
- Mayuran's branch (`maburan-new`) is fully merged; he should `git pull` main before new work.
- Test run (from `main_cap/cap`, `python -m pytest -q`): **1,898 passed, 22 skipped** (1,429 collected outside
  `resume_engine/tests` + 491 inside). slide_rag: 19. JS: 11 files.
- Ollama on this laptop has `qwen3:8b` and `qwen3:4b`; RTX 5050 8 GB runs 8b "100% GPU".
- Docker image builds and runs (CPU-only torch inside the container → NLI/MiniLM/Whisper on CPU there;
  `python app.py` on the laptop uses the GPU and is faster for daily use).

## 2026-11-27 session (committed as `6ee8ac9`)
Evaluation + paper strengthening for a conference submission; full list in `paper_improvements_before_after.md`
(repo root, untracked). Paper is now `research_paper_ieee_v4.tex` (v3 kept). Also: vendored MediaPipe + fonts
(offline frontend, open item 2 done), CI actions bumped to Node 24 (item 5 done), Round 1 LLM weight re-checked for
8b (item 3 done: 0.6 kept). Tests: 1,901 pass, 22 skip (+3 `test_offline_assets.py`).
SciEntsBank finished 2026-11-27 (foreground chunks of 9.5 min avoid the low-memory reaper). Paper v4 compiles with
tectonic (scratchpad) to 9 pages, no overfull boxes; PDF at repo root (untracked).

## 2026-12-01 session (committed as `4d2c898`)
Reliability, security, practice options, linked rounds, PDF, data export, prompt-injection guard: `PROJECT_DOCUMENTATION.md`
§4.27. Baseline before the changes: 1,901 pass, 22 skip. After: 1,974 pass, 22 skip; slide_rag 19; 11 JS files;
migration upgrade/check/downgrade on SQLite (not Postgres); `benchmark.py --llm` no regressions; 64 injection attacks end
at 0.0; real-browser run. Don't run the suite and an Ollama job together: the laptop ran out of memory.
Judge-prompt experiments (tuning sets only, qwen3:8b, scratchpad): "reason before verdict" much worse (mine40 decision
.88 → .56, r .929 → .800), dropped. "Calibrated score rubric" finished, no gain: team_tune decision .894 → .924 but
llm400 .934 → .926 (r .965 → .960). Pooled over 335 tuning answers: decision .922 both (6 won, 6 lost), r .953 → .952
(CI of the change [-.006, +.003]), gap .090 both. Held-out sets never measured. NOT deployed; don't retry this wording.

## 2026-12-01 follow-up
The off-topic gate shipped in `4d2c898` hurt real terse answers (Mohler r .666 → .615); narrowed and backed by a claim-only
LLM check: Mohler .661, SciEntsBank slightly up, in-house sets unchanged. Round 1's LLM attacked and guarded with the same
check. Migrations and DB tests run on PostgreSQL 16. Bank repair batch 8 (unlabelled questions only). Numbers: PROJECT_DOCUMENTATION §4.27.
Lesson: check a guard against human-written answers, not just our own sets.
Not done on purpose: the labelled questions' weak key points (would make held-out labels stale), grading twice (temp 0 gives
the same verdict; two prompt variants already failed), OOAD index rebuild (offline only; would change cited retrieval numbers).

## Headline numbers (cite these; all measured)
| What | Number |
|---|---|
| Round 2, fresh set (never tuned): fast grader → with LLM blend | decision 66% → 80%, r 0.55 → 0.848, per-point 0.64 → 0.76 |
| Round 2, frontier LLMs on the same fresh answers | Claude Opus 5.5: 0.84 / 88% / r 0.95; Gemini: 0.85 / 86% / r 0.93 |
| Round 2, 28 real team answers (`human_answers`) | blend: decision 75%, r 0.64, gap 0.107 |
| Round 2, team_test | r 0.904 (after 2026-11-07 cap change) |
| Round 2 follow-up replies (fresh) | judged right 86% → 96%, wrong accepted 29% → 8% |
| Round 1, qwen3:4b → 8b | final test pairwise 84% → 94%, QWK 0.79 → 0.86; holdout QWK 0.67 → 0.78 |
| Round 2, 4b vs 8b | decision 86.9% vs 90.3%, r 0.91 vs 0.95; follow-ups equal (89.6%) |
| Slide retrieval, page level (2026-11-12, 116 gold queries; `scratchpad page_eval.py`) | page@1 0.784, page@3 0.983, page@5 1.00, MRR 0.885, ~85 ms/query; + 20 CN diagram queries: page@1 0.60, page@5 0.85. Gold labels written by Claude in an earlier session and used during pipeline development → optimistic |
| Round 2 on human-labelled public data, zero-shot (2026-11-27) | Mohler 496: r 0.67 [0.63, 0.70] vs instructors' avg; 0.53 / 0.65 vs each (instructor–instructor 0.62). SciEntsBank 2-way, zero-shot: unseen answers 540 acc 0.804 / macro-F1 0.801 [0.77, 0.83] (trained BERT 0.792); unseen questions 733 acc 0.790 / macro-F1 0.786 [0.76, 0.82] (best trained 0.737) |
| Round 2 significance (2026-11-27, `paper_stats.py`) | LLM-stage gain in r significant on fresh/team_test/real; vs frontier: r gap significant, decision gap not (p 0.29 / 0.55); blend > LLM alone significant only on SciEntsBank unseen answers (p 0.024; unseen questions tied, p 0.68) |
| Code size (tracked .py/.html/.js/.css) | 84,684 lines: app 39.4k (backend 29.9k + index.html 9.5k), tests 26.6k, eval 7.7k, data-building 6.5k, RAG 3.4k, training 0.9k |

## Decisions (newest first) — and why
- **2026-11-07 Contradiction cap needs the LLM to agree** (`llm_judge.CONTRADICTION_CAP_BELOW = 0.5`). The fast grader's
  NLI contradiction check capped 3 of 28 good real answers at 0.2. Chosen on tuning sets, measured once on held-out.
- **2026-11-07 No blind human labelling.** The team typed 28 answers (`grader_eval/human_set/answers_*.json`) but will
  not label. Claude Opus 5.5 labelled them (`human_answers.json`, `label_source`). **In the paper: "28 real student
  answers, labelled by Claude Opus 5.5" — never call it a human evaluation, never claim labels were done by the team.**
  All older labelled sets are LLM-drafted too (members corrected some). Keep this wording honest in any write-up.
- **2026-10-29 qwen3:8b first in both rounds** (4b on GPUs < 8 GB via install.py). Measured better in both rounds.
- **2026-10-29 `CAP_ALLOW_NO_LLM=1` opt-out** restored on top of Mayuran's mandatory-LLM startup check.
- **2026-10-28 Round 2 final = 0.6 × LLM holistic + 0.4 × fast** (was 0.5/0.5 point-count blend).
- **2026-10-26 Follow-up reply counts only if BOTH graders accept it** (wrong accepted 17.6% → 4.1%).
- **Live interview never waits on an LLM**: fast graders decide follow-ups instantly; LLM re-grades run on one
  background thread and only change the final report.
- **Never tune on `fresh`** (or team_test / human_answers): tune on llm400 / mine40 / team_tune, measure once.
- Round 1 production evaluator is `ResumeEvidenceEvaluator` v2 (Tier 0), not DeBERTa (Tier 1 fallback).

## Open work (not started unless the user asks)
1. **Weak key points in the bank.** e.g. `dsa.depth_first_search.medium1` key point 3 "analogous to pre-order traversal"
   isn't asked by the question; both graders mis-marked a real answer (fast: credited it; LLM: missed "stack-like due to
   recursion"). Fix = repair batch (see `08`), then audit the bank for key points the question doesn't ask. Changed
   questions make old labels stale (benchmark skips them) — keep it honest.
2. ~~Fully offline frontend~~ — done 2026-11-27 (`static/vendor/`, CDN fallback only).
3. ~~Round 1 LLM blend weight for 8b~~ — re-checked 2026-11-27: 0.6 on the plateau, kept.
4. **Round 2 gap to frontier**: few-shot examples in the judge prompt, grading twice and averaging, re-tuning the blend.
5. ~~GitHub Actions versions~~ — bumped to Node 24 versions 2026-11-27.
6. Move one-off dataset scripts out of `main_cap/cap/` — looked at 2026-11-27 and left: `test_v4_diagnostic.py` and the deployed DeBERTa's provenance docs depend on them.
7. Stale docstrings/docs listed in `12-gotchas-and-drift.md` (user chose to leave them for now).
8. Whisper mishears phrases ("last in, first out" → "lasting first out"); the tech-vocabulary prompt helps terms only.

9. **Before submitting the paper**: trim 9 pages to the venue limit; frontier retrieval comparison for CN/DBMS/DSA/OOAD
   (prompts ready in `rag_frontier_eval/`, user pastes into GPT); check page limit; verify PolyInterview and the
   SciEntsBank comparison numbers against the PDFs; remove `parser_tests/resumes/` (real PII) before any public link.
10. A user study (tool vs plain question list, pre/post + SUS) is the biggest remaining gap for an education venue.

## Paper notes
- Strongest honest claims: two-stage grading (instant + background LLM) closes much of the gap to frontier LLMs at
  zero cost and fully local; fresh-set and held-out methodology; real-answer test set.
- Must disclose: labels are LLM-made (Claude/Gemini drafted; some corrected by members); human_answers labelled by
  Claude; frontier comparison likely favours LLM judges because labels are LLM-drafted.
- Mohler human-graded benchmark (Round 1 model choice) is the only fully human-labelled external set.

## Application/interview blurbs already written (2026-11-12)
Short descriptions of the project, hardest problem (real-interview feel vs grading human language → two-stage
grading), and a debugging story (contradiction cap misfire found via worst-gap list → traced per component) were
drafted for the user; numbers above are the ones to reuse.
