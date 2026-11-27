# 09 — Grader evaluation & benchmarks

## Round 2 grader: `grader_eval/` (Ninad)
Run from repo root.
```bash
python grader_eval/benchmark.py                 # fast grader vs every labelled set; compares with baseline.json, fails on regression
python grader_eval/benchmark.py --llm           # with the LLM blend (needs Ollama; verdicts cached in llm_judge_cache.jsonl) vs baseline_llm.json
python grader_eval/benchmark.py --show-worst    # worst disagreements
python grader_eval/benchmark.py --save-baseline # only when an intended change improves things
python grader_eval/sanity_check.py [--all|--ids ...]   # bank self-consistency (no labels)
python grader_eval/human_eval.py answers|labels|gold --people ninad,mayuran,surya,nandu
python grader_eval/frontier_eval.py export|import|report --set fresh [--model X --file reply.json]
```
Sets (each answer labelled per key point covered/partial/missing + `overall` 0–1):
| set | file | nature | use |
|---|---|---|---|
| llm400 | `output_questions.json` (from `questions.json` + `PROMPT.md`) | 400 LLM answers, 8 styles | tuning |
| mine40 | `my_answers.json` | 40 typed by a team member (+ follow-up replies) | tuning |
| team_tune / team_test | `real_set/*_answers.json` (`ANSWER_PROMPT.md`) | LLM answers in human styles, labels corrected by members | tune / held-out |
| fresh | (in benchmark) | **never tuned on** | headline number |
| human_answers | `human_set/human_answers.json` | 28 real team answers, LLM-labelled | test (added 2026-11-07) |
| human | `human_set/gold.json` (from human_eval) | real answers, blind 2-person labels | claims about humans |
- Benchmark skips "stale" answers whose question was rewritten after labelling (`label_basis.json`).
- Metrics: keypoint_agreement, decision_agreement (score ≥ .70 move-on), pearson_r, mean_abs_diff, pair_order, good_avg, confident_wrong_avg, followup_accuracy, wrong_followups_accepted.

Current baselines (fast → with LLM blend):
| set | decision | r | mean abs diff | confident-wrong avg |
|---|---|---|---|---|
| llm400 | .918 → .934 | .873 → .965 | .126 → .079 | .133 → .068 |
| fresh | .66 → .80 | .55 → .848 | .235 → .13 | .291 → .166 |
| human_answers | — → .75 | — → .64 | — → .107 | |
Frontier (fresh): Gemini/Claude ~86–88% decision, r .93–.95 (`grader_eval/frontier/`).
Rule: tune on llm400/mine40/team_tune; judge on fresh/team_test/human sets.
Test: `main_cap/cap/test_grader_benchmark.py`.

### Paper statistics and human-labelled public benchmarks (added 2026-11-27)
- `grader_eval/paper_stats.py` → `paper_stats.json`: on fresh / team_test / human_answers only, 95% bootstrap CIs
  (2,000 resamples), exact McNemar + paired bootstrap on r between graders, ablation (NLI only, LLM holistic only,
  LLM key-point count only, w = 0.4/0.5/0.6/0.8, each cap removed/forced) and two baselines (token overlap,
  MiniLM similarity to the reference; thresholds fitted on llm400 + team_tune). Reads cached verdicts, no Ollama.
  `grader_eval/make_fig_grader_fresh.py` draws the paper figure from it.
- Findings: LLM stage gain in r significant on all three sets (fresh +0.30 [+0.16, +0.45]); decision gain significant
  only on fresh (McNemar p = 0.016). LLM holistic alone ≈ blend in r (n.s.); blend helps decisions (n.s. alone).
  Gap to Claude/Gemini significant in r, NOT in decisions (p = 0.29 / 0.55). Removing the NLI contradiction cap would
  help real answers (r 0.64 → 0.72) but not tuning sets → kept (no tuning on held-out).
- `main_cap/cap/benchmarks/external/mohler_benchmark.py score two_stage` runs the DEPLOYED pipeline (NLI + qwen3:8b
  judge + blend) on 496 Mohler answers; `mohler_two_stage_stats.py` reports: r vs instructors' average 0.67
  [0.63, 0.70] (LLM alone 0.69, NLI alone 0.43); r vs each instructor 0.53 / 0.65 vs instructor-instructor 0.62.
- `main_cap/cap/benchmarks/external/scientsbank_benchmark.py`: SemEval-2013 SciEntsBank (human labels, science
  domain, zero-shot). `fetch`, `score train300|test_ua|test_uq` (resumable cache in `data/scores/`), `report`
  (2-way acc / macro-F1 / weighted-F1; one threshold per scorer fitted on 300 train answers). Deployed: unseen answers
  acc 0.804 / macro-F1 0.801; unseen questions 0.790 / 0.786 (NLI alone 0.737, LLM alone 0.784). Blend > LLM alone on
  unseen answers (McNemar p = 0.024), tied on unseen questions (p = 0.68).
- `rag_frontier_eval/score.py` now prints 95% bootstrap CIs: page@1 0.78 [0.71, 0.85], MRR 0.89 [0.84, 0.92].

## Round 1: `main_cap/cap/benchmarks/` (Mayuran)
Run from `main_cap/cap`. See `benchmarks/README.md`.
- `parser/score_parser.py [--errors] [--predictions x.json]` — resume parser field F1 (gold_templates.json + private real gold; PDFs from `$PARSER_BENCH_ROOT`).
- `evaluator/score_evaluator.py [--by-kind] [--judge llm=file]` — pairwise ranking / spearman / QWK / len_rho for Round 1 evaluators. Sets: `stress_set.json` (designed v2 on it — biased), `stress_set_holdout.json` (don't tune), `dev_set.json` (chose LLM weight .6), `final_test_set.json`, `factcheck_{dev,test}_set.json`. `collect_answers.py` exports real turns from app.db; `label_answers.py` for human labels + agreement.
- `external/mohler_benchmark.py` — Mohler short-answer dataset (LLM model choice: qwen3:4b r .73 vs experts .59).
- qwen3:8b vs 4b (Round 1): final test pairwise 84% → 94%, QWK .79 → .86.
