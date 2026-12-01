"""Statistics for the paper: confidence intervals, significance tests, ablations and baselines
for the Round 2 grader, computed on the held-out sets only (fresh, team_test, human_answers).

    python grader_eval/paper_stats.py            -> prints Markdown tables, writes paper_stats.json

Needs no Ollama: the local LLM's verdicts are read from llm_judge_cache.jsonl (filled by
`benchmark.py --llm`); an answer without a cached verdict is reported as missing, never re-judged.

What it adds to benchmark.py:
  * 95% bootstrap confidence intervals (2,000 resamples of answers, seed 0) for decision
    agreement, Pearson r and mean absolute gap;
  * paired tests between graders on the SAME answers: exact McNemar on move-on decisions and a
    paired bootstrap on the difference in r;
  * an ablation of the two-stage scheme (NLI only, LLM only, blend weights, each cap removed);
  * two non-NLI baselines: sentence-embedding similarity to the reference answer and token
    overlap with it. Their 0.70 decision threshold is not meaningful on their own scale, so each
    baseline's threshold is fitted on the tuning sets (llm400 + team_tune) and then applied to the
    held-out sets, which is the fair comparison;
  * the frontier judges (Gemini, Claude Opus 5.5) on the fresh set, with the same CIs/tests.

Labels are LLM-drafted (see the paper's label-provenance section); nothing here is tuned on the
held-out sets. Blend-weight rows are an ablation, not a re-tuning: the deployed 0.6 was chosen
on tuning sets before these numbers were computed.
"""
from __future__ import annotations


import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_cap" / "cap"))

import benchmark as B                                   # noqa: E402
from tech_interview import llm_judge                    # noqa: E402
from tech_interview.bank import load_bank               # noqa: E402
from tech_interview.followup import GOOD_SCORE          # noqa: E402
from tech_interview.grader import default_embed, grade_answer   # noqa: E402

HELD_OUT = ("fresh", "team_test", "human_answers")
TUNE = ("llm400", "team_tune")
N_BOOT = 2000
MODEL = "qwen3:8b"


# ------------------------------------------------------------------ data

def load_cache() -> dict:
    cache = {}
    for line in B.LLM_CACHE.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cache[r["key"]] = r["out"]
    return cache


def _tokens(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", t.lower())) - {"the", "a", "an", "is", "of", "to", "and", "in", "it", "that"}


def collect(rows, bank, basis, cache, with_llm=True) -> list[dict]:
    """Per answer: label, fast grade parts, cached LLM verdict, baseline features."""
    out = []
    for x in rows:
        q = bank.get(x["question_id"])
        if q is None or B._stale(x, q, basis):
            continue
        g = grade_answer(q, x["answer"])
        judged = cache.get(B._judge_key(MODEL, q, x["answer"])) if with_llm else None
        emb = default_embed([x["answer"], q.reference_answer])
        cos = float(np.dot(emb[0], emb[1]) / (np.linalg.norm(emb[0]) * np.linalg.norm(emb[1])))
        a, r = _tokens(x["answer"]), _tokens(q.reference_answer)
        out.append({"q": q, "x": x, "g": g, "judged": judged, "label": float(x["overall"]),
                    "cos": cos, "overlap": len(a & r) / len(r) if r else 0.0})
    return out


# ------------------------------------------------------------------ scoring variants

def blend(item, weight=llm_judge.LLM_WEIGHT, contra="conditional", wrong_cap=True, llm="holistic"):
    """llm_judge.blended re-implemented with switches, for the ablation. With the defaults it
    returns exactly llm_judge.blended(...)["score"] (asserted in main())."""
    g, j = item["g"], item["judged"]
    record = {"answer": item["x"]["answer"], "score": g.score, "exchanges": [], "final_grade": g.to_dict(),
              "question": item["q"].text, "reference_answer": item["q"].reference_answer,
              "key_points": [{"point": k.point} for k in item["q"].key_points]}
    full = llm_judge.blended(record, j)
    h = full["llm_holistic"] if llm == "holistic" else full["llm_score"]
    if h is None:
        h = full["llm_score"]
    fast = fast_no_contra(item) if contra == "never" else g.score   # g.score already carries the NLI cap
    s = weight * h + (1 - weight) * fast
    llm_h = j.get("holistic")
    if wrong_cap and j["wrong"]:
        s = min(s, llm_judge.WRONG_CAP)
    if g.contradicts_reference:
        if contra == "always" or (contra == "conditional" and (llm_h is None or llm_h < llm_judge.CONTRADICTION_CAP_BELOW)):
            s = min(s, llm_judge.WRONG_CAP)
    return s


def fast_no_contra(item):
    """The fast score without its contradiction cap (re-applies the other caps)."""
    g = item["g"]
    from tech_interview.grader import combine
    s = combine(g.keypoint_score, g.reference_similarity)
    if g.clarity.dont_know and not g.covered:
        s = min(s, 0.1)
    if g.clarity.too_short:
        s = min(s, 0.5)
    return s


# ------------------------------------------------------------------ statistics

def metrics(pred, gold, thr=GOOD_SCORE):
    pred, gold = np.asarray(pred, float), np.asarray(gold, float)
    r = float(np.corrcoef(pred, gold)[0, 1]) if pred.std() > 0 else float("nan")
    return {"decision": float(np.mean((pred >= thr) == (gold >= GOOD_SCORE))), "r": r,
            "gap": float(np.abs(pred - gold).mean())}


def boot_ci(pred, gold, thr=GOOD_SCORE, seed=0):
    rng = np.random.default_rng(seed)
    pred, gold = np.asarray(pred, float), np.asarray(gold, float)
    n, acc = len(pred), {"decision": [], "r": [], "gap": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if pred[i].std() == 0 or gold[i].std() == 0:
            continue
        for k, v in metrics(pred[i], gold[i], thr).items():
            acc[k].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def mcnemar_exact(pred_a, pred_b, gold, thr_a=GOOD_SCORE, thr_b=GOOD_SCORE):
    gold = np.asarray(gold) >= GOOD_SCORE
    ca = (np.asarray(pred_a) >= thr_a) == gold
    cb = (np.asarray(pred_b) >= thr_b) == gold
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)


def paired_r_diff(pred_a, pred_b, gold, seed=0):
    """95% CI and two-sided bootstrap p for r(b) - r(a) on the same answers."""
    rng = np.random.default_rng(seed)
    a, b, g = (np.asarray(v, float) for v in (pred_a, pred_b, gold))
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(g), len(g))
        if a[i].std() == 0 or b[i].std() == 0:
            continue
        d.append(np.corrcoef(b[i], g[i])[0, 1] - np.corrcoef(a[i], g[i])[0, 1])
    d = np.array(d)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(1.0, p))


def best_threshold(pred, gold):
    cands = np.unique(np.round(pred, 3))
    return float(max(cands, key=lambda t: np.mean((pred >= t) == (gold >= GOOD_SCORE))))


def fmt(m, ci):
    return (f"{m['decision']:.2f} [{ci['decision'][0]:.2f}, {ci['decision'][1]:.2f}] | "
            f"{m['r']:.2f} [{ci['r'][0]:.2f}, {ci['r'][1]:.2f}] | "
            f"{m['gap']:.3f} [{ci['gap'][0]:.3f}, {ci['gap'][1]:.3f}]")


# ------------------------------------------------------------------ main

def main():
    bank = {q.id: q for q in load_bank(curated=False)}
    basis = json.loads(B.LABEL_BASIS.read_text(encoding="utf-8"))["questions"] if B.LABEL_BASIS.exists() else {}
    cache = load_cache()
    sets = B.load_sets()
    results = {}

    # baseline thresholds from the tuning sets only
    tune = [it for name in TUNE for it in collect(sets[name], bank, basis, cache, with_llm=False)]
    tg = np.array([it["label"] for it in tune])
    thr = {k: best_threshold(np.array([it[k] for it in tune]), tg) for k in ("cos", "overlap")}
    print(f"baseline thresholds fitted on {len(tune)} tuning answers: {thr}\n")

    frontier = {}
    for model, f in (("Gemini", "fresh__gemini.json"), ("Claude Opus 5.5", "fresh__claude-opus-5.5.json")):
        p = HERE / "frontier" / f
        if p.exists():
            frontier[model] = json.loads(p.read_text(encoding="utf-8"))

    for name in HELD_OUT:
        items = collect(sets[name], bank, basis, cache)
        missing = sum(it["judged"] is None for it in items)
        items = [it for it in items if it["judged"] is not None]
        gold = [it["label"] for it in items]
        for it in items:   # sanity: the switchable blend equals the deployed one
            rec = {"answer": it["x"]["answer"], "score": it["g"].score, "exchanges": [], "final_grade": it["g"].to_dict(),
                   "question": it["q"].text, "reference_answer": it["q"].reference_answer,
                   "key_points": [{"point": k.point} for k in it["q"].key_points]}
            assert abs(blend(it) - llm_judge.blended(rec, it["judged"])["score"]) < 1e-3

        variants = {
            "Token overlap with reference (baseline)": ([it["overlap"] for it in items], thr["overlap"]),
            "Embedding similarity to reference (baseline)": ([it["cos"] for it in items], thr["cos"]),
            "NLI fast grader (stage 1 only)": ([it["g"].score for it in items], GOOD_SCORE),
            "Local LLM holistic only (stage 2 only)": ([blend(it, weight=1.0) for it in items], GOOD_SCORE),
            "Local LLM key-point count only": ([blend(it, weight=1.0, llm="points") for it in items], GOOD_SCORE),
            "Two-stage, w=0.4": ([blend(it, weight=0.4) for it in items], GOOD_SCORE),
            "Two-stage, w=0.5": ([blend(it, weight=0.5) for it in items], GOOD_SCORE),
            "Two-stage, w=0.6 (deployed)": ([blend(it) for it in items], GOOD_SCORE),
            "Two-stage, w=0.8": ([blend(it, weight=0.8) for it in items], GOOD_SCORE),
            "  - without LLM factual-error cap": ([blend(it, wrong_cap=False) for it in items], GOOD_SCORE),
            "  - NLI contradiction cap always applied": ([blend(it, contra="always") for it in items], GOOD_SCORE),
            "  - NLI contradiction cap removed": ([blend(it, contra="never") for it in items], GOOD_SCORE),
        }
        if name == "fresh":
            for model, grades in frontier.items():
                ids = {f"fresh-{i:03d}": i for i in range(len(items))}
                # frontier ids follow frontier_eval's row order; rebuild it identically
                rows = [x for x in sets["fresh"] if bank.get(x["question_id"]) and not B._stale(x, bank[x["question_id"]], basis)]
                if len(rows) == len(items) and all(f"fresh-{i:03d}" in grades for i in range(len(rows))):
                    variants[f"{model} (frontier, reference)"] = ([grades[f"fresh-{i:03d}"]["score"] for i in range(len(rows))], GOOD_SCORE)

        print(f"## {name}  (n = {len(items)}; {missing} without a cached LLM verdict, excluded)\n")
        print("| Grader | Decision [95% CI] | Pearson r [95% CI] | Mean gap [95% CI] |\n|---|---|---|---|")
        res = {}
        for label, (pred, t) in variants.items():
            m, ci = metrics(pred, gold, t), boot_ci(pred, gold, t)
            res[label] = {"metrics": m, "ci": ci, "threshold": t}
            print(f"| {label} | {fmt(m, ci)} |")

        # paired tests
        print("\nPaired tests (same answers):")
        fast, dep = variants["NLI fast grader (stage 1 only)"][0], variants["Two-stage, w=0.6 (deployed)"][0]
        llm_only = variants["Local LLM holistic only (stage 2 only)"][0]
        tests = {}
        pairs = [("NLI fast", fast, "two-stage", dep), ("LLM only", llm_only, "two-stage", dep)]
        for model in frontier:
            key = f"{model} (frontier, reference)"
            if key in variants:
                pairs.append(("two-stage", dep, model, variants[key][0]))
        for an, a, bn, b in pairs:
            b_, c_, p = mcnemar_exact(a, b, gold)
            lo, hi, pr = paired_r_diff(a, b, gold)
            tests[f"{an} vs {bn}"] = {"mcnemar_only_a_right": b_, "mcnemar_only_b_right": c_, "mcnemar_p": p,
                                      "r_diff_ci": [lo, hi], "r_diff_p": pr}
            print(f"  {an} -> {bn}: decision only-{an}-right {b_}, only-{bn}-right {c_}, exact McNemar p = {p:.3f};"
                  f" r difference 95% CI [{lo:+.2f}, {hi:+.2f}], bootstrap p = {pr:.3f}")
        print()
        results[name] = {"n": len(items), "missing_llm": missing, "variants": res, "tests": tests}

    (HERE / "paper_stats.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("written grader_eval/paper_stats.json")


if __name__ == "__main__":
    main()
