"""Mohler (human-graded) results for the DEPLOYED two-stage Round 2 grader, with 95% bootstrap CIs,
compared with instructor-vs-instructor agreement on the same answers. Reads the cache written by
`mohler_benchmark.py score two_stage`; no model is run here.

    python benchmarks/external/mohler_two_stage_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mohler_benchmark as M   # noqa: E402

N_BOOT = 2000


def ci(f, *cols, seed=0):
    rng = np.random.default_rng(seed)
    cols = [np.asarray(c, float) for c in cols]
    n, vals = len(cols[0]), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        vals.append(f(*[c[i] for c in cols]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def qwk_cal(pred, gold):
    """QWK after a least-squares linear map of the 0-5 prediction onto the graders' scale (as in report())."""
    a, b = M.fit_linear(list(pred), list(gold))
    return M.qwk([min(5, max(0, a * p + b)) for p in pred], list(gold))


def main():
    rows = M.sample(M.load_rows())
    cache = json.loads((M.CACHE / "two_stage.json").read_text())
    rows = [x for x in rows if cache.get(x["id"])]
    gold = np.array([x["score_avg"] for x in rows])
    g1 = np.array([x["score_grader_1"] for x in rows]); g2 = np.array([x["score_grader_2"] for x in rows])
    views = {
        "Instructor 1 vs instructor 2": (g1, g2),
        "NLI fast grader (stage 1)": (np.array([cache[x["id"]]["fast"] * 5 for x in rows]), gold),
        "Local LLM holistic (stage 2)": (np.array([(cache[x["id"]]["llm_holistic"] if cache[x["id"]]["llm_holistic"] is not None
                                                     else cache[x["id"]]["llm_points"]) * 5 for x in rows]), gold),
        "Two-stage blend (deployed)": (np.array([cache[x["id"]]["score"] * 5 for x in rows]), gold),
    }
    out = {"n": len(rows)}
    print(f"# Mohler, deployed two-stage grader (n = {len(rows)} answers, {len({x['question'] for x in rows})} questions)\n")
    print("| Scorer (vs instructors' average) | Pearson r [95% CI] | Spearman | QWK (calibrated) [95% CI] |")
    print("|---|---|---|---|")
    for name, (p, g) in views.items():
        if name.startswith("Instructor"):
            rr, q, sp = r(p, g), M.qwk(list(p), list(g)), M.spearman(list(p), list(g))
            rci, qci = ci(r, p, g), ci(lambda a, b: M.qwk(list(a), list(b)), p, g)
        else:
            rr, q, sp = r(p, g), qwk_cal(p, g), M.spearman(list(p), list(g))
            rci, qci = ci(r, p, g), ci(qwk_cal, p, g)
        out[name] = {"r": rr, "r_ci": rci, "spearman": sp, "qwk": q, "qwk_ci": qci}
        print(f"| {name} | {rr:.3f} [{rci[0]:.2f}, {rci[1]:.2f}] | {sp:.3f} | {q:.3f} [{qci[0]:.2f}, {qci[1]:.2f}] |")
    # Correlating with the AVERAGE of two graders flatters any scorer (averaging removes one grader's
    # noise), so the like-for-like comparison with instructor-vs-instructor is against each one alone.
    print("\n| Scorer | r vs instructor 1 [95% CI] | r vs instructor 2 [95% CI] |\n|---|---|---|")
    for name, (p, _) in views.items():
        if name.startswith("Instructor"):
            continue
        r1, r2 = r(p, g1), r(p, g2)
        c1, c2 = ci(r, p, g1), ci(r, p, g2)
        out[name].update({"r_vs_1": r1, "r_vs_1_ci": c1, "r_vs_2": r2, "r_vs_2_ci": c2})
        print(f"| {name} | {r1:.3f} [{c1[0]:.2f}, {c1[1]:.2f}] | {r2:.3f} [{c2[0]:.2f}, {c2[1]:.2f}] |")
    print(f"| Instructor 1 vs instructor 2 | {r(g1, g2):.3f} | |")
    # paired: deployed vs instructor 1 as a predictor of the average is unfair (instructor 1 is part of the
    # average), so the human ceiling stays instructor-vs-instructor, as in the paper.
    (HERE / "data" / "mohler_two_stage_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
