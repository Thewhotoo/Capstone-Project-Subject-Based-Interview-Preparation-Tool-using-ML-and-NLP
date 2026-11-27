"""Re-tune the Round 1 LLM blend weight (resume_evidence_evaluator.LLM_BLEND_WEIGHT) for the model
actually deployed. The 0.6 in the code was chosen with qwen3:4b; qwen3:8b has been the default
since 2026-10-29.

Tuning set ONLY: evaluator/dev_set.json (48 answers). The LLM's fact check and rubric grade are
cached per answer (data/llm_weight_cache_<model>.json), so each weight is a cheap re-blend and the
sweep is reproducible without Ollama once the cache exists.

    python benchmarks/evaluator/sweep_llm_weight.py [--model qwen3:8b]

Reports pairwise / Spearman / QWK per weight (same metrics as score_evaluator.py). Nothing is
changed automatically: a new weight is adopted only if it is better on this dev set, and the test
sets are then run once with score_evaluator.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import score_evaluator as SE                       # noqa: E402
import resume_evidence_evaluator as REE            # noqa: E402

WEIGHTS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


class CachingChecker:
    """Wraps OllamaFactChecker; check() and grade() results cached on disk per (question, answer)."""
    def __init__(self, model: str, path: Path):
        from fact_checker import OllamaFactChecker
        self.inner, self.path = OllamaFactChecker(model=model), path
        self.cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache), encoding="utf-8")

    def check(self, q, a, ctx=""):
        from fact_checker import FactCheckResult
        k = f"check|{q}|{a}"
        if k not in self.cache:
            r = self.inner.check(q, a, ctx)
            self.cache[k] = {f: getattr(r, f) for f in r.__dataclass_fields__}
            self._save()
        c = dict(self.cache[k])
        for f in ("false_claims", "suspected_claims"):   # JSON turned the tuples into lists
            c[f] = tuple(c.get(f) or ())
        return FactCheckResult(**c)

    def grade(self, q, a, ctx=""):
        k = f"grade|{q}|{a}"
        if k not in self.cache:
            self.cache[k] = self.inner.grade(q, a, ctx)
            self._save()
        return self.cache[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    args = ap.parse_args()
    items = SE._load_contrastive(SE.DEV_SET, "dev(claude)")
    checker = CachingChecker(args.model, HERE / "data" / f"llm_weight_cache_{args.model.replace(':', '_')}.json")
    ev = REE.ResumeEvidenceEvaluator(scoring="v2", fact_checker=checker)
    labels = [it["label"] for it in items]
    print(f"dev set: {len(items)} answers, model {args.model}\n")
    print("| LLM weight | pairwise | Spearman | QWK |\n|---|---|---|---|")
    deployed = REE.LLM_BLEND_WEIGHT
    try:
        for w in WEIGHTS:
            REE.LLM_BLEND_WEIGHT = w
            scores = [ev.evaluate(SE.build_request(it)).overall_score for it in items]
            a, t = SE.pairwise(items, scores)
            q = SE.qwk([SE.to_tier(s) for s in scores], [round(l) for l in labels])
            mark = " (deployed)" if abs(w - deployed) < 1e-9 else ""
            print(f"| {w:.1f}{mark} | {a}/{t} = {a / t:.1%} | {SE.spearman(scores, labels):+.3f} | {q:.3f} |")
    finally:
        REE.LLM_BLEND_WEIGHT = deployed


if __name__ == "__main__":
    main()
