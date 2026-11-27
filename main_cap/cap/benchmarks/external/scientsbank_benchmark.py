"""
External, human-labelled benchmark for the Round 2 grader: SemEval-2013 Task 7, SciEntsBank.

Real student answers to school science questions, each labelled by trained human annotators as
correct / partially_correct_incomplete / contradictory / irrelevant / non_domain, with one
reference answer per question (Dzikovska et al., SemEval 2013; via Hugging Face nkazi/SciEntsBank).
Unlike grader_eval/, none of these labels involve an LLM, and the domain (science, not CS) is
one the grader was never tuned on, so this is a strict zero-shot transfer test.

The DEPLOYED Round 2 pipeline is used unchanged: the instant NLI key-point grader, then the
background qwen3:8b judge blended 0.6/0.4 (tech_interview/llm_judge.py). Reference-answer
sentences serve as key points, as in mohler_benchmark.py.

Standard task: 2-way (correct vs everything else), reported as accuracy, macro-F1 and
weighted-F1 on test_ua (unseen answers) and test_uq (unseen questions). The grader outputs a
0..1 score, so ONE decision threshold per scorer is fitted on a 300-answer random sample of the
TRAIN split (never on test) and then applied to both test splits.

    python benchmarks/external/scientsbank_benchmark.py fetch
    python benchmarks/external/scientsbank_benchmark.py score train300   # ~25 min on an 8 GB GPU
    python benchmarks/external/scientsbank_benchmark.py score test_ua    # ~40 min
    python benchmarks/external/scientsbank_benchmark.py score test_uq    # ~55 min
    python benchmarks/external/scientsbank_benchmark.py report
Scoring is resumable (cache per split under data/scores/).
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = HERE.parents[1]
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(HERE))
DATA = HERE / "data" / "scientsbank"
CACHE = HERE / "data" / "scores"
LABELS = ["correct", "contradictory", "partially_correct_incomplete", "irrelevant", "non_domain"]
SPLITS = ("train", "test_ua", "test_uq")
TRAIN_SAMPLE, SEED = 300, 13


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        if (DATA / f"{split}.json").exists() and "--force" not in sys.argv:
            continue
        rows, offset = [], 0
        while True:
            url = ("https://datasets-server.huggingface.co/rows?dataset=nkazi/SciEntsBank&config=default"
                   f"&split={split}&offset={offset}&length=100")
            for attempt in range(8):
                try:
                    page = json.loads(urllib.request.urlopen(url, timeout=30).read())
                    break
                except Exception:
                    time.sleep(5 * (attempt + 1))
            else:   # never reuse the previous page on a failed request (that once duplicated rows)
                raise SystemExit(f"could not fetch {split} at offset {offset}; run fetch again")
            got = [r["row"] for r in page.get("rows", [])]
            rows += got
            offset += 100
            if len(got) < 100 or offset >= page.get("num_rows_total", 10**9):
                break
        seen = set()   # the rows API has been seen to repeat pages: keep each answer once
        rows = [r for r in rows if not (r["id"] in seen or seen.add(r["id"]))]
        (DATA / f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(f"{split}: {len(rows)} answers")


def load(split: str) -> list[dict]:
    if split == "train300":
        rows = load("train")
        return random.Random(SEED).sample(rows, TRAIN_SAMPLE)
    return json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))


def _row(r):
    """Adapt to mohler_benchmark's row shape so its scorer is reused unchanged."""
    return {"id": r["id"], "question": r["question"], "instructor_answer": r["reference_answer"],
            "student_answer": r["student_answer"]}


def score(split: str):
    from mohler_benchmark import scorer_two_stage
    rows = load(split)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"scientsbank_{split}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    fn, start = scorer_two_stage(), time.time()
    for i, r in enumerate(rows, 1):
        if done.get(r["id"]) is not None:
            continue
        done[r["id"]] = fn(_row(r))
        if i % 25 == 0:
            path.write_text(json.dumps(done))
            print(f"{split}: {i}/{len(rows)} ({time.time() - start:.0f}s)", flush=True)
    path.write_text(json.dumps(done))
    print(f"{split}: done, {len(done)} scores")


# ------------------------------------------------------------------ metrics

def f1s(gold: list[int], pred: list[int]) -> tuple[float, float, float]:
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    per, weights = [], []
    for c in (0, 1):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        weights.append(sum(g == c for g in gold))
    return acc, sum(per) / 2, sum(f * w for f, w in zip(per, weights)) / len(gold)


VIEWS = {   # scorer name -> value taken from the cached two-stage record
    "NLI fast grader (stage 1)": lambda v: v["fast"],
    "Local LLM holistic (stage 2)": lambda v: v["llm_holistic"] if v["llm_holistic"] is not None else v["llm_points"],
    "Two-stage blend (deployed)": lambda v: v["score"],
}


def _pairs(split, view):
    cache = json.loads((CACHE / f"scientsbank_{split}.json").read_text())
    out = []
    for r in load(split):
        v = cache.get(r["id"])
        if v:
            out.append((VIEWS[view](v), 1 if r["label"] == 0 else 0))
    return out


def fit_threshold(pairs) -> float:
    cands = sorted({round(s, 3) for s, _ in pairs})
    return max(cands, key=lambda t: f1s([g for _, g in pairs], [int(s >= t) for s, _ in pairs])[1])


def report():
    res = {}
    print("# SciEntsBank (SemEval-2013 Task 7), 2-way, zero-shot transfer\n")
    print("| Scorer | threshold (fit on 300 train) | UA acc | UA macro-F1 | UA w-F1 | UQ acc | UQ macro-F1 | UQ w-F1 |")
    print("|---|---|---|---|---|---|---|---|")
    for view in VIEWS:
        t = fit_threshold(_pairs("train300", view))
        row = {"threshold": t}
        cells = [view, f"{t:.3f}"]
        for split in ("test_ua", "test_uq"):
            p = _pairs(split, view)
            acc, mf, wf = f1s([g for _, g in p], [int(s >= t) for s, _ in p])
            row[split] = {"n": len(p), "acc": acc, "macro_f1": mf, "weighted_f1": wf}
            cells += [f"{acc:.3f}", f"{mf:.3f}", f"{wf:.3f}"]
        res[view] = row
        print("| " + " | ".join(cells) + " |")
    for split in ("test_ua", "test_uq"):
        p = _pairs(split, "Two-stage blend (deployed)")
        maj = max(sum(g for _, g in p), len(p) - sum(g for _, g in p)) / len(p)
        print(f"\n{split}: n = {len(p)}, majority-class accuracy {maj:.3f}")
        res[f"{split}_majority_acc"] = maj
    (HERE / "data" / "scientsbank_report.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "fetch":
        fetch()
    elif cmd == "score":
        score(sys.argv[2])
    else:
        report()
