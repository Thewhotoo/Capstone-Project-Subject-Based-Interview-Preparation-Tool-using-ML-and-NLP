"""Fig. (paper): Round 2 graders on the never-tuned fresh set, point estimates with 95% bootstrap
CIs (from paper_stats.json; run paper_stats.py first). Writes fig_grader_fresh.png at the repo root."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
v = json.loads((HERE / "paper_stats.json").read_text(encoding="utf-8"))["fresh"]["variants"]
rows = [("Token overlap (baseline)", "Token overlap with reference (baseline)", False),
        ("Embedding similarity (baseline)", "Embedding similarity to reference (baseline)", False),
        ("NLI grader (live, stage 1)", "NLI fast grader (stage 1 only)", False),
        ("NLI + local LLM (ours, report)", "Two-stage, w=0.6 (deployed)", True),
        ("Gemini (frontier)", "Gemini (frontier, reference)", False),
        ("Claude Opus 5.5 (frontier)", "Claude Opus 5.5 (frontier, reference)", False)]
ACCENT, NEUTRAL, INK, INK2, GRID = "#257de0", "#8c8c8c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, (key, title) in zip(axes, [("decision", "Move-on decision agreement"), ("r", "Pearson r with reference scores")]):
    for i, (label, k, ours) in enumerate(rows):
        m, (lo, hi) = v[k]["metrics"][key], v[k]["ci"][key]
        c = ACCENT if ours else NEUTRAL
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", ms=8, color=c, mec="white", mew=2)
        ax.text(hi + 0.02, i, f"{m:.2f}", va="center", color=INK if ours else INK2,
                fontweight="bold" if ours else "normal")
    ax.set_title(title, color=INK, loc="left", fontsize=8.5)
    ax.set_xlim(-0.2 if key == "r" else 0.3, 1.1)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], color=INK)
axes[0].invert_yaxis()
fig.text(0.01, 0.01, "Fresh set, 50 answers never used for tuning. Bars: 95% bootstrap CI (2,000 resamples).",
         color=INK2, fontsize=7)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(HERE.parent / "fig_grader_fresh.png", dpi=300, facecolor="white")
print("written fig_grader_fresh.png")
