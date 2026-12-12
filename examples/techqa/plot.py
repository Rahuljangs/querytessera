"""Render the measured scorecard, with zero-based axes and raw counts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"dense": "Dense BGE", "bm25": "BM25", "rrf": "Dense + BM25",
          "support_linked": "QueryTessera", "rrf_support_linked": "QueryTessera + BM25",
          "document_wide": "Document-wide averaging", "question_channel": "Question channel"}
ORDER = list(LABELS)
COLORS = {k: "#718096" for k in ORDER} | {"support_linked": "#087f8c", "rrf_support_linked": "#20a39e", "dense": "#d9753b"}

def figures(report):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "svg.fonttype": "none", "figure.facecolor": "white", "axes.facecolor": "white"})
    test = report["splits"]["test"]
    n = test["query_count"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, metric, label in zip(axes, ("support_hit5", "support_hit1"), ("Answer span in top 5", "Answer span at rank 1")):
        values = [100*test["arms"][a]["mean"][metric] for a in ORDER]
        ax.barh(np.arange(len(ORDER)), values, color=[COLORS[a] for a in ORDER], height=.62)
        for y, arm in enumerate(ORDER):
            count = test["arms"][arm]["counts"][metric]
            ax.text(values[y]+1.2, y, f"{count}/{n}  ({values[y]:.1f}%)", va="center", fontsize=9)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=14)
        ax.xaxis.grid(True, alpha=.16)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(ORDER)), [LABELS[a] for a in ORDER])
    axes[0].invert_yaxis()
    fig.suptitle("Can generated questions surface the supporting passage?", x=.02, ha="left", y=.98,
                 fontsize=17, fontweight="bold")
    fig.text(.02, .035, f"36 held-out TechQA questions • 2,939 candidate chunks • BGE-small • α = {report['selected_alpha']}\n"
             "Targeted augmentation: 48/496 documents. Complete reference-answer span is the evidence proxy; not answer accuracy.",
             fontsize=9, color="#475569")
    fig.subplots_adjust(left=.23, right=.98, top=.83, bottom=.19, wspace=.15)
    witness = report["splits"]["witness"]
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, row, title in zip(axes2, (test, witness), ("Augmented targets · 36 questions", "Untouched witnesses · 12 questions")):
        delta = row["arms"]["support_linked"]["paired_vs_dense"]["support_hit5"]
        vals = [delta["wins"], delta["losses"], delta["ties"]]
        bars = ax.bar(["Gained a hit", "Lost a hit", "Unchanged"], vals, color=["#087f8c", "#c44848", "#94a3b8"], width=.58)
        ax.bar_label(bars, padding=4)
        ax.set_ylim(0, row["query_count"]+3)
        ax.set_yticks(range(0, row["query_count"]+1, 6 if row["query_count"]>12 else 3))
        ax.set_title(title, fontsize=12, fontweight="bold", pad=15)
        ax.yaxis.grid(True, alpha=.15)
        ax.set_axisbelow(True)
    fig2.suptitle("What changed for the same questions?", x=.02, ha="left", fontsize=17, fontweight="bold")
    fig2.text(.02, .03, "QueryTessera versus dense BGE • Support Hit@5 • Small witness sample cannot rule out regressions elsewhere.", fontsize=9, color="#475569")
    fig2.subplots_adjust(top=.80, bottom=.18, wspace=.23)
    return {"techqa-scorecard": fig, "techqa-paired": fig2}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for name, fig in figures(json.loads(a.results.read_text())).items():
        fig.savefig(a.output / f"{name}.svg", metadata={"Date": None})
        fig.savefig(a.output / f"{name}.png", dpi=180)
