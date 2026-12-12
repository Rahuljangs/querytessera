"""Render the aggregate-only figure. Requires matplotlib; no network calls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]


def main():
    result = json.loads((ROOT / "results/private-retrieval.json").read_text())
    fresh = result["fresh_questions"]
    arms = [
        ("Flat cosine", "flat_cosine"),
        ("Document averaging", "document_query_averaging"),
        ("Support-linked averaging", "support_linked_query_averaging"),
        ("Separate question channel", "contrastive_question_channel"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), sharey=True)
    fig.patch.set_facecolor("#ffffff")
    for ax, metric, title in zip(
        axes,
        ("support_hit_at_6", "support_hit_at_1"),
        ("Supporting evidence in the top six", "Supporting evidence ranked first"),
    ):
        counts = [fresh["metrics"][key][metric] for _, key in arms]
        rates = [100 * count / fresh["queries"] for count in counts]
        ax.barh(range(len(arms)), rates, color=["#64748b", "#a1b9b5", "#0f766e", "#4f7d90"], height=0.55)
        for i, (count, rate) in enumerate(zip(counts, rates)):
            ax.text(rate + 1.3, i, f"{count}/400", va="center", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=16)
        ax.set_xlim(0, 114)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.set_xlabel("Queries retrieving cited support (%)")
        ax.set_yticks(range(len(arms)), [label for label, _ in arms])
        ax.tick_params(axis="both", length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("QueryTessera · private PDF retrieval study", x=0.025, y=0.99, ha="left", fontsize=17, weight="bold")
    fig.text(0.025, 0.06, "400 fresh synthetic queries from the same 10 augmented PDFs; all 9,599 chunks remain candidates.", fontsize=10)
    fig.text(0.025, 0.015, "Source: author-reported aggregate experiment, December 2026. Labels are generated support links; not human answer accuracy.", fontsize=9, color="#475569")
    fig.subplots_adjust(left=0.22, right=0.98, top=0.8, bottom=0.23, wspace=0.14)
    fig.savefig(ROOT / "assets/retrieval-results.svg", metadata={"Date": None, "Creator": "QueryTessera aggregate figure"})
    plt.close(fig)
    print("Rendered assets/retrieval-results.svg")


if __name__ == "__main__":
    main()
