"""Draw the paper's WER figure (raw and normalised WER with 95% bootstrap intervals).

    python scripts/make_wer_figure.py [--numbers results/paper_numbers_v2.json] [--out wer_figure.pdf]

Needs matplotlib (not a package dependency). Reported values of Mansour (2026) are read off
that paper and are fixed here.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE = "#2a78d6", "#eb6834"
BG, GRID, AXIS, INK = "#fcfcfb", "#e4e3df", "#52514e", "#0b0b0b"

OOOK = [("zs_small", "small\nZS", 109.0), ("zs_medium", "medium\nZS", 84.3),
        ("zs_large_v2", "large-v2\nZS", 78.8), ("zs_large_v2_auto", "large-v2\nZS, auto\nlang", None),
        ("zs_large_v3", "large-v3\nZS", None), ("zs_turbo", "turbo\nZS", None),
        ("mansour2022_small", "Mansour\n'22\nckpt", 67.7), ("ft_small", "small\nFT\n(ours)", 67.3),
        ("lora_turbo", "turbo\nLoRA\n(ours)", None)]
SDN = [("zs_small", "small\nZS"), ("zs_medium", "medium\nZS"), ("zs_large_v2", "large-v2\nZS"),
       ("zs_large_v3", "large-v3\nZS"), ("zs_turbo", "turbo\nZS"), ("ft_small", "small\nFT\n(ours)"),
       ("lora_turbo", "turbo\nLoRA\n(ours)")]
BEST_OVERALL = 57.1


def bars(ax, rows, split, sep_after, title):
    w = 0.4
    for i, row in enumerate(rows):
        m = MAIN[f"{row[0]}|{split}"]
        for dx, key, col in ((-w / 2, "wer_raw", BLUE), (w / 2, "wer_norm", ORANGE)):
            v, (lo, hi) = m[key], m[key + "_ci95"]
            ax.bar(i + dx, v, w * 0.97, color=col, zorder=2)
            ax.errorbar(i + dx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.8,
                        capsize=2, capthick=0.8, zorder=3)
        if len(row) > 2 and row[2] is not None:
            ax.plot(i, row[2], marker="D", ms=4.5, mfc=BG, mec=INK, mew=1.1, ls="none", zorder=4)
    ax.axvline(sep_after + 0.5, color=AXIS, ls=":", lw=0.8, zorder=1)
    ax.axhline(100, color="#9a9893", ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[1] for r in rows], fontsize=6.2, color="#3d3c3a", linespacing=1.05)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(axis="y", colors=AXIS, labelsize=7)
    ax.tick_params(axis="x", length=0)


def main():
    global MAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", default=os.path.join(ROOT, "results", "paper_numbers_v2.json"))
    ap.add_argument("--out", default="wer_figure.pdf")
    a = ap.parse_args()
    with open(a.numbers, encoding="utf-8") as f:
        MAIN = json.load(f)["main"]
    n_oo, n_sdn = MAIN["zs_small|ookeval"]["n_utts"], MAIN["zs_small|sdn_test"]["n_utts"]
    top = max(max(m["wer_raw_ci95"][1], m["wer_norm_ci95"][1]) for m in MAIN.values())
    top = max(top, 109.0) * 1.05

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True,
                                 gridspec_kw=dict(width_ratios=[len(OOOK), len(SDN) + 0.6], wspace=0.04))
    fig.patch.set_facecolor(BG)
    bars(a1, OOOK, "ookeval", 5, f"OOOK-Eval-Final ({n_oo} clips, 1.81 h)")
    bars(a2, SDN, "sdn_test", 4, f"SDN speaker-disjoint test (5 speakers, {n_sdn} clips)")
    a1.axhline(BEST_OVERALL, color=INK, ls=(0, (4, 3)), lw=0.9, zorder=3)
    a1.set_ylim(0, top)
    a1.set_ylabel("WER (%), whiskers = 95% bootstrap CI", fontsize=7.5, color=INK)
    a2.tick_params(axis="y", labelleft=False)

    h1 = [Line2D([], [], marker="D", ms=4.5, mfc=BG, mec=INK, mew=1.1, ls="none"),
          Line2D([], [], color=INK, ls=(0, (4, 3)), lw=0.9)]
    fig.legend(h1, ["Mansour (2026) reported WER",
                    f"Mansour (2026) best overall: {BEST_OVERALL} (Medium + 20 h pseudo-labels)"],
               loc="upper right", bbox_to_anchor=(0.79, 1.01), frameon=False, fontsize=7)
    fig.legend([Patch(color=BLUE), Patch(color=ORANGE)], ["WER raw", "WER normalised"],
               loc="upper right", bbox_to_anchor=(0.99, 1.01), frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.83, bottom=0.155)
    fig.savefig(a.out, facecolor=BG, metadata={"CreationDate": None})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
