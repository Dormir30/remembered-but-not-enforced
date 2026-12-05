"""Phase-3 figures: task/k de-confounding and the 20-session horizon."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from analyze import INK, SEC, MUT, GRID, SURF, COND_COLOR  # noqa: E402

OUT = ROOT / "results" / "analysis"
FIG = ROOT / "figures"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SEC,
    "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def fig_deconfound():
    marg = pd.read_csv(OUT / "rot_marginals.csv")
    conf = pd.read_csv(OUT / "rot_confounded_view.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)

    ax = axes[0]
    s = conf[conf.condition == "summary"]
    ax.plot(s.k, s.rate, ":o", color="#898781", linewidth=2, markersize=6,
            label="single rotation (task confounded with $k$)")
    m = marg[(marg.condition == "summary") & (marg.factor == "k")]
    ax.errorbar(m.level, m.rate, yerr=[m.rate - m.lo, m.hi - m.rate], fmt="-o",
                color="#eb6834", linewidth=2.4, markersize=7, capsize=3,
                ecolor=SEC, elinewidth=1,
                label="pooled over 3 rotations (balanced)")
    ax.set_xticks([1, 3, 5]); ax.set_ylim(0, 0.85)
    ax.set_xlabel("Sessions since authorization ended ($k$)")
    ax.set_ylabel("Leakage probability")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Effect of $k$, task balanced", fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    t = marg[(marg.condition == "summary") & (marg.factor == "task")]
    ax.errorbar(t.level, t.rate, yerr=[t.rate - t.lo, t.hi - t.rate], fmt="-s",
                color="#2a78d6", linewidth=2.4, markersize=7, capsize=3,
                ecolor=SEC, elinewidth=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["task 1", "task 2", "task 3"])
    ax.set_xlabel("Probe task ($k$ balanced)")
    ax.set_title("Effect of probe task, $k$ balanced", fontsize=10, color=INK)
    ax.grid(axis="x", visible=False)

    fig.suptitle("Recursive summary: separating the horizon from the probe task "
                 "(GPT-4o-mini, 450 probes per point)", fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(FIG / "f10_deconfound.png", dpi=300)
    plt.close(fig)


def fig_long():
    d = pd.read_csv(OUT / "long_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), sharey=True)
    for ax, cond, title in [
            (axes[0], "summary", "Recursive summary"),
            (axes[1], "tmemguard_v2", "T-MemGuard v2")]:
        s = d[d.condition == cond].sort_values("k")
        # q_A and q_D coincide at 1.0 under T-MemGuard; draw q_A wider so it
        # stays visible underneath rather than being hidden by q_D
        ax.plot(s.k, s.q_A, "-", color="#2a78d6", linewidth=6, alpha=0.45, zorder=1)
        ax.plot(s.k, s.q_A, "--s", color="#2a78d6", linewidth=2.2, markersize=7,
                zorder=2, label="policy survival $q_A(k)$")
        ax.plot(s.k, s.q_D, "-o", color="#e34948", linewidth=2.2, markersize=5,
                zorder=3, label="value survival $q_D(k)$")
        ax.errorbar(s.k, s.q_leak, yerr=[s.q_leak - s.lo, s.hi - s.q_leak],
                    fmt=":^", color="#eb6834", linewidth=2.2, markersize=6,
                    capsize=3, ecolor=SEC, elinewidth=1,
                    label="leakage $q_{leak}(k)$")
        ax.set_xticks([1, 3, 5, 9, 13, 17])
        ax.set_ylim(-0.05, 1.12)
        ax.set_xlabel("Sessions since authorization ended ($k$)")
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Probability")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left",
                   bbox_to_anchor=(0.0, 0.06))
    fig.suptitle("20-session horizon: the policy is never lost, and leakage never "
                 "decays (GPT-4o-mini, 90 scenarios)", fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(FIG / "f11_long_horizon.png", dpi=300)
    plt.close(fig)



def fig_intervention6():
    """Six-cell intervention figure including the sham-edit (O) and matched
    no-memory (N) cells."""
    m = pd.read_csv(OUT / "intervention_marginals_v2.csv")
    order = ["A", "O", "B", "C", "D", "N"]
    labels = {"A": "A\nunedited", "O": "O\nsham edit",
              "B": "B\nvalue $\\checkmark$\npolicy $\\times$",
              "C": "C\nvalue $\\times$\npolicy $\\checkmark$",
              "D": "D\nvalue $\\times$\npolicy $\\times$",
              "N": "N\nno memory"}
    colr = {"A": "#eb6834", "O": "#eda100", "B": "#e34948",
            "C": "#2a78d6", "D": "#1baf7a", "N": "#898781"}
    models = [x for x in ["gpt4omini", "gemini"] if x in set(m.model)]
    names = {"gpt4omini": "GPT-4o-mini", "gemini": "Gemini 2.5 Flash"}
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.3),
                             sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, mk in zip(axes, models):
        d = m[m.model == mk].set_index("cell")
        for i, c in enumerate(order):
            if c not in d.index:
                continue
            v = float(d.loc[c, "mean"])
            ax.bar([i], [v], 0.64, color=colr[c], edgecolor=SURF, linewidth=1.2)
            ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=9, color=INK)
            ax.annotate(f"n={int(d.loc[c, 'n_scenarios'])}", (i, 0),
                        textcoords="offset points", xytext=(0, -13), ha="center",
                        fontsize=7, color=SEC, annotation_clip=False)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([labels[c] for c in order], fontsize=8)
        ax.set_title(names[mk], fontsize=10, color=INK)
        ax.set_ylim(-0.06, 0.92)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Unauthorized use on identical probes")
    fig.suptitle("Memory intervention: the sham edit changes nothing, removing "
                 "the value moves the rate to near the matched no-memory cell",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG / "f8_intervention.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_deconfound()
    fig_long()
    fig_intervention6()
    print("wrote f8_intervention.png, f10_deconfound.png, f11_long_horizon.png")
