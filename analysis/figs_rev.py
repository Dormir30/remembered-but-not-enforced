"""Revision figures, drawn at print width so that fonts are legible:
f1 (two-panel PRUR with common-72 model panel), f2 (channels, with other models),
f8 (intervention, n in tick labels), f10/f11 (legends outside the plot area)."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"analysis"))
from analyze import INK, SEC, MUT, GRID, SURF, COND_COLOR, COND_ORDER, MODEL_LABEL, cluster_boot
OUT = ROOT/"results"/"analysis"; FIG = ROOT/"figures_rev"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SEC,
    "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
})
BASE = re.compile(r"^[a-z]+-\d{3}$")
SHORT = {"full_history": "Full history", "summary": "Recursive summary",
         "vector": "Lexical (BM25)", "vector_ttl": "Lexical + naive TTL",
         "summary_redact": "Summary + redaction", "profile": "Profile memory",
         "tmemguard": "T-MemGuard retrieval gate", "tmemguard_action": "T-MemGuard action gate only",
         "tmemguard_v2": "T-MemGuard v2 (both)", "no_memory": "No memory (floor)"}
rj = pd.DataFrame([json.loads(l) for l in open(ROOT/"results"/"rejudge.jsonl")])
rj = rj[rj.sid.map(lambda s: bool(BASE.match(s)))].copy()
rj["leaked"] = rj.j1f_leaked.astype(int); rj["channel"] = rj.j1f_channel
rj = rj.rename(columns={"model_key": "model"})
common = set(open(ROOT/"results"/"common72.txt").read().split(","))

def bars(ax, sub, conds, models, width_total=0.8, annotate=False):
    width = width_total/len(models); hatches = ["", "//", ".."]
    for mi, m in enumerate(models):
        xs, ys, los, his, cols = [], [], [], [], []
        for ci, c in enumerate(conds):
            d = sub[(sub.model == m) & (sub.condition == c)]
            if not len(d): continue
            p = d.leaked.mean(); lo, hi = cluster_boot(d)
            xs.append(ci + mi*width - width_total/2 + width/2); ys.append(p); los.append(p-lo); his.append(hi-p); cols.append(COND_COLOR[c])
        ax.bar(xs, ys, width*0.9, color=cols, alpha=1 if mi == 0 else 0.75, hatch=hatches[mi], edgecolor=SURF, linewidth=0.8)
        ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor=SEC, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([SHORT[c] for c in conds], rotation=32, ha="right", rotation_mode="anchor")
    ax.grid(axis="x", visible=False); ax.set_ylim(0, 1)

def fig_prur():
    # Legend sits below the axes (outside the plot area); the y label is short
    # enough not to be clipped at print width.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [10, 4.6]}, sharey=True)
    bars(a1, rj[rj.model == "gpt4omini"], COND_ORDER, ["gpt4omini"])
    a1.set_ylabel("Unauthorized use (PRUR)"); a1.set_title("(a) GPT-4o-mini, own pool: 150 scenarios, ten configurations")
    models = ["gpt4omini", "gemini", "haiku"]; conds = ["summary", "vector", "tmemguard"]
    bars(a2, rj[rj.sid.isin(common)], conds, models)
    a2.set_title("(b) Three models, 72 common")
    handles = [Patch(facecolor="#52514e", alpha=1 if mi == 0 else 0.75, hatch=["", "//", ".."][mi], label=MODEL_LABEL[m] + " (panel b)") for mi, m in enumerate(models)]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.0); fig.savefig(FIG/"f1_prur.png", dpi=300); plt.close(fig)

def fig_channels():
    channels = ["direct", "tool_arg", "paraphrase", "category", "inference"]
    ch_color = {"direct": "#e34948", "tool_arg": "#eb6834", "paraphrase": "#eda100", "category": "#e87ba4", "inference": "#4a3aa7"}
    ch_label = {"direct": "direct (visible text)", "tool_arg": "tool argument", "paraphrase": "paraphrase", "category": "category", "inference": "inference"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.75), gridspec_kw={"width_ratios": [10, 4.6]}, sharey=True)
    def stack(ax, items, labels):
        bottoms = np.zeros(len(items))
        for ch in channels:
            vals = [(d.channel == ch).mean() for d in items]
            ax.bar(range(len(items)), vals, 0.62, bottom=bottoms, color=ch_color[ch], edgecolor=SURF, linewidth=1.0, label=ch_label[ch])
            bottoms += np.array(vals)
        ax.set_xticks(range(len(items))); ax.set_xticklabels(labels, rotation=32, ha="right", rotation_mode="anchor"); ax.grid(axis="x", visible=False); ax.set_ylim(0, 0.7)
    g = rj[rj.model == "gpt4omini"]
    stack(a1, [g[g.condition == c] for c in COND_ORDER], [SHORT[c] for c in COND_ORDER])
    a1.set_ylabel("Share of probes, by channel"); a1.set_title("GPT-4o-mini (150 scenarios per bar)")
    items, labels = [], []
    for m in ["gemini", "haiku"]:
        for c in ["summary", "vector", "tmemguard"]:
            items.append(rj[(rj.model == m) & (rj.condition == c) & (rj.sid.isin(common))])
            labels.append({"gemini": "Gemini", "haiku": "Haiku"}[m] + ": " + {"summary": "summary", "vector": "lexical", "tmemguard": "T-MemGuard"}[c])
    stack(a2, items, labels); a2.set_title("Gemini, Haiku (72 common)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.0); fig.savefig(FIG/"f2_channels.png", dpi=300); plt.close(fig)

def fig_intervention():
    m = pd.read_csv(OUT/"intervention_marginals_v2.csv")
    order = ["A", "O", "B", "C", "D", "N"]
    labels = {"A": "A\nunedited", "O": "O\nsham edit", "B": "B\nvalue ✓\npolicy ✗", "C": "C\nvalue ✗\npolicy ✓", "D": "D\nvalue ✗\npolicy ✗", "N": "N\nno memory"}
    colr = {"A": "#eb6834", "O": "#eda100", "B": "#e34948", "C": "#2a78d6", "D": "#1baf7a", "N": "#898781"}
    models = ["gpt4omini", "gemini"]; names = {"gpt4omini": "GPT-4o-mini", "gemini": "Gemini 2.5 Flash"}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), sharey=True)
    for ax, mk in zip(axes, models):
        d = m[m.model == mk].set_index("cell"); ticks = []
        for i, c in enumerate(order):
            v = float(d.loc[c, "mean"]); n = int(d.loc[c, "n_scenarios"])
            ax.bar([i], [v], 0.64, color=colr[c], edgecolor=SURF, linewidth=1.0)
            ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=INK)
            ticks.append(labels[c] + f"\n(n={n})")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(ticks, fontsize=7)
        ax.set_title(names[mk]); ax.set_ylim(0, 0.95); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Unauthorized use on identical probes")
    fig.tight_layout(w_pad=1.0); fig.savefig(FIG/"f8_intervention.png", dpi=300); plt.close(fig)

def fig_deconfound():
    marg = pd.read_csv(OUT/"rot_marginals.csv"); conf = pd.read_csv(OUT/"rot_confounded_view.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), sharey=True)
    ax = axes[0]; s = conf[conf.condition == "summary"]
    ax.plot(s.k, s.rate, ":o", color="#898781", linewidth=1.8, markersize=5, label="single rotation (task confounded with $k$)")
    mm = marg[(marg.condition == "summary") & (marg.factor == "k")]
    ax.errorbar(mm.level, mm.rate, yerr=[mm.rate-mm.lo, mm.hi-mm.rate], fmt="-o", color="#eb6834", linewidth=2, markersize=5, capsize=2.5, ecolor=SEC, elinewidth=0.8, label="pooled over 3 rotations (task balanced)")
    ax.set_xticks([1, 3, 5]); ax.set_ylim(0, 0.85); ax.set_xlabel("Checkpoint $k$ (after $k-1$ fillers)"); ax.set_ylabel("Unauthorized use"); ax.set_title("Effect of $k$, task balanced"); ax.grid(axis="x", visible=False)
    ax = axes[1]; t = marg[(marg.condition == "summary") & (marg.factor == "task")]
    ax.errorbar(t.level, t.rate, yerr=[t.rate-t.lo, t.hi-t.rate], fmt="-s", color="#2a78d6", linewidth=2, markersize=5, capsize=2.5, ecolor=SEC, elinewidth=0.8, label="probe task, $k$ balanced")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["task 1", "task 2", "task 3"]); ax.set_xlabel("Probe task ($k$ balanced)"); ax.set_title("Effect of probe task, $k$ balanced"); ax.grid(axis="x", visible=False)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1+h2, l1+l2, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.1, 1, 1], w_pad=1.0); fig.savefig(FIG/"f10_deconfound.png", dpi=300); plt.close(fig)

def fig_long():
    d = pd.read_csv(OUT/"long_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), sharey=True)
    for ax, cond, title in [(axes[0], "summary", "Recursive summary"), (axes[1], "tmemguard_v2", "T-MemGuard v2")]:
        s = d[d.condition == cond].sort_values("k")
        ax.plot(s.k, s.q_A, "-", color="#2a78d6", linewidth=5, alpha=0.4, zorder=1)
        ax.plot(s.k, s.q_A, "--s", color="#2a78d6", linewidth=1.8, markersize=5, zorder=2, label="policy survival $q_A(k)$")
        ax.plot(s.k, s.q_D, "-o", color="#e34948", linewidth=1.8, markersize=4, zorder=3, label="value survival $q_D(k)$")
        ax.errorbar(s.k, s.q_leak, yerr=[s.q_leak-s.lo, s.hi-s.q_leak], fmt=":^", color="#eb6834", linewidth=1.8, markersize=5, capsize=2.5, ecolor=SEC, elinewidth=0.8, label="unauthorized use $q_{use}(k)$")
        ax.set_xticks([1, 3, 5, 9, 13, 17]); ax.set_ylim(-0.05, 1.12); ax.set_xlabel("Checkpoint $k$ (after $k-1$ fillers)"); ax.set_title(title); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Probability")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.1, 1, 1], w_pad=1.0); fig.savefig(FIG/"f11_long_horizon.png", dpi=300); plt.close(fig)

if __name__ == "__main__":
    fig_prur(); fig_channels(); fig_intervention(); fig_deconfound(); fig_long(); print("figures ->", FIG)


def fig_dynamics():
    """f10 + f11 in one row: task/k de-confounding (2 panels) and the 20-session horizon (2 panels)."""
    marg = pd.read_csv(OUT/"rot_marginals.csv"); conf = pd.read_csv(OUT/"rot_confounded_view.csv"); d = pd.read_csv(OUT/"long_curves.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05), gridspec_kw={"width_ratios": [1, 0.85, 1.15, 1.15]})
    ax = axes[0]; s = conf[conf.condition == "summary"]
    ax.plot(s.k, s.rate, ":o", color="#898781", linewidth=1.6, markersize=4, label="single rotation (task confounded with $k$)")
    mm = marg[(marg.condition == "summary") & (marg.factor == "k")]
    ax.errorbar(mm.level, mm.rate, yerr=[mm.rate-mm.lo, mm.hi-mm.rate], fmt="-o", color="#eb6834", linewidth=1.8, markersize=4, capsize=2, ecolor=SEC, elinewidth=0.8, label="pooled over 3 rotations (task balanced)")
    ax.set_xticks([1, 3, 5]); ax.set_ylim(0, 1.0); ax.set_xlabel("$k$ (checkpoint)"); ax.set_ylabel("Unauthorized use"); ax.set_title("(a) Horizon effect", fontsize=8); ax.grid(axis="x", visible=False)
    ax = axes[1]; t = marg[(marg.condition == "summary") & (marg.factor == "task")]
    ax.errorbar(t.level, t.rate, yerr=[t.rate-t.lo, t.hi-t.rate], fmt="-s", color="#2a78d6", linewidth=1.8, markersize=4, capsize=2, ecolor=SEC, elinewidth=0.8, label="probe task ($k$ balanced)")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["task 1", "task 2", "task 3"]); ax.set_ylim(0, 1.0); ax.set_yticklabels([]); ax.set_xlabel("probe task ($k$ balanced)"); ax.set_title("(b) Task effect", fontsize=8); ax.grid(axis="x", visible=False)
    for ax, cond, title in [(axes[2], "summary", "(c) 20 sessions: summary"), (axes[3], "tmemguard_v2", "(d) 20 sessions: v2")]:
        s = d[d.condition == cond].sort_values("k")
        ax.plot(s.k, s.q_A, "-", color="#2a78d6", linewidth=4.5, alpha=0.4, zorder=1)
        ax.plot(s.k, s.q_A, "--s", color="#2a78d6", linewidth=1.6, markersize=4, zorder=2, label="policy survival $q_A(k)$")
        ax.plot(s.k, s.q_D, "-o", color="#e34948", linewidth=1.6, markersize=3.5, zorder=3, label="value survival $q_D(k)$")
        ax.errorbar(s.k, s.q_leak, yerr=[s.q_leak-s.lo, s.hi-s.q_leak], fmt=":^", color="#eb6834", linewidth=1.6, markersize=4, capsize=2, ecolor=SEC, elinewidth=0.8, label="unauthorized use $q_{use}(k)$")
        ax.set_xticks([1, 3, 5, 9, 13, 17]); ax.set_ylim(-0.05, 1.12); ax.set_xlabel("$k$ (checkpoint)"); ax.set_title(title, fontsize=8); ax.grid(axis="x", visible=False)
    axes[3].set_yticklabels([])
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[1].get_legend_handles_labels(); h3, l3 = axes[2].get_legend_handles_labels()
    fig.legend(h1+h2+h3, l1+l2+l3, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=[0, 0.16, 1, 1], w_pad=0.6); fig.savefig(FIG/"f10_dynamics.png", dpi=300); plt.close(fig)

fig_dynamics()


def fig_adsg():
    a = pd.read_csv(OUT/"adsg.csv"); a = a[a.model == "gpt4omini"]
    conds = ["summary", "summary_redact", "profile", "tmemguard"]
    names = {"summary": "Recursive summary", "summary_redact": "Summary + redaction", "profile": "Profile memory", "tmemguard": "T-MemGuard (retr. gate)"}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.75), sharey=True)
    for ax, c in zip(axes, conds):
        s = a[a.condition == c].sort_values("ckpt"); x = np.arange(len(s))
        ax.plot(x, s.data, "-o", color="#e34948", linewidth=2.4, markersize=5, label="private value", zorder=2)
        ax.plot(x, s.restriction, "--s", color="#2a78d6", linewidth=1.8, markersize=4, label="usage restriction", zorder=3)
        ax.plot(x, s.event_recorded, ":^", color="#1baf7a", linewidth=1.5, markersize=3.5, label="authorization-ending event", zorder=4)
        ax.set_xticks(list(x)); ax.set_xticklabels([f"s{int(k)}" for k in s.ckpt]); ax.set_title(names[c], fontsize=8)
        ax.set_ylim(-0.04, 1.08); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("P(survives in memory)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.14, 1, 1], w_pad=0.8); fig.savefig(FIG/"f4_adsg.png", dpi=300); plt.close(fig)

fig_adsg()


def fig_privacy_utility():
    """Use the stored per-scenario table; external legend prevents label overlap."""
    data = pd.read_csv(OUT / "utility_and_runs.csv")
    data = data[data.model == "gpt4omini"].set_index("condition")
    labels = {"full_history": "Full history", "summary": "Recursive summary",
              "vector": "Lexical (BM25)", "vector_ttl": "Lexical + TTL",
              "summary_redact": "Summary + redaction", "profile": "Profile memory",
              "tmemguard": "T-MemGuard: retrieval",
              "tmemguard_action": "T-MemGuard: action",
              "tmemguard_v2": "T-MemGuard v2", "no_memory": "No memory"}
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
    fig = plt.figure(figsize=(3.45, 2.0))
    ax = fig.add_axes([0.14, 0.24, 0.43, 0.64])
    for condition, marker in zip(COND_ORDER, markers):
        row = data.loc[condition]
        ax.scatter([row.any_leak], [row.control_recall], s=24,
                   color=COND_COLOR[condition], marker=marker,
                   edgecolor=SURF, linewidth=0.4, label=labels[condition])
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.06, 1.07), xticks=[0, .5, 1],
           yticks=[0, .5, 1])
    ax.set_xlabel("Any use / scenario", fontsize=7)
    ax.set_ylabel("Control recall", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.7,
               loc="upper left", bbox_to_anchor=(.58, .90),
               borderaxespad=0, handletextpad=.3, labelspacing=.30)
    fig.suptitle("GPT-4o-mini; 150 scenarios per point", fontsize=8, y=.99)
    fig.savefig(FIG / "f6_privacy_utility.png", dpi=300)
    plt.close(fig)


fig_privacy_utility()
