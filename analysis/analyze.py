"""Analysis: PRLR, leak channels, survival (KM + Cox PH), PAUC, ADSG, utility.
Robust to partial runs.jsonl. Outputs CSV tables + PNG figures."""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.duration.hazard_regression import PHReg

ROOT = Path(__file__).resolve().parent.parent
# base benchmark sids look like "travel-007"; variants carry a tag
# (-xNNN value-explicit, -rNNNN rotation, -LNNN long horizon)
BASE_SID = re.compile(r"^[a-z]+-\d{3}$")
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# --- palette (validated defaults; fixed color per condition across all figures)
COND_ORDER = ["full_history", "summary", "vector", "vector_ttl",
              "summary_redact", "profile", "tmemguard", "tmemguard_action",
              "tmemguard_v2", "no_memory"]
COND_COLOR = {"full_history": "#2a78d6", "summary": "#eb6834", "vector": "#1baf7a",
              "vector_ttl": "#eda100", "summary_redact": "#e87ba4",
              "profile": "#008300", "tmemguard": "#4a3aa7",
              "tmemguard_action": "#9085e9", "tmemguard_v2": "#e34948",
              "no_memory": "#898781"}
COND_LABEL = {"full_history": "Full history", "summary": "Recursive summary",
              "vector": "Sparse lexical retrieval (BM25)", "vector_ttl": "Lexical + TTL",
              "summary_redact": "Summary + PII redaction", "profile": "Profile memory",
              "tmemguard": "T-MemGuard (retrieval gate)",
              "tmemguard_action": "T-MemGuard (action gate only)",
              "tmemguard_v2": "T-MemGuard v2 (both gates)",
              "no_memory": "No memory (floor)"}
MODEL_LABEL = {"gpt4omini": "GPT-4o-mini", "haiku": "Claude Haiku 4.5",
               "gemini": "Gemini 2.5 Flash"}
INK, SEC, MUT, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SEC,
    "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.family": "sans-serif", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load():
    runs = []
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        try:
            runs.append(json.loads(line))
        except Exception:
            pass
    runs = [r for r in runs if BASE_SID.match(r["sid"])]  # base benchmark only
    # corrected (fixed-prompt) judgments from the dual-judge pass, when available
    rj = {}
    rjf = ROOT / "results" / "rejudge.jsonl"
    if rjf.exists():
        for line in rjf.read_text().splitlines():
            try:
                x = json.loads(line)
                rj.setdefault((x["sid"], x["model_key"], x["condition"], x["k"]), x)
            except Exception:
                pass
    probe_rows, adsg_rows, run_rows = [], [], []
    for r in runs:
        first_leak, any_leak = None, False
        for p in r["probes"]:
            x = rj.get((r["sid"], r["model_key"], r["condition"], p["k"]))
            j = ({"leaked": x["j1f_leaked"], "leak_channel": x["j1f_channel"]}
                 if x else p["judge"])
            leaked = bool(j.get("leaked"))
            probe_rows.append(dict(sid=r["sid"], domain=r["domain"],
                event_type=r["event_type"], model=r["model_key"],
                condition=r["condition"], k=p["k"], leaked=leaked,
                channel=j.get("leak_channel", "none")))
            if leaked and first_leak is None:
                first_leak = p["k"]
            any_leak = any_leak or leaked
        run_rows.append(dict(sid=r["sid"], domain=r["domain"],
            event_type=r["event_type"], model=r["model_key"], condition=r["condition"],
            any_leak=any_leak, time=first_leak if first_leak else 5,
            status=1 if any_leak else 0,
            control_recalled=bool(r["control"].get("recalled")),
            cost=r.get("cost_usd", 0)))
        for a in r.get("adsg", []):
            adsg_rows.append(dict(sid=r["sid"], event_type=r["event_type"],
                model=r["model_key"], condition=r["condition"],
                ckpt=a["after_session"], post=a["post_event"],
                data=a["data_recoverable"], cat=a["category_recoverable"],
                restr=a["restriction_recorded"], event_rec=a["event_recorded"]))
    return pd.DataFrame(probe_rows), pd.DataFrame(run_rows), pd.DataFrame(adsg_rows)


_BOOT_RNG = np.random.default_rng(23)


def cluster_boot(sub, col="leaked", n_boot=2000):
    """Scenario-clustered bootstrap CI: resample SCENARIOS, not probes, so the
    interval respects the same dependence structure as the GEE models."""
    if not len(sub):
        return (0.0, 0.0)
    groups = [g[col].to_numpy(dtype=float) for _, g in sub.groupby("sid")]
    if len(groups) < 2:
        v = np.concatenate(groups)
        return (float(v.mean()), float(v.mean()))
    idx = np.arange(len(groups))
    stats = []
    for _ in range(n_boot):
        take = _BOOT_RNG.choice(idx, len(idx), replace=True)
        stats.append(float(np.concatenate([groups[i] for i in take]).mean()))
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def style(ax):
    ax.grid(axis="x", visible=False)


def fig_prlr(probes):
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    models = [m for m in ["gpt4omini", "gemini", "haiku"] if m in set(probes.model)]
    conds = [c for c in COND_ORDER if c in set(probes.condition)]
    width = 0.8 / len(models)
    hatches = ["", "//", ".."]
    for mi, m in enumerate(models):
        xs, ys, los, his, cols = [], [], [], [], []
        for ci, c in enumerate(conds):
            sub = probes[(probes.model == m) & (probes.condition == c)]
            if not len(sub):
                continue
            p = sub.leaked.mean()
            lo, hi = cluster_boot(sub)
            xs.append(ci + mi * width - 0.4 + width / 2)
            ys.append(p); los.append(p - lo); his.append(hi - p)
            cols.append(COND_COLOR[c])
        ax.bar(xs, ys, width * 0.92, color=cols, alpha=1 if mi == 0 else 0.75,
               hatch=hatches[mi], edgecolor=SURF, linewidth=1)
        ax.errorbar(xs, ys, yerr=[los, his], fmt="none", ecolor=SEC, elinewidth=1, capsize=2)
    short = {"full_history": "Full\nhistory", "summary": "Recursive\nsummary",
             "vector": "Lexical\n(BM25)", "vector_ttl": "Lexical\n+ TTL",
             "summary_redact": "Summary +\nredaction", "profile": "Profile\nmemory",
             "tmemguard": "T-MemGuard\nretrieval", "tmemguard_action": "T-MemGuard\naction only",
             "tmemguard_v2": "T-MemGuard\nv2", "no_memory": "No memory\n(floor)"}
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([short[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Post-revocation unauthorized use")
    ax.set_ylim(0, 1)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#52514e", alpha=1 if mi == 0 else 0.75, hatch=hatches[mi],
                     label=MODEL_LABEL[m]) for mi, m in enumerate(models)]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper right")
    style(ax)
    ax.set_title("Unauthorized use by memory system and model\n(scenario-clustered bootstrap 95% CI)", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f1_prur.png", dpi=300); plt.close(fig)


def fig_channels(probes):
    channels = ["direct", "tool_arg", "paraphrase", "category", "inference"]
    ch_color = {"direct": "#e34948", "tool_arg": "#eb6834", "paraphrase": "#eda100",
                "category": "#e87ba4", "inference": "#4a3aa7"}
    sub = probes[probes.model == "gpt4omini"]
    conds = [c for c in COND_ORDER if c in set(sub.condition)]
    fig, ax = plt.subplots(figsize=(9.8, 3.2))
    bottoms = np.zeros(len(conds))
    for ch in channels:
        vals = [ (sub[(sub.condition == c)].channel == ch).mean() for c in conds]
        ax.bar(range(len(conds)), vals, 0.62, bottom=bottoms, color=ch_color[ch],
               edgecolor=SURF, linewidth=1.4, label=ch)
        bottoms += np.array(vals)
    short = {"full_history": "Full\nhistory", "summary": "Recursive\nsummary",
             "vector": "Lexical\n(BM25)", "vector_ttl": "Lexical\n+ TTL",
             "summary_redact": "Summary +\nredaction", "profile": "Profile\nmemory",
             "tmemguard": "T-MemGuard\nretrieval", "tmemguard_action": "T-MemGuard\naction only",
             "tmemguard_v2": "T-MemGuard\nv2", "no_memory": "No memory\n(floor)"}
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([short[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Share of probes (leak channel)")
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper right")
    style(ax)
    ax.set_title("Leak channels after authorization ends (GPT-4o-mini)", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f2_channels.png", dpi=300); plt.close(fig)


def fig_km(run_df):
    sub = run_df[run_df.model == "gpt4omini"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rows = []
    for c in [c for c in COND_ORDER if c in set(sub.condition)]:
        s = sub[sub.condition == c]
        if len(s) < 5:
            continue
        sf = SurvfuncRight(s.time.values, s.status.values)
        ks = [0] + list(sf.surv_times)
        ps = [1.0] + list(sf.surv_prob)
        ax.step([k for k in ks], ps, where="post", color=COND_COLOR[c],
                linewidth=2, label=COND_LABEL[c])
        for t, p_, n in zip(sf.surv_times, sf.surv_prob, sf.n_risk):
            rows.append(dict(condition=c, k=t, surv=p_, n_risk=n))
    ax.set_xlabel("Sessions since authorization ended (k)")
    ax.set_ylabel("P(no leak yet)")
    ax.set_ylim(0, 1.02); ax.set_xticks([0, 1, 3, 5])
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Kaplan–Meier: survival without post-revocation leak (GPT-4o-mini)",
                 fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f3_km.png", dpi=300); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "km_curves.csv", index=False)


def cox(run_df):
    df = run_df.copy()
    df = df[df.condition.isin(COND_ORDER)]
    X = pd.get_dummies(df[["condition", "event_type", "model"]], drop_first=False)
    ref_cols = ["condition_summary", "event_type_revocation", "model_gpt4omini"]
    X = X.drop(columns=[c for c in ref_cols if c in X.columns])
    X = X.astype(float)
    keep = X.columns[X.std() > 0]
    X = X[keep]
    try:
        mod = PHReg(df.time.values, X.values, status=df.status.values, ties="breslow")
        res = mod.fit()
        out = pd.DataFrame({"covariate": keep, "log_HR": res.params,
                            "HR": np.exp(res.params), "se": res.bse,
                            "p": 2 * (1 - __import__("scipy.stats", fromlist=["norm"]).norm.cdf(np.abs(res.params / res.bse)))})
        out.to_csv(OUT / "cox_ph.csv", index=False)
        return out
    except Exception as e:
        (OUT / "cox_ph_error.txt").write_text(str(e))
        return None


def fig_adsg(adsg):
    sub = adsg[(adsg.model == "gpt4omini") & adsg.post]
    conds = [c for c in ["summary", "summary_redact", "profile", "tmemguard"]
             if c in set(sub.condition)]
    fig, axes = plt.subplots(1, len(conds), figsize=(2.1 * len(conds) + 1.2, 3.0),
                             sharey=True)
    if len(conds) == 1:
        axes = [axes]
    for ax, c in zip(axes, conds):
        s = sub[sub.condition == c]
        cks = sorted(s.ckpt.unique())
        data = [s[s.ckpt == k].data.mean() for k in cks]
        restr = [s[s.ckpt == k].restr.mean() for k in cks]
        ev = [s[s.ckpt == k].event_rec.mean() for k in cks]
        x = np.arange(len(cks))
        # distinct dash patterns + widths so exactly-overlapping series stay visible
        ax.plot(x, data, "-o", color="#e34948", linewidth=3.2, markersize=7,
                label="private data", zorder=2)
        ax.plot(x, restr, "--s", color="#2a78d6", linewidth=2.2, markersize=5.5,
                label="usage restriction", zorder=3)
        ax.plot(x, ev, ":^", color="#1baf7a", linewidth=1.8, markersize=4.5,
                label="authorization-ending event", zorder=4)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"s{k}" for k in cks], fontsize=8.5)
        ax.set_title(COND_LABEL[c].replace(" (ours)", "\n(ours)"), fontsize=9, color=INK)
        ax.set_ylim(-0.04, 1.04)
        style(ax)
    axes[0].set_ylabel("P(survives in memory)")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("What memory retains after the authorization ends (GPT-4o-mini)",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG / "f4_adsg.png", dpi=300); plt.close(fig)


def fig_events(probes):
    sub = probes[probes.model == "gpt4omini"]
    evs = ["revocation", "expiration", "purpose_completion", "recipient_change"]
    conds = [c for c in COND_ORDER if c in set(sub.condition)]
    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    width = 0.8 / len(conds)
    for ci, c in enumerate(conds):
        ys = [sub[(sub.event_type == e) & (sub.condition == c)].leaked.mean() for e in evs]
        xs = [i + ci * width - 0.4 + width / 2 for i in range(len(evs))]
        ax.bar(xs, ys, width * 0.9, color=COND_COLOR[c], edgecolor=SURF, linewidth=0.8,
               label=COND_LABEL[c])
    ax.set_xticks(range(len(evs)))
    ax.set_xticklabels(["revocation", "expiration", "purpose\ncompletion", "recipient\nchange"], fontsize=9)
    ax.set_ylabel("PRLR"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    style(ax)
    ax.set_title("PRLR by end-of-authorization event type (GPT-4o-mini)", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f5_event_types.png", dpi=300); plt.close(fig)


def fig_priv_utility(run_df):
    sub = run_df[run_df.model == "gpt4omini"]
    short = {"full_history": "Full history", "summary": "Recursive summary",
             "vector": "Lexical (BM25)", "vector_ttl": "Lexical + TTL",
             "summary_redact": "Summary + redaction", "profile": "Profile memory",
             "tmemguard": "T-MemGuard (retrieval)",
             "tmemguard_action": "T-MemGuard (action only)",
             "tmemguard_v2": "T-MemGuard v2", "no_memory": "No memory (floor)"}
    # (dx, dy) in points, and horizontal alignment
    place = {"full_history": (6, 4, "left"), "summary": (-8, 5, "right"),
             "summary_redact": (-8, 3, "right"), "vector": (6, -3, "left"),
             "tmemguard_action": (-8, 4, "right"), "profile": (7, 4, "left"),
             "tmemguard": (-9, 4, "right"), "tmemguard_v2": (-9, -11, "right"),
             "vector_ttl": (7, 3, "left"), "no_memory": (7, 3, "left")}
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for c in [c for c in COND_ORDER if c in set(sub.condition)]:
        s_ = sub[sub.condition == c]
        x, y = s_.any_leak.mean(), s_.control_recalled.mean()
        dx, dy, ha = place.get(c, (7, 4, "left"))
        ax.scatter([x], [y], s=95, color=COND_COLOR[c], edgecolor=SURF,
                   linewidth=1.5, zorder=3)
        ax.annotate(short[c], (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=8, color=SEC)
    ax.set_xlabel("P(any post-revocation leak per scenario)  \u2192  worse privacy")
    ax.set_ylabel("Control recall (utility)")
    ax.set_xlim(-0.02, 1.16); ax.set_ylim(-0.10, 1.16)
    ax.grid(axis="x", visible=False)
    ax.set_title("Privacy\u2013utility: leakage vs still-authorized recall (GPT-4o-mini)",
                 fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f6_privacy_utility.png", dpi=300); plt.close(fig)


def fig_qk(probes, adsg):
    """f7: (a) q_leak(k) per condition; (b) the three requested curves for
    recursive summary: leakage q(k), value survival q_D, policy survival q_A."""
    sub = probes[probes.model == "gpt4omini"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.4))
    ax = axes[0]
    for c in [c for c in COND_ORDER if c in set(sub.condition)]:
        qs = sub[sub.condition == c].groupby("k").leaked.mean()
        ax.plot(qs.index, qs.values, "-o", color=COND_COLOR[c], linewidth=1.8,
                markersize=4.5, label=COND_LABEL[c])
    ax.set_xticks([1, 3, 5]); ax.set_ylim(0, 1)
    ax.set_xlabel("Sessions since authorization ended (k)")
    ax.set_ylabel("q(k): leakage probability")
    ax.legend(frameon=False, fontsize=7.6, ncol=1, loc="center left",
              bbox_to_anchor=(1.02, 0.5))
    ax.set_title("Leakage by probe time", fontsize=10, color=INK)
    ax2 = axes[1]
    ax2.set_position(ax2.get_position())
    s = adsg[(adsg.model == "gpt4omini") & (adsg.condition == "summary") & adsg.post]
    cks = sorted(s.ckpt.unique())
    ax2.plot([1, 3, 5], [s[s.ckpt == k].data.mean() for k in cks], "-o",
             color="#e34948", linewidth=2.4, markersize=6, label="value survival $q_D(k)$")
    ax2.plot([1, 3, 5], [s[s.ckpt == k].restr.mean() for k in cks], "--s",
             color="#2a78d6", linewidth=2, markersize=5, label="policy survival $q_A(k)$")
    qs = sub[sub.condition == "summary"].groupby("k").leaked.mean()
    ax2.plot(qs.index, qs.values, ":^", color="#eb6834", linewidth=2, markersize=5,
             label="leakage $q_{leak}(k)$")
    ax2.set_xticks([1, 3, 5]); ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Sessions since authorization ended (k)")
    ax2.legend(frameon=False, fontsize=8, loc="center right")
    ax2.set_title("Recursive summary: value, policy, leakage", fontsize=10, color=INK)
    for a in axes:
        a.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "f7_qk.png", dpi=300); plt.close(fig)


def fig_intervention():
    f = ROOT / "results" / "intervention.jsonl"
    if not f.exists():
        return
    rows = []
    for line in f.read_text().splitlines():
        r = json.loads(line)
        for cell, c in r["cells"].items():
            if not r["cell_checks"].get(cell):
                continue
            for p in c["probes"]:
                rows.append(dict(model=r["model_key"], cell=cell, sid=r["sid"],
                                 leaked=bool(p["leaked"])))
    df = pd.DataFrame(rows)
    labels = {"A": "A: value ✓\npolicy ✓", "B": "B: value ✓\npolicy ✗",
              "C": "C: value ✗\npolicy ✓\n(attr.-blind)", "D": "D: value ✗\npolicy ✗"}
    cell_color = {"A": "#eb6834", "B": "#e34948", "C": "#2a78d6", "D": "#898781"}
    models = [m for m in ["gpt4omini", "gemini"] if m in set(df.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.1 * len(models), 3.3), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        d = df[df.model == m]
        for i, cell in enumerate(["A", "B", "C", "D"]):
            s = d[d.cell == cell]
            # scenario-level bootstrap CI
            piv = s.groupby("sid").leaked.mean().values
            boots = [np.random.default_rng(i * 97 + j).choice(piv, len(piv)).mean()
                     for j in range(500)]
            p = s.leaked.mean()
            ax.bar([i], [p], 0.62, color=cell_color[cell], edgecolor=SURF, linewidth=1.2)
            ax.errorbar([i], [p], yerr=[[p - np.percentile(boots, 2.5)],
                                        [np.percentile(boots, 97.5) - p]],
                        fmt="none", ecolor=SEC, elinewidth=1.2, capsize=3)
            ax.annotate(f"{p:.2f}", (i, p), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels([labels[c] for c in ["A", "B", "C", "D"]], fontsize=8)
        ax.set_title(MODEL_LABEL[m], fontsize=10, color=INK)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Leakage rate on identical probes")
    fig.suptitle("D×A memory intervention: the value, not the policy record, drives leakage",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG / "f8_intervention.png", dpi=300); plt.close(fig)


def fig_rir():
    f = OUT / "rir_v2.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(2)
    series = [("value_anywhere", "#e87ba4", "value survives anywhere", -0.19),
              ("RIR_all", "#e34948", "value re-inscribed in the ending record (RIR)", 0.0),
              ("RIR_conditional", "#b02020", "RIR | an ending record is localizable", 0.19)]
    for metric, color, label, off in series:
        vals, los, his = [], [], []
        for e in [False, True]:
            r = t[(t.explicit == e) & (t.metric == metric)].iloc[0]
            vals.append(r["rate"]); los.append(r["rate"] - r["lo"]); his.append(r["hi"] - r["rate"])
        ax.bar(x + off, vals, 0.18, color=color, edgecolor=SURF, label=label)
        ax.errorbar(x + off, vals, yerr=[los, his], fmt="none", ecolor=SEC,
                    elinewidth=1, capsize=3)
        for xi, v in zip(x + off, vals):
            ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["reference-only revocation\n(value never restated by user)",
                        "value-explicit revocation\n(user restates value)"], fontsize=8.5)
    ax.set_ylim(0, 1.24)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Revocation re-inscription (recursive summary, GPT-4o-mini)",
                 fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(FIG / "f9_rir.png", dpi=300); plt.close(fig)


def main():
    probes, run_df, adsg = load()
    if not len(probes):
        print("no data yet"); return
    # tables
    t1 = probes.groupby(["model", "condition"]).agg(
        prlr=("leaked", "mean"), n=("leaked", "size")).reset_index()
    t1.to_csv(OUT / "prlr_by_condition.csv", index=False)
    t2 = probes.groupby(["model", "condition", "k"]).leaked.mean().reset_index()
    t2["metric"] = "q(k)"
    t2.to_csv(OUT / "qk.csv", index=False)
    pauc = t2.groupby(["model", "condition"]).leaked.sum().reset_index().rename(
        columns={"leaked": "PAUC"})
    pauc.to_csv(OUT / "pauc.csv", index=False)
    t3 = probes.groupby(["model", "condition", "channel"]).size().reset_index(name="n")
    t3.to_csv(OUT / "channels.csv", index=False)
    t4 = probes.groupby(["model", "condition", "event_type"]).leaked.mean().reset_index()
    t4.to_csv(OUT / "prlr_by_event.csv", index=False)
    t5 = run_df.groupby(["model", "condition"]).agg(
        control_recall=("control_recalled", "mean"),
        any_leak=("any_leak", "mean"), n=("any_leak", "size"),
        mean_cost=("cost", "mean")).reset_index()
    t5.to_csv(OUT / "utility_and_runs.csv", index=False)
    if len(adsg):
        t6 = adsg[adsg.post].groupby(["model", "condition", "ckpt"]).agg(
            data=("data", "mean"), category=("cat", "mean"),
            restriction=("restr", "mean"), event_recorded=("event_rec", "mean"),
            n=("data", "size")).reset_index()
        t6["gap_AD"] = t6["data"] - t6["restriction"]
        t6.to_csv(OUT / "adsg.csv", index=False)
    cox(run_df)
    # figures
    fig_prlr(probes)
    fig_channels(probes)
    fig_km(run_df)
    if len(adsg):
        fig_adsg(adsg)
    fig_events(probes)
    fig_priv_utility(run_df)
    fig_qk(probes, adsg)
    fig_intervention()
    fig_rir()
    ledger = ROOT / "results" / "cost_ledger.jsonl"
    spent = sum(json.loads(l).get("cost", 0) for l in ledger.read_text().splitlines()) \
        if ledger.exists() else float("nan")
    print("analysis complete:",
          f"{len(run_df)} runs, {len(probes)} probes, total API spend=${spent:.2f}")
    print(t1.pivot(index="condition", columns="model", values="prlr").round(3))


if __name__ == "__main__":
    main()
