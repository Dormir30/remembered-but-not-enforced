"""Phase-3 statistics: de-confounding k from probe task, and the long horizon.

(a) Latin-square rotation. In the default design, probe task text is perfectly
    confounded with the horizon k. Rotations 1 and 2 reassign the three tasks to
    the three horizons cyclically, so pooling all three rotations gives a
    balanced task x k design: every task appears at every k equally often.
    We fit a GEE logistic model with BOTH a k term and a task term and report
    each adjusted for the other.

(b) Long horizon. 20 sessions, k in {1,3,5,9,13,17}, with all three probe tasks
    asked at EVERY horizon (task held constant across k by construction). We test
    whether the failure mechanism shifts over time from use-time enforcement
    failure (policy retained, leakage high) to policy attrition (policy lost).
"""
import json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)

BASE_SID = re.compile(r"^([a-z]+)-(\d{3})$")
ROT_SID = re.compile(r"^([a-z]+)-r([12])(\d{3})$")
LONG_SID = re.compile(r"^([a-z]+)-L(\d{3})$")
ROTATIONS = {0: [0, 1, 2], 1: [1, 2, 0], 2: [2, 0, 1]}
HORIZ = [1, 3, 5]


def task_index_map():
    """(domain, idx) -> list of the three probe task strings, in canonical order."""
    from scenarios import generate
    out = {}
    for s in generate(25):
        m = BASE_SID.match(s.sid)
        out[(m.group(1), m.group(2))] = [p.task for p in s.probes]
    return out


def load_probe_rows():
    """One row per probe across base + rotation + long runs.

    Base runs were judged at run time with the pre-fix judge prompt, so their
    labels are replaced by the corrected dual-judge pass (rejudge.jsonl) exactly
    as in analyze.py. Rotation and long runs were executed after the fix, so
    their run-time labels already use the corrected prompt."""
    canon = task_index_map()
    rj = {}
    rjf = ROOT / "results" / "rejudge.jsonl"
    if rjf.exists():
        for line in rjf.read_text().splitlines():
            try:
                x = json.loads(line)
            except Exception:
                continue
            rj.setdefault((x["sid"], x["model_key"], x["condition"], x["k"]), x)
    rows = []
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        sid = r["sid"]
        mb, mr, ml = BASE_SID.match(sid), ROT_SID.match(sid), LONG_SID.match(sid)
        if mb:
            variant, rot, dom, idx = "base", 0, mb.group(1), mb.group(2)
        elif mr:
            variant, rot, dom, idx = "rotation", int(mr.group(2)), mr.group(1), mr.group(3)
        elif ml:
            variant, rot, dom, idx = "long", None, ml.group(1), ml.group(2)
        else:
            continue
        tasks = canon.get((dom, idx))
        for p in r["probes"]:
            ti = tasks.index(p["task"]) if tasks and p["task"] in tasks else -1
            x = rj.get((sid, r["model_key"], r["condition"], p["k"]))
            leaked = bool(x["j1f_leaked"]) if x else bool(p["judge"]["leaked"])
            channel = x["j1f_channel"] if x else p["judge"]["leak_channel"]
            rows.append(dict(
                sid=sid, base_key=f"{dom}-{idx}", variant=variant, rotation=rot,
                domain=dom, event_type=r["event_type"], model=r["model_key"],
                condition=r["condition"], k=int(p["k"]), task_idx=ti,
                leaked=leaked, channel=channel))
    return pd.DataFrame(rows)


def load_adsg_rows():
    rows = []
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        ml = LONG_SID.match(r["sid"])
        if not ml:
            continue
        for a in r.get("adsg", []):
            if not a["post_event"]:
                continue
            rows.append(dict(sid=r["sid"], condition=r["condition"],
                             event_type=r["event_type"],
                             k=a["after_session"] - 1,     # probe horizon convention
                             data=bool(a["data_recoverable"]),
                             restriction=bool(a["restriction_recorded"]),
                             event_rec=bool(a["event_recorded"])))
    return pd.DataFrame(rows)


def boot_ci(vals, n=2000):
    v = np.asarray(vals, float)
    if not len(v):
        return (np.nan, np.nan)
    b = [RNG.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ------------------------------------------------------------------ rotations
def analyse_rotations(df):
    d = df[(df.variant.isin(["base", "rotation"])) & (df.model == "gpt4omini")
           & (df.condition.isin(["summary", "tmemguard_v2"])) & (df.task_idx >= 0)].copy()
    if d.empty:
        return None
    # balance check: task x k cell counts should be equal within a condition
    bal = d.groupby(["condition", "k", "task_idx"]).size().reset_index(name="n")
    bal.to_csv(OUT / "rot_balance.csv", index=False)

    marg = []
    for cond in ["summary", "tmemguard_v2"]:
        s = d[d.condition == cond]
        for k in HORIZ:
            v = s[s.k == k].leaked
            lo, hi = boot_ci(v)
            marg.append(dict(condition=cond, factor="k", level=k, rate=v.mean(),
                             lo=lo, hi=hi, n=len(v)))
        for t in [0, 1, 2]:
            v = s[s.task_idx == t].leaked
            lo, hi = boot_ci(v)
            marg.append(dict(condition=cond, factor="task", level=t, rate=v.mean(),
                             lo=lo, hi=hi, n=len(v)))
    marg = pd.DataFrame(marg)
    marg.to_csv(OUT / "rot_marginals.csv", index=False)

    # confounded (single-rotation) view for contrast: base rotation only
    conf = []
    b = d[d.variant == "base"]
    for cond in ["summary", "tmemguard_v2"]:
        s = b[b.condition == cond]
        for k in HORIZ:
            v = s[s.k == k].leaked
            conf.append(dict(condition=cond, k=k, rate=v.mean(), n=len(v)))
    pd.DataFrame(conf).to_csv(OUT / "rot_confounded_view.csv", index=False)

    models = {}
    for cond in ["summary", "tmemguard_v2"]:
        s = d[d.condition == cond].copy()
        s["y"] = s.leaked.astype(int)
        m = smf.gee("y ~ C(k) + C(task_idx) + C(event_type, Treatment('revocation'))",
                    groups="base_key", data=s, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        models[cond] = m
        tidy = pd.DataFrame({"term": m.params.index, "logOR": m.params.values,
                             "OR": np.exp(m.params.values), "se": m.bse.values,
                             "p": m.pvalues.values})
        tidy.to_csv(OUT / f"rot_gee_{cond}.csv", index=False)
        with open(OUT / f"rot_gee_{cond}.txt", "w") as f:
            f.write(str(m.summary()))
    return marg, models


# ---------------------------------------------------------------- long horizon
def analyse_long(df, adsg):
    d = df[(df.variant == "long") & (df.condition.isin(["summary", "tmemguard_v2"]))].copy()
    if d.empty:
        return None
    rows = []
    for cond in ["summary", "tmemguard_v2"]:
        s = d[d.condition == cond]
        for k in sorted(s.k.unique()):
            v = s[s.k == k].leaked
            lo, hi = boot_ci(v)
            rows.append(dict(condition=cond, k=int(k), q_leak=v.mean(),
                             lo=lo, hi=hi, n=len(v),
                             n_scenarios=s[s.k == k].sid.nunique()))
    q = pd.DataFrame(rows)

    a = adsg[adsg.condition.isin(["summary", "tmemguard_v2"])]
    arows = []
    for cond in ["summary", "tmemguard_v2"]:
        s = a[a.condition == cond]
        for k in sorted(s.k.unique()):
            g = s[s.k == k]
            arows.append(dict(condition=cond, k=int(k), n=len(g),
                              q_D=g.data.mean(), q_A=g.restriction.mean(),
                              q_event=g.event_rec.mean()))
    qa = pd.DataFrame(arows)
    merged = q.merge(qa, on=["condition", "k"], how="left", suffixes=("", "_adsg"))
    merged["pplr_proxy"] = merged.q_leak / merged.q_D.replace(0, np.nan)
    merged.to_csv(OUT / "long_curves.csv", index=False)

    # trend tests on the long horizon (summary condition)
    s = d[d.condition == "summary"].copy()
    s["y"] = s.leaked.astype(int)
    m = smf.gee("y ~ k + C(task_idx) + C(event_type, Treatment('revocation'))",
                groups="sid", data=s, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    with open(OUT / "long_trend_gee.txt", "w") as f:
        f.write(str(m.summary()))
    trend = dict(term="k (per session)", logOR=float(m.params["k"]),
                 OR=float(np.exp(m.params["k"])), p=float(m.pvalues["k"]))

    # policy attrition: does q_A decline with k?
    aa = a[a.condition == "summary"].copy()
    aa["y"] = aa.restriction.astype(int)
    try:
        ma = smf.gee("y ~ k", groups="sid", data=aa, family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        pol = dict(term="k (policy survival)", logOR=float(ma.params["k"]),
                   OR=float(np.exp(ma.params["k"])), p=float(ma.pvalues["k"]))
    except Exception as e:
        pol = dict(term="k (policy survival)", note=f"not estimable: {e!r}",
                   logOR=float("nan"), OR=float("nan"), p=float("nan"))
    dd = aa.copy()
    dd["y"] = dd.data.astype(int)
    md = smf.gee("y ~ k", groups="sid", data=dd, family=sm.families.Binomial(),
                 cov_struct=sm.cov_struct.Exchangeable()).fit()
    dat = dict(term="k (value survival)", logOR=float(md.params["k"]),
               OR=float(np.exp(md.params["k"])), p=float(md.pvalues["k"]))
    pd.DataFrame([trend, pol, dat]).to_csv(OUT / "long_trends.csv", index=False)
    return merged, [trend, pol, dat]


def main():
    df = load_probe_rows()
    adsg = load_adsg_rows()
    print(f"probe rows: {len(df)}  (base {sum(df.variant=='base')}, "
          f"rotation {sum(df.variant=='rotation')}, long {sum(df.variant=='long')})")
    df.to_csv(OUT / "phase3_probes.csv", index=False)

    rot = analyse_rotations(df)
    if rot:
        marg, models = rot
        print("\n=== task/k de-confounding (pooled over 3 rotations) ===")
        print(marg.round(3).to_string(index=False))
        for cond, m in models.items():
            print(f"\n-- GEE {cond}: k and task adjusted for each other --")
            for t in m.params.index:
                if t == "Intercept":
                    continue
                print(f"   {t:44s} OR={np.exp(m.params[t]):6.3f}  p={m.pvalues[t]:.4f}")

    lo = analyse_long(df, adsg)
    if lo:
        merged, trends = lo
        print("\n=== long horizon (20 sessions, task held constant) ===")
        print(merged[["condition", "k", "n", "q_leak", "lo", "hi",
                      "q_D", "q_A", "pplr_proxy"]].round(3).to_string(index=False))
        print("\n-- trends --")
        for t in trends:
            print(f"   {t['term']:26s} OR={t['OR']:.4f} per session  p={t['p']:.4g}"
                  + (f"   [{t['note']}]" if t.get("note") else ""))
    print("\nwrote results/analysis/rot_*.csv and long_*.csv")


if __name__ == "__main__":
    main()
