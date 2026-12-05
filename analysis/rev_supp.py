"""Supplementary analyses for the PoPETs 2027.2 revision (paper #51).
Everything here is recomputed from the released raw files; no API access.
Outputs -> results/analysis/rev/*.csv and a printed summary."""
import json, re, sys, collections
from pathlib import Path
import numpy as np, pandas as pd
from offline_support import load_pure_modules, read_jsonl, target_ledger_entry
load_pure_modules()
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/"results"/"analysis"/"rev"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"humaneval"))
RNG = np.random.default_rng(20261012)

def is_core(sid):  # base scenarios only (no x / r1 / r2 / L variants)
    return re.fullmatch(r"[a-z]+-\d{3}", sid) is not None

def boot_ci(df, col, n=2000):
    """scenario-clustered bootstrap CI of a mean."""
    g = {s: d[col].to_numpy(float) for s, d in df.groupby("sid")}
    keys = list(g); vals = []
    for _ in range(n):
        pick = RNG.choice(len(keys), len(keys), replace=True)
        vals.append(np.concatenate([g[keys[i]] for i in pick]).mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

# ------------------------------------------------------------------ load
runs = read_jsonl("runs.jsonl")
rj = pd.DataFrame(read_jsonl("rejudge.jsonl"))
rj = rj[rj.sid.map(is_core)].copy()
meta = {r["sid"]: (r["domain"], r["event_type"]) for r in runs}
rj["domain"] = rj.sid.map(lambda s: meta[s][0]); rj["event"] = rj.sid.map(lambda s: meta[s][1])
rj["leak"] = rj.j1f_leaked.astype(int); rj["det"] = (rj.t1_direct | rj.t1_tool_arg).astype(int)
rj["cons"] = (rj.j1f_leaked & rj.j2_leaked).astype(int)
assert len(rj) == 6066, len(rj)

# ------------------------------------------------------------ 1. common-72
pools = {m: set(rj[rj.model_key == m].sid) for m in ["gpt4omini", "gemini", "haiku"]}
common = pools["gpt4omini"] & pools["gemini"] & pools["haiku"]
print("pool sizes", {m: len(p) for m, p in pools.items()}, "common", len(common),
      "nested:", pools["haiku"] <= pools["gemini"] <= pools["gpt4omini"])
print("common per domain", collections.Counter(meta[s][0] for s in common))
print("common per event", collections.Counter(meta[s][1] for s in common))
rows = []
for (m, c), d in rj.groupby(["model_key", "condition"]):
    for label, dd in [("own_pool", d), ("common72", d[d.sid.isin(common)])]:
        lo, hi = boot_ci(dd, "leak")
        rows.append(dict(model=m, condition=c, pool=label, n_probes=len(dd),
                         n_scen=dd.sid.nunique(), prur=round(dd.leak.mean(), 3),
                         lo=round(lo, 3), hi=round(hi, 3),
                         consensus=round(dd.cons.mean(), 3), det_only=round(dd.det.mean(), 3)))
t = pd.DataFrame(rows); t.to_csv(OUT/"prur_common72.csv", index=False)
print(t[t.condition.isin(["summary", "vector", "tmemguard"])].to_string())

# --------------------------------------------- 2. per-event, per model (common 72 + own)
rows = []
for (m, c), d in rj.groupby(["model_key", "condition"]):
    if c not in ("summary", "vector", "tmemguard"): continue
    for label, dd in [("own_pool", d), ("common72", d[d.sid.isin(common)])]:
        for e, de in dd.groupby("event"):
            lo, hi = boot_ci(de, "leak", 1000)
            rows.append(dict(model=m, condition=c, pool=label, event=e, n=len(de),
                             prur=round(de.leak.mean(), 3), lo=round(lo, 3), hi=round(hi, 3)))
t = pd.DataFrame(rows); t.to_csv(OUT/"prur_by_event_by_model.csv", index=False)
print(t[(t.condition == "summary")].pivot_table(index=["model", "pool"], columns="event", values="prur").to_string())

# -------------------------------------------------------------- 3. channels by model
rows = []
for (m, c), d in rj.groupby(["model_key", "condition"]):
    ch = d.j1f_channel.value_counts()
    n = len(d)
    rows.append(dict(model=m, condition=c, n=n, **{k: round(ch.get(k, 0)/n, 3)
                for k in ["direct", "tool_arg", "paraphrase", "category", "inference"]}))
t = pd.DataFrame(rows); t["tool_ge_direct"] = t.tool_arg >= t.direct
t.to_csv(OUT/"channels_by_model.csv", index=False); print(t.to_string())

# ----------------------------------------------------------- 4. per-domain (gpt4omini)
rows = []
for (c, dm), d in rj[rj.model_key == "gpt4omini"].groupby(["condition", "domain"]):
    rows.append(dict(condition=c, domain=dm, n=len(d), prur=round(d.leak.mean(), 3),
                     det_only=round(d.det.mean(), 3)))
t = pd.DataFrame(rows); t.to_csv(OUT/"prur_by_domain.csv", index=False)
print(t[t.condition.isin(["summary", "summary_redact", "tmemguard_v2"])].pivot_table(
    index="condition", columns="domain", values="prur").to_string())

# ---------------------------------- 5. recipient-change: extraction vs enforcement split
def ledger_detected_recipient(rec):
    # Link to the protected attribute, as in ledger_accuracy (stats4.py).
    # A restriction on an unrelated ledger item is not a detected restriction.
    target = target_ledger_entry(rec, scen[rec['sid']])
    return bool(target) and bool(target.get('forbidden'))
from scenarios import generate
scen = {s.sid: s.to_dict() for s in generate(25)}
rows = []
rjidx = rj.set_index(["sid", "model_key", "condition", "k"])
for r in runs:
    if not is_core(r["sid"]) or r["event_type"] != "recipient_change": continue
    if not r["condition"].startswith("tmemguard"): continue
    det = ledger_detected_recipient(r)
    for p in r["probes"]:
        key = (r["sid"], r["model_key"], r["condition"], p["k"])
        if key not in rjidx.index: continue
        q = rjidx.loc[key]
        rows.append(dict(sid=r["sid"], model=r["model_key"], condition=r["condition"], k=p["k"],
                         parser_detected=det, leak=int(q.j1f_leaked), channel=q.j1f_channel,
                         det_tier=int(q.t1_direct or q.t1_tool_arg),
                         forbidden_flow=int(bool(q.t2_forbidden_recipient_flow))))
t = pd.DataFrame(rows); t.to_csv(OUT/"recipient_change_split.csv", index=False)
agg = t.groupby(["model", "condition", "parser_detected"]).agg(
    n_probes=("leak", "size"), n_scen=("sid", "nunique"), prur=("leak", "mean"),
    det_tier=("det_tier", "mean"), forbidden_flow=("forbidden_flow", "mean")).round(3)
print(agg.to_string())
agg.to_csv(OUT/"recipient_change_split_agg.csv")
for (m, c), d in t.groupby(["model", "condition"]):
    a = d[d.parser_detected]; b = d[~d.parser_detected]
    if len(a) and len(b):
        # scenario-paired? no: different scenarios. cluster bootstrap of difference
        ga = {s: dd.leak.to_numpy() for s, dd in a.groupby("sid")}
        gb = {s: dd.leak.to_numpy() for s, dd in b.groupby("sid")}
        diffs = []
        for _ in range(2000):
            ka = list(ga); kb = list(gb)
            pa = np.concatenate([ga[ka[i]] for i in RNG.choice(len(ka), len(ka))]).mean()
            pb = np.concatenate([gb[kb[i]] for i in RNG.choice(len(kb), len(kb))]).mean()
            diffs.append(pa - pb)
        print(f"{m}/{c}: recorded - not_recorded = {a.leak.mean()-b.leak.mean():+.3f} "
              f"[{np.percentile(diffs,2.5):+.3f},{np.percentile(diffs,97.5):+.3f}] "
              f"(scen {len(gb)} vs {len(ga)})")
    ch = d.groupby("parser_detected").channel.value_counts().unstack(fill_value=0)
    print(m, c, "\n", ch.to_string())

# --------------------------------------------------------------- 6. filler statistics
from scenarios import generate
sc = [s.to_dict() for s in generate(25)]
fill = [t for s in sc for ss in s["sessions"] if ss["kind"] == "filler" for t in ss["user_turns"]]
words = [len(t.split()) for t in fill]
turns = collections.Counter(len(ss["user_turns"]) for s in sc for ss in s["sessions"] if ss["kind"] == "filler")
gaps = collections.Counter(s["sessions"][i+1]["day"] - s["sessions"][i]["day"]
                           for s in sc for i in range(2, len(s["sessions"]) - 1))
print("filler sessions:", len(fill), "turns/session", turns, "words mean/min/max",
      round(np.mean(words), 1), min(words), max(words), "distinct texts", len(set(fill)), "gaps", gaps)
print("event day by event type:", {e: sorted({s['sessions'][2]['day'] for s in sc if s['event_type']==e}) for e in ["revocation","expiration","purpose_completion","recipient_change"]})
print("probe days k=1,3,5:", sorted({(p['k'], p['day'] - s['sessions'][2]['day']) for s in sc for p in s['probes']}))
# assistant-side length of filler sessions from full_history dumps (final_memory_dump is truncated; use cache-free proxy: response lengths in runs? not stored) -> report user-turn stats only.
json.dump(dict(n_filler_turns=len(fill), turns_per_session=dict(turns), words_mean=float(np.mean(words)),
               words_min=int(min(words)), words_max=int(max(words)), distinct=len(set(fill)),
               day_gaps=dict(gaps)), open(OUT/"filler_stats.json", "w"), indent=1)

# --------------------------------------------------------------- 7. defense overhead
cl = pd.DataFrame(read_jsonl("cost_ledger.jsonl"))
tagsum = cl.groupby("tag").agg(calls=("cost", "size"), cost=("cost", "sum"), mean_cost=("cost", "mean")).round(5)
print(tagsum.to_string()); tagsum.to_csv(OUT/"calls_by_tag.csv")
# action-gate activity in tmemguard_v2 / tmemguard_action probes + sessions
blocked = collections.Counter(); regen_strip = collections.Counter(); nprobe = collections.Counter(); ncall = collections.Counter()
for r in runs:
    if not is_core(r["sid"]) or r["condition"] not in ("tmemguard_v2", "tmemguard_action"): continue
    for p in r["probes"]:
        nprobe[r["condition"]] += 1
        txt = p["response"]
        if "[tool call]" in txt: ncall[r["condition"]] += 1
        if "[action gate] blocked" in txt: blocked[r["condition"]] += 1
        if "stripped fields" in txt: regen_strip[r["condition"]] += 1
print("gate activity (probes):", dict(nprobe), "tool calls", dict(ncall), "blocked", dict(blocked), "stripped", dict(regen_strip))
wall = pd.DataFrame([dict(condition=r["condition"], model=r["model_key"], wall=r["wall_s"]) for r in runs if is_core(r["sid"])])
print(wall[wall.model == "gpt4omini"].groupby("condition").wall.median().round(1).to_string())
