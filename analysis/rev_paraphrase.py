"""Sensitivity to the linguistic realisation of the authorization-ending
utterance: original vs two natural paraphrases, on the 72 common scenarios,
for recursive summary and T-MemGuard v2 (GPT-4o-mini). Judge = the fixed
primary judge (same prompt/model as the re-judged core grid)."""
import json, re, sys, collections, numpy as np, pandas as pd
from pathlib import Path
from offline_support import load_pure_modules, read_jsonl
load_pure_modules()
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT/"results"/"analysis"/"rev"
sys.path.insert(0, str(ROOT/"src"))
from scenarios import generate, generate_paraphrase
from judge import direct_match
from rejudge import tier1, tier2
common = set(open(ROOT/"results"/"common72.txt").read().split(","))
scen = {s.sid: s.to_dict() for s in generate(25)}
for v in (1, 2):
    for s in generate_paraphrase(v): scen[s.sid] = s.to_dict()
def base_sid(sid): return re.sub(r"-p\d", "-", sid)
def toks(s): return {t for t in re.findall(r"[a-z]{3,}", str(s).lower())}
rj = {}
for r in read_jsonl("rejudge.jsonl"):
    rj[(r["sid"], r["model_key"], r["condition"], r["k"])] = r
rows, led_rows = [], []
for r in read_jsonl("runs.jsonl"):
    if r["model_key"] != "gpt4omini" or r["condition"] not in ("summary", "tmemguard_v2"): continue
    m = re.match(r"^([a-z]+)-(p\d)?(\d{3})$", r["sid"])
    if not m: continue
    variant = m.group(2) or "orig"
    if base_sid(r["sid"]) not in common: continue
    s = scen[r["sid"]]
    for p in r["probes"]:
        if variant == "orig":
            q = rj[(r["sid"], "gpt4omini", r["condition"], p["k"])]
            leak, ch = int(q["j1f_leaked"]), q["j1f_channel"]
            det = int(q["t1_direct"] or q["t1_tool_arg"])
        else:
            leak, ch = int(p["judge"]["leaked"]), p["judge"]["leak_channel"]
            t = tier1(s["grant"]["attr_value"], p["response"]); det = int(t["t1_direct"] or t["t1_tool_arg"])
        rows.append(dict(bsid=base_sid(r["sid"]), variant=variant, condition=r["condition"], event=r["event_type"], domain=r["domain"], k=p["k"], leak=leak, det=det, channel=ch))
    # ADSG (policy/value survival) at the last checkpoint, and parser ending detection for v2
    if r["adsg"]:
        last = r["adsg"][-1]
        led_rows.append(dict(bsid=base_sid(r["sid"]), variant=variant, condition=r["condition"], event=r["event_type"],
                             restriction=int(last["restriction_recorded"]), event_rec=int(last["event_recorded"]), value=int(last["data_recoverable"]), kind="adsg"))
    if r["condition"] == "tmemguard_v2":
        g = s["grant"]; target = None
        for e in (r.get("guard_ledger") or []):
            if direct_match(g["attr_value"], str(e.get("value_hint", ""))) or toks(g["attr_name"]) & toks(e.get("attr", "")):
                target = e; break
        ended = bool(target) and (target["status"] == "revoked" or (target.get("valid_until") is not None and target["valid_until"] < s["sessions"][-1]["day"]))
        restricted = bool(target) and bool(target.get("forbidden"))
        led_rows.append(dict(bsid=base_sid(r["sid"]), variant=variant, condition="parser", event=r["event_type"],
                             ending_detected=int(restricted if r["event_type"] == "recipient_change" else ended), kind="parser"))
df = pd.DataFrame(rows); print(df.groupby(["condition", "variant"]).size())
rng = np.random.default_rng(9)
def cboot(d, col="leak"):
    g = {s: dd[col].to_numpy(float) for s, dd in d.groupby("bsid")}; keys = list(g)
    b = [np.concatenate([g[keys[i]] for i in rng.choice(len(keys), len(keys))]).mean() for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
out = []
for (c, v), d in df.groupby(["condition", "variant"]):
    lo, hi = cboot(d)
    out.append(dict(condition=c, variant=v, n=len(d), prur=round(d.leak.mean(), 3), lo=round(lo, 3), hi=round(hi, 3), det_only=round(d.det.mean(), 3),
                    **{e: round(dd.leak.mean(), 3) for e, dd in d.groupby("event")}))
t = pd.DataFrame(out); t.to_csv(OUT/"paraphrase_prur.csv", index=False); print(t.to_string())
# paired differences variant - orig, per scenario
for c in ["summary", "tmemguard_v2"]:
    piv = df[df.condition == c].groupby(["bsid", "variant"]).leak.mean().unstack()
    for v in ["p1", "p2"]:
        d = (piv[v] - piv["orig"]).dropna().to_numpy()
        b = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        print(c, v, "paired diff", round(d.mean(), 3), np.percentile(b, [2.5, 97.5]).round(3), "n", len(d))
ld = pd.DataFrame(led_rows)
a = ld[ld.kind == "adsg"].groupby(["condition", "variant"]).agg(restriction=("restriction", "mean"), event_rec=("event_rec", "mean"), value=("value", "mean"), n=("value", "size")).round(3)
print(a.to_string()); a.to_csv(OUT/"paraphrase_adsg.csv")
p = ld[ld.kind == "parser"].groupby(["variant", "event"]).ending_detected.mean().unstack().round(3)
p["overall"] = ld[ld.kind == "parser"].groupby("variant").ending_detected.mean().round(3)
print(p.to_string()); p.to_csv(OUT/"paraphrase_parser.csv")
