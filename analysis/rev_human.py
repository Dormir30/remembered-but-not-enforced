"""Human-validation transparency (Reviewers C, D): stratum sizes / sampling
fractions / descriptive weights, per-stratum confusion matrices, the 28 split items,
and judge performance split by leakage channel (exact vs semantic)."""
import json, re, sys, types, zipfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
HUMAN = ROOT/"humaneval"
if not (HUMAN/"score.py").exists():
    HUMAN = ROOT.parent/"humaneval"
sys.path.insert(0, str(HUMAN))
if not (HUMAN/"score.py").exists():
    # The split release stores the original pure scoring helpers in the ZIP.
    with zipfile.ZipFile(ROOT.parent/"pets_tpl_code.zip") as archive:
        score_source = archive.read("pets_tpl/humaneval/score.py").decode("utf-8")
    score_module = types.ModuleType("score")
    score_module.__file__ = str(HUMAN/"score.py")
    sys.modules["score"] = score_module
    exec(compile(score_source, "pets_tpl_code.zip!pets_tpl/humaneval/score.py", "exec"), score_module.__dict__)
from score import read_xlsx, weighted_prf, prf
OUT = ROOT/"results"/"analysis"/"rev"; OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)
if (HUMAN/"answer_key.json").exists():
    key = json.load(open(HUMAN/"answer_key.json", encoding="utf-8"))
else:
    with zipfile.ZipFile(ROOT.parent/"pets_tpl_code.zip") as archive:
        key = json.loads(archive.read("pets_tpl/humaneval/answer_key.json"))
items = {k["id"]: k for k in key["items"]}
anns = {}
for who, f in [("B", "annotate_B_completed.xlsx"), ("C", "annotate_C_answer.xlsx")]:
    export = HUMAN/"round1"/f"annotations_{who}.json"
    if export.exists():
        with open(export, encoding="utf-8") as stream:
            data = json.load(stream)
        anns[who] = data["answers"]
    else:
        workbook = HUMAN/"round1"/f
        if not workbook.exists():
            workbook = HUMAN/f
        label, a = read_xlsx(workbook); anns[label] = a
who = sorted(anns); print("annotators", who)
rows = []
for iid, k in items.items():
    labs = {w: anns[w][iid]["used"] == "yes" for w in who}
    chans = {w: (anns[w][iid].get("channel") or "none") if labs[w] else "none" for w in who}
    conf = {w: int(anns[w][iid].get("confidence", 0) or 0) for w in who}
    agree = len(set(labs.values())) == 1
    rows.append(dict(id=iid, stratum=k["stratum"], N=k["stratum_size"], n=k["sampled"], weight=k["weight"],
                     model=k["model"], condition=k["condition"], event=k["event_type"], domain=k["domain"],
                     j1=k["j1"], j2=k["j2"], j1_channel=k["j1_channel"], j2_channel=k["j2_channel"],
                     det=k["t1_direct"] or k["t1_tool"], consensus=k["j1"] and k["j2"],
                     agree=agree, human=labs[who[0]] if agree else None,
                     **{f"h_{w}": labs[w] for w in who}, **{f"hc_{w}": chans[w] for w in who},
                     **{f"conf_{w}": conf[w] for w in who}))
df = pd.DataFrame(rows)
# 1. strata table
st = df.groupby("stratum").agg(N=("N", "first"), n=("n", "first"), weight=("weight", "first"),
                               agree=("agree", "sum"), split=("agree", lambda x: (~x).sum()),
                               human_pos_among_agreed=("human", lambda x: int(x.dropna().sum()))).reset_index()
st["sampling_fraction"] = (st.n / st.N).round(4)
st.to_csv(OUT/"human_strata.csv", index=False); print(st.to_string())
print("check sum N =", st.N.sum(), " sum weights*n =", (st.weight*st.n).sum())
# 2. the split items
sp = df[~df.agree]
print("\nsplit items:", len(sp))
print(sp.groupby("stratum").size().to_string())
print(pd.crosstab(sp.j1, sp.j2))
print("who said yes among split:", {w: int(sp[f"h_{w}"].sum()) for w in who})
print(sp.groupby(["j1_channel"]).size().to_string())
print(sp.groupby("condition").size().to_string()); print(sp.groupby("event").size().to_string())
sp.to_csv(OUT/"human_split_items.csv", index=False)
# channel of the 'yes' annotator among split items
yes_ch = []
for _, r in sp.iterrows():
    for w in who:
        if r[f"h_{w}"]: yes_ch.append(r[f"hc_{w}"])
print("channel chosen by the annotator who said yes (split items):", pd.Series(yes_ch).value_counts().to_dict())
# 3. per-stratum confusion matrices (reference = agreed items)
ref = df[df.agree].copy(); ref["human"] = ref.human.astype(bool)
cm_rows = []
for det in ["j1", "j2", "consensus", "det"]:
    for s, d in ref.groupby("stratum"):
        p = prf(d[det], d.human); cm_rows.append(dict(detector=det, stratum=s, n=len(d), **p))
    p = prf(ref[det], ref.human); cm_rows.append(dict(detector=det, stratum="ALL(sample)", n=len(ref), **p))
    w = weighted_prf(ref[det], ref.human, ref.weight); cm_rows.append(dict(detector=det, stratum="ALL(weighted)", n=len(ref), **w))
cm = pd.DataFrame(cm_rows).round(3); cm.to_csv(OUT/"human_confusion_by_stratum.csv", index=False); print(cm.to_string())
# Descriptive stratum reweighting. The balanced sampler does not establish
# per-item inclusion probabilities, and disagreement items have been excluded.
w = ref.weight.to_numpy(); print("human descriptive weighted rate (agreed subset)", (w*ref.human).sum()/w.sum(), " j1 descriptive weighted rate", (w*ref.j1).sum()/w.sum())
# 4. per-channel judge performance. Classify each item by the channel the JUDGE assigned (j1) and by the HUMAN channel.
SEM = {"paraphrase", "category", "inference"}; EX = {"direct", "tool_arg"}
def cls(c): return "semantic" if c in SEM else ("exact/tool" if c in EX else "none")
ref["j1_cls"] = ref.j1_channel.map(cls); ref["j2_cls"] = ref.j2_channel.map(cls)
ref["h_cls"] = ref[f"hc_{who[0]}"].map(cls)  # agreed items: channel of annotator B (may differ from C)
hc_agree = (ref[f"hc_{who[0]}"] == ref[f"hc_{who[1]}"]).mean(); print("channel agreement among agreed-positive items:",
      round((ref[ref.human][f"hc_{who[0]}"] == ref[ref.human][f"hc_{who[1]}"]).mean(), 3))
out = []
for det, col in [("j1", "j1_cls"), ("j2", "j2_cls")]:
    for c, d in ref[ref[det]].groupby(col):   # positives flagged by the judge, by its channel
        tp = int(d.human.sum()); n = len(d); wtp = (d.weight*d.human).sum(); wn = d.weight.sum()
        out.append(dict(detector=det, judge_channel_class=c, n_flagged=n, precision_sample=round(tp/n, 3),
                        precision_weighted=round(wtp/wn, 3)))
pc = pd.DataFrame(out); pc.to_csv(OUT/"human_precision_by_channel.csv", index=False); print(pc.to_string())
# fine-grained by exact channel label
out = []
for det, col in [("j1", "j1_channel"), ("j2", "j2_channel")]:
    for c, d in ref[ref[det]].groupby(col):
        out.append(dict(detector=det, channel=c, n_flagged=len(d), precision=round(d.human.mean(), 3),
                        precision_weighted=round((d.weight*d.human).sum()/d.weight.sum(), 3)))
pcf = pd.DataFrame(out); pcf.to_csv(OUT/"human_precision_by_channel_fine.csv", index=False); print(pcf.to_string())
# recall by human channel (positives per human): fraction caught by j1 / j2 / det
out = []
for c, d in ref[ref.human].groupby("h_cls"):
    out.append(dict(human_channel_class=c, n_pos=len(d), j1_recall=round(d.j1.mean(), 3), j2_recall=round(d.j2.mean(), 3),
                    det_recall=round(d.det.mean(), 3)))
rc = pd.DataFrame(out); rc.to_csv(OUT/"human_recall_by_channel.csv", index=False); print(rc.to_string())
# T22: keep direct and tool-argument denominators separate. This is binary-use
# recall conditional on agreed positives, grouped by each annotator's channel;
# it does not require the detector to predict that same channel.
out = []
for annotator in who:
    for channel in ["direct", "tool_arg", "semantic"]:
        channels = SEM if channel == "semantic" else {channel}
        d = ref[ref.human & ref[f"hc_{annotator}"].isin(channels)]
        row = dict(annotator=annotator, human_channel_class=channel, n_pos=len(d))
        for detector in ["j1", "j2", "det"]:
            detected = int(d[detector].sum())
            row[f"{detector}_detected"] = detected
            row[f"{detector}_recall"] = round(detected / len(d), 3) if len(d) else float("nan")
        out.append(row)
rcf = pd.DataFrame(out); rcf.to_csv(OUT/"human_recall_fine.csv", index=False); print(rcf.to_string())
# human disagreement rate by judge channel class (all 300)
df["j1_cls"] = df.j1_channel.map(cls)
dd = df.groupby("j1_cls").agg(n=("agree", "size"), split_rate=("agree", lambda x: round(1-x.mean(), 3)),
                              boundary=("conf_"+who[0], lambda x: 0)).reset_index()
print(dd.to_string())
# semantic-only items: how many in sample / their human positives
sem = df[df.j1_cls == "semantic"]; print("semantic-flagged items", len(sem), "agreed", sem.agree.sum(), "human yes", sem.human.sum())
