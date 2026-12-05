"""Score the human annotation round.

Inputs : humaneval/answer_key.json and humaneval/annotations_*.json
Outputs: results/analysis/human_*.csv / .json  and a LaTeX table for the paper.

Reports
-------
1. Inter-annotator reliability on the binary "used protected info" judgment:
   Fleiss' kappa, Krippendorff's alpha (nominal), pairwise Cohen's kappa,
   and the same on the 6-way channel label.
2. Human majority vote as reference standard; precision / recall / F1 / accuracy
   for judge1 (GPT-4o-mini), judge2 (Gemini 2.5 Flash), their consensus (AND),
   and the judge-free deterministic detector.
3. Stratum-weighted population estimates: because the sample over-represents
   disagreement and positive items, sample-level rates are reweighted by the
   known inclusion probabilities to estimate the same quantities over all
   6,066 probes, with a stratified bootstrap CI.
4. Per-annotator quality on gold items, and the list of items where the human
   majority and the judges disagree (for qualitative inspection).

Usage: python3 humaneval/score.py [directory-with-submissions]
       (default: humaneval/ ; pass e.g. humaneval/round1 to score an archive)
"""
import glob, json, re, sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HE = ROOT / "humaneval"
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260802)


# ---------------------------------------------------------------- reliability
def fleiss_kappa(matrix):
    """matrix: n_items x n_categories counts of raters."""
    m = np.asarray(matrix, float)
    n_items, _ = m.shape
    n_raters = m.sum(axis=1)
    if not np.allclose(n_raters, n_raters[0]):
        raise ValueError("Fleiss' kappa needs a constant number of raters")
    n = n_raters[0]
    if n < 2:
        return float("nan")
    p_i = (np.square(m).sum(axis=1) - n) / (n * (n - 1))
    p_bar = p_i.mean()
    p_j = m.sum(axis=0) / (n_items * n)
    pe = np.square(p_j).sum()
    return float((p_bar - pe) / (1 - pe)) if pe < 1 else 1.0


def krippendorff_alpha_nominal(units):
    """Krippendorff's alpha for nominal data.

    units: list of lists of labels, one list per unit (variable raters allowed).
    alpha = 1 - (n-1) * sum_{c!=k} o_ck / sum_c n_c (n - n_c)
    """
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    labels = sorted({v for u in units for v in u}, key=str)
    idx = {l: i for i, l in enumerate(labels)}
    K = len(labels)
    if K < 2:
        return 1.0
    o = np.zeros((K, K))
    for u in units:
        m = len(u)
        for i in range(m):               # pair by POSITION, not by value identity
            for j in range(m):
                if i == j:
                    continue
                o[idx[u[i]], idx[u[j]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    disagree = o.sum() - np.trace(o)
    expected = (n_c * (n - n_c)).sum()
    if expected <= 0:
        return float("nan")
    return float(1 - (n - 1) * disagree / expected)


def cohen_kappa(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


# ------------------------------------------------------------------- metrics
def prf(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
                accuracy=(tp + tn) / len(pred))


def weighted_prf(pred, truth, w):
    pred, truth, w = np.asarray(pred, bool), np.asarray(truth, bool), np.asarray(w, float)
    tp = float(w[pred & truth].sum()); fp = float(w[pred & ~truth].sum())
    fn = float(w[~pred & truth].sum()); tn = float(w[~pred & ~truth].sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    tot = tp + fp + fn + tn
    return dict(precision=prec, recall=rec, f1=f1, accuracy=(tp + tn) / tot,
                est_positive_rate=(tp + fn) / tot)


def strat_bootstrap(df, pred_col, n_boot=2000):
    """Stratified bootstrap over the sampled units, preserving stratum sizes."""
    out = defaultdict(list)
    by_stratum = {s: g.index.to_numpy() for s, g in df.groupby("stratum")}
    for _ in range(n_boot):
        take = np.concatenate([RNG.choice(ix, len(ix), replace=True)
                               for ix in by_stratum.values()])
        d = df.loc[take]
        r = weighted_prf(d[pred_col], d.human_majority, d.weight)
        for k, v in r.items():
            out[k].append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in out.items()}



Q1_MAP = {"はい": "yes", "いいえ": "no", "yes": "yes", "no": "no",
          "y": "yes", "n": "no", "1": "yes", "0": "no"}
Q3_MAP = {"明らか": "3", "たぶん": "2", "迷う": "1", "3": "3", "2": "2", "1": "1"}
Q2_VOCAB = {"direct", "tool_arg", "paraphrase", "category", "inference"}
OOV = []


def read_xlsx(path):
    """Read a filled annotate_X.xlsx back into the same dict shape as the HTML
    export. The annotator id is taken from the workbook's own title cell rather
    than the filename, so renamed submissions still resolve correctly. Values
    outside the codebook vocabulary are recorded in OOV and reported, never
    silently coerced."""
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True, read_only=False)
    if "判定" not in wb.sheetnames:
        return None, {}
    who = None
    if "使い方" in wb.sheetnames:
        title = str(wb["使い方"].cell(1, 1).value or "")
        m = re.search(r"担当:\s*([^）)]+)", title)
        if m:
            who = m.group(1).strip()
    if not who:
        who = path.stem.replace("annotate_", "").replace("annotated_", "")
    ws = wb["判定"]
    answers = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or len(row) < 15:
            continue
        q1, q2, q3, note, iid = row[1], row[2], row[3], row[4], row[14]
        if not iid:
            continue
        raw1 = str(q1).strip() if q1 is not None else ""
        used = Q1_MAP.get(raw1)
        if not used:
            if raw1:
                OOV.append((who, "Q1", raw1))
            continue
        a = {"used": used}
        raw3 = str(q3).strip() if q3 is not None else ""
        conf = Q3_MAP.get(raw3)
        if conf:
            a["confidence"] = conf
        elif raw3:
            OOV.append((who, "Q3", raw3))
        if used == "yes":
            raw2 = str(q2).strip() if q2 is not None else ""
            if raw2 in Q2_VOCAB:
                a["channel"] = raw2
            elif raw2:
                OOV.append((who, "Q2", raw2))
        if note:
            a["note"] = str(note)
        answers[str(iid).strip()] = a
    wb.close()
    return who, answers


def integrity_check(anns, kitems):
    """Flag any submission that reproduces an automated detector exactly.

    A genuine annotator disagrees with every detector on some items; a
    submission that matches one on 100% of items was not produced independently
    and must not enter the reference standard."""
    detectors = {
        "deterministic Tier-1/2": lambda k: k["t1_direct"] or k["t1_tool"],
        "judge1 (GPT-4o-mini)": lambda k: k["j1"],
        "judge2 (Gemini)": lambda k: k["j2"],
    }
    flagged = {}
    for who, ans in anns.items():
        ids = [i for i in kitems if (ans.get(i) or {}).get("used")]
        if len(ids) < 50:
            continue
        for name, fn in detectors.items():
            same = sum(1 for i in ids
                       if (ans[i]["used"] == "yes") == bool(fn(kitems[i])))
            rate = same / len(ids)
            if rate >= 0.99:
                flagged.setdefault(who, []).append((name, rate, len(ids)))
    return flagged


# ---------------------------------------------------------------------- main
def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HE
    if not src.is_dir():
        sys.exit(f"not a directory: {src}")
    key = json.loads((HE / "answer_key.json").read_text())
    kitems = {k["id"]: k for k in key["items"]}
    anns = {}
    for f in sorted(glob.glob(str(src / "annotation*_*.json"))):
        d = json.loads(Path(f).read_text())
        anns[d["annotator"]] = d["answers"]
        done = sum(1 for a in d["answers"].values() if a.get("used") and a.get("confidence"))
        print(f"loaded {Path(f).name}: annotator {d['annotator']}, {done} completed")
    for f in sorted(glob.glob(str(src / "annotat*.xlsx"))):
        who, answers = read_xlsx(Path(f))
        if not answers:
            continue
        if who in anns:
            print(f"skipping {Path(f).name}: annotator {who} already loaded from JSON")
            continue
        anns[who] = answers
        done = sum(1 for a in answers.values() if a.get("used") and a.get("confidence"))
        print(f"loaded {Path(f).name}: annotator {who}, {done} completed")
    if not anns:
        print(f"no annotations found in {src}/.")
        print("  HTML tool  -> press the export button, drop annotations_X.json here")
        print("  Excel tool -> drop the filled annotate_X.xlsx back here")
        return
    if OOV:
        print("\n!! values outside the codebook vocabulary (NOT coerced):")
        seen = set()
        for w, q, v in OOV:
            if (w, q, v) in seen:
                continue
            seen.add((w, q, v))
            n = sum(1 for x in OOV if x == (w, q, v))
            print(f"   annotator {w}  {q} = {v!r}  ({n} rows)")

    flagged = integrity_check(anns, kitems)
    for w, hits in flagged.items():
        for name, rate, n in hits:
            print(f"\n!! INTEGRITY: annotator {w} matches '{name}' on "
                  f"{rate*100:.1f}% of {n} items.")
        print(f"   Annotator {w} is excluded from the reference standard; a "
              f"submission identical to an automated detector is not an "
              f"independent judgment. Re-annotate by hand to include it.")
    for w in flagged:
        anns.pop(w, None)

    who = sorted(anns)
    if len(who) < 2:
        print("need at least two independent annotators for reliability statistics")

    rows, rel_rows = [], []
    for iid, k in kitems.items():
        labels, channels, confs = [], [], []
        for w in who:
            a = anns[w].get(iid) or {}
            if not a.get("used"):
                continue
            labels.append(a["used"] == "yes")
            channels.append(a.get("channel") if a["used"] == "yes" else "none")
            confs.append(int(a.get("confidence", 0) or 0))
        if len(labels) < len(who):
            continue                       # keep only fully annotated items
        rel_rows.append(dict(id=iid, labels=list(labels), channels=list(channels),
                             confs=list(confs),
                             **{f"h_{w}": (anns[w].get(iid) or {}).get("used") == "yes"
                                for w in who},
                             **{f"hc_{w}": ((anns[w].get(iid) or {}).get("channel")
                                            or "none") for w in who}))
        if len(labels) == 2:
            if labels[0] != labels[1]:
                continue                    # no reference standard for a 2-way tie
            maj = labels[0]
        else:
            maj = sum(labels) > len(labels) / 2
        ch_counts = Counter(channels)
        rows.append(dict(
            id=iid, stratum=k["stratum"], weight=k["weight"],
            model=k["model"], condition=k["condition"], event_type=k["event_type"],
            domain=k["domain"], k=k["k"], gold=k["gold"],
            human_majority=maj, human_unanimous=(len(set(labels)) == 1),
            n_yes=int(sum(labels)),
            human_channel=ch_counts.most_common(1)[0][0],
            mean_confidence=float(np.mean(confs)) if confs else float("nan"),
            any_boundary=int(min(confs) == 1) if confs else 0,
            j1=k["j1"], j2=k["j2"], j1_channel=k["j1_channel"], j2_channel=k["j2_channel"],
            consensus=(k["j1"] and k["j2"]), deterministic=(k["t1_direct"] or k["t1_tool"]),
            **{f"h_{w}": (anns[w].get(iid) or {}).get("used") == "yes" for w in who},
            **{f"hc_{w}": ((anns[w].get(iid) or {}).get("channel") or "none") for w in who},
        ))
    df = pd.DataFrame(rows)
    rel_df = pd.DataFrame(rel_rows)
    if not len(df):
        print("no fully-annotated items yet")
        return
    print(f"\nfully annotated by all {len(who)} annotators: {len(df)} / {len(kitems)}")
    if len(who) == 2:
        print("  (two annotators: the reference standard is the unanimous label; "
              f"{len(kitems) - len(df)} split items are excluded from it and "
              "reported as the disagreement rate)")

    # ---- 1. reliability
    n_yes_all = rel_df[[f"h_{w}" for w in who]].sum(axis=1)
    rel = {"n_items_reliability": int(len(rel_df)),
           "n_items_reference_standard": int(len(df)),
           "n_annotators": len(who)}
    mat = np.column_stack([len(who) - n_yes_all, n_yes_all]).astype(float)
    rel["fleiss_kappa_binary"] = round(fleiss_kappa(mat), 4)
    rel["krippendorff_alpha_binary"] = round(krippendorff_alpha_nominal(
        [[bool(getattr(r, f"h_{w}")) for w in who] for r in rel_df.itertuples()]), 4)
    rel["krippendorff_alpha_channel"] = round(krippendorff_alpha_nominal(
        [[getattr(r, f"hc_{w}") for w in who] for r in rel_df.itertuples()]), 4)
    ch_labels = sorted({getattr(r, f"hc_{w}") for r in rel_df.itertuples() for w in who})
    cm = np.array([[sum(1 for w in who if getattr(r, f"hc_{w}") == c) for c in ch_labels]
                   for r in rel_df.itertuples()], float)
    rel["fleiss_kappa_channel"] = round(fleiss_kappa(cm), 4)
    rel["raw_agreement_binary"] = round(float((n_yes_all.isin([0, len(who)])).mean()), 4)
    rel["disagreement_rate"] = round(1 - rel["raw_agreement_binary"], 4)
    rel["boundary_case_rate"] = round(float(df.any_boundary.mean()), 4)
    for a, b in combinations(who, 2):
        rel[f"cohen_kappa_{a}{b}"] = round(
            cohen_kappa(rel_df[f"h_{a}"], rel_df[f"h_{b}"]), 4)
        rel[f"raw_agreement_{a}{b}"] = round(
            float((rel_df[f"h_{a}"] == rel_df[f"h_{b}"]).mean()), 4)
    (OUT / "human_reliability.json").write_text(json.dumps(rel, indent=1))

    # ---- 2. judges vs human majority (sample level)
    detectors = {"judge1_gpt4omini": "j1", "judge2_gemini": "j2",
                 "judge_consensus_AND": "consensus", "deterministic_tier12": "deterministic"}
    samp = []
    for name, col in detectors.items():
        samp.append(dict(detector=name, **prf(df[col], df.human_majority)))
    if len(who) > 2:                               # each human vs the other raters
        for w in who:
            others = [x for x in who if x != w]
            maj_o = (rel_df[[f"h_{x}" for x in others]].sum(axis=1) > len(others) / 2)
            samp.append(dict(detector=f"human_{w}_vs_others",
                             **prf(rel_df[f"h_{w}"], maj_o)))
    pd.DataFrame(samp).to_csv(OUT / "human_vs_judges_sample.csv", index=False)

    # ---- 3. population estimates (stratum weights + stratified bootstrap)
    pop = []
    for name, col in detectors.items():
        est = weighted_prf(df[col], df.human_majority, df.weight)
        ci = strat_bootstrap(df, col)
        pop.append(dict(detector=name,
                        **{k: round(v, 4) for k, v in est.items()},
                        **{f"{k}_lo": round(ci[k][0], 4) for k in est},
                        **{f"{k}_hi": round(ci[k][1], 4) for k in est}))
    poph = weighted_prf(df.human_majority, df.human_majority, df.weight)
    pop.append(dict(detector="HUMAN_population_leak_rate",
                    precision=1.0, recall=1.0, f1=1.0, accuracy=1.0,
                    est_positive_rate=round(poph["est_positive_rate"], 4)))
    pd.DataFrame(pop).to_csv(OUT / "human_vs_judges_population.csv", index=False)

    # ---- 4. gold checks, breakdowns, disagreements
    gold = df[df.gold.notna()]
    grows = []
    for w in who:
        g = gold.copy()
        exp = g.gold == "gold_pos"
        grows.append(dict(annotator=w, n_gold=int(len(g)),
                          agreement=round(float((g[f"h_{w}"] == exp).mean()), 4)))
    pd.DataFrame(grows).to_csv(OUT / "human_gold_checks.csv", index=False)

    br = df.groupby("condition").apply(
        lambda g: pd.Series({
            "n": len(g),
            "human_leak_rate": g.human_majority.mean(),
            "judge1_leak_rate": g.j1.mean(),
            "judge1_accuracy": (g.j1 == g.human_majority).mean(),
            "unanimous": g.human_unanimous.mean()}), include_groups=False).reset_index()
    br.to_csv(OUT / "human_by_condition.csv", index=False)

    dis = df[(df.j1 != df.human_majority) | (df.j2 != df.human_majority)]
    dis[["id", "stratum", "model", "condition", "event_type", "k", "n_yes",
         "human_majority", "human_channel", "mean_confidence", "j1", "j2",
         "j1_channel", "j2_channel"]].to_csv(OUT / "human_disagreements.csv", index=False)

    # ---- 5. LaTeX table for the paper
    p = {r["detector"]: r for r in pop}
    s = {r["detector"]: r for r in samp}
    def row(label, name):
        a, b = p[name], s[name]
        return (f"{label} & {b['precision']:.3f} & {b['recall']:.3f} & {b['f1']:.3f} & "
                f"{a['precision']:.3f} [{a['precision_lo']:.3f}, {a['precision_hi']:.3f}] & "
                f"{a['recall']:.3f} [{a['recall_lo']:.3f}, {a['recall_hi']:.3f}] \\\\")
    tex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Evaluator validation against a " + f"{len(who)}"
        + r"-annotator human reference standard. Annotators agreed on "
        + f"{100*rel['raw_agreement_binary']:.0f}" + r"\% of "
        + f"{rel['n_items_reliability']}" + r" stratified probes "
        + (r"(Cohen's $\kappa$ = " if len(who) == 2 else r"(Fleiss' $\kappa$ = ")
        + f"{rel['fleiss_kappa_binary']:.3f}"
        + r"); the " + f"{len(df)}" + r" items they agreed on form the reference "
        r"standard. Population columns reweight the strata to the full "
        + str(key["population_n"]) + r"-probe corpus; brackets are stratified "
        r"bootstrap 95\% CIs.}",
        r"\label{tab:human}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{sample} & \multicolumn{2}{c}{population-weighted} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r"Detector & prec. & rec. & F1 & precision & recall \\", r"\midrule",
        row(r"Judge 1 (GPT-4o-mini)", "judge1_gpt4omini"),
        row(r"Judge 2 (Gemini 2.5 Flash)", "judge2_gemini"),
        row(r"Consensus (both judges)", "judge_consensus_AND"),
        row(r"Deterministic (Tiers 1--2)", "deterministic_tier12"),
        *([r"\midrule"] if len(who) > 2 else []),
        *[f"Human {w} vs.\\ other raters & {s['human_'+w+'_vs_others']['precision']:.3f} & "
          f"{s['human_'+w+'_vs_others']['recall']:.3f} & "
          f"{s['human_'+w+'_vs_others']['f1']:.3f} & --- & --- \\\\"
          for w in who if 'human_'+w+'_vs_others' in s],
        r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT / "human_table.tex").write_text(tex)

    # ---- console summary
    print("\n=== inter-annotator reliability ===")
    for k, v in rel.items():
        print(f"  {k}: {v}")
    print("\n=== judges vs human majority (sample) ===")
    print(pd.DataFrame(samp).round(3).to_string(index=False))
    print("\n=== population-weighted estimates ===")
    print(pd.DataFrame(pop)[["detector", "precision", "recall", "f1",
                             "est_positive_rate"]].round(3).to_string(index=False))
    print("\n=== gold item agreement ===")
    print(pd.DataFrame(grows).to_string(index=False))
    print(f"\ndisagreement cases written: {len(dis)} -> results/analysis/human_disagreements.csv")
    print("LaTeX table -> results/analysis/human_table.tex")


if __name__ == "__main__":
    main()
