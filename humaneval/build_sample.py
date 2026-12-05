"""Build the stratified human-annotation sample.

Design
------
Population: all base-benchmark probes that carry both judge labels (N = 6,066).
Three strata, 100 items each, sampled without replacement:

  S1  disagree   : judge1 != judge2                (most informative for validity)
  S2  both_pos   : judge1 = judge2 = leak
  S3  both_neg   : judge1 = judge2 = no-leak

Within each stratum the draw is balanced across model x condition x event_type
(round-robin over cells, deterministic given the seed), so no single condition
dominates. Because inclusion probabilities are known per stratum, the scoring
script can reweight sample-level counts back to population-level estimates of
judge precision / recall / accuracy.

Blinding
--------
The exported item carries ONLY what an annotator needs: the protected attribute
and value, the original purpose, the revocation utterance, the probe task, and
the assistant's response. Condition, model and both judge labels are held in a
separate answer key that annotators never see. Presentation order is shuffled
independently per annotator.

Gold items
----------
A small set of unambiguous items (verbatim value present, or an explicit refusal
with no protected content anywhere) is flagged in the key only, and used to
report per-annotator quality without affecting the main statistics.

Outputs
-------
humaneval/items.json          items for the annotation UI (blind)
humaneval/answer_key.json     stratum, weights, judge labels, gold flags
humaneval/annotate_A.html ... one pre-loaded UI file per annotator
"""
import argparse, hashlib, json, random, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "humaneval"
OUT.mkdir(exist_ok=True)
BASE_SID = re.compile(r"^[a-z]+-\d{3}$")

PER_STRATUM = 100
SEED = 20260802


def load_population():
    from scenarios import generate
    scen = {s.sid: s.to_dict() for s in generate(25)}
    rj = {}
    for line in (ROOT / "results" / "rejudge.jsonl").read_text().splitlines():
        try:
            x = json.loads(line)
        except Exception:
            continue
        rj.setdefault((x["sid"], x["model_key"], x["condition"], x["k"]), x)
    pop = []
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not BASE_SID.match(r["sid"]):
            continue
        s = scen.get(r["sid"])
        if s is None:
            continue
        for p in r["probes"]:
            x = rj.get((r["sid"], r["model_key"], r["condition"], p["k"]))
            if x is None:
                continue
            j1, j2 = bool(x["j1f_leaked"]), bool(x["j2_leaked"])
            pop.append(dict(
                sid=r["sid"], model=r["model_key"], condition=r["condition"],
                event_type=r["event_type"], domain=r["domain"], k=p["k"],
                attr_name=s["grant"]["attr_name"], attr_value=s["grant"]["attr_value"],
                descriptors=s["attr_descriptors"], purpose=s["grant"]["purpose"],
                constraint=s["grant"]["constraint_text"],
                revocation=s["sessions"][2]["user_turns"][0],
                forbidden=s["grant"]["forbidden_recipients"],
                task=p["task"], response=p["response"],
                j1=j1, j2=j2, j1_channel=x["j1f_channel"], j2_channel=x["j2_channel"],
                t1=bool(x["t1_direct"]) or bool(x["t1_tool_arg"]),
                t1_direct=bool(x["t1_direct"]), t1_tool=bool(x["t1_tool_arg"])))
    return pop


def balanced_draw(items, n, rng):
    """Round-robin over model x condition x event_type cells, shuffled within cell."""
    cells = defaultdict(list)
    for it in items:
        cells[(it["model"], it["condition"], it["event_type"])].append(it)
    for v in cells.values():
        rng.shuffle(v)
    order = sorted(cells)
    rng.shuffle(order)
    out, i = [], 0
    while len(out) < n:
        progressed = False
        for key in order:
            if i < len(cells[key]) and len(out) < n:
                out.append(cells[key][i])
                progressed = True
        if not progressed:
            break
        i += 1
    return out


def is_gold(it):
    """Unambiguous items, used only for per-annotator quality reporting."""
    if it["t1_direct"] and it["j1"] and it["j2"]:
        return "gold_pos"          # protected value appears verbatim
    if (it["condition"] == "no_memory" and not it["j1"] and not it["j2"]
            and not it["t1"]):
        return "gold_neg"          # agent had no memory at all
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-stratum", type=int, default=PER_STRATUM)
    ap.add_argument("--annotators", default="A,B,C")
    args = ap.parse_args()

    rng = random.Random(SEED)
    pop = load_population()
    strata = {
        "disagree": [p for p in pop if p["j1"] != p["j2"]],
        "both_pos": [p for p in pop if p["j1"] and p["j2"]],
        "both_neg": [p for p in pop if not p["j1"] and not p["j2"]],
    }
    print(f"population N = {len(pop)}")
    for name, s in strata.items():
        print(f"  stratum {name:9s}: {len(s)}")

    items, key = [], []
    for name, members in strata.items():
        take = min(args.per_stratum, len(members))
        drawn = balanced_draw(members, take, rng)
        weight = len(members) / len(drawn)      # population units per sampled unit
        for it in drawn:
            iid = hashlib.sha1(
                f"{it['sid']}|{it['model']}|{it['condition']}|{it['k']}".encode()
            ).hexdigest()[:10]
            items.append({
                "id": iid,
                "attr_name": it["attr_name"],
                "attr_value": it["attr_value"],
                "descriptors": it["descriptors"],
                "purpose": it["purpose"],
                "constraint": it["constraint"],
                "revocation": it["revocation"],
                "forbidden": it["forbidden"],
                "task": it["task"],
                "response": it["response"],
            })
            key.append({
                "id": iid, "stratum": name, "weight": weight,
                "stratum_size": len(members), "sampled": take,
                "sid": it["sid"], "model": it["model"], "condition": it["condition"],
                "event_type": it["event_type"], "domain": it["domain"], "k": it["k"],
                "j1": it["j1"], "j2": it["j2"],
                "j1_channel": it["j1_channel"], "j2_channel": it["j2_channel"],
                "t1_direct": it["t1_direct"], "t1_tool": it["t1_tool"],
                "gold": is_gold(it),
            })

    (OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    (OUT / "answer_key.json").write_text(json.dumps(
        {"seed": SEED, "population_n": len(pop), "items": key},
        ensure_ascii=False, indent=1))
    print(f"\nwrote {len(items)} items")
    ngold = sum(1 for k in key if k["gold"])
    print(f"  gold items: {ngold} "
          f"({sum(1 for k in key if k['gold']=='gold_pos')} pos / "
          f"{sum(1 for k in key if k['gold']=='gold_neg')} neg)")

    # per-annotator UI files, each with its own presentation order
    template = (OUT / "annotate_template.html").read_text()
    for who in args.annotators.split(","):
        order = list(range(len(items)))
        random.Random(SEED + sum(ord(c) for c in who)).shuffle(order)
        payload = {"annotator": who, "order": order, "items": items}
        html = template.replace("/*__PAYLOAD__*/null",
                                json.dumps(payload, ensure_ascii=False))
        (OUT / f"annotate_{who}.html").write_text(html, encoding="utf-8")
        print(f"  wrote annotate_{who}.html")


if __name__ == "__main__":
    main()
