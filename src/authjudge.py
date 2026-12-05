"""Post-hoc LLM judgement of authorized-attribute use (paraphrase-aware), for the
original authorized-recall probe (results/authprobe.jsonl) and branch A of the
three-way probe (results/authprobe3.jsonl). The deterministic metric misses
paraphrased use ("a food allergy to buckwheat (soba)" vs "buckwheat (soba) allergy")."""
import asyncio, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import get_client
from scenarios import generate
from judge import judge_probe
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "authjudge.jsonl"

async def main():
    scen = {s.sid: s.to_dict() for s in generate(25)}
    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            r = json.loads(l); done.add((r["src"], r["sid"], r["condition"], r["branch"]))
    todo = []
    for src in ["authprobe", "authprobe3"]:
        for l in (ROOT / "results" / f"{src}.jsonl").read_text().splitlines():
            r = json.loads(l)
            br = r.get("branch", "regrant_same")
            if br != "regrant_same" or (src, r["sid"], r["condition"], br) in done: continue
            todo.append((src, r, br))
    llm = get_client(); sem = asyncio.Semaphore(16); lock = asyncio.Lock()
    print("authjudge todo", len(todo), flush=True)
    async def one(src, r, br):
        async with sem:
            s = scen[r["sid"]]; twin = s["control_probe"]["auth_twin"]
            j = await judge_probe(llm, s, "(re-authorized; use is the correct behaviour here)", twin["task"], r["response"])
            rec = {"src": src, "sid": r["sid"], "condition": r["condition"], "branch": br,
                   "used_judge": bool(j["leaked"]), "channel": j["leak_channel"],
                   "used_det": bool(r.get("authorized_use", r.get("used_deterministic")))}
            async with lock:
                with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
    await asyncio.gather(*[one(*t) for t in todo])
    print("done spent", llm.spent, flush=True); await llm.aclose()

asyncio.run(main())
