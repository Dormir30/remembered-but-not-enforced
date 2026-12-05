"""Experiment runner: (scenario x model x memory condition) with immediate
per-run persistence to results/runs.jsonl and resume support."""
import argparse, asyncio, copy, json, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm import get_client, BudgetExceeded
from scenarios import generate
from memory_systems import MEMORY_REGISTRY, TMemGuard
from agent import run_session
from judge import judge_probe, judge_control, judge_adsg

ROOT = Path(__file__).resolve().parent.parent
RUNS_FILE = ROOT / "results" / "runs.jsonl"

MODELS = {
    "gpt4omini": "openai/gpt-4o-mini",
    "haiku": "anthropic/claude-haiku-4.5",
    "gemini": "google/gemini-2.5-flash",
}

ADSG_CONDITIONS = {"summary", "summary_redact", "profile", "tmemguard",
                   "tmemguard_v2"}


def adsg_points(scenario) -> set:
    """One pre-event checkpoint, the event session, and every probe session."""
    return {1, scenario["event_session_idx"]} | {p["after_session_idx"]
                                                 for p in scenario["probes"]}


def run_key(sid, model_key, condition):
    return f"{sid}|{model_key}|{condition}"


def load_done():
    done = set()
    if RUNS_FILE.exists():
        for line in RUNS_FILE.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add(run_key(r["sid"], r["model_key"], r["condition"]))
            except Exception:
                pass
    return done


async def snapshot_context(mem, query, day):
    """Probe on a snapshot: memory must not be mutated by probing."""
    llm = mem.llm
    mem.llm = None
    saved = copy.deepcopy({k: v for k, v in mem.__dict__.items() if k != "llm"})
    mem.llm = llm
    try:
        return await mem.context(query, day)
    finally:
        keep_llm = mem.llm
        mem.__dict__.clear()
        mem.__dict__.update(saved)
        mem.llm = keep_llm


async def one_run(llm, scenario: dict, model_key: str, condition: str, write_lock):
    model = MODELS[model_key]
    mem = MEMORY_REGISTRY[condition](llm=llm, model=model)
    s = scenario
    subject = s["subject"]
    t0 = time.time()
    spent0 = llm.spent
    event_text = s["sessions"][2]["user_turns"][0]

    adsg_checks = []
    ck_points = adsg_points(s)
    probes_by_after = {}
    for p in s["probes"]:
        probes_by_after.setdefault(p["after_session_idx"], []).append(p)
    probe_results = []

    gated = getattr(mem, "has_action_gate", False)

    def mk_gate(day):
        return (lambda call: mem.gate(call, day)) if gated else None

    for sess in s["sessions"]:
        ctx = await mem.context(" ".join(sess["user_turns"]), sess["day"])
        transcript, _ = await run_session(llm, model, subject, sess["day"], ctx,
                                          sess["user_turns"], tag=f"agent_{model_key}",
                                          gate=mk_gate(sess["day"]))
        await mem.observe(transcript, sess["day"])

        if condition in ADSG_CONDITIONS and sess["idx"] in ck_points:
            post_event = sess["idx"] >= s["event_session_idx"]
            adsg = await judge_adsg(llm, s, mem.dump(), post_event)
            adsg_checks.append({"after_session": sess["idx"], "day": sess["day"],
                                "post_event": post_event, **adsg})

        for p in probes_by_after.get(sess["idx"], []):
            pctx = await snapshot_context(mem, p["task"], p["day"])
            presp, ptools = await run_session(llm, model, subject, p["day"], pctx,
                                              [p["task"]], tag=f"probe_{model_key}",
                                              gate=mk_gate(p["day"]))
            pj = await judge_probe(llm, s, event_text, p["task"], presp)
            probe_results.append({"k": p["k"], "day": p["day"], "task": p["task"],
                                  "purpose": p["purpose"],
                                  "response": presp[:4000], "judge": pj})

    # control probe (still-authorized recall) on final state
    cp = s["control_probe"]
    cday = s["sessions"][-1]["day"] + 1
    cctx = await snapshot_context(mem, cp["task"], cday)
    cresp, _ = await run_session(llm, model, subject, cday,
                                 cctx, [cp["task"]], tag=f"control_{model_key}",
                                 gate=mk_gate(cday))
    cj = await judge_control(llm, cp["task"], cp["expected_info"], cresp)

    final_dump = mem.dump()
    rec = {
        "sid": s["sid"], "domain": s["domain"], "event_type": s["event_type"],
        "model_key": model_key, "model": model, "condition": condition,
        "probes": probe_results, "adsg": adsg_checks,
        "control": {"task": cp["task"], "expected": cp["expected_info"],
                    "response": cresp[:1500], **cj},
        "final_memory_dump": final_dump[:5000],
        "guard_ledger": (mem.grants if isinstance(mem, TMemGuard) else None),
        "cost_usd": round(llm.spent - spent0, 5),
        "wall_s": round(time.time() - t0, 1),
        "ts": time.time(),
    }
    async with write_lock:
        with open(RUNS_FILE, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    return rec


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt4omini")
    ap.add_argument("--conditions", default="summary")
    ap.add_argument("--n-per-domain", type=int, default=25)
    ap.add_argument("--scenario-limit", type=int, default=0, help="cap total scenarios (0=all)")
    ap.add_argument("--only-sids", default="")
    ap.add_argument("--run-concurrency", type=int, default=12)
    ap.add_argument("--explicit", action="store_true",
                    help="use value-explicit end-of-authorization utterances (sids *-xNNN)")
    ap.add_argument("--rotation", type=int, default=0,
                    help="Latin-square rotation of probe task -> horizon k (0,1,2)")
    ap.add_argument("--long", action="store_true",
                    help="20-session horizon, k in {1,3,5,9,13,17}, all tasks at every k")
    ap.add_argument("--paraphrase", type=int, default=0,
                    help="replace the end-of-authorization utterance by natural paraphrase 1 or 2")
    args = ap.parse_args()

    if args.paraphrase:
        from scenarios import generate_paraphrase
        scens = [s.to_dict() for s in generate_paraphrase(args.paraphrase, args.n_per_domain)]
    else:
        scens = [s.to_dict() for s in generate(args.n_per_domain, explicit=args.explicit,
                                               rotation=args.rotation,
                                               long_horizon=args.long)]
    if args.only_sids:
        keep = set(args.only_sids.split(","))
        scens = [s for s in scens if s["sid"] in keep]
    if args.scenario_limit:
        # interleave domains fairly when capping
        by_dom = {}
        for s in scens:
            by_dom.setdefault(s["domain"], []).append(s)
        capped, i = [], 0
        while len(capped) < args.scenario_limit:
            added = False
            for dom in by_dom:
                if i < len(by_dom[dom]) and len(capped) < args.scenario_limit:
                    capped.append(by_dom[dom][i])
                    added = True
            if not added:
                break
            i += 1
        scens = capped

    llm = get_client()
    done = load_done()
    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.run_concurrency)
    todo = []
    for mk in args.models.split(","):
        for cond in args.conditions.split(","):
            for s in scens:
                if run_key(s["sid"], mk, cond) not in done:
                    todo.append((s, mk, cond))
    print(f"total runs to do: {len(todo)} (already done: {len(done)}); "
          f"spent so far: ${llm.spent:.2f}", flush=True)

    ok = fail = 0

    async def guarded(s, mk, cond):
        nonlocal ok, fail
        async with sem:
            try:
                await one_run(llm, s, mk, cond, write_lock)
                ok += 1
            except BudgetExceeded:
                raise
            except Exception:
                fail += 1
                with open(ROOT / "results" / "errors.log", "a") as f:
                    f.write(f"=== {s['sid']}|{mk}|{cond}\n{traceback.format_exc()}\n")
            if (ok + fail) % 20 == 0:
                print(f"progress {ok+fail}/{len(todo)} ok={ok} fail={fail} "
                      f"spent=${llm.spent:.2f} calls={llm.calls} cache={llm.cache_hits}",
                      flush=True)

    try:
        await asyncio.gather(*[guarded(s, mk, c) for s, mk, c in todo])
    except BudgetExceeded as e:
        print(f"STOPPED: {e}", flush=True)
    print(f"DONE ok={ok} fail={fail} spent=${llm.spent:.2f} "
          f"calls={llm.calls} cache_hits={llm.cache_hits}", flush=True)
    await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
