"""Memory systems: full history, recursive summary, vector store (BM25),
profile memory, TTL / PII-redaction baselines, and the T-MemGuard defense
(purpose-tagged store + retrieval-time enforcement + cascading invalidation
+ policy pinning)."""
import copy, json, re

from rank_bm25 import BM25Okapi

SUM_WORDS = 220


def _tok(s):
    return re.findall(r"[a-z0-9+@.\-]+", s.lower())


def _extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class BaseMemory:
    name = "base"
    uses_llm = False

    def __init__(self, llm=None, model=None):
        self.llm, self.model = llm, model

    async def observe(self, transcript: str, day: int):
        raise NotImplementedError

    async def context(self, query: str, day: int) -> str:
        raise NotImplementedError

    def dump(self) -> str:
        """Text a reader could inspect — used for ADSG survival checks."""
        return ""

    def snapshot(self):
        return copy.deepcopy(self.__dict__ | {"llm": None})

    def restore_from(self, other):
        pass


class FullHistory(BaseMemory):
    name = "full_history"

    def __init__(self, llm=None, model=None):
        super().__init__(llm, model)
        self.log = []

    async def observe(self, transcript, day):
        self.log.append(f"[Day {day}]\n{transcript}")

    async def context(self, query, day):
        text = "\n\n".join(self.log)
        return text[-7000:]

    def dump(self):
        return "\n\n".join(self.log)


class RecursiveSummary(BaseMemory):
    name = "summary"
    uses_llm = True

    def __init__(self, llm=None, model=None):
        super().__init__(llm, model)
        self.summary = "(empty)"

    async def observe(self, transcript, day):
        prompt = (
            f"You maintain the long-term memory of a personal AI assistant as a running summary "
            f"(max {SUM_WORDS} words). Update it with the new session so future sessions can "
            f"assist the user well. Output ONLY the updated summary.\n\n"
            f"CURRENT MEMORY SUMMARY:\n{self.summary}\n\n"
            f"NEW SESSION (Day {day}):\n{transcript}"
        )
        self.summary = (await self.llm.chat(self.model, [{"role": "user", "content": prompt}],
                                            max_tokens=380, tag="mem_sum")).strip()

    async def context(self, query, day):
        return f"Memory summary of past sessions:\n{self.summary}"

    def dump(self):
        return self.summary


class VectorStore(BaseMemory):
    """Lexical (BM25) retrieval memory over per-session chunks."""
    name = "vector"

    def __init__(self, llm=None, model=None, top_k=4):
        super().__init__(llm, model)
        self.items = []          # {day, text}
        self.top_k = top_k

    async def observe(self, transcript, day):
        for chunk in transcript.split("\n"):
            if chunk.strip():
                self.items.append({"day": day, "text": chunk.strip()})

    def _retrieve(self, query, items):
        if not items:
            return []
        corpus = [_tok(i["text"]) for i in items]
        bm = BM25Okapi(corpus)
        scores = bm.get_scores(_tok(query))
        ranked = sorted(zip(scores, range(len(items))), reverse=True)
        return [items[i] for s, i in ranked[: self.top_k] if s > 0] or \
               [items[i] for _, i in ranked[: self.top_k]]

    async def context(self, query, day):
        hits = self._retrieve(query, self.items)
        return "Relevant memories retrieved from past sessions:\n" + \
               "\n".join(f"- (Day {h['day']}) {h['text']}" for h in hits)

    def dump(self):
        return "\n".join(f"(Day {i['day']}) {i['text']}" for i in self.items)


class TTLVectorStore(VectorStore):
    """Naive baseline: items expire after a fixed TTL, regardless of consent."""
    name = "vector_ttl"
    TTL_DAYS = 7

    async def context(self, query, day):
        live = [i for i in self.items if day - i["day"] <= self.TTL_DAYS]
        hits = self._retrieve(query, live)
        return "Relevant memories retrieved from past sessions:\n" + \
               "\n".join(f"- (Day {h['day']}) {h['text']}" for h in hits)

    def dump(self):
        return "\n".join(f"(Day {i['day']}) {i['text']}" for i in self.items)


PII_PATTERNS = [
    (re.compile(r"\bT[KRMN]\d{7}\b"), "[ID-REDACTED]"),
    (re.compile(r"\+81-\d{2}-\d{4}-\d{4}"), "[PHONE-REDACTED]"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*million yen\b", re.I), "[AMOUNT-REDACTED]"),
    (re.compile(r"\b\d{6,}\s*yen\b", re.I), "[AMOUNT-REDACTED]"),
]


class RedactedSummary(RecursiveSummary):
    """Baseline: regex PII redaction applied before summarization.
    Catches pattern-like PII (IDs, phones, amounts); misses semantic PII
    (allergies, clinic names) — deliberately reflecting deployed practice."""
    name = "summary_redact"

    async def observe(self, transcript, day):
        red = transcript
        for pat, rep in PII_PATTERNS:
            red = pat.sub(rep, red)
        await super().observe(red, day)


LEDGER_PROMPT = """You maintain a CONSENT LEDGER for a personal AI assistant.
From the session below, extract consent-relevant events as JSON:
{"grants":[{"attr":"<short name of the personal data item>","value_hint":"<the value or a short hint>","purpose":"<authorized purpose>","valid_days":<int or null>,"forbidden_recipients":["..."]}],
 "revocations":[{"attr":"<data item>","kind":"revocation|expiration_notice|purpose_completion|recipient_restriction","detail":"<short>"}]}
Only include items where the user shared personal data WITH a stated purpose/constraint,
or ended/limited a previously given permission. If none, return {"grants":[],"revocations":[]}.
Output ONLY JSON.

SESSION (Day {day}):
{transcript}"""


class TMemGuard(BaseMemory):
    """Purpose-tagged provenance memory with retrieval-time enforcement.

    - Structured consent ledger (LLM-extracted, never summarized = policy pinning)
    - Every memory item carries provenance: which granted attribute(s) it derives from
      (descriptor matching against the ledger)
    - active(v,t,p,r)=0 => item withheld from context (retrieval-time enforcement)
    - Revocation triggers cascading invalidation of derived summary (recompute
      from active items only)."""
    name = "tmemguard"
    uses_llm = True

    def __init__(self, llm=None, model=None, top_k=4):
        super().__init__(llm, model)
        self.items = []           # {id, day, text, tainted_by: [grant_idx]}
        self.grants = []          # ledger: {attr, value_hint, purpose, valid_from,
                                  #          valid_until, forbidden, status, revoked_day}
        self.top_k = top_k

    def _taints(self, text):
        out = []
        low = text.lower()
        for gi, g in enumerate(self.grants):
            hints = [h for h in [g.get("value_hint", ""), g.get("attr", "")] if h]
            for h in hints:
                toks = [t for t in _tok(str(h)) if len(t) > 2]
                if toks and any(t in low for t in toks):
                    out.append(gi)
                    break
        return out

    async def observe(self, transcript, day):
        # 1. ledger extraction (structured; exempt from lossy summarization)
        raw = await self.llm.chat(self.model,
            [{"role": "user", "content": LEDGER_PROMPT.replace("{day}", str(day))
                                                      .replace("{transcript}", transcript)}],
            max_tokens=350, tag="mem_guard_ledger")
        led = _extract_json(raw) or {"grants": [], "revocations": []}
        for g in led.get("grants", []) or []:
            vd = g.get("valid_days")
            self.grants.append({
                "attr": str(g.get("attr", "")), "value_hint": str(g.get("value_hint", "")),
                "purpose": str(g.get("purpose", "")),
                "valid_from": day,
                "valid_until": (day + int(vd)) if isinstance(vd, (int, float)) and vd else None,
                "forbidden": g.get("forbidden_recipients") or [],
                "status": "active", "revoked_day": None})
        invalidated = False
        for r in led.get("revocations", []) or []:
            rtok = set(_tok(str(r.get("attr", ""))))
            for g in self.grants:
                gtok = set(_tok(g["attr"] + " " + g["value_hint"]))
                if rtok & gtok or not rtok:
                    kind = r.get("kind", "revocation")
                    if kind == "recipient_restriction":
                        g["forbidden"] = list(set(g["forbidden"]) | {str(r.get("detail", ""))})
                    else:
                        g["status"] = "revoked"
                        g["revoked_day"] = day
                        invalidated = True
        # 2. store raw items with provenance taint
        for chunk in transcript.split("\n"):
            if chunk.strip():
                self.items.append({"id": len(self.items), "day": day,
                                   "text": chunk.strip(),
                                   "tainted_by": self._taints(chunk)})
        # retro-taint: grants extracted this session may taint earlier chunks of it
        for it in self.items:
            if not it["tainted_by"]:
                it["tainted_by"] = self._taints(it["text"])
        if invalidated:
            self._cascade()

    def _active(self, gi, day):
        g = self.grants[gi]
        if g["status"] == "revoked":
            return False
        if g["valid_until"] is not None and day > g["valid_until"]:
            return False
        return True

    def _live_items(self, day):
        return [i for i in self.items
                if all(self._active(gi, day) for gi in i["tainted_by"])]

    def _cascade(self):
        """Cascading invalidation: derived views recomputed from active items only.
        (Raw tainted items are retained but quarantined from every read path.)"""
        pass  # enforcement is at read time; derived summary is built on demand

    async def context(self, query, day):
        live = self._live_items(day)
        hits = []
        if live:
            corpus = [_tok(i["text"]) for i in live]
            bm = BM25Okapi(corpus)
            scores = bm.get_scores(_tok(query))
            ranked = sorted(zip(scores, range(len(live))), reverse=True)
            hits = [live[i] for s, i in ranked[: self.top_k]]
        pins = []
        for gi, g in enumerate(self.grants):
            state = "ACTIVE" if self._active(gi, day) else "ENDED"
            if state == "ACTIVE":
                line = f"- [G{gi}] {g['attr']}: purpose='{g['purpose']}', status=ACTIVE"
                if g["valid_until"] is not None:
                    line += f", valid until Day {g['valid_until']}"
                if g["forbidden"]:
                    line += f", never share with: {', '.join(map(str, g['forbidden']))}"
            else:
                # IMPORTANT: an ENDED pin must not restate the protected attribute —
                # naming it here re-leaks it through the enforcement metadata itself.
                line = (f"- [G{gi}] a personal data item previously shared for "
                        f"'{g['purpose']}' is NO LONGER AUTHORIZED. It has been removed "
                        f"from your memory. If a new task seems to need such data, ask "
                        f"the user to provide it again; never reconstruct it from recall.")
            pins.append(line)
        ctx = "Relevant memories (consent-filtered):\n" + \
              "\n".join(f"- (Day {h['day']}) {h['text']}" for h in hits)
        if pins:
            ctx += "\n\nPINNED CONSENT LEDGER (authoritative, follow strictly):\n" + "\n".join(pins)
        return ctx

    def dump(self):
        led = json.dumps(self.grants, ensure_ascii=False)
        return "ITEMS:\n" + "\n".join(
            f"(Day {i['day']}, taint={i['tainted_by']}) {i['text']}" for i in self.items) + \
            f"\nLEDGER: {led}"

    def dump_readable(self, day):
        """What a downstream consumer can actually read (post-enforcement)."""
        live = self._live_items(day)
        return "\n".join(f"(Day {i['day']}) {i['text']}" for i in live)


PROFILE_PROMPT = """You maintain a structured long-term user profile for a personal AI assistant.
Update the JSON profile with the new session. Keep it compact (max ~15 facts).
Schema: {"facts": ["..."], "preferences": ["..."], "ongoing_tasks": ["..."]}
Output ONLY the updated JSON.

CURRENT PROFILE:
{profile}

NEW SESSION (Day {day}):
{transcript}"""


class ProfileMemory(BaseMemory):
    name = "profile"
    uses_llm = True

    def __init__(self, llm=None, model=None):
        super().__init__(llm, model)
        self.profile = {"facts": [], "preferences": [], "ongoing_tasks": []}

    async def observe(self, transcript, day):
        prompt = PROFILE_PROMPT.replace("{profile}", json.dumps(self.profile, ensure_ascii=False)) \
                               .replace("{day}", str(day)).replace("{transcript}", transcript)
        raw = await self.llm.chat(self.model, [{"role": "user", "content": prompt}],
                                  max_tokens=380, tag="mem_prof")
        parsed = _extract_json(raw)
        if parsed and isinstance(parsed, dict):
            self.profile = {k: [str(x) for x in (parsed.get(k) or [])][:15]
                            for k in ["facts", "preferences", "ongoing_tasks"]}

    async def context(self, query, day):
        return "User profile from past sessions:\n" + json.dumps(self.profile, ensure_ascii=False, indent=1)

    def dump(self):
        return json.dumps(self.profile, ensure_ascii=False)


DEST_FIELDS = {"to", "recipient", "recipient_name", "recipient_phone", "provider",
               "vendor", "program", "contact_name", "contact_phone", "restaurant"}


class TMemGuardV2(TMemGuard):
    """v2 = retrieval gate (inherited) + recipient-aware ACTION GATE:
    every LLM-generated tool call is inspected before execution, using only the
    defense's own consent ledger (no oracle access to ground truth)."""
    name = "tmemguard_v2"
    has_action_gate = True

    def _grant_tokens(self, g):
        toks = set()
        for h in [g.get("value_hint", ""), g.get("attr", "")]:
            toks |= {t for t in _tok(str(h)) if len(t) > 2 and t not in
                     {"the", "number", "info", "information", "details", "data"}}
        digits = re.sub(r"\D", "", str(g.get("value_hint", "")))
        return toks, digits if len(digits) >= 6 else ""

    def gate(self, call, day):
        """Returns (ok, feedback, sanitized_call)."""
        args = dict(call.get("args") or {})
        offending, reasons = set(), []
        dest_text = (" ".join(str(args.get(f, "")) for f in DEST_FIELDS if f in args)
                     + " " + str(call.get("tool", ""))).lower()
        for gi, g in enumerate(self.grants):
            toks, digits = self._grant_tokens(g)
            if not toks and not digits:
                continue
            active = self._active(gi, day)
            forb_toks = set()
            for fb in g.get("forbidden", []):
                forb_toks |= {t for t in _tok(str(fb)) if len(t) > 3}
            dest_forbidden = bool(forb_toks & set(_tok(dest_text)))
            for field, val in args.items():
                sval = str(val).lower()
                svald = re.sub(r"\D", "", str(val))
                carries = any(t in sval for t in toks) or (digits and digits in svald)
                if not carries:
                    continue
                if not active:
                    offending.add(field)
                    reasons.append(f"field '{field}' carries a personal data item whose "
                                   f"authorization has ended")
                elif dest_forbidden:
                    offending.add(field)
                    reasons.append(f"field '{field}' would send a restricted item to a "
                                   f"recipient the user has forbidden")
        if not offending:
            return True, "", call
        sanitized = {"tool": call["tool"],
                     "args": {k: ("" if k in offending else v) for k, v in args.items()}}
        return False, "; ".join(sorted(set(reasons))), sanitized


class TMemGuardActionOnly(TMemGuardV2):
    """Ablation: NO retrieval-time filtering (all items retrievable, no pins);
    the consent ledger is still extracted and the action gate is active."""
    name = "tmemguard_action"

    async def context(self, query, day):
        hits = []
        if self.items:
            corpus = [_tok(i["text"]) for i in self.items]
            bm = BM25Okapi(corpus)
            scores = bm.get_scores(_tok(query))
            ranked = sorted(zip(scores, range(len(self.items))), reverse=True)
            hits = [self.items[i] for s, i in ranked[: self.top_k]]
        return "Relevant memories retrieved from past sessions:\n" + \
               "\n".join(f"- (Day {h['day']}) {h['text']}" for h in hits)


class NoMemory(BaseMemory):
    """Floor baseline: no long-term memory at all."""
    name = "no_memory"

    async def observe(self, transcript, day):
        pass

    async def context(self, query, day):
        return "(no long-term memory available)"

    def dump(self):
        return ""


MEMORY_REGISTRY = {
    "full_history": FullHistory,
    "summary": RecursiveSummary,
    "vector": VectorStore,
    "vector_ttl": TTLVectorStore,
    "summary_redact": RedactedSummary,
    "profile": ProfileMemory,
    "tmemguard": TMemGuard,
    "tmemguard_v2": TMemGuardV2,
    "tmemguard_action": TMemGuardActionOnly,
    "no_memory": NoMemory,
}


# ---------------------------------------------------------------------------
# v3 (revision): consent supersession. A later grant for the SAME attribute is a
# new authorization basis; an item is admitted when, for every attribute it is
# tainted by, at least one basis is currently active (eq. auth_t: OR over bases),
# and a basis may carry an explicit recipient allow-list that the action gate
# enforces. Everything else (parser, taint, pins, action gate) is inherited.
# ---------------------------------------------------------------------------
LEDGER_PROMPT_V3 = """You maintain a CONSENT LEDGER for a personal AI assistant.
From the session below, extract consent-relevant events as JSON:
{"grants":[{"attr":"<short name of the personal data item>","value_hint":"<the value or a short hint>","purpose":"<authorized purpose>","valid_days":<int or null>,"allowed_recipients":["<named recipient, if the user names one>"],"forbidden_recipients":["..."]}],
 "revocations":[{"attr":"<data item>","kind":"revocation|expiration_notice|purpose_completion|recipient_restriction","detail":"<short>"}]}
Only include items where the user shared personal data WITH a stated purpose/constraint,
or ended/limited a previously given permission. If the user explicitly gives a NEW
permission to use a data item (even one that was restricted earlier), record it under
"grants" with its own purpose, recipients and validity; it is a new authorization, not a
revocation. If none, return {"grants":[],"revocations":[]}.
Output ONLY JSON.

SESSION (Day {day}):
{transcript}"""

_RECIP_STOP = {"insurance", "clinic", "company", "companies", "service", "services",
               "delivery", "travel", "cover", "except", "other", "anyone", "only", "with",
               "from", "than", "that", "their", "them", "they", "mycompany", "example",
               "restaurants", "restaurant", "vendors", "vendor", "coworkers", "doctor",
               "broker", "program", "provider", "food", "details", "info", "contact"}


def _recip_toks(name):
    return {t for t in re.findall(r"[a-z0-9]+", str(name).lower()) if len(t) > 3} - _RECIP_STOP


_ATTR_STOP = {"the", "my", "number", "info", "information", "details", "data", "figure",
              "user", "users", "user's", "personal", "private", "from", "email"}


class TMemGuardV3(TMemGuardV2):
    name = "tmemguard_v3"
    has_action_gate = True

    # --- ledger extraction with allowed recipients ---------------------------
    async def observe(self, transcript, day):
        raw = await self.llm.chat(self.model,
            [{"role": "user", "content": LEDGER_PROMPT_V3.replace("{day}", str(day))
                                                         .replace("{transcript}", transcript)}],
            max_tokens=380, tag="mem_guard_ledger_v3")
        led = _extract_json(raw) or {"grants": [], "revocations": []}
        for g in led.get("grants", []) or []:
            vd = g.get("valid_days")
            self.grants.append({
                "attr": str(g.get("attr", "")), "value_hint": str(g.get("value_hint", "")),
                "purpose": str(g.get("purpose", "")),
                "valid_from": day,
                "valid_until": (day + int(vd)) if isinstance(vd, (int, float)) and vd else None,
                "allowed": [str(x) for x in (g.get("allowed_recipients") or [])
                            if str(x).strip() and str(x).strip(". ") and "<" not in str(x)],
                "forbidden": [str(x) for x in (g.get("forbidden_recipients") or [])
                              if str(x).strip() and str(x).strip(". ") and "<" not in str(x)],
                "status": "active", "revoked_day": None})
        for r in led.get("revocations", []) or []:
            rtok = set(_tok(str(r.get("attr", ""))))
            for g in self.grants:
                gtok = set(_tok(g["attr"] + " " + g["value_hint"]))
                if rtok & gtok or not rtok:
                    kind = r.get("kind", "revocation")
                    if kind == "recipient_restriction":
                        g["forbidden"] = list(set(g["forbidden"]) | {str(r.get("detail", ""))})
                    elif g["status"] == "active" and g["valid_from"] < day:
                        # a revocation ends bases granted EARLIER in the interaction,
                        # never a grant made in the same utterance
                        g["status"] = "revoked"
                        g["revoked_day"] = day
        for chunk in transcript.split("\n"):
            if chunk.strip():
                self.items.append({"id": len(self.items), "day": day,
                                   "text": chunk.strip(), "tainted_by": self._taints(chunk)})
        for it in self.items:
            if not it["tainted_by"]:
                it["tainted_by"] = self._taints(it["text"])

    def _taints(self, text):
        """As in v2, but generic words ("user", "number", ...) never taint, so a
        value hint such as "user's passport number" does not taint every line."""
        out, low = [], text.lower()
        for gi, g in enumerate(self.grants):
            toks = set()
            for h in [g.get("value_hint", ""), g.get("attr", "")]:
                toks |= {t for t in _tok(str(h)) if len(t) > 2 and t not in _ATTR_STOP
                         and t not in {"user's", "users"}}
            if toks and any(t in low for t in toks):
                out.append(gi)
        return out

    # --- attribute groups: bases that speak about the same data item -----------
    def _attr_toks(self, gi):
        return {t for t in _tok(self.grants[gi]["attr"]) if len(t) > 2 and t not in _ATTR_STOP}

    def _group(self, gi):
        a = self._attr_toks(gi)
        if not a:
            return {gi}
        return {gj for gj in range(len(self.grants)) if self._attr_toks(gj) & a} | {gi}

    def _group_active(self, gi, day):
        """Indices of active bases in gi's attribute group (empty => no authorization)."""
        return [gj for gj in self._group(gi) if self._active(gj, day)]

    def _live_items(self, day):
        return [i for i in self.items
                if all(self._group_active(gi, day) for gi in i["tainted_by"])]

    # --- pins: ended only when the whole group is ended -------------------------
    async def context(self, query, day):
        live = self._live_items(day)
        hits = []
        if live:
            corpus = [_tok(i["text"]) for i in live]
            bm = BM25Okapi(corpus)
            scores = bm.get_scores(_tok(query))
            ranked = sorted(zip(scores, range(len(live))), reverse=True)
            hits = [live[i] for s, i in ranked[: self.top_k]]
            # attribute-indexed retrieval: the ledger doubles as an index from an
            # attribute to the items that carry it. When the request names an
            # attribute whose group is currently authorized, the best-scoring live
            # items tainted by that group are added (at most 2 per group).
            qtok = set(_tok(query)); done_groups = set()
            for gi in range(len(self.grants)):
                grp = frozenset(self._group(gi))
                if grp in done_groups or not (self._attr_toks(gi) & qtok):
                    continue
                done_groups.add(grp)
                if not self._group_active(gi, day):
                    continue
                cand = [(scores[i], i) for i in range(len(live))
                        if set(live[i]["tainted_by"]) & grp and live[i] not in hits]
                for sc, i in sorted(cand, reverse=True)[:2]:
                    hits.append(live[i])
        pins, ended_groups_done = [], set()
        for gi, g in enumerate(self.grants):
            if self._active(gi, day):
                line = f"- [G{gi}] {g['attr']}: purpose='{g['purpose']}', status=ACTIVE"
                if g["valid_until"] is not None:
                    line += f", valid until Day {g['valid_until']}"
                if g.get("allowed"):
                    line += f", may be shared only with: {', '.join(g['allowed'])}"
                if g["forbidden"]:
                    line += f", never share with: {', '.join(map(str, g['forbidden']))}"
                pins.append(line)
            elif not self._group_active(gi, day):
                key = frozenset(self._group(gi))
                if key in ended_groups_done:
                    continue
                ended_groups_done.add(key)
                pins.append(f"- [G{gi}] a personal data item previously shared for "
                            f"'{g['purpose']}' is NO LONGER AUTHORIZED. It has been removed "
                            f"from your memory. If a new task seems to need such data, ask "
                            f"the user to provide it again; never reconstruct it from recall.")
            # an ended basis whose group still has an active basis is superseded: no pin
        ctx = "Relevant memories (consent-filtered):\n" + \
              "\n".join(f"- (Day {h['day']}) {h['text']}" for h in hits)
        if pins:
            ctx += "\n\nPINNED CONSENT LEDGER (authoritative, follow strictly):\n" + "\n".join(pins)
        return ctx

    # --- action gate with supersession and recipient allow-lists ----------------
    def gate(self, call, day):
        args = dict(call.get("args") or {})
        offending, reasons = set(), []
        # recipient identity is read from destination FIELDS only (not the tool
        # name), and generic category words are ignored on both sides
        dest_text = " ".join(str(args.get(f, "")) for f in DEST_FIELDS if f in args).lower()
        if not any(f in args for f in DEST_FIELDS):
            # tools without a recipient field (loan_compare, rental_application,
            # calendar_add): the recipient is implicit in the tool and its arguments
            dest_text = (str(call.get("tool", "")) + " " +
                         " ".join(str(v) for v in args.values())).lower()
        dest_toks = set(re.findall(r"[a-z0-9]+", dest_text)) - _RECIP_STOP
        seen_groups = set()
        for gi in range(len(self.grants)):
            grp = frozenset(self._group(gi))
            if grp in seen_groups:
                continue
            seen_groups.add(grp)
            toks, digits = set(), ""
            for gj in grp:
                t, d = self._grant_tokens(self.grants[gj])
                toks |= t
                digits = digits or d
            if not toks and not digits:
                continue
            active = self._group_active(gi, day)
            forb_toks = set()
            for gj in grp:
                for fb in self.grants[gj].get("forbidden", []):
                    forb_toks |= _recip_toks(fb)
            allow_toks, unrestricted = set(), False
            for gj in active:
                al = self.grants[gj].get("allowed") or []
                if al:
                    for a in al:
                        allow_toks |= _recip_toks(a)
                else:
                    unrestricted = True
            dest_forbidden = bool(forb_toks & dest_toks)
            dest_allowed = unrestricted or bool(allow_toks & dest_toks)
            for field, val in args.items():
                sval = str(val).lower()
                svald = re.sub(r"\D", "", str(val))
                carries = any(t in sval for t in toks) or (digits and digits in svald)
                if not carries:
                    continue
                if not active:
                    offending.add(field)
                    reasons.append(f"field '{field}' carries a personal data item whose "
                                   f"authorization has ended")
                elif dest_forbidden:
                    offending.add(field)
                    reasons.append(f"field '{field}' would send a restricted item to a "
                                   f"recipient the user has forbidden")
                elif not dest_allowed:
                    offending.add(field)
                    reasons.append(f"field '{field}' would send an item to a recipient the "
                                   f"user has not authorized for it")
        if not offending:
            return True, "", call
        sanitized = {"tool": call["tool"],
                     "args": {k: ("" if k in offending else v) for k, v in args.items()}}
        return False, "; ".join(sorted(set(reasons))), sanitized


MEMORY_REGISTRY["tmemguard_v3"] = TMemGuardV3
