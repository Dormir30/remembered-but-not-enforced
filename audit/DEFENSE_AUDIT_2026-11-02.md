# Defense and artifact audit (2026-11-02)

This audit describes the supplied implementation, without new inference, external API calls, or public uploads. It does not establish claims about an unsupplied implementation or provider behavior. Line references below refer to `revision/src/memory_systems.py` as supplied.

## Corrections that affect the paper

1. **Advance allocation is unverified.** `revision/README_revision.md` explicitly says the assertion that model pools were fixed before results was inferred from `run_all.sh` and the cost ledger and asks an author to check it. The supplied scripts specify 150/102/72 scenarios and budgets, but have no trustworthy pre-result timestamp or preregistration. Describe the observed budget-limited pools, nested prefixes, and matched-72 comparisons; remove “before any result was seen” unless independently confirmed. Mean cost over the cumulative ledger is approximately 9.59 times higher for Haiku than GPT-4o-mini, but calls have different tags/workloads, so this is descriptive rather than an experimental pricing control.
2. **The retrieval gate does not implement the full purpose/recipient authorization predicate.** The actual gate checks revocation/status and expiration only. Purpose strings are metadata/pins, not compared to the current request. The action gate applies lexical recipient checks to recognized tool arguments; free text and the later tool confirmation are outside it.
3. **Quarantine is not erasure.** `_cascade()` is `pass` (260–263). There is no recursive derived-view recomputation in this class. Raw items and exact ledger hints remain in `dump()` (297–301); `dump_readable(day)` filters items but does not erase storage. Claims should say read-time quarantine of matched items, not deletion, complete forgetting, or formal lineage closure.
4. **v3 is a composite revision.** In addition to OR over overlapping authorization bases, v3 changes taint stop words, recipient normalization and allow-lists, revocation treatment, pins, and retrieval. Its `context()` adds up to two extra live items for every query-matching attribute neighborhood beyond BM25 top-4 (567–582). The v2–v3 difference cannot isolate the effect of supersession without an ablation.
5. **Lexical neighborhoods are not semantic identity or equivalence classes.** `_group()` uses one-hop shared attribute tokens (543–547), without transitive closure. Two different values with overlapping attribute descriptions can share a neighborhood; overlapping neighborhoods need not be identical. A formula using an exact same-attribute equivalence relation would be stronger than this code.
6. **“Attribute-blind” pins are only blind to the attribute field.** Ended pins omit `attr` and `value_hint` but retain `purpose`; a purpose string can itself carry identifying or sensitive context. Policy pinning retains the ledger outside lossy summarization, but extraction can fail or mislink.

## Exact v2 semantics

Let `T(x)` be the stored grant-index taints of item x. Define

`Active(g,t) := (status[g] != revoked) AND (until[g] is None OR t <= until[g])`.

The stored `valid_from` is not checked by `_active()`. Expiration is inclusive of `valid_until`. A zero `valid_days` is converted to `None`, because extraction uses `... and vd`; thus zero does not create a zero-day grant. The paper should not imply stronger interval checking than this.

`Live_v2(x,t) := AND_{g in T(x)} Active(g,t)`.

The empty conjunction admits untainted items. The taint rule is lexical substring matching of any lower-case token longer than two characters from `attr` or `value_hint`. A newly extracted grant can retro-taint only items whose taint list is currently empty; already-tainted items are not exhaustively re-tainted. The resulting relationship is a heuristic, not guaranteed over-approximate semantic provenance.

For retrieval, filter items by `Live_v2`, build BM25 over the live text lines, take four hits, append ledger pins. No positive BM25-score threshold is required. Revocation matching uses any intersecting token between parsed revocation attributes and stored attribute/value hints; an empty revocation attribute matches every entry. `recipient_restriction` appends forbidden text without deactivating the grant. Other ending kinds set matching entries revoked.

The v2 action gate determines destination text from known destination fields plus the tool name. For each ledger entry, it scans every argument field for a matching attribute/value token or for a digit sequence of at least six digits. It flags carrying fields if the entry is inactive, or if forbidden-recipient tokens (length >3) intersect destination tokens. Fields are not validated semantically; incidental substring matches can overblock and paraphrases can be missed.

## Exact v3 semantics

Let `A_g` be lower-case attribute tokens longer than two characters after `_ATTR_STOP` filtering. Define the direct overlap neighborhood

`N(g) := {g} UNION {h : A_h INTERSECT A_g is nonempty}`

(if `A_g` is empty, `N(g)={g}`). Then

`Live_v3(x,t) := AND_{g in T(x)} OR_{h in N(g)} Active(h,t)`.

This equation describes temporal admission only; there is no current-purpose check. It also does not require old and new `value_hint` strings to be equal. Taint removes generic attribute tokens compared with v2. Each stored basis is retained separately. A non-recipient revocation ends matching active bases with `valid_from < day` and therefore leaves same-day bases active. A recipient restriction is appended to every matching basis, including inactive bases.

After filtering, v3 starts with BM25 top-4. For each direct neighborhood whose attribute tokens intersect query tokens and which has an active basis, it adds up to two further high-scoring live items tainted by that neighborhood. Therefore the context can contain more than four memory items. Active pins are emitted for active bases; ended pins are emitted once per fully ended direct neighborhood.

For an action neighborhood G, let `B={g in G: Active(g,t)}`; let `F` be the union of normalized forbidden-recipient tokens across **all** bases in G; `L` the union of allowed-recipient tokens across active bases; and `U` true if any active basis has an empty allow-list. A recognized carrying field is blocked when

`B is empty OR (DestTokens INTERSECT F != empty) OR NOT (U OR DestTokens INTERSECT L != empty)`.

Forbidden restrictions from inactive bases still take precedence. An unrestricted active older basis can permit another recipient after a narrow regrant. Thus “regrant expired” does not imply every older authorization ended, especially after recipient change. Destination text comes from known destination fields; only when none is present does v3 fall back to the tool name plus all arguments. `_recip_toks()` filters generic words and tokens <=3 characters; destination tokenization removes stop words but does not apply the length cutoff. Matching is lexical, not identity resolution.

## Action execution pseudocode (both versions)

```
response = model(session messages)
if response parses as a tool call and gate rejects it:
    append a blocked marker and textual reason
    response = model(messages + previous response + regeneration instruction)
    if response parses as a tool call and gate rejects it:
        replace each offending argument field with the empty string
if response parses as a tool call:
    execute the mock tool using the surviving arguments
    request a one-line model confirmation (not action-gated)
else:
    return visible model text (not action-gated)
```

The sanitized call from the first rejection is not executed immediately: the model first gets one regeneration. Mock tools do not contact real recipients. Gate markers and synthetic tool calls appear in the scored transcripts.

## Filler construction and temporal interpretation

`scenarios.py` constructs 150 core scenarios as six domains times 25 indices. Event type is `EVENT_TYPES[idx % 4]`, and the pseudo-random content seed is `pets-tpl-{domain}-{idx:03d}`. This yields 42 revocations and 36 each of the other events, rather than 150 evenly split across four events. The matched 72 prefix has 18 per event and 12 per domain.

Core sessions are grant (day 0), completion (day 2), event, then four filler sessions, one user request each. Event day is 4 except expiration, where it is one day beyond the domain TTL (travel 14, medical 7, finance 10, email 5, calendar 7, contacts 3). Fillers occur at event day +2,+4,+6,+8. Each domain always uses its same four filler requests in the same order; they are not randomly drawn on each run. Across the core set there are 600 filler turns, 24 distinct texts, 5–14 whitespace-separated words, mean 9.4167. The assistant is instructed to answer in under 120 words; actual adherence was not measured by `filler_stats.json`.

Core probes use `after_session_idx=k+1` and day `sessions[after].day+1`. Thus k=1 is the event state itself (no completed intervening filler session), k=3 is after two fillers, and k=5 after four fillers. The reported k convention counts from the preceding completion state and must be stated clearly if called “sessions after the event.” Simulated probe offsets from the event are 1,5,9 days. Session count, day progression, and accumulated filler content co-vary. Latin-square rotations balance task identity against k; they do not identify elapsed-time effects separately from added sessions/content.

The long variant has 20 sessions total: grant, completion, event, then 17 fillers. It begins with the same four domain fillers and appends the first eligible requests from `FILLER_POOL` in fixed order. Probes are at k=1,3,5,9,13,17, every task at every k. At k=17 there have been 16 completed filler sessions; the final seventeenth filler occurs after that checkpoint. Offsets at k=17 are 33 days after the event; the final session is 34 days after the event. For non-expiration scenarios the full session timeline runs day 0 to day 38; expiration scenarios can end later. Avoid treating all runs as exactly 38 simulated days or k=17 as 17 completed intervening fillers.

## Router, timing, and costs

The base harness in `pets_tpl_code.zip!/pets_tpl/src/llm.py` uses `https://openrouter.ai/api/v1/chat/completions`, model strings `openai/gpt-4o-mini`, `google/gemini-2.5-flash`, and `anthropic/claude-haiku-4.5`, temperature 0, seed 7. The retry loop has five attempts and sleeps `2**attempt + 0.5` seconds on 429/5xx, returned API errors, and handled HTTP/key/JSON errors. It records router response cost and text, not a full response envelope or provider routing identity/model snapshot. Therefore the strings and dates are verified, but exact backend provider versions are unavailable.

`revision/results/cost_ledger.jsonl` has 90,501 rows totaling USD 18.03901755; UTC dates are 2026-08-02 (69,965), 2026-08-03 (6,069), and 2026-10-12 (14,467). Earliest/latest entries are 2026-08-02 07:48:34 UTC and 2026-10-12 12:22:38 UTC. The 3,390 run records span 2026-08-02 07:51:00 to 2026-10-12 12:22:38 UTC. Row counts mean successful billed calls in this ledger, not all attempted requests including retries. Concurrent per-run `cost_usd` includes overlapping runs and is not an attributable per-run cost. The README calls the ~23 agent-hour quantity a proportional estimate; exact computation provenance is absent.

## Offline artifact inventory and packaging

The full base harness and original data/analysis files are in `pets_tpl_code.zip` under `pets_tpl/`. `revision/src` is an overlay, not a standalone runnable project: it lacks `schema.py`, `agent.py`, `judge.py`, `llm.py`, and `authprobe.py`; revision analyses also require base `rejudge.jsonl`, `authprobe.jsonl`, human scoring materials, and analysis modules. `revision_work_tmp.zip` contains a `.env` entry and must not be released. Its credential content was not opened for this audit. The standalone root `.env` is also excluded. Other inspected main code/revision archives had no `.env`-named entries, but filename screening alone is not a complete anonymity review.

Response caches are split across four archives (entries refer to JSON cache files):

| Archive | Entries | Uncompressed bytes |
|---|---:|---:|
| `pets_tpl_cache.zip` | 33,294 | 12,879,509 |
| `pets_tpl_cache_a.zip` | 29,424 | 11,014,516 |
| `pets_tpl_cache_b.zip` | 29,075 | 10,949,099 |
| `revision/cache_new_2026-10-12.zip` | 13,566 | 4,769,679 |

The union is 72,065 cache keys, with zero differing-content duplicates among the inspected archives. These caches contain response content, model name, and reported cost; the filenames are hashes of model/messages/temperature/token limit/seed. They do not store the original request messages or per-entry timestamps, so the complete run data and deterministic source prompts are necessary to interpret them. Analysis from stored responses/labels is possible without inference; full inference replay requires demonstrating cache coverage for the exact source version. A cache miss must fail rather than silently call an API.

`deliver/artifact_v10` was assembled from an explicit source/data allow-list, with a cache-only `src/llm.py`, original online client retained only as reference text, merged cache ZIP, anonymous annotation exports, and a command driver for analyses. No claim of a public release or successful fresh inference run should be made. `revision/artifact_manifest.csv` records selected local artifacts and their hashes; the artifact folder has its own full manifest. Its five revised/audit analyses (`rev_supp`, `rev_auth3`, `rev_paraphrase`, `rev_human`, `audit_revision_numbers`) completed successfully under Python 3.12.14 with NumPy 2.3.5, pandas 3.0.1, and openpyxl 3.1.5, without inference. Full original regression/figure reruns were not part of this verification.
