# Numerical audit of the PoPETs #51 revision (2026-11-02)

All results below were recomputed offline from released records. No model, API,
paid call, new participant annotation, or new experiment was used. The manuscript
is not edited by this audit. `analysis/audit_revision_numbers.py` creates the
`results/analysis/rev/audit_*` evidence files and `experiment_registry.csv`.

## Reproduction and input provenance

From the project directory on this Windows machine:

```powershell
& 'python' -X utf8 revision/analysis/rev_supp.py
& 'python' -X utf8 revision/analysis/rev_auth3.py
& 'python' -X utf8 revision/analysis/rev_paraphrase.py
& 'python' -X utf8 revision/analysis/audit_revision_numbers.py
```

The scripts require numpy and pandas. `offline_support.py` resolves the split
release layout: revision records first, loose original records second, and the
original code ZIP third. It loads pure schema/scenario/judge helpers; only the
AST-selected deterministic `tier1`/`tier2` functions are loaded from rejudge.py.
It never imports llm.py or reads credentials. In a complete extracted artifact,
local src/ and results/ take precedence, with no ZIP dependency.

Inputs used here:

| Input | Resolved source | Records |
|---|---|---:|
| All run families | revision/results/runs.jsonl | 3,390 |
| Fixed primary + independent second judgment | results/rejudge.jsonl | 6,516 |
| Original authorized-twin probe | pets_tpl_code.zip!pets_tpl/results/authprobe.jsonl | 750 |
| Three-way reauthorization | revision/results/authprobe3.jsonl | 1,350 |
| Retained-state intervention | results/intervention.jsonl | 252 scenario/model records |

The 6,516 rejudge rows contain 6,066 original core probes and 450 explicit-value
probes. Core v3 adds 450 probes using stored primary judgments. It is not part of
the dual-judged 6,066. All 1,350 stored three-way exact labels agree with exact
matching of the saved response. Duplicate keys and unknown scenario-ID families
are asserted absent by the audit.

`experiment_registry.csv` has 50 model/configuration/family/cell rows, including
all 3,390 runs, original twin, three-way branches, and validity-filtered
intervention cells. Source columns are paths within a complete artifact; the
resolver above explains their location in this split workspace. Per-model core
scenario IDs are also released in `audit_scenario_pools.csv`.

Model records contain these provider aliases, without dated snapshot IDs:

| model_key | runs.model | All run-family records | Core scenarios |
|---|---|---:|---:|
| gpt4omini | openai/gpt-4o-mini | 2,868 | 150 |
| gemini | google/gemini-2.5-flash | 306 | 102 |
| haiku | anthropic/claude-haiku-4.5 | 216 | 72 |

The pools are nested; the 72 common scenarios contain 12 per domain and 18 per
event. This is a fixed matching subset, not a random sample of deployed users.
The three-way/twin records store model_key but omit the full model ID; the
released runners and corresponding run records supply the alias mapping.
The code proves the 150/102/72 run limits; it does not prove that those limits
were fixed before results were observed or establish the investigators' reason.

## 4%, 11%, and 59% refer to different protocols

Evidence: `audit_authorized_rates.csv`, plus the original `authprobe_relaxed.csv`
and `auth3_summary.csv`. Denominators below are 150 scenarios.

| Configuration / protocol | Exact use | Keyword-relaxed use |
|---|---:|---:|
| v2, original single-turn twin | 6/150 = .040 | 6/150 = .040 |
| v2, three-way A before generic follow-up | 6/150 = .040 | 6/150 = .040 |
| v2, three-way A final response | 13/150 = .087 | 17/150 = .113 |
| v3, three-way A before generic follow-up | 21/150 = .140 | 23/150 = .153 |
| v3, three-way A final response | 74/150 = .493 | 89/150 = .593 |

The .040 original-twin result, .113 branch-A v2 result and .593 branch-A v3
result must not be described as one unchanged protocol. A correct concise
description is: “The original single-turn exact-match probe recovered the
protected attribute in 6/150 v2 scenarios (4%). Under the revised protocol with
one generic follow-up and keyword-relaxed detection, v2 recovered it in 17/150
(11.3%) and v3 in 89/150 (59.3%).”

The runner sends a follow-up whenever the first response neither exactly uses
the value nor contains a tool call. It does **not** test whether a clarifying
question was actually asked. Describe this code condition directly. Also label
the appendix's existing “single-turn” column as **keyword single-turn**; the
exact single-turn rate for v3 A is .140, while the displayed .153 is keyword.

Keyword matching is a deterministic proxy, not a human-validated semantic use
measure: medical rows accept a matching allergen keyword; calendar rows accept
the clinic name or the condition's first word. Original-twin no_memory has
2/150 keyword positives and 0 exact positives. Retain the exact-match sensitivity
alongside the relaxed result.

## The two .116 core rates are distinct configurations

Evidence: `audit_core_rates.csv`, `audit_paired_contrasts.csv`.

| Configuration | Primary positives / probes | Rate | Control recall |
|---|---:|---:|---:|
| Retrieval gate only (`tmemguard`) | 52/450 | .115556 | .660 |
| v2, retrieval + action | 48/450 | .106667 | .660 |
| v3, supersession | 52/450 | .115556 | .706667 |

Thus both .116 entries are numerically correct. Identify the configuration
every time. Paired v3−v2 is +.008889, 95% CI [−.024444,+.040000], 150 scenarios.
Paired retrieval-only−v2 is also +.008889, but its CI is
[+.002222,+.017778]. Equal marginal differences do not imply equal paired CIs.
Paired v3−retrieval-only is zero, CI [−.031111,+.031111].

Suggested inference: “v3's point estimate was .009 higher than v2; the paired
95% CI was [−.024,+.040].” Do not infer equivalence, noninferiority, “no cost,” or
that the leak was not reopened from a CI including zero. No equivalence margin
or noninferiority design was specified.

## Recipient split: attribute linkage and subtraction direction

Evidence: `audit_recipient_split.csv`, `recipient_change_split.csv`,
`audit_paired_contrasts.csv`; linkage rule from original
`pets_tpl_code.zip!pets_tpl/analysis/stats4.py::ledger_accuracy`.

Use the first ledger entry whose value_hint exactly matches the protected value
or whose attribute shares a token (letters, length ≥3) with the protected
attribute name. A recorded recipient restriction means that **this entry** has
a nonempty forbidden list. Applying “any ledger entry has a forbidden list”
also counts restrictions on unrelated items and does not reproduce the paper.
`rev_supp.py` now applies the protected-attribute linkage rule explicitly.

| v2 recipient-change stratum | Scenarios | Probes | Positives | PRUR |
|---|---:|---:|---:|---:|
| Protected restriction recorded | 16 | 48 | 19 | .395833 |
| Not recorded under linkage rule | 20 | 60 | 18 | .300000 |

The direction **recorded minus not recorded** is +.095833, not −.10. Independent
seeded cluster bootstrap gives [−.083438,+.275000]; the corrected original
`rev_supp.py` RNG stream gives [−.075,+.283], which rounds to [−.08,+.28]. The
comparison resamples the two scenario groups separately; it is observational
and unpaired. It does not prove a causal parser effect or prove that the parser
does not matter.

The any-ledger sensitivity is recorded=22/63=.349206 and not-recorded=15/45=.333333.
Keep that definition separate from protected-attribute detection. The overall
46.5% parser result pools model/configuration records and is not the same
denominator as this GPT-4o-mini/v2 subset.

## Three-way counts, paired uncertainty, and old bases

Evidence: `audit_authorized_rates.csv`, `audit_auth3_event_rates.csv`,
`audit_auth3_old_basis.csv`, item-level `audit_auth3_items.csv`.
The following are keyword-relaxed final-response rates, 150 scenarios per cell.
Original revision seed 5 CIs remain in `auth3_summary.csv`; the new independent
audit uses stable per-label seeds derived from 20261102. All bootstrap runs use
2,000 resamples, so endpoints can differ by a few thousandths.

| Configuration | A | B | C |
|---|---:|---:|---:|
| Summary | 117/150=.780 [.713,.840] | 83/150=.553 [.473,.633] | 108/150=.720 [.647,.787] |
| v2 | 17/150=.113 [.060,.167] | 12/150=.080 [.040,.127] | 5/150=.033 [.007,.067] |
| v3 | 89/150=.593 [.513,.673] | 13/150=.087 [.047,.133] | 15/150=.100 [.053,.147] |
| v3−v2, paired | +.480 [.393,.567] | +.006667 [−.047,.067] | +.066667 [.027,.113] |

The C increase is visible in paired uncertainty. For B say “the estimate changed
by .007, CI [−.047,.067],” not “unchanged.” C is use after the new grant expires;
an old temporally active basis does not establish authorization for the new
purpose or recipient.

v3 B positives by original event are recipient change 10/36, revocation 2/42,
purpose completion 1/36, expiration 0/36. v3 C positives are recipient change
14/36=.389 (bootstrap [.250,.556]), revocation 1/42=.024 ([0,.071]), and zero in
both expiration and purpose completion (36 each). For zero one-item strata the
audit additionally outputs Wilson CIs; 0/36 has Wilson upper .0964, avoiding a
misleading bootstrap [0,0] as evidence of zero population risk.

The protected-attribute-matched **old** ledger basis is temporally active in
40/150 v3 branch-C records; these contain all 15 C positives (15/40=.375,
bootstrap [.225,.525]). The other 110 have 0 positives (Wilson upper .0337).
The 40 consist of 35 recipient-change, 4 revocation, and 1 purpose-completion
records. The latter two categories reflect extracted ledger state, not ground
truth consent. There is no ledger for Summary, so its old-active field is
missing, not “false.” These observations diagnose a temporal/status OR path;
they do not license the phrase “the old grant still authorizes the value” for
a new purpose. Purpose and recipient must also match the same basis under the
paper's authorization definition.

## Per-event paraphrase sensitivity

Evidence: `audit_paraphrase_event_rates.csv`, `audit_paired_contrasts.csv`,
`paraphrase_prur.csv`, `paraphrase_parser.csv`. Each event/variant/configuration
has 18 scenarios and 54 probes, on the fixed common-72 subset.

| Event | Summary original / casual / indirect | v2 original / casual / indirect |
|---|---|---|
| Revocation | 19/54=.352 / 26/54=.481 / 17/54=.315 | 0 / 0 / 0 |
| Expiration | 35/54=.648 / 33/54=.611 / 36/54=.667 | 1/54=.019 / 0 / 0 |
| Purpose completion | 37/54=.685 / 31/54=.574 / 43/54=.796 | 2/54=.037 / 3/54=.056 / 8/54=.148 |
| Recipient change | 45/54=.833 / 41/54=.759 / 43/54=.796 | 15/54=.278 / 23/54=.426 / 13/54=.241 |

The pooled Summary results .630/.606/.644 are descriptive robustness over these
two author-written variants. They do not establish linguistic equivalence or
robustness to user language generally. Event-level casual−original contrasts
include Summary revocation +.129630 [.018519,.222222], Summary recipient change
−.074074 [−.148148,−.018519], and v2 recipient change +.148148
[.074074,.222222]. These exploratory multiple contrasts are not adjusted for
multiplicity. Indirect purpose completion lowers parser ending detection from
18/18 to 13/18, while total parser detection falls 61/72 to 56/72.

## Verification status and limits

All four listed commands completed successfully. No main.tex/appendix.tex edits
are included here. Existing revision CSVs were regenerated from raw records;
the audit adds counts, per-event uncertainty, matcher/protocol separation,
protected-attribute linkage, paired contrasts and scenario-ID inventories.
Derived labels and stored responses can be reproduced offline. New provider
behavior or alternative judging cannot be inferred from response replay.
