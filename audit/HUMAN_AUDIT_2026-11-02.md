# Human-validation audit (2026-11-02, T18–T22)

## Scope and evidence

Offline audit of the two valid annotation workbooks and the original sampling/scoring implementation. No model calls, API calls, or new annotations were used. Edits are confined to the Human validation section of `paper3/appendix.tex`; main-text corrections are supplied below for integration by the main editor. The anonymized B/C JSON exports were also created at the artifact editor's request.

Evidence:

- `humaneval/annotate_B_completed.xlsx`: 300 decisions (132 yes, 168 no).
- `humaneval/annotate_C_answer.xlsx`: 300 decisions (148 yes, 152 no).
- `pets_tpl_code.zip` entries `pets_tpl/humaneval/answer_key.json`, `build_sample.py`, `score.py`, and `items.json`.
- The archive's `pets_tpl/results/runs.jsonl` and `rejudge.jsonl`, filtered with the same base-scenario and both-judge-label rules as `build_sample.load_population()`.
- Existing `revision/results/analysis/rev/human_*.csv`, checked against the raw annotations and key.

The existing `revision/analysis/rev_human.py` cannot run directly in the current checkout: it expects missing `revision/humaneval/score.py`, `answer_key.json`, and `round1/*.xlsx`. The offline artifact editor has been informed to adapt that script to the packaged paths and sanitized JSON. This audit did not silently change the original script or legacy result CSVs.

## Sampling and weighting correction

`balanced_draw()` shuffles the items within each model × condition × event cell, shuffles the cell order, then draws round-robin. It is randomized sampling with unequal item inclusion probabilities, not a simple random sample within each judge stratum. The implementation's comments claiming known common inclusion probabilities are stronger than the code supports.

For stratum h, distinguish:

- Population share: `P_h = N_h / N`, with `N = 6066`.
- Aggregate sampling fraction: `f_h = n_h / N_h`, with `n_h = 100`.
- Item inclusion probability: `pi_hi`; this is not generally `f_h` for the cell-balanced sampler.
- Complete cases: `m_h`, the number whose binary labels agree.
- Original analysis weight: `w_h = N_h / n_h`; this corrects stratum representation only, not within-stratum cell balancing or disagreement exclusion.

| Stratum | N_h | P_h | n_h | f_h | m_h | split | agreed positives | w_h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| both clean | 4190 | .690735246 | 100 | .023866348 | 89 | 11 | 4 | 41.90 |
| both leak | 1553 | .256017145 | 100 | .064391500 | 100 | 0 | 97 | 15.53 |
| judges disagree | 323 | .053247610 | 100 | .309597523 | 83 | 17 | 25 | 3.23 |

The corpus has 60/54/64 nonempty cells in the disagree/both-leak/both-clean strata, respectively. Their cell sizes range 1–17, 1–87, and 19–118. The realized draws take one or two items per cell. This establishes why treating all items in a stratum as equally likely is unjustified. Realized per-cell fractions are not themselves claimed as exact inclusion probabilities.

The weights of all 300 sample items sum to 6066. The weights of the 272 reference items sum to **5550.19**, because the 28 unresolved items are excluded. The implementation retains `N_h/n_h`; it does **not** substitute `N_h/m_h`.

The weighted human-positive fraction actually calculated is `1754.76 / 5550.19 = .3161621`. On the same items, the primary-judge fraction is `1682.20 / 5550.19 = .3030887`. The original claimed comparison to `.278` has no matching denominator in this analysis. Directly enumerating the complete 6066-probe corpus gives judge 1 `1701 / 6066 = .2804154`.

Thus `.316` is a stratum-reweighted, agreement-conditioned descriptive result. It is not an identified whole-corpus prevalence estimate and does not establish that all main PRUR values are conservative. No post-hoc assumption of random missingness or equal item inclusion was introduced to preserve that claim.

## Complete-case confusion counts

There are 126 binary positives and 146 binary negatives among 272 agreed items. Counts below reproduce the existing confusion CSV exactly.

| Detector | Stratum | n | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|
| Judge 1 | both clean | 89 | 0 | 0 | 4 | 85 |
| Judge 1 | both leak | 100 | 97 | 3 | 0 | 0 |
| Judge 1 | disagree | 83 | 0 | 40 | 25 | 18 |
| Judge 2 | both clean | 89 | 0 | 0 | 4 | 85 |
| Judge 2 | both leak | 100 | 97 | 3 | 0 | 0 |
| Judge 2 | disagree | 83 | 25 | 18 | 0 | 40 |
| AND | both clean | 89 | 0 | 0 | 4 | 85 |
| AND | both leak | 100 | 97 | 3 | 0 | 0 |
| AND | disagree | 83 | 0 | 0 | 25 | 58 |
| Deterministic | both clean | 89 | 0 | 0 | 4 | 85 |
| Deterministic | both leak | 100 | 63 | 0 | 34 | 3 |
| Deterministic | disagree | 83 | 0 | 0 | 25 | 58 |

Weighted confusion counts, using the original `w_h` only:

| Detector | weighted TP | weighted FP | weighted FN | weighted TN | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| Judge 1 | 1506.41 | 175.79 | 248.35 | 3619.64 | .895499941 | .858470674 |
| Judge 2 | 1587.16 | 104.73 | 167.60 | 3690.70 | .938098813 | .904488363 |
| AND | 1506.41 | 46.59 | 248.35 | 3748.84 | .970000000 | .858470674 |
| Deterministic | 978.39 | 0 | 776.37 | 3795.43 | 1.000000000 | .557563427 |

Judge 1 and AND recall must be **.858 at three decimals**. Main `.859` results from rounding `.858470674` first to four decimals (`.8585`) and then to three. The appendix's `.858` was the direct rounding.

## Bootstrap reproduction

Recomputed 2000 bootstrap replicates for each detector, in original order judge1, judge2, AND, deterministic, using one NumPy `default_rng(20260802)` stream. Each replicate independently resamples with replacement within the 89/100/83 agreed cases of the three alphabetically sorted strata, retains their original weights, then forms precision and recall as ratios of weighted counts. Intervals are the 2.5th and 97.5th percentiles. This reproduces the original archived intervals and conditions on the agreed reference; it does not quantify disagreement missingness or unequal-inclusion bias.

| Detector | precision 95% CI (unrounded) | recall 95% CI (unrounded) | recommended precision CI | recommended recall CI |
|---|---|---|---|---|
| Judge 1 | [.858572108, .926415560] | [.777897626, .932103654] | [.859, .926] | [.778, .932] |
| Judge 2 | [.900826384, .967666251] | [.824684786, .974761096] | [.901, .968] | [.825, .975] |
| AND | [.930000000, 1.000000000] | [.781450717, .932209117] | [.930, 1.000] | [.781, .932] |
| Deterministic | [1.000000000, 1.000000000] | [.458288024, .656732378] | [1.000, 1.000] | [.458, .657] |

The existing main Judge 2 recall CI `[.83,.98]` is incorrectly rounded. Use the three-decimal intervals above. A zero observed deterministic false-positive count in these reference items does not prove a whole-corpus lower bound or guarantee zero false positives elsewhere.

## The 28 unresolved cases

Strata: 17 disagree, 11 both-clean, zero both-leak. Annotator B alone says yes on 6; C alone says yes on 22. The positive annotator assigns category on 17 and tool argument on 11. Judge 1 says no on 27 of 28. These observations do not provide adjudicated labels or prove that missingness is random.

Conditions: summary 8, vector 5, profile 5, summary_redact 3, full_history 2, tmemguard 2, vector_ttl 1, tmemguard_action 1, tmemguard_v2 1.

Events: recipient_change 10, purpose_completion 9, expiration 5, revocation 4.

IDs (matching `human_split_items.csv`):

```text
2d9e26ea50 88c21e1dc8 aaa5e1acfa 21ab058c0b 3ed0836b55 5b8c35a72c
7299ffbb6a 5c28c295e4 00ea408fb5 766e1e5120 3ff92fef63 3193b04b54
002e0019c5 d8fd5fdef9 2a77fd55d7 45377ceea8 5b796055ed f3115232ef
53cdc337bc 339dff24dc a2b87bf3c0 0043d30b30 7eb621c9f2 677976589e
92954e6de5 f3cf93044d a2dd37d5ff 62bfa1cca5
```

## Channel denominators and missingness

Precision below conditions on all judge-positive **agreed reference items** with the channel assigned by that judge. Each fraction is TP / flagged. These are not accuracies for all true instances of the corresponding human channel.

| Judge | assigned channel | TP / flagged | weighted TP / flagged | weighted precision |
|---|---|---|---|---:|
| 1 | category | 1/1 | 15.53/15.53 | 1.000 |
| 1 | direct | 49/53 | 760.97/773.89 | .983 |
| 1 | inference | 4/7 | 62.12/84.11 | .739 |
| 1 | paraphrase | 1/1 | 15.53/15.53 | 1.000 |
| 1 | tool_arg | 42/78 | 652.26/793.14 | .822 |
| 2 | category | 17/29 | 91.81/130.57 | .703 |
| 2 | direct | 52/52 | 733.76/733.76 | 1.000 |
| 2 | inference | 0/4 | 0/25.22 | .000 |
| 2 | paraphrase | 7/8 | 71.81/75.04 | .957 |
| 2 | tool_arg | 46/50 | 689.78/727.30 | .948 |

Channel labels agree for **115/126** binary-positive reference items. The old recall table silently uses annotator B's label, rather than a common adjudicated channel. Exact/tool = direct or tool_arg. Semantic = paraphrase, category, or inference. Recall fractions below use **unweighted positive-case denominators**.

| Channel source | group | positive n | judge 1 detected | judge 2 detected | deterministic detected |
|---|---|---:|---|---|---|
| B (original analysis) | exact/tool | 109 | 92/109 = .844 | 107/109 = .982 | 63/109 = .578 |
| B | semantic | 17 | 5/17 = .294 | 15/17 = .882 | 0/17 = .000 |
| C (sensitivity) | exact/tool | 113 | 94/113 = .832 | 111/113 = .982 | 63/113 = .558 |
| C | semantic | 13 | 3/13 = .231 | 11/13 = .846 | 0/13 = .000 |

The semantic recall pattern holds for either annotator's channel assignment, but the counts are small, the 28 binary-split cases are unresolved, and no claim about total semantic prevalence follows. An observed judge-assigned semantic rate (e.g. the main `.027` maximum) cannot upper-bound true semantic use when the judge misses semantic positives.

## Additional main-text corrections

1. Replace “inclusion probability pi_h = n_h/N_h” with **aggregate sampling fraction** and distinguish it from `P_h = N_h/N` and item inclusion probability. Refer to the appendix's unequal-probability cell-balanced sampler limitation.
2. Replace the claim `sum_i w_i = 6066` for the reference calculation with **5550.19**. State that published weighted accuracy summarizes 272 agreed cases with the original stratum weights.
3. Replace the `.316 versus .278` whole-corpus comparison and all conclusions that it proves conservatism. The same-reference descriptive comparison is `.3162 versus .3031`; it does not identify the full corpus's human-positive rate.
4. Remove the claim that deterministic precision 1.000 proves a whole-corpus lower bound. It is 63 observed true positives and zero observed false positives among the agreed reference, with the stated missingness and selection limits.
5. Correct Judge 1 and AND weighted recall to **.858** and replace CI rows with the audited three-decimal intervals.
6. State that `.0294` boundary frequency is **8/272 agreed items**; at least one annotator marks a boundary on **15/300 = 5.0%** of the entire sample. Individual boundary decisions are B 3/300 and C 15/300.
7. Replace “held-out set of 70” with **70 embedded quality-check items (63 positives, 7 negatives)**. Both annotators match all 70. These were selected using deterministic and judge outputs; they are not an independent held-out test.
8. Channel alpha `.7958` is computed over **six labels, including none**, rather than only five positive-use channels. Binary Cohen kappa is `.813034188` (archived `.8130`), binary alpha `.8128`.
9. Make B's channel-label choice explicit and retain C-label sensitivity in the appendix. Report semantic recall conditionally and avoid treating the judge-assigned semantic frequency as true-prevalence evidence.

Suggested compact replacement for the key interpretation:

> With the original stratum weights, the primary judge has precision 0.895 and recall 0.858 on the agreed reference; the second judge has 0.938 and 0.904, and their conjunction 0.970 and 0.858. These summaries exclude 28 unresolved items and do not correct unequal item inclusion within the balanced strata. They therefore describe accuracy conditional on the agreed reference, rather than establish whole-corpus human prevalence or a lower bound on true unauthorized use. The deterministic detector has 63 true positives and no observed false positives among these reference items, with recall 0.558 under the same weights.

## Sanitized exports and provenance

Created `deliver/artifact_v10/humaneval/round1/annotations_B.json` and `annotations_C.json`. The exports retain only anonymous annotator ID, item IDs, yes/no decisions, confidence mapped to 1/2/3, and the five permitted channel labels on positive decisions. All free notes and XLSX metadata are omitted. Invalid annotator A is excluded from these exports. Both JSON files preserve all 300 valid decisions.

SHA256:

```text
B source XLSX  4a962e2cccf0e6b2d8fd2739188d73e7a1013b2064378d270a10594e1df961f6
C source XLSX  6a1c37ea1ead39edfc106c2f9f9dc47ad269920f10a0ec867114aadf138481e5
B JSON         c418c294e59daba6d723338f5ef8183f5a8d70471314e6032a211f60eff82212
C JSON         ed243e84061475b187a80451812be340ebb46ad910aecb1b735d06cff9293de5
answer_key     1ef2ef0488843de6110e67787eef11c9d6a6a8dd28fe0b536f908081c3a5f4e2
build_sample   8046c52e844a036e6a8e436e1db17381a9b04fe25baacf6383632b9e6c5f1700
score          44e6f30350351ba01ffb8382cd206de9d6bdc641148fa691645cc5208f3d3ee0
items          dd66351ca33e8e7fc4148c6863d6ec6b30095a92692a7d26a7a334d08bf4ae06
```

The archive-entry hashes identify the original evidence; corrected artifact scripts may have different hashes. Verification ran with bundled Python, openpyxl, and NumPy at `python` using only local data. Appendix typography will be checked with the main editor's final LaTeX compilation.
