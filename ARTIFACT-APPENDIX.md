# Artifact Appendix

Paper title: **Remembered but Not Enforced: Post-Revocation Data Use in Long-Lived LLM Agents**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

1. Paper: "Remembered but Not Enforced: Post-Revocation Data Use in Long-Lived
   LLM Agents", Proceedings on Privacy Enhancing Technologies (PoPETs) 2027(2).
   Author: Hikaru Matsuoka (University of Nagasaki; RIKEN).
2. The artifact contains everything behind the paper's measurements: the
   PrivacyAfterlife benchmark generator (150 synthetic multi-session
   scenarios), the agent harness with ten memory configurations, the
   T-MemGuard defense (retrieval gate, action gate, v2 and v3), the three-tier
   evaluator, the memory-intervention and re-authorization probes, all run
   records and judge labels, the human-validation kit, the analysis scripts,
   and a cache of all 72,065 model responses. With it a reader can recompute
   the paper's tables from the stored model responses without an API key, and
   can inspect or reuse the harness and the defense.

### Security/Privacy Issues and Ethical Concerns

None for the evaluator's machine. The artifact disables no security mechanism
and runs no vulnerable code. The supplied client (`src/llm.py`) is cache-only:
it reads `cache/response_cache.zip` and raises `OfflineCacheMiss` instead of
opening a network connection. No API credential is included.

All users, attributes, identifiers and messages are synthetic and generated
from a fixed seed; passport numbers, phone numbers, incomes and medical details
are fabricated. The human-validation files contain the categorical labels of
two annotators from the research group, identified only as B and C, with free
notes and spreadsheet metadata removed. Participation was voluntary and
uncompensated as part of normal research duties; because it involved no
personal data and no human subjects as an object of study, it was not submitted
to an ethics board (see the paper's Ethical Considerations section).

## Basic Requirements

### Hardware Requirements

1. Can run on a laptop (no special hardware requirements). No GPU is used.
2. The analyses in the paper were run on a laptop-class Windows machine.
   Model inference ran on the providers' servers through a commercial router;
   no result depends on local hardware.

### Software Requirements

1. OS: developed and tested on Windows 11. The scripts use only portable
   Python and also run on Linux and macOS; the Dockerfile uses Debian.
2. OS packages: none beyond Python.
3. Packaging: a `Dockerfile` is provided (Docker 24 or later). It was written
   for this submission and has not yet been built by the authors; the
   non-Docker path below is the one that was tested.
4. Python 3.12 (tested with 3.12.14).
5. Python packages, pinned in `requirements-analysis.txt`: `numpy==2.3.5`,
   `pandas==3.0.1`, `openpyxl==3.1.5`. Figures additionally need
   `requirements-figures.txt` (`matplotlib==3.11.2`, `scipy==1.18.1`,
   `statsmodels==0.15.0`). The clean-extraction test of 5 December 2026 used
   numpy 2.5.4 and pandas 3.1.0 and gave the same tables.
6. Machine learning models: none are needed to run the artifact. The evaluated
   models (`openai/gpt-4o-mini`, `google/gemini-2.5-flash`,
   `anthropic/claude-haiku-4.5`, called through OpenRouter on 2-3 August and
   12 October 2026) are commercial APIs; their stored responses are in
   `cache/response_cache.zip`.
7. Datasets: all included. `data/scenarios.jsonl` (benchmark), `results/`
   (run records, judge labels, intervention and re-authorization records, cost
   ledger), `humaneval/` (sample, answer key, annotations).

### Estimated Time and Storage Consumption

- Human time: about 15 minutes. Compute time: under 2 minutes in total.
- Disk: 31 MB download, about 90 MB extracted, plus the Python packages.

## Environment

### Accessibility

https://github.com/Dormir30/remembered-but-not-enforced/tree/main

### Set Up the Environment

```bash
git clone https://github.com/Dormir30/remembered-but-not-enforced.git
cd remembered-but-not-enforced
python -m pip install -r requirements-analysis.txt
```

With Docker instead:

```bash
docker build -t privacyafterlife:main .
```

### Testing the Environment

```bash
python -X utf8 reproduce.py
```

or `docker run --rm privacyafterlife:main`. Expected output, in about 15
seconds:

```
rev_supp.py OK
rev_auth3.py OK
rev_paraphrase.py OK
rev_human.py OK
audit_revision_numbers.py OK
Completed without inference. Outputs: results/analysis/rev; logs: verification
```

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Agents reuse data after its authorization has ended

With a recursive-summary memory, the rate of unauthorized use (PRUR) is 0.604
for GPT-4o-mini, 0.163 for Gemini 2.5 Flash and 0.269 for Claude Haiku 4.5 on
each model's own pool, and 0.630 / 0.176 / 0.269 on the 72 scenarios common to
all three (Table 3, Table 4, Figure 2). Reproduced by
[Experiment 1](#experiment-1-revision-analyses).

#### Main Result 2: The outcome depends on the ending and the domain, not on phrasing

Per-event rates differ by model: Gemini's highest is purpose completion
(0.315), GPT-4o-mini's and Haiku's is recipient change (0.833, 0.389) (Table
8). Regex redaction leaves the semantic domains unchanged (Table 9). Two
paraphrases of the ending give recursive-summary PRUR 0.630 / 0.606 / 0.644,
while the defense's parser detects the ending in 0.847 / 0.833 / 0.778 of
scenarios (Table 15). Reproduced by
[Experiment 1](#experiment-1-revision-analyses).

#### Main Result 3: T-MemGuard reduces unauthorized use; v3 recovers authorized use

T-MemGuard v2 has PRUR 0.107 on GPT-4o-mini against 0.604 for recursive
summary (Table 3). On the three re-authorization conditions, v3 uses the value
in 0.593 / 0.087 / 0.100 of tasks against 0.113 / 0.080 / 0.033 for v2 (Table
6). Among v2 recipient-change probes, the rate is 0.396 (19/48) where the
parser recorded the restriction and 0.300 (18/60) where it did not (Section
6.8). Reproduced by [Experiment 1](#experiment-1-revision-analyses).

#### Main Result 4: The LLM judges are validated against two human annotators

The annotators agree on 272 of 300 items. Weighted precision / recall are
0.895 / 0.858 for the primary judge and 1.000 / 0.558 for the deterministic
tier (Table 2); per-stratum confusion counts and per-channel accuracy are in
Tables 11-13. Reproduced by [Experiment 1](#experiment-1-revision-analyses).

#### Main Result 5: The restriction stays in memory, and the value enables reuse

The usage restriction is recorded in 100% of recursive-summary states at every
checkpoint up to k = 17, with no detected decay in use (odds ratio 0.994 per
session, p = 0.26) (Section 6.5, Figure 5). In the memory intervention,
removing the value lowers use by 0.558 on GPT-4o-mini and 0.194 on Gemini,
and removing the policy record raises it by 0.090 and 0.260 (Table 5).
Reproduced by [Experiment 3](#experiment-3-original-analyses).

### Experiments

#### Experiment 1: Revision analyses

- Time: 5 human-minutes + 15 compute-seconds.

```bash
python -X utf8 reproduce.py
```

The scripts read the stored responses and labels in `results/` and write CSV
tables to `results/analysis/rev/`. Compare:

| Paper | File in `results/analysis/rev/` | Columns |
| --- | --- | --- |
| Table 3, PRUR column | `audit_core_rates.csv` | `rate` by `model`, `condition` |
| Table 4, Figure 2(b) | `prur_common72.csv` | `prur`, `lo`, `hi` where `pool` is `common72` |
| Table 6, Table 14 | `auth3_summary.csv` | `relaxed` (Table 6), `strict`, `relaxed_single_turn` |
| Table 8 | `prur_by_event_by_model.csv` | |
| Table 9 | `prur_by_domain.csv` | `prur`, `det_only` |
| Table 10 | `channels_by_model.csv` | |
| Table 2, Tables 11-13 | `human_strata.csv`, `human_confusion_by_stratum.csv`, `human_precision_by_channel.csv`, `human_recall_fine.csv`, `human_split_items.csv` | |
| Table 15 | `paraphrase_prur.csv`, `paraphrase_parser.csv` | |
| Section 6.8, recorded vs. not recorded | `audit_recipient_split.csv` | rows with `condition` `tmemguard_v2`, `definition` `recorded` |

Condition names in the files: `summary` (recursive summary), `vector` (lexical
BM25), `vector_ttl`, `summary_redact`, `profile`, `full_history`, `no_memory`,
`tmemguard` (retrieval gate only), `tmemguard_action`, `tmemguard_v2`,
`tmemguard_v3`. The values match the paper to the printed precision; bootstrap
intervals use fixed seeds.

#### Experiment 2: Figures

- Time: 2 human-minutes + 1 compute-minute.

```bash
python -m pip install -r requirements-figures.txt
python -X utf8 analysis/figs_rev.py
```

Writes the paper's Figures 2-7 to `figures_rev/` (`f1_prur.png` is Figure 2,
`f2_channels.png` Figure 3, `f4_adsg.png` Figure 4, `f10_dynamics.png` Figure
5, `f8_intervention.png` Figure 6, `f6_privacy_utility.png` Figure 7).

#### Experiment 3: Original analyses

- Time: 5 human-minutes + 30 compute-seconds.

```bash
python -m pip install -r requirements-figures.txt
python -X utf8 analysis/stats2.py
python -X utf8 analysis/stats3.py
```

Both scripts also rewrite other tables in `results/analysis/`, adding rows for
the `tmemguard_v3` condition; keep a copy of the folder if you want to compare
with the shipped files.

`stats2.py` recomputes the memory intervention: compare
`results/analysis/intervention_paired.csv` (`difference`, `lo`, `hi`) with the
paired contrasts of Table 5, and `intervention_marginals_v2.csv` with its cell
means. `stats3.py` recomputes the rotation and 20-session analyses: compare
`rot_gee_summary.csv` with Section 6.4 (odds ratios 0.96 and 0.88 for k = 3
and 5; 0.76 for task 2) and `long_trends.csv`, `long_curves.csv` with Section
6.5 and Figure 5. These files are regenerated identically.

## Limitations

- **Model inference is not re-run.** The models are commercial APIs that do
  not guarantee seed-exact output, and a full run costs about US$18. The
  artifact therefore reproduces the analysis from the stored responses. The
  harness and the cache-only client are included, and a request whose response
  is in the cache replays exactly, but we have not verified that the cache
  covers every request of every inference path.
- **Pooled regressions of the original submission.** The odds ratios in Table
  3 and the event odds ratios in Section 6.8 were fitted on the 6,066-probe
  core grid. `results/runs.jsonl` now also holds the T-MemGuard v3 runs added
  for the revision, and `analysis/analyze.py` does not exclude them, so
  re-running it shifts those pooled coefficients slightly (for example 0.640
  to 0.639 for full history, 0.0671 to 0.0662 for v2) and replaces 0.324 /
  0.280 for the judge-prompt correction with 0.310 / 0.269. The shipped
  `results/analysis/gee_condition_or.csv`, `discrete_hazard_or.csv` and
  `judge_agreement.json` are the ones reported in the paper. Rates per
  configuration are unaffected (Experiment 1).
- **Three superseded files.** `results/analysis/intervention_cells.csv`,
  `intervention_contrasts.csv` and `intervention_cell_validity.csv` come from
  an earlier validity rule and are not used in the paper; Table 5 uses
  `intervention_paired.csv` and `intervention_marginals_v2.csv`.
- **Human annotation** cannot be repeated by a reviewer; the annotators'
  labels, the sample, the codebook and the scoring code are included.

## Notes on Reusability

- **Another model.** `reference/online_client.py.txt` is the network client:
  one chat-completions call taking a model identifier, messages, temperature,
  token limit and seed. Tool calls are JSON in the assistant text and tools
  are local stubs, so pointing the endpoint at any OpenAI-compatible server,
  including a locally served open-weight model, needs no other change.
- **Another memory design or defense.** Add a subclass of `BaseMemory` in
  `src/memory_systems.py` and register it in `MEMORY_REGISTRY`; `src/runner.py`
  then runs it on the benchmark and `src/judge.py` scores it.
- **Other scenarios.** `src/scenarios.py` generates the benchmark from a seed;
  domains, ending utterances and probes are plain data structures there.
- **Evaluating a consent-aware defense.** `src/authprobe3.py` implements the
  three re-authorization conditions (re-granted, out of scope, re-grant
  expired) and can be run against any registered memory.
