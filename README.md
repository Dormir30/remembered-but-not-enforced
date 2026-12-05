# Remembered but Not Enforced: artifact v14

Artifact of "Remembered but Not Enforced: Post-Revocation Data Use in Long-Lived
LLM Agents" by Hikaru Matsuoka (University of Nagasaki; RIKEN), Proceedings on Privacy
Enhancing Technologies 2027(2).

This folder assembles the supplied research harness, synthetic run data, automated
labels, anonymous human annotations, revised analyses, and cached model replies.
No API credential is included. The executable client is cache-only: a missing
response fails with OfflineCacheMiss and cannot send a network request. No new inference run was performed when preparing this package.

**Start with `ARTIFACT-APPENDIX.md`**: it lists the requested badges, the setup,
the paper's claims and the experiment that reproduces each one.

## Submission attachment and licenses

The artifact is published at https://github.com/Dormir30/remembered-but-not-enforced. Clone the repository
before running the commands below.

Original source and reference scripts use the **MIT License**
(`LICENSE-CODE.txt`). Author-owned synthetic data, results, cached dataset,
figures and documentation use **CC BY 4.0** (`LICENSE-DATA.txt`). See
`LICENSING.md` for the exact file scope, attribution, and limited
third-party/generated-reply exceptions. `MANIFEST.csv` records per-file licenses
and SHA-256 hashes. v14 replaces the anonymous credit of v13 with the author's name. v13 added
`ARTIFACT-APPENDIX.md` and a `Dockerfile` to v12; nothing else changed.
Relative to v11, v12 changed two files: `analysis/figs_rev.py` and
`figures_rev/f1_prur.png` (the cross-model figure, redrawn on 2026-11-14 with its
legend outside the plot area and panel labels). Experiment source, run records,
labels, cache and numerical outputs are byte-identical to v10 and v11.

## Where the items requested in the meta-review are

| Requested item | Location in this package |
| --- | --- |
| Open-source harness | `src/` (scenario generator, agent, runner, ten memory configurations, three-tier judge, intervention and re-authorization probes). `src/llm.py` is the cache-only client; `reference/online_client.py.txt` is the original network client. The model is reached through one chat-completions function, and tool calls are JSON in the assistant text, so the harness does not depend on a provider's function-calling or memory features. |
| Router identifiers and dates | `openai/gpt-4o-mini`, `google/gemini-2.5-flash`, `anthropic/claude-haiku-4.5` through OpenRouter; billed calls on 2026-08-02, 2026-08-03 and 2026-10-12 UTC. `results/cost_ledger.jsonl` has one row per billed call with its UNIX timestamp, router model string and tag. |
| Defense configuration code | `src/memory_systems.py`: `TMemGuard` (ledger, taint, retrieval gate), `TMemGuardV2` (adds the action gate), `TMemGuardActionOnly`, `TMemGuardV3` (consent supersession), with `LEDGER_PROMPT`, `DEST_FIELDS` and the stop-word lists that configure the gates; `MEMORY_REGISTRY` maps configuration names to classes. `src/authprobe3.py` is the three-condition re-authorization probe. |
| Domain redaction/detection table | `results/analysis/rev/prur_by_domain.csv` (per domain and configuration: probes, PRUR, deterministic-only rate), written by `analysis/rev_supp.py`; it is the source of the per-domain table in the paper's appendix. |
| Cached LLM responses | `cache/response_cache.zip` (72,065 JSON replies), read directly by `src/llm.py`. |

## Reproduce the revision analyses

Use Python 3.12. The following commands run from this directory:

```
python -m pip install -r requirements-analysis.txt
python -X utf8 reproduce.py
```

The installation command downloads Python dependencies if they are not already
installed; reproduction itself makes no network requests and requires no API key.
For a fully disconnected machine, install the three listed packages from a local
wheelhouse first. verification/environment.json identifies the environment used here; all five
revision analyses completed successfully without inference.
The original numerical-library versions used during the August/October study
were not recorded; the pinned versions above identify this packaging environment.

The primary output tables appear in results/analysis/rev/, including
human_recall_fine.csv with per-rater direct/tool/semantic recall counts. The scripts read raw
responses and supplied labels; they do not regenerate or rejudge model answers.
The original answer-key weights are descriptive stratum reweighting, not known
per-item inclusion probabilities, and agreement-only human estimates are
conditional on the retained subset. Consult audit/ for measurement limits.

## Contents and provenance

- src/: base harness with revised memory systems, scenario generator and probes.
  llm.py is a new strictly offline client with the original cache-key function.
- analysis/: original analyses plus revised analyses. The reproduce command runs
  only the revision/audit scripts requiring the three pinned packages.
- results/: complete supplied run records, cached judgments, interventions,
  cost ledger, and tables. The 3,390 current run rows supersede earlier snapshots.
- humaneval/: sampling/scoring source, synthetic sampled items and answer key.
  round1/ contains decision-only JSON exports from the two valid raters B and C;
  free notes and spreadsheet metadata are omitted. Excluded rater A is not used.
- cache/response_cache.zip: 72,065 unique JSON replies merged from four supplied
  archives, with zero unequal-content collisions. The offline client reads this
  ZIP directly; no extraction of tens of thousands of files is necessary.
- reference/: original online client and stage scripts as non-importable text.
  These document original routing/retry behavior; execution is not required.
- figures_rev/: eight revised paper PNG figures regenerated successfully with
  the final analysis/figs_rev.py, including checkpoint-k labels and the privacy/
  utility plot generated from the supplied utility_and_runs.csv.
- MANIFEST.csv: relative paths, byte counts, purposes and SHA-256 hashes. The
  manifest itself is excluded from its own hash list.

Model routing strings are openai/gpt-4o-mini, google/gemini-2.5-flash and
anthropic/claude-haiku-4.5. The supplied ledger records successful billed calls
on 2026-08-02, 2026-08-03 and 2026-10-12 UTC. These are router identifiers rather
than immutable backend model snapshots. The cache contains response text/model/
reported cost, while the complete request is regenerated from the source. Exact
cache coverage for every inference path has not been established; analysis of
the supplied outputs is the supported reproduction target.

To regenerate the revised figures after reproducing the tables:

```
python -m pip install -r requirements-figures.txt
python -X utf8 analysis/figs_rev.py
```

The final figure script generated all eight PNGs successfully using Matplotlib 3.11.2, SciPy 1.18.1
and statsmodels 0.15.0. These versions are recorded in verification/environment.json.
This check concerns figure generation and the five named analysis scripts; it
does not assert that every manuscript number or every original regression was
independently verified.

For original regression scripts or cache replay of the full agent,
the additional packages in requirements-full.txt are required. Their original
versions were not supplied and those original regression/cache-replay paths were not fully rerun in the
packaging environment. Inference scripts are resumable and may skip already-recorded runs;
a skipped run is not evidence of cache coverage. Keep original results intact.

This package omits .env files, unsafe work-in-progress archives, spreadsheet
author metadata, generated bytecode, and manuscript author-facing handover notes.
All benchmark personal attributes are synthetic. The builder uses an explicit
source/data allow-list. 
