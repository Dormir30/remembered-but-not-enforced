# Licenses and attribution

Copyright (c) 2026 Hikaru Matsuoka.

The following licenses are granted for the material and rights held by the
authors. The public licenses apply upon distribution of this attachment; an
external public-hosting URL is not required to exercise them.

| Material | License | Scope |
| --- | --- | --- |
| `src/*.py`, `analysis/*.py`, `humaneval/*.py`, `reproduce.py` | MIT | Original experiment, offline replay, sampling/scoring and analysis code. |
| `reference/*` | MIT | Original client and stage scripts, retained as non-importable text for provenance. |
| `requirements-*.txt` | MIT | Dependency specifications; installed libraries retain their own licenses. |
| `data/`, `results/`, `cache/`, `humaneval/*.json`, `humaneval/round1/*.json`, `experiment_registry.csv` | CC BY 4.0 | Author-owned synthetic scenarios, data collection/selection/arrangement, numerical results, factual labels and author-held rights in cached replies; see the limited exclusions below. |
| `figures_rev/`, `audit/`, `verification/`, Markdown documentation, `MANIFEST.csv` | CC BY 4.0 | Author-owned figures, documentation, audit and reproduction records. |

The full MIT license is in `LICENSE-CODE.txt`. The unmodified Creative Commons
Attribution 4.0 International legal text is in `LICENSE-DATA.txt`.
`MANIFEST.csv` records the applicable license and rights scope for each file.

## Attribution

For CC BY 4.0 material, retain the credit "Hikaru Matsuoka, artifact of
'Remembered but Not Enforced' (PoPETs 2027(2)), v14 (2026), https://github.com/Dormir30/remembered-but-not-enforced", the copyright notice, and the license
notice/link, and indicate modifications. Link to the artifact source when
reasonably practicable. 
For code, preserve the MIT copyright and permission notice.

## Limited exclusions and upstream material

- Generated model-reply text appears in `cache/response_cache.zip` and in the
  raw response fields of `results/` and `humaneval/` records. CC BY 4.0 grants
  the authors' rights in those files and their dataset arrangement. It does
  not purport to grant independent third-party rights in generated or quoted
  text, or to replace terms governing the original model services. The recorded
  router/model identifiers are documented in `README.md`; they do not imply
  endorsement by a model provider.
- Human annotation exports contain only categorical decisions, not free notes
  or spreadsheet metadata. CC BY 4.0 covers author-held rights in the factual
  annotation dataset; independent rights of others, if any, are not granted.
- Third-party Python libraries are not bundled. Their original licenses apply
  when installed. No `acmart`/ACM LaTeX class or other manuscript template is
  included in this artifact ZIP; template notices in a separate manuscript
  source package remain unchanged and are not relicensed here.
- The license texts retain their own upstream terms. Creative Commons dedicates
  the text of its public licenses to the public domain under CC0, as stated
  at the end of `LICENSE-DATA.txt`.

The standard licenses grant only rights the licensors can grant; they do not
assert new copyright over facts or public-domain material. Their warranty and
liability provisions apply as written.

## Authoritative license sources

- MIT: https://opensource.org/license/mit
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/legalcode.txt

The CC legal text was retrieved from the official Creative Commons source on
2026-11-02. License notices were added in the v11 packaging and kept in v12; experiment source,
synthetic inputs, cached replies, labels and numerical outputs are unchanged
from the verified v10 manifest.
