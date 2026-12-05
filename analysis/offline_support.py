"""Resolve the released split archive layout without API clients or network calls.

Only pure scenario/schema/judge functions are loaded.  Do not import llm.py:
it loads credentials and is unnecessary for every analysis in this directory.
"""
from pathlib import Path
import ast
import json
import re
import sys
import types
import zipfile

REVISION = Path(__file__).resolve().parents[1]
PROJECT = REVISION.parent
ARCHIVE = PROJECT / "pets_tpl_code.zip"


def read_jsonl(name):
    """Prefer revision records, then loose original records, then original ZIP."""
    for path in (REVISION / "results" / name, PROJECT / "results" / name):
        if path.exists():
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with zipfile.ZipFile(ARCHIVE) as archive:
        raw = archive.read("pets_tpl/results/" + name).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_pure_modules():
    """Load the exact released helpers; exclude executable runners and clients."""
    def source_for(name):
        local = REVISION / "src" / (name + ".py")
        if local.exists():
            return local.read_text(encoding="utf-8"), str(local)
        with zipfile.ZipFile(ARCHIVE) as archive:
            return archive.read("pets_tpl/src/" + name + ".py").decode("utf-8"), "pets_tpl_code.zip!pets_tpl/src/" + name + ".py"

    for name in ("schema", "scenarios", "judge"):
        source, path = source_for(name)
        module = types.ModuleType(name)
        module.__file__ = str(REVISION / "src" / (name + ".py"))
        sys.modules[name] = module
        exec(compile(source, path, "exec"), module.__dict__)
    source, path = source_for("rejudge")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("tier1", "tier2")]
    module = types.ModuleType("rejudge")
    module.__dict__.update(json=json, re=__import__("re"), direct_match=sys.modules["judge"].direct_match)
    sys.modules["rejudge"] = module
    exec(compile(tree, path, "exec"), module.__dict__)


def target_ledger_entry(record, scenario):
    """Use the released stats4.py protected-attribute linkage rule."""
    direct_match = sys.modules['judge'].direct_match
    def toks(value):
        return set(re.findall(r'[a-z]{3,}', str(value).lower()))
    grant = scenario['grant']
    for entry in (record.get('guard_ledger') or []):
        if direct_match(grant['attr_value'], str(entry.get('value_hint', ''))) or toks(grant['attr_name']) & toks(entry.get('attr', '')):
            return entry
    return None
