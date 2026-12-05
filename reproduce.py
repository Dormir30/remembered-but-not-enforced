"""Run analyses from supplied raw outputs; inference is never requested."""
from pathlib import Path
import importlib.metadata, json, os, platform, subprocess, sys
ROOT = Path(__file__).resolve().parent
SCRIPTS = ["rev_supp.py", "rev_auth3.py", "rev_paraphrase.py", "rev_human.py", "audit_revision_numbers.py"]
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
logs = ROOT/"verification"; logs.mkdir(exist_ok=True)
(logs/"environment.json").write_text(json.dumps({"python": platform.python_version(),
    "platform": platform.system(), "packages": {name: importlib.metadata.version(name)
    for name in ("numpy", "pandas", "openpyxl")}}, indent=2), encoding="utf-8")
for name in SCRIPTS:
    source = ROOT/"analysis"/name
    if not source.exists():
        raise SystemExit("Missing required analysis: " + name)
    with (logs/(source.stem + ".log")).open("w", encoding="utf-8") as output:
        result = subprocess.run([sys.executable, "-X", "utf8", str(source)], cwd=ROOT,
                                env=env, stdout=output, stderr=subprocess.STDOUT)
    print(name, "OK" if result.returncode == 0 else "FAILED", flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
print("Completed without inference. Outputs: results/analysis/rev; logs: verification")
