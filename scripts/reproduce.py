"""Fetch the inputs, verify snapshots, and regenerate the analyses."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
cache = Path(".cache")
cache.mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
for name, entry in json.loads(Path("data/sources.json").read_text()).items():
    target = cache / name
    if not target.exists():
        temp = target.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--silent",
                "--show-error",
                entry["url"],
                "--output",
                str(temp),
            ],
            check=True,
        )
        temp.replace(target)
    with target.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise SystemExit(
            f"Source snapshot changed: {target}. Check upstream before repinning."
        )

env = dict(
    os.environ,
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MPLBACKEND="Agg",
    MPLCONFIGDIR=str(cache.resolve() / "matplotlib"),
)
for script in sorted(Path("scripts").glob("[0-9]*.py")):
    subprocess.run([sys.executable, str(script)], env=env, check=True)
