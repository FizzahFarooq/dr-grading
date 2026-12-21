# ---- bootstrap (prepended to every Kaggle kernel by tools/kaggle_ops.py) ----
# Finds the project code in the attached "dr-grading-code" dataset, copies it to
# a writable folder, installs the few packages Kaggle's image lacks, and gives
# the kernel body an `sh()` helper. Outputs go to /kaggle/working (= kernel output).
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT = Path("/kaggle/input")
CODE = Path("/tmp/dr-grading")          # outside /kaggle/working -> not in the output


def _find_code_source():
    for d in INPUT.iterdir():
        if "aptos" in d.name:
            continue
        for hit in d.rglob("utils.py"):
            if hit.parent.name == "src" and (hit.parent.parent / "configs").exists():
                return "dir", hit.parent.parent
        for z in d.rglob("code.zip"):
            return "zip", z
    raise FileNotFoundError("dr-grading code dataset not attached to this kernel")


kind, source = _find_code_source()
if CODE.exists():
    shutil.rmtree(CODE)
if kind == "zip":
    with zipfile.ZipFile(source) as zf:
        zf.extractall(CODE)
else:
    shutil.copytree(source, CODE)
os.chdir(CODE)
sys.path.insert(0, str(CODE))
print(f"[bootstrap] code from {source} -> {CODE}")

# Results and splits are written to /kaggle/working so they become kernel output.
WORK = Path("/kaggle/working")
for sub in ("results", "data/splits"):
    (WORK / sub).mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                str(CODE / "requirements-kaggle.txt")], check=True)


def sh(cmd: str) -> None:
    """Run a shell command from the project root; fail the kernel if it fails."""
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=CODE)
