"""Drive Kaggle from the local machine: nothing heavy runs locally.

Workflow
--------
1. ``python tools/kaggle_ops.py push-code``         upload the repo code as a private Kaggle dataset
2. ``python tools/kaggle_ops.py run <kernel>``      push + start kaggle/kernels/<kernel> on a Kaggle GPU
3. ``python tools/kaggle_ops.py status <kernel>``   check whether it finished
4. ``python tools/kaggle_ops.py pull <kernel>``     download its output and merge results/ (and
                                                    data/splits/) into this repo

Requirements (local): ``pip install kaggle`` and an API token in
``~/.kaggle/access_token`` (or a legacy ``~/.kaggle/kaggle.json``). Only the standard library is used here, so torch is
not needed on this PC.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
KERNELS = ROOT / "kaggle" / "kernels"
CODE_DATASET_SLUG = "dr-grading-code"
APTOS = "aptos2019-blindness-detection"

# What gets shipped to Kaggle (code only, never data or weights).
CODE_PATHS = ["src", "configs", "data/splits", "notebooks", "app", "tools", "kaggle",
              "requirements.txt", "requirements-kaggle.txt"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if cred.exists():
        return json.loads(cred.read_text())["username"]
    # New-style access token (~/.kaggle/access_token): ask the CLI who we are.
    r = subprocess.run([kaggle_exe(), "config", "view"], text=True, capture_output=True)
    for line in r.stdout.splitlines():
        if line.strip().startswith("- username:"):
            return line.split(":", 1)[1].strip()
    sys.exit("No Kaggle credentials: add an API token in ~/.kaggle/ (Kaggle > Settings > API).")


def kaggle_exe() -> str:
    """Path to the kaggle CLI, even when its Scripts folder is not on PATH."""
    exe = shutil.which("kaggle")
    if exe:
        return exe
    for cand in (Path(sys.executable).parent / "Scripts" / "kaggle.exe",
                 Path(sys.executable).parent / "kaggle"):
        if cand.exists():
            return str(cand)
    sys.exit("kaggle CLI not found: pip install kaggle")


def kaggle_cli(*args: str) -> subprocess.CompletedProcess:
    cmd = [kaggle_exe(), *args]
    print("$", " ".join(cmd))
    return subprocess.run(cmd, text=True)


# --------------------------------------------------------------------------- #
def push_code(message: str) -> None:
    """Zip the code into build/code_dataset/code.zip and version the dataset."""
    user = kaggle_username()
    out = BUILD / "code_dataset"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in CODE_PATHS:
            p = ROOT / rel
            files = [p] if p.is_file() else (sorted(p.rglob("*")) if p.exists() else [])
            for f in files:
                if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix != ".pt":
                    zf.write(f, f.relative_to(ROOT).as_posix())

    meta = {"title": "dr-grading code", "id": f"{user}/{CODE_DATASET_SLUG}",
            "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))

    # First time: create; afterwards: new version.
    r = kaggle_cli("datasets", "version", "-p", str(out), "-m", message, "--dir-mode", "skip")
    if r.returncode != 0:
        print("Version failed (dataset probably does not exist yet) -> creating it.")
        kaggle_cli("datasets", "create", "-p", str(out), "--dir-mode", "skip")


def build_kernel(name: str) -> Path:
    """Render kaggle/kernels/<name>/ into build/kernels/<name>/ (run.py + metadata)."""
    user = kaggle_username()
    src_dir = KERNELS / name
    if not src_dir.exists():
        sys.exit(f"Unknown kernel: {name} (see {KERNELS})")
    spec = json.loads((src_dir / "kernel.json").read_text())

    out = BUILD / "kernels" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    header = (ROOT / "kaggle" / "bootstrap.py").read_text(encoding="utf-8")
    body = (src_dir / "body.py").read_text(encoding="utf-8")
    (out / "run.py").write_text(header + "\n\n# ---- kernel body ----\n" + body,
                                encoding="utf-8")

    slug = f"dr-grading-{name.replace('_', '-')}"
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec.get("gpu", True),
        "enable_internet": True,        # needed for pip installs + pretrained weights
        "dataset_sources": [f"{user}/{CODE_DATASET_SLUG}"] + spec.get("datasets", []),
        "competition_sources": [APTOS],
        "kernel_sources": [s.replace("{user}", user) for s in spec.get("kernels", [])],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def kernel_ref(name: str) -> str:
    return f"{kaggle_username()}/dr-grading-{name.replace('_', '-')}"


def pull(name: str) -> None:
    """Download kernel output and merge results/ + data/splits/ into the repo."""
    dest = BUILD / "outputs" / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    # Skip the preprocessed image cache (thousands of <id>.png files): it stays
    # on Kaggle and is attached to later kernels directly.
    pattern = r"^(?!.*processed)(?!.*\.pt$)(?!(.*/)?[0-9a-f]{12}\.png$).*"   # weights stay on Kaggle too
    token = None
    while True:
        args = ["kernels", "output", kernel_ref(name), "-p", str(dest), "-o",
                "--file-pattern", pattern, "--page-size", "200"]
        if token:
            args += ["--page-token", token]
        r = subprocess.run([kaggle_exe(), *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        print("\n".join(l for l in (r.stdout + r.stderr).splitlines()
                        if "%|" not in l and l.strip()))
        nxt = [l.split("=", 1)[1].strip() for l in r.stdout.splitlines()
               if l.startswith("Next Page Token")]
        if not nxt or nxt[0] == token:
            break
        token = nxt[0]
    for sub in ("results", "data/splits", "notebooks"):
        src = dest / sub
        if src.exists():
            for f in src.rglob("*"):
                if f.is_file() and f.suffix not in {".pt", ".pth"}:
                    target = ROOT / sub / f.relative_to(src)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
            print(f"merged {src} -> {ROOT / sub}")
    print(f"Full output (incl. weights) kept in {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push-code"); p.add_argument("-m", "--message", default="update code")
    for c in ("build", "run", "status", "pull"):
        sub.add_parser(c).add_argument("kernel")
    a = ap.parse_args()

    if a.cmd == "push-code":
        push_code(a.message)
    elif a.cmd == "build":
        print(build_kernel(a.kernel))
    elif a.cmd == "run":
        kaggle_cli("kernels", "push", "-p", str(build_kernel(a.kernel)))
    elif a.cmd == "status":
        kaggle_cli("kernels", "status", kernel_ref(a.kernel))
    elif a.cmd == "pull":
        pull(a.kernel)


if __name__ == "__main__":
    main()
