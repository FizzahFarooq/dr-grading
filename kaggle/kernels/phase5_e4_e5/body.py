# Phase 5: E4 + E5 runs, one after another; a failure does not stop the others.
import subprocess
import time

failed = []
for c in ["e4_classification", "e5_constant_lr", "e5_dropout0"]:
    t = time.time()
    try:
        sh(f"python -m src.train --config configs/{c}.yaml")
    except subprocess.CalledProcessError as e:
        failed.append(c)
        print(f"!!! {c} FAILED: {e}")
    print(f"--- {c}: {(time.time() - t) / 60:.1f} min", flush=True)
print("FAILED RUNS:", failed or "none")
print("PHASE 5 DONE")
