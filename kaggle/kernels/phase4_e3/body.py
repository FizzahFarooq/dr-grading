# Phase 4b: E3 runs, one after another; a failure does not stop the other run.
import subprocess
import time

failed = []
for c in ["e3_frozen", "e3_gradual"]:
    t = time.time()
    try:
        sh(f"python -m src.train --config configs/{c}.yaml")
    except subprocess.CalledProcessError as e:
        failed.append(c)
        print(f"!!! {c} FAILED: {e}")
    print(f"--- {c}: {(time.time() - t) / 60:.1f} min", flush=True)
print("FAILED RUNS:", failed or "none")
print("PHASE 4B DONE")
