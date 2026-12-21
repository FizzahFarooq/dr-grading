# Phase 4a: E1 + E2, one run after another. A failing run (e.g. out of memory)
# is reported but does not stop the others.
import subprocess
import time

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
configs = ["e1_scratch_cnn", "e2_resnet50", "e2_densenet121", "e2_efficientnet_b3"]
failed = []
for c in configs:
    t = time.time()
    try:
        sh(f"python -m src.train --config configs/{c}.yaml")
    except subprocess.CalledProcessError as e:
        failed.append(c)
        print(f"!!! {c} FAILED: {e}")
    print(f"--- {c}: {(time.time() - t) / 60:.1f} min", flush=True)

sh("python -m src.summarize")
print("FAILED RUNS:", failed or "none")
print("PHASE 4A DONE")
