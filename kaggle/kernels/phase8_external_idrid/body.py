# Phase 8: external validation on IDRiD with the final model saved by the phase6_final kernel.
# Inference only. Stops before IDRiD if the APTOS test predictions are not reproduced.
import glob, os
hits = glob.glob("/kaggle/input/**/runs/final/best.pt", recursive=True)
assert len(hits) == 1, f"expected one final model in the attached inputs, found {hits}"
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"python -m src.external predict --run-dir {os.path.dirname(hits[0])}")
print("PHASE 8 EXTERNAL IDRID DONE")
