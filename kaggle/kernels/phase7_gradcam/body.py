# Re-draw the Grad-CAM grid from the final model saved by the phase6_final kernel.
import glob, os
hits = [p for p in glob.glob("/kaggle/input/**/runs/final/best.pt", recursive=True)]
assert hits, "final model not found in attached inputs"
run_dir = os.path.dirname(hits[0])
print("final run dir:", run_dir)
sh(f"python -m src.explain --run-dir {run_dir}")
print("PHASE 7 GRADCAM DONE")
