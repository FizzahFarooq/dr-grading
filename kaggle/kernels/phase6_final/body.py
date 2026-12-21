# Phase 6: train on train+val, single test evaluation. Phase 7: Grad-CAM on the test predictions.
sh("python -m src.train --config configs/final.yaml --final")
sh("python -m src.explain --run final")
print("PHASE 6+7 DONE")
