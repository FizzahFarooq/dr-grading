# Phase 3: smoke tests of the training pipeline (4 model/task combinations + 2 strategy checks).
runs = [
    "--config configs/e1_scratch_cnn.yaml --smoke-test",
    "--config configs/e1_scratch_cnn.yaml --smoke-test --set model.task=classification",
    "--config configs/e2_efficientnet_b3.yaml --smoke-test",
    "--config configs/e2_efficientnet_b3.yaml --smoke-test --set model.task=classification",
    # strategy checks: gradual unfreezing events over 5 epochs; frozen backbone + frozen BN
    "--config configs/e1_scratch_cnn.yaml --smoke-test --set finetune.strategy=gradual smoke_test.epochs=5",
    "--config configs/e2_efficientnet_b3.yaml --smoke-test --set finetune.strategy=frozen",
]
import time
for r in runs:
    t = time.time()
    sh(f"python -m src.train {r}")
    print(f"--- {time.time() - t:.0f}s: {r}")
sh("grep -h 'trainable:\\|BatchNorm\\|optimizer rebuilt\\|SMOKE' /kaggle/working/results/runs/smoke_*/train.log")
print("PHASE 3 SMOKE TESTS DONE")
