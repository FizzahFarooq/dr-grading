# Phase 2b: smoke test first, then the real dedup + split.
sh("python -m src.dedup_split --config configs/base.yaml --smoke-test")
sh("python -m src.dedup_split --config configs/base.yaml")
sh("head -5 /kaggle/working/data/splits/split.csv; head -5 /kaggle/working/data/splits/folds.csv")
print("PHASE 2B SPLIT DONE")
