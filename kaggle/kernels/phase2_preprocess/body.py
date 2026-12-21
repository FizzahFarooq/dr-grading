# Phase 2a: smoke test first (64 images), then the full cache.
sh("python -m src.preprocess --config configs/base.yaml --smoke-test")
sh("python -m src.preprocess --config configs/base.yaml")
sh("ls /kaggle/working/data/processed/384 | wc -l; ls /kaggle/working/data/processed/384_raw | wc -l; "
   "du -sh /kaggle/working/data/processed/*")
print("PHASE 2A PREPROCESS DONE")
