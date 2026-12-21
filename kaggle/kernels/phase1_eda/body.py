# Phase 1: execute the EDA notebook in place; the executed copy (with outputs) and all
# figures/tables land in /kaggle/working and are pulled back into the repo.
sh("jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb "
   "--output-dir /kaggle/working/notebooks --ExecutePreprocessor.timeout=1800")
sh("ls -la /kaggle/working/results/figures /kaggle/working/results/tables")
print("PHASE 1 EDA EXECUTED")
