# Phase 0 check, run on Kaggle. Records the real environment so that
# requirements.txt is pinned to versions we actually ran with (not guessed).
import importlib
import json
import platform

sh('python -c "import src; print(\'import src OK, version\', src.__version__)"')

from src.utils import get_device, load_config, set_seed, save_json  # noqa: E402

PACKAGES = ["torch", "torchvision", "timm", "albumentations", "cv2", "sklearn", "scipy",
            "pandas", "numpy", "matplotlib", "seaborn", "imagehash", "PIL",
            "pytorch_grad_cam", "yaml", "tqdm"]
PIP_NAMES = {"cv2": "opencv-python", "sklearn": "scikit-learn", "PIL": "Pillow",
             "pytorch_grad_cam": "grad-cam", "yaml": "pyyaml"}

versions, missing = {}, []
for mod in PACKAGES:
    try:
        m = importlib.import_module(mod)
        versions[PIP_NAMES.get(mod, mod)] = getattr(m, "__version__", "unknown")
    except Exception as e:  # noqa: BLE001
        missing.append(f"{mod}: {e}")

import torch  # noqa: E402

set_seed(42)
cfg = load_config("configs/base.yaml")
aptos = cfg["paths"]["aptos_dir"]
import pandas as pd  # noqa: E402
from pathlib import Path  # noqa: E402

train_csv = Path(aptos) / "train.csv"
n_rows = len(pd.read_csv(train_csv)) if train_csv.exists() else None
n_imgs = len(list((Path(aptos) / "train_images").glob("*.png"))) if train_csv.exists() else None

report = {
    "python": platform.python_version(),
    "device": str(get_device()),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    if torch.cuda.is_available() else None,
    "cpu_count": __import__("os").cpu_count(),
    "packages": versions,
    "missing": missing,
    "aptos_dir": aptos,
    "train_csv_rows": n_rows,
    "train_png_count": n_imgs,
    "resolved_paths": cfg["paths"],
}
print(json.dumps(report, indent=2))
save_json(report, "/kaggle/working/results/env/kaggle_env.json")
sh("pip freeze > /kaggle/working/results/env/pip_freeze.txt")

assert not missing, f"Missing packages: {missing}"
assert n_rows == 3662 and n_imgs == 3662, "APTOS train data not found / incomplete"
print("\nPHASE 0 CHECK PASSED")
