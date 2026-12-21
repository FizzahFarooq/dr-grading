"""Preprocess APTOS fundus photographs and cache them at 384 x 384.

Pipeline per image (PROJECT_SPEC Section 6):
    read (BGR->RGB) -> crop to retina -> pad to square + circular mask
    -> resize 384 -> [Ben Graham local-contrast enhancement -> re-mask]

Two caches are written, so the E5(c) ablation can switch Ben Graham off
without re-running anything:
    <processed_dir>/384/<id>.png       Ben Graham enhanced (default input)
    <processed_dir>/384_raw/<id>.png   cropped + masked + resized only

Usage:
    python -m src.preprocess --config configs/base.yaml [--smoke-test]
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils import Timer, get_logger, load_config, save_json, set_seed


# --------------------------------------------------------------------------- #
# Image operations (pure functions: easy to test and to reuse in the app)
# --------------------------------------------------------------------------- #
def load_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_to_retina(img: np.ndarray, threshold: int = 7) -> tuple[np.ndarray, bool]:
    """Crop to the bounding box of non-black pixels.

    Returns (cropped image, mask_was_empty). The black background around the
    retina carries no information and differs between cameras, so removing it
    makes images from different devices look more alike.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    if not mask.any():
        return img, True
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], False


def circle_mask(size: int, scale: float = 1.0) -> np.ndarray:
    """Boolean disc of radius scale * size / 2 centred in a size x size square."""
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) / 2.0
    r = scale * size / 2.0
    return (xx - c) ** 2 + (yy - c) ** 2 <= r ** 2


def pad_to_square(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pad with black to a centred square. Many APTOS images cut the retina at
    the top/bottom; padding (not stretching) keeps the retina circular.

    Returns (padded image, valid mask) where the mask is False on the padding,
    so later steps know which pixels are real retina and which are filler.
    """
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    padded = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    valid = np.zeros((s, s), dtype=np.uint8)
    valid[top:top + h, left:left + w] = 1
    return padded, valid


def retina_mask(img: np.ndarray, allowed: np.ndarray, threshold: int,
                erode_px: int = 2) -> np.ndarray:
    """Pixels that are really retina: bright enough, inside `allowed`
    (disc AND not padding), largest connected region with holes filled, then
    eroded a little to drop the dark anti-aliased rim. Some retinas are a bit
    smaller than the disc; without this, the dark ring between retina and disc
    produces a Ben Graham halo."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    m = ((gray > threshold) & allowed).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return allowed
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, thickness=-1)
    if erode_px > 0:
        filled = cv2.erode(filled, np.ones((3, 3), np.uint8), iterations=erode_px)
    return filled.astype(bool) & allowed


def apply_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[~mask] = 0
    return out


def ben_graham(img: np.ndarray, sigma: float, weights=(4, -4, 128),
               mask: np.ndarray | None = None) -> np.ndarray:
    """Subtract the local average colour (Gaussian blur) to highlight local
    contrast: lesions such as microaneurysms and exudates stand out, while
    differences in global brightness/colour cast between cameras shrink.

    Plain version (mask=None): cv2.addWeighted(img, 4, blur(img), -4, 128).

    Masked version: the local average is taken over retina pixels only, by
    normalised convolution: blur(img * mask) / blur(mask). Far from the retina
    edge this equals the plain version. At the edge, the plain version averages
    in the black background, which creates a bright halo ring and turns black
    padding grey. Its size depends on how each camera frames the eye, which
    would be a camera shortcut (see Phase 1 EDA).
    """
    a, b, gamma = weights
    if mask is None:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
        return cv2.addWeighted(img, a, blur, b, gamma)
    f = img.astype(np.float32)
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(f * m[..., None], (0, 0), sigmaX=sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigmaX=sigma)
    local_mean = num / np.maximum(den, 1e-6)[..., None]
    out = a * f + b * local_mean + gamma
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_image(img: np.ndarray, cfg_data: dict) -> dict:
    """Run the full pipeline on one RGB image; returns every intermediate step."""
    size = cfg_data["img_size"]
    cropped, empty = crop_to_retina(img, cfg_data["crop_threshold"])
    square, valid = pad_to_square(cropped)
    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(valid, (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    # Retina mask = real retina pixels inside (disc AND not padding).
    mask = retina_mask(resized, circle_mask(size, cfg_data["mask_scale"]) & valid,
                       cfg_data["crop_threshold"], cfg_data.get("mask_erode_px", 2))
    raw = apply_mask(resized, mask)
    bg = ben_graham(raw, cfg_data["ben_graham_sigma"], cfg_data["ben_graham_weights"],
                    mask=mask if cfg_data.get("ben_graham_masked", True) else None)
    bg = apply_mask(bg, mask)
    return {"cropped": cropped, "raw": raw, "ben_graham": bg, "mask": mask,
            "mask_empty": empty}


# --------------------------------------------------------------------------- #
# Batch processing
# --------------------------------------------------------------------------- #
def _process_one(id_code: str, src_dir: str, out_bg: str, out_raw: str,
                 cfg_data: dict) -> dict:
    p_bg = Path(out_bg) / f"{id_code}.png"
    p_raw = Path(out_raw) / f"{id_code}.png"
    if p_bg.exists() and p_raw.exists():
        return {"id_code": id_code, "status": "skipped"}
    img = load_rgb(Path(src_dir) / f"{id_code}.png")
    res = preprocess_image(img, cfg_data)
    params = [cv2.IMWRITE_PNG_COMPRESSION, cfg_data["png_compression"]]
    cv2.imwrite(str(p_raw), cv2.cvtColor(res["raw"], cv2.COLOR_RGB2BGR), params)
    cv2.imwrite(str(p_bg), cv2.cvtColor(res["ben_graham"], cv2.COLOR_RGB2BGR), params)
    return {"id_code": id_code, "status": "written", "orig_h": img.shape[0],
            "orig_w": img.shape[1], "crop_h": res["cropped"].shape[0],
            "crop_w": res["cropped"].shape[1], "mask_empty": res["mask_empty"]}


def save_examples_figure(df: pd.DataFrame, src_dir: Path, cfg: dict, out: Path) -> None:
    """One image per grade: original | cropped + masked + resized | Ben Graham."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
    rng = np.random.default_rng(cfg["seed"])
    grades = sorted(df["diagnosis"].unique())
    fig, axes = plt.subplots(len(grades), 4, figsize=(12, 3 * len(grades)))
    axes = np.atleast_2d(axes)
    d = cfg["data"]
    for r, g in enumerate(grades):
        idc = rng.choice(df.loc[df["diagnosis"] == g, "id_code"].to_numpy())
        img = load_rgb(src_dir / f"{idc}.png")
        res = preprocess_image(img, d)
        plain = apply_mask(ben_graham(res["raw"], d["ben_graham_sigma"],
                                      d["ben_graham_weights"]),
                           circle_mask(d["img_size"], d["mask_scale"]))
        panels = [(img, f"Original {img.shape[1]}x{img.shape[0]}"),
                  (res["raw"], "Cropped + retina mask, 384 px"),
                  (plain, "Plain Ben Graham (artefacts)"),
                  (res["ben_graham"], "Masked Ben Graham (used)")]
        for c, (im, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=9, color="#191919")
        axes[r, 0].set_ylabel(f"{g} · {names[int(g)]}\n{idc[:8]}", fontsize=9,
                              color="#191919")
    fig.suptitle("Preprocessing pipeline, one random image per grade", x=0.02,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, smoke_test=args.smoke_test)
    set_seed(cfg["seed"])
    results = Path(cfg["paths"]["results_dir"])
    log = get_logger("preprocess", results / "logs" / "preprocess.log")

    aptos = Path(cfg["paths"]["aptos_dir"])
    src_dir = aptos / "train_images"
    df = pd.read_csv(aptos / "train.csv")
    if args.smoke_test:
        df = df.sample(n=cfg["smoke_test"]["n_images"], random_state=cfg["seed"])

    proc = Path(cfg["paths"]["processed_dir"])
    size = cfg["data"]["img_size"]
    out_bg, out_raw = proc / str(size), proc / f"{size}_raw"
    out_bg.mkdir(parents=True, exist_ok=True)
    out_raw.mkdir(parents=True, exist_ok=True)

    workers = cfg["data"]["workers"]
    workers = os.cpu_count() if workers == "auto" else int(workers)
    log.info(f"{len(df)} images | {workers} workers | -> {out_bg} and {out_raw}")

    fn = partial(_process_one, src_dir=str(src_dir), out_bg=str(out_bg),
                 out_raw=str(out_raw), cfg_data=cfg["data"])
    with Timer() as t, Pool(workers) as pool:
        rows = list(pool.imap_unordered(fn, df["id_code"].tolist(), chunksize=8))
    meta = pd.DataFrame(rows)
    written = meta[meta["status"] == "written"]
    log.info(f"done in {t.seconds:.0f}s: {len(written)} written, "
             f"{(meta['status'] == 'skipped').sum()} skipped")

    # Verify the cache is complete: every id has both files.
    missing = [i for i in df["id_code"] if not (out_bg / f"{i}.png").exists()
               or not (out_raw / f"{i}.png").exists()]
    tag = "smoke_" if args.smoke_test else ""
    (results / "tables").mkdir(parents=True, exist_ok=True)
    if len(written):
        meta.to_csv(results / "tables" / f"{tag}preprocess_meta.csv", index=False)
    summary = {"images": len(df), "written": int(len(written)),
               "skipped": int((meta["status"] == "skipped").sum()),
               "missing_after_run": len(missing),
               "empty_masks": int(written.get("mask_empty", pd.Series(dtype=bool)).sum()),
               "seconds": round(t.seconds, 1), "workers": workers,
               "output_dirs": [str(out_bg), str(out_raw)]}
    save_json(summary, results / f"{tag}preprocess_summary.json")
    log.info(summary)

    save_examples_figure(df, src_dir, cfg,
                         results / "figures" / f"{tag}preprocessing_examples.png")
    if missing:
        raise SystemExit(f"{len(missing)} images missing from the cache, e.g. {missing[:5]}")


if __name__ == "__main__":
    main()
