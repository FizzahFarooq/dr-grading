"""Split results/figures/gradcam_grid.png into 3 page-sized parts (grades 0-1, 2-3, 4) for the Word report.

Row boundaries are found from the white gaps between subplot rows, so a cut never falls inside a row.
"""
from pathlib import Path

import numpy as np
from PIL import Image

FIG = Path(__file__).resolve().parents[1] / "results" / "figures"


def main():
    im = Image.open(FIG / "gradcam_grid.png").convert("RGB")
    white = (np.asarray(im).min(axis=2) > 245).all(axis=1)
    gaps, start = [], None
    for y, w in enumerate(white):
        if w and start is None:
            start = y
        if not w and start is not None:
            if y - start >= 8:
                gaps.append((start + y) // 2)
            start = None
    row_cuts = gaps[2:]                       # gaps[0:2] are above/below the figure title
    assert len(row_cuts) == 9, f"expected 9 gaps between 10 rows, found {len(row_cuts)}"
    bounds = [0, row_cuts[3], row_cuts[7], im.height]   # rows 1-4 | 5-8 | 9-10
    for i, name in enumerate(["grades01", "grades23", "grade4"]):
        im.crop((0, bounds[i], im.width, bounds[i + 1])).save(FIG / f"gradcam_grid_{name}.png")
        print(name, bounds[i], bounds[i + 1])
    for old in ("gradcam_grid_part1.png", "gradcam_grid_part2.png"):
        (FIG / old).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
