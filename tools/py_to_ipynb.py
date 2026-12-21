"""Convert a percent-format script (``# %%`` / ``# %% [markdown]`` cells) to .ipynb.

Notebooks are authored as plain .py files (easy to diff and review), then
converted: ``python tools/py_to_ipynb.py cells.py notebooks/01_eda.ipynb``.
"""

import json
import re
import sys
from pathlib import Path


def convert(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    for header, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if "[markdown]" in header:
            lines = [re.sub(r"^# ?", "", l) for l in body.splitlines()]
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": "\n".join(lines)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": body})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"}}}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{dst}: {len(cells)} cells")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
