"""Diabetic Retinopathy grading package.

Kept deliberately light: importing ``src`` must not pull in torch, so that
``python -c "import src"`` works everywhere. Heavy modules (torch, timm, ...)
are imported inside the submodules that need them.
"""

__version__ = "0.1.0"
