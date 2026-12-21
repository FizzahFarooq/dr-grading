"""Models (PROJECT_SPEC Section 8): ScratchCNN, GeM pooling, head, build_model().

Every model is `DRModel(backbone, head)`:
    backbone: image -> feature map (B, C, H, W)
    head:     GeM pooling -> Dropout -> Linear(C, out)
with out = 1 (regression: the grade as a number) or 5 (classification).
Keeping `backbone` and `head` as attributes makes freezing, unfreezing and
per-part learning rates simple.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Custom layer (Unit 4): Generalised Mean pooling with a learnable exponent
# --------------------------------------------------------------------------- #
class GeM(nn.Module):
    """GeM(x) = (mean(x^p))^(1/p) over the spatial dims, with p learned.

    p = 1 is average pooling and p -> infinity approaches max pooling. Small,
    sparse lesions are washed out by plain averaging; a learnable p lets the
    network decide how much to emphasise the strongest activations.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().clamp(min=self.eps).pow(self.p)    # float32: pow is unstable in fp16
        x = F.adaptive_avg_pool2d(x, 1).pow(1.0 / self.p)
        return x.flatten(1)

    def extra_repr(self) -> str:
        return f"p={self.p.item():.3f}, eps={self.eps}"


class Head(nn.Module):
    def __init__(self, in_features: int, out: int, dropout: float, p_init: float):
        super().__init__()
        self.pool = GeM(p_init)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, out)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.pool(feats)))


# --------------------------------------------------------------------------- #
# Scratch CNN (Unit 5): VGG-style blocks with BatchNorm
# --------------------------------------------------------------------------- #
class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),   # BN has a bias
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class ScratchBlock(nn.Sequential):
    """[Conv3x3 -> BN -> ReLU] x 2 -> MaxPool(2): halves resolution."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(ConvBNReLU(c_in, c_out), ConvBNReLU(c_out, c_out), nn.MaxPool2d(2))


class ScratchCNN(nn.Module):
    """4 blocks, channels 32-64-128-256: 384 px -> 24 x 24 x 256 feature map."""

    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        blocks, c_in = [], 3
        for c in channels:
            blocks.append(ScratchBlock(c_in, c))
            c_in = c
        self.blocks = nn.Sequential(*blocks)
        self.num_features = c_in
        for m in self.modules():                         # He init for ReLU networks
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class DRModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: Head, name: str):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.name = name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(self.backbone.forward_features(x))
        return out.squeeze(1) if out.shape[1] == 1 else out


def build_model(cfg: dict) -> DRModel:
    m = cfg["model"]
    out = 1 if m["task"] == "regression" else cfg["data"]["num_classes"]
    if m["name"] == "scratch_cnn":
        backbone = ScratchCNN()
    else:
        import timm
        # num_classes=0 + global_pool='' -> timm gives us the raw feature map.
        backbone = timm.create_model(m["name"], pretrained=m["pretrained"],
                                     num_classes=0, global_pool="")
    head = Head(backbone.num_features, out, m["dropout"], m["gem_p_init"])
    return DRModel(backbone, head, m["name"])


def last_stage(model: DRModel) -> list[nn.Module]:
    """Modules forming the deepest stage of each backbone (gradual unfreezing)."""
    b, name = model.backbone, model.name
    if name.startswith("resnet"):
        return [b.layer4]
    if name.startswith("densenet"):
        return [b.features.denseblock4, b.features.norm5]
    if name.startswith("efficientnet"):
        return [b.blocks[-1], b.conv_head, b.bn2]
    if name == "scratch_cnn":
        return [b.blocks[-1]]
    raise ValueError(f"no last-stage definition for {name}")


def set_trainable(modules, flag: bool) -> None:
    for mod in modules:
        for p in mod.parameters():
            p.requires_grad = flag


def freeze_frozen_bn(model: nn.Module) -> int:
    """Put every BatchNorm whose parameters are frozen into eval mode.

    requires_grad=False stops weight updates, but in train mode BatchNorm
    still overwrites its running mean/variance with statistics of the new
    data. A 'frozen' backbone would then silently change. Call after
    model.train() every epoch. Returns the number of BN layers frozen."""
    n = 0
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            params = list(mod.parameters())
            if params and not any(p.requires_grad for p in params):
                mod.eval()
                n += 1
    return n
