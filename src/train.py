"""Generic training loop (PROJECT_SPEC Section 9).

    python -m src.train --config configs/<file>.yaml [--smoke-test]
                        [--set model.task=classification ...] [--final]

Normal mode: train on `train`, select on `val` (early stopping on val QWK),
then tune regression thresholds on val and report val metrics.
--final:     train on train+val for a fixed number of epochs (cfg.final.epochs,
             taken from the selected run's best epoch) and evaluate ONCE on test,
             with thresholds taken from the selected run (cfg.final.thresholds_from).

Outputs in results/runs/<experiment_name>/: config.yaml, history.csv, best.pt,
metrics.json, curves.png, cm_<name>.png, roc_<name>.png, preds_<split>.csv,
thresholds.json (regression).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.dataset import class_weights, load_split, make_loader
from src.evaluate import (compute_metrics, plot_confusion, plot_curves, plot_roc, predict,
                          to_grades_and_score)
from src.losses import build_loss
from src.models import build_model, freeze_frozen_bn, last_stage, set_trainable
from src.thresholds import DEFAULT, crossfit_qwk, optimise_thresholds, qwk
from src.utils import (Timer, count_parameters, get_device, get_logger, load_config, load_json,
                       run_dir, save_config, save_json, set_seed)


# --------------------------------------------------------------------------- #
# Fine-tuning strategy (Unit 6)
# --------------------------------------------------------------------------- #
class StageController:
    """Decides which parts are trainable in each epoch.

    frozen : backbone frozen for the whole run (feature extraction)
    full   : everything trainable from epoch 1 (discriminative LRs)
    gradual: head only -> + last backbone stage -> everything
    """

    def __init__(self, model, cfg: dict, log):
        self.model, self.log = model, log
        self.strategy = cfg["finetune"]["strategy"]
        sched = cfg["finetune"]["gradual_schedule"]
        self.e_last, self.e_all = sched["last_stage"], sched["all"]
        self.state = None

    def target_state(self, epoch: int) -> str:
        if self.strategy == "frozen":
            return "head"
        if self.strategy == "full":
            return "all"
        if epoch < self.e_last:
            return "head"
        return "head+last" if epoch < self.e_all else "all"

    def apply(self, epoch: int) -> bool:
        """Set requires_grad for this epoch; True if the trainable set changed."""
        state = self.target_state(epoch)
        if state == self.state:
            return False
        set_trainable([self.model.backbone], state == "all")
        if state == "head+last":
            set_trainable(last_stage(self.model), True)
        set_trainable([self.model.head], True)
        n = count_parameters(self.model)
        self.log.info(f"[epoch {epoch}] trainable: {state} "
                      f"({n['trainable']:,} / {n['total']:,} params)")
        self.state = state
        return True

    def fully_trainable(self) -> bool:
        # 'frozen' never unfreezes, so for it the final state is already reached.
        return self.state == "all" or self.strategy == "frozen"


def build_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    """AdamW with discriminative LRs (backbone vs head). No weight decay on
    1-D parameters (biases, BatchNorm, GeM p): decaying them only hurts."""
    ft, wd = cfg["finetune"], cfg["train"]["weight_decay"]
    groups = []
    for part, lr in [(model.backbone, ft["backbone_lr"]), (model.head, ft["head_lr"])]:
        params = [p for p in part.parameters() if p.requires_grad]
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        for ps, w in [(decay, wd), (no_decay, 0.0)]:
            if ps:
                groups.append({"params": ps, "lr": lr, "base_lr": lr, "weight_decay": w})
    return torch.optim.AdamW(groups)


def lr_factor(step: int, total: int, warmup: int, schedule: str) -> float:
    """Linear warmup, then cosine decay to 0 (or constant: E5a ablation)."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


# --------------------------------------------------------------------------- #
def parse_overrides(items: list[str]) -> dict:
    """--set a.b=value -> {'a': {'b': value}} (value parsed as YAML)."""
    out: dict = {}
    for item in items or []:
        key, val = item.split("=", 1)
        d = out
        *parents, leaf = key.split(".")
        for k in parents:
            d = d.setdefault(k, {})
        d[leaf] = yaml.safe_load(val)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=parse_overrides(args.set), smoke_test=args.smoke_test)
    if args.set:
        cfg["experiment_name"] += "__" + "_".join(s.replace(".", "-").replace("=", "-")
                                                  for s in args.set)
    set_seed(cfg["seed"])
    device = get_device()
    amp = cfg["train"]["amp"] and device.type == "cuda"
    out = run_dir(cfg)
    log = get_logger(cfg["experiment_name"], out / "train.log")
    save_config(cfg, out / "config.yaml")
    task = cfg["model"]["task"]
    log.info(f"run {cfg['experiment_name']} | device {device} | amp {amp} | task {task}")

    # ---------------- data ----------------
    split = load_split(cfg)
    if args.final:
        train_df = split[split["split"].isin(["train", "val"])]
        eval_df, eval_name = split[split["split"] == "test"], "test"
        log.info("FINAL MODE: training on train+val, single evaluation on test")
    else:
        train_df, eval_df, eval_name = split[split["split"] == "train"], \
            split[split["split"] == "val"], "val"
    if args.smoke_test:
        n = cfg["smoke_test"]["n_images"]
        train_df = train_df.groupby("diagnosis", group_keys=False).head(n // 5 + 1).head(n)
        eval_df = eval_df.groupby("diagnosis", group_keys=False).head(n // 10 + 1).head(n // 2)
    train_loader = make_loader(train_df, cfg, train=True, device=device)
    eval_loader = make_loader(eval_df, cfg, train=False, device=device)
    weights = class_weights(train_df["diagnosis"].to_numpy(), cfg["loss"]["weight_power"])
    log.info(f"train {len(train_df)} | {eval_name} {len(eval_df)} | "
             f"class weights (train only) {np.round(weights.numpy(), 3).tolist()}")

    # ---------------- model ----------------
    model = build_model(cfg).to(device)
    ctrl = StageController(model, cfg, log)
    ctrl.apply(1)
    criterion = build_loss(cfg, weights.to(device))
    optimizer = build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    params = count_parameters(model)
    log.info(f"parameters: total {params['total']:,} | trainable at start {params['trainable']:,}")

    epochs = cfg["final"]["epochs"] if args.final and not args.smoke_test else cfg["train"]["epochs"]
    accum = cfg["train"]["grad_accum_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    total_steps = epochs * steps_per_epoch
    warmup_steps = cfg["train"]["warmup_epochs"] * steps_per_epoch
    es = cfg["train"]["early_stopping"]

    history, best_qwk, best_epoch, patience_left, step = [], -np.inf, 0, es["patience"], 0
    stopped_early = False
    with Timer() as total_timer:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            if ctrl.apply(epoch):
                optimizer = build_optimizer(model, cfg)   # new param groups after (un)freezing
                log.info(f"[epoch {epoch}] optimizer rebuilt with {len(optimizer.param_groups)} groups")
            model.train()
            n_bn = freeze_frozen_bn(model)
            if epoch == 1 and n_bn:
                log.info(f"{n_bn} BatchNorm layers of frozen parts kept in eval mode")

            # ---- train one epoch ----
            run_loss, n_seen, tr_out, tr_y = 0.0, 0, [], []
            optimizer.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(train_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    out_b = model(x)
                    loss = criterion(out_b, y)
                scaler.scale(loss / accum).backward()
                if (i + 1) % accum == 0 or i + 1 == len(train_loader):
                    f = lr_factor(step, total_steps, warmup_steps, cfg["train"]["lr_schedule"])
                    for g in optimizer.param_groups:
                        g["lr"] = g["base_lr"] * f
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                run_loss += loss.item() * len(y)
                n_seen += len(y)
                tr_out.append(out_b.detach().float().cpu())
                tr_y.append(y.cpu())
            tr_out_np = torch.cat(tr_out).numpy()
            tr_y_np = torch.cat(tr_y).numpy().astype(int)
            tr_grades, _ = to_grades_and_score(tr_out_np, task)

            # ---- evaluate (never on test inside the loop: test is used once, at the end) ----
            if args.final:
                ev_loss = ev_qwk = ev_acc = float("nan")
            else:
                ev_out, ev_y = predict(model, eval_loader, device, amp)
                with torch.no_grad():
                    ev_loss = criterion(torch.as_tensor(ev_out, device=device),
                                        torch.as_tensor(ev_y, device=device,
                                                        dtype=torch.float32 if task == "regression"
                                                        else torch.long)).item()
                ev_grades, _ = to_grades_and_score(ev_out, task)
                ev_qwk, ev_acc = qwk(ev_y, ev_grades), float((ev_grades == ev_y).mean())
            row = {"epoch": epoch, "trainable": ctrl.state,
                   "train_loss": run_loss / n_seen, "val_loss": ev_loss,
                   "train_qwk": qwk(tr_y_np, tr_grades), "val_qwk": ev_qwk,
                   "val_accuracy": ev_acc,
                   "lr_head": optimizer.param_groups[-1]["lr"],
                   "epoch_seconds": round(time.perf_counter() - t0, 1)}
            history.append(row)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            log.info(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                for k, v in row.items()))

            # ---- checkpoint + early stopping ----
            if args.final:
                torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, out / "best.pt")
                best_epoch = epoch
                continue
            if row["val_qwk"] > best_qwk:
                best_qwk, best_epoch, patience_left = row["val_qwk"], epoch, es["patience"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, out / "best.pt")
            elif not es.get("count_after_full_unfreeze", True) or ctrl.fully_trainable():
                patience_left -= 1
                if patience_left <= 0:
                    log.info(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                    stopped_early = True
                    break

    # ---------------- final evaluation of the best checkpoint ----------------
    state = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    ev_out, ev_y = predict(model, eval_loader, device, amp)
    hist = pd.DataFrame(history)
    plot_curves(hist, f"{cfg['experiment_name']}: learning curves", out / "curves.png")

    metrics = {"experiment": cfg.get("experiment", ""), "run": cfg["experiment_name"],
               "baseline_run": cfg.get("baseline_run"),
               "model": cfg["model"]["name"], "task": task,
               "strategy": cfg["finetune"]["strategy"], "lr_schedule": cfg["train"]["lr_schedule"],
               "dropout": cfg["model"]["dropout"], "ben_graham": cfg["data"]["ben_graham"],
               "parameters": params, "train_seconds": round(total_timer.seconds, 1),
               "epochs_run": len(history), "best_epoch": best_epoch,
               "stopped_early": stopped_early, "eval_split": eval_name, "n_train": len(train_df),
               "gem_p": float(model.head.pool.p.item())}

    cuts = None
    if task == "regression":
        if args.final:
            src = cfg["final"].get("thresholds_from")
            cuts = load_json(src)["optimised"] if src and Path(src).exists() else DEFAULT
            metrics["thresholds"] = {"used": cuts, "source": src}
        else:
            pred = np.clip(ev_out, 0, 4)
            cuts = optimise_thresholds(pred, ev_y)
            metrics["thresholds"] = {"default": DEFAULT, "optimised": cuts}
            metrics["val_qwk_default_cuts"] = qwk(ev_y, to_grades_and_score(ev_out, task)[0])
            metrics["val_qwk_optimised_crossfit"] = crossfit_qwk(pred, ev_y, cfg["seed"])
            metrics["val_qwk_optimised_in_sample"] = qwk(
                ev_y, to_grades_and_score(ev_out, task, cuts)[0])
            save_json({"default": DEFAULT, "optimised": cuts}, out / "thresholds.json")

    # Headline metrics: on val use DEFAULT cuts (thresholds tuned on val and scored on
    # val would be optimistic; the honest tuned number is the cross-fitted QWK above).
    # On test (final mode) use the cuts fixed beforehand from the selected val run.
    report_cuts = cuts if args.final else None
    grades, score = to_grades_and_score(ev_out, task, report_cuts, cfg["data"]["referable_min_grade"])
    m = compute_metrics(ev_y, grades, score, cfg["data"]["referable_min_grade"])
    metrics[eval_name] = m
    save_json(metrics, out / "metrics.json")

    preds = pd.DataFrame({"id_code": eval_df["id_code"].to_numpy(), "y": ev_y, "pred_grade": grades,
                          "referable_score": score})
    if task == "regression":
        preds["output"] = ev_out
    else:
        for c in range(ev_out.shape[1]):
            preds[f"logit_{c}"] = ev_out[:, c]
    preds.to_csv(out / f"preds_{eval_name}.csv", index=False)
    name = cfg["experiment_name"]
    plot_confusion(m["confusion_matrix"], f"{name} ({eval_name})", out / f"cm_{name}.png")
    plot_roc(ev_y, score, m["referable"]["auc"], f"Referable DR, {eval_name}", out / f"roc_{name}.png")
    log.info(f"{eval_name}: QWK {m['qwk']:.4f} | acc {m['accuracy']:.4f} | "
             f"referable AUC {m['referable']['auc']:.4f} | best epoch {best_epoch} | "
             f"{total_timer.seconds / 60:.1f} min")
    if args.smoke_test:
        print("SMOKE TEST PASSED:", name)


if __name__ == "__main__":
    main()
