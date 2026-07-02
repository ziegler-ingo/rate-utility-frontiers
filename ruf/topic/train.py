import json
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from torch.utils.data import DataLoader

from ruf.constants import Modality
from ruf.topic.data import PredictiveDataset, collate
from ruf.topic.model import PredictiveUtilityClassifier
from ruf.utils import (
    seed_everything,
    seed_worker,
    unwrap_model,
    deepcopy_state_dict_to_cpu,
)


def classification_metrics(
    y_true: list[int], y_pred: list[int], *, num_classes: int
) -> dict[str, int | float]:
    if len(y_true) == 0:
        raise ValueError("Cannot compute classification metrics for zero examples.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true has {len(y_true)} entries, but y_pred has {len(y_pred)}."
        )

    labels = list(range(num_classes))

    return {
        "num_examples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int,
) -> dict[str, int | float]:
    model.eval()

    running_loss = 0.0
    n_examples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for x, attn_mask, labels in loader:
        x = x.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            logits = model(x, attn_mask=attn_mask)

        loss = F.cross_entropy(logits.float(), labels)

        batch_size = labels.shape[0]
        running_loss += float(loss.item()) * batch_size
        n_examples += batch_size

        preds = logits.argmax(dim=1)
        all_targets.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())

    if n_examples == 0:
        raise ValueError("Evaluation loader produced no batches.")

    metrics = classification_metrics(all_targets, all_preds, num_classes=num_classes)
    metrics["loss"] = running_loss / n_examples

    return metrics


def make_config(
    *,
    regime: str,
    modality: Modality,
    bottleneck_l: int,
    bottleneck_d: int,
    dim: int,
    num_heads: int,
    num_enc_layers: int,
    seed: int,
    epochs: int,
    warmup_epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    weight_decay: float,
    dropout_p: float,
    grad_clip: float,
    eval_every: int,
    no_stop_epochs: int,
    early_stop_patience: int,
    use_tqdm: bool,
    use_torch_compile: bool,
    checkpoint_dir: str | Path,
    device: str,
    train_ds: PredictiveDataset,
    val_ds: PredictiveDataset,
    test_ds: PredictiveDataset,
) -> dict:
    language_order = []
    if hasattr(train_ds, "languages"):
        for sib_code, (tok_name, lang_code) in train_ds.languages:
            language_order.append(
                {
                    "sib_code": sib_code,
                    "tok_name": tok_name,
                    "lang_code": lang_code,
                }
            )

    return {
        "task": "sib200_classification",
        "regime": regime,
        "modality": modality.value,
        "bottleneck_l": bottleneck_l,
        "bottleneck_d": bottleneck_d,
        "dim": dim,
        "num_heads": num_heads,
        "num_enc_layers": num_enc_layers,
        "rate": bottleneck_l * bottleneck_d,
        "seed": seed,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_p": dropout_p,
        "grad_clip": grad_clip,
        "eval_every": eval_every,
        "no_stop_epochs": no_stop_epochs,
        "early_stop_patience": early_stop_patience,
        "checkpoint_dir": str(checkpoint_dir),
        "use_tqdm": use_tqdm,
        "use_torch_compile": use_torch_compile,
        "device": device,
        "num_classes": train_ds.num_classes,
        "label_mapping": getattr(train_ds, "label_mapping", None),
        "max_source_rate": train_ds.max_source_rate,
        "train_dataset_size": len(train_ds),
        "val_dataset_size": len(val_ds),
        "test_dataset_size": len(test_ds),
        "num_languages": len(language_order),
        "language_order": language_order,
        "sib200_cache_dir": str(train_ds.sib200_cache_dir),
        "selected_by": "validation_macro_f1",
        "loss": "cross_entropy",
    }


# ── training ──────────────────────────────────────────────────────────────────


def train_one(
    *,
    regime: str,
    modality: Modality,
    bottleneck_l: int,
    bottleneck_d: int,
    dim: int,
    num_heads: int,
    num_enc_layers: int,
    seed: int,
    epochs: int,
    warmup_epochs: int,
    no_stop_epochs: int,
    early_stop_patience: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    weight_decay: float,
    dropout_p: float,
    grad_clip: float,
    eval_every: int,
    use_tqdm: bool,
    use_torch_compile: bool,
    checkpoint_dir: str | Path,
):
    seed_everything(seed)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device_name)

    if early_stop_patience is None:
        early_stop_patience = epochs

    train_ds = PredictiveDataset(regime, modality, split="train")
    val_ds = PredictiveDataset(regime, modality, split="validation")
    test_ds = PredictiveDataset(regime, modality, split="test")

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty.")
    if (
        train_ds.num_classes != val_ds.num_classes
        or train_ds.num_classes != test_ds.num_classes
    ):
        raise ValueError(
            "Train/validation/test datasets disagree on num_classes: "
            f"train={train_ds.num_classes}, val={val_ds.num_classes}, "
            f"test={test_ds.num_classes}."
        )

    g = torch.Generator()
    g.manual_seed(seed)

    pin_memory = dev.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=partial(collate, pad_to=train_ds.max_source_rate),
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_to=val_ds.max_source_rate),
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_to=test_ds.max_source_rate),
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(
        f"regime={regime}  modality={modality.value}  "
        f"L={bottleneck_l}  D={bottleneck_d}  "
        f"R={bottleneck_l * bottleneck_d}  seed={seed}"
    )
    print(
        f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}  "
        f"num_classes={train_ds.num_classes}"
    )

    vocab_size = train_ds.vocab_size if modality == Modality.TOKEN else None

    model = PredictiveUtilityClassifier(
        modality=modality,
        dim=dim,
        num_heads=num_heads,
        bottleneck_l=bottleneck_l,
        bottleneck_d=bottleneck_d,
        dropout_p=dropout_p,
        num_enc_layers=num_enc_layers,
        num_classes=train_ds.num_classes,
        vocab_size=vocab_size,
    ).to(dev)

    if use_torch_compile:
        print("Using torch compile.")
        model = torch.compile(model)

    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)

    if warmup_steps > 0:
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.05,
                    end_factor=1.0,
                    total_iters=warmup_steps,
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_steps - warmup_steps),
                    eta_min=lr * 0.01,
                ),
            ],
            milestones=[warmup_steps],
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps),
            eta_min=lr * 0.01,
        )

    stem = (
        f"L{bottleneck_l}_LD{bottleneck_d}_D{dim}"
        f"_H{num_heads}_Nenc{num_enc_layers}"
        f"_C{train_ds.num_classes}"
        f"_bs{batch_size}"
        f"_lr{lr:g}_wd{weight_decay:g}"
        f"_drop{dropout_p:g}"
        f"_warm{warmup_epochs}"
        f"_clip{grad_clip:g}"
        f"_seed{seed}"
    )

    save_dir = Path(checkpoint_dir) / regime / modality.value / stem
    save_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = save_dir / "best.pt"
    log_path = save_dir / "train.jsonl"
    log_path.open("w").close()

    config_path = save_dir / "config.json"
    config = make_config(
        regime=regime,
        modality=modality,
        bottleneck_l=bottleneck_l,
        bottleneck_d=bottleneck_d,
        dim=dim,
        num_heads=num_heads,
        num_enc_layers=num_enc_layers,
        seed=seed,
        epochs=epochs,
        warmup_epochs=warmup_epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        lr=lr,
        weight_decay=weight_decay,
        dropout_p=dropout_p,
        grad_clip=grad_clip,
        eval_every=eval_every,
        no_stop_epochs=no_stop_epochs,
        early_stop_patience=early_stop_patience,
        use_tqdm=use_tqdm,
        use_torch_compile=use_torch_compile,
        checkpoint_dir=checkpoint_dir,
        device=device_name,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True))

    best_val_macro_f1 = -1.0
    best_val_metrics: dict[str, int | float] | None = None
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    stopped_epoch = epochs
    stop_reason: str | None = None

    epoch_iter = range(1, epochs + 1)
    if use_tqdm:
        epoch_iter = tqdm(epoch_iter, desc="epochs", unit="epoch")

    for epoch in epoch_iter:
        model.train()

        running_loss = 0.0
        n_examples = 0
        grad_norm_value = 0.0
        all_targets: list[int] = []
        all_preds: list[int] = []

        for x, attn_mask, labels in train_loader:
            x = x.to(dev, non_blocking=True)
            attn_mask = attn_mask.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)

            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                logits = model(x, attn_mask=attn_mask)

            loss = F.cross_entropy(logits.float(), labels)

            optimizer.zero_grad()
            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_(
                parameters=model.parameters(), max_norm=grad_clip
            )

            optimizer.step()
            scheduler.step()

            batch_size_actual = labels.shape[0]
            running_loss += float(loss.item()) * batch_size_actual
            n_examples += batch_size_actual
            grad_norm_value = float(grad_norm.item())

            preds = logits.argmax(dim=1)
            all_targets.extend(labels.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

        avg_loss = running_loss / n_examples
        train_metrics = classification_metrics(
            all_targets, all_preds, num_classes=train_ds.num_classes
        )
        train_metrics["loss"] = avg_loss

        current_lr = optimizer.param_groups[0]["lr"]

        train_log_entry = {
            "epoch": epoch,
            "split": "train",
            **train_metrics,
            "grad_norm": grad_norm_value,
            "lr": current_lr,
        }

        with log_path.open("a") as f:
            f.write(json.dumps(train_log_entry) + "\n")

        if epoch % eval_every == 0 or epoch == epochs:
            val_metrics = evaluate(
                unwrap_model(model), val_loader, dev, num_classes=train_ds.num_classes  # type: ignore
            )
            val_macro_f1 = float(val_metrics["macro_f1"])
            improved = val_macro_f1 > best_val_macro_f1

            if improved:
                best_val_macro_f1 = val_macro_f1
                best_val_metrics = dict(val_metrics)
                best_epoch = epoch
                best_state_dict = deepcopy_state_dict_to_cpu(model)  # type: ignore

            epochs_since_best = 0 if best_epoch < 0 else epoch - best_epoch

            val_log_entry = {
                "epoch": epoch,
                "split": "validation",
                **val_metrics,
                "selected_by": "macro_f1",
                "is_best": improved,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "epochs_since_best": epochs_since_best,
            }

            patience_out = (
                best_epoch >= 0
                and epoch != best_epoch
                and epoch >= no_stop_epochs
                and epochs_since_best >= early_stop_patience
            )

            if val_macro_f1 == 1.0:
                stop_reason = "validation_macro_f1_reached_1.0"
            elif patience_out:
                stop_reason = (
                    f"no validation macro_f1 improvement for {epochs_since_best} "
                    f"epochs after no_stop_epochs={no_stop_epochs}"
                )

            if stop_reason is not None:
                stopped_epoch = epoch
                val_log_entry["stop_reason"] = stop_reason

            with log_path.open("a") as f:
                f.write(json.dumps(val_log_entry) + "\n")

            if stop_reason is not None:
                print(f"Stopping training at epoch {epoch}: {stop_reason}.")
                break

    if best_state_dict is None or best_val_metrics is None:
        raise RuntimeError(
            "No validation run completed, so no best model was selected."
        )

    unwrap_model(model).load_state_dict(best_state_dict)  # type: ignore

    test_metrics = evaluate(
        unwrap_model(model), test_loader, dev, num_classes=train_ds.num_classes  # type: ignore
    )

    checkpoint = {
        "state_dict": best_state_dict,
        "epoch": best_epoch,
        "selected_by": "validation_macro_f1",
        "val_macro_f1": best_val_macro_f1,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "stopped_epoch": stopped_epoch,
        "stop_reason": stop_reason,
        "config": config,
    }

    torch.save(checkpoint, ckpt_path)

    print(f"\nbest val macro_f1={best_val_macro_f1:.4f} (epoch {best_epoch})")
    print(f"test: {test_metrics}")
    print(f"saved best checkpoint to {ckpt_path}")

    with log_path.open("a") as f:
        f.write(
            json.dumps(
                {
                    "epoch": best_epoch,
                    "split": "test",
                    "selected_by": "validation_macro_f1",
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_val_metrics": best_val_metrics,
                    **test_metrics,
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    import argparse

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True

    p = argparse.ArgumentParser()

    p.add_argument("--regime", required=True)
    p.add_argument("--modality", required=True, choices=["token", "byte", "pixel"])

    p.add_argument("--bottleneck-l", type=int, required=True)
    p.add_argument("--bottleneck-d", type=int, required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--num-heads", type=int, required=True)
    p.add_argument("--num-enc-layers", type=int, required=True)

    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--eval-every", type=int, required=True)
    p.add_argument("--no-stop-epochs", type=int, required=True)
    p.add_argument("--early-stop-patience", type=int, required=True)
    p.add_argument("--warmup-epochs", type=int, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--weight-decay", type=float, required=True)
    p.add_argument("--dropout-p", type=float, required=True)
    p.add_argument("--grad-clip", type=float, required=True)

    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--use-tqdm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--use-torch-compile", action=argparse.BooleanOptionalAction, default=False
    )

    args = p.parse_args()

    train_one(
        regime=args.regime,
        modality=Modality(args.modality),
        bottleneck_l=args.bottleneck_l,
        bottleneck_d=args.bottleneck_d,
        dim=args.dim,
        num_heads=args.num_heads,
        num_enc_layers=args.num_enc_layers,
        seed=args.seed,
        epochs=args.epochs,
        eval_every=args.eval_every,
        no_stop_epochs=args.no_stop_epochs,
        early_stop_patience=args.early_stop_patience,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout_p=args.dropout_p,
        grad_clip=args.grad_clip,
        checkpoint_dir=args.checkpoint_dir,
        use_tqdm=args.use_tqdm,
        use_torch_compile=args.use_torch_compile,
    )
