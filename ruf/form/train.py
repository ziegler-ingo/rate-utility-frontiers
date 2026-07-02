import json
import math
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader

from ruf.constants import Modality
from ruf.form.data import FormDataset, collate
from ruf.form.model import BottleneckEncoder
from ruf.utils import (
    seed_everything,
    seed_worker,
    unwrap_model,
    deepcopy_state_dict_to_cpu,
)


def info_nce(
    query: torch.Tensor, target: torch.Tensor, log_temp: torch.Tensor
) -> torch.Tensor:
    """Symmetric (CLIP-style) InfoNCE over in-batch negatives.

    query, target: (B, dim). target is already detached.
    Positives are on the diagonal: query_i matches target_i.
    """
    query = F.normalize(query, dim=-1)
    target = F.normalize(target, dim=-1)

    temp = log_temp.exp()
    logits = (query @ target.T) * temp  # (B, B)

    labels = torch.arange(query.shape[0], device=query.device)
    loss_q = F.cross_entropy(logits, labels)  # query -> target
    loss_t = F.cross_entropy(logits.T, labels)  # target -> query

    return 0.5 * (loss_q + loss_t)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Recall@k over the whole split as one retrieval pool.

    Encodes every item once, then ranks each query against all targets in
    the pool. The correct match for query i is target i.
    """
    model.eval()

    queries, targets = [], []
    for inputs, mask in loader:
        inputs = inputs.to(device)
        mask = mask.to(device)

        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=(inputs.device.type == "cuda")
        ):
            q, t = model(inputs, attn_mask=mask)
        queries.append(q.float())
        targets.append(t.float())

    queries = F.normalize(torch.cat(queries, dim=0), dim=-1)  # (N, dim)
    targets = F.normalize(torch.cat(targets, dim=0), dim=-1)  # (N, dim)
    N = queries.shape[0]

    sims = queries @ targets.T  # (N, N)
    labels = torch.arange(N, device=device)

    # rank of the correct target for each query
    ranks = (
        (sims.argsort(dim=1, descending=True) == labels.unsqueeze(1))
        .float()
        .argmax(dim=1)
    )

    metrics: dict[str, int | float] = {"pool_size": N}
    for k in ks:
        metrics[f"recall@{k}"] = (ranks < k).float().mean().item()
    metrics["mrr"] = (1.0 / (ranks.float() + 1)).mean().item()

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
    init_temp: float,
    use_tqdm: bool,
    use_torch_compile: bool,
    checkpoint_dir: str | Path,
    device: str,
    train_ds: FormDataset,
    val_ds: FormDataset,
    test_ds: FormDataset,
) -> dict:
    return {
        "regime": regime,
        "modality": modality.value,
        "bottleneck_l": bottleneck_l,
        "bottleneck_d": bottleneck_d,
        "dim": dim,
        "num_heads": num_heads,
        "latent_heads": max(1, bottleneck_d // 16),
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
        "init_temp": init_temp,
        "checkpoint_dir": str(checkpoint_dir),
        "use_tqdm": use_tqdm,
        "use_torch_compile": use_torch_compile,
        "device": device,
        "train_dataset_size": len(train_ds),
        "val_dataset_size": len(val_ds),
        "test_dataset_size": len(test_ds),
        "sib200_cache_dir": str(train_ds.sib200_cache_dir),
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
    init_temp: float,
    use_tqdm: bool = False,
    use_torch_compile: bool = False,
    checkpoint_dir: str | Path,
):
    seed_everything(seed)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device_name)

    if early_stop_patience is None:
        early_stop_patience = epochs

    train_ds = FormDataset(regime, modality, split="train")
    val_ds = FormDataset(regime, modality, split="validation")
    test_ds = FormDataset(regime, modality, split="test")

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=partial(collate, pad_to=train_ds.max_source_rate),
        worker_init_fn=seed_worker,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_to=val_ds.max_source_rate),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_to=test_ds.max_source_rate),
    )

    print(
        f"regime={regime}  modality={modality.value}  "
        f"L={bottleneck_l}  D={bottleneck_d}  R={bottleneck_l * bottleneck_d} "
        f"seed={seed}"
    )
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    vocab_size = train_ds.vocab_size if modality == Modality.TOKEN else None
    model = BottleneckEncoder(
        modality=modality,
        dim=dim,
        num_heads=num_heads,
        bottleneck_l=bottleneck_l,
        bottleneck_d=bottleneck_d,
        dropout_p=dropout_p,
        num_enc_layers=num_enc_layers,
        vocab_size=vocab_size,
        max_source_rate=train_ds.max_source_rate,
    ).to(dev)

    if use_torch_compile:
        print("Using torch compile.")
        model = torch.compile(model)

    # learned temperature (log-parameterized, CLIP-style)
    log_temp = nn.Parameter(torch.tensor(math.log(1.0 / init_temp), device=dev))

    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(
        list(model.parameters()) + [log_temp], lr=lr, weight_decay=weight_decay
    )

    total_steps = epochs * len(train_loader)
    warmup_steps = warmup_epochs * len(train_loader)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps
            ),
            optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=lr * 0.01
            ),
        ],
        milestones=[warmup_steps],
    )

    stem = (
        f"L{bottleneck_l}_LD{bottleneck_d}_D{dim}"
        f"_H{num_heads}_Nenc{num_enc_layers}"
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
        init_temp=init_temp,
        use_tqdm=use_tqdm,
        use_torch_compile=use_torch_compile,
        checkpoint_dir=checkpoint_dir,
        device=device_name,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True))

    best_val_mrr = -1.0
    best_val_metrics: dict[str, int | float] | None = None
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_log_temp: torch.Tensor | None = None
    stopped_epoch = epochs
    stop_reason: str | None = None

    epoch_iter = range(1, epochs + 1)
    if use_tqdm:
        epoch_iter = tqdm(epoch_iter, desc="epochs", unit="epoch")

    for epoch in epoch_iter:
        model.train()
        running_loss, n_examples = 0.0, 0
        grad_norm_value = 0.0

        for inputs, mask in train_loader:
            batch_size_actual = inputs.shape[0]

            inputs = inputs.to(dev)
            mask = mask.to(dev)

            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=(inputs.device.type == "cuda")
            ):
                query, target = model(inputs, attn_mask=mask)

            loss = info_nce(query.float(), target.float(), log_temp.float())

            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                parameters=list(model.parameters()) + [log_temp], max_norm=grad_clip
            )
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * batch_size_actual
            n_examples += batch_size_actual
            grad_norm_value = float(grad_norm.item())

        avg_loss = running_loss / n_examples
        current_lr = optimizer.param_groups[0]["lr"]

        train_log_entry = {
            "epoch": epoch,
            "split": "train",
            "loss": avg_loss,
            "num_examples": n_examples,
            "grad_norm": grad_norm_value,
            "lr": current_lr,
            "temp": (1.0 / log_temp.exp()).item(),
        }

        with log_path.open("a") as f:
            f.write(json.dumps(train_log_entry) + "\n")

        # eval
        if epoch % eval_every == 0 or epoch == epochs:
            val_metrics = evaluate(unwrap_model(model), val_loader, dev)  # type: ignore
            val_mrr = float(val_metrics["mrr"])
            improved = val_mrr > best_val_mrr

            if improved:
                best_val_mrr = val_mrr
                best_val_metrics = dict(val_metrics)
                best_epoch = epoch
                best_state_dict = deepcopy_state_dict_to_cpu(unwrap_model(model))  # type: ignore
                best_log_temp = log_temp.detach().cpu().clone()

            epochs_since_best = 0 if best_epoch < 0 else epoch - best_epoch

            val_log_entry = {
                "epoch": epoch,
                "split": "validation",
                **val_metrics,
                "selected_by": "mrr",
                "is_best": improved,
                "best_epoch": best_epoch,
                "best_val_mrr": best_val_mrr,
                "epochs_since_best": epochs_since_best,
            }

            patience_out = (
                best_epoch >= 0
                and epoch != best_epoch
                and epoch >= no_stop_epochs
                and epochs_since_best >= early_stop_patience
            )

            if val_metrics["recall@1"] >= 1.0:
                stop_reason = "validation_recall@1_reached_1.0"
            elif patience_out:
                stop_reason = (
                    f"no validation MRR improvement for {epochs_since_best} epochs "
                    f"after no_stop_epochs={no_stop_epochs}"
                )

            if stop_reason is not None:
                stopped_epoch = epoch
                val_log_entry["stop_reason"] = stop_reason

            with log_path.open("a") as f:
                f.write(json.dumps(val_log_entry) + "\n")

            if stop_reason is not None:
                print(f"Stopping training at epoch {epoch}: {stop_reason}.")
                break

    # test
    if best_state_dict is None or best_log_temp is None or best_val_metrics is None:
        raise RuntimeError(
            "No validation run completed, so no best model was selected."
        )

    unwrap_model(model).load_state_dict(best_state_dict)  # type: ignore
    log_temp.data.copy_(best_log_temp.to(dev))
    test_metrics = evaluate(unwrap_model(model), test_loader, dev)  # type: ignore

    checkpoint = {
        "state_dict": best_state_dict,
        "log_temp": best_log_temp,
        "epoch": best_epoch,
        "selected_by": "validation_mrr",
        "val_mrr": best_val_mrr,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "stopped_epoch": stopped_epoch,
        "stop_reason": stop_reason,
    }
    torch.save(checkpoint, ckpt_path)

    print(f"\nbest val MRR={best_val_mrr:.4f} (epoch {best_epoch})")
    print(f"test: {test_metrics}")
    print(f"saved best checkpoint to {ckpt_path}")

    with log_path.open("a") as f:
        f.write(
            json.dumps(
                {
                    "epoch": best_epoch,
                    "split": "test",
                    "selected_by": "validation_mrr",
                    "best_val_mrr": best_val_mrr,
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
    p.add_argument("--init-temp", type=float, required=True)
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
        init_temp=args.init_temp,
        grad_clip=args.grad_clip,
        checkpoint_dir=args.checkpoint_dir,
        use_tqdm=args.use_tqdm,
        use_torch_compile=args.use_torch_compile,
    )
