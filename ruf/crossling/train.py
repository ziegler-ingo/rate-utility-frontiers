import itertools
import json
import math
from functools import partial
from typing import Any
from pathlib import Path


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader

from ruf.constants import Modality
from ruf.crossling.data import CrossLingualDataset, collate
from ruf.crossling.model import CrossLingualBottleneckEncoder
from ruf.utils import (
    seed_everything,
    seed_worker,
    unwrap_model,
    deepcopy_state_dict_to_cpu,
)


def _flatten_crossling_batch(
    x: tuple[torch.Tensor, ...],
    mask: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Flatten a parallel crosslingual batch from (B, K, ...) to (B*K, ...).

    The collate function returns:

        x[k]    = batch tensor for language k
        mask[k] = mask tensor for language k

    This function stacks as:

        stack(dim=1): (B, K, ...)
        reshape:      (B*K, ...)

    Therefore row i*K + k is content unit i, language k, matching:

        content_id = arange(B).repeat_interleave(K)
    """
    K = len(x)
    if K != len(mask):
        raise ValueError(f"len(x)={len(x)} does not match len(mask)={len(mask)}.")
    if K < 2:
        raise ValueError(
            "Semantic multi-positive training requires at least 2 languages per item."
        )

    B = x[0].shape[0]
    for k in range(K):
        if x[k].shape[0] != B:
            raise ValueError(
                f"Inconsistent batch size for x[{k}]: "
                f"expected {B}, got {x[k].shape[0]}."
            )
        if mask[k].shape[0] != B:
            raise ValueError(
                f"Inconsistent batch size for mask[{k}]: "
                f"expected {B}, got {mask[k].shape[0]}."
            )

    # Token/byte:
    #   x[k]:    (B, T)
    #   stacked: (B, K, T)
    #   flat:    (B*K, T)
    #
    # Pixel:
    #   x[k]:    (B, 1, H, W)
    #   stacked: (B, K, 1, H, W)
    #   flat:    (B*K, 1, H, W)
    inputs = torch.stack(
        [x_k.to(device, non_blocking=True) for x_k in x],
        dim=1,
    )
    attn_mask = torch.stack(
        [m_k.to(device, non_blocking=True) for m_k in mask],
        dim=1,
    )

    inputs = inputs.reshape(B * K, *inputs.shape[2:])
    attn_mask = attn_mask.reshape(B * K, *attn_mask.shape[2:])

    content_id = torch.arange(B, device=device).repeat_interleave(K)

    return inputs, attn_mask, content_id, B, K


# ── loss ──────────────────────────────────────────────────────────────────────


def multi_positive_info_nce(
    z: torch.Tensor,  # (N, D), N = B*K
    content_id: torch.Tensor,  # (N,), same id == positives
    log_temp: torch.Tensor,
) -> torch.Tensor:
    """Supervised-contrastive / multi-positive InfoNCE.

    Positives for row i are all j != i where content_id[j] == content_id[i].
    Denominator for row i is all a != i.
    """
    N = z.shape[0]
    if N != content_id.shape[0]:
        raise ValueError(
            f"z has {N} rows, but content_id has {content_id.shape[0]} entries."
        )

    z = F.normalize(z, dim=-1)
    inv_temp = log_temp.exp()

    logits = (z @ z.T) * inv_temp  # (N, N)

    self_mask = torch.eye(N, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))

    pos_mask = content_id.unsqueeze(0) == content_id.unsqueeze(1)
    pos_mask = pos_mask & ~self_mask

    pos_counts = pos_mask.sum(dim=1)
    if torch.any(pos_counts == 0):
        raise ValueError(
            "At least one anchor has no positives. "
            "Check that each batch has K >= 2 parallel languages per content unit."
        )

    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    # log_prob contains -inf on the diagonal and 0 * -inf will give NaNs
    sum_log_prob_pos = log_prob.masked_fill(~pos_mask, 0.0).sum(dim=1)
    mean_log_prob_pos = sum_log_prob_pos / pos_counts

    return -mean_log_prob_pos.mean()


# ── evaluation ────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ks: tuple[int, ...] = (1, 5, 10),
    language_labels: list[str] | None = None,
    language_metadata: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Cross-lingual Recall@k and MRR over the split.

    For every ordered language pair A -> B, content unit i in language A should
    retrieve content unit i in language B.

    In addition to macro averages over all ordered pairs, this also returns:
      - pair_metrics: flat list of per-pair metrics
      - pair_matrices: K x K matrices, rows = source, cols = target
    """
    model.eval()

    bank_parts: list[list[torch.Tensor]] | None = None
    observed_K: int | None = None

    for x, mask in loader:
        inputs, attn_mask, _content_id, B, K = _flatten_crossling_batch(
            x=x, mask=mask, device=device
        )

        if observed_K is None:
            observed_K = K
            bank_parts = [[] for _ in range(K)]
        elif K != observed_K:
            raise ValueError(f"Inconsistent K across batches: {K} vs {observed_K}.")

        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            z = model(inputs, attn_mask=attn_mask)  # (B*K, D)

        z = F.normalize(z.float(), dim=-1)
        z = z.reshape(B, K, -1)  # recover (content unit, language, dim)

        assert bank_parts is not None
        for k in range(K):
            bank_parts[k].append(z[:, k, :])

    if bank_parts is None:
        raise ValueError("Evaluation loader produced no batches.")

    banks = [torch.cat(parts, dim=0) for parts in bank_parts]  # K x (N, D)

    K = len(banks)
    if K < 2:
        raise ValueError("Evaluation requires at least 2 languages.")

    N = banks[0].shape[0]
    if any(bank.shape[0] != N for bank in banks):
        raise ValueError("Language banks have inconsistent pool sizes.")

    if language_labels is None:
        language_labels = [f"lang_{i}" for i in range(K)]
    elif len(language_labels) != K:
        raise ValueError(
            f"language_labels has length {len(language_labels)}, but evaluation K={K}."
        )

    if language_metadata is not None and len(language_metadata) != K:
        raise ValueError(
            f"language_metadata has length {len(language_metadata)}, "
            f"but evaluation K={K}."
        )

    labels = torch.arange(N, device=device)

    pair_metrics: list[dict[str, Any]] = []

    pair_matrices: dict[str, list[list[float | None]]] = {
        f"recall@{k}": [[None for _ in range(K)] for _ in range(K)] for k in ks
    }
    pair_matrices["mrr"] = [[None for _ in range(K)] for _ in range(K)]

    macro_values: dict[str, list[float]] = {f"recall@{k}": [] for k in ks}
    macro_values["mrr"] = []

    for a, b in itertools.permutations(range(K), 2):
        sims = banks[a] @ banks[b].T  # (N, N)

        ranks = (
            (sims.argsort(dim=1, descending=True) == labels.unsqueeze(1))
            .float()
            .argmax(dim=1)
        )

        entry: dict[str, Any] = {
            "source_idx": a,
            "target_idx": b,
            "source": language_labels[a],
            "target": language_labels[b],
        }

        for k in ks:
            metric_name = f"recall@{k}"
            value = (ranks < k).float().mean().item()

            entry[metric_name] = value
            pair_matrices[metric_name][a][b] = value
            macro_values[metric_name].append(value)

        mrr = (1.0 / (ranks.float() + 1)).mean().item()
        entry["mrr"] = mrr
        pair_matrices["mrr"][a][b] = mrr
        macro_values["mrr"].append(mrr)

        pair_metrics.append(entry)

    metrics: dict[str, Any] = {
        "pool_size": N,
        "n_languages": K,
        "n_pairs": K * (K - 1),
        "language_labels": language_labels,
        "pair_metrics": pair_metrics,
        "pair_matrices": pair_matrices,
    }

    if language_metadata is not None:
        metrics["language_metadata"] = language_metadata

    for k in ks:
        metric_name = f"recall@{k}"
        metrics[metric_name] = sum(macro_values[metric_name]) / len(
            macro_values[metric_name]
        )

    metrics["mrr"] = sum(macro_values["mrr"]) / len(macro_values["mrr"])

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
    train_ds: CrossLingualDataset,
    val_ds: CrossLingualDataset,
    test_ds: CrossLingualDataset,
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
        "num_languages": len(train_ds[0]) if len(train_ds) > 0 else 0,
        "language_order": language_order,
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

    train_ds = CrossLingualDataset(regime, modality, split="train")
    val_ds = CrossLingualDataset(regime, modality, split="validation")
    test_ds = CrossLingualDataset(regime, modality, split="test")

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty.")

    K = len(train_ds[0])
    if K < 2:
        raise ValueError(
            f"Semantic training requires at least 2 languages, but got K={K}."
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
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate, pad_to=test_ds.max_source_rate),
        pin_memory=pin_memory,
    )

    print(
        f"regime={regime}  modality={modality.value}  "
        f"K={K}  L={bottleneck_l}  D={bottleneck_d}  "
        f"R={bottleneck_l * bottleneck_d}  seed={seed}"
    )
    print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    vocab_size = train_ds.vocab_size if modality == Modality.TOKEN else None

    model = CrossLingualBottleneckEncoder(
        modality=modality,
        dim=dim,
        num_heads=num_heads,
        bottleneck_l=bottleneck_l,
        bottleneck_d=bottleneck_d,
        dropout_p=dropout_p,
        num_enc_layers=num_enc_layers,
        vocab_size=vocab_size,
    ).to(dev)

    if use_torch_compile:
        print("Using torch compile.")
        model = torch.compile(model)

    log_temp = nn.Parameter(torch.tensor(math.log(1.0 / init_temp), device=dev))

    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(
        list(model.parameters()) + [log_temp], lr=lr, weight_decay=weight_decay
    )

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
        f"_K{K}"
        f"_bs{batch_size}"
        f"_lr{lr:g}_wd{weight_decay:g}"
        f"_drop{dropout_p:g}_temp{init_temp:g}"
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

    language_metadata = config.get("language_order", None)

    if language_metadata is not None:
        language_labels = [
            str(
                entry.get("sib_code")
                or entry.get("lang_code")
                or entry.get("tok_name")
                or f"lang_{i}"
            )
            for i, entry in enumerate(language_metadata)
        ]
    else:
        language_labels = [f"lang_{i}" for i in range(K)]

    best_val_mrr = -1.0
    best_val_metrics: dict[str, Any] | None = None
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

        running_loss = 0.0
        n_anchors = 0
        n_content_units = 0
        grad_norm_value = 0.0
        observed_K: int | None = None

        for i, (x, mask) in enumerate(train_loader, start=1):
            inputs, attn_mask, content_id, B, K_batch = _flatten_crossling_batch(
                x=x, mask=mask, device=dev
            )

            if observed_K is None:
                observed_K = K_batch
            elif K_batch != observed_K:
                raise ValueError(
                    f"Inconsistent number of languages across batches: "
                    f"{K_batch} vs {observed_K}."
                )

            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                z = model(inputs, attn_mask=attn_mask)  # (B*K, D)

            if epoch == 1 and i == 1:
                print("z shape:", tuple(z.shape))

            loss = multi_positive_info_nce(
                z=z.float(),
                content_id=content_id,
                log_temp=log_temp.float(),
            )

            optimizer.zero_grad()
            loss.backward()

            grad_norm = nn.utils.clip_grad_norm_(
                parameters=list(model.parameters()) + [log_temp],
                max_norm=grad_clip,
            )

            optimizer.step()
            scheduler.step()

            anchors = int(content_id.numel())
            running_loss += loss.item() * anchors
            n_anchors += anchors
            n_content_units += B
            grad_norm_value = float(grad_norm.item())

        avg_loss = running_loss / n_anchors
        current_lr = optimizer.param_groups[0]["lr"]

        train_log_entry = {
            "epoch": epoch,
            "split": "train",
            "loss": avg_loss,
            "num_content_units": n_content_units,
            "num_anchors": n_anchors,
            "num_languages": observed_K,
            "grad_norm": grad_norm_value,
            "lr": current_lr,
            "temp": (1.0 / log_temp.exp()).item(),
            "inv_temp": log_temp.exp().item(),
        }

        with log_path.open("a") as f:
            f.write(json.dumps(train_log_entry) + "\n")

        if epoch % eval_every == 0 or epoch == epochs:
            val_metrics = evaluate(
                unwrap_model(model),  # type: ignore
                val_loader,
                dev,
                language_labels=language_labels,
                language_metadata=language_metadata,
            )
            val_mrr = float(val_metrics["mrr"])
            improved = val_mrr > best_val_mrr

            if improved:
                best_val_mrr = val_mrr
                best_val_metrics = dict(val_metrics)
                best_epoch = epoch
                best_state_dict = deepcopy_state_dict_to_cpu(model)  # type: ignore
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

    if best_state_dict is None or best_log_temp is None or best_val_metrics is None:
        raise RuntimeError(
            "No validation run completed, so no best model was selected."
        )

    unwrap_model(model).load_state_dict(best_state_dict)  # type: ignore
    log_temp.data.copy_(best_log_temp.to(dev))

    test_metrics = evaluate(
        unwrap_model(model),  # type: ignore
        test_loader,
        dev,
        language_labels=language_labels,
        language_metadata=language_metadata,
    )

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
        "config": config,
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
