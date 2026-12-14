"""Pipeline de treino e avaliação dos Modelos 1 (`TemporalStatsMLP`) e 2 (`BiGRUClassifier`).

Segue exatamente o mesmo protocolo experimental de `src/train_transformer.py`
(mesmo split sem vazamento, mesma semente, pesos balanceados, `AdamW`, gradient clipping
e early stopping em `val_macro_f1`) para comparação justa no conjunto de teste.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.architectures import (
    BasePoseClassifier,
    BiGRUClassifier,
    TemporalStatsMLP,
    save_model_checkpoint,
)
from src.pose_extractor import (
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    BioPoseWindowDataset,
    load_processed_dataset,
    validate_dataset_payload,
)
from src.train_transformer import (
    compute_balanced_class_weights,
    evaluate_pose_model,
    save_training_report,
    set_global_seed,
)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> LambdaLR:
    def lr_lambda(current_epoch: int) -> float:
        if warmup_epochs > 0 and current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(warmup_epochs)
        progress = float(current_epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@dataclass
class MLPTrainConfig:
    """Hiperparâmetros padrão do Modelo 1 — Baseline Simples (`TemporalStatsMLP`)."""

    seq_len: int = DEFAULT_SEQ_LEN
    num_features: int = NUM_FEATURES
    num_classes: int = NUM_CLASSES
    hidden_dim: int = 256
    dropout: float = 0.25
    batch_size: int = 32
    epochs: int = 45
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 3
    grad_clip_norm: float = 1.0
    label_smoothing: float = 0.05
    early_stopping_patience: int = 10
    use_amp_fp16: bool = True
    seed: int = 42


@dataclass
class BiGRUTrainConfig:
    """Hiperparâmetros padrão do Modelo 2 — Rede Recorrente (`BiGRUClassifier`)."""

    seq_len: int = DEFAULT_SEQ_LEN
    num_features: int = NUM_FEATURES
    num_classes: int = NUM_CLASSES
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.25
    batch_size: int = 32
    epochs: int = 45
    lr: float = 8e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 3
    grad_clip_norm: float = 1.0
    label_smoothing: float = 0.05
    early_stopping_patience: int = 10
    use_amp_fp16: bool = True
    seed: int = 42


def train_pose_classifier(
    model: BasePoseClassifier,
    dataset_payload: dict[str, Any],
    *,
    batch_size: int = 32,
    epochs: int = 45,
    lr: float = 8e-4,
    weight_decay: float = 1e-2,
    warmup_epochs: int = 3,
    grad_clip_norm: float = 1.0,
    label_smoothing: float = 0.05,
    early_stopping_patience: int = 10,
    use_amp_fp16: bool = True,
    seed: int = 42,
    config_dict: dict[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Treina qualquer `BasePoseClassifier` no mesmo protocolo justo de treino/val/teste."""
    set_global_seed(seed)

    if "subject_or_video_id" in dataset_payload:
        validate_dataset_payload(dataset_payload, raise_on_error=True)

    target_device = _resolve_device(device)
    use_amp = bool(use_amp_fp16 and target_device.type == "cuda")

    x_all: torch.Tensor = dataset_payload["X"]
    y_all: torch.Tensor = dataset_payload["y"]
    splits: dict[str, list[int]] = dataset_payload["splits"]

    train_ds = BioPoseWindowDataset(
        x_all,
        y_all,
        indices=splits["train"],
        transform=train_transform,
    )
    val_indices = splits["val"] if splits.get("val") else splits["train"]
    val_ds = BioPoseWindowDataset(x_all, y_all, indices=val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(target_device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(target_device.type == "cuda"),
    )

    model = model.to(target_device)

    class_weights = compute_balanced_class_weights(
        train_ds.y,
        num_classes=model.num_classes,
    ).to(target_device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=epochs,
        warmup_epochs=warmup_epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    best_val_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            bx = batch_x.to(target_device, non_blocking=True)
            by = batch_y.to(target_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = int(by.shape[0])
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=-1) == by).sum().item())
            total += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_metrics = evaluate_pose_model(model, val_loader, criterion, target_device)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))
        history["lr"].append(round(current_lr, 6))

        if float(val_metrics["macro_f1"]) > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_metrics: dict[str, Any] | None = None
    test_indices = splits.get("test", [])
    if test_indices:
        test_ds = BioPoseWindowDataset(x_all, y_all, indices=test_indices)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=(target_device.type == "cuda"),
        )
        test_metrics = evaluate_pose_model(model, test_loader, criterion, target_device)

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = save_model_checkpoint(
            model,
            output_path=checkpoint_path,
            extra_metadata={
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "test_metrics": test_metrics,
                "train_config": config_dict or {},
                "history": history,
            },
        )

    return {
        "model": model,
        "model_name": model.model_family,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint_path": str(saved_path) if saved_path is not None else None,
        "trainable_params": model.count_trainable_parameters(),
    }


def train_temporal_stats_mlp(
    dataset_payload: dict[str, Any],
    config: MLPTrainConfig | None = None,
    checkpoint_path: str | Path | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Instancia e treina o Modelo 1 — Baseline Simples (`TemporalStatsMLP`)."""
    cfg = config or MLPTrainConfig()
    set_global_seed(cfg.seed)
    x_all: torch.Tensor = dataset_payload["X"]
    cfg.seq_len = int(x_all.shape[1])
    cfg.num_features = int(x_all.shape[2])

    model = TemporalStatsMLP(
        num_features=cfg.num_features,
        num_classes=cfg.num_classes,
        seq_len=cfg.seq_len,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    )
    return train_pose_classifier(
        model=model,
        dataset_payload=dataset_payload,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_epochs=cfg.warmup_epochs,
        grad_clip_norm=cfg.grad_clip_norm,
        label_smoothing=cfg.label_smoothing,
        early_stopping_patience=cfg.early_stopping_patience,
        use_amp_fp16=cfg.use_amp_fp16,
        seed=cfg.seed,
        config_dict=asdict(cfg),
        checkpoint_path=checkpoint_path,
        train_transform=train_transform,
        device=device,
    )


def train_bigru_classifier(
    dataset_payload: dict[str, Any],
    config: BiGRUTrainConfig | None = None,
    checkpoint_path: str | Path | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Instancia e treina o Modelo 2 — Rede Recorrente (`BiGRUClassifier`)."""
    cfg = config or BiGRUTrainConfig()
    set_global_seed(cfg.seed)
    x_all: torch.Tensor = dataset_payload["X"]
    cfg.seq_len = int(x_all.shape[1])
    cfg.num_features = int(x_all.shape[2])

    model = BiGRUClassifier(
        num_features=cfg.num_features,
        num_classes=cfg.num_classes,
        seq_len=cfg.seq_len,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )
    return train_pose_classifier(
        model=model,
        dataset_payload=dataset_payload,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_epochs=cfg.warmup_epochs,
        grad_clip_norm=cfg.grad_clip_norm,
        label_smoothing=cfg.label_smoothing,
        early_stopping_patience=cfg.early_stopping_patience,
        use_amp_fp16=cfg.use_amp_fp16,
        seed=cfg.seed,
        config_dict=asdict(cfg),
        checkpoint_path=checkpoint_path,
        train_transform=train_transform,
        device=device,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train_baselines",
        description="Treina TemporalStatsMLP e BiGRUClassifier no mesmo split do Transformer.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed/biopose_dataset.pt"),
        help="Caminho para o dataset processado (.pt).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Diretório de saída para checkpoints `.pt` e métricas `.json`.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("mlp", "bigru"),
        default=["mlp", "bigru"],
        help="Quais modelos baselines treinar (padrão: mlp bigru).",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    payload = load_processed_dataset(args.dataset)
    summaries: dict[str, Any] = {}

    if "mlp" in args.models:
        mlp_cfg = MLPTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        mlp_res = train_temporal_stats_mlp(
            dataset_payload=payload,
            config=mlp_cfg,
            checkpoint_path=args.models_dir / "temporal_stats_mlp_best.pt",
            device=args.device,
        )
        save_training_report(mlp_res, args.models_dir / "temporal_stats_mlp_metrics.json")
        summaries["temporal_stats_mlp"] = {
            "checkpoint_path": mlp_res["checkpoint_path"],
            "trainable_params": mlp_res["trainable_params"],
            "best_epoch": mlp_res["best_epoch"],
            "val_metrics": mlp_res["val_metrics"],
            "test_metrics": mlp_res["test_metrics"],
        }

    if "bigru" in args.models:
        gru_cfg = BiGRUTrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        gru_res = train_bigru_classifier(
            dataset_payload=payload,
            config=gru_cfg,
            checkpoint_path=args.models_dir / "bigru_best.pt",
            device=args.device,
        )
        save_training_report(gru_res, args.models_dir / "bigru_metrics.json")
        summaries["bigru"] = {
            "checkpoint_path": gru_res["checkpoint_path"],
            "trainable_params": gru_res["trainable_params"],
            "best_epoch": gru_res["best_epoch"],
            "val_metrics": gru_res["val_metrics"],
            "test_metrics": gru_res["test_metrics"],
        }

    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
