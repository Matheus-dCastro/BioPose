from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.architectures import (
    BasePoseClassifier,
    PoseTransformerEncoder,
    load_trained_checkpoint,
    save_model_checkpoint,
)
from src.pose_extractor import (
    CLASS_NAMES,
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    BioPoseWindowDataset,
    load_processed_dataset,
    validate_dataset_payload,
)


def set_global_seed(seed: int = 42) -> None:
    """Fixa sementes de Python, NumPy e PyTorch para comparação justa entre os 3 modelos."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TransformerTrainConfig:
    """Hiperparâmetros padrão do `PoseTransformerEncoder` (P1)."""

    seq_len: int = DEFAULT_SEQ_LEN
    num_features: int = NUM_FEATURES
    num_classes: int = NUM_CLASSES
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    batch_size: int = 32
    epochs: int = 45
    lr: float = 8e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 4
    grad_clip_norm: float = 1.0
    label_smoothing: float = 0.05
    early_stopping_patience: int = 10
    use_amp_fp16: bool = True
    seed: int = 42


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Calcula Acurácia, Macro-F1, F1 por classe e Matriz de Confusão sem dependências extras."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_f1": {name: 0.0 for name in CLASS_NAMES[:num_classes]},
            "confusion_matrix": np.zeros((num_classes, num_classes), dtype=np.int64).tolist(),
        }

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_val, p_val in zip(y_t, y_p, strict=False):
        if 0 <= t_val < num_classes and 0 <= p_val < num_classes:
            cm[t_val, p_val] += 1

    accuracy = float(np.trace(cm) / max(1, y_t.size))
    f1_scores: list[float] = []
    per_class_f1: dict[str, float] = {}
    present_f1: list[float] = []

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        denom = 2.0 * tp + fp + fn
        f1_c = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_scores.append(f1_c)
        cls_name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"class_{c}"
        per_class_f1[cls_name] = round(f1_c, 4)
        if support > 0:
            present_f1.append(f1_c)

    macro_f1 = float(np.mean(present_f1 if present_f1 else f1_scores))
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def compute_balanced_class_weights(
    y_train: torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Calcula pesos inversamente proporcionais à frequência de cada classe no treino."""
    counts = torch.bincount(y_train.long(), minlength=num_classes).float()
    present = counts > 0
    weights = torch.ones(num_classes, dtype=torch.float32)
    if torch.any(present):
        total = counts[present].sum()
        num_present = float(present.sum().item())
        weights[present] = total / (num_present * counts[present])
        weights = weights / weights[present].mean().clamp(min=1e-6)
    return weights


@torch.no_grad()
def evaluate_pose_model(
    model: BasePoseClassifier,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Avalia qualquer `BasePoseClassifier` (`MLP`, `BiGRU` ou `PoseTransformer`) em um DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    for batch_x, batch_y in loader:
        bx = batch_x.to(device, non_blocking=True)
        by = batch_y.to(device, non_blocking=True)
        logits = model(bx)
        loss = criterion(logits, by)

        bs = int(by.shape[0])
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        targets_all.append(by.cpu().numpy())

    y_true = np.concatenate(targets_all, axis=0) if targets_all else np.zeros((0,), dtype=np.int64)
    y_pred = np.concatenate(preds_all, axis=0) if preds_all else np.zeros((0,), dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=model.num_classes)
    metrics["loss"] = round(total_loss / max(1, total_samples), 4)
    return metrics


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> LambdaLR:
    def lr_lambda(current_epoch: int) -> float:
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(max(1, warmup_epochs))
        progress = float(current_epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_pose_transformer(
    dataset_payload: dict[str, Any],
    config: TransformerTrainConfig | None = None,
    checkpoint_path: str | Path | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Treina o `PoseTransformerEncoder` (P1) respeitando o split sem vazamento do dataset."""
    cfg = config or TransformerTrainConfig()
    set_global_seed(cfg.seed)

    if "subject_or_video_id" in dataset_payload:
        validate_dataset_payload(dataset_payload, raise_on_error=True)

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(cfg.use_amp_fp16 and target_device.type == "cuda")

    x_all: torch.Tensor = dataset_payload["X"]
    y_all: torch.Tensor = dataset_payload["y"]
    splits: dict[str, list[int]] = dataset_payload["splits"]

    cfg.seq_len = int(x_all.shape[1])
    cfg.num_features = int(x_all.shape[2])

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
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=(target_device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        pin_memory=(target_device.type == "cuda"),
    )

    model = PoseTransformerEncoder(
        num_features=cfg.num_features,
        num_classes=cfg.num_classes,
        seq_len=cfg.seq_len,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
    ).to(target_device)

    class_weights = compute_balanced_class_weights(train_ds.y, num_classes=cfg.num_classes).to(
        target_device
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=cfg.epochs,
        warmup_epochs=cfg.warmup_epochs,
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

    for epoch in range(1, cfg.epochs + 1):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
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
            if epochs_without_improvement >= cfg.early_stopping_patience:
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
            batch_size=cfg.batch_size,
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
                "train_config": asdict(cfg),
                "history": history,
            },
        )

    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint_path": str(saved_path) if saved_path is not None else None,
        "trainable_params": model.count_trainable_parameters(),
    }


def evaluate_checkpoint_on_split(
    checkpoint_path: str | Path,
    dataset_payload: dict[str, Any],
    split: str = "test",
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Carrega um checkpoint `.pt` e avalia no split especificado (`val` ou `test`)."""
    splits: dict[str, list[int]] = dataset_payload["splits"]
    if split not in splits:
        raise ValueError(f"Split {split!r} ausente no dataset. Disponíveis: {sorted(splits)}.")
    indices = splits[split]
    if not indices:
        raise ValueError(f"Split {split!r} está vazio no dataset.")

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, _ = load_trained_checkpoint(checkpoint_path, device=target_device)
    ds = BioPoseWindowDataset(dataset_payload["X"], dataset_payload["y"], indices=indices)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(target_device.type == "cuda"),
    )
    criterion = nn.CrossEntropyLoss()
    return evaluate_pose_model(model, loader, criterion, target_device)


def save_training_report(result: dict[str, Any], output_path: str | Path) -> Path:
    """Exporta métricas, histórico e caminho do checkpoint em JSON (sem o objeto PyTorch)."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in result.items() if k != "model"}
    dst.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train_transformer",
        description="Treina o PoseTransformerEncoder (P1) e salva o melhor checkpoint .pt.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed/biopose_dataset.pt"),
        help="Caminho para o dataset processado (.pt).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/pose_transformer_best.pt"),
        help="Caminho para salvar o melhor checkpoint (.pt).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("models/pose_transformer_metrics.json"),
        help="Caminho opcional para exportar métricas e histórico em JSON.",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="Desabilita mixed precision FP16.")
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    payload = load_processed_dataset(args.dataset)
    cfg = TransformerTrainConfig(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_amp_fp16=not args.no_amp,
        seed=args.seed,
    )
    result = train_pose_transformer(
        dataset_payload=payload,
        config=cfg,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    if args.report_json is not None:
        save_training_report(result, args.report_json)

    summary = {
        "checkpoint_path": result["checkpoint_path"],
        "trainable_params": result["trainable_params"],
        "best_epoch": result["best_epoch"],
        "best_val_macro_f1": result["best_val_macro_f1"],
        "val_metrics": result["val_metrics"],
        "test_metrics": result["test_metrics"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
