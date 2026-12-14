from __future__ import annotations

import json
from pathlib import Path

import torch
from src.architectures import (
    MODEL_REGISTRY,
    BiGRUClassifier,
    TemporalStatsMLP,
    build_model,
    load_trained_checkpoint,
    save_model_checkpoint,
)
from src.pose_extractor import (
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    group_stratified_split,
)
from src.train_baselines import (
    BiGRUTrainConfig,
    MLPTrainConfig,
    train_bigru_classifier,
    train_temporal_stats_mlp,
)
from src.train_transformer import evaluate_checkpoint_on_split, save_training_report


def _make_synthetic_dataset(groups_per_class: int = 5, windows_per_group: int = 2) -> dict:
    rng = torch.Generator().manual_seed(42)
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    gids: list[str] = []

    for c in range(NUM_CLASSES):
        for g in range(groups_per_class):
            gid = f"subj_c{c}_g{g}"
            base = (
                torch.randn(windows_per_group, DEFAULT_SEQ_LEN, NUM_FEATURES, generator=rng) * 0.2
            )
            base[:, :, c * 4 : (c + 1) * 4] += 2.0
            xs.append(base)
            ys.extend([c] * windows_per_group)
            gids.extend([gid] * windows_per_group)

    x_tensor = torch.cat(xs, dim=0).float()
    y_tensor = torch.tensor(ys, dtype=torch.long)
    splits = group_stratified_split(y=ys, subject_or_video_ids=gids, seed=42)
    return {
        "X": x_tensor,
        "y": y_tensor,
        "subject_or_video_id": gids,
        "splits": {"train": splits.train_idx, "val": splits.val_idx, "test": splits.test_idx},
        "config": {"privacy_raw_frames_persisted": False},
    }


def test_baseline_architectures_registered_and_contract(tmp_path: Path) -> None:
    assert "temporal_stats_mlp" in MODEL_REGISTRY
    assert "bigru" in MODEL_REGISTRY
    assert "pose_transformer" in MODEL_REGISTRY

    x = torch.randn(3, DEFAULT_SEQ_LEN, NUM_FEATURES)
    x_single_frame = torch.randn(2, 1, NUM_FEATURES)
    x_long = torch.randn(2, 48, NUM_FEATURES)

    for name, expected_cls in (
        ("temporal_stats_mlp", TemporalStatsMLP),
        ("bigru", BiGRUClassifier),
    ):
        model = build_model(name)
        assert isinstance(model, expected_cls)
        model.eval()

        logits = model(x)
        assert logits.shape == (3, NUM_CLASSES)
        assert torch.isfinite(logits).all()

        # Garante robustez mesmo com janela de 1 frame (sem NaN em std) ou maior que seq_len
        assert torch.isfinite(model(x_single_frame)).all()
        assert model(x_long).shape == (2, NUM_CLASSES)

        probs = model.predict_proba(x)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)

        ckpt_path = save_model_checkpoint(model, tmp_path / f"{name}.pt")
        loaded, ckpt = load_trained_checkpoint(ckpt_path, device="cpu")
        assert ckpt["model_name"] == name
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_train_temporal_stats_mlp_end_to_end(tmp_path: Path) -> None:
    payload = _make_synthetic_dataset()
    cfg = MLPTrainConfig(
        hidden_dim=64,
        batch_size=16,
        epochs=6,
        warmup_epochs=1,
        use_amp_fp16=False,
        seed=42,
    )
    ckpt_path = tmp_path / "temporal_stats_mlp_best.pt"
    result = train_temporal_stats_mlp(
        dataset_payload=payload,
        config=cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )

    assert ckpt_path.is_file()
    assert result["model_name"] == "temporal_stats_mlp"
    assert result["best_epoch"] >= 1
    assert result["test_metrics"] is not None
    assert result["test_metrics"]["accuracy"] >= 0.5

    re_eval = evaluate_checkpoint_on_split(ckpt_path, payload, split="test", device="cpu")
    assert re_eval["accuracy"] == result["test_metrics"]["accuracy"]

    report_path = save_training_report(result, tmp_path / "mlp_metrics.json")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert "model" not in data
    assert data["best_epoch"] == result["best_epoch"]


def test_train_bigru_classifier_end_to_end(tmp_path: Path) -> None:
    payload = _make_synthetic_dataset()
    cfg = BiGRUTrainConfig(
        hidden_size=32,
        num_layers=1,
        batch_size=16,
        epochs=6,
        warmup_epochs=1,
        use_amp_fp16=False,
        seed=42,
    )
    ckpt_path = tmp_path / "bigru_best.pt"
    result = train_bigru_classifier(
        dataset_payload=payload,
        config=cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )

    assert ckpt_path.is_file()
    assert result["model_name"] == "bigru"
    assert result["best_epoch"] >= 1
    assert result["test_metrics"] is not None
    assert result["test_metrics"]["accuracy"] >= 0.5

    re_eval = evaluate_checkpoint_on_split(ckpt_path, payload, split="test", device="cpu")
    assert re_eval["accuracy"] == result["test_metrics"]["accuracy"]
