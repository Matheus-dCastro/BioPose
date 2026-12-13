from __future__ import annotations

import json
from pathlib import Path

import torch
from src.architectures import (
    BasePoseClassifier,
    PoseTransformerEncoder,
    build_model,
    load_trained_checkpoint,
    register_architecture,
    save_model_checkpoint,
)
from src.config import load_settings
from src.pose_extractor import (
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    group_stratified_split,
)
from src.train_transformer import (
    TransformerTrainConfig,
    evaluate_checkpoint_on_split,
    save_training_report,
    train_pose_transformer,
)


def _make_synthetic_dataset(groups_per_class: int = 5, windows_per_group: int = 2) -> dict:
    rng = torch.Generator().manual_seed(42)
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    gids: list[str] = []

    for c in range(NUM_CLASSES):
        for g in range(groups_per_class):
            gid = f"subj_c{c}_g{g}"
            # Sinal sintético separável por classe para validar convergência do treino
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


def test_settings_load_defaults() -> None:
    settings = load_settings()
    assert settings.seq_len == DEFAULT_SEQ_LEN
    assert settings.pose_backend in ("yolo", "mediapipe")


def test_pose_transformer_contract_attention_and_checkpoint(tmp_path: Path) -> None:
    model = PoseTransformerEncoder(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        seq_len=DEFAULT_SEQ_LEN,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        max_seq_len=32,
    )
    model.eval()
    x = torch.randn(3, DEFAULT_SEQ_LEN, NUM_FEATURES)
    x[1, -4:, :] = 0.0  # Testa detecção automática de padding sem NaN

    logits = model(x)
    assert logits.shape == (3, NUM_CLASSES)
    assert torch.isfinite(logits).all()

    probs = model.predict_proba(x)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)

    logits_attn, attn_maps = model.forward_with_attention(x)
    assert torch.allclose(logits, logits_attn, atol=1e-5)
    assert len(attn_maps) == 2
    assert attn_maps[0].shape == (3, 4, DEFAULT_SEQ_LEN, DEFAULT_SEQ_LEN)

    # Testa interpolação de pos_embedding quando T > max_seq_len
    x_long = torch.randn(2, 48, NUM_FEATURES)
    assert model(x_long).shape == (2, NUM_CLASSES)

    ckpt_path = save_model_checkpoint(model, tmp_path / "transformer.pt")
    loaded, ckpt = load_trained_checkpoint(ckpt_path, device="cpu")
    assert ckpt["model_name"] == "pose_transformer"
    assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_register_custom_architecture() -> None:
    class _StubModel(BasePoseClassifier):
        model_family = "stub_test_model"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.fc = torch.nn.Linear(self.num_features, self.num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.validate_input_shape(x)
            return self.fc(x.mean(dim=1))

    register_architecture("stub_test_model", _StubModel)
    inst = build_model("stub_test_model")
    out = inst(torch.randn(2, DEFAULT_SEQ_LEN, NUM_FEATURES))
    assert out.shape == (2, NUM_CLASSES)


def test_train_pose_transformer_end_to_end_and_report(tmp_path: Path) -> None:
    payload = _make_synthetic_dataset()
    cfg = TransformerTrainConfig(
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        batch_size=16,
        epochs=6,
        warmup_epochs=1,
        use_amp_fp16=False,
        seed=42,
    )
    ckpt_path = tmp_path / "pose_transformer_best.pt"
    result = train_pose_transformer(
        dataset_payload=payload,
        config=cfg,
        checkpoint_path=ckpt_path,
        device="cpu",
    )

    assert ckpt_path.is_file()
    assert result["best_epoch"] >= 1
    assert result["val_metrics"]["accuracy"] >= 0.0
    assert result["test_metrics"] is not None
    assert result["test_metrics"]["accuracy"] >= 0.5

    re_eval = evaluate_checkpoint_on_split(ckpt_path, payload, split="test", device="cpu")
    assert re_eval["accuracy"] == result["test_metrics"]["accuracy"]

    report_path = save_training_report(result, tmp_path / "metrics.json")
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert "model" not in report_data
    assert report_data["best_epoch"] == result["best_epoch"]
