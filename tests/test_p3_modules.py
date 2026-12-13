"""Testes automatizados dos módulos de P3 (`src/augmentation.py` e `src/evaluation.py`)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.architectures import PoseTransformerEncoder  # noqa: E402
from src.augmentation import (  # noqa: E402
    ANGLES_SLICE,
    CONF_SLICE,
    HIP_LINE_SAG_IDX,
    apply_anatomical_horizontal_flip,
    apply_gaussian_jitter,
    apply_temporal_warp,
    build_default_augmenter,
)
from src.evaluation import (  # noqa: E402
    compare_models_on_test,
    extract_failure_cases,
    plot_ablation_comparison,
    plot_confusion_matrix,
    plot_failure_cases,
    plot_model_comparison,
)
from src.pose_extractor import (  # noqa: E402
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    BioPoseWindowDataset,
    group_stratified_split,
)


def _make_synthetic_dataset(groups_per_class: int = 4, windows_per_group: int = 2) -> dict:
    rng = torch.Generator().manual_seed(42)
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    gids: list[str] = []

    for c in range(NUM_CLASSES):
        for g in range(groups_per_class):
            gid = f"subj_c{c}_g{g}"
            base = torch.randn(windows_per_group, DEFAULT_SEQ_LEN, NUM_FEATURES, generator=rng) * 0.2
            base[:, :, CONF_SLICE] = 0.85
            base[:, :, ANGLES_SLICE] = 0.5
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
    }


def test_horizontal_flip_is_involutive_and_inverts_hip_sag() -> None:
    torch.manual_seed(0)
    sample = torch.randn(DEFAULT_SEQ_LEN, NUM_FEATURES)
    flipped = apply_anatomical_horizontal_flip(sample)
    restored = apply_anatomical_horizontal_flip(flipped)

    assert torch.allclose(flipped[:, HIP_LINE_SAG_IDX], -sample[:, HIP_LINE_SAG_IDX], atol=1e-6)
    assert torch.allclose(restored, sample, atol=1e-6)


def test_gaussian_jitter_preserves_conf_and_angle_bounds() -> None:
    torch.manual_seed(1)
    sample = torch.zeros(DEFAULT_SEQ_LEN, NUM_FEATURES)
    sample[:, CONF_SLICE] = 0.9
    sample[:, ANGLES_SLICE] = 0.99

    noisy = apply_gaussian_jitter(sample, coord_std=0.02, angle_std=0.05)
    assert noisy.shape == sample.shape
    assert torch.allclose(noisy[:, CONF_SLICE], sample[:, CONF_SLICE])
    assert float(noisy[:, ANGLES_SLICE].min()) >= 0.0
    assert float(noisy[:, ANGLES_SLICE].max()) <= 1.0
    assert not torch.isnan(noisy).any()


def test_temporal_warp_and_augmenter_on_dataset_and_batch() -> None:
    torch.manual_seed(2)
    payload = _make_synthetic_dataset()
    augmenter = build_default_augmenter()

    # Testa integração com BioPoseWindowDataset (amostra 2D [T, F])
    ds = BioPoseWindowDataset(
        payload["X"],
        payload["y"],
        indices=payload["splits"]["train"],
        transform=augmenter,
    )
    sample_x, _ = ds[0]
    assert sample_x.shape == (DEFAULT_SEQ_LEN, NUM_FEATURES)
    assert not torch.isnan(sample_x).any()

    # Testa warp e augmenter em lote 3D [B, T, F]
    batch = payload["X"][:8]
    warped = apply_temporal_warp(batch, max_warp=0.15)
    aug_batch = augmenter(batch)
    assert warped.shape == batch.shape
    assert aug_batch.shape == batch.shape
    assert not torch.isnan(aug_batch).any()


def test_evaluation_comparison_failures_and_plots(tmp_path: Path) -> None:
    torch.manual_seed(3)
    payload = _make_synthetic_dataset()

    m_small = PoseTransformerEncoder(d_model=32, nhead=4, num_layers=1, dim_feedforward=64)
    m_base = PoseTransformerEncoder(d_model=64, nhead=4, num_layers=2, dim_feedforward=128)

    rows, details = compare_models_on_test(
        {"Modelo Pequeno": m_small, "Modelo Base": m_base},
        payload,
        split="test",
        device="cpu",
    )
    assert len(rows) == 2
    assert rows[0]["macro_f1"] >= rows[1]["macro_f1"]

    top_name = rows[0]["modelo"]
    cases = extract_failure_cases(details[top_name], payload, split="test", top_k=4)
    assert all(c.real_idx != c.pred_idx for c in cases)

    # Valida geração e salvamento de todos os gráficos do módulo
    p_comp = tmp_path / "comp.png"
    p_cm = tmp_path / "cm.png"
    p_abl = tmp_path / "ablation.png"
    p_fail = tmp_path / "failures.png"

    figs = [
        plot_model_comparison(rows, save_path=p_comp),
        plot_confusion_matrix(details[top_name]["confusion_matrix"], save_path=p_cm),
        plot_ablation_comparison(details["Modelo Pequeno"], details["Modelo Base"], save_path=p_abl),
        plot_failure_cases(cases, max_cases=4, save_path=p_fail),
    ]
    for fig in figs:
        plt.close(fig)

    for path in (p_comp, p_cm, p_abl, p_fail):
        assert path.is_file() and path.stat().st_size > 0
