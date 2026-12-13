from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from src.pose_extractor import (
    CLASS_NAMES,
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    NUM_KEYPOINTS,
    BioPoseWindowDataset,
    anonymize_subject_id,
    build_dataset_from_directory,
    flip_pose_window_anatomically,
    group_stratified_split,
    infer_subject_key_from_path,
    interpolate_low_confidence_keypoints,
    load_processed_dataset,
    normalize_and_engineer_features,
    resample_sequence,
    save_processed_dataset,
    slice_temporal_windows,
    validate_dataset_payload,
)


def _make_synthetic_keypoints(num_frames: int = 40, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    kp = np.zeros((num_frames, NUM_KEYPOINTS, 3), dtype=np.float32)
    kp[:, :, :2] = rng.uniform(120.0, 380.0, size=(num_frames, NUM_KEYPOINTS, 2))
    kp[:, :, 2] = 0.92
    # Define tronco estável (quadris em y=300, ombros em y=180)
    kp[:, 11, :2] = [200.0, 300.0]
    kp[:, 12, :2] = [240.0, 300.0]
    kp[:, 5, :2] = [195.0, 180.0]
    kp[:, 6, :2] = [245.0, 180.0]
    kp[:, 15, :2] = [200.0, 440.0]
    kp[:, 16, :2] = [240.0, 440.0]
    return kp


def test_normalize_features_translation_and_scale_invariance() -> None:
    kp = _make_synthetic_keypoints(num_frames=24, seed=7)
    transformed = kp.copy()
    transformed[:, :, 0] = transformed[:, :, 0] * 2.25 + 180.0
    transformed[:, :, 1] = transformed[:, :, 1] * 2.25 - 65.0

    f_orig = normalize_and_engineer_features(kp)
    f_trans = normalize_and_engineer_features(transformed)

    assert f_orig.shape == (24, NUM_FEATURES)
    assert np.all(np.isfinite(f_orig))
    assert np.max(np.abs(f_orig - f_trans)) < 1e-4


def test_interpolate_low_confidence_keypoints() -> None:
    kp = _make_synthetic_keypoints(num_frames=5)
    kp[:, 13, 0] = [100.0, 0.0, 0.0, 0.0, 140.0]
    kp[:, 13, 2] = [0.9, 0.05, 0.05, 0.05, 0.9]

    cleaned = interpolate_low_confidence_keypoints(kp, min_conf=0.25)
    assert np.allclose(cleaned[:, 13, 0], [100.0, 110.0, 120.0, 130.0, 140.0], atol=1e-4)


def test_flip_pose_window_is_involution() -> None:
    x = torch.randn(4, DEFAULT_SEQ_LEN, NUM_FEATURES)
    flipped_twice = flip_pose_window_anatomically(flip_pose_window_anatomically(x))
    assert torch.allclose(x, flipped_twice, atol=1e-6)


def test_privacy_anonymization_and_subject_key_inference() -> None:
    anon1 = anonymize_subject_id("squat_correto::aluno01")
    anon2 = anonymize_subject_id("  SQUAT_CORRETO::ALUNO01  ")
    assert anon1 == anon2
    assert anon1.startswith("subj_")
    assert "aluno01" not in anon1

    assert infer_subject_key_from_path(Path("aluno01_rep3.mp4")) == "aluno01"
    assert infer_subject_key_from_path(Path("subj02-take1.avi")) == "subj02"
    assert infer_subject_key_from_path(Path("video_isolado.mp4")) == "video_isolado"


def test_resample_and_slice_windows() -> None:
    feats = np.random.randn(50, NUM_FEATURES).astype(np.float32)
    resampled = resample_sequence(feats, target_len=DEFAULT_SEQ_LEN)
    assert resampled.shape == (DEFAULT_SEQ_LEN, NUM_FEATURES)

    windows = slice_temporal_windows(feats, seq_len=DEFAULT_SEQ_LEN, stride=16)
    assert windows.ndim == 3
    assert windows.shape[1:] == (DEFAULT_SEQ_LEN, NUM_FEATURES)
    assert windows.shape[0] >= 2

    short_feats = np.random.randn(14, NUM_FEATURES).astype(np.float32)
    short_win = slice_temporal_windows(short_feats, seq_len=DEFAULT_SEQ_LEN, min_frames=10)
    assert short_win.shape == (1, DEFAULT_SEQ_LEN, NUM_FEATURES)


def test_group_stratified_split_zero_leakage_and_validation() -> None:
    y: list[int] = []
    groups: list[str] = []
    for cls_idx in range(NUM_CLASSES):
        for g_idx in range(6):
            gid = f"subj_c{cls_idx}_g{g_idx}"
            y.extend([cls_idx] * 3)
            groups.extend([gid] * 3)

    splits = group_stratified_split(y=y, subject_or_video_ids=groups, seed=42)
    train_g = {groups[i] for i in splits.train_idx}
    val_g = {groups[i] for i in splits.val_idx}
    test_g = {groups[i] for i in splits.test_idx}

    assert train_g.isdisjoint(val_g)
    assert train_g.isdisjoint(test_g)
    assert val_g.isdisjoint(test_g)

    payload = {
        "X": torch.randn(len(y), DEFAULT_SEQ_LEN, NUM_FEATURES),
        "y": torch.tensor(y, dtype=torch.long),
        "subject_or_video_id": groups,
        "splits": {"train": splits.train_idx, "val": splits.val_idx, "test": splits.test_idx},
        "config": {"privacy_raw_frames_persisted": False},
    }
    report = validate_dataset_payload(payload, raise_on_error=True)
    assert report["is_valid"] is True
    assert report["has_leakage"] is False
    assert report["total_windows"] == len(y)

    # Força data leakage proposital e verifica detecção
    leaked_payload = {
        **payload,
        "splits": {
            "train": splits.train_idx,
            "val": splits.val_idx + [splits.train_idx[0]],
            "test": splits.test_idx,
        },
    }
    with pytest.raises(ValueError, match="Vazamento"):
        validate_dataset_payload(leaked_payload, raise_on_error=True)


class _DummyPoseBackend:
    def __init__(self) -> None:
        self._base = _make_synthetic_keypoints(num_frames=1)[0]

    def extract_frame_keypoints(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self._base.copy()


def _write_dummy_video(path: Path, num_frames: int = 36) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()


def test_build_save_load_dataset_from_directory(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    for cls_name in CLASS_NAMES[:2]:
        for s_idx in range(3):
            _write_dummy_video(raw_dir / cls_name / f"subj{s_idx}_rep1.mp4", num_frames=36)

    payload = build_dataset_from_directory(
        raw_dir=raw_dir,
        pose_backend=_DummyPoseBackend(),
        seq_len=DEFAULT_SEQ_LEN,
        stride=16,
        seed=42,
    )
    report = validate_dataset_payload(payload, raise_on_error=True)
    assert report["is_valid"] is True
    assert report["total_windows"] > 0
    assert report["privacy_raw_frames_persisted"] is False

    out_pt = save_processed_dataset(payload, tmp_path / "processed" / "biopose_dataset.pt")
    reloaded = load_processed_dataset(out_pt)
    ds = BioPoseWindowDataset(reloaded["X"], reloaded["y"], indices=reloaded["splits"]["train"])
    sample_x, sample_y = ds[0]
    assert sample_x.shape == (DEFAULT_SEQ_LEN, NUM_FEATURES)
    assert sample_y.ndim == 0
