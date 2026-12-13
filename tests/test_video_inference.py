from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from src.architectures import PoseTransformerEncoder
from src.pose_extractor import (
    CLASS_NAMES,
    DEFAULT_SEQ_LEN,
    JOINT_ANGLE_SPECS,
    NUM_CLASSES,
    NUM_FEATURES,
    NUM_KEYPOINTS,
)
from src.video_inference import (
    COLOR_CLEAN_BGR,
    COLOR_ERROR_BGR,
    COLOR_UNCERTAIN_BGR,
    VideoPoseInferencer,
    annotate_frame_realtime,
    count_repetitions,
    select_diagnostic_color,
)


def _angle_col(name: str) -> int:
    offset = NUM_KEYPOINTS * 2 + NUM_KEYPOINTS + NUM_KEYPOINTS * 2  # 85
    names = [spec[0] for spec in JOINT_ANGLE_SPECS]
    return offset + names.index(name)


def test_select_diagnostic_color_and_realtime_annotation() -> None:
    assert select_diagnostic_color("squat_correto", 0.90) == COLOR_CLEAN_BGR
    assert select_diagnostic_color("squat_erro", 0.90) == COLOR_ERROR_BGR
    assert select_diagnostic_color("squat_correto", 0.20) == COLOR_UNCERTAIN_BGR

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    kp = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    kp[:, 0] = 80.0
    kp[:, 1] = 60.0
    kp[:, 2] = 0.9

    annotated = annotate_frame_realtime(
        frame_bgr=frame,
        keypoints=kp,
        class_name="squat_correto",
        confidence=0.92,
        clean_reps=2,
        cheat_reps=0,
        skeleton_only=True,
    )
    assert annotated.shape == frame.shape
    assert annotated.dtype == np.uint8


def test_count_repetitions_clean_and_cheat() -> None:
    # 2 ciclos de agachamento: estendido (0.95) -> flexionado (0.45) -> estendido (0.95)
    t_len = 80
    features = np.zeros((t_len, NUM_FEATURES), dtype=np.float32)
    angle_curve = np.full(t_len, 0.95, dtype=np.float32)
    angle_curve[15:30] = 0.45  # Rep 1 (limpa)
    angle_curve[45:60] = 0.45  # Rep 2 (com roubo)

    features[:, _angle_col("angle_left_knee")] = angle_curve
    features[:, _angle_col("angle_right_knee")] = angle_curve

    frame_probs = np.zeros((t_len, NUM_CLASSES), dtype=np.float32)
    frame_probs[:40, CLASS_NAMES.index("squat_correto")] = 0.95
    frame_probs[40:, CLASS_NAMES.index("squat_erro")] = 0.95

    reps = count_repetitions(features, frame_probs, exercise="squat", min_rep_frames=6)
    assert len(reps) == 2
    assert reps[0].is_clean is True
    assert reps[0].predicted_class == "squat_correto"
    assert reps[1].is_clean is False
    assert reps[1].predicted_class == "squat_erro"


class _SyntheticPoseBackend:
    def extract_frame_keypoints(self, frame_bgr: np.ndarray) -> np.ndarray:
        kp = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        kp[:, 0] = 80.0
        kp[:, 1] = np.linspace(20.0, 110.0, NUM_KEYPOINTS)
        kp[:, 2] = 0.95
        return kp


def test_video_pose_inferencer_end_to_end(tmp_path: Path) -> None:
    video_in = tmp_path / "input.mp4"
    video_out = tmp_path / "output.mp4"

    writer = cv2.VideoWriter(str(video_in), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
    frame = np.full((120, 160, 3), 40, dtype=np.uint8)
    for _ in range(40):
        writer.write(frame)
    writer.release()

    model = PoseTransformerEncoder(
        num_features=NUM_FEATURES,
        num_classes=NUM_CLASSES,
        seq_len=DEFAULT_SEQ_LEN,
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
    )
    inferencer = VideoPoseInferencer(
        model=model,
        pose_backend=_SyntheticPoseBackend(),
        seq_len=DEFAULT_SEQ_LEN,
        stride=8,
        device="cpu",
    )
    result = inferencer.run(
        video_path=video_in,
        output_path=video_out,
        render=True,
        skeleton_only=True,
    )
    payload = result.to_dict()
    assert payload["predicted_class"] in CLASS_NAMES
    assert payload["num_frames"] == 40
    assert payload["num_windows"] >= 1
    assert video_out.is_file()
    assert video_out.stat().st_size > 0
