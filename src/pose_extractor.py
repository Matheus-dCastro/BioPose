from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_NAMES: tuple[str, ...] = (
    "squat_correto",
    "squat_erro",
    "curl_correto",
    "curl_erro",
    "pushup_correto",
    "pushup_erro",
)
NUM_CLASSES: int = len(CLASS_NAMES)

IDX_TO_LABEL: dict[int, str] = dict(enumerate(CLASS_NAMES))
LABEL_TO_IDX: dict[str, int] = {
    **{name: idx for idx, name in enumerate(CLASS_NAMES)},
    "press_correto": 4,
    "press_erro": 5,
}

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",  # 0
    "left_eye",  # 1
    "right_eye",  # 2
    "left_ear",  # 3
    "right_ear",  # 4
    "left_shoulder",  # 5
    "right_shoulder",  # 6
    "left_elbow",  # 7
    "right_elbow",  # 8
    "left_wrist",  # 9
    "right_wrist",  # 10
    "left_hip",  # 11
    "right_hip",  # 12
    "left_knee",  # 13
    "right_knee",  # 14
    "left_ankle",  # 15
    "right_ankle",  # 16
)
NUM_KEYPOINTS: int = len(COCO_KEYPOINT_NAMES)

COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

COCO_LEFT_RIGHT_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),  # eyes
    (3, 4),  # ears
    (5, 6),  # shoulders
    (7, 8),  # elbows
    (9, 10),  # wrists
    (11, 12),  # hips
    (13, 14),  # knees
    (15, 16),  # ankles
)

MEDIAPIPE_TO_COCO17_INDICES: tuple[int, ...] = (
    0,  # nose
    2,  # left_eye
    5,  # right_eye
    7,  # left_ear
    8,  # right_ear
    11,  # left_shoulder
    12,  # right_shoulder
    13,  # left_elbow
    14,  # right_elbow
    15,  # left_wrist
    16,  # right_wrist
    23,  # left_hip
    24,  # right_hip
    25,  # left_knee
    26,  # right_knee
    27,  # left_ankle
    28,  # right_ankle
)

JOINT_ANGLE_SPECS: tuple[tuple[str, int, int, int], ...] = (
    ("angle_left_knee", 11, 13, 15),
    ("angle_right_knee", 12, 14, 16),
    ("angle_left_hip", 5, 11, 13),
    ("angle_right_hip", 6, 12, 14),
    ("angle_left_elbow", 5, 7, 9),
    ("angle_right_elbow", 6, 8, 10),
    ("angle_left_shoulder", 11, 5, 7),
    ("angle_right_shoulder", 12, 6, 8),
)

POSTURE_FEATURE_NAMES: tuple[str, ...] = (
    "posture_trunk_lean_norm",
    "posture_hip_line_sag_norm",
    "posture_bilateral_asymmetry",
)


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for kp in COCO_KEYPOINT_NAMES:
        names.extend((f"{kp}_norm_x", f"{kp}_norm_y"))
    for kp in COCO_KEYPOINT_NAMES:
        names.append(f"{kp}_conf")
    for kp in COCO_KEYPOINT_NAMES:
        names.extend((f"{kp}_vel_x", f"{kp}_vel_y"))
    for angle_name, _, _, _ in JOINT_ANGLE_SPECS:
        names.append(angle_name)
    names.extend(POSTURE_FEATURE_NAMES)
    return tuple(names)


def _build_flip_feature_permutation() -> tuple[int, ...]:
    """Gera a permutação das 96 features ao espelhar esquerda e direita."""
    perm = list(range(96))
    for left_kp, right_kp in COCO_LEFT_RIGHT_PAIRS:
        perm[2 * left_kp], perm[2 * right_kp] = perm[2 * right_kp], perm[2 * left_kp]
        perm[2 * left_kp + 1], perm[2 * right_kp + 1] = (
            perm[2 * right_kp + 1],
            perm[2 * left_kp + 1],
        )
        c_offset = 34
        perm[c_offset + left_kp], perm[c_offset + right_kp] = (
            perm[c_offset + right_kp],
            perm[c_offset + left_kp],
        )
        v_offset = 51
        perm[v_offset + 2 * left_kp], perm[v_offset + 2 * right_kp] = (
            perm[v_offset + 2 * right_kp],
            perm[v_offset + 2 * left_kp],
        )
        perm[v_offset + 2 * left_kp + 1], perm[v_offset + 2 * right_kp + 1] = (
            perm[v_offset + 2 * right_kp + 1],
            perm[v_offset + 2 * left_kp + 1],
        )
    a_offset = 85
    for pair_idx in range(4):
        l_idx = a_offset + 2 * pair_idx
        r_idx = l_idx + 1
        perm[l_idx], perm[r_idx] = perm[r_idx], perm[l_idx]
    return tuple(perm)


FEATURE_NAMES: tuple[str, ...] = _build_feature_names()
DEFAULT_SEQ_LEN: int = 32
NUM_FEATURES: int = len(FEATURE_NAMES)  # 96 features por frame
FLIP_FEATURE_INDICES: tuple[int, ...] = _build_flip_feature_permutation()
X_COORD_FEATURE_INDICES: tuple[int, ...] = tuple(2 * k for k in range(NUM_KEYPOINTS)) + tuple(
    51 + 2 * k for k in range(NUM_KEYPOINTS)
)

def anonymize_subject_id(raw_identifier: str, salt: str = "biopose-lgpd-imd1114") -> str:
    """Converte identificadores de vídeo/sujeito em hash irreversível HMAC-SHA256."""
    cleaned = raw_identifier.strip().lower()
    if not cleaned:
        raise ValueError("Identificador bruto para anonimização não pode ser vazio.")
    digest = hmac.new(
        salt.encode("utf-8"),
        cleaned.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]
    return f"subj_{digest}"


def infer_subject_key_from_path(video_path: Path) -> str:
    """Extrai o prefixo de sujeito/sessão do nome do arquivo para evitar vazamento entre clipes.

     Convenção suportada:
    - `aluno01_rep1.mp4` ou `subj02-take3.mp4` -> agrupa por `aluno01` / `subj02`
    - Se não houver sufixo de take/rep/clip, agrupa pelo stem inteiro do vídeo (`video_path.stem`).
    """
    stem = video_path.stem.strip().lower()
    match = re.match(r"^([a-z0-9]+(?:_[a-z0-9]+)?)[_-](?:rep|take|clip|seg|win)\d*.*$", stem)
    if match:
        return match.group(1)
    return stem


class PoseFrameBackend(Protocol):
    """Protocolo para extratores de pose que operam estritamente em memória RAM."""

    def extract_frame_keypoints(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Recebe um frame BGR `uint8` e retorna array `(17, 3)` `float32` `(x, y, conf)`."""


class YoloPoseBackend:
    """Extrator `YOLO-pose` (17 keypoints COCO) com pessoa principal e inferência em lote."""

    def __init__(
        self,
        weights_path: str = "yolo11n-pose.pt",
        device: str | None = None,
        conf_threshold: float = 0.25,
        imgsz: int = 480,
    ) -> None:
        self.weights_path = weights_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self._model: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        return self._model

    @staticmethod
    def _parse_single_result(result: Any) -> np.ndarray:
        if result is None or result.keypoints is None or len(result.keypoints) == 0:
            return np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)

        kps_obj = result.keypoints
        xy = kps_obj.xy.detach().cpu().numpy()  # (num_persons, 17, 2)
        if xy.shape[0] == 0 or xy.shape[1] != NUM_KEYPOINTS:
            return np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)

        if kps_obj.conf is not None:
            conf = kps_obj.conf.detach().cpu().numpy()  # (num_persons, 17)
        else:
            conf = np.ones((xy.shape[0], NUM_KEYPOINTS), dtype=np.float32)

        person_idx = 0
        if (
            xy.shape[0] > 1
            and result.boxes is not None
            and len(result.boxes) == xy.shape[0]
        ):
            boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
            areas = np.maximum(boxes_xyxy[:, 2] - boxes_xyxy[:, 0], 1.0) * np.maximum(
                boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
                1.0,
            )
            scores = areas * np.mean(conf, axis=1)
            person_idx = int(np.argmax(scores))

        return np.concatenate(
            [xy[person_idx], conf[person_idx, :, None]],
            axis=-1,
        ).astype(np.float32)

    def extract_frame_keypoints(self, frame_bgr: np.ndarray) -> np.ndarray:
        model = self._ensure_loaded()
        results = model.predict(
            source=frame_bgr,
            device=self.device,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
            save=False,
        )
        if not results:
            return np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        return self._parse_single_result(results[0])

    def extract_batch_keypoints(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
        """Processa um lote de frames em uma única chamada GPU/CPU (10-20x mais rápido na GPU)."""
        if not frames_bgr:
            return []
        model = self._ensure_loaded()
        results = model.predict(
            source=frames_bgr,
            device=self.device,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
            save=False,
        )
        return [self._parse_single_result(r) for r in results]


class MediaPipePoseBackend:
    """Extrator alternativo via `MediaPipe Pose` convertido para o contrato COCO-17."""

    def __init__(self, min_detection_confidence: float = 0.5) -> None:
        self.min_detection_confidence = min_detection_confidence
        self._pose: Any | None = None

    def _ensure_loaded(self) -> Any:
        if self._pose is None:
            import mediapipe as mp

            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=0.5,
            )
        return self._pose

    def extract_frame_keypoints(self, frame_bgr: np.ndarray) -> np.ndarray:
        pose = self._ensure_loaded()
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = pose.process(frame_rgb)
        del frame_rgb
        if result.pose_landmarks is None:
            return np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)

        landmarks = result.pose_landmarks.landmark
        coco_kp = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
        for coco_idx, mp_idx in enumerate(MEDIAPIPE_TO_COCO17_INDICES):
            lm = landmarks[mp_idx]
            coco_kp[coco_idx, 0] = float(lm.x * w)
            coco_kp[coco_idx, 1] = float(lm.y * h)
            coco_kp[coco_idx, 2] = float(getattr(lm, "visibility", 1.0))
        return coco_kp


def create_pose_backend(
    backend: Literal["yolo", "mediapipe"] = "yolo",
    yolo_weights: str = "yolo11n-pose.pt",
    device: str | None = None,
) -> PoseFrameBackend:
    """Fábrica unificada do extrator de pose."""
    if backend == "yolo":
        return YoloPoseBackend(weights_path=yolo_weights, device=device)
    if backend == "mediapipe":
        return MediaPipePoseBackend()
    raise ValueError(f"Backend de pose não suportado: {backend!r}")


def interpolate_low_confidence_keypoints(
    raw_keypoints: np.ndarray,
    min_conf: float = 0.25,
) -> np.ndarray:
    """Interpola temporalmente coordenadas `(x, y)` em frames com oclusão (`conf < min_conf`)."""
    if raw_keypoints.ndim != 3 or raw_keypoints.shape[1:] != (NUM_KEYPOINTS, 3):
        raise ValueError(
            f"Esperado array (L, {NUM_KEYPOINTS}, 3), recebido {raw_keypoints.shape}."
        )

    cleaned = raw_keypoints.astype(np.float32, copy=True)
    num_frames = cleaned.shape[0]
    if num_frames <= 1:
        return cleaned

    t_idx = np.arange(num_frames, dtype=np.float32)
    for k in range(NUM_KEYPOINTS):
        valid = (cleaned[:, k, 2] >= min_conf) & (
            (np.abs(cleaned[:, k, 0]) + np.abs(cleaned[:, k, 1])) > 1e-3
        )
        valid_count = int(np.sum(valid))
        if 0 < valid_count < num_frames:
            for coord in (0, 1):
                cleaned[:, k, coord] = np.interp(
                    t_idx,
                    t_idx[valid],
                    cleaned[valid, k, coord],
                )
    return cleaned


def compute_joint_angle_normalized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Calcula o ângulo ABC via `arccos` normalizado em `[0, 1]` (`theta / pi`).

    Aceita arrays vetorizados `[L, 2]` para `a`, `b`, `c` e retorna `[L]`.
    """
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=-1)
    norm_bc = np.linalg.norm(bc, axis=-1)
    denom = np.maximum(norm_ba * norm_bc, eps)
    cos_angle = np.sum(ba * bc, axis=-1) / denom
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return (np.arccos(cos_angle) / np.pi).astype(np.float32)


def normalize_and_engineer_features(
    raw_keypoints: np.ndarray,
    min_conf: float = 0.25,
    coord_clip: float = 5.0,
) -> np.ndarray:
    
    kp = interpolate_low_confidence_keypoints(raw_keypoints, min_conf=min_conf)
    num_frames = kp.shape[0]
    if num_frames == 0:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32)

    xy = kp[:, :, :2]  # (L, 17, 2)
    conf = np.clip(kp[:, :, 2], 0.0, 1.0)  # (L, 17)

    hip_center = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    shoulder_center = 0.5 * (xy[:, 5, :] + xy[:, 6, :])

    centered_xy = xy - hip_center[:, None, :]
    torso_vec = shoulder_center - hip_center
    torso_len = np.linalg.norm(torso_vec, axis=-1)

    valid_torso = torso_len[torso_len > 1e-2]
    fallback_scale = float(np.median(valid_torso)) if valid_torso.size > 0 else 1.0
    fallback_scale = max(fallback_scale, 1e-2)
    safe_scale = np.where(torso_len > 1e-2, torso_len, fallback_scale).astype(np.float32)

    norm_xy = np.clip(
        centered_xy / safe_scale[:, None, None],
        -coord_clip,
        coord_clip,
    ).astype(np.float32)

    vel_xy = np.zeros_like(norm_xy)
    if num_frames > 1:
        vel_xy[1:] = norm_xy[1:] - norm_xy[:-1]

    angles_list: list[np.ndarray] = []
    for _, idx_a, idx_b, idx_c in JOINT_ANGLE_SPECS:
        ang = compute_joint_angle_normalized(
            norm_xy[:, idx_a, :],
            norm_xy[:, idx_b, :],
            norm_xy[:, idx_c, :],
        )
        angles_list.append(ang)
    angles_mat = np.stack(angles_list, axis=-1)

    vertical_up = np.broadcast_to(
        np.array([0.0, -1.0], dtype=np.float32),
        (num_frames, 2),
    )
    norm_shoulder_mid = 0.5 * (norm_xy[:, 5, :] + norm_xy[:, 6, :])
    norm_hip_mid = np.zeros((num_frames, 2), dtype=np.float32)
    trunk_lean_norm = compute_joint_angle_normalized(
        norm_shoulder_mid,
        norm_hip_mid,
        vertical_up,
    )

    norm_ankle_mid = 0.5 * (norm_xy[:, 15, :] + norm_xy[:, 16, :])
    body_axis = norm_ankle_mid - norm_shoulder_mid
    body_axis_len = np.maximum(np.linalg.norm(body_axis, axis=-1), 1e-4)
    cross_2d = (
        norm_shoulder_mid[:, 0] * norm_ankle_mid[:, 1]
        - norm_shoulder_mid[:, 1] * norm_ankle_mid[:, 0]
    )
    hip_line_sag_norm = np.clip(cross_2d / body_axis_len, -2.0, 2.0).astype(np.float32)

    left_angles = angles_mat[:, 0::2]
    right_angles = angles_mat[:, 1::2]
    bilateral_asymmetry = np.mean(np.abs(left_angles - right_angles), axis=-1).astype(np.float32)

    posture_mat = np.stack(
        [trunk_lean_norm, hip_line_sag_norm, bilateral_asymmetry],
        axis=-1,
    )  # (L, 3)

    features = np.concatenate(
        [
            norm_xy.reshape(num_frames, NUM_KEYPOINTS * 2),  # 34
            conf.astype(np.float32),  # 17
            vel_xy.reshape(num_frames, NUM_KEYPOINTS * 2),  # 34
            angles_mat,  # 8
            posture_mat,  # 3
        ],
        axis=-1,
    ).astype(np.float32)
    return features


def resample_sequence(sequence: np.ndarray, target_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    """Reamostra sequência temporal `[L, F]` para comprimento fixo `[target_len, F]`."""
    if target_len <= 0:
        raise ValueError("target_len deve ser positivo.")
    if sequence.ndim != 2:
        raise ValueError(f"Esperado array 2D (L, F), recebido {sequence.shape}.")

    src_len, num_feat = sequence.shape
    if src_len == 0:
        return np.zeros((target_len, num_feat), dtype=np.float32)
    if src_len == target_len:
        return sequence.astype(np.float32, copy=True)
    if src_len == 1:
        return np.repeat(sequence.astype(np.float32), target_len, axis=0)

    src_t = np.linspace(0.0, 1.0, num=src_len, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    resampled = np.empty((target_len, num_feat), dtype=np.float32)
    for f_idx in range(num_feat):
        resampled[:, f_idx] = np.interp(dst_t, src_t, sequence[:, f_idx])
    return resampled


def slice_temporal_windows(
    features: np.ndarray,
    seq_len: int = DEFAULT_SEQ_LEN,
    stride: int = 16,
    min_frames: int = 10,
) -> np.ndarray:
    """Corta ou reamostra uma série `[L, F]` em janelas `[W, seq_len, F]`.

    - Se `min_frames <= L < seq_len`, reamostra o clipe curto para `1` janela `[1, seq_len, F]`.
    - Se `L >= seq_len`, gera janelas deslizantes com passo `stride` (incluindo a cauda final se
      sobrar >= metade do `stride`).
    """
    if features.ndim != 2:
        raise ValueError(f"Esperado array (L, F), recebido {features.shape}.")
    num_frames, num_feat = features.shape
    if num_frames < min_frames:
        return np.zeros((0, seq_len, num_feat), dtype=np.float32)
    if num_frames < seq_len:
        return resample_sequence(features, target_len=seq_len)[None, :, :]

    starts = list(range(0, num_frames - seq_len + 1, max(1, stride)))
    last_start = num_frames - seq_len
    if starts[-1] != last_start and (last_start - starts[-1]) >= max(1, stride // 2):
        starts.append(last_start)

    windows = np.stack([features[s : s + seq_len] for s in starts], axis=0).astype(np.float32)
    return windows


def extract_video_keypoints_privately(
    video_path: str | Path,
    pose_backend: PoseFrameBackend,
    sample_every_n_frames: int = 1,
    max_frames: int | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Lê um vídeo, extrai keypoints `(L, 17, 3)` em RAM e descarta cada frame após uso."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {path}")

    keypoints_seq: list[np.ndarray] = []
    frame_batch: list[np.ndarray] = []
    batch_fn = getattr(pose_backend, "extract_batch_keypoints", None)
    use_batch = callable(batch_fn) and batch_size > 1
    frame_idx = 0
    step = max(1, sample_every_n_frames)
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if frame_idx % step == 0:
                if use_batch:
                    frame_batch.append(frame_bgr)
                    if len(frame_batch) >= batch_size:
                        keypoints_seq.extend(batch_fn(frame_batch))
                        frame_batch.clear()
                else:
                    keypoints_seq.append(pose_backend.extract_frame_keypoints(frame_bgr))
            del frame_bgr
            frame_idx += 1
            if max_frames is not None and (len(keypoints_seq) + len(frame_batch)) >= max_frames:
                break
        if frame_batch and use_batch:
            keypoints_seq.extend(batch_fn(frame_batch))
            frame_batch.clear()
    finally:
        frame_batch.clear()
        cap.release()

    if not keypoints_seq:
        return np.zeros((0, NUM_KEYPOINTS, 3), dtype=np.float32)
    return np.stack(keypoints_seq, axis=0).astype(np.float32)


def flip_pose_window_anatomically(window_or_batch: torch.Tensor) -> torch.Tensor:
    """Espelha horizontalmente a janela de pose trocando articulações esquerda/direita."""
    flipped = window_or_batch[..., list(FLIP_FEATURE_INDICES)].clone()
    flipped[..., list(X_COORD_FEATURE_INDICES)] *= -1.0
    # `posture_hip_line_sag_norm` (índice 94) usa produto vetorial 2D: sinal inverte sob reflexão X
    flipped[..., 94] *= -1.0
    return flipped


@dataclass(frozen=True)
class DatasetSplitIndices:
    """Índices disjuntos por grupo (`subject_or_video_id`) para Treino, Validação e Teste."""

    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]


def group_stratified_split(
    y: Sequence[int] | np.ndarray,
    subject_or_video_ids: Sequence[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplitIndices:
    """Divide amostras em Treino/Val/Teste por `subject_or_video_id` inteiro (Zero Data Leakage).

    Cada grupo (`subject_or_video_id`) é alocado integralmente a um único split, priorizando
    cobertura balanceada das classes em `test` e `val` sem jamais misturar janelas do mesmo vídeo.
    """
    labels = np.asarray(y, dtype=np.int64)
    if len(labels) != len(subject_or_video_ids):
        raise ValueError("y e subject_or_video_ids devem ter o mesmo comprimento.")
    if len(labels) == 0:
        return DatasetSplitIndices(train_idx=[], val_idx=[], test_idx=[])

    rng = np.random.default_rng(seed)
    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(subject_or_video_ids):
        group_to_indices.setdefault(gid, []).append(idx)

    class_to_groups: dict[int, list[str]] = {}
    for gid, idxs in group_to_indices.items():
        unique_cls = np.unique(labels[idxs])
        # Sujeitos presentes em múltiplas classes (ex.: correto e erro) vão para um bucket comum
        # para manter a proporção exata train/val/test sem fragmentar por classe majoritária
        bucket = -1 if unique_cls.size > 1 else int(unique_cls[0])
        class_to_groups.setdefault(bucket, []).append(gid)

    train_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()

    for _, groups in sorted(class_to_groups.items()):
        shuffled = list(groups)
        rng.shuffle(shuffled)
        n_g = len(shuffled)
        if n_g == 1:
            train_groups.update(shuffled)
            continue
        if n_g == 2:
            train_groups.add(shuffled[0])
            test_groups.add(shuffled[1])
            continue

        n_test = max(1, int(round(n_g * test_ratio)))
        n_val = max(1, int(round(n_g * val_ratio)))
        while n_test + n_val >= n_g:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        test_groups.update(shuffled[:n_test])
        val_groups.update(shuffled[n_test : n_test + n_val])
        train_groups.update(shuffled[n_test + n_val :])

    train_idx = sorted(i for g in train_groups for i in group_to_indices[g])
    val_idx = sorted(i for g in val_groups for i in group_to_indices[g])
    test_idx = sorted(i for g in test_groups for i in group_to_indices[g])
    return DatasetSplitIndices(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def build_dataset_from_directory(
    raw_dir: str | Path,
    pose_backend: PoseFrameBackend,
    seq_len: int = DEFAULT_SEQ_LEN,
    stride: int = 16,
    min_conf: float = 0.25,
    anonymize_salt: str = "biopose-lgpd-imd1114",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    sample_every_n_frames: int = 1,
    video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm"),
    progress_callback: Callable[[int, int, Path], None] | None = None,
) -> dict[str, Any]:
    """Processa `data/raw/<classe>/*` em `biopose_dataset.pt` sem persistir nenhuma imagem.

    Retorna o dicionário canônico do contrato de `DIVISAO_TAREFAS_1.md`:
    - `X`: `torch.FloatTensor [N, T, F]`
    - `y`: `torch.LongTensor [N]`
    - `subject_or_video_id`: `list[str]` (anonimizado via HMAC-SHA256)
    - `splits`: `{"train": list[int], "val": list[int], "test": list[int]}`
    - `class_names`, `feature_names`, `flip_feature_indices`, `config`
    """
    root = Path(raw_dir)
    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []
    all_group_ids: list[str] = []

    video_jobs: list[tuple[int, Path]] = []
    for folder_name, class_idx in sorted(LABEL_TO_IDX.items(), key=lambda kv: kv[0]):
        class_dir = root / folder_name
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in video_extensions:
                video_jobs.append((class_idx, p))

    total_videos = len(video_jobs)
    for done_idx, (class_idx, video_path) in enumerate(video_jobs, start=1):
        raw_kp = extract_video_keypoints_privately(
            video_path,
            pose_backend=pose_backend,
            sample_every_n_frames=sample_every_n_frames,
        )
        if progress_callback is not None:
            progress_callback(done_idx, total_videos, video_path)
        if raw_kp.shape[0] == 0:
            continue
        feats = normalize_and_engineer_features(raw_kp, min_conf=min_conf)
        windows = slice_temporal_windows(feats, seq_len=seq_len, stride=stride)
        if windows.shape[0] == 0:
            continue

        # Agrupa por sujeito inteiro (em todas as classes) para impedir que a mesma pessoa
        # apareça com rótulo "correto" no treino e "erro" no teste (subject confounding)
        subject_key = infer_subject_key_from_path(video_path)
        anon_id = anonymize_subject_id(subject_key, salt=anonymize_salt)
        all_windows.append(windows)
        all_labels.extend([class_idx] * windows.shape[0])
        all_group_ids.extend([anon_id] * windows.shape[0])

    if all_windows:
        x_np = np.concatenate(all_windows, axis=0).astype(np.float32)
        y_np = np.asarray(all_labels, dtype=np.int64)
    else:
        x_np = np.zeros((0, seq_len, NUM_FEATURES), dtype=np.float32)
        y_np = np.zeros((0,), dtype=np.int64)

    splits = group_stratified_split(
        y=y_np,
        subject_or_video_ids=all_group_ids,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    return {
        "X": torch.from_numpy(x_np),
        "y": torch.from_numpy(y_np),
        "subject_or_video_id": all_group_ids,
        "splits": {
            "train": splits.train_idx,
            "val": splits.val_idx,
            "test": splits.test_idx,
        },
        "class_names": list(CLASS_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "flip_feature_indices": list(FLIP_FEATURE_INDICES),
        "x_coord_feature_indices": list(X_COORD_FEATURE_INDICES),
        "config": {
            "seq_len": seq_len,
            "num_features": NUM_FEATURES,
            "num_classes": NUM_CLASSES,
            "stride": stride,
            "sample_every_n_frames": sample_every_n_frames,
            "min_conf": min_conf,
            "seed": seed,
            "privacy_raw_frames_persisted": False,
        },
    }


def save_processed_dataset(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Salva o dataset processado `.pt` criando diretórios pais automaticamente."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst)
    return dst


def load_processed_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Carrega `biopose_dataset.pt` validando o contrato `[N, T, F]` e `y [N]`."""
    src = Path(dataset_path)
    if not src.is_file():
        raise FileNotFoundError(f"Dataset processado não encontrado em: {src}")
    payload: dict[str, Any] = torch.load(src, map_location="cpu", weights_only=False)
    if "X" not in payload or "y" not in payload:
        raise ValueError("Arquivo .pt inválido: chaves obrigatórias 'X' e 'y' ausentes.")
    return payload


class BioPoseWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset PyTorch compatível com os modelos de classificação temporal."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        indices: Sequence[int] | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if x.ndim != 3:
            raise ValueError(f"Esperado tensor X 3D [N, T, F], recebido {tuple(x.shape)}.")
        if y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError("Incompatibilidade entre X [N, T, F] e y [N].")

        if indices is not None:
            idx_tensor = torch.as_tensor(list(indices), dtype=torch.long)
            self.x = x[idx_tensor].float()
            self.y = y[idx_tensor].long()
        else:
            self.x = x.float()
            self.y = y.long()
        self.transform = transform

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_x = self.x[idx]
        if self.transform is not None:
            sample_x = self.transform(sample_x)
        return sample_x, self.y[idx]


def validate_dataset_payload(
    payload: dict[str, Any],
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Valida integridade, shapes e ausência de *data leakage* do `biopose_dataset.pt`."""
    errors: list[str] = []

    for required_key in ("X", "y", "subject_or_video_id", "splits"):
        if required_key not in payload:
            errors.append(f"Chave obrigatória ausente no dataset: {required_key!r}.")

    if errors:
        report = {"is_valid": False, "errors": errors}
        if raise_on_error:
            raise ValueError("; ".join(errors))
        return report

    x = payload["X"]
    y = payload["y"]
    group_ids: list[str] = list(payload["subject_or_video_id"])
    splits: dict[str, list[int]] = payload["splits"]

    if not isinstance(x, torch.Tensor) or x.ndim != 3:
        errors.append(f"X deve ser tensor 3D [N, T, F]; recebido {type(x).__name__}.")
    if not isinstance(y, torch.Tensor) or y.ndim != 1:
        errors.append(f"y deve ser tensor 1D [N]; recebido {type(y).__name__}.")

    if not errors:
        n_samples, seq_len, num_features = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if int(y.shape[0]) != n_samples:
            errors.append(f"Incompatibilidade N: X tem {n_samples}, y tem {int(y.shape[0])}.")
        if len(group_ids) != n_samples:
            errors.append(
                f"Incompatibilidade N: X tem {n_samples}, subject_or_video_id tem {len(group_ids)}."
            )
        if num_features != NUM_FEATURES:
            errors.append(
                f"Número de features F inválido: esperado {NUM_FEATURES}, recebido {num_features}."
            )
        if n_samples > 0:
            if not bool(torch.isfinite(x).all()):
                errors.append("Tensor X contém valores NaN ou Inf.")
            y_min, y_max = int(y.min().item()), int(y.max().item())
            if y_min < 0 or y_max >= NUM_CLASSES:
                errors.append(
                    f"Rótulos em y fora do intervalo [0, {NUM_CLASSES - 1}]: [{y_min}, {y_max}]."
                )
    else:
        n_samples, seq_len, num_features = 0, 0, 0

    split_names = ("train", "val", "test")
    split_index_sets: dict[str, set[int]] = {}
    split_group_sets: dict[str, set[str]] = {}

    for name in split_names:
        if name not in splits:
            errors.append(f"Split obrigatório ausente: {name!r}.")
            split_index_sets[name] = set()
            split_group_sets[name] = set()
            continue
        idxs = list(splits[name])
        if len(idxs) != len(set(idxs)):
            errors.append(f"Split {name!r} contém índices duplicados.")
        out_of_range = [i for i in idxs if i < 0 or i >= n_samples]
        if out_of_range:
            errors.append(
                f"Split {name!r} contém {len(out_of_range)} índices fora de [0, {n_samples})."
            )
        idx_set = {i for i in idxs if 0 <= i < n_samples}
        split_index_sets[name] = idx_set
        split_group_sets[name] = {group_ids[i] for i in idx_set if i < len(group_ids)}

    has_leakage = False
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_idx = split_index_sets[a] & split_index_sets[b]
        if overlap_idx:
            has_leakage = True
            errors.append(
                f"Vazamento de índices entre {a!r} e {b!r}: {len(overlap_idx)} sobrepostos."
            )
        overlap_grp = split_group_sets[a] & split_group_sets[b]
        if overlap_grp:
            has_leakage = True
            errors.append(
                f"Vazamento de subject_or_video_id entre {a!r} e {b!r}: {len(overlap_grp)} grupos."
            )

    class_distribution: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    split_class_distribution: dict[str, dict[str, int]] = {
        s: {name: 0 for name in CLASS_NAMES} for s in split_names
    }
    if isinstance(y, torch.Tensor) and y.ndim == 1 and int(y.shape[0]) == n_samples:
        for c_idx, c_name in enumerate(CLASS_NAMES):
            class_distribution[c_name] = int((y == c_idx).sum().item())
        for s_name in split_names:
            idxs = sorted(split_index_sets[s_name])
            if idxs:
                y_sub = y[torch.as_tensor(idxs, dtype=torch.long)]
                for c_idx, c_name in enumerate(CLASS_NAMES):
                    split_class_distribution[s_name][c_name] = int((y_sub == c_idx).sum().item())

    report: dict[str, Any] = {
        "is_valid": len(errors) == 0,
        "has_leakage": has_leakage,
        "total_windows": n_samples,
        "seq_len": seq_len,
        "num_features": num_features,
        "num_unique_groups": len(set(group_ids)),
        "split_counts": {s: len(split_index_sets[s]) for s in split_names},
        "split_unique_groups": {s: len(split_group_sets[s]) for s in split_names},
        "class_distribution": class_distribution,
        "split_class_distribution": split_class_distribution,
        "privacy_raw_frames_persisted": bool(
            payload.get("config", {}).get("privacy_raw_frames_persisted", False)
        ),
        "errors": errors,
    }
    if raise_on_error and errors:
        raise ValueError("Validação do dataset BioPose falhou: " + "; ".join(errors))
    return report


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pose_extractor",
        description=(
            "Extrai keypoints sem persistir frames, gera data/processed/biopose_dataset.pt "
            "com split por grupo e valida o dataset."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Diretório contendo subpastas por classe (ex.: squat_correto, squat_erro...).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/biopose_dataset.pt"),
        help="Caminho de saída do dataset unificado (.pt).",
    )
    parser.add_argument(
        "--backend",
        choices=("yolo", "mediapipe"),
        default="yolo",
        help="Backend de extração de pose (padrão: yolo).",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default="yolo11n-pose.pt",
        help="Pesos do modelo YOLO-pose.",
    )
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--min-conf", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Apenas carrega --output e valida o contrato sem reprocessar vídeos.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.validate_only:
        payload = load_processed_dataset(args.output)
        report = validate_dataset_payload(payload, raise_on_error=False)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["is_valid"] else 1

    backend = create_pose_backend(
        backend=args.backend,
        yolo_weights=args.yolo_weights,
        device=args.device,
    )
    payload = build_dataset_from_directory(
        raw_dir=args.raw_dir,
        pose_backend=backend,
        seq_len=args.seq_len,
        stride=args.stride,
        min_conf=args.min_conf,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    report = validate_dataset_payload(payload, raise_on_error=True)
    saved = save_processed_dataset(payload, args.output)
    print(f"Dataset salvo em: {saved}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
