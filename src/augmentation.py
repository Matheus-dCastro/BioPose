"""Data Augmentation temporal para sequências de keypoints."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.pose_extractor import (
    NUM_KEYPOINTS,
    flip_pose_window_anatomically,
)

# Índices das fatias dentro das 96 features definidas em src/pose_extractor.py:
# [0..33]   -> coordenadas (x, y) normalizadas (34)
# [34..50]  -> confianças dos keypoints em [0, 1] (17)
# [51..84]  -> velocidades (dx, dy) frame a frame (34)
# [85..92]  -> 8 ângulos articulares normalizados em [0, 1]
# [93..95]  -> 3 indicadores de postura (trunk_lean, hip_line_sag, bilateral_asymmetry)
COORDS_SLICE = slice(0, NUM_KEYPOINTS * 2)
CONF_SLICE = slice(NUM_KEYPOINTS * 2, NUM_KEYPOINTS * 3)
VEL_SLICE = slice(NUM_KEYPOINTS * 3, NUM_KEYPOINTS * 5)
ANGLES_SLICE = slice(NUM_KEYPOINTS * 5, NUM_KEYPOINTS * 5 + 8)
HIP_LINE_SAG_IDX = 94  # Produto vetorial 2D com sinal: muda de sinal ao espelhar o eixo X


def apply_anatomical_horizontal_flip(window: torch.Tensor) -> torch.Tensor:
    """Espelha a pose horizontalmente trocando lado esquerdo <-> direito.

    Além de inverter as coordenadas/velocidades em X e permutar os pares
    simétricos (ombro esq <-> dir, joelho esq <-> dir, etc.), inverte também
    o sinal de `posture_hip_line_sag_norm` (índice 94), pois o produto vetorial
    2D muda de sinal sob reflexão no eixo X.
    """
    flipped = flip_pose_window_anatomically(window)
    if flipped.shape[-1] > HIP_LINE_SAG_IDX:
        flipped[..., HIP_LINE_SAG_IDX] = -flipped[..., HIP_LINE_SAG_IDX]
    return flipped


def apply_gaussian_jitter(
    window: torch.Tensor,
    coord_std: float = 0.015,
    angle_std: float = 0.008,
) -> torch.Tensor:
    """Adiciona ruído gaussiano leve simulando a tremulação natural do detector de pose.

    Mantém as confianças intactas e limita os ângulos ao intervalo válido [0, 1].
    """
    out = window.clone()

    # Ruído nas coordenadas normalizadas (x, y)
    if coord_std > 0.0:
        coord_noise = torch.randn_like(out[..., COORDS_SLICE]) * coord_std
        out[..., COORDS_SLICE] = torch.clamp(out[..., COORDS_SLICE] + coord_noise, -5.0, 5.0)

        # Recalcula as velocidades a partir das coordenadas perturbadas para manter coerência
        coords = out[..., COORDS_SLICE]
        vel = torch.zeros_like(coords)
        vel[..., 1:, :] = coords[..., 1:, :] - coords[..., :-1, :]
        out[..., VEL_SLICE] = vel

    # Ruído leve nos ângulos articulares normalizados [0, 1]
    if angle_std > 0.0 and out.shape[-1] >= ANGLES_SLICE.stop:
        angle_noise = torch.randn_like(out[..., ANGLES_SLICE]) * angle_std
        out[..., ANGLES_SLICE] = torch.clamp(out[..., ANGLES_SLICE] + angle_noise, 0.0, 1.0)

    return out


def apply_temporal_warp(window: torch.Tensor, max_warp: float = 0.15) -> torch.Tensor:
    """Aplica uma leve variação de velocidade na repetição (time warping linear).

    Recorta um subintervalo temporal com tamanho entre (1 - max_warp)*T e T e
    reamostra de volta para T passos. Isso simula pessoas executando o mesmo
    exercício em ritmos ligeiramente diferentes.
    """
    is_2d = window.ndim == 2
    seq = window.unsqueeze(0) if is_2d else window  # [B, T, F]
    _, seq_len, _ = seq.shape

    if seq_len < 6 or max_warp <= 0.0:
        return window.clone()

    # Sorteia o tamanho do recorte temporal (ex.: entre 85% e 100% da janela)
    scale = 1.0 - float(torch.empty(1).uniform_(0.0, max_warp).item())
    crop_len = max(4, int(round(seq_len * scale)))
    if crop_len >= seq_len:
        return window.clone()

    max_start = seq_len - crop_len
    start = int(torch.randint(0, max_start + 1, (1,)).item())
    cropped = seq[:, start : start + crop_len, :]  # [B, crop_len, F]

    # Interpola ao longo do eixo temporal: [B, F, crop_len] -> [B, F, T] -> [B, T, F]
    warped = F.interpolate(
        cropped.transpose(1, 2),
        size=seq_len,
        mode="linear",
        align_corners=True,
    ).transpose(1, 2)

    # Atualiza as velocidades frame a frame após a mudança de ritmo
    coords = warped[..., COORDS_SLICE]
    vel = torch.zeros_like(coords)
    vel[:, 1:, :] = coords[:, 1:, :] - coords[:, :-1, :]
    warped[..., VEL_SLICE] = vel

    return warped.squeeze(0) if is_2d else warped


@dataclass
class TemporalPoseAugmenter:
    """Pipeline combinável de Data Augmentation temporal para treino no PyTorch."""

    flip_prob: float = 0.5
    jitter_prob: float = 0.7
    coord_jitter_std: float = 0.015
    angle_jitter_std: float = 0.008
    warp_prob: float = 0.5
    max_warp: float = 0.15

    def __call__(self, window: torch.Tensor) -> torch.Tensor:
        out = window.clone()

        # 1. Espelhamento horizontal anatômico (dobra a diversidade de câmera/lateralidade)
        if self.flip_prob > 0.0 and torch.rand(1).item() < self.flip_prob:
            out = apply_anatomical_horizontal_flip(out)

        # 2. Variação de velocidade da repetição (time warping)
        if self.warp_prob > 0.0 and torch.rand(1).item() < self.warp_prob:
            out = apply_temporal_warp(out, max_warp=self.max_warp)

        # 3. Ruído gaussiano simulando tremulação dos keypoints
        if self.jitter_prob > 0.0 and torch.rand(1).item() < self.jitter_prob:
            out = apply_gaussian_jitter(
                out,
                coord_std=self.coord_jitter_std,
                angle_std=self.angle_jitter_std,
            )

        return out


def build_default_augmenter() -> TemporalPoseAugmenter:
    """Retorna a configuração padrão usada no treino e na ablação do BioPose."""
    return TemporalPoseAugmenter(
        flip_prob=0.5,
        jitter_prob=0.7,
        coord_jitter_std=0.015,
        angle_jitter_std=0.008,
        warp_prob=0.5,
        max_warp=0.15,
    )
