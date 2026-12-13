from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def project_root() -> Path:
    """Resolve a raiz do repositório BioPose."""
    return Path(__file__).resolve().parents[1]


class BioPoseSettings(BaseSettings):
    """Configurações tipadas do BioPose."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pose_backend: Literal["yolo", "mediapipe"] = Field(
        default="yolo",
        alias="BIOPOSE_POSE_BACKEND",
    )
    yolo_weights: str = Field(default="yolo11n-pose.pt", alias="BIOPOSE_YOLO_WEIGHTS")
    seq_len: int = Field(default=32, ge=8, le=256, alias="BIOPOSE_SEQ_LEN")
    window_stride: int = Field(default=16, ge=1, le=256, alias="BIOPOSE_WINDOW_STRIDE")
    min_keypoint_conf: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        alias="BIOPOSE_MIN_KEYPOINT_CONF",
    )
    anonymize_salt: str = Field(
        default="biopose-lgpd-imd1114",
        alias="BIOPOSE_ANONYMIZE_SALT",
    )

    seed: int = Field(default=42, alias="BIOPOSE_SEED")
    batch_size: int = Field(default=32, ge=1, alias="BIOPOSE_BATCH_SIZE")
    epochs: int = Field(default=45, ge=1, alias="BIOPOSE_EPOCHS")
    learning_rate: float = Field(default=8e-4, gt=0.0, alias="BIOPOSE_LR")
    weight_decay: float = Field(default=1e-2, ge=0.0, alias="BIOPOSE_WEIGHT_DECAY")
    use_amp_fp16: bool = Field(default=True, alias="BIOPOSE_USE_AMP_FP16")
    best_model_path: Path = Field(
        default_factory=lambda: project_root() / "models" / "pose_transformer_best.pt",
        alias="BIOPOSE_BEST_MODEL_PATH",
    )
    dataset_path: Path = Field(
        default_factory=lambda: project_root() / "data" / "processed" / "biopose_dataset.pt",
        alias="BIOPOSE_DATASET_PATH",
    )
    raw_videos_dir: Path = Field(
        default_factory=lambda: project_root() / "data" / "raw",
        alias="BIOPOSE_RAW_VIDEOS_DIR",
    )

    colab_worker_url: str = Field(default="", alias="COLAB_WORKER_URL")
    colab_api_key: str = Field(default="", alias="COLAB_API_KEY")
    colab_timeout_seconds: float = Field(default=90.0, alias="COLAB_TIMEOUT_SECONDS")
    colab_worker_port: int = Field(default=8020, alias="COLAB_WORKER_PORT")
    colab_tunnel_provider: Literal["cloudflared", "ngrok"] = Field(
        default="cloudflared",
        alias="COLAB_TUNNEL_PROVIDER",
    )

    api_port: int = Field(default=8001, alias="API_PORT")
    gradio_port: int = Field(default=7860, alias="GRADIO_PORT")
    streamlit_port: int = Field(default=8502, alias="STREAMLIT_PORT")


def load_settings() -> BioPoseSettings:
    """Carrega configurações sob demanda (sem efeito colateral em tempo de importação)."""
    return BioPoseSettings()
