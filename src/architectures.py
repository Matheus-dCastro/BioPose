from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pose_extractor import CLASS_NAMES, DEFAULT_SEQ_LEN, NUM_CLASSES, NUM_FEATURES


class BasePoseClassifier(nn.Module):
    """Contrato base compartilhado pelos modelos comparados no mesmo conjunto de teste."""

    model_family: str = "base"

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        seq_len: int = DEFAULT_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.seq_len = seq_len

    def validate_input_shape(self, x: torch.Tensor) -> None:
        if x.ndim != 3:
            raise ValueError(
                f"Esperado tensor 3D [batch_size, T, F], recebido shape {tuple(x.shape)}."
            )
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"Dimensão de features F inválida: esperado {self.num_features}, "
                f"recebido {x.shape[-1]}."
            )

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna probabilidades normalizadas `[batch_size, num_classes]` via Softmax."""
        logits = self(x)
        return torch.softmax(logits, dim=-1)

    def count_trainable_parameters(self) -> int:
        """Total de parâmetros treináveis para a tabela comparativa do Notebook."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def export_init_kwargs(self) -> dict[str, Any]:
        """Serializa hiperparâmetros estruturais para reconstrução exata do checkpoint."""
        return {
            "num_features": self.num_features,
            "num_classes": self.num_classes,
            "seq_len": self.seq_len,
        }


class _PreNormTransformerBlock(nn.Module):
    """Bloco Transformer Encoder Pre-LN (`norm_first=True`) com retorno opcional de atenção."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normed = self.norm1(x)
        attn_out, attn_weights = self.self_attn(
            normed,
            normed,
            normed,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class PoseTransformerEncoder(BasePoseClassifier):

    model_family: str = "pose_transformer"

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        seq_len: int = DEFAULT_SEQ_LEN,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__(num_features=num_features, num_classes=num_classes, seq_len=seq_len)
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) deve ser divisível por nhead ({nhead}).")

        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.max_seq_len = max(max_seq_len, seq_len)

        self.input_projection = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.pos_embedding = nn.Parameter(torch.empty(1, self.max_seq_len, d_model))
        self.pos_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                _PreNormTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        head_hidden = max(32, d_model // 2)
        self.classifier_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embedding, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _slice_or_interpolate_pos_embedding(self, seq_len: int) -> torch.Tensor:
        if seq_len <= self.max_seq_len:
            return self.pos_embedding[:, :seq_len, :]
        pos_t = self.pos_embedding.transpose(1, 2)
        interp = F.interpolate(pos_t, size=seq_len, mode="linear", align_corners=False)
        return interp.transpose(1, 2)

    @staticmethod
    def _infer_padding_mask(x: torch.Tensor) -> torch.Tensor | None:
        """Detecta frames inteiramente zerados `[B, T]`."""
        zero_frames = torch.all(torch.abs(x) < 1e-7, dim=-1)
        all_masked = torch.all(zero_frames, dim=-1)
        if torch.any(all_masked):
            zero_frames = zero_frames.clone()
            zero_frames[all_masked, 0] = False
        if not torch.any(zero_frames):
            return None
        return zero_frames

    @staticmethod
    def _masked_mean_pool(
        encoded: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Mean pooling temporal `[B, T, D] -> [B, D]` respeitando `padding_mask`."""
        if padding_mask is None:
            return encoded.mean(dim=1)
        valid_weights = (~padding_mask).unsqueeze(-1).to(encoded.dtype)  # [B, T, 1]
        denom = valid_weights.sum(dim=1).clamp(min=1.0)
        return (encoded * valid_weights).sum(dim=1) / denom

    def forward_with_attention(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Executa o forward retornando `(logits [B, 6], attention_maps_por_camada)`.

        Cada mapa de atenção tem formato `[batch_size, nhead, T, T]`, permitindo inspecionar
        no Notebook quais quadros da repetição guiaram o diagnóstico biomecânico.
        """
        self.validate_input_shape(x)
        _, t_steps, _ = x.shape
        mask = padding_mask if padding_mask is not None else self._infer_padding_mask(x)

        h = self.input_projection(x)
        h = self.pos_dropout(h + self._slice_or_interpolate_pos_embedding(t_steps))

        attn_maps: list[torch.Tensor] = []
        for layer in self.layers:
            h, attn_w = layer(h, key_padding_mask=mask, need_weights=True)
            if attn_w is not None:
                attn_maps.append(attn_w)

        h = self.final_norm(h)
        pooled = self._masked_mean_pool(h, mask)
        logits = self.classifier_head(pooled)
        return logits, attn_maps

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contrato padrão `[batch_size, T, F] -> logits [batch_size, 6]`."""
        self.validate_input_shape(x)
        _, t_steps, _ = x.shape
        mask = padding_mask if padding_mask is not None else self._infer_padding_mask(x)

        h = self.input_projection(x)
        h = self.pos_dropout(h + self._slice_or_interpolate_pos_embedding(t_steps))

        for layer in self.layers:
            h, _ = layer(h, key_padding_mask=mask, need_weights=False)

        h = self.final_norm(h)
        pooled = self._masked_mean_pool(h, mask)
        return self.classifier_head(pooled)

    def export_init_kwargs(self) -> dict[str, Any]:
        return {
            **super().export_init_kwargs(),
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout_rate,
            "max_seq_len": self.max_seq_len,
        }


class TemporalStatsMLP(BasePoseClassifier):
    """Modelo 1 (Baseline Simples): estatísticas temporais globais (mean/std/min/max) + MLP."""

    model_family: str = "temporal_stats_mlp"

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        seq_len: int = DEFAULT_SEQ_LEN,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(num_features=num_features, num_classes=num_classes, seq_len=seq_len)
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout

        in_dim = num_features * 4
        mid_dim = max(32, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, num_classes),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Agrega `[B, T, F] -> [B, 4*F]` (média, desvio, mín, máx) e retorna logits `[B, C]`."""
        self.validate_input_shape(x)
        mean_feat = x.mean(dim=1)
        std_feat = x.std(dim=1, unbiased=False)
        min_feat = x.amin(dim=1)
        max_feat = x.amax(dim=1)
        stats = torch.cat([mean_feat, std_feat, min_feat, max_feat], dim=-1)
        return self.net(stats)

    def export_init_kwargs(self) -> dict[str, Any]:
        return {
            **super().export_init_kwargs(),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout_rate,
        }


class BiGRUClassifier(BasePoseClassifier):
    """Modelo 2 (Rede Recorrente): GRU bidirecional com pooling temporal (mean + max)."""

    model_family: str = "bigru"

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
        seq_len: int = DEFAULT_SEQ_LEN,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(num_features=num_features, num_classes=num_classes, seq_len=seq_len)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.input_norm = nn.LayerNorm(num_features)
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        pooled_dim = hidden_size * 4  # concat(mean_pool [2H], max_pool [2H])
        self.classifier_head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Processa `[B, T, F]` via BiGRU bidirecional e retorna logits `[B, C]`."""
        self.validate_input_shape(x)
        normed = self.input_norm(x)
        seq_out, _ = self.gru(normed)  # [B, T, 2*H]
        mean_pool = seq_out.mean(dim=1)
        max_pool = seq_out.amax(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.classifier_head(pooled)

    def export_init_kwargs(self) -> dict[str, Any]:
        return {
            **super().export_init_kwargs(),
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
        }


MODEL_REGISTRY: dict[str, type[BasePoseClassifier]] = {
    "temporal_stats_mlp": TemporalStatsMLP,
    "bigru": BiGRUClassifier,
    "pose_transformer": PoseTransformerEncoder,
}


def register_architecture(name: str, cls: type[BasePoseClassifier]) -> None:
    """Registra uma arquitetura no registro global de modelos."""
    MODEL_REGISTRY[name.strip().lower()] = cls


def build_model(model_name: str = "pose_transformer", **kwargs: Any) -> BasePoseClassifier:
    """Instancia qualquer arquitetura registrada mantendo a assinatura `[B, T, F] -> [B, 6]`."""
    key = model_name.strip().lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(
            f"Arquitetura {model_name!r} não registrada. Disponíveis: [{available}]."
        )
    return MODEL_REGISTRY[key](**kwargs)


def save_model_checkpoint(
    model: BasePoseClassifier,
    output_path: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Salva pesos `.pt` com metadados para reconstrução do modelo."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_name": model.model_family,
        "model_kwargs": model.export_init_kwargs(),
        "state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "trainable_params": model.count_trainable_parameters(),
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata
    torch.save(payload, dst)
    return dst


def load_trained_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[BasePoseClassifier, dict[str, Any]]:
    """Reconstrói qualquer modelo registrado a partir de um checkpoint `.pt` em modo `eval()`."""
    src = Path(checkpoint_path)
    if not src.is_file():
        raise FileNotFoundError(f"Checkpoint do modelo não encontrado em: {src}")

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt: dict[str, Any] = torch.load(src, map_location=target_device, weights_only=False)
    model_name = str(ckpt.get("model_name", "pose_transformer"))
    model_kwargs = dict(ckpt.get("model_kwargs", {}))

    model = build_model(model_name, **model_kwargs)
    model.load_state_dict(ckpt["state_dict"])
    model.to(target_device)
    model.eval()
    return model, ckpt
