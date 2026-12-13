"""Avaliação comparativa dos modelos, matriz de confusão, ablação e casos de falha.

Fornece funções reutilizáveis para a Seção 5 (ablação de Data Augmentation) e
Seção 8 (comparação no conjunto de teste e análise crítica de erros) do
`BioPose_Notebook.ipynb`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.architectures import BasePoseClassifier
from src.pose_extractor import (
    CLASS_NAMES,
    COCO_SKELETON_EDGES,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    BioPoseWindowDataset,
)
from src.train_transformer import compute_classification_metrics

# Fatias das features no vetor de 96 dimensões (ver src/pose_extractor.py)
_COORDS_END = NUM_KEYPOINTS * 2          # [0..33]  coordenadas (x, y) normalizadas
_CONF_SLICE = slice(_COORDS_END, NUM_KEYPOINTS * 3)  # [34..50] confianças dos 17 keypoints


@dataclass
class FailureCase:
    """Representa uma amostra do conjunto de teste classificada incorretamente."""

    dataset_index: int
    real_idx: int
    pred_idx: int
    real_label: str
    pred_label: str
    pred_confidence: float
    real_class_prob: float
    mean_keypoint_conf: float
    window: np.ndarray  # [T, F]


@torch.no_grad()
def evaluate_model_detailed(
    model: BasePoseClassifier,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device | None = None,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Avalia um modelo em um DataLoader retornando métricas, probabilidades e predições."""
    target_device = torch.device(
        device if device is not None else next(model.parameters()).device
    )
    model.eval()
    model.to(target_device)

    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for batch_x, batch_y in dataloader:
        logits = model(batch_x.to(target_device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=-1))
        all_targets.append(batch_y.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.zeros((0,), dtype=np.int64)
    probs_mat = (
        np.concatenate(all_probs, axis=0)
        if all_probs
        else np.zeros((0, len(class_names)), dtype=np.float32)
    )

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=len(class_names))
    return {
        **metrics,
        "trainable_params": model.count_trainable_parameters(),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_mat,
        "num_samples": int(len(y_true)),
    }


def compare_models_on_test(
    models_by_name: dict[str, BasePoseClassifier],
    dataset_payload: dict[str, Any],
    split: str = "test",
    batch_size: int = 64,
    device: str | torch.device | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Avalia vários modelos exatamente sobre o mesmo split do dataset.

    Retorna:
    - `summary_rows`: lista de dicionários ordenada por Macro-F1 (pronta para tabela/DataFrame);
    - `detailed_results`: mapa `nome_do_modelo -> saída completa de evaluate_model_detailed`.
    """
    indices = dataset_payload["splits"][split]
    eval_ds = BioPoseWindowDataset(
        dataset_payload["X"],
        dataset_payload["y"],
        indices=indices,
    )
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    summary_rows: list[dict[str, Any]] = []
    detailed_results: dict[str, dict[str, Any]] = {}

    for model_name, model in models_by_name.items():
        res = evaluate_model_detailed(model, eval_loader, device=device)
        detailed_results[model_name] = res
        summary_rows.append(
            {
                "modelo": model_name,
                "parametros": res["trainable_params"],
                "acuracia": res["accuracy"],
                "macro_f1": res["macro_f1"],
                **{f"f1_{k}": v for k, v in res["per_class_f1"].items()},
            }
        )

    # Ordena do melhor Macro-F1 para o menor (desempate por acurácia)
    summary_rows.sort(key=lambda r: (r["macro_f1"], r["acuracia"]), reverse=True)
    return summary_rows, detailed_results


def extract_failure_cases(
    eval_result: dict[str, Any],
    dataset_payload: dict[str, Any],
    split: str = "test",
    top_k: int = 8,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> list[FailureCase]:
    """Seleciona os erros mais confiantes no conjunto de teste para análise qualitativa.

    Erros com alta confiança costumam revelar os dois problemas principais:
    1) oclusão ou baixa confiança na extração de keypoints (`mean_keypoint_conf` baixa);
    2) ambiguidade real entre execução correta e erro/compensação limítrofe.
    """
    indices = dataset_payload["splits"][split]
    x_all = dataset_payload["X"]
    y_true = eval_result["y_true"]
    y_pred = eval_result["y_pred"]
    probs = eval_result["probs"]

    cases: list[FailureCase] = []
    for pos, (t_idx, p_idx) in enumerate(zip(y_true, y_pred, strict=True)):
        if t_idx == p_idx:
            continue
        ds_idx = int(indices[pos])
        window_np = x_all[ds_idx].detach().cpu().numpy()
        mean_kp_conf = float(window_np[:, _CONF_SLICE].mean())
        cases.append(
            FailureCase(
                dataset_index=ds_idx,
                real_idx=int(t_idx),
                pred_idx=int(p_idx),
                real_label=class_names[int(t_idx)],
                pred_label=class_names[int(p_idx)],
                pred_confidence=float(probs[pos, int(p_idx)]),
                real_class_prob=float(probs[pos, int(t_idx)]),
                mean_keypoint_conf=mean_kp_conf,
                window=window_np,
            )
        )

    # Ordena pelos erros mais confiantes (mais informativos para a análise crítica)
    cases.sort(key=lambda c: c.pred_confidence, reverse=True)
    return cases[:top_k]


def plot_model_comparison(
    summary_rows: list[dict[str, Any]],
    title: str = "Comparação dos Modelos no Conjunto de Teste",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota gráfico de barras comparando Acurácia e Macro-F1 entre os modelos."""
    names = [r["modelo"] for r in summary_rows]
    accs = [r["acuracia"] * 100.0 for r in summary_rows]
    f1s = [r["macro_f1"] * 100.0 for r in summary_rows]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars_acc = ax.bar(x - width / 2, accs, width, label="Acurácia (%)", color="#2563eb")
    bars_f1 = ax.bar(x + width / 2, f1s, width, label="Macro-F1 (%)", color="#10b981")

    for bars in (bars_acc, bars_f1):
        for bar in bars:
            val = bar.get_height()
            ax.annotate(
                f"{val:.1f}%",
                (bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pontuação (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    title: str = "Matriz de Confusão (Teste)",
    normalize: bool = False,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Desenha a matriz de confusão do modelo (valores absolutos ou normalizados por linha)."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
        display_mat = cm_arr / row_sums
    else:
        display_mat = cm_arr

    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    im = ax.imshow(display_mat, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Classe Prevista")
    ax.set_ylabel("Classe Real")
    ax.set_title(title)

    thresh = display_mat.max() / 2.0 if display_mat.size > 0 else 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = display_mat[i, j]
            text = f"{val * 100:.1f}%" if normalize else f"{int(val)}"
            color = "white" if val > thresh else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_ablation_comparison(
    without_aug: dict[str, Any],
    with_aug: dict[str, Any],
    model_name: str = "PoseTransformerEncoder",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Compara o desempenho do mesmo modelo sem vs. com Data Augmentation temporal."""
    rows = [
        {
            "modelo": "Sem Augmentation",
            "acuracia": without_aug["accuracy"],
            "macro_f1": without_aug["macro_f1"],
        },
        {
            "modelo": "Com Augmentation",
            "acuracia": with_aug["accuracy"],
            "macro_f1": with_aug["macro_f1"],
        },
    ]
    return plot_model_comparison(
        rows,
        title=f"Ablação de Data Augmentation — {model_name}",
        save_path=save_path,
    )


def plot_failure_cases(
    cases: list[FailureCase],
    max_cases: int = 6,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visualiza o esqueleto normalizado no frame central de cada caso de falha."""
    selected = cases[:max_cases]
    if not selected:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "Nenhum erro encontrado no split avaliado.", ha="center", va="center")
        ax.axis("off")
        return fig

    n_cols = min(3, len(selected))
    n_rows = (len(selected) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 4.2 * n_rows))
    axes_flat = np.array(axes).reshape(-1)

    for ax, case in zip(axes_flat, selected, strict=False):
        mid_t = case.window.shape[0] // 2
        coords = case.window[mid_t, :_COORDS_END].reshape(NUM_KEYPOINTS, 2)
        confs = case.window[mid_t, _CONF_SLICE]

        # Desenha as arestas do esqueleto COCO-17 no espaço normalizado (quadril na origem)
        for a, b in COCO_SKELETON_EDGES:
            if confs[a] >= 0.2 and confs[b] >= 0.2:
                ax.plot(
                    [coords[a, 0], coords[b, 0]],
                    [coords[a, 1], coords[b, 1]],
                    color="#ef4444",
                    linewidth=2.0,
                )

        valid = confs >= 0.2
        ax.scatter(coords[valid, 0], coords[valid, 1], s=22, color="#111827", zorder=3)
        ax.invert_yaxis()  # Em imagens o eixo Y cresce para baixo
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(
            f"Real: {case.real_label}\n"
            f"Prev: {case.pred_label} ({case.pred_confidence * 100:.0f}%)\n"
            f"conf_pose={case.mean_keypoint_conf:.2f} | idx={case.dataset_index}",
            fontsize=9,
            color="#991b1b",
        )
        ax.grid(True, alpha=0.2)

    for ax in axes_flat[len(selected) :]:
        ax.axis("off")

    plt.suptitle("Casos de Falha Mais Confiantes (Esqueleto no Frame Central)", fontsize=12, y=1.02)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
