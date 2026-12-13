"""Interface interativa em Gradio do BioPose (P3).

Permite enviar um vídeo inédito (upload ou webcam), executa a extração de pose
e o modelo treinado via `src.video_inference.VideoPoseInferencer` e exibe:
- Vídeo anotado (por padrão no Modo Privacidade: somente o esqueleto colorido);
- Diagnóstico principal (exercício, execução limpa vs. compensação e confiança);
- Contagem de repetições limpas vs. repetições com "roubo";
- Probabilidades das 6 classes e feedback técnico de correção postural.

Execução local:
    python app.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

import gradio as gr
import torch

from src.config import load_settings, project_root
from src.pose_extractor import CLASS_NAMES
from src.video_inference import VideoPoseInferencer, is_error_class

# Cache em memória para não recarregar YOLO + modelo PyTorch a cada vídeo enviado
_INFERENCER_CACHE: dict[tuple[str, str, str], VideoPoseInferencer] = {}

EXERCISE_PT: dict[str, str] = {
    "squat": "Agachamento Livre (Squat)",
    "curl": "Rosca Direta (Bicep Curl)",
    "pushup": "Flexão de Braços (Push-up)",
    "press": "Desenvolvimento (Shoulder Press)",
}


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def list_available_checkpoints() -> list[str]:
    """Lista checkpoints `.pt` disponíveis na pasta `models/`."""
    models_dir = project_root() / "models"
    if not models_dir.is_dir():
        return []
    ckpts = sorted(p for p in models_dir.glob("*.pt") if p.is_file())
    # Prioriza o checkpoint principal do Transformer ou qualquer arquivo com "best" no nome
    ckpts.sort(key=lambda p: (0 if "best" in p.name.lower() else 1, p.name))
    return [str(p.relative_to(project_root())) for p in ckpts]


def _get_inferencer(checkpoint_rel: str, pose_backend: str, device: str) -> VideoPoseInferencer:
    """Retorna um `VideoPoseInferencer` cacheado para o par (checkpoint, backend)."""
    ckpt_path = project_root() / checkpoint_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint não encontrado em '{checkpoint_rel}'. "
            "Treine um modelo no BioPose_Notebook.ipynb antes de rodar a inferência."
        )
    key = (str(ckpt_path), pose_backend, device)
    if key not in _INFERENCER_CACHE:
        settings = load_settings()
        _INFERENCER_CACHE[key] = VideoPoseInferencer.from_checkpoint(
            checkpoint_path=ckpt_path,
            pose_backend_name=pose_backend,
            yolo_weights=settings.yolo_weights,
            device=device,
        )
    return _INFERENCER_CACHE[key]


def _ensure_browser_compatible_mp4(video_path: str | None) -> str | None:
    """Converte o MP4 gerado pelo OpenCV (`mp4v`) para H.264 caso `ffmpeg` exista.

    Navegadores modernos (Chrome/Safari) nem sempre reproduzem o codec `mp4v`
    diretamente no player HTML5 do Gradio; `libx264` + `yuv420p` garante playback.
    """
    if not video_path:
        return None
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return video_path

    src = Path(video_path)
    dst = src.with_name(f"{src.stem}_web.mp4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=60)
        return str(dst) if dst.is_file() else video_path
    except Exception:
        return video_path


def _format_summary_markdown(result: Any, skeleton_only: bool) -> str:
    """Monta o cartão de diagnóstico exibido na interface."""
    ex_label = EXERCISE_PT.get(result.predicted_exercise, result.predicted_exercise)
    has_error = is_error_class(result.predicted_class)
    status_badge = (
        "COMPENSAÇÃO / ERRO POSTURAL DETECTADO" if has_error else "EXECUÇÃO LIMPA"
    )
    privacy_note = (
        "Ativo (apenas esqueleto normalizado, sem imagem da pessoa)"
        if skeleton_only
        else "Desativado (esqueleto sobreposto ao vídeo original)"
    )

    return (
        f"### Diagnóstico: **{status_badge}**\n\n"
        f"- **Exercício identificado:** {ex_label}\n"
        f"- **Classe prevista:** `{result.predicted_class}` (**{result.confidence * 100:.1f}%**)\n"
        f"- **Repetições limpas:** `{result.clean_reps}` | **Repetições com compensação:** `{result.cheat_reps}`\n"
        f"- **Quadros analisados:** `{result.num_frames}` ({result.num_windows} janelas temporais)\n"
        f"- **Modo Privacidade:** {privacy_note}\n\n"
        f"#### Orientação Biomecânica\n"
        f"> {result.feedback}"
    )


def analyze_video(
    video_input: str | None,
    checkpoint_rel: str | None,
    skeleton_only: bool,
    pose_backend: str,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str | None, str, dict[str, float], list[list[Any]]]:
    """Callback principal do Gradio: vídeo -> (vídeo anotado, resumo, probabilidades, reps)."""
    if not video_input:
        return (
            None,
            "Envie um vídeo (upload ou webcam) e clique em **Analisar Execução**.",
            {},
            [],
        )

    if not checkpoint_rel:
        return (
            None,
            "Nenhum checkpoint `.pt` encontrado em `models/`. "
            "Execute o treinamento no `BioPose_Notebook.ipynb` para gerar o modelo.",
            {},
            [],
        )

    device = _default_device()
    try:
        inferencer = _get_inferencer(checkpoint_rel, pose_backend, device)
    except Exception as exc:
        return None, f"Erro ao carregar o modelo: `{exc}`", {}, []

    def _on_progress(frac: float) -> None:
        progress(frac, desc="Extraindo keypoints e classificando janelas temporais...")

    try:
        result = inferencer.run(
            video_path=video_input,
            render=True,
            skeleton_only=skeleton_only,
            progress_callback=_on_progress,
        )
    except Exception as exc:
        return None, f"Falha durante a análise do vídeo: `{exc}`", {}, []

    web_video = _ensure_browser_compatible_mp4(result.annotated_video_path)
    summary_md = _format_summary_markdown(result, skeleton_only=skeleton_only)
    probs = {name: float(result.class_probabilities.get(name, 0.0)) for name in CLASS_NAMES}

    reps_table = [
        [
            r.index,
            f"{r.start_frame}–{r.end_frame}",
            r.predicted_class,
            f"{r.confidence * 100:.1f}%",
            "Limpa" if r.is_clean else "Compensação",
        ]
        for r in result.repetitions
    ]

    return web_video, summary_md, probs, reps_table


def build_interface() -> gr.Blocks:
    """Constrói a interface Gradio do BioPose."""
    checkpoints = list_available_checkpoints()
    default_ckpt = checkpoints[0] if checkpoints else None

    with gr.Blocks(title="BioPose — Diagnóstico Biomecânico") as demo:
        gr.Markdown(
            "# BioPose — Diagnóstico Biomecânico de Exercícios em Vídeo\n"
            "Envie um vídeo inédito (ou grave pela webcam) de **Agachamento**, **Rosca Direta** "
            "ou **Flexão**. A rede neural analisa apenas a sequência temporal de *keypoints* "
            "normalizados (Privacidade por Design)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(
                    label="Vídeo do Exercício (Upload ou Webcam)",
                    sources=["upload", "webcam"],
                )
                ckpt_dropdown = gr.Dropdown(
                    choices=checkpoints,
                    value=default_ckpt,
                    label="Checkpoint do Modelo (.pt em models/)",
                    allow_custom_value=True,
                )
                with gr.Row():
                    skeleton_only_chk = gr.Checkbox(
                        value=True,
                        label="Modo Privacidade (somente esqueleto)",
                    )
                    backend_radio = gr.Radio(
                        choices=["yolo", "mediapipe"],
                        value="yolo",
                        label="Extrator de Pose",
                    )
                run_btn = gr.Button("Analisar Execução", variant="primary")

            with gr.Column(scale=1):
                video_out = gr.Video(label="Vídeo Anotado (Verde = Limpo | Vermelho = Compensação)")
                summary_out = gr.Markdown(
                    value="Aguardando vídeo para análise..."
                )

        with gr.Row():
            probs_out = gr.Label(
                num_top_classes=len(CLASS_NAMES),
                label="Probabilidades por Classe (Softmax)",
            )
            reps_out = gr.Dataframe(
                headers=["Rep #", "Frames", "Classe Prevista", "Confiança", "Status"],
                datatype=["number", "str", "str", "str", "str"],
                label="Detalhamento por Repetição",
                interactive=False,
            )

        run_btn.click(
            fn=analyze_video,
            inputs=[video_in, ckpt_dropdown, skeleton_only_chk, backend_radio],
            outputs=[video_out, summary_out, probs_out, reps_out],
        )

    return demo


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Executa a interface Gradio do BioPose.")
    parser.add_argument("--port", type=int, default=settings.gradio_port)
    parser.add_argument("--share", action="store_true", help="Gera link público temporário Gradio.")
    args = parser.parse_args()

    demo = build_interface()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
