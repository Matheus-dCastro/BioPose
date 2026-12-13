"""Preparação e extração do dataset Mendeley Data (DOI 10.17632/kgbb3yn47p) para o BioPose.

Lê diretamente um arquivo `.zip` baixado do Mendeley Data (ex.: `Dataset Exercise Quality-wise.zip`,
`Dataset Exercise-wise.zip` ou `Dataset Subject-wise.zip`) OU uma pasta já descompactada,
filtrando apenas os 3 exercícios do projeto e organizando em:

- `data/raw/<classe>/<sujeito>_clip<NNN>_<angulo>.mp4` (treino/val/teste sem data leakage)
- `data/demo_raw/<classe>/<sujeito>_clip<NNN>_<angulo>.mp4` (sujeitos inéditos para o `app.py`)

Opcionalmente (`--extract-poses`), já executa `src.pose_extractor` para gerar
`data/processed/biopose_dataset.pt`.

Exemplos de uso (CLI):
    # 1. Apenas inspecionar o .zip antes de extrair
    uv run python -m src.prepare_mendeley --source "Dataset Exercise Quality-wise.zip" --inspect

    # 2. Extrair os 3 exercícios para data/raw/ e reservar 2 sujeitos em data/demo_raw/
    uv run python -m src.prepare_mendeley --source "Dataset Exercise Quality-wise.zip"

    # 3. Extrair vídeos + já gerar data/processed/biopose_dataset.pt com YOLO-pose
    uv run python -m src.prepare_mendeley --source "Dataset Exercise-wise.zip" --extract-poses
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")

# Padrões de reconhecimento para os exercícios do Mendeley (7 exercícios no arquivo original)
_EXERCISE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "squat": (
        re.compile(r"(?<![a-z])squats?(?![a-z])"),
        re.compile(r"(?<![a-z])bw[\s_-]*sq(?![a-z])"),
    ),
    "curl": (
        re.compile(r"(?<![a-z])biceps?[\s_-]*curls?(?![a-z])"),
        re.compile(r"(?<![a-z])curls?(?![a-z])"),
        re.compile(r"(?<![a-z])biceps?(?![a-z])"),
    ),
    "pushup": (
        re.compile(r"(?<![a-z])push[\s_-]*ups?(?![a-z])"),
    ),
    "press": (
        re.compile(r"(?<![a-z])shoulder[\s_-]*press(?:es)?(?![a-z])"),
        re.compile(r"(?<![a-z])overhead[\s_-]*press(?:es)?(?![a-z])"),
        re.compile(r"(?<![a-z])shoulder(?![a-z])"),
        re.compile(r"(?<![a-z])press(?:es)?(?![a-z])"),
    ),
}

# Qualidade: checar padrões negativos ANTES dos positivos evita falsos positivos
_BAD_QUALITY_RE = re.compile(
    r"(?<![a-z])(?:bad|incorrect|wrong|erro|error|poor|improper|faulty|invalid)(?![a-z])"
)
_GOOD_QUALITY_RE = re.compile(
    r"(?<![a-z])(?:good|correct|correto|clean|proper|valid)(?![a-z])"
)

# Ângulos de câmera do Mendeley (front, side, diagonal)
_VIEW_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("diagonal", re.compile(r"(?<![a-z])(?:diagonal|diag)(?![a-z])")),
    ("front", re.compile(r"(?<![a-z])front(?:al)?(?![a-z])")),
    ("side", re.compile(r"(?<![a-z])(?:side|lateral)(?![a-z])")),
)

# Identificador de sujeito em pastas ou nomes de arquivo (ex.: Subject_01, S01, subj1, P03)
_SUBJECT_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(?:subject|subj|participant|person|user|sub|p|s)[\s_-]*0*(\d+)(?![a-z0-9])"
)
_PURE_NUMBER_RE = re.compile(r"^0*(\d{1,3})$")
_LEADING_NUMBER_RE = re.compile(r"^0*(\d{1,2})[\s_-]")


@dataclass(frozen=True)
class VideoCandidate:
    """Metadados normalizados de um vídeo encontrado no arquivo ou pasta do Mendeley."""

    internal_path: str
    suffix: str
    exercise: str
    quality: Literal["correto", "erro"]
    target_class: str
    subject_id: str
    view: str


@dataclass
class PrepareSummary:
    """Resumo retornado por `prepare_mendeley_videos`."""

    total_videos_scanned: int
    matched_videos: int
    skipped_other_exercises: int
    skipped_ambiguous: int
    extracted_train_val_test: int
    extracted_demo: int
    demo_subjects: list[str]
    counts_by_class: dict[str, int]
    demo_counts_by_class: dict[str, int]
    subjects_by_class: dict[str, int]
    unmatched_samples: list[str]


def _normalize_text(text: str) -> str:
    return text.replace("\\", "/").lower()


def parse_mendeley_video_path(
    rel_path: str,
    third_exercise: Literal["pushup", "press"] = "pushup",
) -> tuple[VideoCandidate | None, str]:
    """Extrai `(exercício, qualidade, subject_id, ângulo)` de um caminho interno do Mendeley.

    Retorna `(candidate, reason)`:
    - `(VideoCandidate, "ok")` se o vídeo pertence a uma das 6 classes do BioPose;
    - `(None, "other_exercise")` se for um dos outros 4 exercícios do Mendeley;
    - `(None, "missing_quality")` se não foi possível identificar `good`/`bad`.
    """
    posix = PurePosixPath(rel_path.replace("\\", "/"))
    suffix = posix.suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        return None, "not_video"

    parts = [p for p in posix.parts if p and p != "."]
    if any(p == "__MACOSX" or p.startswith("._") for p in parts):
        return None, "macos_metadata"

    full_text = _normalize_text(rel_path)
    allowed_exercises = ("squat", "curl", third_exercise)

    detected_exercise: str | None = None
    for ex_name in allowed_exercises:
        if any(pat.search(full_text) for pat in _EXERCISE_PATTERNS[ex_name]):
            detected_exercise = ex_name
            break

    if detected_exercise is None:
        return None, "other_exercise"

    # Prioriza o nome do arquivo; se não houver marcador de qualidade nele, verifica o caminho todo
    stem_text = posix.stem.lower()
    quality: Literal["correto", "erro"] | None = None
    for scope in (stem_text, full_text):
        if _BAD_QUALITY_RE.search(scope):
            quality = "erro"
            break
        if _GOOD_QUALITY_RE.search(scope):
            quality = "correto"
            break

    if quality is None:
        return None, "missing_quality"

    # Extrai ângulo da câmera
    view = "view"
    for view_name, pat in _VIEW_PATTERNS:
        if pat.search(full_text):
            view = view_name
            break

    # Extrai ID do sujeito (checa do nome do arquivo para cima nas pastas)
    subject_id: str | None = None
    for token in reversed([*parts[:-1], posix.stem]):
        m = _SUBJECT_TOKEN_RE.search(token.lower())
        if m:
            subject_id = f"s{int(m.group(1)):02d}"
            break

    if subject_id is None:
        for folder in reversed(parts[:-1]):
            m_num = _PURE_NUMBER_RE.match(folder.strip())
            if m_num:
                subject_id = f"s{int(m_num.group(1)):02d}"
                break

    if subject_id is None:
        m_lead = _LEADING_NUMBER_RE.match(posix.stem)
        if m_lead:
            subject_id = f"s{int(m_lead.group(1)):02d}"

    if subject_id is None:
        # Fallback determinístico seguro para `infer_subject_key_from_path` (alfanumérico puro)
        clean_stem = re.sub(r"[^a-z0-9]+", "", posix.stem.lower())
        subject_id = clean_stem[:16] or "s00"

    target_class = f"{detected_exercise}_{quality}"
    candidate = VideoCandidate(
        internal_path=rel_path,
        suffix=suffix,
        exercise=detected_exercise,
        quality=quality,
        target_class=target_class,
        subject_id=subject_id,
        view=view,
    )
    return candidate, "ok"


def _iter_source_entries(source: Path) -> list[str]:
    """Lista caminhos internos de vídeos em um `.zip` ou diretório local."""
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            return [
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and PurePosixPath(info.filename).suffix.lower() in VIDEO_EXTENSIONS
            ]
    if source.is_dir():
        return [
            p.relative_to(source).as_posix()
            for p in sorted(source.rglob("*"))
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]
    raise FileNotFoundError(
        f"Fonte inválida: {source}. Informe um arquivo `.zip` do Mendeley ou uma pasta extraída."
    )


def _select_demo_subjects(
    candidates: list[VideoCandidate],
    num_demo_subjects: int,
    seed: int = 42,
) -> set[str]:
    """Seleciona `num_demo_subjects` sujeitos inteiros (priorizando cobertura das 6 classes)."""
    if num_demo_subjects <= 0:
        return set()

    subj_classes: dict[str, set[str]] = defaultdict(set)
    for c in candidates:
        subj_classes[c.subject_id].add(c.target_class)

    all_subjects = sorted(subj_classes)
    if len(all_subjects) <= num_demo_subjects + 2:
        # Garante ao menos sujeitos suficientes para treino/val/teste
        return set()

    rng = random.Random(seed)
    rng.shuffle(all_subjects)
    # Ordena de forma estável dando preferência a sujeitos presentes em mais classes
    all_subjects.sort(key=lambda sid: len(subj_classes[sid]), reverse=True)
    return set(all_subjects[:num_demo_subjects])


def _clean_video_files(target_dir: Path, class_folders: tuple[str, ...]) -> None:
    """Remove vídeos antigos das pastas de classe preservando `.gitkeep`."""
    for folder in class_folders:
        cls_dir = target_dir / folder
        if not cls_dir.is_dir():
            continue
        for item in cls_dir.iterdir():
            if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS:
                item.unlink()


def prepare_mendeley_videos(
    source: str | Path,
    raw_dir: str | Path = "data/raw",
    demo_dir: str | Path = "data/demo_raw",
    third_exercise: Literal["pushup", "press"] = "pushup",
    allowed_views: tuple[str, ...] | None = None,
    demo_subjects: int = 2,
    seed: int = 42,
    inspect_only: bool = False,
    clean_destination: bool = False,
) -> PrepareSummary:
    """Extrai e organiza vídeos do Mendeley em `data/raw/<classe>/` e `data/demo_raw/<classe>/`."""
    src_path = Path(source)
    entries = _iter_source_entries(src_path)

    candidates: list[VideoCandidate] = []
    skipped_other = 0
    skipped_ambiguous = 0
    unmatched_samples: list[str] = []
    views_filter = {v.lower() for v in allowed_views} if allowed_views else None

    for rel in entries:
        cand, reason = parse_mendeley_video_path(rel, third_exercise=third_exercise)
        if cand is None:
            if reason == "other_exercise":
                skipped_other += 1
            elif reason == "missing_quality":
                skipped_ambiguous += 1
                if len(unmatched_samples) < 10:
                    unmatched_samples.append(rel)
            continue
        if views_filter is not None and cand.view not in views_filter:
            continue
        candidates.append(cand)

    selected_demo = _select_demo_subjects(candidates, num_demo_subjects=demo_subjects, seed=seed)

    counts_by_class: Counter[str] = Counter()
    demo_counts_by_class: Counter[str] = Counter()
    subjects_per_class: dict[str, set[str]] = defaultdict(set)

    for c in candidates:
        if c.subject_id in selected_demo:
            demo_counts_by_class[c.target_class] += 1
        else:
            counts_by_class[c.target_class] += 1
            subjects_per_class[c.target_class].add(c.subject_id)

    class_folders = (
        "squat_correto",
        "squat_erro",
        "curl_correto",
        "curl_erro",
        f"{third_exercise}_correto",
        f"{third_exercise}_erro",
    )

    extracted_train = 0
    extracted_demo = 0

    if not inspect_only and candidates:
        raw_root = Path(raw_dir)
        demo_root = Path(demo_dir)
        if clean_destination:
            _clean_video_files(raw_root, class_folders)
            _clean_video_files(demo_root, class_folders)

        clip_counters: Counter[tuple[str, str]] = Counter()
        is_zip = src_path.is_file() and src_path.suffix.lower() == ".zip"
        zf = zipfile.ZipFile(src_path, "r") if is_zip else None
        try:
            for cand in sorted(candidates, key=lambda item: item.internal_path):
                is_demo = cand.subject_id in selected_demo
                base_root = demo_root if is_demo else raw_root
                dst_dir = base_root / cand.target_class
                dst_dir.mkdir(parents=True, exist_ok=True)

                counter_key = (cand.target_class, cand.subject_id)
                clip_counters[counter_key] += 1
                idx = clip_counters[counter_key]
                # Convenção compatível com `infer_subject_key_from_path` (`<subj>_clip<NNN>_<view>`)
                out_name = f"{cand.subject_id}_clip{idx:03d}_{cand.view}{cand.suffix}"
                dst_file = dst_dir / out_name

                if zf is not None:
                    with zf.open(cand.internal_path, "r") as src_stream, dst_file.open("wb") as out:
                        shutil.copyfileobj(src_stream, out, length=1024 * 1024)
                else:
                    shutil.copy2(src_path / cand.internal_path, dst_file)

                if is_demo:
                    extracted_demo += 1
                else:
                    extracted_train += 1
        finally:
            if zf is not None:
                zf.close()

    return PrepareSummary(
        total_videos_scanned=len(entries),
        matched_videos=len(candidates),
        skipped_other_exercises=skipped_other,
        skipped_ambiguous=skipped_ambiguous,
        extracted_train_val_test=extracted_train,
        extracted_demo=extracted_demo,
        demo_subjects=sorted(selected_demo),
        counts_by_class=dict(sorted(counts_by_class.items())),
        demo_counts_by_class=dict(sorted(demo_counts_by_class.items())),
        subjects_by_class={k: len(v) for k, v in sorted(subjects_per_class.items())},
        unmatched_samples=unmatched_samples,
    )


def extract_biopose_dataset(
    raw_dir: str | Path = "data/raw",
    output_path: str | Path = "data/processed/biopose_dataset.pt",
    pose_backend_name: Literal["yolo", "mediapipe"] = "yolo",
    yolo_weights: str = "yolo11n-pose.pt",
    seq_len: int = 32,
    stride: int = 16,
    sample_every_n_frames: int = 2,
    min_conf: float = 0.25,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    device: str | None = None,
) -> Path:
    """Executa o `src.pose_extractor` sobre `data/raw/` e salva `biopose_dataset.pt`."""
    import time

    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.pose_extractor import (
        CLASS_NAMES,
        build_dataset_from_directory,
        create_pose_backend,
        save_processed_dataset,
    )

    backend = create_pose_backend(
        backend=pose_backend_name,
        yolo_weights=yolo_weights,
        device=device,
    )
    print(
        f"[BioPose] Extraindo keypoints com backend={pose_backend_name!r} "
        f"(sample_every={sample_every_n_frames}) de {raw_dir}...",
        flush=True,
    )
    t0 = time.perf_counter()

    def _on_progress(done: int, total: int, video_path: Path) -> None:
        if done == 1 or done % 20 == 0 or done == total:
            elapsed = time.perf_counter() - t0
            rate = elapsed / done
            eta_min = (rate * (total - done)) / 60.0
            print(
                f"  [{done:3d}/{total}] {video_path.parent.name}/{video_path.name} "
                f"| {elapsed / 60.0:.1f} min decorridos | ETA ~{eta_min:.1f} min",
                flush=True,
            )

    payload = build_dataset_from_directory(
        raw_dir=raw_dir,
        pose_backend=backend,
        seq_len=seq_len,
        stride=stride,
        min_conf=min_conf,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        sample_every_n_frames=sample_every_n_frames,
        progress_callback=_on_progress,
    )
    saved = save_processed_dataset(payload, output_path)

    x_tensor = payload["X"]
    y_tensor = payload["y"]
    splits = payload["splits"]
    group_ids: list[str] = payload["subject_or_video_id"]

    train_groups = {group_ids[i] for i in splits["train"]}
    val_groups = {group_ids[i] for i in splits["val"]}
    test_groups = {group_ids[i] for i in splits["test"]}
    leakage = (
        (train_groups & val_groups)
        | (train_groups & test_groups)
        | (val_groups & test_groups)
    )

    print(f"[BioPose] Dataset salvo em: {saved}")
    print(f"  - Tensor X: {tuple(x_tensor.shape)} | y: {tuple(y_tensor.shape)}")
    print(
        f"  - Splits (janelas): train={len(splits['train'])} | "
        f"val={len(splits['val'])} | test={len(splits['test'])}"
    )
    print(
        f"  - Grupos únicos: train={len(train_groups)} | "
        f"val={len(val_groups)} | test={len(test_groups)} | vazamento={len(leakage)}"
    )
    for idx, cls_name in enumerate(CLASS_NAMES):
        n_cls = int((y_tensor == idx).sum().item())
        print(f"    * {cls_name:<16}: {n_cls} janelas")

    return saved


def _print_summary(summary: PrepareSummary, inspect_only: bool) -> None:
    mode = "INSPEÇÃO (dry-run)" if inspect_only else "EXTRAÇÃO CONCLUÍDA"
    print(f"\n=== BioPose / Mendeley Data — {mode} ===")
    print(f"Vídeos escaneados no arquivo/pasta : {summary.total_videos_scanned}")
    print(f"Vídeos compatíveis (3 exercícios)  : {summary.matched_videos}")
    print(f"Ignorados (outros 4 exercícios)    : {summary.skipped_other_exercises}")
    print(f"Ignorados (qualidade ambígua)      : {summary.skipped_ambiguous}")

    if not inspect_only:
        print(f"Extraídos para treino/val/teste    : {summary.extracted_train_val_test}")
        print(f"Extraídos para demo inédita        : {summary.extracted_demo}")

    print(f"Sujeitos reservados para demo      : {summary.demo_subjects or 'nenhum'}")
    print("\nDistribuição por classe (data/raw/):")
    for cls_name, count in summary.counts_by_class.items():
        n_subj = summary.subjects_by_class.get(cls_name, 0)
        print(f"  - {cls_name:<16}: {count:4d} vídeos ({n_subj} sujeitos)")

    if summary.demo_counts_by_class:
        print("\nDistribuição reservada para demo (data/demo_raw/):")
        for cls_name, count in summary.demo_counts_by_class.items():
            print(f"  - {cls_name:<16}: {count:4d} vídeos")

    if summary.unmatched_samples:
        print("\n[AVISO] Exemplos de vídeos com qualidade não reconhecida (verifique nomes):")
        for sample in summary.unmatched_samples:
            print(f"  - {sample}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extrai apenas os 3 exercícios do BioPose do dataset Mendeley "
            "(DOI 10.17632/kgbb3yn47p) e opcionalmente gera `biopose_dataset.pt`."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Caminho do `.zip` baixado do Mendeley OU de uma pasta já descompactada.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Diretório de saída dos vídeos organizados por classe (padrão: data/raw).",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=Path("data/demo_raw"),
        help="Diretório para sujeitos inéditos da demo ao vivo (padrão: data/demo_raw).",
    )
    parser.add_argument(
        "--third-exercise",
        choices=("pushup", "press"),
        default="pushup",
        help="Terceiro exercício além de squat e curl (padrão: pushup).",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=("front", "side", "diagonal"),
        default=None,
        help="Opcional: filtrar apenas ângulos específicos (padrão: todos os 3 ângulos).",
    )
    parser.add_argument(
        "--demo-subjects",
        type=int,
        default=2,
        help="Número de sujeitos inteiros reservados fora do treino/teste para demo (padrão: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente para seleção determinística de sujeitos de demo e splits (padrão: 42).",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Apenas inspeciona e imprime contagens por classe sem copiar/extrair arquivos.",
    )
    parser.add_argument(
        "--clean-raw",
        action="store_true",
        help="Remove vídeos antigos de `data/raw/<classe>/` e `data/demo_raw/<classe>/` antes.",
    )
    parser.add_argument(
        "--extract-poses",
        action="store_true",
        help="Após extrair os vídeos, roda `src.pose_extractor` e gera `biopose_dataset.pt`.",
    )
    parser.add_argument(
        "--pose-backend",
        choices=("yolo", "mediapipe"),
        default="yolo",
        help="Backend de extração de keypoints quando `--extract-poses` estiver ativo.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default="yolo11n-pose.pt",
        help="Pesos do YOLO-pose (padrão: yolo11n-pose.pt).",
    )
    parser.add_argument(
        "--output-dataset",
        type=Path,
        default=Path("data/processed/biopose_dataset.pt"),
        help="Caminho do tensor `.pt` gerado por `--extract-poses`.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Comprimento temporal T de cada janela (padrão: 32).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=16,
        help="Passo da janela deslizante em frames (padrão: 16).",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=2,
        help="Amostra 1 a cada N frames na extração de pose (padrão: 2, ~15 fps).",
    )
    parser.add_argument(
        "--only-extract-poses",
        action="store_true",
        help="Pula o ZIP e roda apenas `extract_biopose_dataset` sobre `data/raw/` já pronto.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.only_extract_poses:
        extract_biopose_dataset(
            raw_dir=args.raw_dir,
            output_path=args.output_dataset,
            pose_backend_name=args.pose_backend,
            yolo_weights=args.yolo_weights,
            seq_len=args.seq_len,
            stride=args.stride,
            sample_every_n_frames=args.sample_every,
            seed=args.seed,
        )
        return

    if args.source is None:
        parser.error("--source é obrigatório (a menos que --only-extract-poses seja usado).")

    summary = prepare_mendeley_videos(
        source=args.source,
        raw_dir=args.raw_dir,
        demo_dir=args.demo_dir,
        third_exercise=args.third_exercise,
        allowed_views=tuple(args.views) if args.views else None,
        demo_subjects=args.demo_subjects,
        seed=args.seed,
        inspect_only=args.inspect,
        clean_destination=args.clean_raw,
    )
    _print_summary(summary, inspect_only=args.inspect)

    if args.extract_poses:
        if args.inspect:
            print("\n[AVISO] `--extract-poses` ignorado porque `--inspect` está ativo.")
            return
        if summary.extracted_train_val_test == 0:
            print("\n[ERRO] Nenhum vídeo extraído para data/raw/. Extração de keypoints cancelada.")
            return
        extract_biopose_dataset(
            raw_dir=args.raw_dir,
            output_path=args.output_dataset,
            pose_backend_name=args.pose_backend,
            yolo_weights=args.yolo_weights,
            seq_len=args.seq_len,
            stride=args.stride,
            sample_every_n_frames=args.sample_every,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
