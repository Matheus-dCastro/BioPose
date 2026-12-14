# BioPose — Diagnóstico Biomecânico Automático de Exercícios em Vídeo

> **Projeto Final — IMD1114 (Aprendizado Profundo — 2026.2)**  
> Classificação de exercícios de musculação e detecção de compensações posturais (*"roubos"*) a partir de séries temporais de *keypoints* anatômicos 2D com **Privacidade por Design** (nenhuma imagem ou vídeo bruto é persistido no dataset processado).

---

## 1. Problema Real e Motivação

Em academias de musculação, um único instrutor precisa acompanhar dezenas de praticantes simultaneamente. Execuções com compensações biomecânicas — como amplitude curta ou inclinação excessiva do tronco no **agachamento**, impulso de tronco/ombro na **rosca direta** e desalinhamento de quadril/coluna na **flexão** — reduzem a eficiência do estímulo e aumentam o risco de lesão articular.

Diferentemente de contadores puramente geométricos baseados em um único ângulo ($\arccos$) e máquina de estados, o **BioPose** treina e compara **3 arquiteturas de Deep Learning em PyTorch** sobre sequências temporais de pose ($X \in \mathbb{R}^{T \times F}$, com $T = 32$ e $F = 96$) para classificar simultaneamente o exercício e a qualidade biomecânica em **6 classes**:

| Índice | Classe | Descrição Biomecânica |
| :---: | :--- | :--- |
| `0` | `squat_correto` | Agachamento livre com boa profundidade e tronco estável |
| `1` | `squat_erro` | Agachamento com amplitude reduzida ou inclinação/colapso postural |
| `2` | `curl_correto` | Rosca direta com cotovelos estabilizados e amplitude completa |
| `3` | `curl_erro` | Rosca direta com impulso de tronco/ombro (*"roubo"*) ou parcial |
| `4` | `pushup_correto` | Flexão de braços com alinhamento corporal e amplitude completa |
| `5` | `pushup_erro` | Flexão de braços com desalinhamento de quadril/coluna ou parcial |

---

## 2. Dataset e Pré-Processamento (Privacidade por Design)

- **Fonte pública:** *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels* — **Mendeley Data** (DOI: [`10.17632/kgbb3yn47p`](https://doi.org/10.17632/kgbb3yn47p), licença CC BY 4.0).
- **Seleção e hold-out de demo:** filtrados **444 vídeos** dos 3 exercícios gravados em ambiente real de academia sob **3 ângulos** (*front*, *side*, *diagonal*) via `src/prepare_mendeley.py`:
  - **408 vídeos** (`22–23` sujeitos por classe) processados em `data/processed/biopose_dataset.pt`;
  - **36 vídeos** de **2 sujeitos inéditos** (`s13` e `s17`) mantidos fora do treino/val/teste (`data/demo_raw/`, ignorado pelo Git) para demonstração ao vivo no `app.py`.
- **Pipeline de extração (`src/pose_extractor.py`):**
  1. Extração de 17 *keypoints* COCO `(x, y, conf)` em memória RAM via `YOLO11n-pose` (ou `MediaPipe Pose`) com descarte imediato do frame BGR (`privacy_raw_frames_persisted = False`);
  2. Interpolação temporal de pontos ocluídos (`conf < 0.25`);
  3. Normalização espacial invariante à **translação** (centro do quadril na origem) e à **escala** (divisão pelo comprimento do tronco);
  4. Engenharia de **96 features por frame**: 34 coordenadas normalizadas + 17 confianças + 34 velocidades $(\Delta \hat{x}, \Delta \hat{y})$ + 8 ângulos articulares normalizados + 3 indicadores posturais globais (inclinação de tronco, desalinhamento de quadril na linha ombro–tornozelo e assimetria bilateral);
  5. Janelamento (`T = 32` frames amostrados a ~7,5 FPS, `stride = 16`), gerando **4.834 janelas** de **23 sujeitos únicos** anonimizados via HMAC-SHA256.
- **Divisão sem vazamento (*Zero Data Leakage* por sujeito inteiro):** particionamento por **sujeito real** (`group_stratified_split` sobre os 23 sujeitos, garantindo que a mesma pessoa jamais apareça com rótulo `correto` no treino e `erro` no teste):
  - **Treino:** 3.777 janelas (`17` sujeitos — 78,1%)
  - **Validação:** 475 janelas (`3` sujeitos inéditos — 9,8%)
  - **Teste:** 582 janelas (`3` sujeitos inéditos — 12,0%)

---

## 3. Modelos Comparados e Resultados Reais no Teste

Todos os modelos compartilham o contrato `[batch_size, T, 96] -> logits [batch_size, 6]` em `src/architectures.py` e foram treinados sob o **mesmo protocolo** (`seed = 42`, mesmo split sem vazamento, `AdamW`, `CrossEntropyLoss` com pesos balanceados e `label_smoothing = 0.05`, *gradient clipping* `1.0`, *Warmup + Cosine Annealing* e *early stopping* por `val_macro_f1`):

| Modelo | Família | Parâmetros | Melhor Época | Val Acc | Val Macro-F1 | **Test Acc (6 classes)** | **Test Macro-F1 (6 classes)** | **Test Acc (Exercício — 3 classes)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `TemporalStatsMLP`** *(Baseline)* | Estatísticas globais (`mean/std/min/max`) + MLP | 132.998 | 21 | **66,95%** | **66,31%** | 59,28% | 60,05% | **99,31%** |
| **2. `BiGRUClassifier`** *(Campeão)* | GRU Bidirecional (2 camadas) + Mean/Max Pool | 537.670 | 15 | 66,11% | 65,45% | **64,78%** | **63,77%** | **99,31%** |
| **3. `PoseTransformerEncoder`** | Transformer Encoder Pre-LN (3 camadas, 4 heads) | 435.398 | 6 | 63,16% | 63,13% | 53,09% | 51,92% | 98,97% |

### F1-Score por Classe no Conjunto de Teste

| Modelo | `squat_correto` | `squat_erro` | `curl_correto` | `curl_erro` | `pushup_correto` | `pushup_erro` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BiGRUClassifier`** *(Campeão)* | **0,5755** | 0,6387 | **0,7099** | **0,6415** | **0,7320** | 0,5287 |
| **`TemporalStatsMLP`** *(Baseline)* | 0,5628 | **0,6693** | 0,5725 | 0,4585 | 0,7111 | 0,6286 |
| **`PoseTransformerEncoder`** | 0,5690 | 0,5167 | 0,6055 | 0,1745 | 0,6154 | **0,6341** |

### Principais Achados Experimentais
- **Identificação do exercício praticamente perfeita:** os três modelos distinguem *agachamento*, *rosca direta* e *flexão* entre **98,97% e 99,31%** no conjunto de teste (apenas 4 erros em 582 janelas no `BiGRUClassifier` e no `TemporalStatsMLP`).
- **Vitória da modelagem sequencial (`BiGRUClassifier`):** ao corrigir o split para **sujeito inteiro** (eliminando o *subject confounding*, onde um mesmo sujeito aparecia com rótulo oposto entre treino e teste), a **Rede Recorrente `BiGRUClassifier`** saltou para **64,78% Acc / 63,77% Macro-F1** no teste — superando o Baseline `TemporalStatsMLP` (`59,28%` / `60,05%`) em **+5,50 p.p. de acurácia** e **+3,72 p.p. de Macro-F1**, além de liderar em `squat_correto`, `curl_correto`, `curl_erro` e `pushup_correto` (`100%` de recall).
- **Por que `BiGRU` superou o `PoseTransformerEncoder` neste regime de dados?** Com 17 sujeitos no treino, o viés indutivo recorrente da GRU bidirecional generaliza melhor sobre sequências curtas (`T = 32`) do que o *Self-Attention* puro do Transformer (`53,09%` Acc / `51,92%` Macro-F1), que exige maior diversidade de sujeitos para evitar sobreajuste.
- **Ablação de Data Augmentation (`src/augmentation.py`):** ruído gaussiano e *time warping* agressivos reduziram levemente o desempenho em 2D por suavizarem desvios posturais sutis entre `correto` e `erro`; por isso o treino principal manteve os sinais originais.

---

## 4. Estrutura do Repositório

```text
BioPose/
├── README.md                                  # Documentação principal e resumo experimental
├── BioPose_Notebook.ipynb                     # Relatório técnico executável completo (EDA, modelos, métricas e falhas)
├── app.py                                     # Interface interativa em Gradio (upload/webcam, modo privacidade)
├── slides.pdf                                 # Apresentação em PDF (10 slides 16:9) para a defesa em sala
├── pyproject.toml / requirements.txt          # Dependências do projeto (Python 3.12–3.13)
├── data/
│   ├── processed/biopose_dataset.pt           # Dataset processado [4834, 32, 96] (sem imagens/vídeos)
│   └── raw/                                   # Vídeos brutos locais (ignorado pelo .gitignore)
├── models/
│   ├── temporal_stats_mlp_best.pt             # Checkpoint + JSON de métricas do Modelo 1 (MLP)
│   ├── bigru_best.pt                          # Checkpoint + JSON de métricas do Modelo 2 (BiGRU)
│   └── pose_transformer_best.pt               # Checkpoint + JSON de métricas do Modelo 3 (Transformer)
├── colab/
│   └── extract_biopose_dataset_colab.ipynb    # Notebook GPU (Colab) para extração em lote de keypoints
├── src/
│   ├── config.py                              # Configurações tipadas (Pydantic)
│   ├── pose_extractor.py                      # Extração YOLO/MediaPipe, 96 features, split sem leakage e validador
│   ├── prepare_mendeley.py                    # Filtragem e organização do dataset Mendeley (DOI 10.17632/kgbb3yn47p)
│   ├── augmentation.py                        # Data Augmentation temporal (flip anatômico, time warp, jitter)
│   ├── architectures.py                       # BasePoseClassifier, TemporalStatsMLP, BiGRUClassifier, PoseTransformerEncoder
│   ├── train_baselines.py                     # Pipeline de treino/avaliação + CLI para MLP e BiGRU
│   ├── train_transformer.py                   # Pipeline de treino/avaliação + CLI para PoseTransformerEncoder
│   ├── evaluation.py                          # Tabela comparativa, matriz de confusão, ablação e casos de falha
│   └── video_inference.py                     # Inferência em vídeo corrido, contagem por histerese e HUD colorido
└── tests/                                     # Testes automatizados (pytest)
```

---

## 5. Como Instalar e Executar

### 5.1. Instalação do Ambiente
Com **`uv`** (recomendado):
```bash
uv sync
```
Ou com `pip` em ambiente virtual Python 3.12/3.13:
```bash
pip install -r requirements.txt
```

### 5.2. Executar o Notebook-Relatório (`BioPose_Notebook.ipynb`)
Como `data/processed/biopose_dataset.pt` já está incluído no repositório, basta abrir `BioPose_Notebook.ipynb` no VS Code / JupyterLab / Google Colab e rodar **Restart & Run All**:
```bash
uv run jupyter lab BioPose_Notebook.ipynb
```

### 5.3. Treinar os Modelos via CLI (opcional)
```bash
# Modelos 1 e 2 (Baseline MLP + BiGRU)
uv run python -m src.train_baselines --dataset data/processed/biopose_dataset.pt --models mlp bigru

# Modelo 3 (PoseTransformerEncoder)
uv run python -m src.train_transformer --dataset data/processed/biopose_dataset.pt
```

### 5.4. Executar a Interface Interativa (`app.py`)
```bash
uv run python app.py
```
Acesse `http://127.0.0.1:7860` no navegador, selecione um checkpoint `.pt` em `models/` (`temporal_stats_mlp_best.pt`, `bigru_best.pt` ou `pose_transformer_best.pt`), envie um vídeo inédito (ou use a webcam) e clique em **Analisar Execução**.

### 5.5. Rodar os Testes Automatizados
```bash
uv run pytest -q
```

### 5.6. Reconstruir o Dataset do Zero a partir do Mendeley (opcional)
1. Baixe `Dataset Exercise-wise.zip` em https://data.mendeley.com/datasets/kgbb3yn47p.
2. Filtre os 3 exercícios preservando os IDs de sujeito e 2 sujeitos de demo:
   ```bash
   uv run python -m src.prepare_mendeley --source "Dataset Exercise-wise.zip" --clean-raw
   ```
3. Extraia os keypoints localmente (`--only-extract-poses`) ou em GPU usando `colab/extract_biopose_dataset_colab.ipynb`.

---

## 6. Equipe e Divisão de Responsabilidades

- **P1 — Matheus:** Extração de pose (`src/pose_extractor.py`), arquitetura e treino do `PoseTransformerEncoder` (`src/architectures.py`, `src/train_transformer.py`), motor de inferência em vídeo (`src/video_inference.py`) e Seções 1, 2, 3, 7 e 9 do Notebook.
- **P2 — Maria Clara:** Preparação/extração do dataset Mendeley (`src/prepare_mendeley.py`, `colab/extract_biopose_dataset_colab.ipynb`, `biopose_dataset.pt`), implementação e treino de `TemporalStatsMLP` e `BiGRUClassifier` (`src/architectures.py`, `src/train_baselines.py`), Seções 4 (EDA) e 6 do Notebook e `README.md`.
- **P3 — Daniel:** Data Augmentation temporal e ablação (`src/augmentation.py`), avaliação comparativa/matriz de confusão/casos de falha (`src/evaluation.py`), interface Gradio (`app.py`), Seções 5 e 8 do Notebook e `slides.pdf`.

---

## 7. Referência do Dataset e Licença

- **Dataset:** Prashanth, D. S., Kamath, P., Bhandary, R., Pai, S. A., PN, P., P, A., & Mashetty, A. (2026). *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels* (Version 3). Mendeley Data. `https://doi.org/10.17632/kgbb3yn47p` (CC BY 4.0).
- **Código:** Distribuído sob a licença [MIT](LICENSE).
