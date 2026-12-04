# BioPose — Proposta Técnica do Projeto

> **Ecossistema inteligente de Biomecânica em Tempo Real e Personal Trainer Agêntico com Privacidade por Design, Deep Learning Modular Combinável, Áudio/Texto (TTS), Google Calendar/Tasks, Ray Serve e Microsoft Azure (Conta Estudante).**

---

## 1. Problema Real e Motivação

Em academias de musculação, a alta proporção entre alunos e professores de salão impede o acompanhamento contínuo de cada série executada. Como consequência:
- **Execução incorreta e compensações ("roubo")** — como falta de amplitude, valgo dinâmico de joelho, impulso de ombro/tronco ou desalinhamento da coluna — passam despercebidas, aumentando o risco de lesões;
- **Prescrição desconectada da prática** — fichas de treino costumam ser estáticas, sem considerar a qualidade biomecânica recente, o **IMC atual** do aluno ou sua rotina real de horários;
- **Falta de clareza para o aluno** — muitos executam exercícios sem entender o porquê da sequência, o foco biomecânico ou quais músculos estão sendo trabalhados.

O **BioPose** resolve esses três gargalos integrando visão computacional privada, dois pipelines de **Deep Learning**, **IA Agêntica multimodal (áudio/texto)** e supervisão humana do professor (**Human-in-the-Loop**).

---

## 2. Escopo da Entrega (MVP até o Dia 14)

### 2.1. Exercícios Monitorados (Desenvolvimento Paralelo e Combinável)
1. **Agachamento Livre (*Squat*)**: Ângulo de joelho, flexão de quadril, inclinação do tronco e profundidade.
2. **Rosca Direta (*Bicep Curl*)**: Ângulo do cotovelo, estabilidade do ombro (detecção de impulso/"roubo") e amplitude completa.
3. **Desenvolvimento ou Flexão (*Shoulder Press / Push-up*)**: Alinhamento articular de cotovelo, ombro e coluna.

### 2.2. Pilares Obrigatórios do Escopo
1. **API de Privacidade e Normalização (LGPD / Privacy-by-Design):** Remove imediatamente imagens brutas e dados sensíveis (PII) dos alunos na borda/entrada da API, convertendo o frame apenas em vetores normalizados de keypoints $(x, y, \text{conf})$ e identificadores anonimizados (`student_hash`). Nenhuma foto ou vídeo do aluno é salvo no banco.
2. **Modelo 1 — Análise Biomecânica (YOLO-pose + Deep Learning Combinável + Coach Áudio/Texto):**
   - **Execução Correta:** O sistema permanece em silêncio (não interrompe o aluno), apenas contabiliza as repetições válidas e monitora tentativas de *roubo* (impulso/compensação).
   - **Execução Incorreta / Dificuldade:** Os keypoints normalizados passam por uma rede de **Deep Learning** que avalia a acurácia do movimento, identifica a falha articular e gera uma **matriz/análise numérica estruturada**.
   - **Tradução Dupla via LLM/Agente:** Recebe a matriz numérica e gera duas saídas simultâneas:
     - **Versão Aluno (Áudio TTS + Texto no HUD):** Orientação direta e humanizada para corrigir carga, movimento ou postura na hora;
     - **Versão Professor (Alerta Técnico):** Diagnóstico objetivo enviado ao painel do professor daquele horário para intervenção presencial.
3. **Modelo 2 — Prescrição de Treino (Deep Learning + Agente Personal Trainer + Aprovação do Professor):**
   - Analisa o treino atual/histórico biomecânico + **IMC obrigatório** do aluno para gerar o próximo treino/divisão semanal;
   - **Trava de Aprovação Humana:** O treino gerado vai primeiro para a **Área do Professor** (`pending_approval`). Somente após o professor aprovar (`approved`), a ficha é liberada na **Área do Aluno** *(e, se sobrar tempo no cronograma, sincronizada automaticamente com **Google Calendar** e **Google Tasks**)*;
   - **Agente Personal Trainer (RAG):** Tira dúvidas do aluno em linguagem natural (texto/áudio), explicando **por que seguir aquela sequência**, **qual o objetivo de cada exercício**, **o que ele vai ganhar/focar** e **quais músculos são recrutados**.
4. **Bancos de Dados (Relacional + RAG):**
   - **Relacional (PostgreSQL / SQLite):** Séries anonimizadas, matrizes numéricas de erro, alertas ao professor, histórico de IMC e fila de aprovação de treinos.
   - **Vetorial / RAG:** Base científica e técnica de cinesiologia, biomecânica, grupos musculares e diretrizes de prescrição por IMC.
5. **Frontend Duplo (Web Responsivo + Túnel HTTPS para Celular):**
   - **Área do Aluno:** Captura da câmera do celular via túnel HTTPS (`getUserMedia`), HUD ao vivo, alertas em áudio/texto, ficha aprovada e chat com o Agente Personal Trainer.
   - **Área do Professor:** Painel ao vivo de alertas técnicos dos alunos em treino no horário + fila para revisar, ajustar e aprovar os treinos gerados pelo Modelo 2.
6. **Deploy Escalável e Redução de Modelos (Ray Serve + Azure for Students):**
   - Encapsulamento dos modelos e APIs com **Ray Serve** (`@serve.deployment`), redução/quantização dos modelos (**ONNX INT8/FP16**) mantendo altas métricas de acurácia/F1 e hospedagem em VM na **Microsoft Azure (Conta Estudante)** com túnel HTTPS (`cloudflared` / `ngrok`).

---

## 3. Arquitetura Detalhada do Sistema

```mermaid
flowchart TB
    subgraph Front["Frontend Web Responsivo (Túnel HTTPS)"]
        FA["Área do Aluno (Mobile/Web)<br/>Câmera HTTPS, HUD, Áudio TTS, Treino Aprovado & Dúvidas"]
        FP["Área do Professor (Dashboard)<br/>Alertas Técnicos do Horário & Aprovação de Treinos"]
    end

    subgraph Priv["Camada de Privacidade"]
        API_P["API de Normalização & Anonimização<br/>Extrai Keypoints + Descarta Imagens e PII"]
    end

    subgraph Ray["Cluster Ray Serve (Docker na Azure for Students)"]
        M1["Modelo 1: YOLO-pose + Rede DL Multi-Head (ONNX)<br/>Squat Head + Curl Head + Press Head -> Matriz Numérica"]
        AG_RT["Agente Coach Tempo Real (LLM + TTS)<br/>Traduz Matriz -> Áudio Aluno & Técnico Professor"]
        M2["Modelo 2: DL Modular de Treino (ONNX)<br/>Divisão Semanal + Progressão/Volume + Regras de IMC"]
        AG_PT["Agente Personal Trainer (RAG + Tools)<br/>Explicação Muscular (+ Calendar & Tasks opcional)"]
    end

    subgraph DBs["Camada de Dados"]
        REL[("Banco Relacional<br/>Séries, Alertas, IMC, Treinos & Status Aprovação")]
        RAG[("Banco Vetorial (RAG)<br/>Biomecânica, Anatomia Muscular & Protocolos")]
    end

    FA -->|Frame em memória via HTTPS| API_P
    API_P -->|Vetor Normalizado + student_hash| M1
    M1 -->|Se Correto: Contagem + Anti-Roubo| FA
    M1 -->|Se Errado: Matriz Numérica| AG_RT
    AG_RT -->|Áudio TTS + Texto Curto| FA
    AG_RT -->|Alerta Técnico Detalhado| FP
    M1 --> REL
    REL --> M2
    M2 -->|Ficha Gerada (pending_approval)| REL
    REL -->|Fila de Revisão| FP
    FP -->|Professor Aprova| REL
    REL -->|Libera Ficha + Dispara Sync| AG_PT
    AG_PT -.->|Sync Opcional (se sobrar tempo)| EXT["Google Calendar & Google Tasks"]
    AG_PT -->|Ficha Aprovada| FA
    FA <-->|Tira Dúvidas (Sequência, Foco, Músculos)| AG_PT
    AG_PT <--> RAG
```

---

## 4. Especificação dos Modelos e Regras de Negócio

### 4.1. Arquitetura Paralela e Combinável de Deep Learning (Modelo 1 e Modelo 2)
Para permitir treinamento paralelo entre os 3 integrantes e **fusão direta dos pesos no modelo final**:
- **Backbone Padronizado de Sequência:** A API de Privacidade entrega tensores normalizados de dimensão fixa $(T \times F)$, invariantes à escala/posição da câmera e sem imagem bruta.
- **Cabeças Especialistas Combináveis (*Modular Multi-Head Network*):** Cada exercício possui um submódulo PyTorch independente (`SquatExpert`, `CurlExpert`, `PressExpert`) com o mesmo contrato de entrada e saída. Ao final do treinamento individual, os pesos (`state_dict` / grafos ONNX) são acoplados a um **Roteador/Classificador de Exercício** formando uma única rede combinada servida no **Ray Serve**.
- **Saída do Modelo 1 (Matriz Numérica de Acurácia/Erro):**
  - `accuracy_score` ($0.0$ a $1.0$), `cheat_probability` (probabilidade de roubo/impulso), vetor de erro por articulação (`knee`, `hip`, `trunk`, `elbow`, `shoulder`) e fase crítica (`eccentric` vs. `concentric`).

### 4.2. Protocolo do Agente Personal Trainer (Modelo 2 + Tira-Dúvidas RAG + Calendar/Tasks Opcional)
O Modelo 2 combina dois submódulos de Deep Learning desenvolvidos em paralelo (**Divisão Muscular Semanal** + **Progressão de Carga/Volume**) com as regras de **IMC** e opera junto ao **Agente Personal Trainer** seguindo este fluxo:

1. **Verificação Obrigatória do IMC (Pré-condição):**
   - Nunca gera um novo set sem o **IMC atual** (ou peso e altura para cálculo) e o foco do aluno (hipertrofia, definição, resistência ou manutenção).
   - **Calibração automática por faixa de IMC:**
     - **Abaixo do peso ($\text{IMC} < 18{,}5$):** Treino resistido de hipertrofia com cargas progressivas, descansos maiores (`90–120s`) e cardio mínimo apenas para aquecimento.
     - **Peso normal ($\text{IMC } 18{,}5\text{ a }24{,}9$):** Equilíbrio entre hipertrofia e força, volume moderado a alto, descansos de `60–90s` e cardio leve opcional.
     - **Sobrepeso ($\text{IMC } 25{,}0\text{ a }29{,}9$):** Treino metabólico e hipertrofia com maior densidade (descansos de `45–60s`), multiarticulares e cardio moderado pós-treino.
     - **Obesidade ($\text{IMC} \ge 30{,}0$):** Foco em segurança articular, exercícios guiados e multiarticulares de baixo impacto, volume controlado, descansos de `60–90s` e cardio de baixo impacto.
2. **Montagem da Divisão Semanal e Aprovação Obrigatória do Professor:**
   - Gera divisão compatível com a rotina semanal do aluno (ABC, ABCD, ABCDE ou Upper/Lower), com **4 a 7 exercícios por dia** (nome, séries, repetições, descanso e justificativa pelo IMC + histórico biomecânico).
   - Envia para a **Área do Professor** (`pending_approval`). Somente após o professor aprovar (`approved`), a ficha fica visível e liberada na **Área do Aluno**.
3. **Tutoria e Tira-Dúvidas (RAG — Obrigatório):**
   - Explica ao aluno o motivo da ordem dos exercícios, o objetivo biomecânico, os ganhos esperados e quais músculos principais e sinergistas são ativados.
4. **Extensão de Sincronização Externa — Google Calendar & Google Tasks *(Se Sobrar Tempo)*:**
   - **Consulta ao Google Calendar (`calendar:list_events`):** Identifica blocos já reservados na semana ("Gym", "Academia", "Treino"), respeitando dias e horários existentes sem duplicar eventos (perguntando antes se faltar algum dia).
   - **Atualização Pós-Aprovação no Calendar:** Atualiza/cria os eventos (`calendar:update_event` / `calendar:create_event` com título `Treino A - Grupo Muscular` e descrição completa + IMC de referência).
   - **Criação no Google Tasks (`tasks_tool_agent:create_task` — nunca no Google Keep):**
     - **Tarefa-mãe do dia:** `Treino A - Peito e Triceps` com checklist na descrição;
     - **Subtarefas dos exercícios (mesma data):** prefixo hierárquico `  - [Treino A] Supino Reto com Barra - 4x8-10 (90s)` (orientando o usuário caso queira recuar visualmente no app).
   - **Trava de Segurança para Exclusão:** Caso o usuário peça para apagar treinos/tarefas antigas, exige confirmação explícita com a palavra-chave `concordo` ou `gengar`.

---

## 5. Estratégia de Redução de Modelos, Ray Serve e Azure for Students

1. **Encapsulamento com Ray Serve:**
   - `PrivacyIngressDeployment`: recebe o stream, extrai keypoints e descarta a imagem em RAM;
   - `BiomechanicsModel1Deployment`: executa o modelo combinado ONNX (roteador + cabeças dos 3 exercícios) e retorna contagem ou matriz numérica;
   - `WorkoutModel2AndAgentsDeployment`: orquestra Modelo 2, RAG, TTS e integrações Calendar/Tasks.
2. **Redução e Otimização de Modelos:**
   - Conversão de PyTorch (`.pt`) para **ONNX** seguida de **quantização dinâmica INT8 / FP16** e poda leve;
   - Relatório comparativo obrigatório (**Tamanho em MB, Latência em CPU ms/frame e F1-Score/Acurácia antes vs. depois**) comprovando manutenção das métricas em VM CPU da conta **Azure for Students** (`Standard_D4s_v3` / `Standard_B4ms` com *Auto-Shutdown*).
3. **Acesso Mobile via Túnel HTTPS:**
   - Exposição segura via `cloudflared` ou `ngrok` para permitir abertura direta no navegador do celular do aluno com acesso à câmera em tempo real.
