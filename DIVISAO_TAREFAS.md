# BioPose — Divisão Paralela, Combinável e Equilibrada (P1, P2, P3 até o Dia 14)

> **Regra de Ouro do Projeto:**
> 1. **Todos colocam a mão em todas as stacks:** $P_1$, $P_2$ e $P_3$ desenvolvem código em **ML/Deep Learning (Modelo 1 e Modelo 2)**, **API de Privacidade**, **IA Agêntica (Áudio/Texto + Personal Trainer)**, **Bancos (Relacional + RAG)**, **Frontend (Área do Aluno + Área do Professor)** e **Deploy (Redução ONNX + Ray Serve + Azure)** com **pesos estritamente iguais**.
> 2. **1 Líder Técnico (Fiscalizador) por Stack:** Enquanto todos codificam em tudo, cada integrante fiscaliza o padrão arquitetural de uma grande stack (**ML**, **Backend/Infra**, **Frontend/Agêntico**).
> 3. **100% Paralelizável e Combinável:** Cada integrante treina e constrói módulos independentes (ex.: $P_1$ treina Agachamento, $P_2$ treina Rosca Direta, $P_3$ treina Desenvolvimento/Flexão) seguindo o mesmo contrato de tensores e APIs para **fundir os pesos e serviços em um sistema único ao final**.
> 4. **Anel Cíclico de Review & Test:** Nenhum código entra na `main` sem revisão e teste funcional cruzado ($P_1 \to P_3 \to P_2 \to P_1$).

---

## 1. Governança: Líderes Técnicos de Stack + Anel de Review & Test

### 1.1. Líderes Técnicos (Fiscalizadores de Padrão)
- **$P_1$ — Líder Técnico de ML & Deep Learning:** Padroniza os tensores de entrada/saída, a arquitetura modular que combina os pesos das redes treinadas em paralelo, as métricas de avaliação e o processo de redução/quantização (ONNX).
- **$P_2$ — Líder Técnico de Backend, Privacidade, Dados & Deploy:** Padroniza a API de remoção de imagens/PII, os schemas do Banco Relacional e RAG, o encapsulamento no **Ray Serve**, o túnel HTTPS e o ambiente **Azure for Students**.
- **$P_3$ — Líder Técnico de Frontend & Experiência Agêntica:** Padroniza os componentes visuais da **Área do Aluno** e **Área do Professor**, a geração de áudio/texto (TTS), o fluxo de aprovação do professor e o Agente Personal Trainer (RAG + integração *Google Calendar / Tasks* se sobrar tempo).

### 1.2. Anel Cíclico de Review & Test (Obrigatório para todo PR)
Nenhum código entra na `main` sem passar por **Code Review + Teste Funcional** do colega designado no anel:

```mermaid
flowchart LR
    P1["P1"] -->|Revisa e Testa| P3["P3"]
    P3 -->|Revisa e Testa| P2["P2"]
    P2 -->|Revisa e Testa| P1["P1"]
```

- **$P_1$** revisa e testa as entregas de **$P_3$**
- **$P_3$** revisa e testa as entregas de **$P_2$**
- **$P_2$** revisa e testa as entregas de **$P_1$**

---

## 2. Como Funciona o Paralelismo e a Fusão dos Pesos (Deep Learning & Ray Serve)

Para que $P_1$, $P_2$ e $P_3$ treinem redes neurais ao mesmo tempo sem depender um do outro e **combinem os pesos ao final**:

1. **Contrato Único de Tensor (Definido no Dia 04):** A API de Privacidade converte qualquer vídeo em uma janela temporal anonimizada $X \in \mathbb{R}^{T \times F}$ (coordenadas normalizadas dos 17 keypoints + velocidades/ângulos, já sem imagem bruta).
2. **Treinamento Paralelo por Cabeça Especialista (*Modular Multi-Head*):**
   - $P_1$ treina `SquatExpertNet` (`squat_weights.pt`);
   - $P_2$ treina `CurlExpertNet` (`curl_weights.pt`) + `ExerciseRouterNet` leve;
   - $P_3$ treina `PressExpertNet` (`press_weights.pt`).
3. **Combinação Direta no Modelo Final (`UnifiedBioPoseModel1`):** Como as três sub-redes compartilham exatamente a mesma assinatura de entrada $X$ e saída (a **Matriz Numérica Padronizada de Acurácia/Erro**), o módulo `UnifiedBioPoseModel1` carrega os pesos das 3 cabeças em paralelo (`load_state_dict`), exporta para **ONNX quantizado (INT8/FP16)** mantendo as métricas originais e sobe encapsulado no **Ray Serve**. O mesmo princípio modular se aplica ao **Modelo 2** (submódulos de Progressão/IMC + Divisão Semanal + Orquestração Agêntica).

---

## 3. Visão por Integrante — Fatias Verticais Completas ($P_1$, $P_2$, $P_3$)

### $P_1$ — Fatia Vertical 1 (Líder Fiscalizador de ML & Otimização)
**Revisa e testa:** entregas de **$P_3$**

| Esfera | O que $P_1$ desenvolve na prática |
| :--- | :--- |
| **Coleta & API de Privacidade** | • Coleta e rotula vídeos de **Agachamento** (execução correta, desvios e *roubo*).<br>• Implementa na API de Privacidade a extração em memória com `YOLO11n-pose`, normalização invariante de keypoints e **descarte imediato da imagem bruta** (zero persistência de imagem). |
| **Modelo 1 (CV + DL Biomecânico)** | • Treina a rede `SquatExpertNet` (PyTorch) + cálculo vetorial ($\arccos$) e anti-roubo do **Agachamento**, gerando a matriz numérica de erro.<br>• Cria a classe `UnifiedBioPoseModel1` que **combina os pesos** treinados por $P_1$, $P_2$ e $P_3$ em um grafo único. |
| **Modelo 2 (DL Treino) & Agentes** | • Treina/implementa o submódulo DL de **Divisão Muscular Semanal** (4–7 exercícios/dia compatíveis com ABC, ABCD, Upper/Lower).<br>• Implementa o serviço **TTS (geração de áudio/voz)** + texto humanizado para o Aluno no Modelo 1. |
| **Bancos (Relacional + RAG)** | • Modela a tabela relacional de **Séries & Matrizes Numéricas de Erro**.<br>• Estrutura e indexa no **RAG** os documentos de biomecânica articular, desvios posturais e correções técnicas. |
| **Deploy, Redução & Azure** | • Executa a **redução/quantização ONNX (INT8/FP16)** do Modelo 1 combinado, documentando acurácia/F1 e latência antes vs. depois.<br>• Encapsula o `BiomechanicsModel1Deployment` no **Ray Serve** para rodar na VM da **Azure**. |
| **Frontend (Aluno & Professor)** | • **Área do Aluno:** Captura da câmera do celular via HTTPS (`getUserMedia`), `<canvas>` do esqueleto ao vivo (verde/vermelho), contagem silenciosa quando correto e player de **áudio TTS/texto** quando errado.<br>• **Área do Professor:** Card ao vivo com telemetria angular instantânea do aluno em execução. |

---

### $P_2$ — Fatia Vertical 2 (Líder Fiscalizador de Backend, Dados & Deploy)
**Revisa e testa:** entregas de **$P_1$**

| Esfera | O que $P_2$ desenvolve na prática |
| :--- | :--- |
| **Coleta & API de Privacidade** | • Coleta e rotula vídeos de **Rosca Direta** (execução correta, falta de amplitude e *roubo* de ombro/tronco).<br>• Cria o middleware FastAPI de **anonimização de dados sensíveis (PII)** (`student_hash`, limpeza de metadados/headers e bloqueio de payload sensível). |
| **Modelo 1 (CV + DL Biomecânico)** | • Treina a rede `CurlExpertNet` (PyTorch) + regras vetoriais/histerese e anti-roubo da **Rosca Direta**, emitindo a matriz numérica padronizada.<br>• Treina o `ExerciseRouterNet` leve para reconhecimento automático do exercício quando os pesos forem combinados. |
| **Modelo 2 (DL Treino) & Agentes** | • Treina o submódulo DL de **Progressão de Carga e Volume** (baseado no histórico de matrizes de erro + IMC) e implementa a regra obrigatória de **calibração por faixa de IMC** (`<18,5`, `18,5–24,9`, `25–29,9`, `>=30`).<br>• Cria a cadeia LLM que traduz a matriz numérica do Modelo 1 na **versão técnica para o Professor**.<br>• *(Se sobrar tempo)* Cria as *tools* agênticas de **Google Calendar** (`list_events`, `update_event`, `create_event`) e **Google Tasks** (`create_task` com subtarefas `  - [Treino X]` e trava `concordo`/`gengar`). |
| **Bancos (Relacional + RAG)** | • Sobe a infraestrutura do **Banco Relacional + Banco Vetorial (RAG)**.<br>• Modela as tabelas relacionais de **Alunos Anonimizados, Histórico de IMC e Alertas do Professor** + serviço de busca semântica RAG. |
| **Deploy, Redução & Azure** | • Provisiona a VM na **Azure for Students** com **Auto-Shutdown**, configura o **Túnel HTTPS** (`cloudflared`/`ngrok`) para liberar câmera no celular e encapsula o `PrivacyGatewayDeployment` + WebSocket no **Ray Serve**. |
| **Frontend (Aluno & Professor)** | • **Área do Aluno:** Cliente WebSocket com controle de FPS, modo fallback (vídeo gravado), cadastro/verificação de **IMC** e visualização da **Ficha de Treino Aprovada**.<br>• **Área do Professor:** Painel em tempo real de **Alertas Técnicos do Horário** (destacando alunos com erro/dificuldade para intervenção). |

---

### $P_3$ — Fatia Vertical 3 (Líder Fiscalizador de Frontend & Experiência Agêntica)
**Revisa e testa:** entregas de **$P_2$**

| Esfera | O que $P_3$ desenvolve na prática |
| :--- | :--- |
| **Coleta & API de Privacidade** | • Coleta e rotula vídeos de **Desenvolvimento/Flexão** (execução correta, desalinhamento de coluna/cotovelo e *roubo*).<br>• Implementa sanitização de privacidade no cliente (Web/Mobile), aviso LGPD e testes automatizados garantindo que nenhuma imagem ou PII vaze nos logs/banco. |
| **Modelo 1 (CV + DL Biomecânico)** | • Treina a rede `PressExpertNet` (PyTorch) + regras vetoriais de alinhamento do **Desenvolvimento/Flexão**, emitindo a matriz numérica padronizada.<br>• Cria o pipeline de *data augmentation* temporal e a **avaliação unificada** (matriz de confusão e calibração anti-falso-positivo) do modelo combinado. |
| **Modelo 2 (DL Treino) & Agentes** | • Combina os submódulos do **Modelo 2** ($P_1$ Divisão Semanal + $P_2$ Progressão/IMC) e implementa o **Fluxo de Aprovação Humana do Professor** (`pending_approval` -> revisão -> `approved` -> libera na Área do Aluno e, se ativo, dispara sync Calendar/Tasks).<br>• Constrói o **Agente Personal Trainer (RAG)** que tira dúvidas do aluno explicando **por que seguir a sequência**, **objetivo do exercício**, **o que vai ganhar/focar** e **qual músculo pega** (além do controle de *cooldown* de voz do Coach Tempo Real). |
| **Bancos (Relacional + RAG)** | • Modela as tabelas relacionais de **Fichas de Treino, Exercícios Prescritos e Fila de Aprovação do Professor**.<br>• Faz curadoria e indexação no **RAG** da anatomia muscular (agonistas/sinergistas), objetivos de cada exercício e diretrizes por faixa de IMC. |
| **Deploy, Redução & Azure** | • Executa a **redução/quantização ONNX (INT8/FP16)** do Modelo 2, validando manutenção das métricas antes vs. depois.<br>• Encapsula o `WorkoutAndAgentsDeployment` no **Ray Serve** e fecha o `Dockerfile` / `docker-compose` unificado para deploy na **Azure**. |
| **Frontend (Aluno & Professor)** | • **Área do Aluno:** Interface de chat/áudio com o **Agente Personal Trainer** para tirar dúvidas sobre sequência, foco e músculos trabalhados + layout responsivo mobile-first.<br>• **Área do Professor:** **Tela de Fila de Aprovação e Edição de Treinos** (revisar sugestão do Modelo 2, ajustar séries/cargas e clicar em **Aprovar para o Aluno**). |

---

## 4. Matriz Consolidada por Escopo (Prova de Equilíbrio e Fusão Final)

| Item do Escopo | Entrega de $P_1$ | Entrega de $P_2$ | Entrega de $P_3$ | Fusão Final & Fiscalizador |
| :--- | :--- | :--- | :--- | :--- |
| **1. Coleta de Dados** | Vídeos + labels de **Agachamento** | Vídeos + labels de **Rosca Direta** | Vídeos + labels de **Desenv./Flexão** + *Augmentation* | Dataset unificado no mesmo formato de tensores (**Fiscal: $P_1$**) |
| **2. API de Privacidade** | Extração YOLO em RAM + descarte imediato da imagem | Middleware FastAPI de anonimização PII (`student_hash`) | Sanitização no cliente + testes anti-vazamento | Pipeline único Privacy-by-Design antes dos modelos (**Fiscal: $P_2$**) |
| **3. Modelo 1 (DL + Anti-Roubo)** | `SquatExpertNet` + montador `UnifiedBioPoseModel1` | `CurlExpertNet` + `ExerciseRouterNet` | `PressExpertNet` + avaliação da rede combinada | Pesos acoplados em um único grafo ONNX multi-exercício (**Fiscal: $P_1$**) |
| **4. Coach Tempo Real (Áudio/Texto + Prof.)** | Geração **Áudio TTS + Texto** humanizado (Aluno) | Tradução LLM da matriz numérica -> **Alerta Técnico (Prof.)** | Controle de silêncio/cooldown + roteamento pro Prof. do horário | Silêncio se correto; áudio pro aluno + alerta pro prof. se errado (**Fiscal: $P_3$**) |
| **5. Modelo 2 (DL + IMC + Aprovação + Personal)** | Submódulo DL de **Divisão Muscular Semanal** (ABC, ABCD, Upper/Lower) | Submódulo DL de **Progressão/Volume** + trava/faixas de **IMC** *(+ Calendar/Tasks se sobrar tempo)* | Fusão Modelo 2 + **Agente Personal (RAG)** + **Trava de Aprovação Prof.** | Gera ficha -> Prof. aprova -> Libera ao Aluno + Tira-dúvidas *(+ Sync opcional)* (**Fiscal: $P_3$**) |
| **6. Bancos Relacional & RAG** | Tabela Séries/Erros + RAG Biomecânica/Correções | Setup DBs + Tabela Alunos/IMC/Alertas + motor de busca RAG | Tabela Treinos/Aprovações + RAG Músculos/Hipertrofia | Camada de persistência única Relacional + Vetorial (**Fiscal: $P_2$**) |
| **7. Frontend (Aluno & Professor)** | **Aluno:** Câmera HTTPS, Canvas e TTS \| **Prof:** Card telemetria | **Aluno:** Controles, IMC e Ficha \| **Prof:** Painel Alertas Horário | **Aluno:** Chat Personal Trainer \| **Prof:** Fila Aprovação Treino | App Web única com rotas `/aluno` e `/professor` (**Fiscal: $P_3$**) |
| **8. Deploy, Redução ONNX & Azure** | Quantização ONNX Modelo 1 + Deployment Ray Serve M1 | VM Azure + Auto-Shutdown + Túnel HTTPS + Gateway Ray Serve | Quantização ONNX Modelo 2 + Deployment Ray Serve M2 + Docker | Cluster **Ray Serve** completo rodando em Docker na **Azure** (**Fiscal: $P_2$**) |

---

## 5. Cronograma de Execução até o Dia 14

| Período | Fase | Entregas Paralelas ($P_1$, $P_2$, $P_3$) | Review & Test ($P_1 \to P_3 \to P_2 \to P_1$) |
| :--- | :--- | :--- | :--- |
| **Dias 04–05** | **Contratos, Coleta & Privacidade** | • Congelar contratos JSON/Tensores e schemas Relacional + RAG.<br>• **Coleta:** cada $P_n$ grava/rotula seu exercício.<br>• Subir API de Privacidade (descarte de imagens/PII) e VM base na **Azure for Students**. | Anel valida que nenhuma imagem/PII passa pela API e revisa os datasets coletados. |
| **Dias 06–07** | **Treino Paralelo (M1 & M2) + Bancos** | • Cada $P_n$ treina sua cabeça do **Modelo 1** (`Squat`, `Curl`, `Press`) e seu módulo do **Modelo 2**.<br>• Popular **Banco Relacional** e **RAG** (biomecânica + músculos + IMC). | Cada revisor roda o script de treino e valida F1/acurácia isolada do colega e consultas no banco. |
| **Dias 08–09** | **Fusão dos Pesos, Agentes & Frontends** | • **Combinar os pesos** no `UnifiedBioPoseModel1` e acoplar os submódulos do **Modelo 2** ($P_1$ Divisão + $P_2$ Progressão/IMC + $P_3$ Orquestração).<br>• Ativar **TTS (áudio)** ($P_1$) + **alertas técnicos ao professor** ($P_2$) + fluxo **Aprovação do Professor -> Área do Aluno** e Chat tira-dúvidas ($P_3$).<br>• Integrar **Área do Aluno** e **Área do Professor** via Túnel HTTPS local *(e plugar Google Calendar/Tasks caso sobre tempo)*. | Teste cruzado no celular: movimento correto só conta; erro toca áudio no celular e alerta tela do professor; treino só aparece para o aluno após aprovação do professor. |
| **Dias 10–11** | **Redução ONNX, Ray Serve & Azure** | • Quantizar Modelos 1 e 2 para **ONNX (INT8/FP16)** e registrar tabela comparativa de métricas.<br>• Subir todos os `@serve.deployment` no **Ray Serve** via Docker na **Azure** com Túnel HTTPS e **Auto-Shutdown**. | Todos os 3 testam na URL HTTPS da Azure usando o próprio celular (4G/Wi-Fi) e validam latência. |
| **Dias 12–13** | **Estabilização & Plano B** | • *Code freeze* na noite do dia 12.<br>• Gravar vídeos de backup (fallback) dos 3 exercícios.<br>• Ensaio completo da apresentação (todos dominam ML, Back/Ray Serve e Front/Agentes). | Aprovação final do anel de revisão no checklist ponta a ponta. |
| **Dia 14** | **Entrega & Demonstração ao Vivo** | • Demonstração ao vivo: Celular no tripé -> API Privacidade -> Ray Serve Azure -> Áudio Aluno + Alerta Professor -> Sugestão Modelo 2 -> Aprovação Professor -> Ficha Liberada + Dúvidas Musculares *(+ Calendar/Tasks se ativo)*. | — |
