# Sentinela 4.0 — Previsão de Falhas em Máquinas Industriais

> Pipeline de Ciência de Dados ponta a ponta para prever quebras mecânicas a partir de dados de sensores, desenvolvido como Projeto Avaliativo do Módulo 1 de **Desenvolvimento de IA para Análise Preditiva [T6]**.

**Autor:** _Juan Diego_
**Vídeo de apresentação:** [Assistir no Google Drive](https://drive.google.com/file/d/1u88C5Jk8zaE1Z8FORqQgyV9zFmxV6Ioz/view?usp=sharing)

---

## Problema

Um parque fabril monitorado por sensores sofre paradas não planejadas quando um equipamento quebra. O **Sentinela 4.0** usa o histórico de leituras dos sensores (temperaturas, rotação, torque e desgaste da ferramenta) para **classificar se uma máquina está em condição de falha**, permitindo que a manutenção aja antes da parada da linha.

- **Variável alvo:** `falha_maquina` → `1` = falha, `0` = funcionamento normal
- **Base:** 10.000 registros, 14 colunas, com apenas **3,39% de falhas** (base fortemente desbalanceada)

## Resultado principal

| Modelo | Acurácia no teste | Recall (Falha = 1) |
|---|---|---|
| KNN (K = 5) | 89,95% | 70,6% |
| **Árvore de Decisão (max_depth = 7)** ✅ | **92,40%** | **70,6%** |
| Baseline: sempre "sem falha" | 96,60% | 0% |

**Modelo recomendado: Árvore de Decisão com `max_depth = 7`.** Ela teve a maior acurácia no teste entre os modelos treinados, sem overfitting (treino ≈ teste), e detecta ≈ 7 em cada 10 falhas reais. O baseline tem acurácia maior porque nunca prevê falha, o que o torna inútil para manutenção preditiva. A discussão completa está na Fase 7 do notebook.

## Pipeline

```mermaid
flowchart LR
    A[CSV de sensores] --> B[1. EDA]
    B --> C[2. Data Prep<br/>duplicados, nulos, outliers]
    C --> D[3. Feature Engineering<br/>potencia = rpm x torque]
    D --> E[4. Split 80/20 stratify<br/>+ SMOTE só no treino]
    E --> F[5. StandardScaler<br/>só para o KNN]
    F --> G[6. Ajuste de K e max_depth<br/>treino x teste]
    G --> H[7. Acurácia final<br/>+ veredito]
```

| Fase | O que foi feito | Principais decisões |
|---|---|---|
| 1. EDA | Dimensões, tipos, `.describe()`, histogramas, gráfico do alvo, mapa de correlação de Pearson | Identificados 500 nulos por sensor, desbalanceamento de 28,5:1 e rotação × torque com r = −0,87 |
| 2. Data Prep | Checagem de duplicados com os identificadores, imputação, boxplots | 0 duplicados reais (os 185 "duplicados" sem ID são falsos, causados por linhas nulas). **Média** para variáveis simétricas, **mediana** para a rotação (assimetria ≈ 2,0). Outliers **mantidos**, pois o torque extremo tem 70% de taxa de falha |
| 3. Feature Engineering | `potencia = velocidade_rotacao_rpm * torque_nm` | Proporcional à potência mecânica real. Os valores extremos têm ≈ 80% de falhas |
| 4. Divisão e Balanceamento | X sem IDs e sem colunas `falha_*` (evita vazamento), `tipo` com codificação ordinal, split 80/20 `stratify=y`, SMOTE só no treino | Ordinal L=0 < M=1 < H=2 preserva a hierarquia de qualidade |
| 5. Escalonamento | `StandardScaler` nas variáveis contínuas apenas para o KNN (`fit_transform` treino / `transform` teste) | A árvore não usa distâncias, por isso é imune à escala |
| 6. Ajuste de parâmetros | KNN com K ∈ {3, 5, 7, 9, 15}; Árvore com max_depth ∈ {3, 5, 7, 10, None} | Overfitting em K = 3 e em max_depth = None. Configurações estáveis: K = 5 e max_depth = 7 |
| 7. Avaliação | Acurácia no teste, comparação com o baseline, matriz de confusão e recall | Árvore (max_depth = 7) é o modelo adotado |

## Tecnologias

- **Python 3.11+**
- **pandas / NumPy**: manipulação dos dados
- **Matplotlib / Seaborn**: visualizações
- **scikit-learn**: `train_test_split`, `StandardScaler`, `KNeighborsClassifier`, `DecisionTreeClassifier`, métricas
- **imbalanced-learn**: `SMOTE`
- **Jupyter Notebook**
- **Git / GitHub**: versionamento com `main`, `develop` e feature branches

## Estrutura do repositório

```
.
├── data/
│   └── manutencao_preditiva.csv     # base de dados (lida com caminho relativo)
├── manutencao_preditiva.ipynb        # notebook principal com as 7 fases
├── requirements.txt                  # dependências com versões
├── .gitignore
└── README.md
```

## Como executar

```bash
# 1. Clone o repositório
git clone https://github.com/<seu-usuario>/<nome-do-repositorio>.git
cd <nome-do-repositorio>

# 2. (Opcional, recomendado) Crie um ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Abra o notebook
jupyter notebook manutencao_preditiva.ipynb
```

No Jupyter, use **Kernel → Restart & Run All**. Todos os caminhos são relativos e as sementes aleatórias são fixas (`random_state=42`), então os resultados se repetem em qualquer máquina.

## Organização do trabalho (Git Flow)

- `main`: versão final e estável do projeto
- `develop`: integração das funcionalidades durante o desenvolvimento
- Uma feature branch por fase, criada a partir da `develop` e integrada via Pull Request:
  - `feature/eda`
  - `feature/data-prep`
  - `feature/feature-engineering`
  - `feature/divisao-balanceamento`
  - `feature/escalonamento`
  - `feature/ajuste-parametros`
  - `feature/avaliacao-final`
  - `feature/documentacao`

## Melhorias futuras

- **Avaliar com métricas adequadas a dados desbalanceados**: precisão, recall, F1-score, ROC-AUC e PR-AUC, em vez de apenas acurácia.
- **Ajustar o limiar de decisão** de acordo com o custo real de uma parada não planejada versus o de uma inspeção preventiva.
- **Validação cruzada estratificada** (`StratifiedKFold` + `GridSearchCV`) para escolher os hiperparâmetros sem depender de uma única divisão de teste.
- **`Pipeline` do scikit-learn/imblearn** para que imputação, codificação, escalonamento e SMOTE sejam ajustados só no treino dentro de cada fold. No projeto atual a imputação foi feita antes da divisão, seguindo a ordem das fases pedida.
- **Testar outros modelos**, como Random Forest e Gradient Boosting (XGBoost/LightGBM).
- **Novas features**, como a diferença entre temperatura de processo e do ar (ligada às falhas por dissipação de calor).
- **Disponibilizar o modelo** em uma API ou painel para uso pela equipe de manutenção.
