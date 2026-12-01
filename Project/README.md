# MO433 — Destilação de Representações Não Supervisionadas em Modelos Pequenos
*(Distilling Unsupervised Representations into Small Models)*

**Disciplina:** MO433 — Aprendizado Não Supervisionado (IC / UNICAMP)  
**Docente:** Prof. Dr. Alexandre X. Falcão  
**Dataset Principal:** EuroSAT ($64 \times 64$ RGB, 27.000 imagens de satélite em 10 classes — sem sobreposição com o ImageNet-1k)  
**Hardware Utilizado nos Experimentos:** Apple M3 Pro GPU (`mps`, 18 GB de memória unificada) — *código compatível automaticamente com `cuda` (Linux/Windows), `mps` (macOS Apple Silicon) e `cpu`.*

---

## 1. Visão Geral Experimental

Este diretório implementa de ponta a ponta o protocolo experimental controlado da disciplina MO433 para testar a **Hipótese do Crossover**: investigar quando **destilar um Vision Transformer auto-supervisionado congelado** (**Linha C**: DINO ViT-S/16 $\to$ ConvNet) supera **treinar a mesma ConvNet diretamente do zero** (**Linha B**: VICReg), sob o mesmo número de épocas, passos de otimização, tamanho de lote e otimizador.

| Linha | Configuração | Papel Experimental | Protocolo de Sementes |
| :---: | :--- | :--- | :--- |
| **A** | **Estudante Aleatório** | Baseline sem pré-treino (`BatchNorm` fixo em `eval()`) | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **B** | **Estudante Direto (VICReg)** | Treino auto-supervisionado do zero sem rótulos | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **C** | **Estudante Destilado** | Destilação por perda de cosseno a partir do Professor ViT congelado | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **D** | **Professor DINO ViT-S/16** | Teto de desempenho e referência de custo computacional | Checkpoint público congelado (`eval()`) |

### Família de Arquiteturas Estudante (Design Próprio — `src/models.py`)
- **Stem adaptado à resolução $64 \times 64$:** Convolução $3 \times 3$ com `stride=1` sem *max-pooling* inicial, preservando detalhes espaciais finos de sensoriamento remoto.
- **Backbone Residual:** 17 camadas convolucionais $3 \times 3$ (campo receptivo teórico exato de $109 \times 109$ pixels antes do *pooling* global) distribuídas no stem e em 4 estágios progressivos ($64 \to 64 \to 32 \to 16 \to 8$), `BatchNorm2d`, ativação `GELU` e *Global Average Pooling* (sem cabeçalho de classificação).
- **Regra Única de Escala (Largura $2\times$):**
  - **$S_{\text{small}}$ (`base_channels=20`, `fp32`):** `1,093M` parâmetros | `437,0M` FLOPs/img | `16,30 ms` (`batch=64`) | `feat_dim=160`
  - **$S_{\text{large}}$ (`base_channels=40`, `fp32`):** `4,365M` parâmetros | `1.739,0M` FLOPs/img | `42,19 ms` (`batch=64`) | `feat_dim=320`
  - **Professor DINO ViT-S/16 (`224x224`, `fp16`):** `21,666M` parâmetros | `8.481,7M` FLOPs/img* | `182,24 ms` (`batch=64`) | `feat_dim=384`

*\*Contagem de FLOPs obtida via `FlopCounterMode` no backend `mps` (em CPU pura, a decomposição interna da atenção reporta `9.197,0M` para o ViT, mantendo exatamente `437,0M` e `1.739,0M` nas ConvNets estudantes).*

---

## 2. Estrutura do Diretório

```text
Project/
├── environment.yml             # Especificação Conda completa para criar o ambiente mo433 do zero
├── requirements.txt            # Dependências Python para instalação direta via pip / venv
├── src/
│   ├── dataset.py              # Splits determinísticos sem vazamento (EuroSAT), subsets estratificados e GPUSSLTransform
│   ├── models.py               # Família StudentConvNet (S_small, S_large), projetores VICReg/Destilação e DINO TeacherWrapper
│   ├── train.py                # Treinamento pareado Linha B (VICReg) e Linha C (Destilação por Cosseno)
│   ├── probes.py               # Extração determinística, L2 + StandardScaler, CV congelada de SVM, k-NN, SVM Linear/RBF, k-Means e t-SNE/UMAP
│   └── utils.py                # Sementes, contagem de parâmetros, FLOPs (FlopCounterMode) e latência sincronizada
├── run_data_and_baselines.py   # Etapa 1: Download EuroSAT, splits, Sanity Check do Professor (D), Baseline Aleatório (A) e Throughput
├── run_experiments.py          # Etapa 2: Orquestrador retomável dos 20 treinamentos (Ablação 50% + Comparação Principal 100%)
├── run_probing_and_plots.py    # Etapa 3: Avaliação completa de probes/diagnósticos, tabelas CSV/JSON e figuras vetoriais
├── report/                     # Código-fonte LaTeX editável + PDF compilado do relatório científico
│   ├── main.tex
│   ├── references.bib
│   ├── relatorio_mo433.pdf
│   └── figs/
└── outputs/
    ├── checkpoints/            # Pesos salvos dos 20 backbones treinados (.pt — gerados na Etapa 2)
    ├── features/               # Embeddings determinísticos em cache (.npz — gerados nas Etapas 1 e 2)
    ├── logs/                   # Curvas de perda, tempos de GPU e diagnósticos de colapso (.json)
    └── results/                # Hiperparâmetros congelados da SVM, main_results_table.csv, ablation_results_table.csv e full_summary.json
```

---

## 3. Instalação e Configuração do Ambiente (Passo a Passo do Zero)

Primeiro, clone o repositório (`--depth 1` evita baixar o histórico pesado dos notebooks das aulas anteriores) e entre na pasta `Project/`:

```bash
git clone --depth 1 https://github.com/angelica-oliv/unsupervised-learning.git
cd unsupervised-learning/Project
```

*(Versões exatas utilizadas na execução de referência no Apple M3 Pro: `Python 3.12.14`, `torch 2.13.0`, `torchvision 0.28.0`, `timm 1.0.30`, `lightly 1.5.26`, `scikit-learn 1.9.0`, `numpy 2.5.3` e `threadpoolctl 3.6.0`.)*

Escolha **uma** das três opções abaixo conforme seu gerenciador de pacotes:

### Opção A — Criar o ambiente do zero com Conda (Recomendado)
Cria o ambiente `mo433` com Python 3.12, PyTorch, `lightly`, `timm`, `scikit-learn`, `threadpoolctl`, `umap-learn`, `matplotlib` e o compilador LaTeX `tectonic`:

```bash
conda env create -f environment.yml
conda activate mo433
```
*(Nota para Linux/Windows com GPU NVIDIA: caso o `pip` padrão instale uma build de PyTorch sem a versão específica do seu driver CUDA, instale o PyTorch correspondente ao seu CUDA conforme https://pytorch.org/get-started/locally/ e em seguida rode `pip install -r requirements.txt`.)*

### Opção B — Criar o ambiente do zero com `venv` + `pip` (Sem Conda)
Requer Python $\ge 3.10$ (validado em Python `3.12`):

```bash
python3 -m venv .venv
source .venv/bin/activate        # No Windows: .venv\Scripts\activate
pip install --upgrade pip
# (Opcional em Linux somente-CPU: instale antes a wheel leve sem bibliotecas CUDA de ~19 GB:
#  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
```

### Opção C — Se você já possui o ambiente `mo433` padrão da disciplina
O ambiente base fornecido nas aulas (`../python_environment/`) já inclui PyTorch, `scikit-learn` e `matplotlib`, mas **não** inclui `lightly`, `timm` nem `umap-learn`. Basta ativá-lo e instalar os pacotes adicionais:

```bash
conda activate mo433
pip install "lightly>=1.5.0" "timm>=1.0.0" "umap-learn>=0.5.5" "threadpoolctl>=3.1.0"
```

### Verificação Rápida da Instalação
Confirme que os pacotes e sua GPU (`cuda` ou `mps`) foram reconhecidos:

```bash
python -c "import torch, timm, lightly, sklearn; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

---

## 4. Reprodução Completa de Tabelas, Treinos e Figuras

Com o ambiente ativado dentro da pasta `Project/`, execute os três scripts na ordem abaixo:

```bash
# Etapa 1 (~2–3 min em GPU/MPS; ~45 min em CPU pura):
# Baixa automaticamente o EuroSAT (~90 MB), gera/verifica eurosat_splits.pkl, label_subsets.pkl
# e unlabeled_50pct.pkl, valida o Professor congelado (Linha D), extrai o Baseline Aleatório
# (Linha A) em todas as sementes e mede o Throughput (img/s):
python run_data_and_baselines.py

# Etapa 2 (~8,5 h em Apple M3 Pro; menor em GPUs desktop RTX; impraticável em CPU pura, ~100x mais lenta):
# Executa os 20 treinamentos não supervisionados (10 da ablação a 50% + 10 da comparação
# principal a 100%) para Linha B (VICReg) e Linha C (Destilação) em S_small (3 seeds)
# e S_large (2 seeds), salvando checkpoints e checando colapso a cada modelo finalizado:
python run_experiments.py --epochs 20 --batch_size 128 --mode all
# (Dica apenas para macOS: prefixe com `caffeinate -i python run_experiments.py ...`
#  para impedir que o sistema suspenda a GPU quando a tela apagar.)

# Etapa 3 (~2–5 min em paralelo no M3 Pro; ~15 min com --n_jobs 4 em CPU Linux):
# Seleciona hiperparâmetros da SVM via 5-fold CV apenas na Linha B (S_small, seed=42, 100%),
# congela-os, avalia todos os probes (k-NN, SVM Linear, SVM RBF em 1%, 10%, 50%, 100% x 3 draws)
# + k-Means (NMI/ARI) e regenera todas as tabelas CSV/JSON (outputs/results/) e figuras (report/figs/):
python run_probing_and_plots.py --n_jobs 6
```

> **Notas de Reprodutibilidade, Containers e Cache:**
> - **Execução em Containers Docker:** Caso execute a Etapa 1 dentro de um container Docker, adicione `--shm-size=2g` ao `docker run` (o limite padrão de 64 MB em `/dev/shm` é insuficiente para os workers do benchmark de `DataLoader`).
> - **Validação de Caches e Flag `--force`:** Na Etapa 2, cada checkpoint (`.pt`) é validado contra os metadados completos do respectivo log (`epochs`, `batch_size`, `lr`, `weight_decay`, `variant` e volume não rotulado), regenerando automaticamente as features do modelo caso ele seja retreinado; na Etapa 3, `frozen_svm_hparams.json` armazena o hash SHA-256 das features de origem (`rowB_data100_small_seed42`), reexecutando a validação cruzada automaticamente se o checkpoint mudar. Já os caches de features das Linhas A e D na Etapa 1 (`run_data_and_baselines.py`) verificam apenas a existência dos arquivos `.npz`; passe `--force` em qualquer um dos três scripts para forçar reexecução integral ignorando caches em disco.
> - **Determinismo Numérico (`mps` e BLAS):** Em GPUs NVIDIA (`cuda`), `torch.backends.cudnn.deterministic = True` é ativado automaticamente; em Apple Silicon (`mps`), alguns kernels Metal possuem reduções paralelas não determinísticas em ponto flutuante, podendo gerar variações mínimas entre treinos do zero dentro da faixa de desvio-padrão entre sementes. Nas sondas e no $k$-means (`evaluate_kmeans` e `probe_single_tag`), fixamos `threadpool_limits(limits=1)` por processo para eliminar desvios de arredondamento de ordem $\sim 10^{-3}$ no NMI causados por variações no número de threads BLAS/OpenMP (entre arquiteturas distintas, diferenças residuais de `liblinear`/BLAS na `LinearSVC` ficam em $\le 0,04$ p.p.).
> - **Logs de Tempo de Treino:** Os 20 logs de treinamento versionados em `outputs/logs/row*_seed*.json` foram gravados durante a execução original de 8,5 h (com os campos fixos `lr: 0.001` e `weight_decay: 0.0001` preenchidos retroativamente nos JSONs para validação estrita de cache, e sob a sincronização `mps` pós-*forward* do professor, que contabilizava junto ao *forward* do professor a aumentação de GPU enfileirada imediatamente antes, sem alterar o tempo total por execução); o código atual em `src/train.py` grava ambos os campos diretamente e sincroniza antes e depois do *forward* do professor tanto em `cuda` quanto em `mps`.

### (Opcional) Recompilar o Relatório PDF a partir do LaTeX
Se instalou via `environment.yml` (que inclui `tectonic`) ou possui TeX Live (`pdflatex` + `bibtex`):

```bash
cd report
tectonic main.tex && mv main.pdf relatorio_mo433.pdf
```
