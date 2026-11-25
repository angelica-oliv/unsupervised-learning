# MO433 — Destilação de Representações Não Supervisionadas em Modelos Pequenos
*(Distilling Unsupervised Representations into Small Models)*

**Disciplina:** MO433 — Aprendizado Não Supervisionado (IC / UNICAMP)  
**Docente:** Prof. Dr. Alexandre X. Falcão  
**Dataset Principal:** EuroSAT ($64 \times 64$ RGB, 27.000 imagens de satélite em 10 classes — zero sobreposição com o ImageNet-1k)  
**Hardware Utilizado:** Apple M3 Pro GPU (`mps`, 18 GB de memória unificada)

---

## 1. Visão Geral Experimental

Este repositório implementa de ponta a ponta o protocolo experimental controlado da disciplina MO433 para testar a **Hipótese do Crossover**: investigar quando **destilar um Vision Transformer auto-supervisionado congelado** (**Linha C**: DINO ViT-S/16 $\to$ ConvNet) supera **treinar a mesma ConvNet diretamente do zero** (**Linha B**: VICReg), sob orçamento estritamente pareado de épocas, passos de otimização, tamanho de lote e aumentações de dados.

| Linha | Configuração | Papel Experimental | Protocolo de Sementes |
| :---: | :--- | :--- | :--- |
| **A** | **Estudante Aleatório** | Baseline sem pré-treino (`BatchNorm` fixo em `eval()`) | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **B** | **Estudante Direto (VICReg)** | Treino auto-supervisionado do zero sem rótulos | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **C** | **Estudante Destilado** | Destilação por perda de cosseno a partir do Professor ViT congelado | $S_{\text{small}}$: 3 seeds (`42, 43, 44`)<br>$S_{\text{large}}$: 2 seeds (`42, 43`) |
| **D** | **Professor DINO ViT-S/16** | Teto de desempenho e referência de custo computacional | Checkpoint público congelado (`eval()`) |

### Família de Arquiteturas Estudante (Design Próprio — `src/models.py`)
- **Stem adaptado à resolução $64 \times 64$:** Convolução $3 \times 3$ com `stride=1` sem *max-pooling* inicial (Seção 4.3), preservando texturas espaciais finas de sensoriamento remoto.
- **Backbone Residual:** 4 estágios progressivos ($64 \to 64 \to 32 \to 16 \to 8$) com 2 blocos residuais por estágio, `BatchNorm2d`, ativação `GELU` e *Global Average Pooling* (sem cabeçalho de classificação).
- **Regra Única de Escala (Largura $2\times$):**
  - **$S_{\text{small}}$ (`base_channels=20`):** `1,09M` parâmetros | `437,0M` FLOPs/img | `17,48 ms` (`batch=64`) | `feat_dim=160`
  - **$S_{\text{large}}$ (`base_channels=40`):** `4,37M` parâmetros | `1.739,0M` FLOPs/img | `44,40 ms` (`batch=64`) | `feat_dim=320`
  - **Professor DINO ViT-S/16 (`224x224`, `fp16`):** `21,67M` parâmetros | `8.481,7M` FLOPs/img | `186,67 ms` (`batch=64`) | `feat_dim=384`

---

## 2. Estrutura do Repositório

```text
Project/
├── src/
│   ├── dataset.py              # Splits determinísticos sem vazamento (EuroSAT), subsets estratificados e GPUSSLTransform
│   ├── models.py               # Família StudentConvNet (S_small, S_large), projetores VICReg/Destilação e DINO TeacherWrapper
│   ├── train.py                # Treinamento pareado Linha B (VICReg) e Linha C (Destilação por Cosseno)
│   ├── probes.py               # Extração determinística, L2 + StandardScaler, CV congelada de SVM, k-NN, SVM Linear/RBF, k-Means e t-SNE/UMAP
│   └── utils.py                # Sementes, contagem de parâmetros, FLOPs (FlopCounterMode) e latência sincronizada
├── run_week1_and_2.py          # Fase 1–2: Download EuroSAT, splits, Sanity Check do Professor (D), Baseline Aleatório (A) e Throughput
├── run_experiments.py          # Fase 3: Orquestrador retomável dos 20 treinamentos (Ablação 50% + Comparação Principal 100%)
├── run_probing_and_plots.py    # Fase 4: Avaliação completa de probes/diagnósticos, tabelas CSV/JSON e figuras vetoriais
├── report/                     # Projeto LaTeX editável pronto para Overleaf + PDF compilado (em Português)
│   ├── main.tex
│   ├── references.bib
│   └── figs/
└── outputs/
    ├── checkpoints/            # Pesos salvos dos 20 backbones treinados (.pt)
    ├── features/               # Embeddings determinísticos em cache (.npz)
    ├── logs/                   # Curvas de perda, tempos de GPU e diagnósticos de colapso (.json)
    └── results/                # Hiperparâmetros congelados da SVM, tabela CSV principal e resumo completo (.json)
```

---

## 3. Reprodução Completa do Zero (Comandos Exatos)

Ative o ambiente Conda `mo433` e execute os três scripts na ordem abaixo a partir da pasta `Project/`:

```bash
conda activate mo433
cd Project

# 1. Baixar EuroSAT, gerar eurosat_splits.pkl e label_subsets.pkl, validar Professor (Linha D),
#    extrair Baseline Aleatório (Linha A) em todas as sementes e medir Throughput (Semana 1 e 2):
python run_week1_and_2.py

# 2. Executar os 20 treinamentos não supervisionados (Ablação 50% = 10,8k imgs + Principal 100% = 21,6k imgs)
#    para Linha B (VICReg) e Linha C (Destilação) em S_small (3 seeds) e S_large (2 seeds):
caffeinate -i python run_experiments.py --epochs 20 --batch_size 128 --mode all

# 3. Ajustar hiperparâmetros da SVM via 5-fold CV na Linha B (100%), avaliar todos os probes
#    (1%, 10%, 50%, 100% x 3 draws) e regerar todas as tabelas CSV/JSON e figuras do relatório:
python run_probing_and_plots.py

# 4. (Opcional) Recompilar o relatório LaTeX localmente com tectonic:
cd report && tectonic main.tex
```
