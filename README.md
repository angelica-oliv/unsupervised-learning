# MO433 — Aprendizado Não Supervisionado (UNICAMP)

Repositório com os notebooks das aulas práticas e o **Projeto Final** da disciplina **MO433 — Aprendizado Não Supervisionado** do Instituto de Computação da UNICAMP (Prof. Dr. Alexandre X. Falcão).

---

## 📌 Projeto Final: *Distilling Unsupervised Representations into Small Models*

👉 **Pasta principal do projeto:** [`Project/`](./Project/)

Investigação experimental controlada comparando **destilação não supervisionada entre arquiteturas** (**Linha C**: DINO ViT-S/16 congelado $\to$ ConvNet própria compacta) frente ao **treinamento auto-supervisionado direto do zero** (**Linha B**: VICReg), avaliada no dataset **EuroSAT ($64 \times 64$)** com zero sobreposição com o ImageNet-1k:

- [`Project/README.md`](./Project/README.md) — Documentação completa e comandos exatos para reproduzir todo o pipeline, tabelas e figuras do zero.
- [`Project/src/`](./Project/src/) — Implementação modular da família `StudentConvNet` ($S_{\text{small}}$ e $S_{\text{large}}$), `GPUSSLTransform`, treinos pareados VICReg/Destilação e sondas (`k-NN`, `SVM Linear`, `SVM RBF`, `k-Means NMI/ARI`, `t-SNE`).
- [`Project/outputs/results/`](./Project/outputs/results/) — Tabela principal CSV (`main_results_table.csv`), hiperparâmetros congelados via 5-fold CV e métricas completas (`full_summary.json`).
- [`Project/report/`](./Project/report/) — Relatório científico em LaTeX (`main.tex`, `references.bib`), figuras vetoriais e PDF compilado (`relatorio_mo433.pdf`).

---

## 📚 Notebooks das Aulas da Disciplina

Os notebooks foram desenvolvidos com base no material das aulas do Prof. Dr. Alexandre X. Falcão, disponível no site da disciplina: [ic.unicamp.br/~afalcao/mo433](https://www.ic.unicamp.br/~afalcao/mo433/index.html).

- `IntroductionToUnsupervisedLearning/` — Introdução ao Aprendizado Não Supervisionado
- `ProbabilityDensityFunctions/` — Estimação de Funções de Densidade de Probabilidade
- `DimReductionDataVisualization/` — Redução de Dimensionalidade e Visualização de Dados (PCA, t-SNE, UMAP)
- `Class 4 UnsupervisedFeatureLearningCNNs/` — Aprendizado Não Supervisionado de Características em CNNs (Autoencoders, SimCLR, BYOL, DINO, LeJEPA)
- `IntroductionToImageGeneration Class 6/` — Introdução à Geração de Imagens
- `ImageGenerationByStableDiffusion - Class 9/` — Geração com *Stable Diffusion*
- `python_environment/` — Arquivos de configuração do ambiente Conda (`mo433`)
