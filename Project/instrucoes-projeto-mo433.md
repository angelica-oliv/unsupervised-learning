# Guia de Formulação e Execução do Projeto MO433
## Distilling Unsupervised Representations into Small Models

---

## 1. Visão Geral e Hipótese Científica

### 1.1 Objetivo do Projeto
O objetivo principal é investigar experimentalmente se **destilar o conhecimento de um modelo "Professor" grande e pré-treinado de forma não supervisionada** (tipicamente um Vision Transformer / ViT congelado, como DINO ViT-S/16, I-JEPA ou MAE) para uma **rede convolucional pequena ("Estudante") de projeto próprio** vale a pena quando comparado a **treinar a mesma ConvNet diretamente do zero** com um método não supervisionado (como VICReg, SimCLR, BYOL ou DINO).

### 1.2 Hipótese do Crossover
A superioridade da destilação (**Linha C**) sobre o treinamento direto (**Linha B**) depende da capacidade do estudante, do volume de dados não rotulados e do método utilizado em B:
* **Estudantes pequenos / Orçamento limitado:** Espera-se que a destilação (**C**) vença o treino direto (**B**), pois o professor fornece alvos densos e informativos para cada imagem.
* **Estudantes grandes / Dados abundantes:** Espera-se que o treino direto (**B**) alcance ou supere a destilação (**C**), visto que um estudante de alta capacidade consegue aprender boas representações autonomamente, enquanto imitar o professor pode limitar o estudante ao teto de desempenho do professor ou herdar seus vícios/vieses.
* **Critério de "Valer a Pena":** Ganho de acurácia por hora de GPU investida (considerando o tempo da destilação + custo de pré-treino publicado do professor).

### 1.3 As 4 Configurações Comparativas (A, B, C, D)
Todas as avaliações devem ser aplicadas identicamente sobre os extratores de características (*backbones* sem cabeçalho de classificação):

| Linha | Modelo / Configuração | Papel no Experimento | Método / Treinamento |
| :---: | :--- | :--- | :--- |
| **A** | **Estudante Aleatório** | Baseline sem pré-treino | Inicialização aleatória dos pesos (BatchNorm em modo `eval()`). |
| **B** | **Estudante Direto** | Treino não supervisionado do zero | ConvNet própria treinada do zero em dados não rotulados (método sugerido: **VICReg**). |
| **C** | **Estudante Destilado** | Propagação de conhecimento | Mesma ConvNet treinada para imitar as embeddings do Professor ViT congelado (perda de cosseno). |
| **D** | **Professor ViT** | Teto de desempenho e referência | ViT pré-treinado e congelado baixado via checkpoint público (ex: DINO ViT-S/16). |

---

## 2. Design da Família da ConvNet Estudante

Em vez de utilizar arquiteturas prontas (*off-the-shelf*) como ResNet-18 padrão, o projeto exige que você **projete sua própria família de redes convolucionais em PyTorch**:

1. **Construção do Backbone:**
   * Crie uma arquitetura modular baseada em blocos convolucionais à sua escolha (convoluções padrão, residuais, profundidade separável, etc.).
   * Inclua um *pooling* global final para retornar um vetor de características unidimensional ($d_{\text{student}}$). Não inclua camada de classificação final.
   * Justifique detalhadamente todas as escolhas de design: profundidade, largura das camadas, estrutura do *stem* inicial, estratégia de downsampling, normalização (BatchNorm/LayerNorm) e funções de ativação (ReLU/GELU).
2. **Família de 2 Tamanhos (Regra de Escala Única):**
   * Projetar no mínimo **2 variantes de tamanho** (ex: variante pequena/estreita $S_{\text{small}}$ de ~1M parâmetros e variante grande/larga $S_{\text{large}}$ de ~5-10M parâmetros).
   * As variantes devem diferir **apenas** em largura (número de canais) ou profundidade (número de blocos) seguindo uma regra de escala constante, evitando que alterações arquiteturais paralelas confundam a comparação.
   * A variante maior do estudante deve continuar sendo significativamente menor que o Professor ViT.
3. **Métricas da Arquitetura:**
   * Registrar para cada variante: **Contagem de Parâmetros**, **FLOPs** e **Latência de Inferência (ms)** sob um tamanho de lote (*batch size*) fixo.

---

## 3. Preparação do Dataset e Pipeline de Dados

### 3.1 Escolha do Dataset
* **STL-10 (Escolha Padrão Recomendada):** Possui 100k imagens não rotuladas puras, 5k imagens de treino rotuladas e 8k de teste (resolução $96 \times 96$).
* **Outras Opções Validáveis:** Imagenette, EuroSAT, MedMNIST v2, Tiny-ImageNet, Flowers-102.
* *Nota de Vício de Origem:* Se utilizar datasets derivados do ImageNet (como STL-10 ou Imagenette), observe que o Professor ViT (ex: DINO) foi pré-treinado no ImageNet. Esse fato favorece as Linhas C e D e deve ser discutido criticamente no relatório.

### 3.2 Geração das Subamostras de Rótulos Estratificadas
Para avaliar a eficiência de rótulos (*label efficiency*), crie antecipadamente as subamostras rotuladas e salve os índices em disco (`label_subsets.pkl`):
* **Frações de Rótulo:** $1\%$, $10\%$, $50\%$ e $100\%$ do conjunto de treino.
* **Repetições Independente (Draws):** Para cada fração $< 100\%$, crie **3 amostragens estratificadas independentes** (usando sementes/random states 0, 1 e 2). Todos os modelos (A, B, C, D) devem ser testados exatamente sobre os mesmos índices.

### 3.3 Separação Rígida das Pipelines de Transformação
* **Training Transform (Aumento Forte):** Aumentações estocásticas exigidas pelo método SSL (cortes redimensionados aleatórios, espelhamento horizontal, *color jitter*, *blur*). Em C, tanto o estudante quanto o professor recebem exatamente a mesma visualização aumentada (redimensionada para as respectivas resoluções de entrada).
* **Evaluation Transform (Determinística):** Apenas redimensionamento simples, corte central (*center crop*) e normalização fixa. **Proibido usar aumentações aleatórias na fase de avaliação.**

---

## 4. Pipeline Experimental: Treinamento e Execução

### 4.1 Linha D: Carregamento do Professor ViT Congelado
* Baixar um checkpoint público (ex: `dino_vits16` via `torch.hub` ou `timm`).
* Congelar todos os parâmetros (`p.requires_grad = False`) e manter o modelo em modo `.eval()`.
* **Sanity Check Obrigatório:** Extrair características no conjunto de treino/teste e verificar:
  1. Acurácia do k-NN $> 70\%$ (para STL-10/10-classes);
  2. Desvio padrão das embeddings normalizadas L2 diferente de zero;
  3. Agrupamento k-means com $\text{NMI} > 0$.
  *Se o professor falhar no Sanity Check, o pipeline de carregamento/preprocessamento está incorreto.*

### 4.2 Linha A: Baseline Aleatório (Random Init)
* Passar os dados de avaliação pela ConvNet com pesos aleatórios recém-inicializados.
* **Regra Fundamental:** Manter todas as camadas de `BatchNorm` em modo `eval()` com estatísticas padrão para evitar dependência da composição do lote.

### 4.3 Linha B: Treinamento Direto Não Supervisionado (Direct Student)
* Treinar a ConvNet do zero na base não rotulada utilizando a biblioteca `lightly`.
* **Método Recomendado:** **VICReg** (robusto contra colapso e estável para lotes modestos em GPU individual). Alternativas: SimCLR, BYOL, DINO, Autoencoder.
* Configuração do Otimizador: AdamW, taxa de aprendizado $\sim 10^{-3}$, agendamento por cosseno, executado pelo orçamento fixo de épocas.
* **Checagem de Colapso:** Validar que os extratores de B não colapsaram rodando k-NN e k-means ao final do treino.

### 4.4 Linha C: Destilação do Conhecimento (Distilled Student)
* Treinar a ConvNet para reproduzir as embeddings do Professor ViT congelado:
  $$\mathcal{L}_{\text{distill}} = 1 - \text{cosine\_similarity}(g_{\phi}(f_{\text{student}}(x)), f_{\text{teacher}}(x_{\text{resized}}))$$
* **Projetor de Destilação:** Adicionar um cabeçalho temporário no estudante $g_{\phi}$ (ex: `Linear(s_dim, 2048) -> BatchNorm1d -> GELU -> Linear(2048, t_dim)`). O projetor é descatado após o treino.
* **Pareamento de Orçamento:** Usar exatamente o mesmo número de épocas, otimizador, tamanho de lote e aumentações de dados que foram aplicados na Linha B.

### 4.5 Protocolo Rígido de Sementes (*Seeds*)
* **Estudante Menor ($S_{\text{small}}$):** Executar as Linhas B e C com no mínimo **3 sementes aleatórias independentes** (reportar média $\pm$ desvio padrão).
* **Estudante Maior ($S_{\text{large}}$):** Executar as Linhas B e C com no mínimo **2 sementes aleatórias independentes** (exibir também as execuções individuais).
* Diferenças inferiores ao espalhamento entre sementes (*seed-to-seed spread*) devem ser consideradas inconclusivas.

---

## 5. Sondagem das Representações (Probing & Diagnostics)

Após o término dos treinamentos, congele os extratores e extraia as matrizes de características de todas as 4 linhas utilizando a pipeline de avaliação determinística.

### 5.1 Pré-processamento Padronizado das Características
1. Aplicar **Normalização L2** em cada vetor de características.
2. Aplicar **StandardScaler** ajustado **exclusivamente** na fração de treino sob análise (nunca no conjunto de teste).

### 5.2 Treinamento dos Classificadores (*Probes*)
Para cada modelo (A, B, C, D) e para cada fração de rótulos ($1\%, 10\%, 50\%, 100\%$ sob os 3 *draws*):
1. **k-NN (KNeighborsClassifier):** Métrica por distância de cosseno. Definir $k = \min(20, n_{\text{per\_class}})$.
2. **SVM Linear (LinearSVC):** Avaliação padrão da literatura de aprendizado auto-supervisionado.
3. **SVM RBF (SVC com kernel RBF):** Mede a separabilidade não-linear das características.
*Hiperparâmetros da SVM:* Ajustar os parâmetros de C e $\gamma$ por validação cruzada apenas no modelo B a $100\%$ de rótulos, e então **congelar** estes valores para todas as outras linhas e frações.

### 5.3 Diagnósticos Não-Supervisionados
* **k-Means:** Ajustar k-means com $k$ igual ao número de classes sobre o conjunto de teste e reportar **NMI (Normalized Mutual Information)** e **ARI (Adjusted Rand Index)** contra os rótulos verdadeiros.
* **Projeção 2D:** Gerar o painel visual comparativo contendo a projeção dos 4 modelos via **t-SNE** ou **UMAP** (mesmos parâmetros para todos).

---

## 6. Experimento de Ablação Obrigatório

Escolha **exatamente 1 fator de ablação** com 2 configurações e execute-o em ambas as variantes de tamanho do estudante ($S_{\text{small}}$ e $S_{\text{large}}$) para as linhas B e C:

* **Opção 1 (Recomendada): Volume de Dados Não Rotulados** ($50\%$ vs $100\%$ da base não rotulada). Teste direto se a vantagem da destilação diminui à medida que o volume de dados cresce.
* **Opção 2: Função de Perda na Destilação** (Perda Cosseno vs Erro Quadrático Médio - MSE).
* **Opção 3: Arquitetura do Projetor** (Com Projetor MLP vs Sem Projetor / Projetor Linear simples).
* **Opção 4: Aumentação em C** (Aumento forte idêntico a B vs Aumento fraco / corte simples).

---

## 7. Cronograma e Planejamento Semana a Semana (8 Semanas)

```
┌──────────────┬──────────────────────────────────────────────────────────────────────────────────┐
│ Período      │ Metas e Entregáveis do Projeto MO433                                             │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 1–2   │ • Leitura da bibliografia base (SimCLR, BYOL, DINO, VICReg, Hinton et al.).     │
│              │ • Implementação da pipeline de dados e salvamento do file label_subsets.pkl.      │
│              │ • Carregamento do Professor ViT (DINO ViT-S/16) e Sanity Check (k-NN, std, NMI). │
│              │ • Extração do baseline da Linha A (Estudante Aleatório com BatchNorm eval).       │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 2     │ • Medição de Throughput (img/s) do DataLoader, treino de B e forward de D.       │
│              │ • Dimensionamento exato do subset não rotulado e número de épocas por treino.    │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 2–3   │ • Projeto da ConvNet própria em PyTorch e criação da família de 2 tamanhos.      │
│              │ • Cálculo de parâmetros, FLOPs e latência de inferência (ms).                    │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 3–4   │ • Treinamento não supervisionado direto da Linha B (VICReg) do zero.             │
│              │ • Execução da checagem de colapso de representação para a Linha B.               │
│              │ • Treino com 3 sementes para S_small e 2 sementes para S_large.                   │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 5–6   │ • Treinamento da Destilação da Linha C (ViT -> ConvNet) com perda de cosseno.    │
│              │ • Pareamento estrito de orçamento de épocas, otimizador e aumentações com B.     │
│              │ • Treino com 3 sementes para S_small e 2 sementes para S_large.                   │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 7     │ • Extração de características e treino dos Probes (k-NN, SVM Linear, SVM RBF).   │
│              │ • Execução dos diagnósticos (k-means NMI/ARI e painel 2D t-SNE/UMAP).             │
│              │ • Execução do Experimento de Ablação em ambas as variantes do estudante.         │
├──────────────┼──────────────────────────────────────────────────────────────────────────────────┤
│ Semana 8     │ • Construção do gráfico da Curva de Eficiência de Rótulos (Log % Rótulos vs Acc).│
│              │ • Plotagem do gráfico do Ganho (C - B) vs Número de Parâmetros do Estudante.     │
│              │ • Redação do Relatório Científico Final e organização do repositório GitHub.     │
└──────────────┴──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Estrutura do Relatório e Checklist de Entrega Final

### 8.1 Repositório de Código (GitHub)
* Repositório modular, limpo e reprodutível.
* Arquivo `README.md` contendo a lista exata de comandos necessários para reexecutar o pipeline completo do zero e reproduzir todas as tabelas e figuras.

### 8.2 Estrutura do Relatório Científico (PDF)
1. **Trabalhos Relacionados:** Citar SimCLR, BYOL, DINO, VICReg, I-JEPA, MAE, Hinton et al. (Destilação de Conhecimento), SEED/CompRess e pelo menos 1 trabalho de destilação entre arquiteturas (ViT para ConvNet). Discutir a lacuna que seu experimento aborda.
2. **Metodologia:** Detalhar a arquitetura da ConvNet própria, a família de tamanhos, o dataset, as pipelines de transformação, as funções de perda e o orçamento de GPU.
3. **Tabela Principal de Resultados:** Apresentar a acurácia para todas as combinações de $(Modelo \times Fração \times Probe)$, contagem de parâmetros e latência. Reportar média $\pm$ desvio padrão sobre as sementes em B e C.
4. **Curva de Eficiência de Rótulos:** Gráfico contendo no eixo X a fração de rótulos em escala logarítmica e no eixo Y a acurácia da SVM Linear, com 4 curvas (A, B, C, D).
5. **Painel de Projeções 2D:** Visualização comparativa lado a lado das representações no espaço 2D (t-SNE/UMAP) coloridas pelas classes reais.
6. **Experimento de Ablação:** Tabela da ablação cruzando as variantes do estudante com o fator ablatado.
7. **Análise Crítica e Discussão:**
   * A destilação superou o treino direto? Em qual fração de rótulos a resposta mudou?
   * Quanto do conhecimento do professor sobreviveu à compressão ($C$ vs $D$)?
   * O investimento computacional (GPU-horas da destilação + pré-treino do professor) valeu a pena?
   * O ganho $(C - B)$ diminuiu à medida que o tamanho do estudante aumentou?
