# Guia Completo de Estudo, Defesa e Apresentação — Projeto MO433
**Título:** Destilação de Representações Não Supervisionadas em Modelos Convolucionais Compactos  
**Disciplina:** MO433 — Aprendizado Não Supervisionado (IC/UNICAMP — Prof. Dr. Alexandre X. Falcão)

---

## 1. Resumo Executivo: A "História" do Seu Projeto em 60 Segundos

Se o professor pedir para você resumir todo o projeto em 1 minuto no sábado, esta é a narrativa exata:

> *"Neste trabalho investigamos se vale mais a pena obter uma ConvNet compacta (1,09M a 4,37M de parâmetros) em um domínio sem rótulos **destilando um Vision Transformer auto-supervisionado congelado** (Linha C: DINO ViT-S/16 de 21,67M parâmetros) ou **treinando a própria ConvNet diretamente do zero** com aprendizado auto-supervisionado (Linha B: VICReg), sob exatamente o mesmo orçamento de épocas, tamanho de lote e aumentações. Escolhemos o dataset de imagens de satélite **EuroSAT ($64\times 64$)** especificamente para eliminar qualquer viés de sobreposição com o pré-treino do professor no ImageNet-1k. Projetamos uma família própria de ConvNets residuais escalada apenas em largura ($S_{\text{small}}$ e $S_{\text{large}}$). Descobrimos três fatos centrais: **(1)** A destilação transfere até **99,2%** da acurácia linear do professor ($95,98\%$ vs. $96,80\%$) reduzindo parâmetros em **5$\times$ a 20$\times$** e latência em até **11,2$\times$**, vencendo o treino direto principalmente quando há pouquíssimos rótulos (1\% de rótulos: $+23,5$ p.p. de ganho); **(2)** Na ablação cruzando volume de dados não rotulados (50\% vs. 100\%) com o tamanho do estudante, observamos a direção prevista pela **Hipótese do Crossover**: o ganho $(C - B)$ cai de $+15,21$ p.p. ($S_{\text{small}}$, 50\% dados) para $+8,89$ p.p. ($S_{\text{large}}$, 100\% dados), mostrando que estudantes maiores com mais dados não rotulados fecham parte importante da distância para a destilação; e **(3)** identificamos uma diferença geométrica clara entre VICReg (separabilidade linear de $87,1\%$, mas baixo agrupamento $k$-means NMI de $0,324$) e DINO/Destilação (aglomerados compactos com NMI de $0,743$)."*

---

## 2. Entendendo a Base Teórica (O Que Você Precisa Dominar)

### 2.1 As Duas Grandes Famílias de Aprendizado Não Supervisionado
1. **Baseados em Reconstrução (*Autoencoders*, MAE):**
   - O codificador comprime a imagem (ou *patches* visíveis, no caso do *Masked Autoencoder* — MAE) e um decodificador reconstrói os pixels faltantes.
   - **Limitação para sondagem linear (*probing*):** Como o modelo precisa preservar detalhes de baixo nível (cor, textura local) para reconstruir pixels, suas representações congeladas costumam ter desempenho fraco em $k$-NN e SVM Linear sem *fine-tuning* completo. Por isso o PDF alerta contra usar MAE como professor padrão.
2. **Preditivos em Espaço Conjunto (*Joint-Embedding*: SimCLR, BYOL, DINO, VICReg, I-JEPA):**
   - Nenhum pixel é reconstruído! Duas vistas aumentadas da mesma imagem passam por codificadores e o objetivo exige que seus vetores no espaço latente sejam próximos/predizíveis, evitando **colapso de representação** (quando a rede trapaceia emitindo o mesmo vetor constante para qualquer imagem).
   - **Como cada método evita o colapso (ótimo tópico de arguição!):**
     - **SimCLR:** Usa perda contrastiva (InfoNCE) empurrando para longe todos os outros exemplos do lote (*pares negativos*). Exige lotes gigantescos ($B \ge 1024$); em GPU doméstica com lote pequeno, fica fraco e faz a destilação parecer artificialmente melhor.
     - **BYOL:** Elimina pares negativos usando um codificador-alvo atualizado por média móvel exponencial (EMA) + um preditor assimétrico. Porém, se o momento EMA ou o BatchNorm não estiverem perfeitamente calibrados, colapsa silenciosamente.
     - **DINO (nosso Professor — Linha D):** Auto-destilação entre duas redes (estudante e professor EMA) com saída em distribuição de probabilidade (*softmax*). Evita colapso combinando **centralização** (*centering* — impede que uma dimensão domine tudo) e **aguçamento** (*sharpening* com temperatura baixa $\tau_t = 0,04$ — impede distribuição uniforme). Produz aglomerados semânticos excepcionais sob $k$-NN!
     - **VICReg (nosso Estudante Direto — Linha B):** Não usa pares negativos nem rede EMA! Evita colapso diretamente na matriz de embeddings do lote $Z \in \mathbb{R}^{B \times d}$ combinando três termos:
       $$\mathcal{L}_{\text{VICReg}}(Z, Z') = \underbrace{\lambda \, s(Z, Z')}_{\text{Invariância (MSE)}} + \underbrace{\mu \left(v(Z) + v(Z')\right)}_{\text{Variância ($\text{std} \ge 1$)}} + \underbrace{\nu \left(c(Z) + c(Z')\right)}_{\text{Covariância ($\text{cov}_{i \neq j} \to 0$)}}$$
       com pesos padrão $\lambda = 25, \mu = 25, \nu = 1$.
       - **Invariância $s(Z, Z')$:** Aproxima as duas vistas aumentadas da mesma imagem ($\|z_i - z'_i\|_2^2$).
       - **Variância $v(Z)$:** Penaliza via *hinge loss* $\max(0, 1 - \sqrt{\text{Var}(z_{\cdot, j}) + \epsilon})$ qualquer dimensão cujo desvio padrão no lote caia abaixo de 1 — **impede colapso para um ponto constante**!
       - **Covariância $c(Z)$:** Zera os termos fora da diagonal da matriz de covariância — **descorrelaciona as dimensões**, impedindo que todas codifiquem a mesma informação redundante!

### 2.2 Destilação Não Supervisionada entre Arquiteturas (Linha C)
- Na destilação clássica de Hinton et al. (2015), o estudante imita os *logits* suavizados por temperatura de um professor supervisionado.
- Aqui (**destilação auto-supervisionada ViT $\to$ ConvNet**), **não existem rótulos nem logits de classes**! O professor DINO ViT-S/16 está congelado (`eval()`, `requires_grad=False`) e produz um vetor contínuo $f_T(x_{224}) \in \mathbb{R}^{384}$ (token `[CLS]`).
- Nossa ConvNet estudante produz $f_S(x_{64}) \in \mathbb{R}^{d_S}$ ($160$ ou $320$). Como as dimensões e as geometrias indutivas diferem (atenção global de patches vs. convoluções locais), acoplamos um **projetor MLP temporário de 2 camadas** $g_\phi: \mathbb{R}^{d_S} \to \mathbb{R}^{2048} \to \mathbb{R}^{384}$ e minimizamos a distância de cosseno:
  $$\mathcal{L}_{\text{distill}}(\tilde{x}) = 1 - \frac{\langle g_\phi(f_S(\tilde{x})), f_T(\text{upsample}_{224}(\tilde{x})) \rangle}{\|g_\phi(f_S(\tilde{x}))\|_2 \, \|f_T(\text{upsample}_{224}(\tilde{x}))\|_2}$$
- **Regra de ouro:** Estudante e professor recebem **exatamente a mesma vista aumentada $\tilde{x}$** (apenas reamostrada bicubicamente de $64\times 64$ para $224\times 224$ na entrada do ViT), e **o projetor $g_\phi$ é jogado fora após o treino** — avaliamos apenas o backbone $f_S$ puro!

---

## 3. Escolhas de Design e Rigor Experimental (Por Que Nosso Experimento é Justo)

### 3.1 Por que escolhemos o EuroSAT ($64 \times 64$) em vez do STL-10?
- Na Seção 4.2 (pág. 13 do PDF), o Prof. Falcão alerta explicitamente: *checkpoints públicos como o DINO foram pré-treinados no ImageNet-1k, e as imagens do STL-10/Imagenette vêm do próprio ImageNet — o que favorece artificialmente as Linhas C e D*.
- O **EuroSAT** (27.000 imagens RGB do satélite Sentinel-2 em 10 classes de cobertura terrestre) é um domínio aéreo/orbital totalmente distinto de fotos naturais centradas em objetos do ImageNet-1k. Logo, o excelente resultado de C e D comprova **transferência genuína fora do domínio** (*out-of-domain*) sem nenhum vazamento!

### 3.2 Justificativa Completa da Família `StudentConvNet`
1. **Stem $3\times 3$ com `stride=1` e sem `MaxPool`:** Uma ResNet padrão começa com `Conv 7x7 (stride=2)` + `MaxPool (stride=2)`, reduzindo $64\times 64$ imediatamente para $16\times 16$ e destruindo 93,75% dos pixels antes do primeiro bloco residual! Nosso stem preserva $64\times 64$ integralmente no Estágio 1 ($64 \to 64 \to 32 \to 16 \to 8 \to 1$).
2. **Blocos Residuais + Campo Receptivo $109\times 109$ + `BatchNorm2d` + `GELU`:** São 17 camadas convolucionais $3\times 3$ no caminho principal, atingindo um **campo receptivo teórico exato de $109\times 109$ pixels** antes do *pooling* global (cobrindo imagens $64\times 64$ com folga); atalhos residuais evitam degradação de gradiente e `GELU` evita neurônios mortos da ReLU.
3. **Regra Única de Escala (Largura $2\times$):**
   - $S_{\text{small}}$ (`base_channels=20`): canais `[20, 40, 80, 160]` $\to$ `1,093M` parâmetros, `437,0M` FLOPs/img, `16,30 ms` por lote de 64.
   - $S_{\text{large}}$ (`base_channels=40`): canais `[40, 80, 160, 320]` $\to$ `4,365M` parâmetros ($4\times$ parâmetros e FLOPs porque dobrar canais de entrada e saída multiplica pesos convolucionais $C_{\text{in}}\times C_{\text{out}}$ por $2\times 2 = 4$!), `1.739,0M` FLOPs/img, `42,19 ms` por lote de 64.
   - Nenhuma outra variável arquitetural mudou entre os dois! (Vale lembrar que as dimensões de saída $160$, $320$ e $384$ dão capacidades ligeiramente diferentes às sondas lineares e RBF em todas as linhas, inclusive na comparação com o professor.)

### 3.3 Os 5 Cuidados de Justiça Experimental (*Fairness Checklist*)
1. **Linha A com `BatchNorm` em `eval()`:** Se deixássemos em `train()`, a normalização por lote misturaria informação entre imagens do lote de teste. Em `eval()`, usa média $0$ e variância $1$ fixas.
2. **Separação Rígida de Transformações:** Aumentações estocásticas fortes (`GPUSSLTransform`: $4.646,7$ img/s na GPU M3 Pro, $8,5\times$ mais rápida que CPU com `hue=0`) *apenas* no treino de B e C; transformação 100% determinística (`Resize` + `CenterCrop` $64\times 64$ nulo + normalização ImageNet) na extração de todas as características.
3. **Subamostras Congeladas (`label_subsets.pkl`):** Todos os modelos (A, B, C, D) são avaliados exatamente nos mesmos 3 sorteios estratificados em 1%, 10%, 50% e 100%, reportando média $\pm$ desvio-padrão amostral (`ddof=1`).
4. **Pré-processamento sem Vazamento:** Nas SVMs, normalização L2 por amostra + `StandardScaler` ajustado **exclusivamente** no subconjunto de treino da sonda; no $k$-NN por cosseno, apenas normalização L2 (para preservar os ângulos) com $k = \min(20, \min_c n_c)$ ($k=16$ em 1% e $k=20$ nas demais).
5. **Hiperparâmetros da SVM Congelados por CV Única:** Ajustados uma única vez via validação cruzada de 5 dobras dentro do treino na Linha B ($S_{\text{small}}$, `seed=42`, 100% rótulos $\to$ `C_linear = 1.0`, `C_rbf = 10.0, gamma = 'scale'`) e congelados para A, B, C e D (com subamostra estratificada fixa de $10.000$ na SVM RBF quando $n_{\text{treino}} > 10.000$, isto é, em 50% e 100%). Assim medimos **qualidade da representação**, e não esforço de ajuste!

---

## 4. Guia de Leitura dos Nossos Resultados e Gráficos

### Tabela Rápida para Memorizar para o Sábado (SVM Linear — 100% Dados Não Rotulados)
| Configuração | Parâm. | Latência ($B=64$) | 1% Rótulos | 10% Rótulos | 100% Rótulos | $k$-Means NMI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A ($S_{\text{small}}$ Aleatório)** | 1,09M | 16,3 ms | 50,1% | 60,8% | 64,6% | 0,243 |
| **B ($S_{\text{small}}$ VICReg)** | 1,09M | 16,3 ms | 65,1% | 77,5% | 81,6% | 0,280 |
| **C ($S_{\text{small}}$ Destilado)** | 1,09M | 16,3 ms | **88,5%** | **92,4%** | **95,5%** | **0,711** |
| **A ($S_{\text{large}}$ Aleatório)** | 4,37M | 42,2 ms | 51,8% | 64,6% | 70,8% | 0,238 |
| **B ($S_{\text{large}}$ VICReg)** | 4,37M | 42,2 ms | 69,6% | 82,1% | 87,1% | 0,324 |
| **C ($S_{\text{large}}$ Destilado)** | 4,37M | 42,2 ms | **89,9%** | **93,6%** | **96,0%** | **0,743** |
| **D (Professor DINO ViT-S/16)** | 21,67M | 182,2 ms | 88,9% | 93,5% | 96,8% | 0,748 |

### O Que Cada Figura Mostra (Roteiro de Explicação Visual)
1. **Figura 1 (`curva_eficiencia_rotulos.pdf`):**
   - Mostra o salto do pré-treino direto (`B > A` em $+16$ a $+17$ p.p.) e o salto adicional da destilação (`C > B`), que cola na curva tracejada do professor `D`.
   - Destaque o extremo esquerdo (**1% de rótulos**, ~21 imagens por classe): enquanto o VICReg cai para 65%–70%, o estudante destilado mantém **88,5%–89,9%**!
2. **Figura 2 (`painel_tsne_4linhas.pdf`):**
   - A prova visual mais intuitiva do trabalho: em `A` as classes estão misturadas; em `B` surgem estruturas contínuas mas difusas (`NMI = 0,280`); em `C` surgem **10 ilhas semânticas nítidas** (`NMI = 0,711`), espelhando fielmente a geometria do professor `D` (`NMI = 0,748`).
3. **Figura 3 (`ganho_c_vs_b_parametros.pdf`):**
   - **Painel esquerdo:** Todas as curvas de ganho $(C - B)$ descem quando passamos de $S_{\text{small}}$ (1,09M) para $S_{\text{large}}$ (4,37M).
   - **Painel direito (Ablação 50% vs. 100%):** Com 50% dos dados não rotulados (linhas tracejadas), a curva é alta e quase horizontal ($S_{\text{large}}$ não consegue explorar sua capacidade extra sem dados!). Com 100% dos dados (linhas contínuas), a curva inclina fortemente para baixo ($+13,90 \to +8,89$ p.p.), provando a interação **capacidade $\times$ dados** da Hipótese do Crossover!
4. **Figura 4 (`convergencia_e_custo.pdf`):**
   - Mostra que todas as execuções convergiram suavemente sem instabilidade, e curiosamente que para $S_{\text{large}}$ a Linha C ($43,3$ min) foi até ligeiramente mais rápida localmente que a Linha B ($46,7$ min), pois o VICReg precisa propagar e retropropagar **duas** vistas na ConvNet larga, enquanto a destilação propaga apenas **uma** vista na ConvNet + uma passagem congelada `fp16` no professor!

---

## 5. Perguntas Prováveis de Arguição (Q&A) e Como Responder com Segurança

### P1: *"Se a Linha C ganhou da Linha B em todos os pontos, então a Hipótese do Crossover foi refutada?"*
- **Resposta:** Não observamos o cruzamento ($B \ge C$) neste orçamento, mas os resultados são **consistentes com a direção prevista pela hipótese**. O ponto de cruzamento depende de *(tamanho do estudante, volume de dados, orçamento de épocas e método em B)*. Em 20 épocas ($3.360$ passos — contra 200–800 épocas usuais na literatura), ainda estamos antes do cruzamento. Olhando a grade de ablação com rigor: em $S_{\text{small}}$, mudar de 50% para 100% dos dados mudou o gap em apenas ~1 p.p. (inconclusivo frente ao desvio amostral de B de ~1,4–1,8 p.p.), mas em $S_{\text{large}}$ o efeito foi claro (~4,1 a 4,4 p.p. de queda). E entre os dois extremos da grade ($S_{\text{small}}$ em 50% vs. $S_{\text{large}}$ em 100%), o gap caiu de $+15,21$ p.p. para $+8,89$ p.p. Vale citar duas limitações honestas: como épocas foram fixas, dados e passos mudaram juntos ($1.680$ vs. $3.360$), e testamos apenas dois tamanhos (com mudança simultânea da dimensão final de $160$ para $320$).

### P2: *"Por que na Linha B ($S_{\text{large}}$) a SVM Linear chegou a 87,1%, mas o $k$-means NMI ficou em apenas 0,324, enquanto na Linha C deu 0,743?"*
- **Resposta:** Nossa **hipótese explicativa** (não testada diretamente) vem da diferença entre as funções de perda: os termos de variância ($\mu=25$) e covariância ($\nu=1$) do **VICReg** distribuem energia por todas as 320 dimensões, inclusive variações de brilho ou textura sem relação com as classes. Uma **SVM Linear supervisionada** ajusta pesos por coordenada e reduz o peso de direções pouco informativas ($87,1\%$), mas o **$k$-means não supervisionado** pondera todas as coordenadas L2 igualmente, diluindo as distâncias. Já o **DINO** usa centralização e *sharpening* sobre saídas categóricas, o que tende a concentrar classes em grupos compactos herdados pela Linha C.

### P3: *"Posso atribuir a diferença entre C e B exclusivamente ao uso de um professor maior?"*
- **Resposta:** Não exclusivamente — e destacamos essa ressalva no relatório e na conclusão! Com professor DINO ViT e estudante direto VICReg, C e B diferem tanto na fonte da supervisão quanto no objetivo (cosseno vs. VICReg). Se treinássemos B com um objetivo mais forte (como o próprio DINO com *multi-crop*) e por mais épocas, esperaríamos que B subisse e reduzisse — ou invertesse — o gap; já um B mais fraco em lotes moderados (como SimCLR ou autoencoder) aumentaria artificialmente a vantagem de C.

### P4: *"Contando o custo de pré-treinar o professor, a destilação valeu a pena em acurácia por GPU-hora?"*
- **Resposta:** Depende de quem paga pelo pré-treino! No `README.md` do repositório oficial `facebookresearch/dino`, 100 épocas do ViT-S/16 levam $1,75$ dia em 8 GPUs V100 ($336$ V100 GPU-h) e 300 épocas levam $2,6$ dias em 16 V100 ($\approx 998$ V100 GPU-h); já os arquivos `args.txt` e `dino_deitsmall16_pretrain_log.txt` do checkpoint `dino_vits16` indicam 800 épocas em 16 V100 ($\approx 2.660$ V100 GPU-h por extrapolação linear). Medindo o ganho sobre A na SVM Linear a 100% de rótulos (ressalvando que mistura horas de V100 e M3 Pro):
  - **$S_{\text{small}}$:** B rende $17,05 / 0,361 \approx \mathbf{47,2}$ p.p./GPU-h; C com pré-treino cai para $30,95 / (2.660 + 0,514) \approx \mathbf{0,012}$ p.p./GPU-h ($\approx 0,031$ com $998$ h; $\approx 0,092$ com $336$ h).
  - **$S_{\text{large}}$:** B rende $16,25 / 0,778 \approx \mathbf{20,9}$ p.p./GPU-h; C com pré-treino cai para $25,14 / (2.660 + 0,721) \approx \mathbf{0,009}$ p.p./GPU-h.
  - Em resumo: pagando o pré-treino do professor, C perde por ordens de grandeza; reutilizando um checkpoint público (custo marginal zero), C ganha ($60,2$ e $34,9$ p.p./GPU-h local).

### P5: *"Como vocês garantiram que não houve vazamento nem tuning injusto entre B e C?"*
- **Resposta:** Quatro cuidados objetivos: (1) não fizemos busca de hiperparâmetros nem em B nem em C (mantivemos os mesmos valores padrão: `lr=1e-3`, projetor `2048`, `B=128`, 20 épocas, após um teste de 2 épocas só para checar ausência de `NaN`); (2) separamos 20% (5.400 imagens) como teste retido antes de tudo (`eurosat_splits.pkl`) e descartamos rótulos nos DataLoaders de B e C; (3) `BatchNorm` fixo em `eval()` na Linha A (estudantes medidos em `fp32` e professor em `fp16`); e (4) normalização L2 + `StandardScaler` ajustado só no treino nas SVMs ($16$ avisos de convergência nos $260$ ajustes totais, restritos aos $60$ ajustes de $S_{\text{large}}$ em A e B) e hiperparâmetros congelados uma única vez via 5-fold CV na Linha B (100% rótulos), lembrando a ressalva de que as dimensões ($160$, $320$ e $384$) conferem capacidades ligeiramente distintas às sondas (tornando conservadora a retenção de $98,7\%$ de $S_{\text{small}}$ frente ao professor).
