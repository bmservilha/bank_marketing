# bank_marketing

Case Comgás: modelo de propensão à contratação de depósito a prazo, feito sobre a base *Bank Marketing* (banco português, campanhas de telemarketing de 2008 a 2010).

**Pergunta de negócio:** *quem contatar, e com que prioridade*, numa campanha em que cada ligação tem custo. Por isso o modelo usa só informação conhecida **antes** da ligação, e `duration` fica de fora por vazamento.

**Resultado em uma frase:** uma regressão logística com 8 variáveis, ponderação temporal e calibração no regime recente teve **AUC de 0,704 e KS de 0,30** no teste fora do tempo (2010). Contatando metade da base pela ordem do modelo, o banco captura **64% das conversões**, com 66% de taxa, contra 51% das conversões na ordem aleatória.

---

## Sumário

1. [Estrutura do repositório](#estrutura-do-repositório)
2. [Como reproduzir](#como-reproduzir)
3. [Notebooks](#notebooks)
4. [Módulos (`src/`)](#módulos-src)
5. [Principais achados](#principais-achados)
6. [Plano de implantação](#plano-de-implantação)
7. [Limitações](#limitações)

---

## Estrutura do repositório

```
bank_marketing/
├── data/
│   ├── bank-full.csv              # base original (45.211 contatos, 17 colunas)
│   ├── bank-names.txt             # documentação da base
│   ├── train.csv / valid.csv / test.csv   # fatias temporais geradas pelo notebook 1
│   ├── split_metadata.json        # run_id de dados no MLflow + MD5 de cada fatia
│   └── teste_modelagem_python_1.pdf       # enunciado do case
├── notebooks/
│   ├── 1_EDA.ipynb                # análise exploratória, diagnóstico e split temporal
│   ├── 2_Modelagem.ipynb          # seleção, modelagem, calibração, teste e registro
│   └── 3_Politica.ipynb           # política de contato a partir do score
├── src/
│   ├── metricas.py                # KS, PSI, avaliação, bootstrap e tabela de ganho
│   ├── modelagem.py               # features, pipelines e ModeloPropensao
│   └── registro.py                # MLflow, linhagem de dados e empacotamento pyfunc
├── pyproject.toml / poetry.lock
└── (mlflow.db, mlruns/)           # gerados na execução; fora do git
```

## Como reproduzir

Requisitos: Python ≥ 3.14 e [Poetry](https://python-poetry.org/).

```bash
poetry install                     # cria o ambiente com as dependências travadas
poetry run jupyter lab             # ou abra os notebooks no VS Code com o kernel do .venv
```

Rode os notebooks **em ordem**, porque cada um depende do anterior:

| Ordem | Notebook | Gera | Consome |
|---|---|---|---|
| 1 | `1_EDA.ipynb` | `data/{train,valid,test}.csv`, `split_metadata.json`, run em `bank_marketing/preparacao_dados` | `bank-full.csv` |
| 2 | `2_Modelagem.ipynb` | runs em `bank_marketing/modelagem` e o modelo `bank_marketing_propensao@champion` no Model Registry | fatias do notebook 1, com conferência de MD5 |
| 3 | `3_Politica.ipynb` | faixas A–E, simulações e a política consolidada | `models:/bank_marketing_propensao@champion` |

O tracking do MLflow é local (SQLite em `mlflow.db`, artefatos em `mlruns/`). Para navegar pelos experimentos e pelo registro:

```bash
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

> `mlflow.db` e `mlruns/` estão no `.gitignore`. Num clone novo, o notebook 3 só roda depois que o notebook 2 tiver registrado o campeão.

---

## Notebooks

### 1. `1_EDA.ipynb`: análise exploratória e diagnóstico

- **Reconstrução da safra.** A base não traz o ano. Como o arquivo está ordenado por data (maio/2008 a novembro/2010, segundo `bank-names.txt`), cada virada da sequência de meses marca um novo ano. O resultado bate com o período documentado.
- **Evolução mensal** de volume e taxa de conversão, que revela duas fases da campanha.
- **Taxa de conversão por faixa ou categoria** de cada variável, no treino.
- **Poder discriminante e estabilidade univariada:** ROC AUC, KS, PR AUC/lift, PSI e correlação de ordem dos bins, por fatia (treino, validação e teste fora do tempo).
- **Diagnóstico da mudança de patamar** entre 2008 e 2009/10: PSI, decomposição mix × taxa e contrafactual multivariado.
- **Variáveis recomendadas** e **exportação das fatias temporais**, com linhagem registrada no MLflow.

Split temporal adotado:

| Fatia | Período | Registros | Conversão |
|---|---|---|---|
| Treino | 2008-05 a 2009-09 | 41.655 (92,1%) | 8,4% |
| Validação | 2009-10 a 2009-12 | 936 (2,1%) | 45,9% |
| Teste fora do tempo | 2010-01 a 2010-11 | 2.620 (5,8%) | 51,6% |

### 2. `2_Modelagem.ipynb`: modelo de propensão

1. **Baseline sem vazamento** (logística com o núcleo de variáveis) e **benchmark com `duration`**, usado só como teto de referência.
2. **Seleção das candidatas na validação** com bootstrap pareado e estratificado (1.000 reamostragens). Regra: `P(ΔAUC > 0) ≥ 0,90` e ganho de pelo menos 0,005, confirmada por seleção forward.
3. **Tratamento da mudança de regime:** treino completo, janela só do regime recente e ponderação temporal com meia-vida escolhida na validação.
4. **Gradient boosting** (`HistGradientBoostingClassifier`, configuração conservadora) com as mesmas variáveis.
5. **Calibração de Platt** no regime recente (validação).
6. **Avaliação única no teste** dos finalistas já congelados.
7. **Monitoramento:** PSI do score e das variáveis.
8. **Registro do campeão** no Model Registry como `mlflow.pyfunc`, com alias `champion`.

Cada modelo testado vira um run filho no MLflow, com a tag `fase` (`baseline`, `selecao_isolada`, `selecao_forward`, `regime`, `hgb`, `final`, `campeao`). Só os runs da fase `final` têm métricas de teste, o que torna auditável que o teste foi usado uma única vez.

### 3. `3_Politica.ipynb`: do score à política de contato

1. **Faixas de propensão A–E:** quintis da probabilidade calibrada na validação, congelados e aplicados a 2010.
2. **Política econômica:** contatar se `p > r`, em que `r = custo da ligação / margem de uma contratação`. Como a base não traz custo nem margem, a análise usa cenários de `r` e compara com "ligar para todos" e com o ótimo ex post.
3. **Política com capacidade limitada:** modelo contra ordem aleatória e contra uma heurística de relacionamento (sucesso anterior primeiro), com intervalos por bootstrap.
4. **Rediscagem:** probabilidade prevista a cada nova tentativa e teto de tentativas por faixa.
5. **Robustez:** deriva da calibração ao longo de 2010 e recalibração mensal deslizante.
6. **Política consolidada:** tabela de ação e teto de tentativas por faixa, entregue à operação.

---

## Módulos (`src/`)

O código compartilhado pelos notebooks fica em `src/`. Ele também é empacotado junto com o modelo no MLflow (`code_paths`), então o modelo registrado carrega fora dos notebooks.

### `src/metricas.py`

| Função | O que faz |
|---|---|
| `ks_score(y, p)` | KS = máx \|TPR − FPR\| |
| `psi(ref, atual, n_bins, categorica)` / `psi_bins` | PSI com bins por quantil da referência (numéricas) ou por categoria |
| `avaliar(y, p)` | ROC AUC, KS, PR AUC, PR lift, taxa real, probabilidade média, Brier e log loss |
| `bootstrap_delta_auc(y, p_base, p_novo)` | ΔAUC com IC95% e `P(Δ > 0)`, por bootstrap pareado e estratificado |
| `tabela_ganho(y, p)` | Taxa, lift e captura acumulada por decil de score |

### `src/modelagem.py`

| Componente | O que faz |
|---|---|
| `PreparadorFeatures` | Transformer sklearn que cria as variáveis derivadas. Os cortes de `pdays` e `age` são aprendidos no `fit` (só no treino). |
| `montar_logistica(variaveis)` | Pipeline com one-hot nas categóricas, padronização nas numéricas e `LogisticRegression` |
| `montar_hgb()` | `HistGradientBoostingClassifier` raso e regularizado (`HGB_PARAMS`) |
| `CalibradorPlatt` | Logística de uma variável sobre o logit do score |
| `ModeloPropensao` | Junta preparação, classificador (`logistica` ou `hgb`), janela ou ponderação temporal (`meia_vida`, `inicio_janela`) e calibração. Expõe `score()` (bruto) e `predict_proba()` (calibrado). |

Variáveis derivadas:

| Variável | Origem | Motivo |
|---|---|---|
| `contatado_antes` | `previous > 0` | Resume a informação repetida em `pdays = −1`, `previous = 0` e `poutcome = unknown` |
| `previous_cap` | `previous` limitado a 5 | Cauda longa (máximo de 275) |
| `pdays_faixa` | quartis de `pdays` entre quem já foi contatado, mais "nunca" | Recência do último contato |
| `campaign_log` | `log1p(min(campaign, 15))` | Mais tentativas convertem menos; limita a cauda |
| `balance_log` | `sinal · log1p(\|balance\|)` | Cauda longa nos dois lados |
| `age_faixa`, `job_grupo` | quintis de idade; profissões agrupadas | Testadas, mas não entraram no modelo final |

### `src/registro.py`

| Componente | O que faz |
|---|---|
| `configurar_mlflow(experimento)` | Tracking em SQLite (necessário para o Model Registry), com artefatos em `./mlruns` |
| `salvar_metadados_split` / `verificar_metadados_split` | Gravam e conferem o MD5 das fatias e o `run_id` de dados. O notebook 2 falha se os CSVs mudarem. |
| `PropensaoPyfunc` | Wrapper `mlflow.pyfunc` que devolve `prob_calibrada` e `score_bruto` |

---

## Principais achados

### 1. A conversão saltou porque a campanha mudou de natureza

- 2008: **27.729 contatos com 5,1%** de conversão. 2009–10: **17.482 com 22,2%**, e 2010 sozinho com **51,6%**.
- A partir de 2009-06, a **campanha de massa** (milhares de ligações por mês, base fria e muita insistência) virou uma **campanha pequena e direcionada** (~200 a 300 contatos por mês):
  - clientes já contatados em campanhas anteriores: **3% → 42%** dos contatos (57%–73% em 2010);
  - contato por celular: **49% → 90%**;
  - 5 ou mais ligações na campanha: **12,8% → 4,7%**;
  - mais aposentados e estudantes, e menos clientes com crédito imobiliário.
- O mix **não explica tudo**: a conversão sobe **dentro de todos os segmentos** (de 2× a 7×). O perfil observável explica entre **8% e 52%** da alta, conforme o período de referência. O restante é um deslocamento de nível que as 14 variáveis não capturam, provavelmente seleção por informação fora da base ou o contexto macroeconômico pós-crise.
- Há também **concept drift**: o histórico de relacionamento quase não discriminava em 2008 e passa a discriminar muito em 2009–10.

**Consequência:** treino (8,4%) e teste (51,6%) pertencem a regimes diferentes. O teste mede generalização para outro regime, então a ordenação (AUC/KS) é o critério de comparação e a calibração precisa ser refeita no período recente.

### 2. Poucas variáveis têm sinal fora do tempo

- **`duration`** é a variável mais forte (AUC 0,79 no teste), mas é **vazamento**, porque só se conhece depois da ligação. Ela serve só como benchmark.
- **`poutcome`** é a melhor variável pré-ligação: "success" converte 45% no treino e **78%** no teste. **`contact`** tem poder estável (AUC ≈ 0,59 nos dois regimes).
- `age`, `job`, `marital`, `education` e `default` ficam perto do aleatório fora do tempo. O "U" da idade visto em 2008 desaparece em 2010.

### 3. Modelo final: simples, sem vazamento e com a mudança de regime tratada

- **Regressão logística com 8 variáveis:** `poutcome`, `contact`, `contatado_antes`, `previous_cap`, `pdays_faixa`, `campaign_log`, `housing` e `balance_log`.
- **Ponderação temporal** com meia-vida de 3 meses e **calibração de Platt** na validação.
- O **HGB** teve o maior AUC pontual na validação, mas sem ganho consistente (P = 0,71). Pela regra de parcimônia, ficou a logística. No teste, o HGB ficou abaixo até do baseline.

| Modelo (teste 2010) | ROC AUC | KS | Brier | Prob. média vs. real |
|---|---|---|---|---|
| **Logística com peso temporal (final)** | **0,704** | **0,300** | **0,222** | 45,7% vs. 51,6% |
| Baseline (núcleo) | 0,697 | 0,303 | 0,223 | 46,1% vs. 51,6% |
| HGB, treino completo | 0,690 | 0,268 | 0,225 | 45,7% vs. 51,6% |
| Benchmark com `duration` (vazamento) | 0,794 | 0,445 | — | não calibrado |

**O que move a propensão:** sucesso em campanha anterior, contato prévio recente, celular, saldo maior e ausência de crédito imobiliário aumentam a chance. Falha anterior, canal desconhecido, crédito imobiliário e mais tentativas na campanha atual reduzem.

### 4. Valor para o negócio (simulação em 2010)

- O **1º decil** do score converte **80,5%**, e o último, **22,1%**.
- **Top 30%** do score: 74,2% de conversão e 43% das conversões capturadas.
- **Metade da base:** 64% das conversões com 66% de taxa, ou **+5,8 p.p. de captura** sobre a melhor heurística simples (IC95% [+3,8; +8,0]).
- Até ~30% da capacidade, o modelo **empata com a heurística** "sucesso anterior primeiro", porque subestima o peso de `poutcome = success`, que era só 1,4% do treino. A **priorização híbrida** (sucesso anterior primeiro e, dentro de cada grupo, a ordem do modelo) resolve isso, mas precisa ser confirmada em dados novos.
- **Regra econômica `p > r`:** com custo baixo (`r ≤ 0,2`), ligar para quase todos é o ótimo. O valor do modelo cresce com o custo: +152 conversões-equivalentes sobre "ligar para todos" em `r = 0,5` e +328 em `r = 0,6`, cenário em que ligar para todos dá prejuízo.
- **O que envelhece é o nível, não a ordem:** o AUC mensal em 2010 fica entre 0,63 e 0,77, sem tendência. Com calibração fixa, a probabilidade fica 5,9 p.p. abaixo do real. A **recalibração mensal deslizante** (3 meses) reduz o viés para +0,5 p.p.

### 5. Política proposta (cenário ilustrativo `r = 0,30`)

| Faixa | Corte (p ≥) | % base (2010) | Conversão (2010) | Ação | Tentativas |
|---|---|---|---|---|---|
| **A** | 0,528 | 28% | 75,6% | Ligar primeiro, pelo celular, com os melhores agentes | Até 5 ou mais |
| **B** | 0,472 | 13% | 54,9% | Ligar em seguida | Até 3 |
| **C** | 0,427 | 13% | 52,6% | Ligar se houver capacidade | Até 3 |
| **D** | 0,354 | 18% | 43,8% | Só com capacidade sobrando, ou canal de baixo custo | Até 3 |
| **E** | < 0,354 | 28% | 30,2% | Não ligar: e-mail/app ou excluir da campanha | 0 |

---

## Plano de implantação

O uso natural é **escoragem em lote** antes de cada ciclo de campanha, não uma API em tempo real: a lista de clientes é montada antes das ligações, e todas as variáveis do modelo existem nesse momento.

### Arquitetura proposta

```
 CRM / base de clientes ──► extração das 13 variáveis pré-ligação (sem duration)
                                   │
                                   ▼
      job de escoragem em lote ── carrega models:/bank_marketing_propensao@champion
                                   │   saída: prob_calibrada, score_bruto
                                   ▼
      regras de política ──► faixa A–E, corte p > r, capacidade, teto de tentativas
                                   │
                                   ▼
      lista priorizada ──► discador / call center   (+ grupo de controle sorteado)
                                   │
                                   ▼
      resultado das ligações ──► base de desfechos ──► monitoramento, recalibração e retreino
```

- **Contrato de entrada:** as 13 colunas originais conhecidas antes da ligação, validadas pela assinatura do `pyfunc`. `duration` não faz parte do contrato, o que torna o vazamento impossível em produção.
- **Saída:** `prob_calibrada`, para o corte econômico, e `score_bruto`, para o ranking e a recalibração. A faixa, a ação e o teto de tentativas vêm da tabela de política, versionada junto com o modelo.
- **Versionamento:** o Model Registry do MLflow guarda cada versão, com o `run_id` dos dados de origem. A troca de modelo é feita movendo o alias `champion`, e o rollback é mover o alias de volta.
- **Infraestrutura:** o tracking local (SQLite) serve para o case. Em produção, o tracking e o registry vão para um servidor compartilhado (MLflow server com banco gerenciado e artefatos em object storage, ou o equivalente da plataforma de dados da empresa), e o job roda num orquestrador (Airflow, Databricks Jobs ou similar).

### Fases

| Fase | O que entra | Critério para avançar |
|---|---|---|
| **0. Preparação** | Obter **custo por ligação e margem por contratação** reais para fixar `r`. Retreinar com todos os dados até 2010, mantendo a ponderação temporal, e recalibrar com os meses mais recentes. Transformar os notebooks num pipeline de treino e num job de escoragem, com testes do `PreparadorFeatures` e do contrato de entrada. | Pipeline reproduz as métricas do notebook 2; `r` aprovado pelo negócio |
| **1. Piloto com controle** | **Champion/challenger:** 10–20% da lista sorteados para a ordem atual (ou aleatória), e o restante segue a política. Usar a **priorização híbrida** como salvaguarda até o primeiro retreino. | Ganho incremental de conversão (ou de lucro por ligação) significativo contra o controle após 2 a 3 ciclos |
| **2. Expansão** | Política em toda a campanha, mantendo um grupo de controle permanente e menor (ex.: 5%), que gera dados não enviesados pelo próprio modelo. | Indicadores do painel dentro dos limites |
| **3. Evolução** | Experimento sorteando o teto de tentativas por faixa (o efeito de `campaign` é associativo, não causal). Modelo de **uplift** com os dados do grupo de controle. Enriquecimento com variáveis macro (Euribor, emprego, confiança do consumidor) e de comportamento recente. Validação temporal deslizante. | Ganho validado no grupo de controle |

### Manutenção

| Rotina | Frequência | Por quê |
|---|---|---|
| **Recalibração de Platt** com janela deslizante de 3 meses | Mensal | O nível de conversão muda rápido. Em 2010, isso levou o viés de −5,9 p.p. para +0,5 p.p. sem retreinar. |
| **Retreino** com dados recentes e ponderação temporal | Trimestral, ou quando um alerta disparar | Corrige os pesos das variáveis (ex.: `poutcome = success` subestimado), o que a recalibração não faz |
| **Revisão dos cortes A–E e de `r`** | A cada retreino, ou se custo e margem mudarem | Mantém a política coerente com a economia da operação |

### Painel de monitoramento (mensal)

| Indicador | Referência | Alerta |
|---|---|---|
| Proporção de clientes por faixa | mês anterior | mudança brusca na lista de contatos |
| AUC e KS mensais (quando o `target` estiver disponível) | 2010: AUC de 0,63 a 0,77 | AUC < 0,62 |
| Viés de calibração (probabilidade média − taxa real) | 0 | fora de ±5 p.p. |
| Conversão por faixa | deve ser monotônica de A a E | inversão persistente |
| PSI do score e das variáveis de histórico (`poutcome`, `pdays_faixa`, `previous_cap`, `contatado_antes`) | **regime atual** (últimos 3 a 6 meses), não o treino | > 0,25 |
| Conversão do grupo de controle vs. política | — | ganho incremental perto de zero |

> Contra o treino original, o PSI do score dá 1,35 e o alarme dispararia sempre. É por isso que a referência do monitoramento precisa ser redefinida para o regime atual.

---

## Limitações

- **Ordenação moderada (AUC ≈ 0,70).** Pelo menos metade da alta de conversão entre os regimes não é explicada pelas variáveis disponíveis, e o benchmark com `duration` mostra que parte do resultado se decide durante a conversa.
- **Validação pequena (936 linhas).** Diferenças de AUC abaixo de ~0,01 não são distinguíveis, e por isso toda escolha usou bootstrap e regra fixada antes do teste.
- **Calibração envelhece rápido.** O nível de conversão foi de 45,9% (2009-T4) para 51,6% (2010) e recuou para 40,9% em 2010-10.
- **Ano reconstruído.** A safra depende da ordem original do arquivo, e alguns meses têm volume ínfimo (2008-12: n = 13).
- **Economia ilustrativa.** Os cortes e o teto de tentativas usam cenários de `r`. Precisam ser refeitos com custo e margem reais.
- **Associação, não causa.** O modelo prevê *quem contrata se for contatado*, não *quem contrata por causa do contato*. Medir o efeito incremental exige o grupo de controle e, depois, um modelo de uplift.
