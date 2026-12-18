# dados/

As bases da tese e os scripts que as montaram ([`baixar_dados/`](baixar_dados/)). Os caminhos são resolvidos por `comum/caminhos.py`. Nenhum script de figura escreve aqui.

## `btc/`: bases BTCUSDT (futuro perpétuo, Binance)

**Fonte e licença.** Feitas a partir dos dados do [Binance Vision](https://data.binance.vision) (klines e métricas) e do histórico de funding da API da Binance. Os dados do Binance Vision são fornecidos sob CC BY-NC-SA 4.0, e estas bases mantêm essa licença (ver [`LICENSE-CONTEUDO`](../LICENSE-CONTEUDO)): uso não comercial, com crédito ao Binance Vision. Este projeto não tem ligação com a Binance.

**Base oficial: a de 19/06/2026**, com a qual a dissertação foi feita, com duas correções posteriores: o alinhamento do OI na base de 5 min (16/10/2026) e a hora do funding nas duas bases (03/11/2026, seção abaixo).

| Arquivo | Frequência | Linhas | Período | SHA-256 (início) |
|---|---|---|---|---|
| `dataset_tese_btc_TRAIN.csv` | 1h | 13.113 | 2024-01-01 00:00 a 2025-06-30 23:00 | `646f7a80b01e` (z com fr_t em 03/11/2026; antes `d126df1b896a`, com o funding na hora, e `2c9a934b3253`) |
| `dataset_tese_btc_TEST.csv` | 1h | 4.409 | 2025-07-01 00:00 a 2025-12-31 16:00 | `8c4218517eca` (z com fr_t em 03/11/2026; antes `e304975d71ec`, com o funding na hora, e `745a4321640c`) |
| `dataset_tese_btc_5m_TRAIN.csv` | 5m | 157.316 | 2024-01-01 00:00 a 2025-06-30 23:55 | `42ebd5ebc088` (z com fr_t em 03/11/2026; antes `a25037ea0082`, com o funding na hora, `eb972d0dab14`, e antes do OI de 16/10/2026 `202d4c496239`) |
| `dataset_tese_btc_5m_TEST.csv` | 5m | 52.885 | 2025-07-01 00:00 a 2025-12-31 16:00 | `82c25e93c192` (z com fr_t em 03/11/2026; antes `3c503aaaa617`, com o funding na hora, `579fc2e18f97`, e antes do OI de 16/10/2026 `ba98ba52943f`) |
| `dados_limpos_1h.csv` | 1h | 17.522 | painel limpo TRAIN+TEST com as variáveis canônicas | `1f2a8db9eb7a` (z com fr_t em 03/11/2026; antes `d06b26a4854a`, com o funding na hora, e `2be94905bab8`) |
| `funding_ciclos_corrigidos_20261103.csv` | — | 539 | os ciclos de funding que estavam atrasados uma vela | `c64020f941c0` |

Colunas principais:

- preço: `open`, `high`, `low`, `close`;
- volumes: `volume`, `taker_buy_volume`, `taker_sell_volume`;
- funding e OI: `fundingRate`, `sum_open_interest_value`;
- derivadas: `target_return` (Δ log do fechamento, retorno da própria barra), `funding_zscore` (z móvel causal de 720 h) e `flow_imbalance`.

O carimbo `date` é a **abertura** da barra.

### O que a auditoria de 30/09 mediu nesta base (1 h)

- **15 buracos na grade horária**, todos no TRAIN: 8 em 16/02/2024, 6 entre 10 e 13/07/2024 e 1 em 05/01/2025. O mais próximo de um evento está a 421 h. O TEST é contíguo.
- **29 leituras de OI zeradas** (28 no TRAIN, 1 no TEST). Somadas à primeira diferença, deixam 52 horas sem a ocorrência D_t.
- O painel canônico (`comum/canonico.py`) reproduz `dados_limpos_1h.csv`: a intensidade é o log da coluna crua `intensidade` nas horas com queda (erro máximo 1,6×10⁻¹¹) e o `funding_zscore` difere em até 9×10⁻¹⁶. Em `dados_limpos_1h.csv`, a coluna `intensidade_log` é a forma antiga log(1 + queda·V), aposentada em 03/11/2026.
- A intensidade (definição vigente desde 03/11/2026) tem duas partes: D_t = 1{queda·V > 0} e ι_t = log(queda·V) só com D_t = 1, com queda = max(−Δlog OI_defl, 0). Na base de 1 h: 8.532 horas com queda e 8.938 sem (51,0 %); erro zero contra o recálculo manual. A versão com módulo marcaria queda nas 8.938 horas sem queda.
- Vazamento do `funding_zscore`: perturbar o funding futuro não altera nenhum valor passado (diferença 0). O erro de recalcular do zero é da ordem de 10⁻¹³ a 10⁻¹².

### A hora do funding (correção de 03/11/2026)

Em 539 dos ciclos de 8 h, a taxa nova entrava uma vela depois da liquidação: às 1 h, 9 h e 17 h UTC na base de 1 h, e às 0h05, 8h05 e 16h05 na de 5 min. São os mesmos ciclos nas duas bases (275 no TRAIN e 264 no TEST). A causa é o carimbo da API da Binance, que às vezes vem alguns milissegundos depois da hora cheia; o `resample().ffill()` da preparação jogava a troca para a vela seguinte.

Convenção: o funding fica disponível na hora em que é liquidado, então a troca volta para a vela da liquidação (0 h, 8 h e 16 h UTC). `dados/baixar_dados/corrigir_funding_hora.py` faz a correção:

- muda a taxa nas 539 velas e, com ela, `funding_prev`, `funding_mean`, `funding_std` e `funding_zscore`; as demais colunas ficam iguais byte a byte;
- nesta correção, a definição do z não mudou (janela de 720 h, com `funding_prev` = taxa da hora anterior, como no cap. 4); a seção seguinte troca o numerador;
- a média e o desvio da janela são corrigidos por diferença sobre os valores guardados, o que preserva a janela original. Na base de 1 h a janela foi calculada antes do corte TRAIN/TEST, numa grade que ainda tinha 7 horas com OI zerado (julho de 2024 e 05/01/2025); com essa grade, a média guardada é reproduzida até 10⁻¹⁹;
- atualiza as cópias dessas colunas em `dados_limpos_1h.csv` e nas janelas dos squeezes.

Limites medidos pelo script: até 30/01/2024 a janela inclui dezembro de 2023, que não está na base; na base de 5 min, a grade original da janela não é recuperável vela a vela, e o efeito máximo disso sobre o z de 5 min é 0,0014 (nenhuma figura usa esse z). Depois da correção, toda troca do `fundingRate` cai às 0 h, 8 h ou 16 h (teste `test_funding_troca_na_liquidacao`). A preparação (`preparar_dados_btc.py`) arredonda o carimbo ao minuto, para que um novo download já saia certo. As cópias anteriores ficam em `dados/_pre_funding_20261103/`, fora do git.

### O z do funding com a taxa da própria hora (03/11/2026)

Segunda mudança da mesma data: se a taxa é conhecida na hora da liquidação, o z não precisa usar a taxa da hora anterior. A definição passa a ser

    z_t = (fr_t − μ_t) / σ_t,   μ_t e σ_t = média e desvio-padrão de fr nas 720 h que terminam em t−1

O z continua causal: a média e o desvio usam só o passado, e fr_t é conhecido na abertura da vela t. `dados/baixar_dados/z_funding_taxa_corrente.py` faz a troca:

- só a coluna `funding_zscore` muda; `fundingRate`, `funding_prev`, `funding_mean` e `funding_std` ficam como estão;
- o z novo menos o antigo é (fr_t − fr_{t−1})/σ_t, que só não é zero nas velas em que a taxa troca. São 1.701 linhas em cada base (as 1.700 trocas e a primeira linha), todas às 0 h, 8 h ou 16 h UTC; nas demais o valor fica igual byte a byte. O salto mediano é de 0,69 desvio; o maior, de 10,5, em 12/11/2024 às 0 h;
- na base de 5 min, `funding_mean` e `funding_std` estão gravados com 16 algarismos, e recalcular o z inteiro a partir deles erraria em até 6×10⁻¹²; ali se soma ao z gravado só a diferença;
- atualiza as cópias do `funding_zscore` em `dados_limpos_1h.csv` e nas janelas dos squeezes.

`preparar_dados_btc.py` e `canonico.funding_zscore_causal` usam a mesma fórmula. O teste `test_z_funding_taxa_corrente` confere a definição nas duas bases. Na auditoria, o teste de vazamento compara as horas anteriores à perturbação: com fr_t, perturbar a hora t muda z_t, e isso é contemporâneo, não vazamento. As cópias anteriores ficam em `dados/_pre_funding_z_20261103/`, fora do git.

### O download de 30/09/2026

`dados/baixar_dados/baixar_btc_mensal.py` baixa de novo de `data.binance.vision` e **sobrescreve** `dados/btc/`. O resultado **não é a base da tese**: o download de 30/09 deu TRAIN com 13.112 h e TEST até 23:00 (4.416 h), e muda os números (por exemplo, a log-verossimilhança do filtro de partículas passa de 18 776,7 para 18 812,4). Para replicar a tese, não rode o download; use os arquivos desta pasta.

## `squeezes/`: os 15 eventos

| Split | Long | Short | Total |
|---|---|---|---|
| TRAIN | 4 | 1 | 5 |
| TEST | 5 | 5 | 10 |

Arquivos:

- `metadados/eventos_squeezes.csv`: data, tipo (`long`/`short`), split e janela de cada evento.
- `metadados/eventos_squeezes_auditados_detalhado.csv` e `metadados/resumo_cobertura_squeezes.csv`: auditoria e cobertura dos eventos.
- `1h/` e `5m/`: janelas de cada evento, com um CSV por evento em `por_evento/` e um consolidado por split.

São os de 19/06; nas janelas de 1 h e 5 min, as colunas de funding (`fundingRate`, `funding_prev`, `funding_mean`, `funding_std`, `funding_zscore`, `funding_bp`) foram atualizadas com a correção de 03/11/2026. Os metadados não mudam.

## `sintetico/`: séries sintéticas canônicas

São usadas pelo capítulo de limites (`experimentos/sintetico/`). As seeds estão travadas em `experimentos/sintetico/canonico_sintetico.py`.

- `dados_sinteticos_final.csv`
- `dados_quebra_inversao.csv`
- `dados_quebra_some.csv`

## `externos/`

- `yahoo/`: BTC spot e futuro CME (2017–2019), usados por `economia/derivativos/grafico_liquidez_futuros_cme_2018.py`. **Fora do repositório**: as séries do Yahoo Finance não são redistribuídas aqui; o script as baixa na primeira execução e guarda um cache local nesta pasta (ignorado pelo git). Os dados são históricos, mas o Yahoo pode revisá-los, e a figura pode sair um pouco diferente da aprovada.
- `metais/`: perps da Hyperliquid (24/05/2026), usados por `economia/metais/gerar_grafico_metais.py` com `--offline`. A série de futuros de metais do Yahoo (`metais_futuros_yahoo.csv`) também fica fora do repositório: o script a baixa quando o cache não existe.

## `brutos/` (não versionado)

Cache dos ZIPs baixados de `data.binance.vision`, das respostas da API de funding e dos manifestos de download. Só existe se o download for rodado.

## `squeezes_corrigidos/`, `squeezes_corrigidos_entradas/` e `entradas_funding/`: os squeezes corrigidos e o catálogo

- `squeezes_corrigidos/`: os 12 squeezes corrigidos a partir das 15 notícias (`eventos_squeezes_corrigidos.csv`) e as notícias excluídas.
- `squeezes_corrigidos_entradas/`: os mesmos squeezes no formato que os scripts originais da tese leem (metadados e janelas de 1 h).
- `entradas_funding/`: o catálogo de cascatas (e variantes) no formato de eventos lido por `funding_figuras.py`.

A base de 5 min foi corrigida em 16/10/2026: a linha T passou a carregar o OI do instante T+5, o mesmo do `close`
(`dados/baixar_dados/corrigir_alinhamento_5m.py`). A base de 1 h não mudou. As cópias anteriores às correções (16/10 e 03/11/2026) não fazem parte do repositório.
