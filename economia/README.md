# economia/

A parte econômica da dissertação (capítulos 1 e 2): derivativos, futuros perpétuos, *funding*, liquidez e os *squeezes* reais. São oito figuras.

| Pasta | O que tem |
|---|---|
| [`figuras/`](figuras/) | as oito figuras aprovadas, em PDF; prévias em PNG em `figuras/png/` |
| [`metais/`](metais/) | ouro e prata: futuro COMEX × perpétuo on-chain (Hyperliquid), cap. 1. Com `--offline`, lê `dados/externos/`; sem ele, baixa do Yahoo e da Hyperliquid |
| [`derivativos/`](derivativos/) | figuras didáticas (vencimento, rolagem, *funding rate*, *slippage*, *squeeze*) e o lançamento dos futuros da CME em 2017 e 2018 |
| [`squeezes/`](squeezes/) | os *squeezes* reais em 1 h e 5 min (a figura 2×2 do cap. 2, com as cascatas da regra). `squeezes_auditoria_visual.py` tem as funções de desenho que o script da 2×2 usa |
| [`resultados/`](resultados/) | `eventos_maior_volume_perp_metais.csv`, os dias de maior volume dos perpétuos de metais (saída registrada do script de metais) |

Os notebooks [Mercado e dados](../notebooks/01_mercado_e_dados.ipynb), [Teoria](../notebooks/02_teoria.ipynb), [Resultados](../notebooks/03_resultados.ipynb) explicam estas figuras na ordem da dissertação.

## Figuras

Clique na prévia para abrir o PDF. O número é o da linha no [manifesto](../reproducao/manifesto_figuras.csv).

<!-- figuras:inicio -->
| | |
|---|---|
| **1. Prata: futuro COMEX e perpétuo on-chain** (cap. 1)<br>[![Prata: futuro COMEX e perpétuo on-chain](figuras/png/prata_trading_volume_perps.png)](figuras/prata_trading_volume_perps.pdf)<br>[PDF](figuras/prata_trading_volume_perps.pdf) · script [`metais/gerar_grafico_metais.py`](metais/gerar_grafico_metais.py) | **2. Série contínua ajustada pela rolagem** (cap. 2)<br>[![Série contínua ajustada pela rolagem](figuras/png/continuosf.png)](figuras/continuosf.pdf)<br>[PDF](figuras/continuosf.pdf) · script [`derivativos/graficos_derivativos_didaticos.py`](derivativos/graficos_derivativos_didaticos.py) |
| **3. Funding rate: o perpétuo e o spot** (cap. 2)<br>[![Funding rate: o perpétuo e o spot](figuras/png/funding-rate.png)](figuras/funding-rate.pdf)<br>[PDF](figuras/funding-rate.pdf) · script [`derivativos/graficos_derivativos_didaticos.py`](derivativos/graficos_derivativos_didaticos.py) | **4. Vencimento mais próximo e os saltos da rolagem** (cap. 2)<br>[![Vencimento mais próximo e os saltos da rolagem](figuras/png/nearest.png)](figuras/nearest.pdf)<br>[PDF](figuras/nearest.pdf) · script [`derivativos/graficos_derivativos_didaticos.py`](derivativos/graficos_derivativos_didaticos.py) |
| **5. Slippage: a mesma ordem em livros diferentes** (cap. 2)<br>[![Slippage: a mesma ordem em livros diferentes](figuras/png/slippage.png)](figuras/slippage.pdf)<br>[PDF](figuras/slippage.pdf) · script [`derivativos/graficos_derivativos_didaticos.py`](derivativos/graficos_derivativos_didaticos.py) | **6. O squeeze, esquemático** (cap. 2)<br>[![O squeeze, esquemático](figuras/png/squeeze.png)](figuras/squeeze.pdf)<br>[PDF](figuras/squeeze.pdf) · script [`derivativos/graficos_derivativos_didaticos.py`](derivativos/graficos_derivativos_didaticos.py) |
| **7. Os futuros da CME e o ciclo de 2017 a 2019** (cap. 2)<br>[![Os futuros da CME e o ciclo de 2017 a 2019](figuras/png/liquidez_futuros_cme_2018.png)](figuras/liquidez_futuros_cme_2018.pdf)<br>[PDF](figuras/liquidez_futuros_cme_2018.pdf) · script [`derivativos/grafico_liquidez_futuros_cme_2018.py`](derivativos/grafico_liquidez_futuros_cme_2018.py) | **8. Quatro squeezes noticiados e as cascatas da regra** (cap. 2)<br>[![Quatro squeezes noticiados e as cascatas da regra](figuras/png/squeezes_eventos_2x2.png)](figuras/squeezes_eventos_2x2.pdf)<br>[PDF](figuras/squeezes_eventos_2x2.pdf) · script [`squeezes/squeezes_eventos_corrigidos.py`](squeezes/squeezes_eventos_corrigidos.py) |
<!-- figuras:fim -->
