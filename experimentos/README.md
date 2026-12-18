# experimentos/

A parte empírica do capítulo 4 antes do modelo: a análise descritiva dos *squeezes* com os dados de BTCUSDT e o laboratório sintético, em que o regime e a direção são conhecidos. São 14 figuras. O modelo está em [`modelo/`](../modelo/).

| Pasta | O que tem |
|---|---|
| [`figuras/`](figuras/) | as 14 figuras aprovadas, em PDF; prévias em PNG em `figuras/png/` |
| [`descritiva/`](descritiva/) | deflação do OI, anatomia do *squeeze*, regra de identificação, intensidade em 5 min, mapa de risco, escala do evento, calendário e memória, *funding* (padronização, ruído branco, correlação móvel, janela de acumulação). `estacionariedade_funding.py` refaz as tabelas de ADF e KPSS do *funding* e os valores críticos simulados (cerca de 13 min) |
| [`sintetico/`](sintetico/) | validação com dados sintéticos: convergência da direção, regime pela intensidade e inversão. `canonico_sintetico.py` gera a base sintética com as sementes da tese |
| [`resultados/`](resultados/) | o que as figuras leem pronto: o catálogo de cascatas da regra (`catalogo_cascatas.csv`), as âncoras da intensidade e do calendário, a tabela da deflação, as tabelas de estacionariedade do *funding* e, em `sintetico/`, a detecção de regime e os Monte Carlo do sintético |

**Antes de rodar qualquer script daqui**, rode a auditoria dos dados ([`reproducao/`](../reproducao/)).

**Convenções.** Alinhamento contemporâneo (t) nos diagnósticos; *z* do *funding* sempre causal (média e desvio-padrão nas 720 h até t−1); intensidade em duas partes, D_t = 1{queda·V > 0} e ι_t = log(queda·V_t) só com D_t = 1, com queda = max(−Δlog OI deflacionado, 0) (`comum/canonico.py`: `ocorrencia_queda()` e `intensidade()`).

Os notebooks [Mercado e dados](../notebooks/01_mercado_e_dados.ipynb), [Teoria](../notebooks/02_teoria.ipynb), [Resultados](../notebooks/03_resultados.ipynb) explicam estas figuras na ordem da dissertação.

## Figuras

Clique na prévia para abrir o PDF. O número é o da linha no [manifesto](../reproducao/manifesto_figuras.csv).

<!-- figuras:inicio -->
| | |
|---|---|
| **19. Do valor à quantidade: o OI deflacionado** (cap. 4)<br>[![Do valor à quantidade: o OI deflacionado](figuras/png/decomposicao_oi.png)](figuras/decomposicao_oi.pdf)<br>[PDF](figuras/decomposicao_oi.pdf) · script [`descritiva/fig_deflacao.py`](descritiva/fig_deflacao.py) | **20. A assinatura do squeeze** (cap. 4)<br>[![A assinatura do squeeze](figuras/png/anatomia_squeeze.png)](figuras/anatomia_squeeze.pdf)<br>[PDF](figuras/anatomia_squeeze.pdf) · script [`descritiva/fig_anatomia_squeeze.py`](descritiva/fig_anatomia_squeeze.py) |
| **21. A regra de identificação na prática** (cap. 4)<br>[![A regra de identificação na prática](figuras/png/regra_na_pratica.png)](figuras/regra_na_pratica.pdf)<br>[PDF](figuras/regra_na_pratica.pdf) · script [`descritiva/fig_regra_na_pratica.py`](descritiva/fig_regra_na_pratica.py) | **22. Ocorrência e intensidade em 5 minutos** (cap. 4)<br>[![Ocorrência e intensidade em 5 minutos](figuras/png/intensidade_5min_catalogo.png)](figuras/intensidade_5min_catalogo.pdf)<br>[PDF](figuras/intensidade_5min_catalogo.pdf) · script [`descritiva/fig_intensidade_catalogo.py`](descritiva/fig_intensidade_catalogo.py) |
| **23. O mapa de risco** (cap. 4)<br>[![O mapa de risco](figuras/png/mapa_risco.png)](figuras/mapa_risco.pdf)<br>[PDF](figuras/mapa_risco.pdf) · script [`descritiva/fig_mapa_risco.py`](descritiva/fig_mapa_risco.py) | **24. A escala do evento: 5 minutos e 1 hora** (cap. 4)<br>[![A escala do evento: 5 minutos e 1 hora](figuras/png/granularidade.png)](figuras/granularidade.pdf)<br>[PDF](figuras/granularidade.pdf) · script [`descritiva/fig_granularidade.py`](descritiva/fig_granularidade.py) |
| **25. Calendário e memória** (cap. 4)<br>[![Calendário e memória](figuras/png/sazonalidade_volume.png)](figuras/sazonalidade_volume.pdf)<br>[PDF](figuras/sazonalidade_volume.pdf) · script [`descritiva/fig_sazonalidade.py`](descritiva/fig_sazonalidade.py) | **26. O funding e a direção da cascata** (cap. 4)<br>[![O funding e a direção da cascata](figuras/png/funding_janela.png)](figuras/funding_janela.pdf)<br>[PDF](figuras/funding_janela.pdf) · script [`descritiva/funding_figuras_catalogo.py`](descritiva/funding_figuras_catalogo.py) |
| **27. Por que padronizar o funding** (cap. 4)<br>[![Por que padronizar o funding](figuras/png/funding_padronizacao.png)](figuras/funding_padronizacao.pdf)<br>[PDF](figuras/funding_padronizacao.pdf) · script [`descritiva/funding_figuras.py`](descritiva/funding_figuras.py) | **28. O funding hora a hora** (cap. 4)<br>[![O funding hora a hora](figuras/png/funding_ruido_branco.png)](figuras/funding_ruido_branco.pdf)<br>[PDF](figuras/funding_ruido_branco.pdf) · script [`descritiva/funding_figuras.py`](descritiva/funding_figuras.py) |
| **29. A correlação dia após dia** (cap. 4)<br>[![A correlação dia após dia](figuras/png/funding_rolling_corr.png)](figuras/funding_rolling_corr.pdf)<br>[PDF](figuras/funding_rolling_corr.pdf) · script [`descritiva/funding_figuras.py`](descritiva/funding_figuras.py) | **30. Sintético: a direção se recupera no caso base** (cap. 4)<br>[![Sintético: a direção se recupera no caso base](figuras/png/convergencia.png)](figuras/convergencia.pdf)<br>[PDF](figuras/convergencia.pdf) · script [`sintetico/figuras_finais.py`](sintetico/figuras_finais.py) |
| **31. Sintético: a intensidade revela o regime** (cap. 4)<br>[![Sintético: a intensidade revela o regime](figuras/png/regime.png)](figuras/regime.pdf)<br>[PDF](figuras/regime.pdf) · script [`sintetico/figuras_finais.py`](sintetico/figuras_finais.py) | **32. Sintético: a inversão da direção** (cap. 4)<br>[![Sintético: a inversão da direção](figuras/png/inversao.png)](figuras/inversao.pdf)<br>[PDF](figuras/inversao.pdf) · script [`sintetico/fig_tres_fases.py`](sintetico/fig_tres_fases.py) |
<!-- figuras:fim -->
