# modelo/

O modelo da dissertação aplicado aos dados reais de BTCUSDT (capítulo 4): a direção do *squeeze* pelo *funding*, os resíduos do modelo horário, o regime de três estados em 5 minutos (calmo, intenso e intenso-volátil) e a volatilidade estocástica. São 12 figuras.

| Pasta | O que tem |
|---|---|
| [`figuras/`](figuras/) | as 12 figuras aprovadas, em PDF; prévias em PNG em `figuras/png/` |
| [`direcao/`](direcao/) | `direcao_catalogo.py`: a direção (Teste A) nas 15 notícias, nos 12 *squeezes* corrigidos e nas cascatas do catálogo; `estac_funding_foco.py`: o *funding* em torno da virada de fase de 10/07/2025 |
| [`residuos/`](residuos/) | a FAC do resíduo ao quadrado do modelo horário |
| [`regime/`](regime/) | a cadeia de três estados em 5 min: o estado volátil × as cascatas e o alarme. `rbpf_comum_hmm3.py` tem as funções comuns |
| [`volatilidade/`](volatilidade/) | FAC de r², PIT do resíduo, VB-Kalman-t, ruído da linearização e `pf_volatilidade_diagnosticos.py`, o filtro de partículas de volatilidade com dados reais (log-verossimilhança fora da amostra 18 776,7; φ 0,956; γ 0,079; Ljung-Box de z² 0,501) |
| `fig_direcao_residuos_regime.py` | as figuras da virada média da direção, dos resíduos por decil, da cadeia de três estados e de uma hora de cada estado |
| [`resultados/`](resultados/) | o que as figuras leem pronto: a cadeia de três estados (`hmm3_volatil.json`, probabilidades filtradas em `probabilidades_hmm3_volatil_5m.csv.gz`), a direção (`direcao_catalogo.json`), as tabelas do filtro de partículas, os resíduos do nível local e do VB-Kalman-t e as probabilidades do regime de 1 h |

**Estimações.** A cadeia de três estados e o catálogo de cascatas entram como resultados prontos (os scripts de estimação não estão no repositório). `direcao_catalogo.py` e `pf_volatilidade_diagnosticos.py` refazem os seus resultados do começo ao fim, e o notebook do modelo confere que saem iguais, byte a byte, aos de `resultados/`. Os scripts de figura só leem `resultados/`, com uma exceção declarada: `fig_direcao_residuos_regime.py` (figura `qq_mapa_calor`) reestima σε e ση por máxima verossimilhança no treino.

Os notebooks [Mercado e dados](../notebooks/01_mercado_e_dados.ipynb), [Teoria](../notebooks/02_teoria.ipynb), [Resultados](../notebooks/03_resultados.ipynb) explicam estas figuras na ordem da dissertação.

## Figuras

Clique na prévia para abrir o PDF. O número é o da linha no [manifesto](../reproducao/manifesto_figuras.csv).

<!-- figuras:inicio -->
| | |
|---|---|
| **33. A direção cascata a cascata** (cap. 4)<br>[![A direção cascata a cascata](figuras/png/direcao_virada_media.png)](figuras/direcao_virada_media.pdf)<br>[PDF](figuras/direcao_virada_media.pdf) · script [`fig_direcao_residuos_regime.py`](fig_direcao_residuos_regime.py) | **34. O funding em torno da virada** (cap. 4)<br>[![O funding em torno da virada](figuras/png/estac_funding_foco.png)](figuras/estac_funding_foco.pdf)<br>[PDF](figuras/estac_funding_foco.pdf) · script [`direcao/estac_funding_foco.py`](direcao/estac_funding_foco.py) |
| **35. A cauda do resíduo** (cap. 4)<br>[![A cauda do resíduo](figuras/png/qq_mapa_calor.png)](figuras/qq_mapa_calor.pdf)<br>[PDF](figuras/qq_mapa_calor.pdf) · script [`fig_direcao_residuos_regime.py`](fig_direcao_residuos_regime.py) | **36. A memória do resíduo** (cap. 4)<br>[![A memória do resíduo](figuras/png/acf_residuo_quadrado.png)](figuras/acf_residuo_quadrado.pdf)<br>[PDF](figuras/acf_residuo_quadrado.pdf) · script [`residuos/residuo_direcao_diagnosticos.py`](residuos/residuo_direcao_diagnosticos.py) |
| **37. A cadeia de três estados** (cap. 4)<br>[![A cadeia de três estados](figuras/png/H1_circulos.png)](figuras/H1_circulos.pdf)<br>[PDF](figuras/H1_circulos.pdf) · script [`fig_direcao_residuos_regime.py`](fig_direcao_residuos_regime.py) | **38. Uma hora de cada estado** (cap. 4)<br>[![Uma hora de cada estado](figuras/png/H0_estados_velas.png)](figuras/H0_estados_velas.pdf)<br>[PDF](figuras/H0_estados_velas.pdf) · script [`fig_direcao_residuos_regime.py`](fig_direcao_residuos_regime.py) |
| **39. O estado volátil e a cascata** (cap. 4)<br>[![O estado volátil e a cascata](figuras/png/volatil_x_cascata.png)](figuras/volatil_x_cascata.pdf)<br>[PDF](figuras/volatil_x_cascata.pdf) · script [`regime/volatil_x_cascata.py`](regime/volatil_x_cascata.py) | **40. O alarme** (cap. 4)<br>[![O alarme](figuras/png/H5_alarme.png)](figuras/H5_alarme.pdf)<br>[PDF](figuras/H5_alarme.pdf) · script [`regime/alarme_didatico.py`](regime/alarme_didatico.py) |
| **41. A memória do retorno ao quadrado** (cap. 4)<br>[![A memória do retorno ao quadrado](figuras/png/acf_r2.png)](figuras/acf_r2.pdf)<br>[PDF](figuras/acf_r2.pdf) · script [`volatilidade/acf_r2.py`](volatilidade/acf_r2.py) | **42. O resíduo do nível local gaussiano** (cap. 4)<br>[![O resíduo do nível local gaussiano](figuras/png/qq_pit_residuo.png)](figuras/qq_pit_residuo.pdf)<br>[PDF](figuras/qq_pit_residuo.pdf) · script [`volatilidade/qq_pit_residuo.py`](volatilidade/qq_pit_residuo.py) |
| **43. A t-Student corrige a forma** (cap. 4)<br>[![A t-Student corrige a forma](figuras/png/vbkalman_t_volatilidade.png)](figuras/vbkalman_t_volatilidade.pdf)<br>[PDF](figuras/vbkalman_t_volatilidade.pdf) · script [`volatilidade/vbkalman_t_volatilidade.py`](volatilidade/vbkalman_t_volatilidade.py) | **44. O ruído da linearização** (cap. 4)<br>[![O ruído da linearização](figuras/png/ruido_linearizacao.png)](figuras/ruido_linearizacao.pdf)<br>[PDF](figuras/ruido_linearizacao.pdf) · script [`volatilidade/ruido_linearizacao.py`](volatilidade/ruido_linearizacao.py) |
<!-- figuras:fim -->
