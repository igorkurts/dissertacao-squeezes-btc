# dados/baixar_dados/

Scripts que baixam os dados públicos da Binance e montam as bases de BTCUSDT (futuro perpétuo) em 1 h e 5 min.

> **Atenção.** A base da tese é a de **19/06/2026**, que já está em `dados/btc/` (SHA-256 em `dados/README.md`). Um download novo **não** reproduz a tese: o de 30/09/2026 saiu com uma hora a menos no TRAIN e sete a mais no TEST, e mudou a log-verossimilhança do filtro de partículas de 18 776,7 para 18 812,4. Use estes scripts para estudar a sensibilidade aos dados, não para regenerar as figuras.

| Script | O que faz |
|---|---|
| `baixar_btc_mensal.py` | Baixa os candles mensais (`data.binance.vision`), as métricas diárias de open interest e o funding (API pública da Binance), guarda o cache bruto em `dados/brutos/` (fora do git) e chama o preparador. **Sobrescreve `dados/btc/`.** |
| `preparar_dados_btc.py` | Junta candles, open interest e funding nas bases `dataset_tese_btc_{TRAIN,TEST}.csv` (1 h) e `dataset_tese_btc_5m_{TRAIN,TEST}.csv` (5 min), com o retorno, o z do funding (janela causal de 720 h) e o fluxo de ordens. |
| `corrigir_funding_hora.py` | Põe a troca do funding na vela da liquidação (0 h, 8 h e 16 h UTC) nas duas bases (correção de 03/11/2026): 539 ciclos entravam uma vela depois, por causa do carimbo em milissegundos da API. Ajusta `funding_prev`, a média, o desvio e o z da janela de 720 h por diferença, preservando a janela original, e atualiza as cópias em `dados_limpos_1h.csv` e nas janelas dos squeezes. Guarda os originais em `dados/_pre_funding_20261103/`. Idempotente. Num download novo não é preciso: a preparação já arredonda o carimbo. |
| `z_funding_taxa_corrente.py` | Troca o numerador do z do funding para a taxa da própria hora, z_t = (fr_t − μ_t)/σ_t, com μ_t e σ_t nas 720 h até t−1 (mudança de 03/11/2026). Só a coluna `funding_zscore` muda, nas 1.701 velas em que a taxa troca, nas duas bases e nas cópias. Originais em `dados/_pre_funding_z_20261103/`. Idempotente; `--dry-run` só mede. |
| `corrigir_alinhamento_5m.py` | Corrige o alinhamento do open interest na base de 5 min (correção de 16/10/2026): a linha T passa a carregar o OI do instante T+5, o mesmo do `close`. A base de 1 h não muda. Guarda os originais como `*_pre_alinhamento_20261016.csv`. |

Ordem:

```bash
.venv/bin/python dados/baixar_dados/baixar_btc_mensal.py
```

```bash
.venv/bin/python dados/baixar_dados/corrigir_alinhamento_5m.py dados/btc
```

Dados externos (Yahoo Finance e Hyperliquid, cap. 1 e 2) ficam em `dados/externos/`. Os próprios scripts de `economia/` os baixam quando rodados sem `--offline`; o manifesto usa a cópia guardada.

Depois de qualquer download, rode a auditoria antes de qualquer figura:

```bash
.venv/bin/python reproducao/auditoria_dados.py
```
