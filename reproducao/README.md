# reproducao/

Como refazer tudo e conferir que os dados estão certos.

| Arquivo | O que faz |
|---|---|
| `test_canonico.py` | os nove testes das invariantes: definições canônicas, split, intensidade, *funding* na hora da liquidação, *z* com fr_t, âncoras numéricas. Roda em cerca de 2 s |
| `auditoria_dados.py` | a auditoria que vem antes de qualquer experimento: datas, número de velas, buracos, SHA-256 das bases, *z* do *funding* causal, intensidade, split, os 15 eventos, vazamento |
| `manifesto_figuras.csv` | uma linha por figura: caminho no LaTeX (`figura`), arquivo no repositório (`arquivo`), script, argumentos, onde o script grava (`saida`) e estado |
| `reproduzir.py` | refaz as figuras a partir do manifesto, numa cópia temporária do repositório |
| `comparar_pdf.py` | compara duas figuras pixel a pixel (usado pelos notebooks) |
| `galerias.py` | escreve as galerias de figuras dos README de `economia/`, `teoria/`, `experimentos/` e `modelo/` |

## Comandos

Testes e auditoria:

```bash
.venv/bin/python reproducao/test_canonico.py
```

```bash
.venv/bin/python reproducao/auditoria_dados.py
```

Todas as figuras, numa pasta nova (cerca de 7 min):

```bash
.venv/bin/python reproducao/reproduzir.py --saida saidas/regeneradas
```

Uma figura só (pelo caminho do LaTeX):

```bash
.venv/bin/python reproducao/reproduzir.py --so descritiva/mapa_risco.pdf --saida saidas/mapa
```

Refazer e copiar as aprovadas para `<tema>/figuras/`, com as prévias em PNG, e depois atualizar as galerias:

```bash
.venv/bin/python reproducao/reproduzir.py --saida saidas/regeneradas --atualizar-figuras
```

```bash
.venv/bin/python reproducao/galerias.py
```

Montar a pasta de figuras do LaTeX (os caminhos que o LaTeX usa, `figuras/<pasta>/<nome>.pdf`):

```bash
.venv/bin/python reproducao/reproduzir.py --overleaf saidas/overleaf/figuras
```

As prévias em PNG são feitas com o `sips` do macOS.

## Conferência

Com o ambiente de `requirements.txt`, `reproduzir.py` refaz as 54 figuras (52 da tese e 2 animações) sem falha, e as 54 saem idênticas, pixel a pixel, às de `<tema>/figuras/`. Cada notebook em [`notebooks/`](../notebooks/) faz essa conferência para as suas figuras na última célula.
