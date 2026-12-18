# -*- coding: utf-8 -*-
"""caminhos.py — Fonte única dos caminhos do projeto.

Todos os scripts resolvem dados, resultados e saídas a partir daqui. Se a estrutura mudar, só este
arquivo muda.

Uso num script em qualquer pasta do repositório::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
    from caminhos import DADOS_BTC, RES_MODELO, SAIDAS

Regra: os scripts LEEM de dados/ e de <tema>/resultados/ e ESCREVEM só em saidas/ (não versionado).
"""
from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]          # raiz do repositório (comum/ fica na raiz)
COMUM = RAIZ / "comum"

# Dados (versionados)
DADOS = RAIZ / "dados"
DADOS_BTC = DADOS / "btc"                           # dataset_tese_btc_{TRAIN,TEST}.csv (1 h) e _5m_
DADOS_SQUEEZES = DADOS / "squeezes"                 # 15 squeezes noticiados: metadados/, 1h/, 5m/
DADOS_SINTETICO = DADOS / "sintetico"
DADOS_EXTERNOS = DADOS / "externos"                 # Yahoo Finance, Hyperliquid
DADOS_BRUTOS = DADOS / "brutos"                     # cache de download da Binance (não versionado)

# Resultados pré-computados, um por tema (lidos pelos scripts de figura)
RES_ECONOMIA = RAIZ / "economia" / "resultados"
RES_EXPERIMENTOS = RAIZ / "experimentos" / "resultados"
RES_MODELO = RAIZ / "modelo" / "resultados"
RES_TEORIA = RAIZ / "teoria" / "resultados"
PROB_REGIME = RES_MODELO / "probabilidades_suavizadas.csv"   # regime de 1 h (HMM de 19/06)

# Tudo o que os scripts escrevem (figuras, PNGs de prévia, tabelas); não versionado
SAIDAS = RAIZ / "saidas"
SAIDAS_JSON = SAIDAS / "json"                       # números que os scripts de figura gravam

MPL_CACHE = SAIDAS / ".matplotlib-cache"


def saida(sub: str) -> Path:
    """Pasta de saída de uma figura, dentro de saidas/ (criada se não existir)."""
    p = SAIDAS / sub
    p.mkdir(parents=True, exist_ok=True)
    return p

