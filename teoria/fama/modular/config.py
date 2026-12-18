from pathlib import Path
import os
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import MPL_CACHE, SAIDAS  # noqa: E402

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(MPL_CACHE),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = SAIDAS / "fundamentos" / "resultados"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figuras: saidas/fundamentos/, organizadas por secao.
FIG_BASE = SAIDAS / "fundamentos"
SECAO_POR_FIGURA = {
    "fama_estacionariedade_acf": "memoria",
    "fama_acf_pacf_memorias": "memoria",
    "fama_pacf_assinaturas": "memoria",
}


def pasta_figura(nome_base):
    pasta = FIG_BASE / SECAO_POR_FIGURA.get(nome_base, "fama")
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.autolayout": True,
    }
)

AZUL = "#1f77b4"
VERDE = "#16833a"
VERDE_ESCURO = "#0f5f2a"
VERDE_CLARO = "#41ab5d"
LARANJA = "#ff7f0e"
ROXO = "#7b3f98"
CINZA = "#444444"
CINZA_CLARO = "#888888"


def pvalor(valor):
    if valor is None or not np.isfinite(valor):
        return "n/a"
    if valor < 0.001:
        return "<0.001"
    return f"{valor:.3f}"


def salvar_figura(fig, nome_base):
    pasta = pasta_figura(nome_base)
    for ext, dpi in (("pdf", 300), ("png", 180)):
        fig.savefig(pasta / f"{nome_base}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
