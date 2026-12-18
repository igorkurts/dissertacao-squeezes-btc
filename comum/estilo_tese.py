# -*- coding: utf-8 -*-
"""Estilo da tese: `estilo_figuras.aplicar_estilo` mais os ajustes de spines, grade e dpi abaixo.
Serifa, seaborn-whitegrid, grade só em y, spines top/right fora, PDF 300 dpi + PNG 180 dpi, paleta semântica (PALETA)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from estilo_figuras import aplicar_estilo, clean_axis, salvar, PALETA  # noqa: F401

def aplicar():
    aplicar_estilo()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": PALETA["spine"], "axes.grid": True,
                         "axes.grid.axis": "y", "savefig.dpi": 300})
