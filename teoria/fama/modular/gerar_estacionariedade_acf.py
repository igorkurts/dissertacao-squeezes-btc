# -*- coding: utf-8 -*-
"""Gera a figura `memoria/estacionariedade_acf` do cap. 3 (premissas da estacionariedade fraca e ACF).

Entrada mínima para `plot_estacionariedade_acf.gerar_plot_estacionariedade_acf`; gera só esta figura. Saída: saidas/fundamentos/memoria/fama_estacionariedade_acf.pdf.
"""
from geradores_series import gerar_series_fama
from plot_estacionariedade_acf import gerar_plot_estacionariedade_acf

if __name__ == "__main__":
    gerar_plot_estacionariedade_acf(gerar_series_fama())
