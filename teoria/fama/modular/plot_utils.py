import numpy as np
from statsmodels.tsa.stattools import acf


def padronizar(serie):
    serie = np.asarray(serie, dtype=float)
    desvio = np.std(serie)
    if desvio == 0:
        return serie - np.mean(serie)
    return (serie - np.mean(serie)) / desvio


def desenhar_acf_manual(ax, serie, cor, titulo, lags=40, ylim=(-0.18, 0.62)):
    serie = np.asarray(serie, dtype=float)
    valores = acf(serie, nlags=lags, fft=False)[1:]
    x = np.arange(1, lags + 1)
    ic = 1.96 / np.sqrt(len(serie))

    ax.axhspan(-ic, ic, color=cor, alpha=0.12, linewidth=0, zorder=0)
    ax.vlines(x, 0, valores, color=cor, linewidth=1.1, alpha=0.55, zorder=2)
    ax.scatter(x, valores, color=cor, s=16, alpha=0.88, linewidth=0, zorder=3)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.62)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Defasagem")
    ax.set_ylabel("Autocorrelação")
    ax.set_xlim(0.5, lags + 0.5)
    ax.set_ylim(*ylim)


def desenhar_impulso(ax, resposta, cor, titulo, label):
    h = np.arange(len(resposta))
    ax.plot(h, resposta, color=cor, linewidth=2.7, marker="o", markersize=3.0, label=label)
    ax.axhline(0, color="black", linewidth=0.9, alpha=0.55)
    ax.set_title(titulo, fontweight="bold")
    ax.set_xlabel("Horizonte")
    ax.set_ylabel("Resposta")
    ax.set_xlim(0, len(resposta) - 1)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.90)
