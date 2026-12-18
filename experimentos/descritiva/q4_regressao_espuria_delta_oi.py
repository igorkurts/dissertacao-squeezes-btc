# -*- coding: utf-8 -*-
"""Q4. Regressao espuria no Delta OI em valor, por evento.

A figura usa os 15 eventos em frequencia de 1h. Para cada evento, escolhe a
hora critica em que o OI deflacionado cai e o preco se move no sentido do
squeeze. A decomposicao e feita nessa hora:

    Delta OI valor ~= contribuicao do preco + contribuicao dos contratos

O painel (a) usa barras horizontais por evento, no estilo da auditoria Q1. Os
paineis (b) e (c) comparam, respectivamente, a parte mecanica do preco e a
parte deflacionada de contratos contra o retorno observado no episodio de 3h
iniciado na hora critica. Usar o episodio, em vez do mesmo candle, evita a
identidade mecanica preco = retorno.

Saidas:
    figuras/q4_regressao_espuria_delta_oi.png/.pdf
    resultados/q4_regressao_espuria_delta_oi_eventos.csv
    resultados/q4_regressao_espuria_delta_oi_resumo.csv
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-eda-mld-final")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

import sys
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import COMUM, DADOS, saida  # noqa: E402
sys.path.insert(0, str(COMUM))
from caminhos import DADOS_BTC, DADOS_SQUEEZES, SAIDAS  # noqa: E402
DADOS_SQUEEZES = DADOS / "squeezes_corrigidos_entradas"   # janelas dos squeezes corrigidos (dados/squeezes_corrigidos_entradas)
SAIDAS = saida("originais")   # saidas/originais/

PASTA = SAIDAS  # saidas/
FIG_PDF = PASTA / "figuras" / "descritiva"          # PDF
FIG_PNG = PASTA / "figuras-png" / "descritiva"      # PNG (prévia)
RES = PASTA / "resultados"
FIG_PDF.mkdir(parents=True, exist_ok=True)
FIG_PNG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

COR_LONG = "#c0392b"
COR_SHORT = "#1f618d"
COR_PRECO = "#f0b429"
COR_CONTRATOS = "#34495e"
COR_TOTAL = "#111111"
COR_REF = "#7f8c8d"

RETORNO_EPISODIO_H = 3
ORDEM_TIPOS = ["long", "short"]
ROTULOS_TIPOS = {
    "long": "Long squeeze",
    "short": "Short squeeze",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 240,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
})


def carregar_janelas_1h() -> pd.DataFrame:
    frames = []
    for split in ["train", "test"]:
        path = DADOS_SQUEEZES / "1h" / split / f"squeezes_1h_{split}.csv"
        frames.append(
            pd.read_csv(
                path,
                parse_dates=["date", "evento", "janela_inicio", "janela_fim"],
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["slug", "date"]).reset_index(drop=True)
    out["tipo_squeeze"] = out["tipo_squeeze"].str.lower()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["oi_valor"] = pd.to_numeric(out["sum_open_interest_value"], errors="coerce")
    out["oi_deflacionado"] = out["oi_valor"] / out["close"]

    grp = out.groupby("slug", sort=False)
    out["delta_oi_valor_pct"] = 100.0 * grp["oi_valor"].pct_change()
    out["delta_oi_defl_pct"] = 100.0 * grp["oi_deflacionado"].pct_change()
    out["contrib_preco_pct"] = out["delta_oi_valor_pct"] - out["delta_oi_defl_pct"]
    out["retorno_candle_pct"] = 100.0 * grp["close"].transform(
        lambda s: np.log(s).diff()
    )
    out["retorno_target_pct"] = 100.0 * pd.to_numeric(
        out["target_return"], errors="coerce"
    )
    return out


def _escolher_hora_critica(g: pd.DataFrame) -> tuple[pd.Series, str]:
    tipo = str(g["tipo_squeeze"].iloc[0]).lower()
    cand = g.dropna(
        subset=[
            "delta_oi_valor_pct",
            "delta_oi_defl_pct",
            "contrib_preco_pct",
            "retorno_candle_pct",
        ]
    ).copy()
    if cand.empty:
        raise ValueError(f"Sem candidatos validos para {g['slug'].iloc[0]}")

    if tipo == "long":
        pool = cand[(cand["delta_oi_defl_pct"] < 0) & (cand["retorno_candle_pct"] < 0)]
        if not pool.empty:
            score = (-pool["delta_oi_defl_pct"]) * (-pool["retorno_candle_pct"])
            return pool.loc[score.idxmax()], "oi_defl_cai_preco_cai"
    elif tipo == "short":
        pool = cand[(cand["delta_oi_defl_pct"] < 0) & (cand["retorno_candle_pct"] > 0)]
        if not pool.empty:
            score = (-pool["delta_oi_defl_pct"]) * pool["retorno_candle_pct"]
            return pool.loc[score.idxmax()], "oi_defl_cai_preco_sobe"

    idx = cand["delta_oi_defl_pct"].idxmin()
    return cand.loc[idx], "fallback_maior_queda_oi_defl"


def construir_eventos(df: pd.DataFrame) -> pd.DataFrame:
    linhas: list[dict[str, object]] = []
    for slug, g in df.groupby("slug", sort=False):
        g = g.sort_values("date").copy()
        crit, criterio = _escolher_hora_critica(g)
        inicio = crit["date"]
        fim = inicio + pd.Timedelta(hours=RETORNO_EPISODIO_H)
        episodio = g[(g["date"] >= inicio) & (g["date"] < fim)]

        denom = abs(float(crit["contrib_preco_pct"])) + abs(float(crit["delta_oi_defl_pct"]))
        share_preco = 100.0 * abs(float(crit["contrib_preco_pct"])) / denom if denom else np.nan

        linhas.append({
            "slug": slug,
            "titulo": crit["titulo_evento"],
            "tipo": crit["tipo_squeeze"],
            "split": crit["split_squeeze"],
            "evento_original": crit["evento"],
            "hora_critica_1h": inicio,
            "criterio_hora_critica": criterio,
            "retorno_episodio_h": RETORNO_EPISODIO_H,
            "retorno_evento_pct": float(episodio["retorno_target_pct"].sum()),
            "retorno_candle_pct": float(crit["retorno_candle_pct"]),
            "delta_oi_valor_pct": float(crit["delta_oi_valor_pct"]),
            "contrib_preco_pct": float(crit["contrib_preco_pct"]),
            "contrib_contratos_pct": float(crit["delta_oi_defl_pct"]),
            "share_preco_abs_pct": float(share_preco),
            "n_candles_episodio": int(len(episodio)),
        })

    eventos = pd.DataFrame(linhas)
    eventos["tipo"] = eventos["tipo"].str.lower()
    return eventos.sort_values(["tipo", "hora_critica_1h"]).reset_index(drop=True)


def construir_resumo(eventos: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "retorno_evento_pct": "retorno_evento_medio_pct",
        "retorno_candle_pct": "retorno_candle_medio_pct",
        "delta_oi_valor_pct": "delta_oi_valor_medio_pct",
        "contrib_preco_pct": "contrib_preco_media_pct",
        "contrib_contratos_pct": "contrib_contratos_media_pct",
        "share_preco_abs_pct": "share_preco_abs_media_pct",
    }
    resumo = (
        eventos.groupby("tipo")
        .agg(
            n_eventos=("slug", "size"),
            **{novo: (col, "mean") for col, novo in cols.items()},
        )
        .reindex(ORDEM_TIPOS)
        .reset_index()
    )

    total = {
        "tipo": "total",
        "n_eventos": int(len(eventos)),
        **{novo: float(eventos[col].mean()) for col, novo in cols.items()},
    }
    resumo = pd.concat([resumo, pd.DataFrame([total])], ignore_index=True)

    resumo["corr_preco_retorno_evento"] = np.nan
    resumo["corr_contratos_retorno_evento"] = np.nan
    for idx, row in resumo.iterrows():
        if row["tipo"] == "total":
            sub = eventos
        else:
            sub = eventos[eventos["tipo"] == row["tipo"]]
        if len(sub) >= 3:
            resumo.loc[idx, "corr_preco_retorno_evento"] = sub[
                "contrib_preco_pct"
            ].corr(sub["retorno_evento_pct"])
            resumo.loc[idx, "corr_contratos_retorno_evento"] = sub[
                "contrib_contratos_pct"
            ].corr(sub["retorno_evento_pct"])
    return resumo


def _pct(x: float, _pos: int | None = None) -> str:
    return f"{x:.0f}%"


def _plot_barras_eventos(ax: plt.Axes, eventos: pd.DataFrame) -> None:
    df_plot = eventos.copy()
    df_plot["tipo_ord"] = df_plot["tipo"].map({"long": 0, "short": 1})
    df_plot = df_plot.sort_values(["tipo_ord", "hora_critica_1h"]).reset_index(drop=True)
    df_plot["rotulo"] = pd.to_datetime(df_plot["evento_original"]).dt.strftime("%d/%m/%Y")

    y = np.arange(len(df_plot))
    cores_contratos = [
        COR_LONG if tipo == "long" else COR_SHORT for tipo in df_plot["tipo"]
    ]
    contratos = df_plot["contrib_contratos_pct"].to_numpy()
    preco = df_plot["contrib_preco_pct"].to_numpy()
    preco_left = np.where(np.sign(contratos) == np.sign(preco), contratos, 0.0)

    barras_c = ax.barh(y, contratos, color=cores_contratos, alpha=0.9, label="contratos")
    for _b, _t in zip(barras_c, df_plot["tipo"]):          # P&B: short com hachura
        if _t == "short":
            _b.set_hatch("////")
    ax.barh(y, preco, left=preco_left, color=COR_PRECO, alpha=0.9, label="preco")
    ax.scatter(
        df_plot["delta_oi_valor_pct"],
        y,
        color=COR_TOTAL,
        zorder=4,
        s=20,
        label="Delta OI em valor",
    )

    ax.axvline(0, color="#333333", lw=0.75)
    if (df_plot["tipo"] == "long").any() and (df_plot["tipo"] == "short").any():
        separador = int((df_plot["tipo"] == "long").sum()) - 0.5
        ax.axhline(separador, color="#d0d0d0", lw=0.8, ls=":")

    preco_fim = preco_left + preco
    x_min = min(0.0, float(contratos.min()), float(preco_fim.min()), float(df_plot["delta_oi_valor_pct"].min()))
    x_max = max(0.0, float(contratos.max()), float(preco_fim.max()), float(df_plot["delta_oi_valor_pct"].max()))
    pad = 0.08 * (x_max - x_min)
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["rotulo"], fontsize=7)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_xlabel("componentes na hora critica de 1h (%)")
    ax.set_title("Painel A — Decomposição por evento", loc="left", fontsize=10)
    ax.tick_params(axis="both", length=0)
    ax.legend(
        handles=[
            Patch(facecolor=COR_LONG, edgecolor="white", label="contratos long"),
            Patch(facecolor=COR_SHORT, edgecolor="white", hatch="////", label="contratos short"),
            Patch(facecolor=COR_PRECO, edgecolor="white", label="preco"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=COR_TOTAL,
                   markersize=4.5, label="Delta OI valor"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=7,
    )


def _scatter_com_jitter(
    eventos: pd.DataFrame,
    x_col: str,
    y_col: str = "retorno_evento_pct",
) -> pd.DataFrame:
    out = eventos.copy()
    out["plot_x"] = out[x_col]
    out["plot_y"] = out[y_col]

    # Dois eventos de short squeeze compartilham a mesma hora critica. O jitter
    # e apenas visual e pequeno, para que os 15 pontos sejam visiveis.
    key = out[["plot_x", "plot_y"]].round(6).astype(str).agg("|".join, axis=1)
    for _, idxs in out.groupby(key).groups.items():
        idxs = list(idxs)
        if len(idxs) <= 1:
            continue
        offsets = np.linspace(-0.07, 0.07, len(idxs))
        out.loc[idxs, "plot_x"] = out.loc[idxs, "plot_x"].to_numpy() + offsets
        out.loc[idxs, "plot_y"] = out.loc[idxs, "plot_y"].to_numpy() - offsets
    return out


def _plot_scatter(
    ax: plt.Axes,
    eventos: pd.DataFrame,
    x_col: str,
    titulo: str,
    xlabel: str,
    diagonal: bool = False,
    mostrar_legenda: bool = False,
    mostrar_ylabel: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    plot_df = _scatter_com_jitter(eventos, x_col=x_col)
    for tipo, cor in [("long", COR_LONG), ("short", COR_SHORT)]:
        sub = plot_df[plot_df["tipo"] == tipo]
        ax.scatter(
            sub["plot_x"],
            sub["plot_y"],
            s=48,
            marker="o" if tipo == "long" else "s",   # P&B: long círculo, short quadrado
            color=cor,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            label=f"{ROTULOS_TIPOS[tipo]} (n={len(sub)})",
            zorder=3,
        )

    x_vals = eventos[x_col].to_numpy()
    y_vals = eventos["retorno_evento_pct"].to_numpy()
    if xlim is None:
        x_pad = 0.08 * (np.nanmax(x_vals) - np.nanmin(x_vals))
        xlim = (float(np.nanmin(x_vals) - x_pad), float(np.nanmax(x_vals) + x_pad))
    if ylim is None:
        y_pad = 0.08 * (np.nanmax(y_vals) - np.nanmin(y_vals))
        ylim = (float(np.nanmin(y_vals) - y_pad), float(np.nanmax(y_vals) + y_pad))

    if diagonal:
        lim_min = min(xlim[0], ylim[0])
        lim_max = max(xlim[1], ylim[1])
        xlim = (lim_min, lim_max)
        ylim = (lim_min, lim_max)
        ax.plot(
            [lim_min, lim_max],
            [lim_min, lim_max],
            color=COR_REF,
            lw=1.1,
            ls=(0, (4, 3)),
            label="1:1",
            zorder=1,
        )
        ax.set_aspect("equal", adjustable="box")

    ax.axhline(0, color="#333333", lw=0.75, alpha=0.65)
    ax.axvline(0, color="#333333", lw=0.75, alpha=0.65)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"retorno {RETORNO_EPISODIO_H}h (%)" if mostrar_ylabel else "")
    corr = eventos[x_col].corr(eventos["retorno_evento_pct"])
    ax.set_title(f"{titulo}  (r={corr:.2f})".replace(".", ","), loc="left", fontsize=10)
    ax.tick_params(axis="both", length=0)

    if mostrar_legenda:
        ax.legend(loc="lower right", frameon=False, fontsize=8)


def plotar(eventos: pd.DataFrame, resumo: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.4, 5.4),
        gridspec_kw={"width_ratios": [1.35, 1.05, 1.05]},
        constrained_layout=True,
    )

    _plot_barras_eventos(axes[0], eventos)

    y_vals = eventos["retorno_evento_pct"].to_numpy()
    y_pad = 0.08 * (np.nanmax(y_vals) - np.nanmin(y_vals))
    ylim_compartilhado = (
        float(np.nanmin(y_vals) - y_pad),
        float(np.nanmax(y_vals) + y_pad),
    )

    _plot_scatter(
        axes[1],
        eventos,
        x_col="contrib_preco_pct",
        titulo="Painel B — Bruto",
        xlabel="parte preco no Delta OI (%)",
        diagonal=True,
        mostrar_legenda=True,
        mostrar_ylabel=True,
        ylim=ylim_compartilhado,
    )
    _plot_scatter(
        axes[2],
        eventos,
        x_col="contrib_contratos_pct",
        titulo="Painel C — Deflacionado",
        xlabel="Delta OI deflacionado (%)",
        diagonal=False,
        mostrar_legenda=False,
        mostrar_ylabel=False,
        ylim=ylim_compartilhado,
    )
    fig.savefig(FIG_PNG / "decomposicao_oi.png", bbox_inches="tight")
    fig.savefig(FIG_PDF / "decomposicao_oi.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dados = carregar_janelas_1h()
    eventos = construir_eventos(dados)
    resumo = construir_resumo(eventos)

    eventos.to_csv(RES / "q4_regressao_espuria_delta_oi_eventos.csv", index=False)
    resumo.to_csv(RES / "q4_regressao_espuria_delta_oi_resumo.csv", index=False)
    plotar(eventos, resumo)

    print("Eventos:", len(eventos), eventos["tipo"].value_counts().to_dict())
    print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()
