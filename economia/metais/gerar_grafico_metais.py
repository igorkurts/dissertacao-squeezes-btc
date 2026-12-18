# -*- coding: utf-8 -*-
"""Gera graficos introdutorios de ouro, prata e perps on-chain.

Saidas principais:
    dados/externos/metais/metais_futuros_yahoo.csv (cache local da série do Yahoo, não versionado)
    saidas/introducao/ouro_trading_volume_perps.png
    saidas/introducao/ouro_trading_volume_perps.pdf
    saidas/introducao/prata_trading_volume_perps.png
    saidas/introducao/prata_trading_volume_perps.pdf

Saidas opcionais, se a API da Hyperliquid responder:
    dados/externos/metais/hyperliquid_xyz_contexto.csv
    dados/externos/metais/hyperliquid_xyz_candles_1h.csv
    saidas/introducao/eventos_maior_volume_perp_metais.csv
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_EXTERNOS, MPL_CACHE, SAIDAS  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from estilo_figuras import aplicar_estilo, clean_axis  # noqa: E402


DATA_DIR = DADOS_EXTERNOS / "metais"                 # cache Yahoo + Hyperliquid (--offline le daqui)
FIGURES_DIR = SAIDAS / "introducao"
RESULTS_DIR = SAIDAS / "introducao"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"

# cores da fig. 1: velas de alta e de baixa, volume COMEX e a faixa dos dias de maior volume do perp
UP_COLOR, DOWN_COLOR = "#20834d", "#b6423c"
COMEX_VOLUME_COLOR = "#c3c7cc"
BAND_COLOR = "#d6d9de"


@dataclass(frozen=True)
class MetalSpec:
    ticker: str
    asset: str
    contract_size_oz: float
    color: str


METALS = (
    MetalSpec("GC=F", "Ouro (GC=F)", 100.0, "#b8872b"),
    MetalSpec("SI=F", "Prata (SI=F)", 5_000.0, "#58606a"),
)

ASSET_MAP = {
    "GOLD": {
        "asset": "Ouro (GC=F)",
        "label": "Ouro",
        "slug": "ouro",
        "color": "#b8872b",
    },
    "SILVER": {
        "asset": "Prata (SI=F)",
        "label": "Prata",
        "slug": "prata",
        "color": "#58606a",
    },
}


def ensure_dirs() -> None:
    for path in (DATA_DIR, FIGURES_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _flatten_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def download_futures(start: str, end: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for spec in METALS:
        raw = yf.download(
            spec.ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        raw = _flatten_yfinance_columns(raw)
        if raw.empty:
            raise RuntimeError(f"Nenhum dado retornado para {spec.ticker}.")

        cols = ["Open", "High", "Low", "Close", "Volume"]
        df = raw.loc[:, cols].rename(columns=str.lower).copy()
        df.index.name = "date"
        df = df.reset_index()
        df["asset"] = spec.asset
        df["ticker"] = spec.ticker
        df["contract_size_oz"] = spec.contract_size_oz
        df["notional_volume_usd"] = (
            df["close"] * df["volume"] * df["contract_size_oz"]
        )
        df["log_return"] = np.log(df["close"]).diff()
        hl_term = np.log(df["high"] / df["low"]) ** 2
        df["vol_parkinson_10d"] = np.sqrt(
            (252.0 / (4.0 * np.log(2.0))) * hl_term.rolling(10).mean()
        )
        first_close = df["close"].dropna().iloc[0]
        df["price_index"] = 100.0 * df["close"] / first_close
        df["notional_volume_usd_ma5"] = (
            df["notional_volume_usd"].rolling(5, min_periods=1).mean()
        )
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(DATA_DIR / "metais_futuros_yahoo.csv", index=False)
    return out


def _series_by_asset(df: pd.DataFrame, column: str) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for asset, sub in df.groupby("asset", sort=False):
        result[asset] = sub.set_index("date")[[column]].sort_index()
    return result


def _format_billions(value: float, _pos: int) -> str:
    return f"{value / 1e9:.1f}"


def _format_price(value: float, _pos: int) -> str:
    return f"{value:,.0f}".replace(",", ".")


def plot_futures(df: pd.DataFrame) -> Path:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12.6, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]},
    )

    color_by_asset = {spec.asset: spec.color for spec in METALS}
    title = "Ouro e prata: preco, volatilidade realizada e volume negociado"
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.985)

    for asset, sub in df.groupby("asset", sort=False):
        sub = sub.sort_values("date")
        color = color_by_asset.get(asset, "#333333")
        axes[0].plot(sub["date"], sub["price_index"], lw=2.1, color=color, label=asset)
        axes[1].plot(
            sub["date"],
            100.0 * sub["vol_parkinson_10d"],
            lw=1.9,
            color=color,
            label=asset,
        )
        axes[2].plot(
            sub["date"],
            sub["notional_volume_usd_ma5"],
            lw=1.9,
            color=color,
            label=asset,
        )

    for ax in axes:
        ax.axvspan(pd.Timestamp("2025-10-01"), pd.Timestamp("2025-10-31"), color="#58606a", alpha=0.08)
        ax.axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-31"), color="#b8872b", alpha=0.09)
        ax.grid(True, alpha=0.28)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Indice\n(inicio=100)")
    axes[1].set_ylabel("Vol. realizada\n10d, % a.a.")
    axes[2].set_ylabel("Volume nocional\nUS$ bi")
    axes[2].yaxis.set_major_formatter(plt.FuncFormatter(_format_billions))

    axes[0].legend(loc="upper left", ncols=2, frameon=False)
    axes[0].text(
        pd.Timestamp("2025-10-03"),
        axes[0].get_ylim()[1] * 0.94,
        "out/2025\nstress prata",
        color="#4d535a",
        fontsize=9,
        va="top",
    )
    axes[0].text(
        pd.Timestamp("2026-01-03"),
        axes[0].get_ylim()[1] * 0.94,
        "jan/2026\nstress ouro",
        color="#8a641d",
        fontsize=9,
        va="top",
    )

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
    axes[-1].set_xlabel("Data")

    note = (
        "Fonte: Yahoo Finance, futuros COMEX GC=F e SI=F. "
        "Volume nocional aproximado = contratos x preco x tamanho padrao do contrato; "
        "volatilidade por estimador de Parkinson em janela movel de 10 pregoes."
    )
    fig.text(0.01, 0.012, note, fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))

    output_base = FIGURES_DIR / "metais_preco_volatilidade_volume"
    fig.savefig(output_base.with_suffix(".png"), dpi=220)
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)
    return output_base.with_suffix(".pdf")


def hyperliquid_post(payload: dict[str, Any]) -> Any:
    response = requests.post(HL_INFO_URL, json=payload, timeout=20)
    response.raise_for_status()
    return response.json()


def _to_float(value: Any) -> float:
    if value is None:
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def fetch_hyperliquid_context() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    last_error: Exception | None = None
    snapshot_time_utc = pd.Timestamp.utcnow().isoformat()

    for dex in ("xyz", "trade", "trade.xyz"):
        try:
            payload = {"type": "metaAndAssetCtxs", "dex": dex}
            data = hyperliquid_post(payload)
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            continue

        if not isinstance(data, list) or len(data) != 2:
            continue
        meta, contexts = data
        universe = meta.get("universe", []) if isinstance(meta, dict) else []
        for asset_meta, ctx in zip(universe, contexts, strict=False):
            name = str(asset_meta.get("name", ""))
            clean_name = name.split(":")[-1].upper()
            if clean_name not in {"GOLD", "SILVER", "XAU", "XAG"}:
                continue
            mark_px = _to_float(ctx.get("markPx"))
            open_interest = _to_float(ctx.get("openInterest"))
            row = {
                "snapshot_time_utc": snapshot_time_utc,
                "dex": dex,
                "symbol": clean_name,
                "api_symbol": name,
                "max_leverage": asset_meta.get("maxLeverage"),
                "mark_px": mark_px,
                "oracle_px": _to_float(ctx.get("oraclePx")),
                "funding": _to_float(ctx.get("funding")),
                "open_interest_contracts": open_interest,
                "open_interest_usd": open_interest * mark_px,
                "volume_24h_usd": _to_float(ctx.get("dayNtlVlm")),
                "raw_context": json.dumps(ctx, sort_keys=True),
            }
            rows.append(row)

        if rows:
            break

    if not rows and last_error is not None:
        print(f"Aviso: contexto Hyperliquid indisponivel: {last_error}")

    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(DATA_DIR / "hyperliquid_xyz_contexto.csv", index=False)
    return out


def fetch_hyperliquid_candles(start: str, end: str, interval: str = "1h") -> pd.DataFrame:
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    coin_variants = {
        "GOLD": ("xyz:GOLD", "GOLD"),
        "SILVER": ("xyz:SILVER", "SILVER"),
    }
    rows: list[dict[str, Any]] = []

    for symbol, candidates in coin_variants.items():
        selected_coin = None
        candles: list[dict[str, Any]] = []
        for coin in candidates:
            payload = {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": start_ms,
                    "endTime": end_ms,
                },
            }
            try:
                data = hyperliquid_post(payload)
            except Exception:
                continue
            if isinstance(data, list) and data:
                selected_coin = coin
                candles = data
                break

        if not candles:
            continue

        for candle in candles:
            close = _to_float(candle.get("c"))
            volume = _to_float(candle.get("v"))
            rows.append(
                {
                    "symbol": symbol,
                    "coin": selected_coin,
                    "time": pd.to_datetime(candle.get("t"), unit="ms", utc=True),
                    "open": _to_float(candle.get("o")),
                    "high": _to_float(candle.get("h")),
                    "low": _to_float(candle.get("l")),
                    "close": close,
                    "volume_contracts": volume,
                    "notional_volume_usd": close * volume,
                    "trades": candle.get("n"),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(DATA_DIR / f"hyperliquid_xyz_candles_{interval}.csv", index=False)
    return out


def plot_hyperliquid(candles: pd.DataFrame, context: pd.DataFrame) -> Path | None:
    if candles.empty and context.empty:
        return None

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 7.4), sharex=False)
    fig.suptitle("Perps on-chain de ouro e prata em Hyperliquid/trade.xyz", fontsize=15, fontweight="bold")

    colors = {"GOLD": "#b8872b", "SILVER": "#58606a"}

    if not candles.empty:
        daily_frames = []
        candles = candles.assign(date=lambda x: pd.to_datetime(x["time"]).dt.tz_convert(None))
        for symbol, sub in candles.groupby("symbol", sort=False):
            daily_sub = (
                sub.set_index("date")
                .resample("1D")
                .agg(close=("close", "last"), notional_volume_usd=("notional_volume_usd", "sum"))
                .dropna()
                .reset_index()
            )
            daily_sub["symbol"] = symbol
            daily_sub["price_index"] = 100.0 * daily_sub["close"] / daily_sub["close"].iloc[0]
            daily_frames.append(daily_sub)
        daily = pd.concat(daily_frames, ignore_index=True)
        for symbol, sub in daily.groupby("symbol"):
            axes[0].plot(
                sub["date"],
                sub["price_index"],
                color=colors.get(symbol, "#333333"),
                lw=2,
                label=symbol,
            )
            axes[1].plot(
                sub["date"],
                sub["notional_volume_usd"],
                color=colors.get(symbol, "#333333"),
                lw=1.8,
                label=symbol,
            )
        axes[0].set_ylabel("Indice de preco\n(inicio=100)")
        axes[1].set_ylabel("Volume diario\nUS$ bi")
        axes[1].yaxis.set_major_formatter(plt.FuncFormatter(_format_billions))
        axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))
    else:
        axes[0].axis("off")
        axes[1].axis("off")

    for ax in axes:
        ax.grid(True, alpha=0.28)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", ncols=2, frameon=False)

    if not context.empty:
        summary = []
        for _, row in context.iterrows():
            oi = row.get("open_interest_usd", np.nan)
            vol = row.get("volume_24h_usd", np.nan)
            summary.append(f"{row['symbol']}: OI USD {oi/1e6:,.1f} mi; vol. 24h USD {vol/1e6:,.1f} mi")
        fig.text(0.01, 0.035, "Snapshot: " + " | ".join(summary), fontsize=8.5, color="#555555")

    fig.text(
        0.01,
        0.012,
        "Fonte: Hyperliquid public Info API. Candles historicos dependem da disponibilidade dos mercados HIP-3.",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.955))

    output_base = FIGURES_DIR / "metais_perps_hyperliquid"
    fig.savefig(output_base.with_suffix(".png"), dpi=220)
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)
    return output_base.with_suffix(".pdf")


def daily_hyperliquid_candles(candles: pd.DataFrame) -> pd.DataFrame:
    if candles.empty:
        return pd.DataFrame()

    daily = (
        candles.assign(date=lambda x: pd.to_datetime(x["time"]).dt.tz_convert(None).dt.normalize())
        .sort_values(["symbol", "date", "time"])
        .groupby(["symbol", "date"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            notional_volume_usd=("notional_volume_usd", "sum"),
            trades=("trades", "sum"),
        )
    )
    return daily


def _draw_candles(ax: plt.Axes, data: pd.DataFrame) -> None:
    if data.empty:
        return

    dates = mdates.date2num(pd.to_datetime(data["date"]))
    width = 0.62
    for x, (_, row) in zip(dates, data.iterrows(), strict=False):
        open_px = float(row["open"])
        close_px = float(row["close"])
        high_px = float(row["high"])
        low_px = float(row["low"])
        up = close_px >= open_px
        color = UP_COLOR if up else DOWN_COLOR
        ax.vlines(x, low_px, high_px, color=color, linewidth=0.9)
        lower = min(open_px, close_px)
        height = abs(close_px - open_px)
        if height == 0:
            height = max(close_px * 0.0004, 0.01)
        rect = plt.Rectangle(
            (x - width / 2.0, lower),
            width,
            height,
            facecolor="white" if up else color,  # vela de alta vazada, de baixa cheia: lê-se em preto e branco
            edgecolor=color,
            linewidth=1.0,
            zorder=3,  # o corpo cobre o pavio
        )
        ax.add_patch(rect)


def save_top_perp_volume_events(
    futures: pd.DataFrame,
    candles: pd.DataFrame,
    focus_start: str,
    top_n: int,
) -> pd.DataFrame:
    daily_hl = daily_hyperliquid_candles(candles)
    rows: list[dict[str, Any]] = []
    focus_date = pd.Timestamp(focus_start)

    for symbol, meta in ASSET_MAP.items():
        f = futures[futures["asset"] == meta["asset"]].copy()
        h = daily_hl[daily_hl["symbol"] == symbol].copy() if not daily_hl.empty else pd.DataFrame()
        f["date"] = pd.to_datetime(f["date"]).dt.normalize()
        if not h.empty:
            h["date"] = pd.to_datetime(h["date"]).dt.normalize()
        f = f[f["date"] >= focus_date]
        h = h[h["date"] >= focus_date] if not h.empty else h
        if h.empty:
            continue
        top_events = h.nlargest(top_n, "notional_volume_usd").copy()
        top_events["rank_volume_perp"] = np.arange(1, len(top_events) + 1)
        merged = top_events.merge(
            f[
                [
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "notional_volume_usd",
                ]
            ].rename(
                columns={
                    "open": "comex_open",
                    "high": "comex_high",
                    "low": "comex_low",
                    "close": "comex_close",
                    "notional_volume_usd": "comex_volume_usd",
                }
            ),
            on="date",
            how="left",
        )
        for _, row in merged.iterrows():
            comex_return = np.nan
            if pd.notna(row.get("comex_close")) and pd.notna(row.get("comex_open")):
                comex_return = row["comex_close"] / row["comex_open"] - 1.0
            rows.append(
                {
                    "asset": meta["label"],
                    "symbol": symbol,
                    "rank_volume_perp": int(row["rank_volume_perp"]),
                    "date": row["date"],
                    "perp_volume_usd": row["notional_volume_usd"],
                    "perp_close": row["close"],
                    "comex_open": row.get("comex_open", np.nan),
                    "comex_high": row.get("comex_high", np.nan),
                    "comex_low": row.get("comex_low", np.nan),
                    "comex_close": row.get("comex_close", np.nan),
                    "comex_return_intraday": comex_return,
                    "comex_volume_usd": row.get("comex_volume_usd", np.nan),
                    "perp_volume_sobre_comex": (
                        row["notional_volume_usd"] / row["comex_volume_usd"]
                        if pd.notna(row.get("comex_volume_usd")) and row["comex_volume_usd"] > 0
                        else np.nan
                    ),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(RESULTS_DIR / "eventos_maior_volume_perp_metais.csv", index=False)
    return out


def plot_trading_style_by_asset(
    futures: pd.DataFrame,
    candles: pd.DataFrame,
    focus_start: str,
    top_n: int,
) -> list[Path]:
    daily_hl = daily_hyperliquid_candles(candles)
    focus_date = pd.Timestamp(focus_start)
    output_paths: list[Path] = []

    for symbol, meta in ASSET_MAP.items():
        futures_asset = futures[futures["asset"] == meta["asset"]].copy()
        futures_asset["date"] = pd.to_datetime(futures_asset["date"]).dt.normalize()
        futures_asset = futures_asset[futures_asset["date"] >= focus_date].sort_values("date")

        hyper_asset = (
            daily_hl[daily_hl["symbol"] == symbol].copy() if not daily_hl.empty else pd.DataFrame()
        )
        if not hyper_asset.empty:
            hyper_asset["date"] = pd.to_datetime(hyper_asset["date"]).dt.normalize()
            hyper_asset = hyper_asset[hyper_asset["date"] >= focus_date].sort_values("date")
        if not hyper_asset.empty:
            top_events = hyper_asset.nlargest(top_n, "notional_volume_usd").copy()
            top_events["rank_volume_perp"] = np.arange(1, len(top_events) + 1)
            top_events = top_events.sort_values("date")
        else:
            top_events = pd.DataFrame()

        aplicar_estilo()
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(12.4, 8.6),
            sharex=True,
            constrained_layout=True,
            gridspec_kw={"height_ratios": [2.3, 1.0, 1.0]},
        )
        fig.get_layout_engine().set(h_pad=0.08)
        color = meta["color"]
        fig.suptitle(f"{meta['label']}: futuro COMEX e perpétuo on-chain", fontsize=14, fontweight="bold")

        ax_price, ax_volume, ax_perp = axes
        # os dias de maior volume do perp: uma faixa clara de um dia atrás dos dados, nos três painéis
        if not top_events.empty:
            for _, event in top_events.iterrows():
                for axis in (ax_price, ax_volume, ax_perp):
                    axis.axvspan(
                        event["date"] - pd.Timedelta(hours=12),
                        event["date"] + pd.Timedelta(hours=12),
                        color=BAND_COLOR,
                        alpha=0.55,
                        linewidth=0,
                        zorder=0,
                    )
        _draw_candles(ax_price, futures_asset)
        if not hyper_asset.empty:
            ax_price.plot(
                hyper_asset["date"],
                hyper_asset["close"],
                color=color,
                lw=2.0,
                marker="o",
                markersize=3.0,
                zorder=4,
            )
        ax_price.set_title("(a) Preço diário", loc="left", fontsize=10.5)
        ax_price.set_ylabel("US$/onça")
        ax_price.yaxis.set_major_formatter(plt.FuncFormatter(_format_price))

        ax_volume.bar(
            futures_asset["date"],
            futures_asset["notional_volume_usd"],
            width=0.42,
            color=COMEX_VOLUME_COLOR,
            align="edge",
        )
        if not hyper_asset.empty:
            ax_volume.bar(
                hyper_asset["date"],
                hyper_asset["notional_volume_usd"],
                width=-0.42,
                color=color,
                align="edge",
            )
            ax_perp.bar(
                hyper_asset["date"],
                hyper_asset["notional_volume_usd"],
                width=0.68,
                color=color,
            )
        else:
            ax_perp.text(
                0.5,
                0.5,
                "Sem candles publicos do perp nesta janela.",
                transform=ax_perp.transAxes,
                ha="center",
                va="center",
                fontsize=10,
                color="#555555",
            )
        ax_volume.set_title("(b) Volume nocional diário, COMEX e perp na mesma escala", loc="left", fontsize=10.5)
        ax_volume.set_ylabel("US$ bi")
        ax_volume.yaxis.set_major_formatter(plt.FuncFormatter(_format_billions))
        ax_perp.set_title("(c) Só o volume do perp, em escala ampliada", loc="left", fontsize=10.5)
        ax_perp.set_ylabel("US$ bi")
        ax_perp.yaxis.set_major_formatter(plt.FuncFormatter(_format_billions))
        for ax in (ax_price, ax_volume, ax_perp):
            clean_axis(ax)

        ax_perp.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax_perp.xaxis.set_major_formatter(mdates.DateFormatter("%d/%b"))
        ax_perp.set_xlabel(f"Data ({futures_asset['date'].min():%m/%Y} a {futures_asset['date'].max():%m/%Y})")

        # uma legenda só, abaixo dos painéis: nada escrito sobre os dados
        handles = [
            Patch(facecolor="white", edgecolor=UP_COLOR, linewidth=1.2, label="Futuro COMEX: dia de alta"),
            Patch(facecolor=DOWN_COLOR, edgecolor=DOWN_COLOR, label="Futuro COMEX: dia de baixa"),
        ]
        if not hyper_asset.empty:
            handles.append(Line2D([], [], color=color, lw=2.0, marker="o", markersize=3.5, label="Perp Hyperliquid/trade.xyz: fechamento"))
        handles.append(Patch(facecolor=COMEX_VOLUME_COLOR, label="Volume COMEX"))
        if not hyper_asset.empty:
            handles.append(Patch(facecolor=color, label="Volume do perp"))
        if not top_events.empty:
            handles.append(Patch(facecolor=BAND_COLOR, alpha=0.9, label=f"Os {top_n} dias de maior volume do perp"))
        fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=9.4)

        output_base = FIGURES_DIR / f"{meta['slug']}_trading_volume_perps"
        fig.savefig(output_base.with_suffix(".png"), dpi=220)
        fig.savefig(output_base.with_suffix(".pdf"))
        plt.close(fig)
        output_paths.append(output_base.with_suffix(".pdf"))

    return output_paths


def write_summary(
    futures: pd.DataFrame,
    context: pd.DataFrame,
    candles: pd.DataFrame,
    top_events: pd.DataFrame,
) -> Path:
    lines = ["# Resumo dos dados de metais", ""]
    for asset, sub in futures.groupby("asset", sort=False):
        max_high = sub.loc[sub["high"].idxmax()]
        max_close = sub.loc[sub["close"].idxmax()]
        max_vol = sub.loc[sub["vol_parkinson_10d"].idxmax()]
        max_volume = sub.loc[sub["notional_volume_usd"].idxmax()]
        lines.extend(
            [
                f"## {asset}",
                f"- Maximo intradiario: US$ {max_high['high']:,.2f} em {pd.Timestamp(max_high['date']).date()}",
                f"- Maximo fechamento: US$ {max_close['close']:,.2f} em {pd.Timestamp(max_close['date']).date()}",
                f"- Pico volatilidade 10d: {100.0 * max_vol['vol_parkinson_10d']:.1f}% a.a. em {pd.Timestamp(max_vol['date']).date()}",
                f"- Pico volume nocional: US$ {max_volume['notional_volume_usd'] / 1e9:,.1f} bi em {pd.Timestamp(max_volume['date']).date()}",
                "",
            ]
        )

    if not context.empty:
        lines.extend(["## Hyperliquid/trade.xyz snapshot", ""])
        snapshot_time = context["snapshot_time_utc"].iloc[0] if "snapshot_time_utc" in context.columns else "n/d"
        lines.append(f"Snapshot UTC: {snapshot_time}")
        lines.append("")
        for _, row in context.iterrows():
            lines.append(
                f"- {row['symbol']}: OI aprox. US$ {row['open_interest_usd'] / 1e6:,.1f} mi; "
                f"volume 24h US$ {row['volume_24h_usd'] / 1e6:,.1f} mi; "
                f"funding {100.0 * row['funding']:.4f}%."
            )
        lines.append("")
    else:
        lines.extend(
            [
                "## Hyperliquid/trade.xyz snapshot",
                "",
                "- Snapshot de open interest/funding nao disponivel nesta execucao.",
                "",
            ]
        )

    if not candles.empty:
        lines.extend(["## Hyperliquid/trade.xyz candles", ""])
        candles_daily = (
            candles.assign(date=lambda x: pd.to_datetime(x["time"]).dt.date)
            .groupby(["symbol", "date"], as_index=False)["notional_volume_usd"]
            .sum()
        )
        for symbol, sub in candles.groupby("symbol", sort=False):
            daily_sub = candles_daily[candles_daily["symbol"] == symbol]
            max_daily = daily_sub.loc[daily_sub["notional_volume_usd"].idxmax()]
            lines.append(
                f"- {symbol}: periodo {pd.to_datetime(sub['time']).min().date()} a "
                f"{pd.to_datetime(sub['time']).max().date()}; "
                f"volume total US$ {sub['notional_volume_usd'].sum() / 1e9:,.2f} bi; "
                f"pico diario US$ {max_daily['notional_volume_usd'] / 1e9:,.2f} bi em {max_daily['date']}."
            )
        lines.append("")

    if not top_events.empty:
        lines.extend(["## Maiores dias de volume perp", ""])
        lines.append(
            "As linhas tracejadas dos graficos marcam esses dias para comparar o giro "
            "dos perps com o candle e o volume COMEX do mesmo dia."
        )
        lines.append("")
        for _, row in top_events.sort_values(["asset", "rank_volume_perp"]).iterrows():
            lines.append(
                f"- {row['asset']} #{int(row['rank_volume_perp'])}: "
                f"{pd.Timestamp(row['date']).date()}, volume perp US$ {row['perp_volume_usd'] / 1e9:,.2f} bi; "
                f"retorno intradiario COMEX {100.0 * row['comex_return_intraday']:.1f}%; "
                f"volume perp/COMEX {row['perp_volume_sobre_comex']:.1f}x."
            )
        lines.append("")
        lines.append(
            "Ressalva: a razao volume perp/COMEX usa o volume do ticker Yahoo "
            "como proxy do contrato futuro, nao o volume oficial agregado da CME/COMEX."
        )
        lines.append("")

    if candles.empty:
        lines.extend(
            [
                "## Observacao",
                "",
                "A serie historica de candles dos perps on-chain nao foi baixada nesta execucao. "
                "A figura principal de futuros COMEX permanece valida como proxy de preco, "
                "volatilidade e volume regulado.",
                "",
            ]
        )

    path = RESULTS_DIR / "resumo_metais.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-09-01", help="Data inicial YYYY-MM-DD.")
    parser.add_argument("--end", default="2026-02-15", help="Data final YYYY-MM-DD.")
    parser.add_argument(
        "--focus-start",
        default="2025-12-20",
        help="Data inicial dos graficos estilo trading YYYY-MM-DD.",
    )
    parser.add_argument(
        "--top-perp-events",
        type=int,
        default=3,
        help="Numero de maiores dias de volume perp marcados com linhas tracejadas.",
    )
    parser.add_argument("--skip-hyperliquid", action="store_true", help="Nao consulta perps on-chain.")
    parser.add_argument("--offline", action="store_true", help="Usa os CSVs locais ja coletados, sem consultar APIs (a serie do Yahoo e baixada se o cache nao existir).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    cache_yahoo = DATA_DIR / "metais_futuros_yahoo.csv"   # cache local, não versionado: baixado na primeira execução
    if args.offline and cache_yahoo.exists():
        futures = pd.read_csv(cache_yahoo, parse_dates=["date"])
    else:
        futures = download_futures(args.start, args.end)

    context = pd.DataFrame()
    candles = pd.DataFrame()
    top_events = pd.DataFrame()
    if not args.skip_hyperliquid:
        if args.offline:
            context = pd.read_csv(DATA_DIR / "hyperliquid_xyz_contexto.csv")
            candles = pd.read_csv(DATA_DIR / "hyperliquid_xyz_candles_1h.csv")
        else:
            context = fetch_hyperliquid_context()
            candles = fetch_hyperliquid_candles(args.start, args.end)
        trading_paths = plot_trading_style_by_asset(
            futures,
            candles,
            args.focus_start,
            args.top_perp_events,
        )
        for path in trading_paths:
            print(f"Figura estilo trading salva em: {path}")
        top_events = save_top_perp_volume_events(
            futures,
            candles,
            args.focus_start,
            args.top_perp_events,
        )

    summary_path = write_summary(futures, context, candles, top_events)
    print(f"Resumo salvo em: {summary_path}")


if __name__ == "__main__":
    main()
