from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import sys

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_EXTERNOS, MPL_CACHE, SAIDAS  # noqa: E402

DATA_DIR = DADOS_EXTERNOS / "yahoo"                  # cache local das séries do Yahoo Finance, não versionado: baixado se faltar
OUT_DIR = SAIDAS / "economia"
FIG_DIR = SAIDAS / "economia" / "figuras"            # cópia opcional (--no-mirror-figuras desliga)

for directory in (DATA_DIR, OUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from estilo_figuras import aplicar_estilo, clean_axis  # noqa: E402


START_SPOT = "2017-08-01"
START_CME = "2017-12-17"
END = "2019-03-01"

DATA_CBOE = pd.Timestamp("2017-12-10")
DATA_CME = pd.Timestamp("2017-12-18")
DATA_ATH = pd.Timestamp("2017-12-17")
DATA_CASCATA = pd.Timestamp("2018-11-14")

COLORS = {
    "black": "#2f2f2f",
    "blue": "#1F77B4",
    "red": "#C62828",
    "orange": "#F28E2B",
    "gray": "#6f6f6f",
    "spot": "#8f8f8f",
    "volume": "#5f6b7a",
    "light_gray": "#ECEFF1",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}


def br_int(value: float, _pos: int | None = None) -> str:
    if pd.isna(value):
        return ""
    return f"{int(value):,}".replace(",", ".")


def unix_timestamp(date_text: str) -> int:
    dt = datetime.fromisoformat(date_text).replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def cache_path(symbol: str, start: str, end: str) -> Path:
    clean_symbol = symbol.replace("=", "-").replace("^", "")
    return DATA_DIR / f"yahoo_{clean_symbol}_{start}_{end}.csv"


def download_yahoo_chart(symbol: str, start: str, end: str) -> pd.DataFrame:
    period1 = unix_timestamp(start)
    period2 = unix_timestamp(end)
    url = (
        "https://query2.finance.yahoo.com/v8/finance/chart/"
        f"{quote(symbol)}?period1={period1}&period2={period2}"
        "&interval=1d&events=history&includeAdjustedClose=true"
    )
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0"
            )
        },
    )

    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Falha ao baixar {symbol} do Yahoo Finance: {exc}") from exc

    result = payload.get("chart", {}).get("result")
    if not result:
        error = payload.get("chart", {}).get("error")
        raise RuntimeError(f"Yahoo Finance nao retornou dados para {symbol}: {error}")

    item = result[0]
    timestamps = item.get("timestamp", [])
    quote_data = item.get("indicators", {}).get("quote", [{}])[0]
    adjclose_data = item.get("indicators", {}).get("adjclose", [{}])[0]

    if not timestamps:
        raise RuntimeError(f"Yahoo Finance retornou serie vazia para {symbol}.")

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
            "Open": quote_data.get("open"),
            "High": quote_data.get("high"),
            "Low": quote_data.get("low"),
            "Close": quote_data.get("close"),
            "Adj Close": adjclose_data.get("adjclose", quote_data.get("close")),
            "Volume": quote_data.get("volume"),
        }
    )
    df = df.dropna(subset=["Close"]).drop_duplicates(subset=["Date"])
    df = df.sort_values("Date").set_index("Date")
    return df


def load_yahoo_series(symbol: str, start: str, end: str, force_download: bool) -> pd.DataFrame:
    path = cache_path(symbol, start, end)
    if path.exists() and not force_download:
        return pd.read_csv(path, parse_dates=["Date"]).set_index("Date")

    df = download_yahoo_chart(symbol, start, end)
    df.to_csv(path, index_label="Date")
    return df


def plot_liquidez(df_spot: pd.DataFrame, df_cme: pd.DataFrame, mirror_figuras: bool) -> list[Path]:
    aplicar_estilo()

    fig, (ax_price, ax_volume) = plt.subplots(
        2,
        1,
        figsize=(12.4, 7.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    fig.get_layout_engine().set(h_pad=0.1)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Futuros CME e Correção do Ciclo do Bitcoin (2017-2019)",
        fontsize=14,
        fontweight="bold",
    )

    # a era sem futuros regulados: a mesma faixa clara nos dois painéis
    for ax in (ax_price, ax_volume):
        ax.axvspan(pd.Timestamp(START_SPOT), DATA_CME, color=COLORS["orange"], alpha=0.10, linewidth=0, zorder=0)
    ax_price.plot(df_spot.index, df_spot["Close"], color=COLORS["spot"], linewidth=1.8, zorder=2)
    ax_price.plot(df_cme.index, df_cme["Close"], color=COLORS["black"], linewidth=2.2, zorder=3)
    ax_price.scatter(
        [DATA_ATH],
        [df_spot["Close"].reindex(df_spot.index.union([DATA_ATH])).interpolate().loc[DATA_ATH]],
        s=46,
        color=COLORS["red"],
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
    )
    ax_price.axvline(DATA_CBOE, color=COLORS["red"], linestyle=":", linewidth=1.3)
    ax_price.axvline(DATA_CME, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax_price.set_ylabel("Preço (US$)")
    ax_price.yaxis.set_major_formatter(FuncFormatter(br_int))

    # o que muda com a chegada dos futuros: dois cabeçalhos curtos acima do painel, fora dos dados
    above = ax_price.get_xaxis_transform()
    era_middle = pd.Timestamp(START_SPOT) + (DATA_CME - pd.Timestamp(START_SPOT)) / 2
    ax_price.text(
        era_middle,
        1.015,
        "Mercado assimétrico:\ncompra fácil, venda regulada limitada",
        transform=above,
        ha="center",
        va="bottom",
        fontsize=9.6,
        color="#7a4d00",
    )
    ax_price.text(
        DATA_CME + pd.Timedelta(days=12),
        1.015,
        "Futuros abrem canal\ninstitucional para short",
        transform=above,
        ha="left",
        va="bottom",
        fontsize=9.6,
        color=COLORS["black"],
    )

    ax_volume.bar(df_cme.index, df_cme["Volume"], width=1.0, color=COLORS["volume"], zorder=2)
    ax_volume.axvline(DATA_CME, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax_volume.axvline(DATA_CASCATA, color=COLORS["black"], linestyle="-.", linewidth=1.3, zorder=3)
    ax_volume.set_ylabel("Contratos por dia")
    ax_volume.yaxis.set_major_formatter(FuncFormatter(br_int))
    for ax in (ax_price, ax_volume):
        clean_axis(ax)

    ax_volume.set_xlabel("Data")
    ax_volume.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_volume.xaxis.set_major_formatter(mdates.DateFormatter("%b/%Y"))

    for label in ax_volume.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")

    # uma legenda só, abaixo dos painéis: cada linha com a sua data
    handles = [
        Line2D([], [], color=COLORS["spot"], linewidth=1.8, label="Preço spot (BTC-USD)"),
        Line2D([], [], color=COLORS["black"], linewidth=2.2, label="Futuro CME (BTC=F)"),
        Line2D([], [], color=COLORS["red"], marker="o", linewidth=0, markersize=6.5, label="Topo de dez/2017"),
        Patch(facecolor=COLORS["volume"], label="Contratos CME negociados por dia"),
        Line2D([], [], color=COLORS["red"], linestyle=":", linewidth=1.3, label=f"Lançamento dos futuros CBOE ({DATA_CBOE:%d/%m/%Y})"),
        Line2D([], [], color=COLORS["red"], linestyle="--", linewidth=1.3, label=f"Lançamento dos futuros CME ({DATA_CME:%d/%m/%Y})"),
        Line2D([], [], color=COLORS["black"], linestyle="-.", linewidth=1.3, label=f"Cascata de liquidação ({DATA_CASCATA:%d/%m/%Y})"),
        Patch(facecolor=COLORS["orange"], alpha=0.18, label="Antes dos futuros regulados"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9.2)

    outputs = [
        OUT_DIR / "liquidez_futuros_cme_2018.pdf",
        OUT_DIR / "liquidez_futuros_cme_2018.png",
    ]
    if mirror_figuras:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        outputs.extend(
            [
                FIG_DIR / "liquidez_futuros_cme_2018.pdf",
                FIG_DIR / "liquidez_futuros_cme_2018.png",
            ]
        )

    for output in outputs:
        fig.savefig(output, bbox_inches="tight", dpi=300)

    plt.close(fig)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Gera o gráfico de preço spot, futuro CME e liquidez do Bitcoin "
            "no ciclo 2017-2019 usando dados do Yahoo Finance."
        )
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Ignora o cache local e baixa novamente as séries do Yahoo Finance.",
    )
    parser.add_argument(
        "--no-mirror-figuras",
        action="store_true",
        help="Nao salva copia em figuras/economia; salva apenas em saidas/economia.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df_spot = load_yahoo_series("BTC-USD", START_SPOT, END, args.force_download)
    df_cme = load_yahoo_series("BTC=F", START_CME, END, args.force_download)

    if df_spot.empty or df_cme.empty:
        raise RuntimeError("Uma das séries baixadas veio vazia; verifique a conexão ou o cache.")

    outputs = plot_liquidez(df_spot, df_cme, mirror_figuras=not args.no_mirror_figuras)
    print("Gráfico gerado com sucesso:")
    for output in outputs:
        print(f"- {output}")


if __name__ == "__main__":
    main()
