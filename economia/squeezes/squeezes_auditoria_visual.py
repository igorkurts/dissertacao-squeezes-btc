from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Objetivo do script
# -----------------------------------------------------------------------------
# 1) Gerar figuras de eventos reais de long/short squeeze.
# 2) Auditar o ponto exato da queda de Open Interest, em vez de marcar apenas
#    o horario da noticia.
# 3) Imprimir leituras numericas simples: preco, Open Interest, funding e volume.
# 4) Produzir tabelas auxiliares para escolher a janela mais didatica.
#
# Importante: esta etapa NAO usa narrativa de modelo estatistico avancado.
# A ideia e apenas documentar o mecanismo visual dos squeezes.
# -----------------------------------------------------------------------------


import sys  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "comum" / "caminhos.py").is_file()) / "comum"))
from caminhos import DADOS_BTC, MPL_CACHE, RAIZ, SAIDAS  # noqa: E402

ROOT = RAIZ
OUT = SAIDAS / "economia" / "squeezes"
FIGS = OUT / "graficos"
WINDOW_FIGS = FIGS / "janelas"
FOCUS_FIGS = FIGS / "janelas_foco_oi"
TABLES = OUT / "tabelas"
AUDIT = OUT / "auditoria"

for folder in (OUT, FIGS, WINDOW_FIGS, FOCUS_FIGS, TABLES, AUDIT):
    folder.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


COLORS = {
    "black": "#2f2f2f",
    "blue": "#1F77B4",
    "red": "#C62828",
    "green": "#2E7D32",
    "orange": "#F28E2B",
    "purple": "#8E63B0",
    "gray": "#777777",
    "light_gray": "#ECEFF1",
    "grid": "#d9d9d9",
    "spine": "#b8b8b8",
}

MONTHS_PT = {
    1: "jan",
    2: "fev",
    3: "mar",
    4: "abr",
    5: "mai",
    6: "jun",
    7: "jul",
    8: "ago",
    9: "set",
    10: "out",
    11: "nov",
    12: "dez",
}

# Ajustes da auditoria. Se quiser mais/menos sensibilidade, mexa aqui.
OI_AUDIT_COL = "open_interest_proxy"  # evita confundir queda mecanica do OI nocional com queda do preco
HORIZONS_HOURS = (1, 2, 3, 6, 12)
SEARCH_RADIUS_HOURS = 48
PRE_POST_HOURS = 12
FOCUS_PAD_HOURS = 24
TOP_N_CANDIDATES = 8


@dataclass(frozen=True)
class RealSqueezeEvent:
    slug: str
    kind: str  # "long" ou "short"
    title: str
    event_time: str
    window_start: str
    window_end: str
    liquidation_claim: str
    source_name: str
    source_url: str
    source_note: str


EVENTS = [
    RealSqueezeEvent(
        slug="2024-03-05_ath_long_flush",
        kind="long",
        title="ATH rejeitado e liquidacao de longs",
        event_time="2024-03-05 15:00",
        window_start="2024-03-04 00:00",
        window_end="2024-03-07 23:00",
        liquidation_claim="CoinDesk reportou mais de US$1,1 bi liquidados, cerca de US$870 mi em longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/03/05/bitcoin-tumbles-6-after-hitting-record-high-as-mounting-sell-orders-cap-price-gains",
        source_note="BTC tocou nova maxima historica perto de US$69,2k e caiu abaixo de US$60k no mesmo dia.",
    ),
    RealSqueezeEvent(
        slug="2024-03-20_longs_600m_reset",
        kind="long",
        title="Rebote apos liquidacao de longs",
        event_time="2024-03-20 10:00",
        window_start="2024-03-19 00:00",
        window_end="2024-03-21 23:00",
        liquidation_claim="CoinDesk reportou cerca de US$600 mi em liquidacoes de longs enquanto o BTC voltava acima de US$63k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/03/20/bitcoin-climbs-above-63k-crypto-longs-take-on-600m-in-liquidations",
        source_note="Mantido na amostra para evitar cherry-picking: a noticia e de liquidacoes de longs, mas o grafico mistura queda anterior e rebote.",
    ),
    RealSqueezeEvent(
        slug="2024-08-05_black_monday_long_flush",
        kind="long",
        title="Black Monday cripto",
        event_time="2024-08-05 06:00",
        window_start="2024-08-02 00:00",
        window_end="2024-08-08 23:00",
        liquidation_claim="CoinDesk reportou mais de US$1 bi em liquidacoes; 87% dos traders afetados estavam long.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/08/05/crypto-futures-witness-840m-in-liquidations-as-bitcoin-nosedives-ether-records-biggest-fall-since-2021",
        source_note="Crypto Briefing estimou cerca de US$900 mi em longs eliminados na queda.",
    ),
    RealSqueezeEvent(
        slug="2024-12-19_under_100k_longs_700m",
        kind="long",
        title="BTC abaixo de 100k e longs liquidados",
        event_time="2024-12-19 06:00",
        window_start="2024-12-18 00:00",
        window_end="2024-12-21 23:00",
        liquidation_claim="CoinDesk reportou cerca de US$700 mi em liquidacoes de longs com o BTC abaixo de US$100k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2024/12/19/bitcoins-nosedive-to-under-100-k-shaves-700-m-crypto-longs-xrp-drops-5",
        source_note="Evento de desalavancagem de alta alavancada no fim de 2024.",
    ),
    RealSqueezeEvent(
        slug="2025-04-23_short_liquidations_530m",
        kind="short",
        title="Alta do BTC e shorts liquidados",
        event_time="2025-04-23 06:00",
        window_start="2025-04-21 00:00",
        window_end="2025-04-25 23:00",
        liquidation_claim="CoinDesk reportou quase US$530 mi em liquidacoes de shorts apos alta de BTC, ETH e DOGE.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/04/23/bitcoin-ether-dogecoin-surge-spurs-usd500m-in-short-liquidations",
        source_note="Incluido na amostra completa apesar de ser menos limpo visualmente que os casos principais.",
    ),
    RealSqueezeEvent(
        slug="2025-07-10_bears_460m_short_liquidations",
        kind="short",
        title="Bears perdem US$460 mi",
        event_time="2025-07-10 03:00",
        window_start="2025-07-09 00:00",
        window_end="2025-07-11 23:00",
        liquidation_claim="CoinDesk reportou mais de US$460 mi em shorts liquidados quando BTC, ETH e SOL subiram.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/10/bears-lose-400m-to-liquidations-largest-since-may-as-btc-eth-sol-spike-higher",
        source_note="Primeira materia da sequencia de squeeze de julho; parcialmente sobreposta ao evento de 11/jul.",
    ),
    RealSqueezeEvent(
        slug="2025-07-11_record_short_wipeout",
        kind="short",
        title="Maior wipeout de shorts de 2025",
        event_time="2025-07-11 04:00",
        window_start="2025-07-10 00:00",
        window_end="2025-07-12 23:00",
        liquidation_claim="CoinDesk reportou US$1,13 bi liquidados, com US$1,01 bi vindo de shorts.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/11/over-1b-in-shorts-wiped-out-in-biggest-liquidation-since-january-as-btc-doge-xrp-zoom-5",
        source_note="Mantido por completude da amostra CoinDesk, embora anteriormente nao tenha sido escolhido como figura principal.",
    ),
    RealSqueezeEvent(
        slug="2025-07-14_bearish_trader_426m_shorts",
        kind="short",
        title="Trader bearish perde US$92 mi",
        event_time="2025-07-14 05:00",
        window_start="2025-07-13 00:00",
        window_end="2025-07-15 23:00",
        liquidation_claim="CoinDesk reportou mais de US$680 mi liquidados, incluindo US$426 mi em apostas bearish.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/07/14/bearish-bitcoin-trader-loses-92m-as-surge-wipes-out-426m-in-short-liquidations",
        source_note="Continuidade da onda de squeeze de julho, com BTC acima de US$121k.",
    ),
    RealSqueezeEvent(
        slug="2025-08-25_flash_crash_550m",
        kind="long",
        title="Flash crash de domingo",
        event_time="2025-08-25 06:00",
        window_start="2025-08-23 00:00",
        window_end="2025-08-26 23:00",
        liquidation_claim="CoinDesk reportou mais de US$550 mi liquidados apos flash crash do BTC abaixo de US$111k.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/08/25/bitcoin-flash-crash-triggers-usd550m-in-sunday-liquidations-as-ether-rotation-builds",
        source_note="A materia discute explicitamente long liquidations e short wipes como mecanismos de reset.",
    ),
    RealSqueezeEvent(
        slug="2025-10-10_10_10_long_cascade",
        kind="long",
        title="10/10: cascata historica de longs",
        event_time="2025-10-10 21:00",
        window_start="2025-10-09 00:00",
        window_end="2025-10-13 23:00",
        liquidation_claim="CoinDesk reportou mais de US$19 bi liquidados em 24h e queda de 43% no OI de perps.",
        source_name="CoinDesk Research",
        source_url="https://www.coindesk.com/research/market-spotlight-the-19-billion-liquidation-that-shook-crypto",
        source_note=(
            "CoinGecko tambem destaca a concentracao extrema: cerca de US$6,93 bi "
            "em 40 minutos."
        ),
    ),
    RealSqueezeEvent(
        slug="2025-10-26_trump_xi_short_squeeze",
        kind="short",
        title="Rebote com shorts liquidados",
        event_time="2025-10-26 09:00",
        window_start="2025-10-24 00:00",
        window_end="2025-10-27 23:00",
        liquidation_claim="CoinDesk reportou US$393,74 mi liquidados, incluindo US$319,18 mi em shorts.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/10/26/bitcoin-rebounds-as-usd319m-in-shorts-are-liquidated-while-traders-eye-u-s-china-talks",
        source_note="O rompimento acima de US$112k ocorreu com volume cerca de 318% acima da media da sessao.",
    ),
    RealSqueezeEvent(
        slug="2025-11-04_longs_1b_crushed",
        kind="long",
        title="Longs esmagados em queda de novembro",
        event_time="2025-11-04 03:00",
        window_start="2025-11-03 00:00",
        window_end="2025-11-05 23:00",
        liquidation_claim="CoinDesk reportou US$1,27 bi em liquidacoes, com US$1,14 bi de longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/11/04/bitcoin-ether-solana-traders-liquidated-for-over-usd1b-as-prices-dump-5-10",
        source_note="Incluido como evento grande posterior ao 10/10 para testar se o mecanismo aparece fora do caso extremo.",
    ),
    RealSqueezeEvent(
        slug="2025-12-11_longs_376m_post_fed",
        kind="long",
        title="Queda pos-Fed e longs liquidados",
        event_time="2025-12-11 07:00",
        window_start="2025-12-10 00:00",
        window_end="2025-12-12 23:00",
        liquidation_claim="CoinDesk reportou US$514 mi liquidados, com US$376 mi em longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/11/ether-dogecoin-solana-slide-as-bitcoin-fails-to-sustain-early-week-breakout",
        source_note="A mesma cobertura descreve que uma alta anterior gerou short squeeze menor, mas o evento principal e a desalavancagem de longs.",
    ),
    RealSqueezeEvent(
        slug="2025-12-16_ai_stock_slide_longs_584m",
        kind="long",
        title="Queda com longs concentrados",
        event_time="2025-12-16 03:00",
        window_start="2025-12-15 00:00",
        window_end="2025-12-17 23:00",
        liquidation_claim="CoinDesk reportou mais de US$584 mi liquidados, majoritariamente longs.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/16/bitcoin-ai-stock-slide-sees-over-usd500-million-in-bullish-bets-wiped-out",
        source_note="Evento de fragilidade de fim de ano, com long positioning sendo forcado a sair.",
    ),
    RealSqueezeEvent(
        slug="2025-12-17_shorts_scramble_exit",
        kind="short",
        title="Shorts correm para a saida",
        event_time="2025-12-17 15:00",
        window_start="2025-12-17 00:00",
        window_end="2025-12-18 23:00",
        liquidation_claim="CoinDesk reportou alta intradiaria do BTC impulsionada por spot buying e short liquidations.",
        source_name="CoinDesk",
        source_url="https://www.coindesk.com/markets/2025/12/17/bitcoin-shorts-scramble-for-the-exits-as-btc-climbs",
        source_note="Incluido por completude, embora a materia seja curta e traga menos detalhe numerico que os outros casos.",
    ),
]


# -----------------------------------------------------------------------------
# Formatacao
# -----------------------------------------------------------------------------


def configure_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.7,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "mathtext.fontset": "dejavuserif",
            "figure.dpi": 160,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.62,
            "grid.alpha": 0.68,
        }
    )


def clean_axis(ax: plt.Axes, xgrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["spine"])
    ax.spines["bottom"].set_color(COLORS["spine"])
    ax.grid(True, axis="y", color=COLORS["grid"], linewidth=0.62, alpha=0.68)
    if xgrid:
        ax.grid(True, axis="x", color=COLORS["grid"], linewidth=0.50, alpha=0.45)
    else:
        ax.grid(False, axis="x")


def usd_k(x: float, _pos: int | None = None) -> str:
    return f"{x / 1000:.0f}k"


def usd_bi(x: float, _pos: int | None = None) -> str:
    return f"{x / 1_000_000_000:.1f} bi"


def oi_proxy_fmt(x: float, _pos: int | None = None) -> str:
    return f"{x / 1000:.0f}k"


def funding_fmt(x: float, _pos: int | None = None) -> str:
    return f"{x * 100:.3f}%"


def fmt_pct(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):.2%}"


def fmt_signed_pct(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):+.2%}"


def fmt_funding_delta(x: float | int | np.floating | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x) * 100:+.4f} p.p."


def fmt_dt(x: pd.Timestamp | str | None) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")


def day_month_hour_pt(x: float, _pos: int | None = None) -> str:
    dt = mdates.num2date(x)
    return f"{dt.day:02d}/{MONTHS_PT[dt.month]}\n{dt.hour:02d}h"


def save(fig: plt.Figure, path_without_ext: Path) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(path_without_ext.with_suffix(f".{ext}"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# -----------------------------------------------------------------------------
# Dados
# -----------------------------------------------------------------------------


def require_columns(df: pd.DataFrame, cols: Iterable[str], context: str = "") -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes {context}: {missing}")


def load_hourly_data() -> pd.DataFrame:
    paths = [
        DADOS_BTC / "dataset_tese_btc_TRAIN.csv",
        DADOS_BTC / "dataset_tese_btc_TEST.csv",
    ]

    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Nao encontrei {path}. Rode dados/baixar_dados/baixar_btc_mensal.py "
                "para gerar as bases em dados/btc/."
            )
        frame = pd.read_csv(path, parse_dates=["date"])
        frame["source_file"] = path.name
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True).sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last").set_index("date")

    required = ["open", "high", "low", "close", "volume", "fundingRate", "sum_open_interest_value"]
    require_columns(df, required, context="no dataset horario")

    df["open_interest_proxy"] = df["sum_open_interest_value"] / df["close"]
    df["ret_1h"] = df["close"].pct_change()
    df["oi_value_ret_1h"] = df["sum_open_interest_value"].pct_change()
    df["oi_proxy_ret_1h"] = df["open_interest_proxy"].pct_change()
    df["funding_delta_1h"] = df["fundingRate"].diff()
    df["volume_ratio_24h"] = df["volume"] / df["volume"].rolling(24, min_periods=6).mean()

    return df


def print_data_audit(df: pd.DataFrame) -> None:
    print("\n" + "#" * 100)
    print("AUDITORIA GERAL DOS DADOS")
    print("#" * 100)
    print(f"ROOT detectado: {ROOT}")
    print(f"Saida do script: {OUT}")
    print(f"Periodo total: {fmt_dt(df.index.min())} -> {fmt_dt(df.index.max())}")
    print(f"Numero de linhas: {len(df):,}".replace(",", "."))
    print("Arquivos usados:")
    print(df["source_file"].value_counts().to_string())

    median_step = df.index.to_series().diff().median()
    max_gap = df.index.to_series().diff().max()
    print(f"Frequencia mediana observada: {median_step}")
    print(f"Maior buraco temporal observado: {max_gap}")
    if median_step != pd.Timedelta(hours=1):
        print("[AVISO] A frequencia mediana nao parece ser exatamente horaria.")
    if max_gap > pd.Timedelta(hours=3):
        print("[AVISO] Existem buracos temporais grandes; confira se isso afeta as janelas dos eventos.")

    missing = df[["open", "high", "low", "close", "volume", "fundingRate", "sum_open_interest_value"]].isna().sum()
    print("Valores ausentes nas colunas principais:")
    print(missing.to_string())


def event_window(df: pd.DataFrame, event: RealSqueezeEvent) -> pd.DataFrame:
    start = pd.Timestamp(event.window_start)
    end = pd.Timestamp(event.window_end)
    out = df.loc[(df.index >= start) & (df.index <= end)].copy()
    if out.empty:
        raise ValueError(f"Janela vazia para {event.slug}: {start} a {end}")
    return out


def nearest_timestamp(index: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp:
    pos = index.get_indexer([ts], method="nearest")[0]
    return index[pos]


# -----------------------------------------------------------------------------
# Auditoria do squeeze
# -----------------------------------------------------------------------------


def build_interval_candidates(
    view: pd.DataFrame,
    event: RealSqueezeEvent,
    *,
    oi_col: str = OI_AUDIT_COL,
    horizons: tuple[int, ...] = HORIZONS_HOURS,
    search_radius_hours: int = SEARCH_RADIUS_HOURS,
) -> pd.DataFrame:
    """Cria candidatos de queda de OI em varios horizontes."""
    require_columns(view, ["close", "volume", "fundingRate", "sum_open_interest_value", "open_interest_proxy"], context=event.slug)

    event_time = pd.Timestamp(event.event_time)
    search_start = max(view.index.min(), event_time - pd.Timedelta(hours=search_radius_hours))
    search_end = min(view.index.max(), event_time + pd.Timedelta(hours=search_radius_hours))
    search_view = view.loc[(view.index >= search_start) & (view.index <= search_end)].copy()

    rows: list[dict[str, object]] = []
    if search_view.empty:
        return pd.DataFrame(rows)

    full_volume_mean = float(view["volume"].mean())
    idx = search_view.index

    for h in horizons:
        if len(search_view) <= h:
            continue
        for i in range(0, len(search_view) - h):
            start_t = idx[i]
            end_t = idx[i + h]
            start = search_view.iloc[i]
            end = search_view.iloc[i + h]
            interval = search_view.iloc[i : i + h + 1]

            oi_ret = float(end[oi_col] / start[oi_col] - 1)
            oi_value_ret = float(end["sum_open_interest_value"] / start["sum_open_interest_value"] - 1)
            oi_proxy_ret = float(end["open_interest_proxy"] / start["open_interest_proxy"] - 1)
            price_ret = float(end["close"] / start["close"] - 1)
            funding_delta = float(end["fundingRate"] - start["fundingRate"])
            vol_max_ratio = float(interval["volume"].max() / full_volume_mean) if full_volume_mean > 0 else np.nan
            mid_t = start_t + (end_t - start_t) / 2
            hours_from_news = abs((mid_t - event_time) / pd.Timedelta(hours=1))

            direction_ok = price_ret < 0 if event.kind == "long" else price_ret > 0
            oi_drop_ok = oi_ret < 0

            # Score apenas para ordenar candidatos. Ele nao e estatistico, so ajuda a
            # achar a janela visualmente mais didatica.
            direction_component = abs(price_ret) if direction_ok else -abs(price_ret) * 0.25
            oi_component = -oi_ret if oi_drop_ok else -abs(oi_ret) * 0.25
            distance_penalty = 0.002 * float(hours_from_news)
            score = oi_component + 0.65 * direction_component + 0.015 * np.log1p(max(vol_max_ratio, 0)) - distance_penalty

            rows.append(
                {
                    "slug": event.slug,
                    "kind": event.kind,
                    "horizon_h": h,
                    "start": start_t,
                    "end": end_t,
                    "mid": mid_t,
                    "hours_from_news_mid": float(hours_from_news),
                    "oi_col_auditada": oi_col,
                    "oi_audit_ret": oi_ret,
                    "oi_value_ret": oi_value_ret,
                    "oi_proxy_ret": oi_proxy_ret,
                    "price_ret": price_ret,
                    "funding_start": float(start["fundingRate"]),
                    "funding_end": float(end["fundingRate"]),
                    "funding_delta": funding_delta,
                    "volume_max_ratio_window": vol_max_ratio,
                    "direction_ok": bool(direction_ok),
                    "oi_drop_ok": bool(oi_drop_ok),
                    "score": float(score),
                }
            )

    return pd.DataFrame(rows)


def select_oi_drop_candidate(candidates: pd.DataFrame) -> tuple[pd.Series, str]:
    if candidates.empty:
        raise ValueError("Nao ha candidatos de queda de Open Interest nessa janela.")

    # Preferencia 1: queda de OI + movimento de preco na direcao esperada.
    valid = candidates[(candidates["oi_drop_ok"]) & (candidates["direction_ok"])].copy()
    reason = "queda de OI com movimento de preco na direcao esperada"

    # Preferencia 2: queda de OI, mesmo se o preco nao ajuda. Isso e util para
    # detectar o caso em que o OI cai depois do squeeze ou em janela mal escolhida.
    if valid.empty:
        valid = candidates[candidates["oi_drop_ok"]].copy()
        reason = "queda de OI, mas sem alinhamento claro com o preco"

    # Preferencia 3: sem queda de OI. Nesse caso a figura provavelmente nao e boa
    # para mostrar squeeze via Open Interest.
    if valid.empty:
        valid = candidates.copy()
        reason = "nenhuma queda limpa de OI; selecionado por score visual"

    selected = valid.sort_values(["score", "oi_audit_ret"], ascending=[False, True]).iloc[0]
    return selected, reason


def select_price_impulse(view: pd.DataFrame, event: RealSqueezeEvent, horizons: tuple[int, ...] = HORIZONS_HOURS) -> pd.Series:
    rows: list[dict[str, object]] = []
    idx = view.index
    for h in horizons:
        if len(view) <= h:
            continue
        for i in range(0, len(view) - h):
            start_t = idx[i]
            end_t = idx[i + h]
            start = view.iloc[i]
            end = view.iloc[i + h]
            interval = view.iloc[i : i + h + 1]
            price_ret = float(end["close"] / start["close"] - 1)
            rows.append(
                {
                    "horizon_h": h,
                    "start": start_t,
                    "end": end_t,
                    "price_ret": price_ret,
                    "volume_max_ratio_window": float(interval["volume"].max() / view["volume"].mean()),
                }
            )
    impulses = pd.DataFrame(rows)
    if impulses.empty:
        raise ValueError(f"Nao consegui calcular impulso de preco para {event.slug}")
    if event.kind == "long":
        return impulses.sort_values("price_ret", ascending=True).iloc[0]
    return impulses.sort_values("price_ret", ascending=False).iloc[0]


def interval_relation(a_start: pd.Timestamp, a_end: pd.Timestamp, b_start: pd.Timestamp, b_end: pd.Timestamp) -> str:
    if a_end < b_start:
        return "OI ANTES do impulso de preco"
    if a_start > b_end:
        return "OI DEPOIS do impulso de preco"
    return "OI SOBREPOSTO ao impulso de preco"


def summarize_period(view: pd.DataFrame, label: str, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, object]:
    sub = view.loc[(view.index >= start) & (view.index <= end)].copy()
    if sub.empty:
        return {
            "periodo": label,
            "inicio": start,
            "fim": end,
            "n": 0,
            "price_ret": np.nan,
            "oi_value_ret": np.nan,
            "oi_proxy_ret": np.nan,
            "funding_start": np.nan,
            "funding_end": np.nan,
            "funding_delta": np.nan,
            "volume_max_vs_media_janela": np.nan,
        }
    return {
        "periodo": label,
        "inicio": sub.index.min(),
        "fim": sub.index.max(),
        "n": len(sub),
        "price_ret": float(sub["close"].iloc[-1] / sub["close"].iloc[0] - 1),
        "oi_value_ret": float(sub["sum_open_interest_value"].iloc[-1] / sub["sum_open_interest_value"].iloc[0] - 1),
        "oi_proxy_ret": float(sub["open_interest_proxy"].iloc[-1] / sub["open_interest_proxy"].iloc[0] - 1),
        "funding_start": float(sub["fundingRate"].iloc[0]),
        "funding_end": float(sub["fundingRate"].iloc[-1]),
        "funding_delta": float(sub["fundingRate"].iloc[-1] - sub["fundingRate"].iloc[0]),
        "volume_max_vs_media_janela": float(sub["volume"].max() / view["volume"].mean()),
    }


def period_table(view: pd.DataFrame, oi_start: pd.Timestamp, oi_end: pd.Timestamp) -> pd.DataFrame:
    rows = [
        summarize_period(view, f"pre {PRE_POST_HOURS}h", oi_start - pd.Timedelta(hours=PRE_POST_HOURS), oi_start - pd.Timedelta(hours=1)),
        summarize_period(view, "durante queda OI", oi_start, oi_end),
        summarize_period(view, f"pos {PRE_POST_HOURS}h", oi_end + pd.Timedelta(hours=1), oi_end + pd.Timedelta(hours=PRE_POST_HOURS)),
    ]
    return pd.DataFrame(rows)


def micro_timeline(view: pd.DataFrame, oi_start: pd.Timestamp, oi_end: pd.Timestamp, pad_hours: int = 6) -> pd.DataFrame:
    start = oi_start - pd.Timedelta(hours=pad_hours)
    end = oi_end + pd.Timedelta(hours=pad_hours)
    cols = [
        "close",
        "ret_1h",
        "sum_open_interest_value",
        "oi_value_ret_1h",
        "open_interest_proxy",
        "oi_proxy_ret_1h",
        "fundingRate",
        "funding_delta_1h",
        "volume",
        "volume_ratio_24h",
    ]
    out = view.loc[(view.index >= start) & (view.index <= end), cols].copy()
    out["fase"] = np.where(out.index < oi_start, "pre", np.where(out.index <= oi_end, "queda_OI", "pos"))
    return out


def format_candidates_for_print(candidates: pd.DataFrame, n: int = TOP_N_CANDIDATES) -> pd.DataFrame:
    cols = [
        "start",
        "end",
        "horizon_h",
        "oi_audit_ret",
        "oi_value_ret",
        "oi_proxy_ret",
        "price_ret",
        "funding_delta",
        "volume_max_ratio_window",
        "direction_ok",
        "score",
    ]
    table = candidates.sort_values("score", ascending=False).head(n)[cols].copy()
    table["start"] = table["start"].map(fmt_dt)
    table["end"] = table["end"].map(fmt_dt)
    for col in ["oi_audit_ret", "oi_value_ret", "oi_proxy_ret", "price_ret"]:
        table[col] = table[col].map(fmt_signed_pct)
    table["funding_delta"] = table["funding_delta"].map(fmt_funding_delta)
    table["volume_max_ratio_window"] = table["volume_max_ratio_window"].map(lambda x: f"{x:.2f}x")
    table["score"] = table["score"].map(lambda x: f"{x:.4f}")
    return table


def format_period_table_for_print(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["inicio"] = out["inicio"].map(fmt_dt)
    out["fim"] = out["fim"].map(fmt_dt)
    for col in ["price_ret", "oi_value_ret", "oi_proxy_ret"]:
        out[col] = out[col].map(fmt_signed_pct)
    out["funding_start"] = out["funding_start"].map(funding_fmt)
    out["funding_end"] = out["funding_end"].map(funding_fmt)
    out["funding_delta"] = out["funding_delta"].map(fmt_funding_delta)
    out["volume_max_vs_media_janela"] = out["volume_max_vs_media_janela"].map(lambda x: "NA" if pd.isna(x) else f"{x:.2f}x")
    return out


def format_timeline_for_print(timeline: pd.DataFrame) -> pd.DataFrame:
    out = timeline.copy().reset_index(names="date")
    out["date"] = out["date"].map(fmt_dt)
    out["close"] = out["close"].map(lambda x: f"{x:,.0f}".replace(",", "."))
    out["sum_open_interest_value"] = out["sum_open_interest_value"].map(lambda x: f"{x / 1_000_000_000:.2f} bi")
    out["open_interest_proxy"] = out["open_interest_proxy"].map(lambda x: f"{x / 1000:.1f}k")
    for col in ["ret_1h", "oi_value_ret_1h", "oi_proxy_ret_1h"]:
        out[col] = out[col].map(fmt_signed_pct)
    out["fundingRate"] = out["fundingRate"].map(funding_fmt)
    out["funding_delta_1h"] = out["funding_delta_1h"].map(fmt_funding_delta)
    out["volume"] = out["volume"].map(lambda x: f"{x:,.0f}".replace(",", "."))
    out["volume_ratio_24h"] = out["volume_ratio_24h"].map(lambda x: "NA" if pd.isna(x) else f"{x:.2f}x")
    return out


def audit_event(df: pd.DataFrame, event: RealSqueezeEvent) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    view = event_window(df, event)
    event_time = pd.Timestamp(event.event_time)
    nearest_news = nearest_timestamp(view.index, event_time)

    candidates = build_interval_candidates(view, event)
    selected, selection_reason = select_oi_drop_candidate(candidates)
    price_impulse = select_price_impulse(view, event)

    oi_start = pd.Timestamp(selected["start"])
    oi_end = pd.Timestamp(selected["end"])
    price_start = pd.Timestamp(price_impulse["start"])
    price_end = pd.Timestamp(price_impulse["end"])
    relation = interval_relation(oi_start, oi_end, price_start, price_end)

    ptable = period_table(view, oi_start, oi_end)
    timeline = micro_timeline(view, oi_start, oi_end)

    stats = {
        "slug": event.slug,
        "tipo": event.kind,
        "titulo": event.title,
        "evento_utc_noticia": event.event_time,
        "evento_utc_mais_proximo_no_dataset": nearest_news,
        "janela_inicio": event.window_start,
        "janela_fim": event.window_end,
        "n_linhas_janela": len(view),
        "source_files_na_janela": ", ".join(sorted(view["source_file"].unique())),
        "oi_col_auditada": OI_AUDIT_COL,
        "oi_drop_inicio": oi_start,
        "oi_drop_fim": oi_end,
        "oi_drop_horizonte_h": int(selected["horizon_h"]),
        "oi_drop_var_col_auditada": float(selected["oi_audit_ret"]),
        "oi_drop_var_value": float(selected["oi_value_ret"]),
        "oi_drop_var_proxy": float(selected["oi_proxy_ret"]),
        "oi_drop_price_ret": float(selected["price_ret"]),
        "oi_drop_funding_start": float(selected["funding_start"]),
        "oi_drop_funding_end": float(selected["funding_end"]),
        "oi_drop_funding_delta": float(selected["funding_delta"]),
        "oi_drop_volume_max_ratio": float(selected["volume_max_ratio_window"]),
        "oi_drop_direction_ok": bool(selected["direction_ok"]),
        "selection_reason": selection_reason,
        "price_impulse_inicio": price_start,
        "price_impulse_fim": price_end,
        "price_impulse_horizonte_h": int(price_impulse["horizon_h"]),
        "price_impulse_ret": float(price_impulse["price_ret"]),
        "price_impulse_volume_max_ratio": float(price_impulse["volume_max_ratio_window"]),
        "relacao_oi_vs_preco": relation,
        "preco_inicio_janela": float(view["close"].iloc[0]),
        "preco_fim_janela": float(view["close"].iloc[-1]),
        "retorno_janela": float(view["close"].iloc[-1] / view["close"].iloc[0] - 1),
        "preco_min_janela": float(view["close"].min()),
        "preco_max_janela": float(view["close"].max()),
        "volume_max_vs_media_janela": float(view["volume"].max() / view["volume"].mean()),
        "funding_min_janela": float(view["fundingRate"].min()),
        "funding_max_janela": float(view["fundingRate"].max()),
        "noticia": event.liquidation_claim,
        "fonte": event.source_name,
        "url": event.source_url,
        "nota_fonte": event.source_note,
    }
    relation_bonus = 0.04 if relation == "OI SOBREPOSTO ao impulso de preco" else 0.0
    direction_bonus = 0.03 if stats["oi_drop_direction_ok"] else -0.03
    stats["didactic_score"] = float(
        abs(stats["oi_drop_var_proxy"])
        + 0.65 * abs(stats["oi_drop_price_ret"])
        + 0.018 * np.log1p(max(stats["oi_drop_volume_max_ratio"], 0))
        + relation_bonus
        + direction_bonus
    )

    print_event_audit(event, stats, candidates, ptable, timeline)
    return stats, candidates, ptable, timeline


def print_event_audit(
    event: RealSqueezeEvent,
    stats: dict[str, object],
    candidates: pd.DataFrame,
    ptable: pd.DataFrame,
    timeline: pd.DataFrame,
) -> None:
    print("\n" + "=" * 100)
    print(f"EVENTO: {event.slug}")
    print(f"Titulo: {event.title}")
    print(f"Tipo informado: {event.kind}")
    print("=" * 100)

    print("1) Cobertura da janela")
    print(f"   Janela pedida: {event.window_start} -> {event.window_end} UTC")
    print(f"   Linhas na janela: {stats['n_linhas_janela']}")
    print(f"   Arquivos na janela: {stats['source_files_na_janela']}")
    print(f"   Horario da noticia/evento: {stats['evento_utc_noticia']}")
    print(f"   Linha mais proxima no dataset: {fmt_dt(stats['evento_utc_mais_proximo_no_dataset'])}")
    print(f"   Fonte usada para escolher a janela: {event.source_name} | {event.liquidation_claim}")

    print("\n2) Intervalo automatico da queda de Open Interest")
    print(f"   Coluna auditada: {stats['oi_col_auditada']}")
    print(f"   Criterio de selecao: {stats['selection_reason']}")
    print(f"   Inicio -> fim: {fmt_dt(stats['oi_drop_inicio'])} -> {fmt_dt(stats['oi_drop_fim'])}")
    print(f"   Horizonte: {stats['oi_drop_horizonte_h']}h")
    print(f"   Variacao OI auditado: {fmt_signed_pct(stats['oi_drop_var_col_auditada'])}")
    print(f"   Variacao OI nocional: {fmt_signed_pct(stats['oi_drop_var_value'])}")
    print(f"   Variacao OI proxy: {fmt_signed_pct(stats['oi_drop_var_proxy'])}")
    print(f"   Retorno do preco no mesmo intervalo: {fmt_signed_pct(stats['oi_drop_price_ret'])}")
    print(f"   Funding inicio -> fim: {funding_fmt(stats['oi_drop_funding_start'])} -> {funding_fmt(stats['oi_drop_funding_end'])}")
    print(f"   Mudanca do funding: {fmt_funding_delta(stats['oi_drop_funding_delta'])}")
    print(f"   Volume max/media da janela nesse intervalo: {stats['oi_drop_volume_max_ratio']:.2f}x")
    print(f"   Direcao preco condizente com o tipo de squeeze? {stats['oi_drop_direction_ok']}")

    print("\n3) Impulso principal de preco na janela")
    print(f"   Inicio -> fim: {fmt_dt(stats['price_impulse_inicio'])} -> {fmt_dt(stats['price_impulse_fim'])}")
    print(f"   Horizonte: {stats['price_impulse_horizonte_h']}h")
    print(f"   Retorno do impulso: {fmt_signed_pct(stats['price_impulse_ret'])}")
    print(f"   Volume max/media da janela no impulso: {stats['price_impulse_volume_max_ratio']:.2f}x")
    print(f"   Relacao temporal OI vs preco: {stats['relacao_oi_vs_preco']}")
    if stats["relacao_oi_vs_preco"] == "OI DEPOIS do impulso de preco":
        print("   [ALERTA DIDATICO] A queda de OI veio depois do movimento de preco.")
        print("   Para figura de squeeze, considere centralizar a imagem no intervalo automatico de queda do OI,")
        print("   ou tratar esse evento como exemplo menos limpo.")
    elif stats["relacao_oi_vs_preco"] == "OI ANTES do impulso de preco":
        print("   [OK DIDATICO] O OI cai antes do impulso principal de preco; bom para explicar fragilidade/acumulo.")
    else:
        print("   [OK DIDATICO] A queda de OI se sobrepoe ao impulso de preco; bom para explicar liquidacao/capitulação.")

    print("\n4) Antes / durante / depois da queda de OI")
    print(format_period_table_for_print(ptable).to_string(index=False))

    print("\n5) Micro-timeline ao redor da queda de OI")
    print(format_timeline_for_print(timeline).to_string(index=False))

    print("\n6) Top candidatos de queda de OI")
    print(format_candidates_for_print(candidates).to_string(index=False))


# -----------------------------------------------------------------------------
# Figuras
# -----------------------------------------------------------------------------


def candle_width_days(df: pd.DataFrame) -> float:
    if len(df.index) < 2:
        return 0.025
    delta_days = df.index.to_series().diff().median() / pd.Timedelta(days=1)
    if pd.isna(delta_days) or delta_days <= 0:
        return 0.025
    return float(delta_days) * 0.70


def plot_candles(
    ax: plt.Axes,
    x_values,
    open_values,
    high_values,
    low_values,
    close_values,
    *,
    width: float,
    up_color: str = COLORS["green"],
    down_color: str = COLORS["red"],
    alpha: float = 0.88,
    linewidth: float = 0.8,
    zorder: int = 3,
) -> None:
    if len(x_values) == 0:
        return
    x = mdates.date2num(pd.to_datetime(x_values).to_pydatetime())
    for xi, open_, high, low, close in zip(x, open_values, high_values, low_values, close_values):
        color = up_color if close >= open_ else down_color
        ax.vlines(xi, low, high, color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)
        lower = min(open_, close)
        body = max(abs(close - open_), 1e-3)
        ax.add_patch(
            Rectangle(
                (xi - width / 2, lower),
                width,
                body,
                facecolor=color,
                edgecolor=color,
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
            )
        )


def add_volume_overlay(ax_price: plt.Axes, df: pd.DataFrame, candle_width: float) -> None:
    ax_vol = ax_price.twinx()
    colors = np.where(df["close"] >= df["open"], COLORS["green"], COLORS["red"])
    ax_vol.bar(df.index, df["volume"], color=colors, width=candle_width, alpha=0.22, zorder=0)
    ax_vol.set_ylim(0, df["volume"].max() * 4.0)
    ax_vol.set_yticks([])
    for spine in ax_vol.spines.values():
        spine.set_visible(False)
    ax_vol.grid(False)
    ax_vol.set_zorder(0)
    ax_price.set_zorder(2)
    ax_price.patch.set_alpha(0)


def set_event_axis(ax: plt.Axes, df: pd.DataFrame) -> None:
    ticks = pd.date_range(df.index.min().ceil("D"), df.index.max().floor("D"), freq="1D")
    if len(ticks) < 3:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    else:
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(day_month_hour_pt))


def add_event_marks(ax: plt.Axes, event: RealSqueezeEvent, stats: dict[str, object]) -> None:
    news_time = pd.Timestamp(event.event_time)
    oi_start = pd.Timestamp(stats["oi_drop_inicio"])
    oi_end = pd.Timestamp(stats["oi_drop_fim"])

    ax.axvline(news_time, color=COLORS["black"], linestyle=":", linewidth=1.15, zorder=4, label="_nolegend_")
    ax.axvspan(oi_start, oi_end, color=COLORS["orange"], alpha=0.18, zorder=1, label="trecho queda OI")
    ax.axvline(oi_start, color=COLORS["orange"], linestyle="--", linewidth=0.95, zorder=4)
    ax.axvline(oi_end, color=COLORS["orange"], linestyle="--", linewidth=0.95, zorder=4)


def plot_event(df: pd.DataFrame, event: RealSqueezeEvent, stats: dict[str, object], out_path: Path, *, focus: bool = False) -> None:
    view = event_window(df, event)
    if focus:
        oi_start = pd.Timestamp(stats["oi_drop_inicio"])
        oi_end = pd.Timestamp(stats["oi_drop_fim"])
        start = max(view.index.min(), oi_start - pd.Timedelta(hours=FOCUS_PAD_HOURS))
        end = min(view.index.max(), oi_end + pd.Timedelta(hours=FOCUS_PAD_HOURS))
        view = view.loc[(view.index >= start) & (view.index <= end)].copy()

    width = candle_width_days(view)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11.6, 7.5 if not focus else 7.0),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.25, 1.05, 0.90]},
    )

    ax_price, ax_oi_value, ax_funding = axes
    kind_label = "Long squeeze" if event.kind == "long" else "Short squeeze"
    focus_label = ""

    add_volume_overlay(ax_price, view, width)
    plot_candles(
        ax_price,
        view.index,
        view["open"].values,
        view["high"].values,
        view["low"].values,
        view["close"].values,
        width=width,
        alpha=0.90,
        linewidth=0.70,
    )
    add_event_marks(ax_price, event, stats)
    ax_price.set_title(f"{kind_label}: {event.title}{focus_label}")
    ax_price.set_ylabel("Preco (US$)")
    ax_price.yaxis.set_major_formatter(FuncFormatter(usd_k))
    clean_axis(ax_price)

    ax_oi_value.fill_between(view.index, view["sum_open_interest_value"], color=COLORS["blue"], alpha=0.14)
    ax_oi_value.plot(view.index, view["sum_open_interest_value"], color=COLORS["blue"], linewidth=1.9)
    add_event_marks(ax_oi_value, event, stats)
    ax_oi_value.set_ylabel("OI nocional")
    ax_oi_value.yaxis.set_major_formatter(FuncFormatter(usd_bi))
    clean_axis(ax_oi_value)

    funding_colors = np.where(view["fundingRate"] >= 0, COLORS["green"], COLORS["red"])
    ax_funding.bar(view.index, view["fundingRate"], color=funding_colors, width=width, alpha=0.86)
    ax_funding.axhline(0, color=COLORS["black"], linewidth=0.85)
    add_event_marks(ax_funding, event, stats)
    ax_funding.set_ylabel("Funding")
    ax_funding.set_xlabel("Tempo (UTC)")
    ax_funding.yaxis.set_major_formatter(FuncFormatter(funding_fmt))
    set_event_axis(ax_funding, view)
    clean_axis(ax_funding)

    # Legenda unica e discreta no topo.
    handles, labels = ax_price.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False)

    save(fig, out_path)


# -----------------------------------------------------------------------------
# Relatorios
# -----------------------------------------------------------------------------


def make_markdown_report(stats: pd.DataFrame) -> None:
    lines = [
        "# Auditoria visual de eventos reais de squeeze",
        "",
        "Este relatorio e apenas descritivo. Ele serve para escolher janelas visuais didaticas antes da narrativa economica.",
        "",
        "## Criterio de inclusao da amostra CoinDesk",
        "",
        "- Fonte principal: CoinDesk ou CoinDesk Research.",
        "- Periodo: evento dentro do intervalo coberto pelos nossos dados horarios, de 2024-01-01 a 2025-12-31.",
        "- Conteudo: materia menciona liquidacoes, short squeeze, long liquidations, long flush ou forced selling em derivativos.",
        "- Duplicatas proximas foram mantidas quando a CoinDesk publicou materias distintas sobre a mesma onda de squeeze, para evitar selecao conveniente.",
        "",
        "## Como ler as figuras",
        "",
        "- Linha preta pontilhada: marco temporal usado para alinhar a janela jornalistica, sem rotulo no grafico.",
        "- Faixa laranja: intervalo automatico de queda de Open Interest selecionado pelo script.",
        "- OI nocional: valor agregado informado no dataset.",
        "- OI proxy fica apenas nas tabelas de auditoria; ele nao aparece nas figuras para manter os graficos limpos.",
        "",
        "## Resumo dos eventos",
        "",
        "| evento | tipo | relacao OI/preco | queda OI proxy | queda OI nocional | retorno no intervalo OI | funding delta | volume max/media | score visual | recomendacao visual |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in stats.sort_values("didactic_score", ascending=False).iterrows():
        if row["relacao_oi_vs_preco"] == "OI DEPOIS do impulso de preco":
            rec = "usar com cuidado; OI cai depois do movimento"
        elif row["oi_drop_direction_ok"]:
            rec = "bom candidato didatico"
        else:
            rec = "evento menos limpo"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["titulo"]),
                    str(row["tipo"]),
                    str(row["relacao_oi_vs_preco"]),
                    fmt_signed_pct(row["oi_drop_var_proxy"]),
                    fmt_signed_pct(row["oi_drop_var_value"]),
                    fmt_signed_pct(row["oi_drop_price_ret"]),
                    fmt_funding_delta(row["oi_drop_funding_delta"]),
                    f"{row['oi_drop_volume_max_ratio']:.2f}x",
                    f"{row['didactic_score']:.3f}",
                    rec,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Arquivos gerados",
            "",
            "- `graficos/janelas/*.png` e `.pdf`: janela completa de cada evento.",
            "- `graficos/janelas_foco_oi/*.png` e `.pdf`: janela menor dos eventos.",
            "- `tabelas/eventos_reais_squeezes_auditoria.csv`: uma linha por evento com o intervalo selecionado.",
            "- `tabelas/ranking_didatico_coindesk.csv`: ranking visual dos eventos, sem remover nenhum caso da amostra.",
            "- `tabelas/candidatos_queda_oi.csv`: todos os candidatos testados.",
            "- `auditoria/*_periodos.csv`: antes/durante/depois da queda de OI.",
            "- `auditoria/*_micro_timeline.csv`: tabela horaria ao redor da queda de OI.",
            "- `fontes.md`: fontes jornalisticas usadas para montar a amostra.",
            "- `recomendacao_dissertacao.md`: leitura sugerida para apresentar amostra completa sem cherry-picking.",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_sources_file() -> None:
    lines = [
        "# Fontes das janelas",
        "",
        "As fontes ficam fora dos graficos para preservar a leitura visual das figuras.",
        "",
        "Criterio de inclusao: materias da CoinDesk/CoinDesk Research dentro do periodo dos nossos dados horarios que mencionam liquidacoes, forced selling, short squeeze ou long liquidations. Eventos sobre risco futuro de liquidacao foram deixados fora quando a noticia nao descrevia uma liquidacao ocorrida.",
        "",
    ]
    for event in EVENTS:
        lines.extend(
            [
                f"## {event.slug}",
                "",
                f"- Evento: {event.title}",
                f"- Tipo: {event.kind}",
                f"- Janela analisada: {event.window_start} a {event.window_end} UTC",
                f"- Fonte principal: [{event.source_name}]({event.source_url})",
                f"- Noticia usada como criterio: {event.liquidation_claim}",
                f"- Observacao: {event.source_note}",
                "",
            ]
        )
    lines.extend(
        [
            "## Fonte complementar para 10/10",
            "",
            "- [CoinGecko: What Is October 10th? Crypto's 10/10 Mass Market Liquidation Event](https://www.coingecko.com/learn/october-10-crypto-crash-explained)",
            "- Uso: reforca a leitura de velocidade da cascata, com concentracao de liquidacoes em poucos minutos.",
            "",
        ]
    )
    (OUT / "fontes.md").write_text("\n".join(lines), encoding="utf-8")


def make_recommendation_file(stats: pd.DataFrame) -> None:
    ranked = stats.sort_values("didactic_score", ascending=False).reset_index(drop=True)
    lines = [
        "# Recomendacao para a dissertacao",
        "",
        "A amostra completa fica preservada para responder a critica de cherry-picking. A recomendacao abaixo nao remove eventos; ela apenas separa quais janelas sao melhores para a figura principal e quais funcionam como robustez/controle.",
        "",
        "## Ordem visual sugerida",
        "",
    ]
    for i, row in ranked.iterrows():
        if i == 0:
            role = "figura principal"
        elif i <= 3:
            role = "bons candidatos secundarios"
        else:
            role = "controle/robustez"
        lines.extend(
            [
                f"### {i + 1}. {row['titulo']} ({row['slug']})",
                "",
                f"- Papel sugerido: {role}",
                f"- Tipo CoinDesk: {row['tipo']}",
                f"- Score visual: {row['didactic_score']:.3f}",
                f"- Relacao OI/preco: {row['relacao_oi_vs_preco']}",
                f"- Queda OI proxy no trecho destacado: {fmt_signed_pct(row['oi_drop_var_proxy'])}",
                f"- Retorno no trecho destacado: {fmt_signed_pct(row['oi_drop_price_ret'])}",
                f"- Volume max/media no trecho destacado: {row['oi_drop_volume_max_ratio']:.2f}x",
                f"- Fonte: [{row['fonte']}]({row['url']})",
                "",
            ]
        )
    lines.extend(
        [
            "## Minha leitura substantiva",
            "",
            "O caso 10/10 continua sendo o melhor exemplo principal porque combina queda de preco, contracao de OI e volume extremo no mesmo trecho. Black Monday e 05/mar tambem sao bons long squeezes visuais. Os shorts de julho e 26/out entram como contraponto: em squeezes de alta, o OI pode cair menos ou ate voltar a subir porque o fechamento de shorts ocorre junto com nova abertura de longs.",
            "",
        ]
    )
    (OUT / "recomendacao_dissertacao.md").write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    configure_style()
    df = load_hourly_data()
    print_data_audit(df)

    all_stats: list[dict[str, object]] = []
    all_candidates: list[pd.DataFrame] = []

    for event in EVENTS:
        stats, candidates, ptable, timeline = audit_event(df, event)
        all_stats.append(stats)
        all_candidates.append(candidates)

        candidates.to_csv(AUDIT / f"{event.slug}_candidatos_queda_oi.csv", index=False, float_format="%.10f")
        ptable.to_csv(AUDIT / f"{event.slug}_periodos.csv", index=False, float_format="%.10f")
        timeline.to_csv(AUDIT / f"{event.slug}_micro_timeline.csv", index=True, float_format="%.10f")

        plot_event(df, event, stats, WINDOW_FIGS / event.slug, focus=False)
        plot_event(df, event, stats, FOCUS_FIGS / f"{event.slug}_foco_oi", focus=True)

    stats_df = pd.DataFrame(all_stats)
    cand_df = pd.concat(all_candidates, ignore_index=True) if all_candidates else pd.DataFrame()

    stats_df.to_csv(TABLES / "eventos_reais_squeezes_auditoria.csv", index=False, float_format="%.10f")
    stats_df.sort_values("didactic_score", ascending=False).to_csv(
        TABLES / "ranking_didatico_coindesk.csv", index=False, float_format="%.10f"
    )
    cand_df.to_csv(TABLES / "candidatos_queda_oi.csv", index=False, float_format="%.10f")

    make_markdown_report(stats_df)
    make_sources_file()
    make_recommendation_file(stats_df)

    print("\n" + "#" * 100)
    print("FIM")
    print("#" * 100)
    print(f"Figuras completas: {WINDOW_FIGS}")
    print(f"Figuras detalhadas: {FOCUS_FIGS}")
    print(f"Tabelas principais: {TABLES}")
    print(f"Auditorias por evento: {AUDIT}")
    print("Arquivo mais importante para olhar primeiro:")
    print(f"  {TABLES / 'eventos_reais_squeezes_auditoria.csv'}")


if __name__ == "__main__":
    main()
