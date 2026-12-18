# -*- coding: utf-8 -*-
"""Auditoria de dados: roda antes de regenerar qualquer figura.

Imprime e grava em saidas/auditoria/auditoria_dados.json os números de cada item da
checklist: período, n, grade de 1 h, NaN e buracos nas séries críticas, funding_zscore
causal, intensidade só-queda (igual à da descritiva), split, os 15 eventos, vazamento,
funding acumulado de 24 h e o batimento contra a referência (dados_limpos_1h.csv e
SHA-256 do dados/README.md).

    python reproducao/auditoria_dados.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "comum"))
import canonico  # noqa: E402
from caminhos import DADOS_BTC, DADOS_SQUEEZES, SAIDAS  # noqa: E402

SHA_ESPERADO = {  # dados/README.md: base de 19/06 com o OI de 5 min realinhado, o funding na vela da liquidação e o z com fr_t
    "dataset_tese_btc_TRAIN.csv": "646f7a80b01e",
    "dataset_tese_btc_TEST.csv": "8c4218517eca",
    "dataset_tese_btc_5m_TRAIN.csv": "42ebd5ebc088",
    "dataset_tese_btc_5m_TEST.csv": "82c25e93c192",
    "dados_limpos_1h.csv": "1f2a8db9eb7a",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def grade(datas: pd.Series, passo: str) -> dict:
    d = pd.to_datetime(datas).sort_values()
    dif = d.diff().dropna()
    esperado = pd.Timedelta(passo)
    buracos = dif[dif > esperado]
    return {
        "inicio": str(d.iloc[0]), "fim": str(d.iloc[-1]), "n": int(len(d)),
        "passo_modal": str(dif.mode().iloc[0]), "duplicadas": int(d.duplicated().sum()),
        "buracos": int(len(buracos)), "horas_faltando": int(((buracos / esperado) - 1).sum()),
    }


def main() -> dict:
    out: dict = {}

    # 0. Hashes
    out["sha256"] = {n: {"obtido": sha(DADOS_BTC / n), "esperado": e, "ok": sha(DADOS_BTC / n) == e}
                     for n, e in SHA_ESPERADO.items()}

    # 1. Base de 1 h: período, n, grade
    df = canonico.carrega_dados_1h()
    df["date"] = pd.to_datetime(df["date"])
    tr, te = canonico.split_train_test(df)
    out["base_1h"] = {"total": grade(df["date"], "1h"), "train": grade(tr["date"], "1h"), "test": grade(te["date"], "1h")}

    # 2. NaN nas séries críticas
    oi_defl = canonico.oi_deflacionado(df)
    criticas = {
        "retorno (target_return)": pd.to_numeric(df["target_return"], errors="coerce"),
        "funding (fundingRate)": pd.to_numeric(df["fundingRate"], errors="coerce"),
        "OI valor (sum_open_interest_value)": pd.to_numeric(df["sum_open_interest_value"], errors="coerce"),
        "OI valor <= 0": (pd.to_numeric(df["sum_open_interest_value"], errors="coerce") <= 0),
        "OI deflacionado (OI/close)": oi_defl,
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
    }
    out["nan_1h"] = {k: int(v.sum()) if v.dtype == bool else int(v.isna().sum()) for k, v in criticas.items()}

    # 3. funding_zscore: z_t = (fr_t - mu_t)/sigma_t, mu_t e sigma_t nas 720 h até t-1 (causal), e coluna armazenada
    z_can = canonico.funding_zscore_causal(df)
    z_arm = pd.to_numeric(df["funding_zscore"], errors="coerce")
    pos = slice(canonico.FUNDING_WIN + 1, None)  # depois do aquecimento do painel cortado
    ref_z = pd.read_csv(DADOS_BTC / "dados_limpos_1h.csv", usecols=["funding_zscore"])["funding_zscore"]
    dz = (z_can - z_arm).abs()
    dz.index = df["date"]
    dz_pos = dz.iloc[pos]
    difere = dz_pos[dz_pos > 1e-9]
    fr_v = pd.to_numeric(df["fundingRate"], errors="coerce")
    z_ft = (fr_v - pd.to_numeric(df["funding_mean"])) / pd.to_numeric(df["funding_std"])
    z_ft1 = (pd.to_numeric(df["funding_prev"]) - pd.to_numeric(df["funding_mean"])) / pd.to_numeric(df["funding_std"])
    troca_fr = fr_v != pd.to_numeric(df["funding_prev"])
    rt = pd.concat([pd.read_csv(DADOS_BTC / f"dataset_tese_btc_{s}.csv", float_precision="round_trip") for s in ("TRAIN", "TEST")])
    out["funding_zscore"] = {
        "definicao": "z_t = (fr_t - mu_t)/sigma_t; mu_t, sigma_t = média e dp de fr nas 720 h até t-1 (numerador fr_t)",
        "max_dif_armazenado_vs_formula_fr_t_leitura_exata": float((rt["funding_zscore"] - (rt["fundingRate"] - rt["funding_mean"]) / rt["funding_std"]).abs().max()),
        "max_dif_armazenado_vs_formula_fr_t_leitura_padrao_pandas": float((z_arm - z_ft).abs().max()),
        "nota_leitura": "a leitura padrão do pandas 3 erra funding_mean e funding_std em até 1e-16 (absoluto); com float_precision='round_trip' a fórmula reproduz o z gravado",
        "horas_em_que_fr_t_difere_de_fr_t_menos_1": int(troca_fr.sum()),
        "mediana_abs_z_fr_t_menos_z_fr_t_menos_1_nessas_horas": float((z_ft - z_ft1).abs()[troca_fr].median()),
        "janela_h": canonico.FUNDING_WIN,
        "max_dif_armazenado_vs_dados_limpos": float((z_arm.to_numpy() - ref_z.to_numpy()).__abs__().max()),
        "max_dif_funcao_vs_armazenado_pos_aquecimento": float(dz_pos.max()),
        "horas_em_que_a_funcao_difere_do_armazenado": int(len(difere)),
        "periodo_da_diferenca": [str(difere.index.min()), str(difere.index.max())] if len(difere) else None,
        "explicacao": "a janela da função conta 720 LINHAS do arquivo. A coluna armazenada foi calculada antes do "
                      "dropna do corte TRAIN/TEST, numa grade que ainda tinha 7 horas com OI zerado (julho de 2024 e "
                      "05/01/2025); as 8 horas de 16/02/2024 já faltavam. Com essa grade, a média armazenada é "
                      "reproduzida até 1e-19 (dados/baixar_dados/corrigir_funding_hora.py). Os "
                      "modelos usam a coluna armazenada, que bate com dados_limpos_1h.csv.",
        "frac_abs_z_ge_2": float((z_arm.abs() >= 2).mean()),
    }
    # o funding entra na vela da liquidação (0 h, 8 h, 16 h UTC), sem atraso
    fr = pd.to_numeric(df["fundingRate"], errors="coerce").to_numpy()
    t_troca = pd.DatetimeIndex(df["date"][np.r_[False, fr[1:] != fr[:-1]]])
    out["funding_hora_da_troca"] = {
        "trocas": int(len(t_troca)),
        "fora_de_0_8_16h": int((~((t_troca.minute == 0) & (t_troca.hour % 8 == 0))).sum()),
        "por_hora": {int(k): int(v) for k, v in pd.Series(t_troca.hour).value_counts().sort_index().items()},
        "ciclos_corrigidos_em_20261103": int(len(pd.read_csv(DADOS_BTC / "funding_ciclos_corrigidos_20261103.csv"))),
    }
    # vazamento: perturbar o funding a partir da hora `corte` não pode mudar o z das horas anteriores.
    # (z_t usa fr_t, conhecido na abertura da vela t: a própria hora `corte` pode mudar, e isso não é vazamento.)
    corte = len(df) // 2
    df_p = df.copy()
    df_p.loc[df_p.index[corte:], "fundingRate"] = pd.to_numeric(df_p["fundingRate"].iloc[corte:]) * 7.0 + 0.01
    z_p = canonico.funding_zscore_causal(df_p)
    vaz = float((z_p.iloc[:corte] - z_can.iloc[:corte]).abs().max())
    out["vazamento_funding"] = {"max_dif_passado_ao_perturbar_futuro": vaz, "limite": 3e-14, "ok": vaz < 3e-14}

    # 4. Funding acumulado 24 h = 3 ciclos de 8 h (janela causal terminando em t)
    acum = z_arm.rolling(24).sum()
    df_p2 = df.copy()
    df_p2.loc[df_p2.index[corte:], "funding_zscore"] = 99.0
    acum_p = pd.to_numeric(df_p2["funding_zscore"]).rolling(24).sum()
    out["funding_acum_24h"] = {
        "janela_h": 24, "ciclos_8h": 3,
        "max_dif_passado_ao_perturbar_futuro": float((acum_p.iloc[:corte] - acum.iloc[:corte]).abs().max()),
    }

    # 5. Intensidade: D_t = 1{queda·V > 0}; ι_t = log(queda·V) só com D_t = 1
    ref = pd.read_csv(DADOS_BTC / "dados_limpos_1h.csv")
    ref["date"] = pd.to_datetime(ref["date"])
    D = canonico.ocorrencia_queda(df)
    ii = canonico.intensidade(df)
    vol = pd.to_numeric(df["volume"])
    x_mao = np.maximum(-np.log(oi_defl.where(oi_defl > 0)).diff(), 0) * vol
    mao = np.log(x_mao.where(x_mao > 0))
    x_abs = np.log(oi_defl.where(oi_defl > 0)).diff().abs() * vol
    # em dados_limpos, "intensidade" é a crua (queda × volume): ι deve ser o log dela nas horas com queda
    j = pd.DataFrame({"date": df["date"], "iota": ii.values}).merge(ref[["date", "intensidade"]], on="date", how="inner")
    j = j[j["intensidade"] > 0]
    ref5 = json.loads((RAIZ / "experimentos" / "resultados" / "intensidade_5min.json").read_text())
    out["intensidade"] = {
        "formula": "queda = max(-Δlog OI_defl, 0); D = 1{queda·V > 0}; ι = log(queda·V) só com D = 1",
        "horas_com_queda_D1": int((D == 1).sum()), "horas_sem_queda_D0": int((D == 0).sum()), "horas_sem_D": int(D.isna().sum()),
        "frac_sem_queda": float((D == 0).mean()),
        "iota_media_treino": float(ii[df["split"] == "TRAIN"].mean()), "iota_dp_treino": float(ii[df["split"] == "TRAIN"].std(ddof=0)),
        "max_dif_canonico_vs_recalculo_mao": float((ii - mao).abs().max()),
        "max_dif_canonico_vs_log_da_crua_em_dados_limpos": float((j["iota"] - np.log(j["intensidade"])).abs().max()),
        "horas_em_que_a_versao_com_modulo_teria_queda_a_mais": int(((x_abs > 0) & (D == 0)).sum()),
        "ancora_5min_figura": {k: ref5[k] for k in ("barras_treino", "iota_media", "iota_dp")},
    }

    # 6. Base de 5 min
    d5 = canonico.carrega_dados_5m()
    out["base_5m"] = grade(pd.to_datetime(d5["date"]), "5min")
    out["nan_5m"] = {c: int(pd.to_numeric(d5[c], errors="coerce").isna().sum())
                     for c in ("close", "volume", "sum_open_interest_value", "fundingRate") if c in d5.columns}

    # 7. Split e os 15 eventos
    ev = pd.read_csv(DADOS_SQUEEZES / "metadados" / "eventos_squeezes.csv", parse_dates=["evento"]).sort_values("evento")
    out["split"] = {
        "fronteira": canonico.SPLIT_DATE,
        "ultimo_train": str(tr["date"].max()), "primeiro_test": str(te["date"].min()),
        "primeiro_evento_test": str(ev.loc[ev["split"] == "TEST", "evento"].min()),
        "split_dos_eventos_confere_com_data": bool(((ev["evento"] >= pd.Timestamp(canonico.SPLIT_DATE)) == (ev["split"] == "TEST")).all()),
    }
    out["eventos"] = {
        "n": int(len(ev)),
        "por_split": ev["split"].value_counts().to_dict(),
        "por_tipo": ev["tipo"].value_counts().to_dict(),
        "lista": [f"{r.evento:%Y-%m-%d %H:%M} | {r.tipo} | {r.split} | {r.titulo}" for r in ev.itertuples()],
    }
    out["alinhamento"] = ("contemporâneo (t) nos diagnósticos; preditivo usa só até t-1; z do funding sempre causal "
                          "(média e dp até t-1; fr_t é conhecido na abertura da vela t)")
    return out


if __name__ == "__main__":
    res = main()
    destino = SAIDAS / "auditoria"
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "auditoria_dados.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
