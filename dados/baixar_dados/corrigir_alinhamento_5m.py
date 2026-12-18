# -*- coding: utf-8 -*-
"""Corrige o alinhamento do open interest na base de 5 min.

PROBLEMA: em preparar_dados_btc.py as métricas
da Binance (create_time = FIM do intervalo) foram juntadas aos klines (open_time = INÍCIO) pelo
índice. Na linha T do arquivo de 5 min, sum_open_interest_value é o OI no instante T e close é
o preço em T+5. Deflacionar OI$(T) por close(T+5) cria um termo -r_t espúrio em Δlog OI_defl.

CORREÇÃO: a linha T passa a carregar o OI do instante T+5 (o da linha seguinte), que é o mesmo
instante do close da linha. Equivale a indexar as métricas por create_time - 5 min (convenção
de Garcia Seuma 2026b, ap. A). Se a linha seguinte não for exatamente T+5 (buraco), o OI fica NaN.
delta_oi (= OI.pct_change().shift(1), como na preparação) é recalculado. Nada mais muda.

A BASE HORÁRIA NÃO É TOCADA (descompasso de 5 min, declarado como limitação).

Uso:  python corrigir_alinhamento_5m.py <pasta_com_os_csv> [--dry-run]
Os originais são preservados como dataset_tese_btc_5m_{TRAIN,TEST}_pre_alinhamento_20261016.csv.
"""
import sys, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd

SUFIXO = "_pre_alinhamento_20261016"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]

def main(pasta: Path, dry: bool):
    f_tr, f_te = pasta / "dataset_tese_btc_5m_TRAIN.csv", pasta / "dataset_tese_btc_5m_TEST.csv"
    print(f"antes: TRAIN {sha(f_tr)}  TEST {sha(f_te)}")
    tr = pd.read_csv(f_tr, parse_dates=["date"]); te = pd.read_csv(f_te, parse_dates=["date"])
    tr["_split"] = "TRAIN"; te["_split"] = "TEST"
    df = pd.concat([tr, te], ignore_index=True).sort_values("date").reset_index(drop=True)
    assert df["date"].is_unique, "datas duplicadas"
    oi_old = df["sum_open_interest_value"].astype(float)
    prox_ok = (df["date"].shift(-1) - df["date"]) == pd.Timedelta("5min")
    oi_new = oi_old.shift(-1).where(prox_ok)              # OI do instante T+5 na linha T
    n_nan_novo = int(oi_new.isna().sum() - oi_old.isna().sum())
    df["sum_open_interest_value"] = oi_new
    df["delta_oi"] = df["sum_open_interest_value"].pct_change().shift(1)   # mesma definição de preparar_dados_btc.py
    # diagnóstico: o termo -r_t some?
    close = df["close"].astype(float); r = np.log(close).diff()
    d_old = np.log(oi_old.where(oi_old > 0) / close).diff(); d_new = np.log(oi_new.where(oi_new > 0) / close).diff()
    ok_o = r.notna() & d_old.notna(); ok_n = r.notna() & d_new.notna()
    print(f"corr(r_t, Δlog OI_defl_t): antes {np.corrcoef(r[ok_o], d_old[ok_o])[0,1]:+.3f}  →  depois {np.corrcoef(r[ok_n], d_new[ok_n])[0,1]:+.3f}")
    print(f"linhas: {len(df)}; OI NaN novos por buraco/fim de arquivo: {n_nan_novo}")
    if dry:
        print("dry-run: nada escrito"); return
    for f in (f_tr, f_te):
        bak = f.with_name(f.stem + SUFIXO + ".csv")
        if not bak.exists(): shutil.copy2(f, bak); print(f"backup: {bak.name}")
    cols = [c for c in tr.columns if c != "_split"]
    for split, f in (("TRAIN", f_tr), ("TEST", f_te)):
        out = df[df["_split"] == split][cols]
        out.to_csv(f, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"depois: TRAIN {sha(f_tr)}  TEST {sha(f_te)}")

if __name__ == "__main__":
    pasta = Path(sys.argv[1]); dry = "--dry-run" in sys.argv
    main(pasta, dry)
