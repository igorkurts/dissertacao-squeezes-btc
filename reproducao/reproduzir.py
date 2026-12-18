#!/usr/bin/env python3
"""Refaz as figuras da dissertação a partir do código.

Lê `reproducao/manifesto_figuras.csv` (uma linha por figura), copia o código e os dados para uma pasta
temporária, roda cada script uma vez e recolhe as saídas. Não mexe nas figuras do repositório, a menos
que se passe --atualizar-figuras.

    python reproducao/reproduzir.py --verificar                          # só confere scripts e insumos
    python reproducao/reproduzir.py --saida saidas/regeneradas           # refaz todas e guarda numa pasta nova
    python reproducao/reproduzir.py --so descritiva/mapa_risco.pdf --saida /tmp/x    # uma figura só
    python reproducao/reproduzir.py --saida saidas/regeneradas --atualizar-figuras   # e copia para <tema>/figuras/
    python reproducao/reproduzir.py --overleaf /tmp/figuras_overleaf     # copia as aprovadas com os caminhos do LaTeX

Colunas do manifesto:
  figura      caminho que o LaTeX usa (figuras/<figura>)
  arquivo     onde a figura aprovada fica no repositório (<tema>/figuras/<nome>)
  script, argumentos, funcao   como gerar (funcao: roda só essa função do script)
  ambiente    variáveis de ambiente VAR=valor separadas por ";" ({RAIZ} = raiz da cópia temporária)
  saida       onde o script grava a figura, dentro da cópia temporária
  estado      aprovada, a revisar ou reprovada; só as aprovadas vão para <tema>/figuras/

Com --atualizar-figuras, cada PDF ganha uma prévia em <tema>/figuras/png/ (usada nos README do GitHub).
A prévia é desenhada com o Quick Look do macOS (`qlmanage`), que mantém o PDF nítido.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MANIFESTO = RAIZ / "reproducao" / "manifesto_figuras.csv"
COPIAR = ("comum", "dados", "economia", "teoria", "experimentos", "modelo")
LARGURA_PREVIA = 1200


def ler_manifesto() -> list[dict]:
    with MANIFESTO.open(encoding="utf-8") as f:
        return [l for l in csv.DictReader(f) if l["script"]]


def chave(l: dict) -> tuple:
    return (l["script"], l["argumentos"], l["funcao"], l["ambiente"])


def comando(python: str, script: Path, argumentos: str, funcao: str) -> list[str]:
    if funcao:  # roda só uma função do script
        codigo = f"import runpy; runpy.run_path({str(script)!r}, run_name='reproduzir')[{funcao!r}]()"
        return [python, "-c", codigo]
    return [python, str(script), *argumentos.split()]


def previa(pdf: Path) -> Path:
    """PNG de prévia do PDF, em <pasta do PDF>/png/<nome>.png."""
    png = pdf.parent / "png" / (pdf.stem + ".png")
    png.parent.mkdir(exist_ok=True)
    # O Quick Look do macOS desenha o PDF como vetor no tamanho final (o sips rasteriza a 72 dpi e depois amplia, o que borra).
    # qlmanage -s fixa o lado maior, então ele é escolhido para dar LARGURA_PREVIA pixels de largura.
    dims = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(pdf)], check=True, capture_output=True, text=True)
    w, h = (float(l.split(":")[1]) for l in dims.stdout.splitlines()[1:3])
    lado = round(LARGURA_PREVIA * max(1.0, h / w))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["qlmanage", "-t", "-s", str(lado), "-o", tmp, str(pdf)], check=True, capture_output=True)
        shutil.move(str(Path(tmp) / (pdf.name + ".png")), str(png))
    return png


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    venv = RAIZ / ".venv" / "bin" / "python"
    p.add_argument("--python", default=str(venv) if venv.exists() else sys.executable, help="Interpretador (padrão: .venv).")
    p.add_argument("--saida", type=Path, help="Pasta nova onde guardar as figuras refeitas (com os caminhos do LaTeX).")
    p.add_argument("--so", nargs="*", default=None, help="Refaz só estas figuras (coluna figura do manifesto).")
    p.add_argument("--atualizar-figuras", action="store_true", help="Copia as aprovadas para <tema>/figuras/ e faz as prévias.")
    p.add_argument("--overleaf", type=Path, help="Copia as aprovadas do repositório para esta pasta, com os caminhos do LaTeX.")
    p.add_argument("--verificar", action="store_true", help="Confere scripts e insumos sem executar.")
    args = p.parse_args()

    linhas = ler_manifesto()
    if args.so:
        pedidas = set(args.so)
        linhas = [l for l in linhas if l["figura"] in pedidas]
        faltam = pedidas - {l["figura"] for l in linhas}
        if faltam:
            raise KeyError(f"fora do manifesto: {sorted(faltam)}")

    if args.overleaf:
        if args.overleaf.exists():
            raise FileExistsError(args.overleaf)
        n = 0
        for l in linhas:
            if l["estado"] == "aprovada" and l["figura"].endswith(".pdf"):
                alvo = args.overleaf / l["figura"]
                alvo.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(RAIZ / l["arquivo"], alvo)
                n += 1
        print(f"{n} figuras aprovadas copiadas para {args.overleaf} (caminhos do LaTeX: figuras/<pasta>/<nome>.pdf)")
        return

    faltam = sorted({l["script"] for l in linhas if not (RAIZ / l["script"]).is_file()})
    if faltam:
        raise FileNotFoundError(faltam)
    execucoes = list(dict.fromkeys(chave(l) for l in linhas))
    if args.verificar:
        print(f"OK: {len(execucoes)} execuções, {len(linhas)} figuras com script no manifesto.")
        return
    if args.saida and args.saida.exists():
        raise FileExistsError(args.saida)

    temp = Path(tempfile.mkdtemp(prefix="dissertacao_figuras_"))
    for pasta in COPIAR:
        shutil.copytree(RAIZ / pasta, temp / pasta, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "png"))
    logs = temp / "logs"
    logs.mkdir()
    base_env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(temp / "mpl"))
    Path(base_env["MPLCONFIGDIR"]).mkdir()

    falhas = []
    for i, (script_rel, argumentos, funcao, ambiente) in enumerate(execucoes, 1):
        script = temp / script_rel
        env = dict(base_env)
        for par in filter(None, ambiente.split(";")):
            k, v = par.split("=", 1)
            env[k.strip()] = v.strip().replace("{RAIZ}", str(temp))
        rotulo = f"{i:02d}_{script.parent.name}_{script.stem}" + (f"_{argumentos.split()[0].strip('-')}" if argumentos else "")
        t0 = time.monotonic()
        r = subprocess.run(comando(args.python, script, argumentos, funcao), cwd=script.parent, env=env,
                           capture_output=True, text=True, timeout=1800)
        (logs / f"{rotulo}.log").write_text(r.stdout + "\n--- STDERR ---\n" + r.stderr)
        if r.returncode:
            falhas.append((script_rel, f"código {r.returncode}; log {logs / (rotulo + '.log')}"))
            print(f"FALHOU {rotulo}", flush=True)
            continue
        print(f"OK {rotulo} {time.monotonic() - t0:.1f}s", flush=True)

    destino = args.saida or temp / "figuras"
    destino.mkdir(parents=True)
    feitas = 0
    for l in linhas:
        origem = temp / l["saida"]
        if not origem.is_file():
            falhas.append((l["figura"], f"saída não encontrada: {l['saida']}"))
            continue
        alvo = destino / l["figura"]
        alvo.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem, alvo)
        feitas += 1
    print(f"{feitas}/{len(linhas)} figuras refeitas em {destino}; logs em {logs}")
    for f in falhas:
        print("FALHA:", *f)

    if args.atualizar_figuras:
        n = 0
        for l in linhas:
            if l["estado"] != "aprovada" or not (destino / l["figura"]).is_file():
                continue
            alvo = RAIZ / l["arquivo"]
            alvo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destino / l["figura"], alvo)
            if alvo.suffix == ".pdf":
                previa(alvo)
            n += 1
        print(f"{n} figuras aprovadas copiadas para <tema>/figuras/ (com prévias em png/).")
    if falhas:
        sys.exit(1)


if __name__ == "__main__":
    main()
