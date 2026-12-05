# -*- coding: utf-8 -*-
"""
23_diluicao_e_anos.py — a ideia dos anos anteriores, sem a diluição de
                        atributos, avaliada em sete dobras.

HIPOTESE. As colunas de anos correspondentes fracassaram por dois motivos
somados: (i) custam semanas de treino, e (ii) com max_features='sqrt' a
arvore sorteia so ~3 colunas por divisao, entao colunas novas EXPULSAM as
boas em muitas divisoes. O motivo (ii) e' conserto, nao propriedade da
ideia: com max_features=1.0 todas as colunas sao consideradas sempre.

DESENHO. Origem movel, sete dobras (2017 a 2023), como nos scripts 21 e
22 — uma janela unica ja nos enganou duas vezes.

Duas perguntas, dois conjuntos de linhas:

  Q1  max_features=1.0 ajuda por si so?
      -> modelo de 10 atributos, nas SUAS proprias linhas validas.

  Q2  as colunas de anos anteriores ajudam quando nao ha diluicao?
      -> 10 contra 10+6, ambos nas MESMAS linhas (as validas para 10+6),
         com cada valor de max_features.

PROTOCOLO. 2014-2023. O conjunto de teste (2024+) NAO e' lido.

Sementes: as mesmas cinco da fase 5.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
from importlib import import_module
F = import_module("05_floresta")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
DOBRAS = range(2017, 2024)
JANELA = (-2, -1, 0)
ANOS = (1, 2)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def avalia(X, y, tr, te, mf):
    yobs = np.expm1(y[te].to_numpy())
    rs, ms = [], []
    for s in F.SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                   max_features=mf, random_state=s, n_jobs=-1)
        rf.fit(X[tr], y[tr])
        p = np.clip(np.expm1(rf.predict(X[te])), 0, None)
        rs.append(rmse(yobs, p)); ms.append(mae(yobs, p))
    return float(np.mean(rs)), float(np.mean(ms))


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")

    print("DILUIÇÃO DE ATRIBUTOS E ANOS ANTERIORES — 7 dobras, 5 sementes")
    print("Teste (2024+) não lido.\n")

    reg = []
    for h in F.HORIZONTES:
        X0, y = F.montar_atributos(b, h, False)
        A = pd.DataFrame(index=b.index)
        for k in ANOS:
            for o in JANELA:
                A[f"ano{k}_desl{o:+d}"] = b["log_casos"].shift(52 * k - h - o)
        XA = pd.concat([X0, A], axis=1)

        ok0 = X0.notna().all(axis=1) & y.notna()
        okA = XA.notna().all(axis=1) & y.notna()

        for Y in DOBRAS:
            for mf in ("sqrt", 1.0):
                rot_mf = "sqrt" if mf == "sqrt" else "todas"
                # Q1: 10 atributos, linhas próprias (treino completo)
                tr, te = (b.ano < Y) & ok0, (b.ano == Y) & ok0
                if tr.sum() >= 100 and te.sum() >= 30:
                    r, m = avalia(X0, y, tr, te, mf)
                    reg.append({"h": h, "dobra": Y, "conj": "completo",
                                "mf": rot_mf, "atrib": "10", "RMSE": r,
                                "MAE": m, "n_tr": int(tr.sum())})
                # Q2: 10 e 10+6 nas mesmas linhas
                trA, teA = (b.ano < Y) & okA, (b.ano == Y) & okA
                if trA.sum() >= 100 and teA.sum() >= 30:
                    for rot, X in (("10", X0), ("10+anos", XA)):
                        r, m = avalia(X, y, trA, teA, mf)
                        reg.append({"h": h, "dobra": Y, "conj": "comum",
                                    "mf": rot_mf, "atrib": rot, "RMSE": r,
                                    "MAE": m, "n_tr": int(trA.sum())})

    t = pd.DataFrame(reg)
    t.to_csv("/home/claude/res23.csv", index=False)

    print("=" * 66)
    print("Q1 — max_features: 'sqrt' contra 'todas', modelo de 10 atributos")
    print("=" * 66)
    for h in F.HORIZONTES:
        g = t[(t.h == h) & (t.conj == "completo")].pivot(
            index="dobra", columns="mf", values="RMSE")
        g["ganho"] = (1 - g["todas"] / g["sqrt"]) * 100
        print(f"\nh = {h}")
        print(f"  {'dobra':>5s} {'sqrt':>8s} {'todas':>8s} {'ganho':>8s}")
        for d, r in g.iterrows():
            print(f"  {int(d):5d} {r['sqrt']:8.2f} {r['todas']:8.2f} "
                  f"{r['ganho']:+7.1f}%")
        print(f"  'todas' ganha em {(g.ganho > 0).sum()} de {len(g)} dobras, "
              f"mediana {g.ganho.median():+.1f}%")

    print("\n" + "=" * 66)
    print("Q2 — anos anteriores, mesmas linhas, por max_features")
    print("=" * 66)
    for h in F.HORIZONTES:
        for mf in ("sqrt", "todas"):
            g = t[(t.h == h) & (t.conj == "comum") & (t.mf == mf)].pivot(
                index="dobra", columns="atrib", values="RMSE")
            g["ganho"] = (1 - g["10+anos"] / g["10"]) * 100
            print(f"\nh = {h}, max_features = {mf}")
            print(f"  {'dobra':>5s} {'só 10':>8s} {'10+anos':>8s} {'ganho':>8s}")
            for d, r in g.iterrows():
                print(f"  {int(d):5d} {r['10']:8.2f} {r['10+anos']:8.2f} "
                      f"{r['ganho']:+7.1f}%")
            print(f"  anos anteriores ganham em {(g.ganho > 0).sum()} de "
                  f"{len(g)}, mediana {g.ganho.median():+.1f}%")


if __name__ == "__main__":
    main()
