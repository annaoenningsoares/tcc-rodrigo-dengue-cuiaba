# -*- coding: utf-8 -*-
"""
39_documento_cinco_florestas.py — números e tabelas do documento
"As cinco florestas do TCC" (floresta-tcc.pdf).

Não avalia nada de novo e não abre o teste: reúne resultados já registrados
(scripts 25, 29, 30, 33, 35, 37, 38, 40) e calcula o exemplo da semana SE 202310
para V1 com clima e V1 + persistência, nas mesmas condições do script 28
(treino 2014–2021, sementes 42–46, previsão = média das sementes).

Conferência: as previsões do exemplo para a floresta atual, a atual com clima
e V1 devem reproduzir o script 28 (exemplo/exemplo.txt) em 0,1 caso.

Saídas (pasta doc5/): ex_previsoes_h1.tex, ex_previsoes_h4.tex,
    tab_dobras_h1.tex, tab_dobras_h4.tex, tab_teste.tex, resumo-doc5.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
RAIZ = Path(__file__).resolve().parent
SAIDA = RAIZ / "doc5"
SAIDA.mkdir(exist_ok=True)
SEMENTES = [42, 43, 44, 45, 46]
SE_ORIGEM, FIM_TREINO = 202310, 2021
CONF28 = {(1, "Atual"): 50.0, (1, "Atual com clima"): 50.6, (1, "V1"): 50.3,
          (4, "Atual"): 35.9, (4, "Atual com clima"): 37.3, (4, "V1"): 38.6}
# SIR na fase 7 (resumo-fase7.txt): MAE e RMSE no teste
SIR_TESTE = {1: (40.05, 62.90), 4: (40.35, 63.48)}


def br(x, d=1):
    return f"{x:.{d}f}".replace(".", "{,}")


def prever(X, y, tr, linha):
    ps = []
    for s in SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                   random_state=s, n_jobs=-1).fit(X.loc[tr], y[tr])
        ps.append(float(np.clip(np.expm1(rf.predict(X.loc[[linha]])), 0, None)[0]))
    return float(np.mean(ps))


def exemplo(L):
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    b5 = b.copy()
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5[cc] = b5[cc].interpolate(limit_direction="both")
    XV, *_ = B.construir_atributos(b)
    idx = pd.Series(b.index, index=b.index)
    t = int(b.index[b["SE"] == SE_ORIGEM][0])
    i_tr = b["ano"] <= FIM_TREINO
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
    ok_ok = True
    for h in (1, 4):
        y = b["log_casos"].shift(-h)
        obs = float(b["casos_est"].shift(-h)[t])
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clima = [c for c in Xc.columns if c not in Xs.columns]
        okV = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        prev = {"Persistência": float(b.loc[t, "casos_est"]),
                "Sazonal-ingênuo": float(b.loc[t + h - 52, "casos_est"]),
                "Climatologia": float(np.expm1(clim.shift(-h)[t]))}
        prev["Atual"] = prever(Xs, y, i_tr & ok_s, t)
        prev["Atual com clima"] = prever(Xc, y, i_tr & ok_c, t)
        prev["V1"] = prever(XV[B.CASOS + B.SAZ], y, i_tr & okV, t)
        prev["V1 com clima"] = prever(Xc[[f"casos_lag{k}" for k in range(1, 5)] + ["sin52", "cos52"] + clima],
                                      y, i_tr & ok_c, t)
        prev["V1 + persistência"] = 0.5 * prev["V1"] + 0.5 * prev["Persistência"]
        L += ["", f"h={h}: origem SE {SE_ORIGEM} ({prev['Persistência']:.0f} casos), alvo SE "
              f"{int(b.loc[t + h, 'SE'])}, observado {obs:.0f}"]
        R = []
        for m, p in prev.items():
            extra = ""
            if (h, m) in CONF28:
                d = abs(round(p, 1) - CONF28[(h, m)])
                ok_ok &= d <= 0.1
                extra = f"   (script 28: {CONF28[(h, m)]:.1f}, dif {d:.1f})"
            L.append(f"  {m:20s} {p:6.1f}   erro {p - obs:+6.1f}{extra}")
            R.append(f"{m} & {br(p)} & ${br(p - obs)}$ \\\\")
        (SAIDA / f"ex_previsoes_h{h}.tex").write_text(
            "\n".join(R).replace("$-", "$-").replace("$", ""), encoding="utf-8")
        if h == 1:
            L.append("  valores dos atributos climáticos na origem: " +
                     ", ".join(f"{c}={Xc.loc[t, c]:.1f}" for c in clima))
    L.append("Conferência do exemplo (script 28): " + ("OK" if ok_ok else "FALHOU"))
    if not ok_ok:
        print("\n".join(L)); sys.exit(1)


def tabelas(L):
    d25 = pd.read_csv(RAIZ / "tabela_rmse_dobras.csv")
    esc = pd.read_csv(RAIZ / "tabela_escalas.csv"); esc = esc[esc.escala == "log"]
    v1c = pd.read_csv(RAIZ / "tabela_v1_clima.csv")
    comb = pd.read_csv(RAIZ / "tabela_combinacao.csv"); comb = comb[comb.floresta_de == "V1"]
    cols = ["Persistência", "Sazonal-ingênuo", "Climatologia", "Atual", "Atual com clima",
            "V1", "V1 com clima", "V1 + persistência"]
    for h in (1, 4):
        R = []
        for j in [str(Y) for Y in range(2017, 2024)] + ["2022–2023"]:
            r25 = d25[(d25.h == h) & (d25.janela == j)].iloc[0]
            g = lambda m: float(esc[(esc.h == h) & (esc.janela == j) & (esc.modelo == m)].RMSE.iloc[0])
            rv = v1c[(v1c.h == h) & (v1c.janela == j)].iloc[0]
            rc = comb[(comb.h == h) & (comb.janela == j)].iloc[0]
            v = [r25["Persistência"], r25["Sazonal-ingênuo"], r25["Climatologia"], g("Floresta atual"),
                 rv["Atual com clima"], g("V1"), rv["V1 com clima"], rc["RMSE_w0.5"]]
            if j == "2022–2023":
                R.append(r"\midrule")
            R.append(f"{j.replace('–', '--')} & " + " & ".join(
                (r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v) + r" \\")
            L.append(f"  h={h} {j:>9s} " + "  ".join(f"{x:6.2f}" for x in v))
        (SAIDA / f"tab_dobras_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    pt = pd.read_csv(RAIZ / "tabela_pos_teste.csv"); pt = pt[pt.recorte == "teste"]
    pc = pd.read_csv(RAIZ / "tabela_pos_teste2_comb.csv"); pc = pc[pc.recorte == "teste"]
    p3 = pd.read_csv(RAIZ / "tabela_pos_teste3.csv"); p3 = p3[p3.recorte == "teste"]   # script 40
    nomes = [("Persistência", "Persistência"), ("Sazonal-ingênuo", "Sazonal-ingênuo"),
             ("Climatologia$^{a}$", "Climatologia"), ("SIR sazonal", None),
             ("Floresta atual", "Floresta atual"), ("Atual com clima$^{a}$", "Floresta atual com clima"),
             ("V1$^{a}$", "V1"), ("V1 com clima$^{b}$", "V1c"), ("V1 + persistência$^{a}$", "Comb. V1")]
    vals = {}
    for rot, m in nomes:
        linha = []
        for h in (1, 4):
            if m is None:
                linha += list(SIR_TESTE[h])
            elif m == "V1c":
                r = p3[(p3.h == h) & (p3.modelo == "V1 com clima")].iloc[0]; linha += [r.MAE, r.RMSE]
            elif m == "Comb. V1":
                r = pc[(pc.h == h) & (pc.modelo == m)].iloc[0]; linha += [r.MAE, r.RMSE]
            else:
                r = pt[(pt.h == h) & (pt.modelo == m)].iloc[0]; linha += [r.MAE, r.RMSE]
        vals[rot] = linha
    melhor = [np.nanmin([v[k] for v in vals.values()]) for k in range(4)]
    R = []
    for rot, v in vals.items():
        cel = ["---" if np.isnan(x) else ((r"\textbf{%s}" if abs(x - melhor[k]) < 1e-9 else "%s") % br(x))
               for k, x in enumerate(v)]
        R.append(f"{rot} & " + " & ".join(cel) + r" \\")
        L.append(f"  teste {rot:24s} " + "  ".join("  ---" if np.isnan(x) else f"{x:6.2f}" for x in v))
    (SAIDA / "tab_teste.tex").write_text("\n".join(R), encoding="utf-8")


if __name__ == "__main__":
    L = ["DOCUMENTO DAS CINCO FLORESTAS — números reunidos (nenhuma avaliação nova)."]
    exemplo(L)
    L += ["", "RMSE POR DOBRA: persist, sazonal, climat, atual, atual+clima, V1, V1+clima, V1+persist"]
    tabelas(L)
    txt = "\n".join(L)
    (SAIDA / "resumo-doc5.txt").write_text(txt, encoding="utf-8")
    print(txt)
