# -*- coding: utf-8 -*-
"""
35_pos_teste_comb_risco.py — combinação floresta + persistência e risco de
                             limiar no período de teste (terceiro uso).

Segue `protocolo-pos-teste-2.md`, registrado em 21/10/2026 antes desta
execução. Avaliação COMPLEMENTAR, não confirmatória; não substitui a fase 7.

Configuração do script 29 (fase 7): descartam-se as 4 últimas semanas;
treino 2014–2023; teste 2024 até a SE 30 de 2026; h = 1 e 4; florestas com
500 árvores, min_samples_leaf=2, max_features='sqrt', sementes 42–46,
previsão = média das sementes; mesmas semanas para todos os modelos.

Parte A: persistência, floresta atual, V1 e as combinações 0,5·floresta +
         0,5·persistência (pesos 0,25 e 0,75 só como sensibilidade).
Parte B: probabilidade de y(t+h) > L, L = P75 dos casos de 2014–2023;
         persistência, frequência histórica, floresta de classificação
         (atual e V1) e combinação 0,5·V1 + 0,5·persistência.

Saídas: tabela_pos_teste2_comb.csv, tabela_pos_teste2_risco.csv,
        tab_pt2_*.tex, resumo-pos-teste-2.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
FIM_TREINO = 2023
SEMANAS_DESCARTADAS = 4
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
CONFERE = {("Persistência", 1): 21.39, ("Persistência", 4): 50.66,
           ("Floresta atual", 1): 29.10, ("Floresta atual", 4): 44.37,
           ("V1", 1): 27.15, ("V1", 4): 41.70}
MOD_A = ["Persistência", "Floresta atual", "V1",
         "Comb. atual", "Comb. V1"]
MOD_B = ["Persistência", "Frequência histórica", "Floresta (atual)",
         "Floresta (V1)", "Combinação"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def media_reg(X, y, tr, te):
    ps = []
    for s in SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                   max_features="sqrt", random_state=s,
                                   n_jobs=-1).fit(X[tr], y[tr])
        ps.append(np.clip(np.expm1(rf.predict(X[te])), 0, None))
    return np.mean(ps, axis=0)


def media_clf(X, ybin, tr, te):
    ps = []
    for s in SEMENTES:
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                    max_features="sqrt", random_state=s,
                                    n_jobs=-1).fit(X[tr], ybin[tr])
        ps.append(rf.predict_proba(X[te])[:, list(rf.classes_).index(1)])
    return np.mean(ps, axis=0)


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True).iloc[:-SEMANAS_DESCARTADAS].reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    i_tr = b["ano"] <= FIM_TREINO
    i_te = b["ano"] > FIM_TREINO
    idx = pd.Series(b.index, index=b.index)
    # clima interpolado como no script 29 (só afeta a máscara de semanas comuns)
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5 = b.copy()
    b5[cc] = b5[cc].interpolate(limit_direction="both")
    XV, *_ = B.construir_atributos(b, ano_fim=int(b["ano"].max()))
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
    L = float(np.percentile(b.loc[i_tr, "casos_est"], 75))
    out = [f"PÓS-TESTE 2 — combinação e risco. Limiar L = P75(2014–2023) = {L:.1f} casos/semana"]

    regA, regB = [], []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clima_ok = XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & clima_ok & XV[B.CASOS + B.SAZ].notna().all(axis=1)
        sazonal = b["casos_est"].shift(52 - h)
        # mesmas semanas do script 29 (todos os nove modelos tinham previsão)
        te = (i_te & obs.notna() & sazonal.notna() & clim.shift(-h).notna()
              & Xs.notna().all(axis=1) & Xc.notna().all(axis=1) & clima_ok)
        yobs = obs[te].to_numpy()
        yt = b.loc[te, "casos_est"].to_numpy()
        anos = b.loc[te, "ano"].to_numpy()

        # ---- Parte A -------------------------------------------------------
        pa = {"Persistência": yt,
              "Floresta atual": media_reg(Xs, y, i_tr & ok_s, te),
              "V1": media_reg(XV[B.CASOS + B.SAZ], y, i_tr & ok_v, te)}
        for w in (0.5, 0.25, 0.75):
            pa[f"Comb. atual w{w}"] = w * pa["Floresta atual"] + (1 - w) * yt
            pa[f"Comb. V1 w{w}"] = w * pa["V1"] + (1 - w) * yt
        pa["Comb. atual"] = pa["Comb. atual w0.5"]
        pa["Comb. V1"] = pa["Comb. V1 w0.5"]
        for m, p in pa.items():
            for rec in ["teste"] + sorted(set(anos)):
                sel = np.ones(len(yobs), bool) if rec == "teste" else anos == rec
                regA.append({"h": h, "recorte": str(rec), "modelo": m, "n": int(sel.sum()),
                             "RMSE": rmse(yobs[sel], p[sel]), "MAE": mae(yobs[sel], p[sel])})

        # ---- Parte B -------------------------------------------------------
        evento = (obs > L).astype(float)
        o = evento[te].to_numpy()
        freq = (b.loc[i_tr, "casos_est"] > L).groupby(b.loc[i_tr, "semana"]).mean()
        pb = {"Persistência": (yt > L).astype(float),
              "Frequência histórica": b["semana"].shift(-h)[te].map(freq).fillna(
                  float((b.loc[i_tr, "casos_est"] > L).mean())).to_numpy(),
              "Floresta (atual)": media_clf(Xs, evento, i_tr & ok_s, te),
              "Floresta (V1)": media_clf(XV[B.CASOS + B.SAZ], evento, i_tr & ok_v, te)}
        pb["Combinação"] = 0.5 * pb["Floresta (V1)"] + 0.5 * pb["Persistência"]
        cruz = (yt <= L) & (o == 1)
        for m in MOD_B:
            for rec in ["teste"] + sorted(set(anos)):
                sel = np.ones(len(o), bool) if rec == "teste" else anos == rec
                al = pb[m][sel] >= 0.5
                oo = o[sel]
                regB.append({"h": h, "recorte": str(rec), "modelo": m, "n": int(sel.sum()),
                             "eventos": int(oo.sum()),
                             "brier": float(np.mean((pb[m][sel] - oo) ** 2)),
                             "detectados": int((al & (oo == 1)).sum()),
                             "alarmes_falsos": int((al & (oo == 0)).sum()),
                             "cruzamentos": int(cruz[sel].sum()),
                             "cruz_antecipados": int((al & cruz[sel]).sum())})

    A = pd.DataFrame(regA); Bt = pd.DataFrame(regB)
    A.to_csv(SAIDA / "tabela_pos_teste2_comb.csv", index=False, float_format="%.4f")
    Bt.to_csv(SAIDA / "tabela_pos_teste2_risco.csv", index=False, float_format="%.5f")
    relatorio(A, Bt, out)


def relatorio(A, Bt, out):
    out += ["", "CONFERÊNCIA (script 29)"]
    ok = True
    for (m, h), v in CONFERE.items():
        r = float(A[(A.h == h) & (A.recorte == "teste") & (A.modelo == m)].RMSE.iloc[0])
        ok &= round(r, 2) == v
        out.append(f"  {m:15s} h={h}: {r:6.2f} (esperado {v:6.2f}) {'OK' if round(r, 2) == v else 'DIFERENTE'}")
    out.append("  -> " + ("CONFIRMADA" if ok else "FALHOU: não interpretar"))

    anos = sorted(r for r in A.recorte.unique() if r != "teste")
    cols = anos + ["teste"]
    for h in HORIZONTES:
        out += ["", f"PARTE A — RMSE, h={h}: " + "  ".join(f"{c:>8s}" for c in cols)]
        for m in MOD_A + ["Comb. atual w0.25", "Comb. atual w0.75", "Comb. V1 w0.25", "Comb. V1 w0.75"]:
            g = A[(A.h == h) & (A.modelo == m)].set_index("recorte").RMSE
            out.append(f"  {m:20s}" + "".join(f"{g[c]:10.2f}" for c in cols))
        for m in ("Comb. atual", "Comb. V1"):
            g = A[(A.h == h)].pivot(index="recorte", columns="modelo", values="RMSE")
            vp = int((g.loc[anos, m] < g.loc[anos, "Persistência"]).sum())
            base = "Floresta atual" if m == "Comb. atual" else "V1"
            vf = int((g.loc[anos, m] < g.loc[anos, base]).sum())
            out.append(f"  {m}: vence persistência em {vp}/{len(anos)} anos "
                       f"({'sim' if g.loc['teste', m] < g.loc['teste', 'Persistência'] else 'não'} no teste inteiro); "
                       f"vence a floresta sozinha em {vf}/{len(anos)} "
                       f"({'sim' if g.loc['teste', m] < g.loc['teste', base] else 'não'} no teste inteiro)")
        # robustez: excesso sobre o melhor entre persistência e floresta, por ano
        for m, base in (("Comb. atual", "Floresta atual"), ("Comb. V1", "V1")):
            g = A[(A.h == h)].pivot(index="recorte", columns="modelo", values="RMSE").loc[anos]
            best = g[["Persistência", base]].min(axis=1)
            out.append(f"  pior excesso sobre o melhor dos dois ({base}): "
                       f"persist. {((g['Persistência']/best-1)*100).max():.1f}%  "
                       f"floresta {((g[base]/best-1)*100).max():.1f}%  "
                       f"combinação {((g[m]/best-1)*100).max():.1f}%")

    for h in HORIZONTES:
        out += ["", f"PARTE B — Brier, h={h}: " + "  ".join(f"{c:>8s}" for c in cols)]
        ev = Bt[(Bt.h == h) & (Bt.modelo == "Persistência")].set_index("recorte")
        out.append("  eventos            " + "".join(f"{int(ev.loc[c,'eventos']):10d}" for c in cols))
        for m in MOD_B:
            g = Bt[(Bt.h == h) & (Bt.modelo == m)].set_index("recorte")
            out.append(f"  {m:20s}" + "".join(f"{g.loc[c,'brier']:10.3f}" for c in cols)
                       + f"   | detect. {g.loc['teste','detectados']}/{g.loc['teste','eventos']}"
                         f" falsos {g.loc['teste','alarmes_falsos']}"
                         f" cruz. antec. {g.loc['teste','cruz_antecipados']}/{g.loc['teste','cruzamentos']}")

    # tabelas LaTeX
    for h in HORIZONTES:
        R = []
        g = A[A.h == h].pivot(index="modelo", columns="recorte", values="RMSE")
        for m in MOD_A:
            v = [g.loc[m, c] for c in cols]
            cel = [(r"\textbf{%s}" if g.loc[m, c] == g.loc[MOD_A, c].min() else "%s") % br(g.loc[m, c])
                   for c in cols]
            nome = {"Comb. atual": "Floresta atual + persistência",
                    "Comb. V1": "V1 + persistência"}.get(m, m)
            R.append(f"{nome} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_pt2_comb_h{h}.tex").write_text("\n".join(R), encoding="utf-8")
        R = []
        gb = Bt[Bt.h == h].pivot(index="modelo", columns="recorte", values="brier")
        ev = Bt[(Bt.h == h) & (Bt.modelo == "Persistência")].set_index("recorte").eventos
        R.append("Semanas acima do limiar & " + " & ".join(str(int(ev[c])) for c in cols) + r" \\")
        R.append(r"\midrule")
        for m in MOD_B:
            cel = [(r"\textbf{%s}" if gb.loc[m, c] == gb.loc[MOD_B, c].min() else "%s") % br(gb.loc[m, c], 3)
                   for c in cols]
            R.append(f"{m} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_pt2_risco_h{h}.tex").write_text("\n".join(R), encoding="utf-8")
    R = []
    for m in MOD_B:
        cel = []
        for h in HORIZONTES:
            g = Bt[(Bt.h == h) & (Bt.modelo == m) & (Bt.recorte == "teste")].iloc[0]
            cel += [f"{g.detectados} de {g.eventos}", str(g.alarmes_falsos),
                    f"{g.cruz_antecipados} de {g.cruzamentos}"]
        R.append(f"{m} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_pt2_risco_sec.tex").write_text("\n".join(R), encoding="utf-8")

    txt = "\n".join(out)
    (SAIDA / "resumo-pos-teste-2.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
