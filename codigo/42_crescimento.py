# -*- coding: utf-8 -*-
"""
42_crescimento.py — atributos de crescimento ("derivadas") em V1, nas sete dobras.

Segue `protocolo-crescimento.md`, registrado em 24/10/2026 antes desta execução.

  * V1: casos_lag1–4 (log), sin52, cos52;
  * V1 + crescimento: + cresc1 = lag1 − lag2; tend3 = (lag1 − lag4)/3;
  * V1 + crescimento + aceleração: + acel = (lag1 − lag2) − (lag2 − lag3);
  * linhas e semanas de V1 nos scripts 27/30/33; regressão (RMSE) e
    classificação do risco de limiar (Brier, cruzamentos), como no script 34;
  * importância por grupo das versões novas (método do script 37);
  * o teste (2024+) NÃO é usado. Sementes 42–46.

Saídas: tabela_crescimento.csv, risco_crescimento.csv, importancia_crescimento.csv,
tab_cr_*.tex, resumo-crescimento.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
B = import_module("27_floresta_clima_biologico")
S37 = import_module("37_importancia_grupos")          # perm_score

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
V1 = B.CASOS + B.SAZ
CRESC = ["cresc1", "tend3"]
ACEL = ["acel"]
ATR = {"V1": V1, "V1 + crescimento": V1 + CRESC, "V1 + cresc. + aceleração": V1 + CRESC + ACEL}
MODELOS = list(ATR)


def grupo(c):
    if c.startswith("casos_lag"):
        return "Casos recentes"
    if c in ("sin52", "cos52"):
        return "Sazonalidade"
    return "Crescimento"


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)
    X = XV.copy()
    X["cresc1"] = X["casos_lag1"] - X["casos_lag2"]
    X["tend3"] = (X["casos_lag1"] - X["casos_lag4"]) / 3
    X["acel"] = (X["casos_lag1"] - X["casos_lag2"]) - (X["casos_lag2"] - X["casos_lag3"])
    idx = pd.Series(b.index, index=b.index)

    reg, risco, imp = [], [], []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        ok_v = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        for rot, a0, a1 in JANELAS:
            i_tr = b["ano"] < a0
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            tr = i_tr & ok_v
            yo = obs[te].to_numpy()
            linha = {"h": h, "janela": rot}
            for m, atr in ATR.items():
                rs = []
                for s in SEMENTES:
                    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                               random_state=s, n_jobs=-1).fit(X.loc[tr, atr], y[tr])
                    Xte = X.loc[te, atr]
                    r0 = rmse(yo, np.clip(np.expm1(rf.predict(Xte)), 0, None)); rs.append(r0)
                    if m != "V1" and rot != "2022–2023":
                        def sc(mod, Z, k=1):
                            q = np.clip(np.expm1(mod.predict(Z)), 0, None).reshape(k, -1)
                            return [rmse(yo, v) for v in q]
                        rng = np.random.default_rng(50_000_000 + 10_000 * h + 100 * (a0 - 2000) + s
                                                    + 1_000_000 * MODELOS.index(m))
                        for g in ("Casos recentes", "Sazonalidade", "Crescimento"):
                            cols = [c for c in atr if grupo(c) == g]
                            imp.append({"h": h, "ano": a0, "modelo": m, "semente": s, "grupo": g,
                                        "imp": (S37.perm_score(rf, Xte, cols, sc, rng) / r0 - 1) * 100})
                linha[m] = float(np.mean(rs))
            reg.append(linha)

            if rot == "2022–2023":
                continue
            # ---- risco de limiar (script 34) ----------------------------------
            L = float(np.percentile(b.loc[i_tr, "casos_est"], 75))
            ev = (obs > L).astype(float)
            o = ev[te].to_numpy()
            yt = b.loc[te, "casos_est"].to_numpy()
            cruz = (yt <= L) & (o == 1)
            for m, atr in ATR.items():
                ps = []
                for s in SEMENTES:
                    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                                random_state=s, n_jobs=-1).fit(X.loc[tr, atr], ev[tr])
                    pr = rf.predict_proba(X.loc[te, atr])
                    ps.append(pr[:, list(rf.classes_).index(1)] if 1 in rf.classes_ else np.zeros(int(te.sum())))
                p = np.mean(ps, axis=0)
                al = p >= 0.5
                risco.append({"h": h, "janela": rot, "modelo": m, "eventos": int(o.sum()),
                              "brier": float(np.mean((p - o) ** 2)),
                              "detectados": int((al & (o == 1)).sum()),
                              "alarmes_falsos": int((al & (o == 0)).sum()),
                              "cruzamentos": int(cruz.sum()), "cruz_antecipados": int((al & cruz).sum())})
            print(f"h={h} {rot:>9s} " + "  ".join(f"{m} {linha[m]:6.2f}" for m in MODELOS), flush=True)

    T = pd.DataFrame(reg); Rk = pd.DataFrame(risco); I = pd.DataFrame(imp)
    T.to_csv(SAIDA / "tabela_crescimento.csv", index=False, float_format="%.4f")
    Rk.to_csv(SAIDA / "risco_crescimento.csv", index=False, float_format="%.5f")
    I.to_csv(SAIDA / "importancia_crescimento.csv", index=False, float_format="%.5f")
    relatorio(T, Rk, I)


def relatorio(T, Rk, I):
    L = ["CRESCIMENTO E ACELERAÇÃO EM V1 — 7 dobras. Teste não usado.", ""]
    esc = pd.read_csv(SAIDA / "tabela_escalas.csv"); esc = esc[(esc.escala == "log") & (esc.modelo == "V1")]
    r34 = pd.read_csv(SAIDA / "tabela_risco.csv"); r34 = r34[r34.modelo == "Floresta (V1)"]
    d1 = max(abs(r.V1 - float(esc[(esc.h == r.h) & (esc.janela == r.janela)].RMSE.iloc[0])) for _, r in T.iterrows())
    rv = Rk[Rk.modelo == "V1"]
    d2 = max(abs(r.brier - float(r34[(r34.h == r.h) & (r34.janela == r.janela)].brier.iloc[0])) for _, r in rv.iterrows())
    ok = d1 <= 0.011 and d2 <= 0.001
    L.append(f"Conferência: V1 × script 30, maior diferença {d1:.3f}; Brier V1 × script 34, {d2:.4f} -> "
             + ("OK" if ok else "FALHOU"))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou.")

    D = T[T.janela != "2022–2023"]
    L += ["", "RMSE — comparações (7 dobras)"]
    R = []
    for a, b_ in (("V1 + crescimento", "V1"), ("V1 + cresc. + aceleração", "V1"),
                  ("V1 + cresc. + aceleração", "V1 + crescimento")):
        cel = []
        for h in HORIZONTES:
            g = D[D.h == h]; d = np.log(g[a] / g[b_])
            v = int((d < 0).sum()); gan = float(((1 - g[a] / g[b_]) * 100).median()); p = wilcoxon(d).pvalue
            L.append(f"  h={h} {a} × {b_}: vence {v}/7, ganho mediano {gan:+.1f}%, p={p:.3f}")
            cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(p, 3)]
        R.append(f"{a} × {b_} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_cr_comp.tex").write_text("\n".join(R), encoding="utf-8")
    L.append("  RMSE mediano nas dobras (h=1 / h=4): " + "; ".join(
        f"{m} {D[D.h == 1][m].median():.2f} / {D[D.h == 4][m].median():.2f}" for m in MODELOS))

    for h in HORIZONTES:
        R = []
        for _, r in T[T.h == h].iterrows():
            if r.janela == "2022–2023":
                R.append(r"\midrule")
            v = [r[m] for m in MODELOS]
            R.append(f"{r.janela.replace('–', '--')} & " + " & ".join(
                (r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v) + r" \\")
        (SAIDA / f"tab_cr_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "RISCO DE LIMIAR (7 dobras)"]
    R = []
    for m in MODELOS:
        cel = []
        for h in HORIZONTES:
            g = Rk[(Rk.h == h) & (Rk.modelo == m)].set_index("janela")
            base = Rk[(Rk.h == h) & (Rk.modelo == "V1")].set_index("janela").brier
            txt = f"Brier médio {g.brier.mean():.4f}; detectados {g.detectados.sum()}/{g.eventos.sum()}, " \
                  f"falsos {g.alarmes_falsos.sum()}, cruzamentos antecipados {g.cruz_antecipados.sum()}/{g.cruzamentos.sum()}"
            if m != "V1":
                d = base - g.brier
                txt += f"; vence V1 no Brier em {int((d > 0).sum())}/7"
            L.append(f"  h={h} {m:26s} {txt}")
            cel += [br(g.brier.mean(), 3), f"{g.cruz_antecipados.sum()} de {g.cruzamentos.sum()}",
                    "---" if m == "V1" else f"{int((base - g.brier > 0).sum())} de 7"]
        R.append(f"{m} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_cr_risco.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "IMPORTÂNCIA POR GRUPO (aumento do RMSE %, mediana [mín; máx] nas 7 dobras)"]
    M = I.groupby(["h", "ano", "modelo", "grupo"]).imp.mean().reset_index()
    Ri = []
    for m in MODELOS[1:]:
        cel = []
        for h in HORIZONTES:
            piv = M[(M.h == h) & (M.modelo == m)].pivot(index="ano", columns="grupo", values="imp")
            top = piv.idxmax(axis=1).value_counts()
            L.append(f"  h={h} {m:26s} " + " | ".join(
                f"{g} {piv[g].median():+.1f}% [{piv[g].min():+.1f}; {piv[g].max():+.1f}] (1º em {top.get(g, 0)})"
                for g in ("Casos recentes", "Sazonalidade", "Crescimento")))
            cel += [f"{br(piv[g].median(), 1)}" for g in ("Casos recentes", "Sazonalidade", "Crescimento")]
        Ri.append(f"{m} & {cel[0]} & {cel[3]} & {cel[1]} & {cel[4]} & {cel[2]} & {cel[5]} \\\\")
    (SAIDA / "tab_cr_imp.tex").write_text("\n".join(Ri), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-crescimento.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
