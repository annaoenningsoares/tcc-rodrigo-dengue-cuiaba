# -*- coding: utf-8 -*-
"""
37_importancia_grupos.py — importância dos atributos por grupo, nas sete dobras.

Segue `protocolo-importancia.md`, registrado em 22/10/2026 antes desta execução.

  * florestas de regressão: original, original com clima, V1, V2, V3
    (mesmas linhas e semanas dos scripts 25 e 27);
  * florestas de classificação do risco de limiar (P75 do treino): atributos
    da original e de V1 (como no script 34);
  * grupos: casos recentes (lag1–4), casos antigos (lag5–8), sazonalidade
    (sin52, cos52), clima;
  * medida: colunas do grupo embaralhadas juntas nas semanas avaliadas,
    20 repetições; regressão -> aumento relativo do RMSE (casos/semana, %);
    classificação -> aumento absoluto do Brier;
  * média nas sementes 42–46; mediana e faixa nas 7 dobras;
  * descritivo: três atributos individuais mais importantes por modelo.
  O teste (2024+) NÃO é avaliado.

Saídas: importancia_grupos.csv, importancia_atributos.csv,
        tab_imp_*.tex, importancia-grupos.pdf, resumo-importancia.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
ANOS = list(range(2017, 2024))
REPETICOES = 20
GRUPOS = ["Casos recentes", "Casos antigos", "Sazonalidade", "Clima"]
MOD_REG = ["Original", "Original com clima", "V1", "V2", "V3"]
MOD_CLF = ["Risco (original)", "Risco (V1)"]


def grupo_de(c):
    if c.startswith("casos_lag"):
        return "Casos recentes" if int(c.replace("casos_lag", "")) <= 4 else "Casos antigos"
    if c in ("sin52", "cos52"):
        return "Sazonalidade"
    return "Clima"


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def br(x, d=1):
    return f"{x:.{d}f}".replace(".", "{,}")


def perm_score(modelo, X, cols, score, rng):
    """Score médio (REPETICOES) com as colunas `cols` embaralhadas juntas.
    As repetições são empilhadas numa só matriz para uma única chamada de predição;
    `score` recebe (modelo, Z) e devolve o vetor de previsões avaliado bloco a bloco."""
    n = len(X)
    blocos = []
    for _ in range(REPETICOES):
        Xp = X.copy()
        ordem = rng.permutation(n)
        Xp[cols] = X[cols].to_numpy()[ordem]
        blocos.append(Xp)
    Z = pd.concat(blocos, ignore_index=True)
    return float(np.mean(score(modelo, Z, REPETICOES)))


def main():
    # base com clima interpolado (script 25) e base bruta (scripts 27 e 34)
    b0 = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    for d in (b0,):
        d["ano"] = d["SE"] // 100
        d["semana"] = d["SE"] % 100
        d["log_casos"] = np.log1p(d["casos_est"])
    b = b0.copy()
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")
    XV, *_ = B.construir_atributos(b0)
    idx = pd.Series(b.index, index=b.index)
    ref_esc = pd.read_csv(SAIDA / "tabela_escalas.csv"); ref_esc = ref_esc[ref_esc.escala == "log"]
    ref25 = pd.read_csv(SAIDA / "tabela_rmse_dobras.csv")
    ref27 = pd.read_csv(SAIDA / "tabela_clima_biologico.csv")
    ref34 = pd.read_csv(SAIDA / "tabela_risco.csv")

    G, A, C = [], [], []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b, h, False)
        Xc, _ = F.montar_atributos(b, h, True)
        Xs0, _ = F.montar_atributos(b0, h, False)        # = Xs (sem clima)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        for Y in ANOS:
            i_tr = b["ano"] < Y
            te = (b["ano"] == Y) & ok_te
            yo = obs[te].to_numpy()
            XA = XV.copy()
            for c in B.CLIMA:
                tab = XV.loc[i_tr].groupby(b["semana"])[c].mean()
                XA[c] = XV[c] - b["semana"].map(tab).fillna(tab.loc[52])
            confs = {"Original": (Xs, list(Xs.columns), i_tr & ok_s),
                     "Original com clima": (Xc, list(Xc.columns), i_tr & ok_c),
                     "V1": (XV, B.CASOS + B.SAZ, i_tr & ok_v),
                     "V2": (XV, B.CASOS + B.SAZ + B.CLIMA, i_tr & ok_v),
                     "V3": (XA, B.CASOS + B.SAZ + B.CLIMA, i_tr & ok_v)}
            for m, (X, atr, tr) in confs.items():
                Xte = X.loc[te, atr]
                grupos = sorted({grupo_de(c) for c in atr}, key=GRUPOS.index)
                base, gi, ai = [], {g: [] for g in grupos}, {c: [] for c in atr}
                for s in SEMENTES:
                    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                               max_features="sqrt", random_state=s,
                                               n_jobs=-1).fit(X.loc[tr, atr], y[tr])
                    def sc(mod, Z, k=1):
                        p = np.clip(np.expm1(mod.predict(Z)), 0, None).reshape(k, -1)
                        return [rmse(yo, q) for q in p]
                    r0 = sc(rf, Xte)[0]; base.append(r0)
                    rng = np.random.default_rng(10_000 * h + 100 * (Y - 2000) + s
                                                + 1_000_000 * MOD_REG.index(m))
                    for g in grupos:
                        cols = [c for c in atr if grupo_de(c) == g]
                        gi[g].append((perm_score(rf, Xte, cols, sc, rng) / r0 - 1) * 100)
                    for c in atr:
                        ai[c].append((perm_score(rf, Xte, [c], sc, rng) / r0 - 1) * 100)
                C.append({"h": h, "ano": Y, "modelo": m, "RMSE_base": float(np.mean(base))})
                for g in grupos:
                    G.append({"h": h, "ano": Y, "modelo": m, "grupo": g, "imp": float(np.mean(gi[g]))})
                for c in atr:
                    A.append({"h": h, "ano": Y, "modelo": m, "atributo": c, "imp": float(np.mean(ai[c]))})
                print(f"h={h} {Y} {m:20s} RMSE {np.mean(base):6.2f} | " +
                      "  ".join(f"{g[:8]} {np.mean(gi[g]):+6.1f}%" for g in grupos), flush=True)

            # ---- risco de limiar (classificação), como no script 34 -----------
            L = float(np.percentile(b.loc[i_tr, "casos_est"], 75))
            ev = (obs > L).astype(float)
            o = ev[te].to_numpy()
            ok_v34 = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
            for m, (X, atr, tr) in {"Risco (original)": (Xs0, list(Xs0.columns), i_tr & ok_s),
                                    "Risco (V1)": (XV, B.CASOS + B.SAZ, i_tr & ok_v34)}.items():
                Xte = X.loc[te, atr]
                grupos = sorted({grupo_de(c) for c in atr}, key=GRUPOS.index)
                base, gi = [], {g: [] for g in grupos}
                for s in SEMENTES:
                    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                max_features="sqrt", random_state=s,
                                                n_jobs=-1).fit(X.loc[tr, atr], ev[tr])
                    k = list(rf.classes_).index(1) if 1 in rf.classes_ else None
                    def sc(mod, Z, nb=1, k=k):
                        p = (mod.predict_proba(Z)[:, k] if k is not None
                             else np.zeros(len(Z))).reshape(nb, -1)
                        return [float(np.mean((q - o) ** 2)) for q in p]
                    r0 = sc(rf, Xte)[0]; base.append(r0)
                    rng = np.random.default_rng(20_000_000 + 10_000 * h + 100 * (Y - 2000) + s
                                                + 1_000_000 * MOD_CLF.index(m))
                    for g in grupos:
                        cols = [c for c in atr if grupo_de(c) == g]
                        gi[g].append(perm_score(rf, Xte, cols, sc, rng) - r0)
                C.append({"h": h, "ano": Y, "modelo": m, "Brier_base": float(np.mean(base))})
                for g in grupos:
                    G.append({"h": h, "ano": Y, "modelo": m, "grupo": g, "imp": float(np.mean(gi[g]))})

    G = pd.DataFrame(G); A = pd.DataFrame(A); C = pd.DataFrame(C)
    G.to_csv(SAIDA / "importancia_grupos.csv", index=False, float_format="%.5f")
    A.to_csv(SAIDA / "importancia_atributos.csv", index=False, float_format="%.5f")
    C.to_csv(SAIDA / "importancia_conferencia.csv", index=False, float_format="%.5f")
    relatorio(G, A, C, ref_esc, ref25, ref27, ref34)


def relatorio(G, A, C, ref_esc, ref25, ref27, ref34):
    L = ["IMPORTÂNCIA POR GRUPO — 7 dobras, teste não usado.", "", "CONFERÊNCIA"]
    ok = True
    for _, r in C.iterrows():
        j = str(r.ano)
        if r.modelo in ("Original", "V1"):
            nome = "Floresta atual" if r.modelo == "Original" else "V1"
            ref = float(ref_esc[(ref_esc.h == r.h) & (ref_esc.janela == j) & (ref_esc.modelo == nome)].RMSE.iloc[0]); tol = 0.011
        elif r.modelo == "Original com clima":
            ref = float(ref25[(ref25.h == r.h) & (ref25.janela == j)]["Floresta com clima"].iloc[0]); tol = 0.05
        elif r.modelo in ("V2", "V3"):
            ref = float(ref27[(ref27.h == r.h) & (ref27.janela == j)][r.modelo].iloc[0]); tol = 0.05
        else:
            nome = "Floresta (atual)" if r.modelo == "Risco (original)" else "Floresta (V1)"
            ref = float(ref34[(ref34.h == r.h) & (ref34.janela == j) & (ref34.modelo == nome)].brier.iloc[0]); tol = 0.0011
        v = r.RMSE_base if r.modelo in MOD_REG else r.Brier_base
        if abs(v - ref) > tol:
            ok = False
            L.append(f"  DIFERENTE: h={r.h} {j} {r.modelo}: {v:.4f} contra {ref:.4f}")
    md = {}
    for m in MOD_REG + MOD_CLF:
        g = C[C.modelo == m]
        v = g.RMSE_base if m in MOD_REG else g.Brier_base
        md[m] = v
    L.append("  -> " + ("OK (todas as dobras dentro da tolerância)" if ok else "FALHOU"))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou: execução interrompida.")

    for h in HORIZONTES:
        L += ["", f"h={h} — aumento do RMSE (%) ao embaralhar o grupo: mediana [mín; máx] nas 7 dobras;"
              " e quantas dobras o grupo foi o mais importante"]
        R = []
        for m in MOD_REG + MOD_CLF:
            g = G[(G.h == h) & (G.modelo == m)]
            piv = g.pivot(index="ano", columns="grupo", values="imp")
            top = piv.idxmax(axis=1).value_counts()
            cel, txt = [], []
            for gr in GRUPOS:
                if gr in piv:
                    q = piv[gr]
                    if m in MOD_REG:
                        txt.append(f"{gr} {q.median():+.1f}% [{q.min():+.1f}; {q.max():+.1f}] (1º em {top.get(gr, 0)})")
                        cel.append(f"{br(q.median())} \\scriptsize[{br(q.min())}; {br(q.max())}]")
                    else:
                        txt.append(f"{gr} {q.median():+.4f} [{q.min():+.4f}; {q.max():+.4f}] (1º em {top.get(gr, 0)})")
                        cel.append(f"{br(q.median(), 3)} \\scriptsize[{br(q.min(), 3)}; {br(q.max(), 3)}]")
                else:
                    cel.append("---")
            L.append(f"  {m:20s} " + " | ".join(txt))
            if m == MOD_CLF[0]:
                R.append(r"\midrule")
                R.append(r"\multicolumn{5}{@{}l}{\textit{Risco de limiar: aumento absoluto do escore de Brier}} \\")
            R.append(f"{m} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_imp_h{h}.tex").write_text("\n".join(R).replace("$", ""), encoding="utf-8")

    L += ["", "TRÊS ATRIBUTOS INDIVIDUAIS MAIS IMPORTANTES (mediana nas dobras, aumento do RMSE %)"]
    T = []
    for m in MOD_REG:
        cel = []
        for h in HORIZONTES:
            g = A[(A.h == h) & (A.modelo == m)].groupby("atributo").imp.median().sort_values(ascending=False)
            t3 = g.head(3)
            L.append(f"  h={h} {m:20s} " + ", ".join(f"{a} ({v:+.1f}%)" for a, v in t3.items()))
            cel.append(", ".join(f"\\texttt{{{a.replace('_', chr(92) + '_')}}} ({br(v)})" for a, v in t3.items()))
        T.append(f"{m} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_imp_top3.tex").write_text("\n".join(T), encoding="utf-8")

    figura(G)
    txt = "\n".join(L)
    (SAIDA / "resumo-importancia.txt").write_text(txt, encoding="utf-8")
    print(txt)


def figura(G):
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    cores = {"Casos recentes": "#2a78d6", "Casos antigos": "#9ec5f0",
             "Sazonalidade": "#eb6834", "Clima": "#1baf7a"}
    fig, eixos = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, h in zip(eixos, HORIZONTES):
        for i, m in enumerate(MOD_REG):
            g = G[(G.h == h) & (G.modelo == m)]
            grs = [gr for gr in GRUPOS if gr in set(g.grupo)]
            for j, gr in enumerate(grs):
                q = g[g.grupo == gr].imp
                x = i + (j - (len(grs) - 1) / 2) * 0.18
                ax.vlines(x, q.min(), q.max(), color=cores[gr], lw=1)
                ax.plot(x, q.median(), "o", ms=4, color=cores[gr],
                        label=gr if (i == 1 and h == 1) else None)
        ax.set_xticks(range(len(MOD_REG)))
        ax.set_xticklabels(["Original", "Orig. c/ clima", "V1", "V2", "V3"], rotation=20)
        ax.axhline(0, color="#52514e", lw=0.5)
        ax.set_title(f"h = {h}", fontsize=9, loc="left")
        ax.grid(axis="y", color="#d9d8d4", lw=0.5)
    eixos[0].set_ylabel("aumento do RMSE ao embaralhar (%)")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.savefig(SAIDA / "importancia-grupos.pdf", format="pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "importancia_grupos.csv"),
                  pd.read_csv(SAIDA / "importancia_atributos.csv"),
                  pd.read_csv(SAIDA / "importancia_conferencia.csv"),
                  *(lambda e: (e[e.escala == "log"], pd.read_csv(SAIDA / "tabela_rmse_dobras.csv"),
                               pd.read_csv(SAIDA / "tabela_clima_biologico.csv"),
                               pd.read_csv(SAIDA / "tabela_risco.csv")))(pd.read_csv(SAIDA / "tabela_escalas.csv")))
    else:
        main()
