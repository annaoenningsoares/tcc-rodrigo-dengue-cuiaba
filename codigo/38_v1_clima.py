# -*- coding: utf-8 -*-
"""
38_v1_clima.py — V1 com clima (desenho 2×2: 8 ou 4 defasagens × com ou sem clima).

Segue `protocolo-v1-clima.md`, registrado em 23/10/2026 antes desta execução.

  * V1 com clima = casos_lag1–4 + sin52, cos52 + as 6 defasagens climáticas da
    floresta atual com clima (tempmed 0 e 4, umidmed 2 e 5, chuva_4s 8 e 10),
    clima interpolado como no script 25;
  * linhas de treino = as da floresta atual com clima; semanas avaliadas = as
    dos scripts 25, 27 e 33;
  * a floresta atual com clima é reajustada aqui (conferência contra o script 25);
  * importância por grupo de V1 com clima pelo método do script 37;
  * o teste (2024+) NÃO é usado.

Sementes 42–46. Saídas: tabela_v1_clima.csv, importancia_v1_clima.csv,
tab_v1c_*.tex, resumo-v1-clima.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
S37 = import_module("37_importancia_grupos")     # grupo_de, perm_score, REPETICOES

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
V1C = [f"casos_lag{k}" for k in range(1, 5)] + ["sin52", "cos52"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")          # como no script 25
    ref25 = pd.read_csv(SAIDA / "tabela_rmse_dobras.csv")
    esc = pd.read_csv(SAIDA / "tabela_escalas.csv"); esc = esc[esc.escala == "log"]

    reg, imp = [], []
    for h in HORIZONTES:
        Xs, y = F.montar_atributos(b, h, False)
        Xc, _ = F.montar_atributos(b, h, True)
        clima = [c for c in Xc.columns if c not in Xs.columns]
        atr_v1c = V1C + clima
        obs = b["casos_est"].shift(-h)
        sazonal = b["casos_est"].shift(52 - h)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        for rot, a0, a1 in JANELAS:
            i_tr = b["ano"] < a0
            i_te = (b["ano"] >= a0) & (b["ano"] <= a1)
            tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
            clim_alvo = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean())).shift(-h)
            te = i_te & ok_s & ok_c & obs.notna() & sazonal.notna() & clim_alvo.notna()  # script 25
            yo = obs[te].to_numpy()
            linha = {"h": h, "janela": rot, "n": int(te.sum())}
            for nome, atr in (("Atual com clima", list(Xc.columns)), ("V1 com clima", atr_v1c)):
                rs = []
                for s in SEMENTES:
                    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                               max_features="sqrt", random_state=s,
                                               n_jobs=-1).fit(Xc.loc[i_tr & ok_c, atr], y[i_tr & ok_c])
                    Xte = Xc.loc[te, atr]
                    p = np.clip(np.expm1(rf.predict(Xte)), 0, None)
                    r0 = rmse(yo, p); rs.append(r0)
                    if nome == "V1 com clima" and rot != "2022–2023":
                        def sc(mod, Z, k=1):
                            q = np.clip(np.expm1(mod.predict(Z)), 0, None).reshape(k, -1)
                            return [rmse(yo, v) for v in q]
                        rng = np.random.default_rng(30_000_000 + 10_000 * h + 100 * (a0 - 2000) + s)
                        for g in ("Casos recentes", "Sazonalidade", "Clima"):
                            cols = [c for c in atr if S37.grupo_de(c) == g]
                            imp.append({"h": h, "ano": a0, "semente": s, "grupo": g,
                                        "imp": (S37.perm_score(rf, Xte, cols, sc, rng) / r0 - 1) * 100})
                        for c in atr:
                            imp.append({"h": h, "ano": a0, "semente": s, "grupo": "atr:" + c,
                                        "imp": (S37.perm_score(rf, Xte, [c], sc, rng) / r0 - 1) * 100})
                linha[nome] = float(np.mean(rs))
            r25 = ref25[(ref25.h == h) & (ref25.janela == rot)].iloc[0]
            linha["Atual com clima (tab25)"] = float(r25["Floresta com clima"])
            linha["Persistência"] = float(r25["Persistência"])
            for k in ("Floresta atual", "V1"):
                linha["Atual" if k == "Floresta atual" else "V1"] = float(
                    esc[(esc.h == h) & (esc.janela == rot) & (esc.modelo == k)].RMSE.iloc[0])
            reg.append(linha)
            print(f"h={h} {rot:>9s}  atual {linha['Atual']:6.2f}  atual+clima {linha['Atual com clima']:6.2f} "
                  f"(tab {linha['Atual com clima (tab25)']:6.2f})  V1 {linha['V1']:6.2f}  "
                  f"V1+clima {linha['V1 com clima']:6.2f}  persist {linha['Persistência']:6.2f}", flush=True)

    T = pd.DataFrame(reg); I = pd.DataFrame(imp)
    T.to_csv(SAIDA / "tabela_v1_clima.csv", index=False, float_format="%.4f")
    I.to_csv(SAIDA / "importancia_v1_clima.csv", index=False, float_format="%.5f")
    relatorio(T, I)


def comparar(D, a, b_, L, rotulo):
    cel = []
    for h in HORIZONTES:
        g = D[D.h == h]
        d = np.log(g[a] / g[b_])
        v = int((d < 0).sum())
        gan = float(((1 - g[a] / g[b_]) * 100).median())
        p = wilcoxon(d).pvalue
        L.append(f"  h={h} {rotulo}: vence {v}/7, ganho mediano {gan:+.1f}%, Wilcoxon p={p:.3f}")
        cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(p, 3)]
    return cel


def relatorio(T, I):
    L = ["V1 COM CLIMA (desenho 2×2) — 7 dobras. Teste não usado.", ""]
    dif = (T["Atual com clima"] - T["Atual com clima (tab25)"]).abs().max()
    ok = dif <= 0.05
    L.append(f"Conferência: atual com clima reajustada × script 25, maior diferença {dif:.3f} -> "
             + ("OK" if ok else "FALHOU"))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou.")
    D = T[T.janela != "2022–2023"]
    L += ["", "COMPARAÇÕES (7 dobras)"]
    R = []
    for a, b_, rot in (("V1 com clima", "V1", "V1 com clima × V1 (efeito do clima, 4 defasagens)"),
                       ("Atual com clima", "Atual", "atual com clima × atual (efeito do clima, 8 defasagens)"),
                       ("V1 com clima", "Atual com clima", "V1 com clima × atual com clima (4 vs 8 defasagens, com clima)"),
                       ("V1", "Atual", "V1 × atual (4 vs 8 defasagens, sem clima)"),
                       ("V1 com clima", "Persistência", "V1 com clima × persistência"),
                       ("V1 com clima", "Atual", "V1 com clima × atual")):
        R.append(f"{rot.split(' (')[0]} & " + " & ".join(comparar(D, a, b_, L, rot)) + r" \\")
    (SAIDA / "tab_v1c_comp.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "QUADRO 2×2 — RMSE mediano nas 7 dobras (h=1 / h=4)"]
    Q = []
    for lin, (sem, com) in (("8 defasagens", ("Atual", "Atual com clima")),
                            ("4 defasagens", ("V1", "V1 com clima"))):
        vals = [D[D.h == h][c].median() for c in (sem, com) for h in HORIZONTES]
        L.append(f"  {lin}: sem clima {vals[0]:.2f} / {vals[1]:.2f}   com clima {vals[2]:.2f} / {vals[3]:.2f}")
        Q.append(f"{lin} & {br(vals[0])} & {br(vals[1])} & {br(vals[2])} & {br(vals[3])} \\\\")
    (SAIDA / "tab_v1c_2x2.tex").write_text("\n".join(Q), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for _, r in T[T.h == h].iterrows():
            if r.janela == "2022–2023":
                R.append(r"\midrule")
            v = [r["Persistência"], r["Atual"], r["Atual com clima"], r["V1"], r["V1 com clima"]]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{r.janela.replace('–', '--')} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_v1c_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "IMPORTÂNCIA POR GRUPO DE V1 COM CLIMA (aumento do RMSE %, mediana [mín; máx] nas 7 dobras)"]
    M = I.groupby(["h", "ano", "grupo"]).imp.mean().reset_index()
    Rimp = []
    for h in HORIZONTES:
        g = M[(M.h == h) & ~M.grupo.str.startswith("atr:")]
        piv = g.pivot(index="ano", columns="grupo", values="imp")
        top = piv.idxmax(axis=1).value_counts()
        txt, cel = [], []
        for gr in ("Casos recentes", "Sazonalidade", "Clima"):
            q = piv[gr]
            txt.append(f"{gr} {q.median():+.1f}% [{q.min():+.1f}; {q.max():+.1f}] (1º em {top.get(gr, 0)})")
            cel.append(f"{br(q.median(), 1)} \\scriptsize[{br(q.min(), 1)}; {br(q.max(), 1)}]")
        a = M[(M.h == h) & M.grupo.str.startswith("atr:")].groupby("grupo").imp.median().sort_values(ascending=False)
        L.append(f"  h={h}: " + " | ".join(txt))
        L.append("        três atributos: " + ", ".join(f"{k[4:]} ({v:+.1f}%)" for k, v in a.head(3).items()))
        Rimp.append(f"V1 com clima & " + cel[0] + " & --- & " + cel[1] + " & " + cel[2] + r" \\")
    (SAIDA / "tab_v1c_imp.tex").write_text("\n".join(Rimp), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-v1-clima.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
