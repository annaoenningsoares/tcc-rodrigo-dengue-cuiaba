# -*- coding: utf-8 -*-
"""
41_sazonalidade_clima.py — segundo desenho 2×2: com/sem seno-cosseno × com/sem clima.

Segue `protocolo-sazonalidade-clima.md`, registrado em 24/10/2026 antes desta execução.

  * quatro florestas, todas com casos_lag1–4: Casos; Casos + clima; V1 (+ sin52, cos52);
    V1 com clima (+ sin52, cos52 + 6 defasagens climáticas);
  * todas reajustadas aqui, nas linhas de treino da floresta atual com clima
    (como no script 38) e nas semanas avaliadas dos scripts 25/27/33/38;
  * importância por grupo das duas novas, pelo método do script 37;
  * o teste (2024+) NÃO é usado. Sementes 42–46.

Saídas: tabela_saz_clima.csv, importancia_saz_clima.csv, tab_sc_*.tex,
resumo-sazonalidade-clima.txt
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
S37 = import_module("37_importancia_grupos")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
CASOS = [f"casos_lag{k}" for k in range(1, 5)]
SAZ = ["sin52", "cos52"]
MODELOS = ["Casos", "Casos + clima", "V1", "V1 com clima"]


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
    b[cc] = b[cc].interpolate(limit_direction="both")
    reg, imp = [], []
    for h in HORIZONTES:
        Xs, y = F.montar_atributos(b, h, False)
        Xc, _ = F.montar_atributos(b, h, True)
        CLIMA = [c for c in Xc.columns if c not in Xs.columns]
        atrs = {"Casos": CASOS, "Casos + clima": CASOS + CLIMA,
                "V1": CASOS + SAZ, "V1 com clima": CASOS + SAZ + CLIMA}
        obs = b["casos_est"].shift(-h)
        sazonal = b["casos_est"].shift(52 - h)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()
        for rot, a0, a1 in JANELAS:
            i_tr = b["ano"] < a0
            i_te = (b["ano"] >= a0) & (b["ano"] <= a1)
            tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
            clim_alvo = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean())).shift(-h)
            te = i_te & ok_s & ok_c & obs.notna() & sazonal.notna() & clim_alvo.notna()
            tr = i_tr & ok_c
            yo = obs[te].to_numpy()
            linha = {"h": h, "janela": rot, "n": int(te.sum())}
            for m, atr in atrs.items():
                rs = []
                for s in SEMENTES:
                    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                               random_state=s, n_jobs=-1).fit(Xc.loc[tr, atr], y[tr])
                    Xte = Xc.loc[te, atr]
                    r0 = rmse(yo, np.clip(np.expm1(rf.predict(Xte)), 0, None)); rs.append(r0)
                    if m in ("Casos", "Casos + clima") and rot != "2022–2023":
                        def sc(mod, Z, k=1):
                            q = np.clip(np.expm1(mod.predict(Z)), 0, None).reshape(k, -1)
                            return [rmse(yo, v) for v in q]
                        rng = np.random.default_rng(40_000_000 + 10_000 * h + 100 * (a0 - 2000) + s
                                                    + 1_000_000 * MODELOS.index(m))
                        grupos = sorted({S37.grupo_de(c) for c in atr},
                                        key=["Casos recentes", "Sazonalidade", "Clima"].index)
                        for g in grupos:
                            cols = [c for c in atr if S37.grupo_de(c) == g]
                            imp.append({"h": h, "ano": a0, "modelo": m, "semente": s, "grupo": g,
                                        "imp": (S37.perm_score(rf, Xte, cols, sc, rng) / r0 - 1) * 100})
                linha[m] = float(np.mean(rs))
            reg.append(linha)
            print(f"h={h} {rot:>9s} " + "  ".join(f"{m} {linha[m]:6.2f}" for m in MODELOS), flush=True)
    T = pd.DataFrame(reg); I = pd.DataFrame(imp)
    T.to_csv(SAIDA / "tabela_saz_clima.csv", index=False, float_format="%.4f")
    I.to_csv(SAIDA / "importancia_saz_clima.csv", index=False, float_format="%.5f")
    relatorio(T, I)


def relatorio(T, I):
    L = ["SAZONALIDADE × CLIMA (2×2) — 7 dobras. Teste não usado.", ""]
    v1c = pd.read_csv(SAIDA / "tabela_v1_clima.csv")
    esc = pd.read_csv(SAIDA / "tabela_escalas.csv"); esc = esc[(esc.escala == "log") & (esc.modelo == "V1")]
    d1 = max(abs(r["V1 com clima"] - float(v1c[(v1c.h == r.h) & (v1c.janela == r.janela)]["V1 com clima"].iloc[0]))
             for _, r in T.iterrows())
    d2 = max(abs(r["V1"] - float(esc[(esc.h == r.h) & (esc.janela == r.janela)].RMSE.iloc[0]))
             for _, r in T.iterrows())
    ok = d1 <= 0.011
    L.append(f"Conferência: V1 com clima × script 38, maior diferença {d1:.3f} -> " + ("OK" if ok else "FALHOU"))
    L.append(f"(informativo) V1 nestas linhas × tabela_escalas: maior diferença {d2:.3f}"
             + ("  [acima de 0,10: relatar]" if d2 > 0.10 else ""))
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou.")

    D = T[T.janela != "2022–2023"]
    L += ["", "COMPARAÇÕES (7 dobras)"]
    R = []
    for a, b_, rot in (("Casos + clima", "Casos", "Clima, sem seno/cosseno"),
                       ("V1 com clima", "V1", "Clima, com seno/cosseno"),
                       ("V1", "Casos", "Seno/cosseno, sem clima"),
                       ("V1 com clima", "Casos + clima", "Seno/cosseno, com clima")):
        cel = []
        for h in HORIZONTES:
            g = D[D.h == h]
            d = np.log(g[a] / g[b_])
            v = int((d < 0).sum()); gan = float(((1 - g[a] / g[b_]) * 100).median()); p = wilcoxon(d).pvalue
            L.append(f"  h={h} {rot:28s} ({a} × {b_}): vence {v}/7, ganho mediano {gan:+.1f}%, p={p:.3f}")
            cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(p, 3)]
        R.append(f"{rot} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_sc_comp.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "QUADRO 2×2 — RMSE mediano nas 7 dobras (h=1 / h=4)"]
    Q = []
    for lin, (sem, com) in (("com seno/cosseno", ("V1", "V1 com clima")),
                            ("sem seno/cosseno", ("Casos", "Casos + clima"))):
        v = [D[D.h == h][c].median() for c in (sem, com) for h in HORIZONTES]
        L.append(f"  {lin}: sem clima {v[0]:.2f} / {v[1]:.2f}   com clima {v[2]:.2f} / {v[3]:.2f}")
        Q.append(f"{lin} & {br(v[0])} & {br(v[1])} & {br(v[2])} & {br(v[3])} \\\\")
    (SAIDA / "tab_sc_2x2.tex").write_text("\n".join(Q), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for _, r in T[T.h == h].iterrows():
            if r.janela == "2022–2023":
                R.append(r"\midrule")
            v = [r[m] for m in MODELOS]
            R.append(f"{r.janela.replace('–', '--')} & " + " & ".join(
                (r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v) + r" \\")
        (SAIDA / f"tab_sc_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "IMPORTÂNCIA POR GRUPO (aumento do RMSE %, mediana [mín; máx] nas 7 dobras; 1º = dobras em que o grupo foi o mais importante)"]
    M = I.groupby(["h", "ano", "modelo", "grupo"]).imp.mean().reset_index()
    Ri = []
    for m in ("Casos", "Casos + clima"):
        cel = []
        for h in HORIZONTES:
            piv = M[(M.h == h) & (M.modelo == m)].pivot(index="ano", columns="grupo", values="imp")
            top = piv.idxmax(axis=1).value_counts()
            txt = []
            for g in ("Casos recentes", "Clima"):
                if g in piv:
                    q = piv[g]
                    txt.append(f"{g} {q.median():+.1f}% [{q.min():+.1f}; {q.max():+.1f}] (1º em {top.get(g, 0)})")
                    cel.append(f"{br(q.median(), 1)} \\scriptsize[{br(q.min(), 1)}; {br(q.max(), 1)}]")
                else:
                    cel.append("---")
            L.append(f"  h={h} {m:14s} " + " | ".join(txt))
        Ri.append(f"{m} & " + " & ".join([cel[0], cel[2], cel[1], cel[3]]) + r" \\")
    (SAIDA / "tab_sc_imp.tex").write_text("\n".join(Ri), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-sazonalidade-clima.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
