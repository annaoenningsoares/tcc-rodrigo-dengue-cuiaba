# -*- coding: utf-8 -*-
"""
28_exemplo_modelos.py — números do documento "Como funcionam os modelos".

O QUE FAZ
  1. Monta, para a mesma semana de origem (SE 10 de 2023), os atributos de
     cada modelo: persistência, sazonal-ingênuo, climatologia, floresta
     atual, atual com clima, âncora, V1, V2 e V3.
  2. Treina as seis florestas na janela de validação (treino 2014–2021) e
     mostra a previsão de cada uma para essa semana, em h = 1 e h = 4.
  3. Confere o RMSE na validação contra os valores já reportados (scripts
     25 e 27) — se a versão do scikit-learn mudasse os números, apareceria
     aqui.
  4. Ajusta uma árvore de decisão PEQUENA (profundidade 2), só para ilustrar
     no documento como uma árvore faz perguntas sim/não.
  5. Calcula o "teto" de cada floresta: o maior valor que ela consegue
     prever com o treino de 2014–2021.

Nada aqui é modelo novo: são as mesmas definições dos scripts 05, 19, 25 e
27. O teste (2024+) não é avaliado. Semente fixa (42 a 46).

Saídas (pasta ./exemplo): fragmentos .tex com as tabelas de atributos, a
árvore em TikZ e exemplo.txt com todos os números citados.
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, "/home/claude")
F = import_module("05_floresta")                  # floresta atual e com clima
B = import_module("27_floresta_clima_biologico")  # V1, V2, V3

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path("exemplo")
SE_ORIGEM = 202310
FIM_TREINO = 2021
SEMENTES = [42, 43, 44, 45, 46]

# ---- definições em português, usadas nas tabelas do documento -------------
DEF = {
    "casos_lag1": r"casos na semana $t$ (a mais recente)",
    "casos_lag2": r"casos em $t-1$", "casos_lag3": r"casos em $t-2$",
    "casos_lag4": r"casos em $t-3$", "casos_lag5": r"casos em $t-4$",
    "casos_lag6": r"casos em $t-5$", "casos_lag7": r"casos em $t-6$",
    "casos_lag8": r"casos em $t-7$",
    "sin52": r"seno da semana do ano", "cos52": r"cosseno da semana do ano",
    "tempmed_lag0": r"temperatura média em $t$ ($^\circ$C)",
    "tempmed_lag4": r"temperatura média em $t-4$ ($^\circ$C)",
    "umidmed_lag2": r"umidade média em $t-2$ (\%)",
    "umidmed_lag5": r"umidade média em $t-5$ (\%)",
    "chuva_4s_lag8": r"chuva acumulada de $t-11$ a $t-8$ (mm)",
    "chuva_4s_lag10": r"chuva acumulada de $t-13$ a $t-10$ (mm)",
    "chuva_4s_lag4": r"chuva acumulada de $t-7$ a $t-4$ (mm)",
    "chuva_8s": r"chuva acumulada de $t-7$ a $t$ (mm)",
    "sem_chuvosas_8s": r"semanas com chuva $\ge 10$ mm, de $t-7$ a $t$",
    "sem_desde_inicio_chuvas": r"semanas desde o início da estação chuvosa",
    "tempmed_4s": r"média da temperatura média, $t-3$ a $t$ ($^\circ$C)",
    "umidmed_lag4": r"umidade média em $t-4$ (\%)",
    "tempmin_4s": r"média da temperatura mínima, $t-3$ a $t$ ($^\circ$C)",
    "umidmed_4s": r"média da umidade média, $t-3$ a $t$ (\%)",
    "umidmin_4s": r"média da umidade mínima, $t-3$ a $t$ (\%)",
}


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def floresta(Xtr, ytr, Xte):
    """Média das previsões (escala log) das 5 sementes."""
    ps = []
    for s in SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                   max_features="sqrt", random_state=s, n_jobs=-1)
        rf.fit(Xtr, ytr)
        ps.append(rf.predict(Xte))
    return np.array(ps)                       # sementes x linhas


def linhas_tabela(X, t, atributos, anomalia=None):
    """Linhas LaTeX: atributo, definição, valor na semana de origem."""
    L = []
    for a in atributos:
        v = float(X.loc[t, a])
        if a.startswith("casos_lag"):
            txt = f"{br(v)} ({np.expm1(v):.0f} casos)"
        elif a in ("sin52", "cos52"):
            txt = br(v, 3)
        elif a in ("sem_chuvosas_8s", "sem_desde_inicio_chuvas"):
            txt = f"{v:.0f}" if anomalia is None else br(v, 1)
        else:
            txt = br(v, 1)
        L.append(rf"\texttt{{{a.replace('_', r'\_')}}} & {DEF[a]} & {txt} \\")
    return "\n".join(L)


def main():
    SAIDA.mkdir(exist_ok=True)
    out = []

    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b5 = b.copy()
    b5[cc] = b5[cc].interpolate(limit_direction="both")      # como na fase 5

    XV, *_ = B.construir_atributos(b)                          # V1/V2
    t = int(b.index[b["SE"] == SE_ORIGEM][0])
    i_tr = b["ano"] <= FIM_TREINO
    i_va = (b["ano"] > FIM_TREINO) & (b["ano"] <= 2023)

    # climatologia (média de log(1+y) por semana do ano, anos de treino)
    tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
    clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))

    # anomalias de V3 (anos de treino)
    XA = XV.copy()
    for c in B.CLIMA:
        tc = XV.loc[i_tr].groupby(b["semana"])[c].mean()
        XA[c] = XV[c] - b["semana"].map(tc).fillna(tc.loc[52])

    ref = pd.read_csv("/mnt/user-data/outputs/tabela_clima_biologico.csv")
    out.append(f"Semana de origem t: SE {SE_ORIGEM} (índice {t}), "
               f"casos em t = {b.loc[t, 'casos_est']:.0f}")

    for h in (1, 4):
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b5, h, False)
        Xc, _ = F.montar_atributos(b5, h, True)
        clim_alvo = clim.shift(-h)
        idx = pd.Series(b.index, index=b.index)
        te = i_va & (idx >= max(7, 10, 52 - h)) & obs.notna()
        yv = obs[te].to_numpy()
        se_alvo = int(b.loc[t + h, "SE"])
        out += ["", "=" * 60, f"h = {h}: alvo = SE {se_alvo}, observado = "
                f"{obs[t]:.0f} casos", "=" * 60]

        # referências
        prev = {"Persistência": float(b.loc[t, "casos_est"]),
                "Sazonal-ingênuo": float(b.loc[t + h - 52, "casos_est"]),
                "Climatologia": float(np.expm1(clim_alvo[t]))}
        out.append(f"  sazonal-ingênuo lê a SE {int(b.loc[t + h - 52, 'SE'])}")
        out.append(f"  climatologia: média de log(1+y) na semana "
                   f"{int(b.loc[t + h, 'semana'])} = {clim_alvo[t]:.3f}")

        confs = [
            ("Floresta atual", Xs, y, None, Xs.columns.tolist()),
            ("Floresta atual com clima", Xc, y, None, Xc.columns.tolist()),
            ("Floresta âncora", Xs, y - clim_alvo, clim_alvo, Xs.columns.tolist()),
            ("V1", XV, y, None, B.CASOS + B.SAZ),
            ("V2", XV, y, None, B.CASOS + B.SAZ + B.CLIMA),
            ("V3", XA, y, None, B.CASOS + B.SAZ + B.CLIMA),
        ]
        col_ref = {"Floresta atual": "Floresta sem clima",
                   "Floresta atual com clima": "Floresta com clima",
                   "Floresta âncora": "Floresta âncora",
                   "V1": "V1", "V2": "V2", "V3": "V3"}
        for nome, X, alvo, anc, atr in confs:
            ok = X[atr].notna().all(axis=1) & alvo.notna()
            if nome in ("V1", "V2", "V3"):           # mesmas linhas do script 27
                ok = ok & (idx >= 7) & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
            tr = i_tr & ok
            P = floresta(X.loc[tr, atr], alvo[tr],
                         pd.concat([X.loc[[t], atr], X.loc[te, atr]]))
            if anc is not None:
                P = P + np.r_[anc[t], anc[te].to_numpy()]
            P = np.clip(np.expm1(P), 0, None)
            prev[nome] = float(P[:, 0].mean())
            r_val = float(np.mean([rmse(yv, p[1:]) for p in P]))
            r_ref = float(ref[(ref.h == h) & (ref.janela == "2022–2023")]
                          [col_ref[nome]].iloc[0])
            teto = float(np.expm1(alvo[tr].max() + (clim.max() if anc is not None else 0)))
            out.append(f"  {nome:26s} RMSE validação {r_val:6.2f} "
                       f"(reportado {r_ref:6.2f})  teto {teto:6.0f}  "
                       f"n_treino {int(tr.sum())}")
            if anc is not None:
                out.append(f"     âncora: alvo de treino em anomalia vai de "
                           f"{alvo[tr].min():+.2f} a {alvo[tr].max():+.2f}; "
                           f"previsão da anomalia na semana = "
                           f"{np.log1p(prev[nome]) - anc[t]:+.3f}")

            if h == 1:   # tabelas de atributos (os valores não dependem de h)
                Xt = X.copy()
                (SAIDA / f"atrib_{nome.split()[-1].replace('â', 'a')}.tex"
                 ).write_text(linhas_tabela(Xt, t, atr,
                                            anomalia=(nome == "V3")),
                              encoding="utf-8")

        out.append("  PREVISÕES PARA A SEMANA-ALVO (casos):")
        for k, v in prev.items():
            out.append(f"     {k:26s} {v:7.1f}   erro {v - obs[t]:+7.1f}")
        L = [rf"{k} & {br(v, 1)} & {br(v - obs[t], 1)} \\" for k, v in prev.items()]
        (SAIDA / f"previsoes_h{h}.tex").write_text("\n".join(L), encoding="utf-8")

    # ---- árvore pequena, só para ilustrar ------------------------------------
    h = 1
    Xs, y = F.montar_atributos(b5, h, False)
    atr = ["casos_lag1", "sin52"]
    ok = Xs[atr].notna().all(axis=1) & y.notna() & i_tr
    arv = DecisionTreeRegressor(max_depth=2, random_state=42).fit(Xs.loc[ok, atr], y[ok])
    T = arv.tree_
    out += ["", "ÁRVORE ILUSTRATIVA (profundidade 2, h = 1, treino 2014–2021)"]
    for n in range(T.node_count):
        if T.children_left[n] == -1:
            out.append(f"  nó {n}: FOLHA  n={T.n_node_samples[n]}  "
                       f"média log={T.value[n][0][0]:.3f} -> "
                       f"{np.expm1(T.value[n][0][0]):.1f} casos")
        else:
            a = atr[T.feature[n]]
            thr = T.threshold[n]
            extra = (f" (= {np.expm1(thr):.1f} casos)" if a == "casos_lag1"
                     else f" (semanas ~ {np.degrees(np.arcsin(np.clip(thr, -1, 1))):.0f}°)")
            out.append(f"  nó {n}: {a} <= {thr:.3f}{extra}  n={T.n_node_samples[n]}  "
                       f"esq={T.children_left[n]} dir={T.children_right[n]}")
    folha = arv.apply(Xs.loc[[t], atr])[0]
    out.append(f"  a semana de origem cai na folha {folha}: previsão "
               f"{np.expm1(arv.predict(Xs.loc[[t], atr])[0]):.1f} casos")
    out.append(f"  sin52 na origem = {Xs.loc[t, 'sin52']:.3f}")
    # quais semanas do ano satisfazem cada limiar de sin52
    for n in range(T.node_count):
        if T.children_left[n] != -1 and atr[T.feature[n]] == "sin52":
            thr = T.threshold[n]
            sem = [s for s in range(1, 53) if np.sin(2 * np.pi * s / 52) <= thr]
            out.append(f"  sin52 <= {thr:.3f} vale nas semanas: "
                       f"{sem[0]}–… lista {sem}")

    txt = "\n".join(out)
    (SAIDA / "exemplo.txt").write_text(txt, encoding="utf-8")
    print(txt)
    tabelas_resultados()
    tabelas_ranking()


def tabelas_resultados():
    """Tabelas do documento com os RMSE já calculados (scripts 25 e 27)."""
    t = pd.read_csv("/mnt/user-data/outputs/tabela_clima_biologico.csv")
    R = ["Persistência", "Sazonal-ingênuo", "Climatologia"]
    M = R + ["Floresta sem clima", "Floresta com clima", "Floresta âncora",
             "V1", "V2", "V3"]
    L = []
    for h in (1, 4):
        g = t[(t.h == h) & (t.janela != "2022–2023")]
        for k, (_, r) in enumerate(g.iterrows()):
            v = [r[m] for m in M]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            L.append((rf"\multirow{{7}}{{*}}{{{h}}}" if k == 0 else "")
                     + f" & {r['janela']} & " + " & ".join(cel) + r" \\")
        L.append(r"\midrule" if h == 1 else "")
    (SAIDA / "tab_dobras_todos.tex").write_text("\n".join(L), encoding="utf-8")

    g0 = t[t.janela != "2022–2023"]
    w = t[t.janela == "2022–2023"].set_index("h")
    # negrito no menor RMSE de cada coluna da validação (entre os nove modelos)
    mn = {h: w.loc[h, M].min() for h in (1, 4)}

    def val(m, h):
        x = w.loc[h, m]
        return (r"\textbf{%s}" if x == mn[h] else "%s") % br(x)

    L = []
    for m in M[3:]:
        cel = []
        for h in (1, 4):
            g = g0[g0.h == h]
            cel += [f"{(g[m] < g['Persistência']).sum()} de 7",
                    f"{(g[m] < g[R].min(axis=1)).sum()} de 7"]
        cel += [val(m, 1), val(m, 4)]
        L.append(m.replace("Floresta sem clima", "Floresta atual")
                  .replace("Floresta com clima", "Floresta atual com clima")
                 + " & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_contagens.tex").write_text("\n".join(L), encoding="utf-8")
    L = [f"{m} & — & — & — & — & {val(m, 1)} & {val(m, 4)} \\\\" for m in R]
    (SAIDA / "tab_contagens_ref.tex").write_text("\n".join(L), encoding="utf-8")


def tabelas_ranking():
    """Posto médio, erro relativo à persistência e testes nas 7 dobras."""
    from scipy.stats import wilcoxon, binomtest
    t = pd.read_csv("/mnt/user-data/outputs/tabela_clima_biologico.csv")
    M = ["Persistência", "Sazonal-ingênuo", "Climatologia", "Floresta sem clima",
         "Floresta com clima", "Floresta âncora", "V1", "V2", "V3"]
    nome = {"Floresta sem clima": "Floresta atual",
            "Floresta com clima": "Floresta atual com clima"}
    g0 = t[t.janela != "2022–2023"]
    res = {}
    for h in (1, 4):
        g = g0[g0.h == h]
        res[h] = pd.DataFrame({
            "posto": g[M].rank(axis=1).mean(),
            # média geométrica de RMSE_modelo / RMSE_persistência nas 7 dobras
            "razao": np.exp(np.log(g[M].div(g["Persistência"], axis=0)).mean())})
    ordem = res[1]["posto"].sort_values().index
    L = []
    for m in ordem:
        cel = []
        for h in (1, 4):
            r = res[h].loc[m]
            bp = r.posto == res[h].posto.min()
            br_ = r.razao == res[h].razao.min()
            cel += [(r"\textbf{%s}" if bp else "%s") % br(r.posto, 1),
                    (r"\textbf{%s}" if br_ else "%s") % br(r.razao, 2)]
        L.append(nome.get(m, m) + " & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_ranking.tex").write_text("\n".join(L), encoding="utf-8")

    L, txt = [], []
    for base in ("Persistência", "Floresta sem clima"):
        for m in ("Floresta sem clima", "Floresta com clima", "Floresta âncora",
                  "V1", "V2", "V3"):
            if m == base:
                continue
            cel = []
            for h in (1, 4):
                g = g0[g0.h == h]
                d = np.log(g[m].to_numpy() / g[base].to_numpy())
                v = int((d < 0).sum())
                ps = binomtest(v, len(d)).pvalue
                pw = wilcoxon(d).pvalue
                cel += [f"{v} de 7", br(ps, 2), br(pw, 2)]
                txt.append(f"{m} vs {base} h={h}: {v}/7 sinal p={ps:.3f} wilcoxon p={pw:.3f}")
            L.append(f"{nome.get(m, m)} & {nome.get(base, base).lower()} & "
                     + " & ".join(cel) + r" \\")
        if base == "Persistência":
            L.append(r"\midrule")
    (SAIDA / "tab_testes.tex").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
