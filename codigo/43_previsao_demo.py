# -*- coding: utf-8 -*-
"""
43_previsao_demo.py — DEMONSTRAÇÃO de uso operacional (não é avaliação).

Com a base atual (até a SE 34/2026), treina os modelos escolhidos com todos os
dados e prevê as quatro semanas seguintes à última semana disponível:

  * V1 (floresta, 500 árvores, min_samples_leaf=2, max_features='sqrt',
    sementes 42–46; média das sementes), uma floresta por horizonte h = 1..4;
  * persistência; V1 + persistência (0,5 · V1 + 0,5 · y_t);
  * floresta de classificação com os atributos de V1: probabilidade de a semana
    t+h passar de L = 46 casos/semana (P75 de 2014–2023, o mesmo limiar do teste).

Decisões (fixadas antes de rodar):
  * origem = última semana da base (SE 202634), com casos_est do InfoDengue
    (que já corrige o atraso de notificação); as últimas semanas são incertas;
  * treino: só linhas cujo ALVO está até a SE 202630 (as 4 últimas semanas,
    ainda incompletas, não são usadas como alvo);
  * intervalo de 80%: quantis 10% e 90% dos erros, em escala log, de previsões
    feitas por origem móvel anual (cada ano de 2017 a 2025 previsto por modelo
    treinado só nos anos anteriores), por horizonte e por modelo.

Saídas (pasta demo/): previsao_demo.csv, tab_previsao.tex, fig-previsao-demo.pdf,
resumo-previsao-demo.txt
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
B = import_module("27_floresta_clima_biologico")

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--entrada", default="/mnt/user-data/outputs/base_completa.csv")
_ap.add_argument("--saida", default="demo")
_ARGS = _ap.parse_args()
ENTRADA = Path(_ARGS.entrada)
SAIDA = Path(__file__).resolve().parent / _ARGS.saida
SAIDA.mkdir(exist_ok=True)
SEMENTES = [42, 43, 44, 45, 46]
HS = (1, 2, 3, 4)
L_LIMIAR = 46.0
# última semana estável = a 5ª de trás para frente (as 4 últimas são incompletas);
# calculada em main() a partir da base usada (era 202630 na base de 2/9)
V1 = B.CASOS + B.SAZ


def floresta_reg(X, y, tr, Xp):
    ps = []
    for s in SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                   random_state=s, n_jobs=-1).fit(X[tr], y[tr])
        ps.append(np.clip(np.expm1(rf.predict(Xp)), 0, None))
    return np.mean(ps, axis=0)


def floresta_clf(X, ev, tr, Xp):
    ps = []
    for s in SEMENTES:
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                    random_state=s, n_jobs=-1).fit(X[tr], ev[tr])
        ps.append(rf.predict_proba(Xp)[:, list(rf.classes_).index(1)])
    return np.mean(ps, axis=0)


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE").reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b, ano_fim=int(b["ano"].max()))
    X = XV[V1]
    idx = pd.Series(b.index, index=b.index)
    t0 = len(b) - 1                                  # origem: última semana da base
    se0 = int(b.loc[t0, "SE"])
    i_est = t0 - 4
    ULTIMA_ESTAVEL = int(b.loc[i_est, "SE"])
    L = [f"DEMONSTRAÇÃO — origem SE {se0} ({b.loc[t0, 'data_iniSE'].date()}), "
         f"casos_est na origem = {b.loc[t0, 'casos_est']:.0f}",
         "Últimas 6 semanas (casos_est): " + ", ".join(
             f"SE {int(b.loc[k, 'SE'])}: {b.loc[k, 'casos_est']:.0f}" for k in range(t0 - 5, t0 + 1)),
         f"Treino: alvos até a SE {ULTIMA_ESTAVEL}. Limiar L = {L_LIMIAR:.0f} casos/semana.", ""]
    assert X.loc[[t0]].notna().all().all()

    linhas = []
    for h in HS:
        y = b["log_casos"].shift(-h)
        ok = (idx >= 7) & y.notna() & X.notna().all(axis=1) & (idx + h <= i_est)
        # ---- erros históricos por origem móvel anual (para o intervalo) -------
        erros = {"V1": [], "V1 + persistência": [], "Persistência": []}
        for Y in range(2017, 2026):
            tr = ok & (b["ano"] < Y)
            te = ok & (b["ano"] == Y)
            pv = floresta_reg(X, y, tr, X[te])
            yt = b.loc[te, "casos_est"].to_numpy()
            yo = b["casos_est"].shift(-h)[te].to_numpy()
            for m, p in (("V1", pv), ("V1 + persistência", 0.5 * pv + 0.5 * yt), ("Persistência", yt)):
                erros[m] += list(np.log1p(yo) - np.log1p(p))
        q = {m: np.quantile(e, [0.10, 0.90]) for m, e in erros.items()}
        # ---- modelo final: todos os dados ------------------------------------
        pv = float(floresta_reg(X, y, ok, X.loc[[t0]])[0])
        yt = float(b.loc[t0, "casos_est"])
        ev = (b["casos_est"].shift(-h) > L_LIMIAR).astype(float)
        pr = float(floresta_clf(X, ev, ok, X.loc[[t0]])[0])
        se_alvo = int(b.loc[t0, "SE"]) + h            # sem virada de ano nas bases usadas (SE <= 48)
        for m, p in (("Persistência", yt), ("V1", pv), ("V1 + persistência", 0.5 * pv + 0.5 * yt)):
            lo, hi = np.expm1(np.log1p(p) + q[m][0]), np.expm1(np.log1p(p) + q[m][1])
            linhas.append({"h": h, "SE_alvo": se_alvo, "modelo": m, "previsao": p,
                           "inf80": max(lo, 0), "sup80": hi, "prob_limiar": pr if m == "V1" else np.nan,
                           "n_erros": len(erros[m])})
        L.append(f"h={h} (SE {se_alvo}): V1 {pv:5.1f}  persistência {yt:5.1f}  V1+persist {0.5*pv+0.5*yt:5.1f}"
                 f"  | P(> {L_LIMIAR:.0f}) = {pr:.2f}")
    P = pd.DataFrame(linhas)
    P.to_csv(SAIDA / "previsao_demo.csv", index=False, float_format="%.3f")

    L += ["", "PREVISÃO COM INTERVALO DE 80% (erros de origem móvel anual 2017–2025)"]
    R = []
    for h in HS:
        g = P[P.h == h].set_index("modelo")
        cel = []
        for m in ("V1 + persistência", "V1"):
            r = g.loc[m]
            cel.append(f"{r.previsao:.0f} ({r.inf80:.0f}--{r.sup80:.0f})")
            L.append(f"  h={h} {m:18s} {r.previsao:5.1f}  [{r.inf80:5.1f}; {r.sup80:5.1f}]")
        pr = g.loc["V1", "prob_limiar"]
        R.append(f"SE {int(g.SE_alvo.iloc[0]) % 100}/2026 & {h} & " + " & ".join(cel)
                 + f" & {pr:.2f}".replace(".", "{,}") + r" \\")
    (SAIDA / "tab_previsao.tex").write_text("\n".join(R), encoding="utf-8")

    # ---- figura ------------------------------------------------------------
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    k0 = t0 - 40
    ax.plot(range(k0, t0 + 1), b.loc[k0:t0, "casos_est"], color="#1a1a19", lw=1.1, label="casos estimados (InfoDengue)")
    ax.axvspan(i_est + 0.5, t0 + 0.5, color="#d9d8d4", alpha=0.6, lw=0, label="últimas semanas (ainda incompletas)")
    g = P[P.modelo == "V1 + persistência"]
    xs = [t0 + h for h in HS]
    ax.fill_between(xs, g.inf80, g.sup80, color="#2a78d6", alpha=0.2, lw=0, label="intervalo de 80%")
    ax.plot([t0] + xs, [b.loc[t0, "casos_est"]] + list(g.previsao), "o-", color="#2a78d6", ms=3.5,
            lw=1.2, label="V1 + persistência")
    ax.axhline(L_LIMIAR, color="#eb6834", lw=0.8, ls="--", label=f"limiar ({L_LIMIAR:.0f} casos/semana)")
    tk = list(range(k0, t0 + 5, 5))
    ax.set_xticks(tk)
    ax.set_xticklabels([f"{(int(b.loc[k, 'SE']) if k <= t0 else int(b.loc[t0, 'SE']) + k - t0) % 100}"
                        for k in tk])
    ax.set_xlabel(f"semana epidemiológica (SE {int(b.loc[k0, 'SE']) % 100}/{int(b.loc[k0, 'SE']) // 100} "
                  f"a SE {(int(b.loc[t0, 'SE']) + 4) % 100}/{int(b.loc[t0, 'SE']) // 100})")
    ax.set_ylabel("casos por semana")
    ax.grid(axis="y", color="#d9d8d4", lw=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.savefig(SAIDA / "fig-previsao-demo.pdf", format="pdf", bbox_inches="tight", pad_inches=0.02)

    txt = "\n".join(L)
    (SAIDA / "resumo-previsao-demo.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
