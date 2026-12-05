# -*- coding: utf-8 -*-
"""
32_calibracao_aninhada.py — calibração de hiperparâmetros por validação
                            aninhada: floresta aleatória e XGBoost (V1).

Segue `protocolo-calibracao.md`, registrado em 21/10/2026 antes desta
execução.

  * atributos de V1 (4 defasagens, sin52, cos52), alvo log(1+y);
  * dobras externas 2019–2023; para cada ano externo Y, dobras internas
    Y−3, Y−2, Y−1 (cada uma treinada em tudo antes dela);
  * critério interno: média de log(RMSE) nos três anos internos;
  * 41 combinações por modelo: a configuração atual + 40 sorteadas uma vez
    (semente 2026); busca interna com a semente 42;
  * avaliação externa com a combinação escolhida, sementes 42–46;
  * mesmas linhas de treino e semanas avaliadas dos scripts 27, 30 e 31;
  * o conjunto de teste (2024+) NÃO é usado.

Saídas: tabela_calibracao.csv, escolhas_calibracao.csv, tab_cal_*.tex,
        resumo-calibracao.txt
"""

import itertools
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
EXTERNAS = [2019, 2020, 2021, 2022, 2023]
N_SORTEADAS = 40

GRADE_RF = {"max_features": [0.33, 0.5, 0.67, 1.0],
            "min_samples_leaf": [1, 2, 3, 5, 8, 12],
            "max_depth": [None, 4, 6, 8, 12],
            "max_samples": [0.5, 0.7, 0.9, None]}
ATUAL_RF = {"max_features": "sqrt", "min_samples_leaf": 2, "max_depth": None,
            "max_samples": None}
GRADE_XGB = {"n_estimators": [100, 200, 400, 800],
             "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.3],
             "max_depth": [2, 3, 4, 6],
             "min_child_weight": [1, 3, 5, 10],
             "subsample": [0.6, 0.8, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [1, 5, 10]}
ATUAL_XGB = {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6,
             "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0,
             "reg_lambda": 1}


def candidatos(grade, atual):
    """Configuração atual + 40 combinações sorteadas uma única vez."""
    todas = [dict(zip(grade, v)) for v in itertools.product(*grade.values())]
    rng = np.random.default_rng(2026)
    escolha = rng.choice(len(todas), size=N_SORTEADAS, replace=False)
    return [atual] + [todas[i] for i in escolha]


def modelo(tipo, par, semente):
    if tipo == "Floresta":
        return RandomForestRegressor(n_estimators=500, random_state=semente,
                                     n_jobs=-1, **par)
    return xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                            random_state=semente, n_jobs=-1, **par)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def avalia(tipo, par, X, y, obs, tr, te, sementes):
    yobs = obs[te].to_numpy()
    rs, ms = [], []
    for s in sementes:
        m = modelo(tipo, par, s).fit(X[tr], y[tr])
        p = np.clip(np.expm1(m.predict(X[te])), 0, None)
        rs.append(rmse(yobs, p)); ms.append(mae(yobs, p))
    return float(np.mean(rs)), float(np.mean(ms))


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)
    atr = B.CASOS + B.SAZ
    idx = pd.Series(b.index, index=b.index)
    cand = {"Floresta": candidatos(GRADE_RF, ATUAL_RF),
            "XGBoost": candidatos(GRADE_XGB, ATUAL_XGB)}

    esc = pd.read_csv(SAIDA / "tabela_escalas.csv")
    esc = esc[(esc.escala == "log") & (esc.modelo == "V1")]
    xg = pd.read_csv(SAIDA / "tabela_xgboost.csv")
    xg = xg[xg.atributos == "V1"]

    reg, escolhas = [], []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        X = XV[atr]
        ok_tr = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        for Y in EXTERNAS:
            for tipo in ("Floresta", "XGBoost"):
                # ---- busca interna: só anos anteriores a Y ----------------
                notas = []
                for k, par in enumerate(cand[tipo]):
                    lr = []
                    for Z in (Y - 3, Y - 2, Y - 1):
                        tr = (b["ano"] < Z) & ok_tr
                        te = (b["ano"] == Z) & ok_te
                        r, _ = avalia(tipo, par, X, y, obs, tr, te, [42])
                        lr.append(np.log(r))
                    notas.append(float(np.mean(lr)))
                kbest = int(np.argmin(notas))
                par = cand[tipo][kbest]
                # ---- avaliação externa no ano Y ---------------------------
                tr = (b["ano"] < Y) & ok_tr
                te = (b["ano"] == Y) & ok_te
                r, m_ = avalia(tipo, par, X, y, obs, tr, te, SEMENTES)
                if tipo == "Floresta":
                    ref = esc[(esc.h == h) & (esc.janela == str(Y))].iloc[0]
                    r0, m0, per = ref.RMSE, ref.MAE, ref.RMSE_persist
                else:
                    ref = xg[(xg.h == h) & (xg.janela == str(Y))].iloc[0]
                    r0, m0, per = ref.RMSE_xgb, ref.MAE_xgb, ref.RMSE_persist
                reg.append({"h": h, "dobra": Y, "modelo": tipo, "RMSE_cal": r,
                            "MAE_cal": m_, "RMSE_sem": r0, "MAE_sem": m0,
                            "RMSE_persist": per, "escolhida": kbest,
                            "atual_escolhida": kbest == 0})
                escolhas.append({"h": h, "dobra": Y, "modelo": tipo, "indice": kbest,
                                 "nota_interna": notas[kbest], "nota_atual": notas[0],
                                 "parametros": json.dumps(par)})
                print(f"h={h} {Y} {tipo:8s} escolhida #{kbest:2d} {par}  "
                      f"RMSE calibrado {r:6.2f}  sem calibração {r0:6.2f}  "
                      f"persist {per:6.2f}", flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_calibracao.csv", index=False, float_format="%.4f")
    pd.DataFrame(escolhas).to_csv(SAIDA / "escolhas_calibracao.csv", index=False)
    relatorio(t)
    tabela_escolhas()


def relatorio(t):
    L = ["CALIBRAÇÃO ANINHADA — V1, dobras externas 2019–2023. Teste não usado.", ""]
    R = []

    def comp(a, b_, rot, h):
        d = np.log(a / b_)
        v = int((d < 0).sum())
        gan = float(((1 - a / b_) * 100).median())
        return v, gan

    for h in HORIZONTES:
        g = t[t.h == h].pivot(index="dobra", columns="modelo")
        linhas = [
            ("Floresta calibrada", "floresta sem calibração",
             g["RMSE_cal"]["Floresta"], g["RMSE_sem"]["Floresta"]),
            ("XGBoost calibrado", "XGBoost sem calibração",
             g["RMSE_cal"]["XGBoost"], g["RMSE_sem"]["XGBoost"]),
            ("XGBoost calibrado", "floresta calibrada",
             g["RMSE_cal"]["XGBoost"], g["RMSE_cal"]["Floresta"]),
            ("XGBoost calibrado", "floresta sem calibração",
             g["RMSE_cal"]["XGBoost"], g["RMSE_sem"]["Floresta"]),
            ("Floresta calibrada", "persistência",
             g["RMSE_cal"]["Floresta"], g["RMSE_persist"]["Floresta"]),
            ("XGBoost calibrado", "persistência",
             g["RMSE_cal"]["XGBoost"], g["RMSE_persist"]["XGBoost"]),
            ("Floresta sem calibração", "persistência",
             g["RMSE_sem"]["Floresta"], g["RMSE_persist"]["Floresta"]),
        ]
        for a, bb, x, z in linhas:
            v, gan = comp(x, z, a, h)
            L.append(f"  h={h} {a:24s} contra {bb:24s}: vence {v}/5, ganho mediano {gan:+.1f}%")
        nat = t[(t.h == h)].groupby("modelo").atual_escolhida.sum()
        L.append(f"  h={h} configuração atual escolhida pela busca: "
                 f"Floresta {int(nat['Floresta'])}/5, XGBoost {int(nat['XGBoost'])}/5")
        L.append("")
    # tabela LaTeX de comparações (as mesmas linhas, os dois horizontes lado a lado)
    for i in range(7):
        cel = []
        for h in HORIZONTES:
            g = t[t.h == h].pivot(index="dobra", columns="modelo")
            pares = [(g["RMSE_cal"]["Floresta"], g["RMSE_sem"]["Floresta"]),
                     (g["RMSE_cal"]["XGBoost"], g["RMSE_sem"]["XGBoost"]),
                     (g["RMSE_cal"]["XGBoost"], g["RMSE_cal"]["Floresta"]),
                     (g["RMSE_cal"]["XGBoost"], g["RMSE_sem"]["Floresta"]),
                     (g["RMSE_cal"]["Floresta"], g["RMSE_persist"]["Floresta"]),
                     (g["RMSE_cal"]["XGBoost"], g["RMSE_persist"]["XGBoost"]),
                     (g["RMSE_sem"]["Floresta"], g["RMSE_persist"]["Floresta"])]
            v, gan = comp(*pares[i], "", h)
            cel += [f"{v} de 5", f"${gan:+.1f}\\%$".replace(".", "{,}")]
        nomes = [("Floresta calibrada", "floresta sem calibração"),
                 ("XGBoost calibrado", "XGBoost sem calibração"),
                 ("XGBoost calibrado", "floresta calibrada"),
                 ("XGBoost calibrado", "floresta sem calibração"),
                 ("Floresta calibrada", "persistência"),
                 ("XGBoost calibrado", "persistência"),
                 ("Floresta sem calibração", "persistência")]
        R.append(f"{nomes[i][0]} & {nomes[i][1]} & " + " & ".join(cel) + r" \\")
        if i in (3,):
            R.append(r"\midrule")
    (SAIDA / "tab_cal_resumo.tex").write_text("\n".join(R), encoding="utf-8")

    # RMSE por dobra
    for h in HORIZONTES:
        g = t[t.h == h].pivot(index="dobra", columns="modelo")
        R = []
        for Y in g.index:
            v = [g["RMSE_persist"]["Floresta"][Y], g["RMSE_sem"]["Floresta"][Y],
                 g["RMSE_cal"]["Floresta"][Y], g["RMSE_sem"]["XGBoost"][Y],
                 g["RMSE_cal"]["XGBoost"][Y]]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{Y} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_cal_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-calibracao.txt").write_text(txt, encoding="utf-8")
    print(txt)


def tabela_escolhas():
    """Hiperparâmetros escolhidos em cada dobra externa (LaTeX)."""
    e = pd.read_csv(SAIDA / "escolhas_calibracao.csv")
    def f(x):
        return "---" if x is None else (f"{x:g}".replace(".", "{,}"))
    R = []
    for h in HORIZONTES:
        for Y in EXTERNAS:
            pf = json.loads(e[(e.h == h) & (e.dobra == Y) & (e.modelo == "Floresta")].parametros.iloc[0])
            px = json.loads(e[(e.h == h) & (e.dobra == Y) & (e.modelo == "XGBoost")].parametros.iloc[0])
            cel = [f(pf["max_features"]), f(pf["min_samples_leaf"]),
                   "s/ lim." if pf["max_depth"] is None else f(pf["max_depth"]),
                   "todas" if pf["max_samples"] is None else f(pf["max_samples"]),
                   f(px["n_estimators"]), f(px["learning_rate"]), f(px["max_depth"]),
                   f(px["min_child_weight"]), f(px["subsample"]),
                   f(px["colsample_bytree"]), f(px["reg_lambda"])]
            R.append((rf"\multirow{{5}}{{*}}{{{h}}}" if Y == EXTERNAS[0] else "")
                     + f" & {Y} & " + " & ".join(cel) + r" \\")
        if h == 1:
            R.append(r"\midrule")
    (SAIDA / "tab_cal_escolhas.tex").write_text("\n".join(R), encoding="utf-8")


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_calibracao.csv"))
        tabela_escolhas()
    else:
        main()
