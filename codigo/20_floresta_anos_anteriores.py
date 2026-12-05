# -*- coding: utf-8 -*-
"""
20_floresta_anos_anteriores.py — casos das semanas correspondentes de anos
                                 anteriores como atributos.

IDEIA (de Anna). Para prever a semana 7 deste ano, olhar tambem as semanas
5, 6 e 7 dos ultimos dois anos. Formalmente, para prever y_{t+h}:

    y_{t+h-52+o}   e   y_{t+h-104+o}   para deslocamentos o na janela

Por que isto e' diferente da climatologia do script 19: a climatologia e' a
MEDIA de varios anos e portanto e' igual todo ano — ela nao distingue 2015
(4.589 casos) de 2019 (552). Os anos individuais distinguem. Esta e' a
primeira proposta que carrega informacao INTERANUAL, que e' justamente o
que falta: os 65,8% da variancia que a climatologia nao explica.

Racional epidemiologico: depois de uma temporada grande a populacao fica
com menos suscetiveis, e a temporada seguinte tende a ser menor. Ciclos de
sorotipo atuam na mesma escala de tempo. Os dois anos anteriores carregam
esse estado.

Propriedade util: y_{t+h-52} E' o modelo sazonal-ingenuo. Assim como o alvo
em anomalia contem a persistencia, esta matriz contem a referencia sazonal
como uma de suas colunas — o modelo parte dela.

DISPONIBILIDADE. Para h=1, y_{t+h-52} esta 51 semanas antes de t; para h=4,
48 semanas antes. Tudo passado. Nao ha vazamento.

CUSTO. Usar dois anos anteriores torna inutilizaveis as duas primeiras
temporadas do treino. Para que a comparacao seja honesta, TODAS as
variantes sao treinadas e avaliadas exatamente nas MESMAS linhas — as
linhas validas para a configuracao mais exigente.

PROTOCOLO. Treino 2014-2021, validacao 2022-2023. O conjunto de teste NAO
e' lido.

Sementes: as mesmas cinco da fase 5.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

sys.path.insert(0, "/mnt/user-data/outputs")
from importlib import import_module
F = import_module("05_floresta")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
JANELA_ANNA = (-2, -1, 0)          # semanas 5,6,7 para prever a 7
JANELA_LARGA = (-2, -1, 0, 1, 2)   # tambem o que veio depois, no ano passado


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def cols_anos(b, h, janela, anos):
    """Colunas y_{t+h-52k+o}, em log. Tudo passado: sem vazamento."""
    X = pd.DataFrame(index=b.index)
    for k in anos:
        for o in janela:
            d = 52 * k - h - o          # deslocamento para tras a partir de t
            X[f"ano{k}_desl{o:+d}"] = b["log_casos"].shift(d)
    return X


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")

    i_aj = b["ano"] <= F.FIM_AJUSTE
    i_val = (b["ano"] > F.FIM_AJUSTE) & (b["ano"] <= F.FIM_VALIDACAO)
    tab = b.loc[i_aj].groupby("semana")["log_casos"].mean()
    b["clim"] = b["semana"].map(tab).fillna(float(b.loc[i_aj, "log_casos"].mean()))

    print("ANOS ANTERIORES COMO ATRIBUTOS — validação 2022–2023, 5 sementes")
    print("Teste não lido. Todas as variantes nas mesmas linhas.\n")

    for h in F.HORIZONTES:
        X0, y_nivel = F.montar_atributos(b, h, False)
        clim_alvo = b["clim"].shift(-h)
        y_anom = y_nivel - clim_alvo

        A1 = cols_anos(b, h, JANELA_ANNA, (1,))        # só ano passado, 3 col
        A2 = cols_anos(b, h, JANELA_ANNA, (1, 2))      # dois anos, 6 col
        A2L = cols_anos(b, h, JANELA_LARGA, (1, 2))    # dois anos, janela ±2, 10 col

        confs = [
            ("atual (10 atrib.)",                 X0,                    y_nivel, None),
            ("+ 1 ano anterior (13)",             pd.concat([X0, A1], axis=1), y_nivel, None),
            ("+ 2 anos anteriores (16)",          pd.concat([X0, A2], axis=1), y_nivel, None),
            ("+ 2 anos, janela ±2 (20)",          pd.concat([X0, A2L], axis=1), y_nivel, None),
            ("B: alvo anomalia (10)",             X0,                    y_anom, clim_alvo),
            ("B + 2 anos anteriores (16)",        pd.concat([X0, A2], axis=1), y_anom, clim_alvo),
            ("B + 2 anos, janela ±2 (20)",        pd.concat([X0, A2L], axis=1), y_anom, clim_alvo),
        ]

        # linhas comuns a TODAS as variantes, para comparação justa
        comum = pd.concat([X0, A2L], axis=1).notna().all(axis=1) \
            & y_nivel.notna() & y_anom.notna() & clim_alvo.notna()
        tr, va = i_aj & comum, i_val & comum

        # referências nas mesmas linhas de validação
        obs = b["casos_est"].shift(-h)
        res = []
        for nome, pred in (("Persistência", b["casos_est"]),
                           ("Sazonal-ingênuo", b["casos_est"].shift(52 - h))):
            res.append({"modelo": nome, "MAE": mae(obs[va].to_numpy(), pred[va].to_numpy()),
                        "RMSE": rmse(obs[va].to_numpy(), pred[va].to_numpy())})

        imp_guardada = None
        for rotulo, X, alvo, ancora in confs:
            ms, rs = [], []
            for s in F.SEMENTES:
                rf = RandomForestRegressor(
                    n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                    random_state=s, n_jobs=-1)
                rf.fit(X[tr], alvo[tr])
                p = rf.predict(X[va])
                yh = np.expm1(p) if ancora is None else \
                    np.expm1(p + ancora[va].to_numpy())
                yh = np.clip(yh, 0, None)
                yobs = np.expm1(y_nivel[va].to_numpy())
                ms.append(mae(yobs, yh)); rs.append(rmse(yobs, yh))
                if s == F.SEMENTES[0] and rotulo.startswith("B + 2 anos anteriores"):
                    r = permutation_importance(rf, X[va], alvo[va], n_repeats=20,
                                               random_state=s, n_jobs=-1)
                    imp_guardada = pd.Series(r.importances_mean,
                                             index=X.columns).sort_values(ascending=False)
            res.append({"modelo": rotulo, "MAE": float(np.mean(ms)),
                        "RMSE": float(np.mean(rs)), "dp": float(np.std(rs))})

        t = pd.DataFrame(res)
        saz = t[t.modelo == "Sazonal-ingênuo"].iloc[0]
        atual = t[t.modelo == "atual (10 atrib.)"].iloc[0]
        print(f"h = {h} semana(s)   |  {int(tr.sum())} linhas de treino, "
              f"{int(va.sum())} de validação")
        print(f"  {'modelo':<30s} {'MAE':>7s} {'RMSE':>7s} {'RMSE/saz':>9s} {'vs atual':>9s}")
        for _, r in t.iterrows():
            d = "" if r.modelo in ("Persistência", "Sazonal-ingênuo") \
                else f"{(r.RMSE/atual.RMSE - 1)*100:+8.1f}%"
            print(f"  {r.modelo:<30s} {r.MAE:7.2f} {r.RMSE:7.2f} "
                  f"{r.RMSE/saz.RMSE:9.3f} {d:>9s}")
        if imp_guardada is not None:
            print(f"\n  importância por permutação (B + 2 anos, h={h}), top 8:")
            for k, v in imp_guardada.head(8).items():
                print(f"    {k:<18s} {v:8.4f}")
        print()


if __name__ == "__main__":
    main()
