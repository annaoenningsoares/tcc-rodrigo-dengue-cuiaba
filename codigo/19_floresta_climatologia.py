# -*- coding: utf-8 -*-
"""
19_floresta_climatologia.py — a média histórica da semana como informação
                              explícita para a floresta.

IDEIA (de Anna). Alem das oito defasagens, dar ao modelo a media daquela
semana do ano nos anos anteriores. Duas formas de fazer isso, e o script
testa as duas:

  (A) CLIMATOLOGIA COMO ATRIBUTO. Acrescenta uma coluna com clim(s), a
      media de log(1+y) na semana do ano s. O alvo continua sendo o nivel.

  (B) CLIMATOLOGIA COMO ANCORA DO ALVO. O alvo passa a ser a ANOMALIA,
          Delta = log(1+y_{t+h}) - clim(s_{t+h})
          yhat  = exp(clim(s_{t+h}) + Delta_chapeu) - 1
      A floresta preve so o desvio em relacao ao normal daquela semana.

Por que (B) tende a ser melhor que a diferenciacao do script 18: aquela
ancorava em y_t, UMA semana ruidosa, e o ruido passava direto para a
previsao. A climatologia e' media de varios anos — ancora muito mais
estavel — e mesmo assim levanta o teto, porque a previsao vira
clim(semana) + desvio limitado, e clim e' alta nas semanas de pico.

E (B) e' a mesma decomposicao do objetivo especifico 2: separar os 34,2%
que a climatologia explica dos 65,8% de variacao interanual. Usa-la
tambem no modelo da coerencia ao trabalho inteiro.

ARMADILHA CENTRAL — VAZAMENTO. A climatologia PRECISA ser calculada so
com anos de TREINO. Calculada sobre a serie inteira, ela carrega
informacao da validacao para dentro dos atributos. Aqui ela usa
exclusivamente 2014-2021.

PROTOCOLO. Treino 2014-2021, validacao 2022-2023, como a fase 5. O
conjunto de teste NAO e' lido. Nada reportado e' substituido.

Sementes: as mesmas cinco da fase 5.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
from importlib import import_module
F = import_module("05_floresta")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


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

    # ---- climatologia SÓ com anos de treino ------------------------------
    tabela = b.loc[i_aj].groupby("semana")["log_casos"].mean()
    geral = float(b.loc[i_aj, "log_casos"].mean())
    b["clim"] = b["semana"].map(tabela).fillna(geral)

    print("FLORESTA COM CLIMATOLOGIA — validação 2022–2023, 5 sementes")
    print("Climatologia calculada SÓ com 2014–2021. Teste não lido.\n")
    print(f"climatologia: {len(tabela)} semanas do ano, média de "
          f"{int(i_aj.sum() / 52)} anos por semana")
    print(f"  mínimo {tabela.min():.3f}  máximo {tabela.max():.3f} "
          f"(em log) → {np.expm1(tabela.min()):.1f} a "
          f"{np.expm1(tabela.max()):.1f} casos\n")

    linhas = []
    for h in F.HORIZONTES:
        obs = b["casos_est"].shift(-h)
        persist, sazonal = b["casos_est"], b["casos_est"].shift(52 - h)
        val = i_val & obs.notna() & sazonal.notna()
        yv = obs[val].to_numpy()
        for nome, pred in (("Persistência", persist), ("Sazonal-ingênuo", sazonal)):
            linhas.append({"h": h, "modelo": nome, "MAE": mae(yv, pred[val].to_numpy()),
                           "RMSE": rmse(yv, pred[val].to_numpy())})

        X0, y_nivel = F.montar_atributos(b, h, False)     # 10 atributos, sem clima
        clim_alvo = b["clim"].shift(-h)                   # clim da semana PREVISTA

        XA = X0.copy()
        XA["clim_semana"] = clim_alvo                     # variante A
        y_anom = y_nivel - clim_alvo                      # variante B

        confs = [
            ("Floresta atual (10 atrib.)",      X0, y_nivel, None),
            ("A: + climatologia (11 atrib.)",   XA, y_nivel, None),
            ("B: alvo = anomalia (10 atrib.)",  X0, y_anom, clim_alvo),
            ("A+B: anomalia + clim (11 atrib.)", XA, y_anom, clim_alvo),
        ]
        for rotulo, X, alvo, ancora in confs:
            ok = X.notna().all(axis=1) & alvo.notna() & clim_alvo.notna()
            tr, va = i_aj & ok, i_val & ok
            at, av = alvo[tr].to_numpy(), alvo[va].to_numpy()
            fora = int(((av > at.max()) | (av < at.min())).sum())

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
            linhas.append({"h": h, "modelo": rotulo, "MAE": float(np.mean(ms)),
                           "RMSE": float(np.mean(rs)),
                           "dp": float(np.std(rs)), "fora": fora, "n": len(av)})

    t = pd.DataFrame(linhas)
    for h in F.HORIZONTES:
        g = t[t.h == h]
        saz = g[g.modelo == "Sazonal-ingênuo"].iloc[0]
        atual = g[g.modelo == "Floresta atual (10 atrib.)"].iloc[0]
        print(f"h = {h} semana(s)")
        print(f"  {'modelo':<34s} {'MAE':>7s} {'RMSE':>7s} {'RMSE/saz':>9s} "
              f"{'vs atual':>9s} {'alvo fora':>10s}")
        for _, r in g.iterrows():
            d = "" if r.modelo in ("Persistência", "Sazonal-ingênuo") \
                else f"{(r.RMSE/atual.RMSE - 1)*100:+8.1f}%"
            fo = "—" if pd.isna(r.get("fora")) else f"{int(r['fora'])}/{int(r['n'])}"
            print(f"  {r.modelo:<34s} {r.MAE:7.2f} {r.RMSE:7.2f} "
                  f"{r.RMSE/saz.RMSE:9.3f} {d:>9s} {fo:>10s}")
        print()


if __name__ == "__main__":
    main()
