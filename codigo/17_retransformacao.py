# -*- coding: utf-8 -*-
"""
17_retransformacao.py — o viés de retransformação da floresta.

MOTIVO: a floresta treina em log(1+y) e volta com np.expm1(p_log), sem
correção. Como ela estima E[log(1+y)|x], o expm1 disso aproxima a MEDIANA
condicional de y, não a média. Isso não é simplesmente um erro:
  - o MAE é minimizado pela MEDIANA condicional;
  - o RMSE é minimizado pela MÉDIA condicional.
Logo, a escolha atual tende a favorecer o MAE e a prejudicar o RMSE. Este
script mede o tamanho do efeito.

Três reconversões comparadas:
  (a) expm1            -> a usada hoje; aproxima a mediana
  (b) smearing (Duan)  -> (1+yhat) = exp(p_log) * media(exp(residuos))
  (c) lognormal        -> (1+yhat) = exp(p_log + sigma^2/2)
As duas correcoes sao calculadas de dois jeitos: com residuos DENTRO do treino
(que uma floresta subestima, porque ela ajusta o treino muito de perto) e com
residuos OUT-OF-BAG, que sao honestos. A versao OOB e' a que vale.

PROTOCOLO: usa apenas ajuste (2014-2021) e validação (2022-2023), exatamente
como a fase 5. O conjunto de teste NÃO é lido. Nenhum resultado reportado é
substituído: isto é diagnóstico.

Semente: as mesmas cinco da fase 5 (42 a 46).

Saída: tabela no terminal.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
from importlib import import_module
F = import_module("05_floresta")          # reaproveita constantes e montagem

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
    clima_cols = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[clima_cols] = b[clima_cols].interpolate(limit_direction="both")

    i_aj = b["ano"] <= F.FIM_AJUSTE
    i_val = (b["ano"] > F.FIM_AJUSTE) & (b["ano"] <= F.FIM_VALIDACAO)

    linhas = []
    for h in F.HORIZONTES:
        for com_clima in (False, True):
            rotulo = "com clima" if com_clima else "sem clima"
            X, y = F.montar_atributos(b, h, com_clima)
            ok = X.notna().all(axis=1) & y.notna()
            tr, va = i_aj & ok, i_val & ok

            chaves = ("expm1", "smearing", "lognormal",
                      "smearing_oob", "lognormal_oob")
            acum = {k: {"mae": [], "rmse": []} for k in chaves}
            fatores = []
            for semente in F.SEMENTES:
                rf = RandomForestRegressor(
                    n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                    random_state=semente, n_jobs=-1, oob_score=True)
                rf.fit(X[tr], y[tr])

                # resíduos na escala log, de dois jeitos
                yt = y[tr].to_numpy()
                e = yt - rf.predict(X[tr])          # dentro do treino
                e_oob = yt - rf.oob_prediction_     # out-of-bag (honesto)
                fator_duan = float(np.mean(np.exp(e)))
                sigma2 = float(np.var(e, ddof=1))
                duan_oob = float(np.mean(np.exp(e_oob)))
                sigma2_oob = float(np.var(e_oob, ddof=1))
                fatores.append((fator_duan, sigma2, duan_oob, sigma2_oob))

                p_log = rf.predict(X[va])
                yva = np.expm1(y[va].to_numpy())

                previsoes = {
                    "expm1":     np.expm1(p_log),
                    "smearing":  np.exp(p_log) * fator_duan - 1.0,
                    "lognormal": np.exp(p_log + sigma2 / 2.0) - 1.0,
                    "smearing_oob": np.exp(p_log) * duan_oob - 1.0,
                    "lognormal_oob": np.exp(p_log + sigma2_oob / 2.0) - 1.0,
                }
                for k, p in previsoes.items():
                    p = np.clip(p, 0, None)
                    acum[k]["mae"].append(mae(yva, p))
                    acum[k]["rmse"].append(rmse(yva, p))

            for k in acum:
                linhas.append({
                    "h": h, "versao": rotulo, "reconversao": k,
                    "MAE": np.mean(acum[k]["mae"]),
                    "RMSE": np.mean(acum[k]["rmse"]),
                })
            m = np.mean(fatores, axis=0)
            print(f"[h={h}, {rotulo}] fator de Duan: treino {m[0]:.4f} | "
                  f"OOB {m[2]:.4f}   sigma^2: treino {m[1]:.4f} | "
                  f"OOB {m[3]:.4f}")

    t = pd.DataFrame(linhas)
    print("VIÉS DE RETRANSFORMAÇÃO — validação 2022–2023, média de 5 sementes")
    print("(o teste não foi lido)\n")
    for (h, v), g in t.groupby(["h", "versao"], sort=False):
        base = g[g.reconversao == "expm1"].iloc[0]
        print(f"h = {h}, floresta {v}")
        print(f"  {'reconversão':<12s} {'MAE':>8s} {'Δ%':>7s} "
              f"{'RMSE':>8s} {'Δ%':>7s}")
        for _, r in g.iterrows():
            dm = (r.MAE / base.MAE - 1) * 100
            dr = (r.RMSE / base.RMSE - 1) * 100
            print(f"  {r.reconversao:<12s} {r.MAE:8.2f} {dm:+7.1f} "
                  f"{r.RMSE:8.2f} {dr:+7.1f}")
        print()

    print("Δ% é a variação em relação ao expm1 atual. Negativo = melhora.")
    print("As linhas _oob usam resíduos out-of-bag e são as que valem: os")
    print("resíduos dentro do treino de uma floresta são pequenos demais e")
    print("produzem uma correção subestimada.")


if __name__ == "__main__":
    main()
