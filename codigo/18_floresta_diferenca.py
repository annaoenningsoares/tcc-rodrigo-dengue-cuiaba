# -*- coding: utf-8 -*-
"""
18_floresta_diferenca.py — a floresta prevendo a VARIAÇÃO em vez do nível.

IDEIA. Hoje o alvo e' log(1+y_{t+h}). Como a floresta preve por media de
alvos vistos no treino, a previsao fica presa em
[min(y_treino), max(y_treino)] e o modelo nao alcanca picos ineditos.
Trocando o alvo para

    Delta_{t+h} = log(1+y_{t+h}) - log(1+y_t)
    yhat_{t+h}  = (1+y_t) * exp(Delta_chapeu) - 1

a floresta passa a prever a TAXA DE CRESCIMENTO. O limite passa a valer
para o crescimento, nao para o nivel, e o modelo deixa de ter teto.
Propriedade util: com Delta_chapeu = 0 o modelo reproduz a PERSISTENCIA
exatamente — ele corrige o baseline em vez de competir com ele.

AVISO SOBRE O QUE ISTO PODE MOSTRAR. A falha que a diferenciacao conserta
e' a extrapolacao, e ela NAO se manifesta na validacao: o pico de
2022-2023 e' bem menor que o do treino. O script mede isso explicitamente.
Um empate aqui NAO e' evidencia de que a ideia nao funcionaria onde o
problema aparece — apenas de que a validacao nao consegue testa-la.

PROTOCOLO. Treino 2014-2021, validacao 2022-2023, exatamente como a fase 5.
O conjunto de teste NAO e' lido. Nenhum resultado reportado e' substituido:
isto e' experimento exploratorio.

Sementes: as mesmas cinco da fase 5 (42 a 46).

Saida: tabela comparativa + diagnostico de faixa, no terminal.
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


def prepara():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")
    return b


def main():
    b = prepara()
    i_aj = b["ano"] <= F.FIM_AJUSTE
    i_val = (b["ano"] > F.FIM_AJUSTE) & (b["ano"] <= F.FIM_VALIDACAO)

    print("FLORESTA EM DIFERENÇA — validação 2022–2023, 5 sementes")
    print("O conjunto de teste não foi lido.\n")

    # ---- diagnóstico: a validação chega a exigir extrapolação? -----------
    ytr = b.loc[i_aj, "casos_est"]
    yva = b.loc[i_val, "casos_est"]
    print("FAIXA DO ALVO — é aqui que se vê se a validação testa a ideia")
    print(f"  pico semanal no treino (2014–2021) : {ytr.max():6.0f}")
    print(f"  pico semanal na validação (2022–23): {yva.max():6.0f}")
    fora = int((yva > ytr.max()).sum() + (yva < ytr.min()).sum())
    print(f"  semanas de validação fora da faixa do treino: {fora} de {len(yva)}")
    if fora == 0:
        print("  => a validação NÃO exige extrapolação nenhuma. O conserto")
        print("     mira uma falha que esta janela não consegue exibir.")
    print()

    linhas = []
    for h in F.HORIZONTES:
        # --- referências, calculadas exatamente como na fase 5 ------------
        obs = b["casos_est"].shift(-h)
        persist = b["casos_est"]
        sazonal = b["casos_est"].shift(52 - h)
        val = i_val & obs.notna() & sazonal.notna()
        yv = obs[val].to_numpy()
        for nome, pred in (("Persistência", persist), ("Sazonal-ingênuo", sazonal)):
            pv = pred[val].to_numpy()
            linhas.append({"h": h, "modelo": nome, "MAE": mae(yv, pv),
                           "RMSE": rmse(yv, pv)})

        for com_clima in (False, True):
            suf = "com clima" if com_clima else "sem clima"
            X, y_nivel = F.montar_atributos(b, h, com_clima)
            ancora = b["log_casos"]                      # log(1+y_t)
            y_dif = y_nivel - ancora                     # o alvo novo

            for rotulo, alvo, modo in (
                    (f"Floresta nível ({suf})", y_nivel, "nivel"),
                    (f"Floresta diferença ({suf})", y_dif, "dif")):
                ok = X.notna().all(axis=1) & alvo.notna() & ancora.notna()
                tr, va = i_aj & ok, i_val & ok

                # faixa do alvo: quanto da validação cai fora do treino?
                at, av = alvo[tr].to_numpy(), alvo[va].to_numpy()
                f_fora = int(((av > at.max()) | (av < at.min())).sum())

                ms, rs = [], []
                for s in F.SEMENTES:
                    rf = RandomForestRegressor(
                        n_estimators=500, min_samples_leaf=2,
                        max_features="sqrt", random_state=s, n_jobs=-1)
                    rf.fit(X[tr], alvo[tr])
                    p = rf.predict(X[va])
                    if modo == "nivel":
                        yh = np.expm1(p)
                    else:
                        yh = (1.0 + b.loc[va, "casos_est"].to_numpy()) * np.exp(p) - 1.0
                    yh = np.clip(yh, 0, None)
                    yobs = np.expm1(y_nivel[va].to_numpy())
                    ms.append(mae(yobs, yh)); rs.append(rmse(yobs, yh))
                linhas.append({"h": h, "modelo": rotulo,
                               "MAE": float(np.mean(ms)),
                               "RMSE": float(np.mean(rs)),
                               "RMSE_dp": float(np.std(rs)),
                               "alvo_fora": f_fora, "n_val": len(av)})

    t = pd.DataFrame(linhas)
    for h in F.HORIZONTES:
        g = t[t.h == h]
        base = g[g.modelo == "Sazonal-ingênuo"].iloc[0]
        print(f"h = {h} semana(s)")
        print(f"  {'modelo':<30s} {'MAE':>7s} {'RMSE':>7s} {'RMSE/saz':>9s} "
              f"{'alvo fora da faixa':>19s}")
        for _, r in g.iterrows():
            fo = ("—" if pd.isna(r.get("alvo_fora"))
                  else f"{int(r['alvo_fora'])} de {int(r['n_val'])}")
            print(f"  {r.modelo:<30s} {r.MAE:7.2f} {r.RMSE:7.2f} "
                  f"{r.RMSE/base.RMSE:9.3f} {fo:>19s}")
        print()

    print("'alvo fora da faixa' = semanas de validação cujo ALVO cai fora do")
    print("intervalo visto no treino. É o que a floresta não consegue alcançar.")


if __name__ == "__main__":
    main()
