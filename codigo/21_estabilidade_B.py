# -*- coding: utf-8 -*-
"""
21_estabilidade_B.py — o ganho do modelo B é estável ou é da janela?

MOTIVO. O modelo B (alvo = anomalia em relacao a climatologia da semana)
melhorou 13% numa unica janela de validacao, 2022-2023, com 104 semanas.
Mas observou-se algo incomodo: treinar B com 366 linhas deu resultado
MELHOR que com 418 (RMSE 14,13 contra 15,27 em h=4). Se tirar dados
melhora, o sinal nao esta estavel, e 13% pode ser da janela e nao do
modelo.

DESENHO. Avaliacao de origem movel (walk-forward) dentro da serie: para
cada ano Y, treina em TODOS os anos anteriores e avalia no ano Y. Sao sete
dobras independentes (2017 a 2023) em vez de uma. Nenhuma dobra usa o
futuro.

O QUE OLHAR. Nao o RMSE absoluto — ele varia enormemente entre anos,
porque 2019 teve 552 casos e 2017 teve 3.807. O que importa e' a
DIFERENCA PAREADA entre B e o modelo atual dentro de cada dobra, e em
quantas dobras B ganha. Um ganho que aparece em 7 de 7 dobras e' outra
coisa que um ganho que aparece em 4 de 7.

CUIDADO COM VAZAMENTO. A climatologia de cada dobra e' calculada SO com
os anos de treino daquela dobra. Recalculada a cada dobra.

PROTOCOLO. Usa 2014-2023. O conjunto de teste (2024+) NAO e' lido.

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
DOBRAS = range(2017, 2024)        # ano avaliado; treina em tudo antes dele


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

    print("ESTABILIDADE DO MODELO B — avaliação de origem móvel")
    print("Sete dobras, 2017 a 2023. Teste (2024+) não lido.\n")

    reg = []
    for h in F.HORIZONTES:
        X, y_nivel = F.montar_atributos(b, h, False)
        for Y in DOBRAS:
            i_tr = b["ano"] < Y
            i_te = b["ano"] == Y

            # climatologia SÓ com os anos de treino DESTA dobra
            tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
            clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
            clim_alvo = clim.shift(-h)
            y_anom = y_nivel - clim_alvo

            ok = X.notna().all(axis=1) & y_nivel.notna() & clim_alvo.notna()
            tr, te = i_tr & ok, i_te & ok
            if tr.sum() < 100 or te.sum() < 30:
                continue
            yobs = np.expm1(y_nivel[te].to_numpy())

            linha = {"h": h, "dobra": Y, "n_tr": int(tr.sum()),
                     "n_te": int(te.sum()), "pico": float(yobs.max())}
            for rot, alvo, anc in (("atual", y_nivel, None),
                                   ("B", y_anom, clim_alvo)):
                rs, ms = [], []
                for s in F.SEMENTES:
                    rf = RandomForestRegressor(
                        n_estimators=500, min_samples_leaf=2,
                        max_features="sqrt", random_state=s, n_jobs=-1)
                    rf.fit(X[tr], alvo[tr])
                    p = rf.predict(X[te])
                    yh = np.expm1(p) if anc is None else \
                        np.expm1(p + anc[te].to_numpy())
                    yh = np.clip(yh, 0, None)
                    rs.append(rmse(yobs, yh)); ms.append(mae(yobs, yh))
                linha[f"RMSE_{rot}"] = float(np.mean(rs))
                linha[f"MAE_{rot}"] = float(np.mean(ms))
            # referências na mesma dobra
            obs = b["casos_est"].shift(-h)
            per = b["casos_est"]
            saz = b["casos_est"].shift(52 - h)
            m = te & obs.notna() & saz.notna()
            linha["RMSE_persist"] = rmse(obs[m].to_numpy(), per[m].to_numpy())
            linha["RMSE_sazonal"] = rmse(obs[m].to_numpy(), saz[m].to_numpy())
            reg.append(linha)

    t = pd.DataFrame(reg)
    t["ganho_RMSE"] = (1 - t.RMSE_B / t.RMSE_atual) * 100
    t["ganho_MAE"] = (1 - t.MAE_B / t.MAE_atual) * 100

    for h in F.HORIZONTES:
        g = t[t.h == h]
        print(f"h = {h} semana(s)")
        print(f"  {'dobra':>5s} {'n_tr':>5s} {'pico':>6s} {'RMSE atual':>11s} "
              f"{'RMSE B':>8s} {'ganho':>7s} {'persist.':>9s} {'sazonal':>8s}")
        for _, r in g.iterrows():
            print(f"  {int(r.dobra):5d} {int(r.n_tr):5d} {r.pico:6.0f} "
                  f"{r.RMSE_atual:11.2f} {r.RMSE_B:8.2f} {r.ganho_RMSE:+6.1f}% "
                  f"{r.RMSE_persist:9.2f} {r.RMSE_sazonal:8.2f}")
        v = g.ganho_RMSE
        print(f"\n  B ganha em {(v > 0).sum()} de {len(v)} dobras (RMSE)")
        print(f"  ganho: mediana {v.median():+.1f}%  |  "
              f"faixa de {v.min():+.1f}% a {v.max():+.1f}%")
        vm = g.ganho_MAE
        print(f"  B ganha em {(vm > 0).sum()} de {len(vm)} dobras (MAE), "
              f"mediana {vm.median():+.1f}%")
        print()

    print("Como ler: o RMSE absoluto varia muito entre dobras porque as")
    print("temporadas são muito diferentes. O que decide é a coluna 'ganho'")
    print("— a comparação pareada dentro de cada dobra — e em quantas")
    print("dobras ela é positiva.")


if __name__ == "__main__":
    main()
