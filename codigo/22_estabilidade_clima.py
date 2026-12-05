# -*- coding: utf-8 -*-
"""
22_estabilidade_clima.py — o "o clima piora 3 a 4%" é estável?

MOTIVO. A conclusao da fase 5 de que a versao com clima e' pior saiu de
UMA janela de validacao, 2022-2023. A checagem do script 21 mostrou que
uma janela unica pode enganar por 13 pontos percentuais. O mesmo teste
precisa ser aplicado aqui.

DESENHO. Identico ao do script 21: origem movel, para cada ano Y treina em
todos os anos anteriores e avalia em Y. Sete dobras, 2017 a 2023.
Comparacao PAREADA dentro de cada dobra entre a floresta sem clima (10
atributos) e com clima (16), ambas com o alvo em nivel — exatamente a
configuracao reportada.

COMPARACAO JUSTA. A matriz com clima tem mais linhas iniciais ausentes
(chuva_4s defasada 10). Todas as variantes usam as MESMAS linhas.

O QUE ISTO PODE E NAO PODE MUDAR. A conclusao de que o clima nao carrega
sinal tem sustentacao independente na analise de correlacao das fases 3a e
3b, por dois metodos (linear e nao linear). Este script nao testa aquilo —
testa apenas se o NUMERO "3 a 4%" e' solido.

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
DOBRAS = range(2017, 2024)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")

    print("ESTABILIDADE DO EFEITO DO CLIMA — origem móvel, 7 dobras")
    print("Teste (2024+) não lido.\n")

    reg = []
    for h in F.HORIZONTES:
        Xs, y = F.montar_atributos(b, h, False)     # sem clima, 10
        Xc, _ = F.montar_atributos(b, h, True)      # com clima, 16
        comum = Xc.notna().all(axis=1) & Xs.notna().all(axis=1) & y.notna()

        for Y in DOBRAS:
            tr = (b["ano"] < Y) & comum
            te = (b["ano"] == Y) & comum
            if tr.sum() < 100 or te.sum() < 30:
                continue
            yobs = np.expm1(y[te].to_numpy())
            linha = {"h": h, "dobra": Y, "n_tr": int(tr.sum()),
                     "n_te": int(te.sum())}
            for rot, X in (("sem", Xs), ("com", Xc)):
                rs, ms = [], []
                for s in F.SEMENTES:
                    rf = RandomForestRegressor(
                        n_estimators=500, min_samples_leaf=2,
                        max_features="sqrt", random_state=s, n_jobs=-1)
                    rf.fit(X[tr], y[tr])
                    p = np.clip(np.expm1(rf.predict(X[te])), 0, None)
                    rs.append(rmse(yobs, p)); ms.append(mae(yobs, p))
                linha[f"RMSE_{rot}"] = float(np.mean(rs))
                linha[f"MAE_{rot}"] = float(np.mean(ms))
            reg.append(linha)

    t = pd.DataFrame(reg)
    # positivo = o clima PIORA (RMSE com clima maior que sem)
    t["piora_RMSE"] = (t.RMSE_com / t.RMSE_sem - 1) * 100
    t["piora_MAE"] = (t.MAE_com / t.MAE_sem - 1) * 100

    for h in F.HORIZONTES:
        g = t[t.h == h]
        print(f"h = {h} semana(s)")
        print(f"  {'dobra':>5s} {'n_tr':>5s} {'RMSE sem':>9s} {'RMSE com':>9s} "
              f"{'efeito do clima':>16s}")
        for _, r in g.iterrows():
            sinal = "PIORA" if r.piora_RMSE > 0 else "melhora"
            print(f"  {int(r.dobra):5d} {int(r.n_tr):5d} {r.RMSE_sem:9.2f} "
                  f"{r.RMSE_com:9.2f} {r.piora_RMSE:+9.1f}%  {sinal}")
        v = g.piora_RMSE
        print(f"\n  o clima piora em {(v > 0).sum()} de {len(v)} dobras")
        print(f"  efeito: mediana {v.median():+.1f}%  |  faixa de "
              f"{v.min():+.1f}% a {v.max():+.1f}%")
        print(f"  (MAE: piora em {(g.piora_MAE > 0).sum()} de {len(g)}, "
              f"mediana {g.piora_MAE.median():+.1f}%)")
        print()

    print("Positivo = com clima é PIOR. O número reportado na fase 5,")
    print("de uma única janela, foi +3,1% (h=1) e +4,1% (h=4).")


if __name__ == "__main__":
    main()
