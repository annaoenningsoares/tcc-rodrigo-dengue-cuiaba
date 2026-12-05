# -*- coding: utf-8 -*-
"""
31_xgboost.py — gradient boosting (XGBoost) contra a floresta aleatória.

Segue `protocolo-xgboost.md`, registrado em 21/10/2026 antes desta execução.

Mesmos atributos e alvo da floresta: XGBoost-atual (10 atributos) e
XGBoost-V1 (6 atributos), alvo log(1+y), volta e^p − 1. Configuração padrão
da biblioteca, escrita por extenso e nunca calibrada. Sete dobras de origem
móvel e a janela de validação (secundária), nas mesmas linhas e semanas dos
scripts 25, 27 e 30. O teste (2024+) NÃO é usado.

Referência: floresta de mesmos atributos na escala log, calculada no
ambiente atual (tabela_escalas.csv, script 30), e a persistência.

Saídas: tabela_xgboost.csv, tab_xgb_*.tex, resumo-xgboost.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import wilcoxon

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
CONFIG = dict(n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0,
              colsample_bytree=1.0, min_child_weight=1, reg_lambda=1.0,
              objective="reg:squarederror", tree_method="hist", n_jobs=-1)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    print("xgboost", xgb.__version__)
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)
    idx = pd.Series(b.index, index=b.index)
    rf_ref = pd.read_csv(SAIDA / "tabela_escalas.csv")
    rf_ref = rf_ref[rf_ref.escala == "log"]

    reg = []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b, h, False)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        modelos = [("Floresta atual", Xs, list(Xs.columns), ok_s),
                   ("V1", XV, B.CASOS + B.SAZ, ok_v)]
        for rot, a0, a1 in JANELAS:
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            yobs = obs[te].to_numpy()
            for nome, X, atr, ok in modelos:
                tr = (b["ano"] < a0) & ok
                teto = float(np.expm1(y[tr].max()))
                rs, ms, pmax = [], [], []
                for s in SEMENTES:
                    m = xgb.XGBRegressor(random_state=s, **CONFIG)
                    m.fit(X.loc[tr, atr], y[tr])
                    p = np.clip(np.expm1(m.predict(X.loc[te, atr])), 0, None)
                    rs.append(rmse(yobs, p)); ms.append(mae(yobs, p)); pmax.append(p.max())
                r = rf_ref[(rf_ref.h == h) & (rf_ref.janela == rot) & (rf_ref.modelo == nome)].iloc[0]
                reg.append({"h": h, "janela": rot, "atributos": nome,
                            "RMSE_xgb": float(np.mean(rs)), "MAE_xgb": float(np.mean(ms)),
                            "RMSE_xgb_dp": float(np.std(rs)),
                            "RMSE_rf": float(r.RMSE), "MAE_rf": float(r.MAE),
                            "RMSE_persist": float(r.RMSE_persist),
                            "teto_treino": teto, "prev_max_xgb": float(np.max(pmax)),
                            "obs_max": float(yobs.max())})
                print(f"h={h} {rot:>9s} {nome:15s} XGB {np.mean(rs):6.2f} (dp {np.std(rs):.3f})"
                      f"  RF {r.RMSE:6.2f}  persist {r.RMSE_persist:6.2f}  "
                      f"prev máx {np.max(pmax):6.1f} / teto {teto:6.1f}", flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_xgboost.csv", index=False, float_format="%.4f")
    relatorio(t)


def relatorio(t):
    L = ["XGBOOST CONTRA A FLORESTA — 7 dobras (+ validação, secundária). Teste não usado.",
         f"Desvio-padrão máximo entre sementes (XGBoost): {t.RMSE_xgb_dp.max():.4f}", ""]
    dob = t[t.janela != "2022–2023"]
    R = []
    for nome in ("Floresta atual", "V1"):
        cel = []
        for h in HORIZONTES:
            g = dob[(dob.atributos == nome) & (dob.h == h)]
            d = np.log(g.RMSE_xgb / g.RMSE_rf)
            v = int((d < 0).sum())
            gan = float(((1 - g.RMSE_xgb / g.RMSE_rf) * 100).median())
            gm = float(((1 - g.MAE_xgb / g.MAE_rf) * 100).median())
            pw = wilcoxon(d).pvalue
            vp_x = int((g.RMSE_xgb < g.RMSE_persist).sum())
            vp_r = int((g.RMSE_rf < g.RMSE_persist).sum())
            ext = int((g.prev_max_xgb > g.teto_treino + 1e-9).sum())
            L.append(f"  {nome:15s} h={h}: XGB vence RF {v}/7, ganho RMSE mediano {gan:+.1f}%, "
                     f"Wilcoxon p={pw:.2f}, ganho MAE mediano {gm:+.1f}%; vence persistência: "
                     f"XGB {vp_x}/7, RF {vp_r}/7; dobras com previsão acima do teto: {ext}/7")
            cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(pw, 2),
                    f"{vp_x} de 7", f"{vp_r} de 7"]
        rot = "atual (10 atrib.)" if nome == "Floresta atual" else "V1 (6 atrib.)"
        R.append(f"{rot} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_xgb_resumo.tex").write_text("\n".join(R), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for rot in [j[0] for j in JANELAS]:
            if rot == "2022–2023":
                R.append(r"\midrule")
            g = t[(t.h == h) & (t.janela == rot)].set_index("atributos")
            cel = [br(g.RMSE_persist.iloc[0])]
            for nome in ("Floresta atual", "V1"):
                rf, xg = g.loc[nome, "RMSE_rf"], g.loc[nome, "RMSE_xgb"]
                cel += [(r"\textbf{%s}" if rf <= xg else "%s") % br(rf),
                        (r"\textbf{%s}" if xg < rf else "%s") % br(xg)]
            R.append(f"{rot.replace('–', '--')} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_xgb_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-xgboost.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_xgboost.csv"))
    else:
        main()
