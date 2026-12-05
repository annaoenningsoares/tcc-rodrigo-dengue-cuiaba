# -*- coding: utf-8 -*-
"""
30_escalas_alvo.py — a escala do alvo da floresta importa?

Segue `protocolo-escalas.md`, registrado em 21/10/2026 antes desta execução.

Modelos: floresta atual (10 atributos, script 05) e V1 (6 atributos,
script 27). Quatro escalas do alvo:
  log            alvo log(1+y); volta e^p − 1                (a atual)
  log corrigido  mesmo ajuste; volta (1+ŷ) = e^p · média(e^r), r = resíduos
                 out-of-bag em log do treino (Duan, como no script 17)
  raiz           alvo √y; volta p², sem correção
  Poisson        alvo y; criterion="poisson"; previsão já em casos

Janelas: sete dobras de origem móvel (2017–2023) e a janela de validação
(secundária), com as mesmas linhas de treino e semanas avaliadas dos scripts
25 e 27. RMSE e MAE em casos, média das 5 sementes por janela.
O conjunto de teste (2024+) NÃO é usado.

Conferência: a escala log deve reproduzir os RMSE de tabela_clima_biologico.csv
("Floresta sem clima" e "V1") na segunda casa decimal.

Saídas: tabela_escalas.csv, tab_escalas_*.tex, resumo-escalas.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
ESCALAS = ["log", "log corrigido", "raiz", "Poisson"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def ajusta_e_preve(Xtr, ytr_casos, Xte, semente):
    """Devolve as previsões (em casos) das quatro escalas para uma semente."""
    out = {}
    kw = dict(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
              random_state=semente, n_jobs=-1)
    # log e log corrigido: o mesmo ajuste
    zl = np.log1p(ytr_casos)
    rf = RandomForestRegressor(oob_score=True, **kw).fit(Xtr, zl)
    p = rf.predict(Xte)
    out["log"] = np.expm1(p)
    r = zl - rf.oob_prediction_                    # resíduos out-of-bag, em log
    out["log corrigido"] = np.exp(p) * np.mean(np.exp(r)) - 1
    # raiz
    rf = RandomForestRegressor(**kw).fit(Xtr, np.sqrt(ytr_casos))
    out["raiz"] = rf.predict(Xte) ** 2
    # Poisson
    rf = RandomForestRegressor(criterion="poisson", **kw).fit(Xtr, ytr_casos)
    out["Poisson"] = rf.predict(Xte)
    return {k: np.clip(v, 0, None) for k, v in out.items()}


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)            # padrão das dobras (clima até 2023)
    idx = pd.Series(b.index, index=b.index)

    ref = pd.read_csv(SAIDA / "tabela_clima_biologico.csv")
    reg = []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b, h, False)
        ok_s = Xs.notna().all(axis=1) & y.notna()                      # script 25
        ok_v = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)  # 27
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        modelos = [("Floresta atual", Xs, list(Xs.columns), ok_s, "Floresta sem clima"),
                   ("V1", XV, B.CASOS + B.SAZ, ok_v, "V1")]
        for rot, a0, a1 in JANELAS:
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            yobs = obs[te].to_numpy()
            r_ref = ref[(ref.h == h) & (ref.janela == rot)].iloc[0]
            assert int(te.sum()) == r_ref.n_semanas
            for nome, X, atr, ok, col_ref in modelos:
                tr = (b["ano"] < a0) & ok
                ytr = np.expm1(y[tr].to_numpy())          # alvo em casos
                res = {e: ([], []) for e in ESCALAS}
                for s in SEMENTES:
                    pr = ajusta_e_preve(X.loc[tr, atr], ytr, X.loc[te, atr], s)
                    for e in ESCALAS:
                        res[e][0].append(rmse(yobs, pr[e]))
                        res[e][1].append(mae(yobs, pr[e]))
                for e in ESCALAS:
                    reg.append({"h": h, "janela": rot, "modelo": nome, "escala": e,
                                "RMSE": float(np.mean(res[e][0])),
                                "MAE": float(np.mean(res[e][1])),
                                "RMSE_dp": float(np.std(res[e][0])),
                                "RMSE_persist": float(r_ref["Persistência"]),
                                "RMSE_ref_log": float(r_ref[col_ref])})
                lg = float(np.mean(res["log"][0]))
                print(f"h={h} {rot:>9s} {nome:15s} log {lg:6.2f} (ref {r_ref[col_ref]:6.2f})  "
                      + "  ".join(f"{e} {np.mean(res[e][0]):6.2f}" for e in ESCALAS[1:]),
                      flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_escalas.csv", index=False, float_format="%.4f")
    relatorio(t)


def relatorio(t):
    L = ["ESCALA DO ALVO — 7 dobras (+ validação, secundária). Teste não usado.", ""]
    lg = t[t.escala == "log"]
    dif = (lg.RMSE.round(2) - lg.RMSE_ref_log.round(2)).abs().max()
    L.append(f"Conferência: maior diferença entre a escala log e o já reportado = {dif:.3f} "
             + ("-> OK" if dif <= 0.011 else "-> FALHOU"))

    dob = t[t.janela != "2022–2023"]
    linhas_tex = []
    for nome in ("Floresta atual", "V1"):
        L += ["", nome]
        for e in ESCALAS[1:]:
            cel = []
            for h in HORIZONTES:
                a = dob[(dob.modelo == nome) & (dob.escala == e) & (dob.h == h)].set_index("janela")
                b0 = dob[(dob.modelo == nome) & (dob.escala == "log") & (dob.h == h)].set_index("janela")
                d = np.log(a.RMSE / b0.RMSE)
                v = int((d < 0).sum())
                gan = float(((1 - a.RMSE / b0.RMSE) * 100).median())
                pw = wilcoxon(d).pvalue
                gm = float(((1 - a.MAE / b0.MAE) * 100).median())
                vp = int((a.RMSE < a.RMSE_persist).sum())
                L.append(f"  h={h} {e:14s} vence log {v}/7  ganho RMSE mediano {gan:+5.1f}%  "
                         f"Wilcoxon p={pw:.2f}  ganho MAE mediano {gm:+5.1f}%  "
                         f"vence persistência {vp}/7")
                cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}").replace("-", "-"), br(pw, 2), f"{vp} de 7"]
            linhas_tex.append(f"{nome} & {e} & " + " & ".join(cel) + r" \\")
        b0 = dob[(dob.modelo == nome) & (dob.escala == "log")]
        cel = []
        for h in HORIZONTES:
            vp = int((b0[b0.h == h].RMSE < b0[b0.h == h].RMSE_persist).sum())
            cel += ["---", "---", "---", f"{vp} de 7"]
        linhas_tex.insert(len(linhas_tex) - 3, f"{nome} & log (atual) & " + " & ".join(cel) + r" \\")
        linhas_tex.append(r"\midrule" if nome == "Floresta atual" else "")
    (SAIDA / "tab_escalas_resumo.tex").write_text("\n".join(linhas_tex), encoding="utf-8")

    # tabela por dobra (RMSE), uma por horizonte
    for h in HORIZONTES:
        R = []
        g = t[t.h == h]
        for rot in [j[0] for j in JANELAS]:
            if rot == "2022–2023":
                R.append(r"\midrule")
            gg = g[g.janela == rot]
            per = gg.RMSE_persist.iloc[0]
            cel = [br(per)]
            for nome in ("Floresta atual", "V1"):
                v = [float(gg[(gg.modelo == nome) & (gg.escala == e)].RMSE.iloc[0]) for e in ESCALAS]
                cel += [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{rot.replace('–', '--')} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_escalas_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-escalas.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_escalas.csv"))
    else:
        main()
