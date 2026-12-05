# -*- coding: utf-8 -*-
"""
33_combinacao.py — média simples entre floresta e persistência.

Segue `protocolo-combinacao.md`, registrado em 21/10/2026 antes desta
execução.

  ŷ_comb = 0,5 · ŷ_floresta + 0,5 · y_t   (peso fixado a priori)

Florestas: atual (10 atributos) e V1 (6), escala log, configuração de
sempre, sementes 42–46; combinação semente a semente. Sete dobras de
origem móvel + janela de validação (secundária), nas mesmas linhas e
semanas dos scripts 25, 27 e 30. Pesos 0,25 e 0,75 só como sensibilidade.
O teste (2024+) NÃO é usado.

Saídas: tabela_combinacao.csv, tab_comb_*.tex, resumo-combinacao.txt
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
PESOS = [0.5, 0.25, 0.75]          # 0,5 = principal; os demais, sensibilidade


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)
    idx = pd.Series(b.index, index=b.index)
    ref = pd.read_csv(SAIDA / "tabela_escalas.csv")
    ref = ref[ref.escala == "log"]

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
            per = b.loc[te, "casos_est"].to_numpy()
            for nome, X, atr, ok in modelos:
                tr = (b["ano"] < a0) & ok
                res = {k: ([], []) for k in ["floresta"] + [f"w{w}" for w in PESOS]}
                for s in SEMENTES:
                    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                               max_features="sqrt", random_state=s,
                                               n_jobs=-1).fit(X.loc[tr, atr], y[tr])
                    pf = np.clip(np.expm1(rf.predict(X.loc[te, atr])), 0, None)
                    res["floresta"][0].append(rmse(yobs, pf)); res["floresta"][1].append(mae(yobs, pf))
                    for w in PESOS:
                        pc = w * pf + (1 - w) * per
                        res[f"w{w}"][0].append(rmse(yobs, pc)); res[f"w{w}"][1].append(mae(yobs, pc))
                r = ref[(ref.h == h) & (ref.janela == rot) & (ref.modelo == nome)].iloc[0]
                linha = {"h": h, "janela": rot, "floresta_de": nome,
                         "RMSE_persist": rmse(yobs, per), "MAE_persist": mae(yobs, per),
                         "RMSE_ref_script30": float(r.RMSE)}
                for k, (rs, ms) in res.items():
                    linha[f"RMSE_{k}"] = float(np.mean(rs))
                    linha[f"MAE_{k}"] = float(np.mean(ms))
                reg.append(linha)
                print(f"h={h} {rot:>9s} {nome:15s} persist {linha['RMSE_persist']:6.2f}  "
                      f"floresta {linha['RMSE_floresta']:6.2f} (ref {r.RMSE:6.2f})  "
                      f"comb 0,5 {linha['RMSE_w0.5']:6.2f}  0,25 {linha['RMSE_w0.25']:6.2f}  "
                      f"0,75 {linha['RMSE_w0.75']:6.2f}", flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_combinacao.csv", index=False, float_format="%.4f")
    relatorio(t)


def relatorio(t):
    L = ["COMBINAÇÃO 0,5·floresta + 0,5·persistência — 7 dobras. Teste não usado."]
    dif = (t.RMSE_floresta.round(2) - t.RMSE_ref_script30.round(2)).abs().max()
    L += [f"Conferência (floresta sozinha × script 30): maior diferença {dif:.3f} "
          + ("-> OK" if dif <= 0.011 else "-> FALHOU"), ""]
    dob = t[t.janela != "2022–2023"]
    R = []
    for nome in ("Floresta atual", "V1"):
        for alvo, col in (("persistência", "RMSE_persist"), ("floresta sozinha", "RMSE_floresta")):
            cel = []
            for h in HORIZONTES:
                g = dob[(dob.floresta_de == nome) & (dob.h == h)]
                d = np.log(g["RMSE_w0.5"] / g[col])
                v = int((d < 0).sum())
                gan = float(((1 - g["RMSE_w0.5"] / g[col]) * 100).median())
                pw = wilcoxon(d).pvalue
                gm = float(((1 - g["MAE_w0.5"] / g[col.replace("RMSE", "MAE")]) * 100).median())
                L.append(f"  {nome:15s} h={h}: combinação contra {alvo:16s} vence {v}/7, "
                         f"ganho RMSE mediano {gan:+.1f}%, Wilcoxon p={pw:.3f}, "
                         f"ganho MAE mediano {gm:+.1f}%")
                cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(pw, 3)]
            R.append(f"{nome} & {alvo} & " + " & ".join(cel) + r" \\")
        R.append(r"\midrule" if nome == "Floresta atual" else "")
    (SAIDA / "tab_comb_resumo.tex").write_text("\n".join(R), encoding="utf-8")

    L += ["", "SENSIBILIDADE AO PESO (não decide nada): vitórias contra a persistência"]
    S = []
    for nome in ("Floresta atual", "V1"):
        for w in PESOS:
            cel = []
            for h in HORIZONTES:
                g = dob[(dob.floresta_de == nome) & (dob.h == h)]
                v = int((g[f"RMSE_w{w}"] < g.RMSE_persist).sum())
                vf = int((g[f"RMSE_w{w}"] < g.RMSE_floresta).sum())
                gan = float(((1 - g[f"RMSE_w{w}"] / g.RMSE_persist) * 100).median())
                cel += [f"{v} de 7", f"{vf} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}")]
                L.append(f"  {nome:15s} peso {w:.2f} h={h}: vence persistência {v}/7, "
                         f"vence floresta {vf}/7, ganho mediano sobre a persistência {gan:+.1f}%")
            S.append(f"{nome} & {str(w).replace('.', '{,}')} & " + " & ".join(cel) + r" \\")
        S.append(r"\midrule" if nome == "Floresta atual" else "")
    (SAIDA / "tab_comb_sens.tex").write_text("\n".join(S), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for rot in [j[0] for j in JANELAS]:
            if rot == "2022–2023":
                R.append(r"\midrule")
            g = t[(t.h == h) & (t.janela == rot)].set_index("floresta_de")
            v = [g.RMSE_persist.iloc[0],
                 g.loc["Floresta atual", "RMSE_floresta"], g.loc["Floresta atual", "RMSE_w0.5"],
                 g.loc["V1", "RMSE_floresta"], g.loc["V1", "RMSE_w0.5"]]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{rot.replace('–', '--')} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_comb_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    # robustez: quanto cada um fica acima do melhor entre persistência e floresta
    L += ["", "ROBUSTEZ: maior excesso, nas 7 dobras, sobre o melhor entre persistência e floresta"]
    Rb = []
    for nome in ("Floresta atual", "V1"):
        cel = []
        for h in HORIZONTES:
            g = dob[(dob.floresta_de == nome) & (dob.h == h)]
            best = g[["RMSE_persist", "RMSE_floresta"]].min(axis=1)
            ex = {k: float(((g[c] / best - 1) * 100).max())
                  for k, c in (("persist", "RMSE_persist"), ("floresta", "RMSE_floresta"),
                               ("comb", "RMSE_w0.5"))}
            L.append(f"  {nome:15s} h={h}: persistência {ex['persist']:.1f}%  floresta "
                     f"{ex['floresta']:.1f}%  combinação {ex['comb']:.1f}%")
            mn = min(ex.values())
            cel += [((r"\textbf{%s}" if ex[k] == mn else "%s")
                     % f"{ex[k]:.1f}\\%").replace(".", "{,}")
                    for k in ("persist", "floresta", "comb")]
        Rb.append(f"{nome} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_comb_robustez.tex").write_text("\n".join(Rb), encoding="utf-8")

    txt = "\n".join(L)
    (SAIDA / "resumo-combinacao.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_combinacao.csv"))
    else:
        main()
