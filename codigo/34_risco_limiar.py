# -*- coding: utf-8 -*-
"""
34_risco_limiar.py — probabilidade de a semana t+h passar de um limiar alto.

Segue `protocolo-risco-limiar.md`, registrado em 21/10/2026 antes desta
execução.

  * evento: y(t+h) > L, com L = percentil 75 dos casos semanais nos anos de
    treino de cada janela;
  * modelos: persistência (0/1), frequência histórica da semana do ano,
    floresta de classificação (atributos atuais e de V1), combinação
    0,5·floresta V1 + 0,5·persistência;
  * florestas: 500 árvores, min_samples_leaf=2, max_features='sqrt',
    sementes 42–46, probabilidade = média das cinco;
  * métrica principal: escore de Brier por dobra; secundárias (somadas nas
    sete dobras, alarme se p ≥ 0,5): eventos detectados, alarmes falsos,
    cruzamentos antecipados (y_t ≤ L e y_{t+h} > L);
  * sete dobras de origem móvel + janela de validação (secundária), mesmas
    linhas e semanas dos scripts 25, 27 e 30; o teste NÃO é usado.

"Ganho" no Brier = diferença absoluta (Brier da referência − Brier do
modelo); positivo = modelo melhor. (Uma razão não serve: a persistência
tem Brier 0 nos anos sem nenhuma semana acima do limiar.)

Saídas: tabela_risco.csv, tab_risco_*.tex, resumo-risco.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
F = import_module("05_floresta")
B = import_module("27_floresta_clima_biologico")

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
SEMENTES = [42, 43, 44, 45, 46]
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
MODELOS = ["Persistência", "Frequência histórica", "Floresta (atual)",
           "Floresta (V1)", "Combinação"]


def br(x, d=3):
    return f"{x:.{d}f}".replace(".", "{,}")


def prob_floresta(X, ybin, tr, te):
    ps = []
    for s in SEMENTES:
        rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                    max_features="sqrt", random_state=s,
                                    n_jobs=-1).fit(X[tr], ybin[tr])
        pr = rf.predict_proba(X[te])
        ps.append(pr[:, list(rf.classes_).index(1)] if 1 in rf.classes_
                  else np.zeros(int(te.sum())))
    return np.mean(ps, axis=0)


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    XV, *_ = B.construir_atributos(b)
    idx = pd.Series(b.index, index=b.index)

    reg = []
    for h in HORIZONTES:
        y = b["log_casos"].shift(-h)
        obs = b["casos_est"].shift(-h)
        Xs, _ = F.montar_atributos(b, h, False)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_v = (idx >= 7) & y.notna() & XV[B.CASOS + B.SAZ + B.CLIMA].notna().all(axis=1)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        for rot, a0, a1 in JANELAS:
            i_tr = b["ano"] < a0
            L = float(np.percentile(b.loc[i_tr, "casos_est"], 75))
            evento = (obs > L).astype(float)                  # y(t+h) > L
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            o = evento[te].to_numpy()
            yt = b.loc[te, "casos_est"].to_numpy()

            p = {}
            p["Persistência"] = (yt > L).astype(float)
            freq = (b.loc[i_tr, "casos_est"] > L).groupby(b.loc[i_tr, "semana"]).mean()
            sem_alvo = b["semana"].shift(-h)
            p["Frequência histórica"] = sem_alvo[te].map(freq).fillna(
                float((b.loc[i_tr, "casos_est"] > L).mean())).to_numpy()
            p["Floresta (atual)"] = prob_floresta(Xs, evento, i_tr & ok_s, te)
            p["Floresta (V1)"] = prob_floresta(XV[B.CASOS + B.SAZ], evento, i_tr & ok_v, te)
            p["Combinação"] = 0.5 * p["Floresta (V1)"] + 0.5 * p["Persistência"]

            cruz = (yt <= L) & (o == 1)
            for m in MODELOS:
                alarme = p[m] >= 0.5
                reg.append({"h": h, "janela": rot, "L": L, "modelo": m,
                            "n": len(o), "eventos": int(o.sum()),
                            "brier": float(np.mean((p[m] - o) ** 2)),
                            "detectados": int((alarme & (o == 1)).sum()),
                            "alarmes_falsos": int((alarme & (o == 0)).sum()),
                            "cruzamentos": int(cruz.sum()),
                            "cruz_antecipados": int((alarme & cruz).sum())})
            print(f"h={h} {rot:>9s} L={L:5.1f} eventos {int(o.sum()):3d} cruzamentos "
                  f"{int(cruz.sum()):2d} | " + "  ".join(
                      f"{m.split()[0][:5]}{'-' + m.split('(')[1][:-1] if '(' in m else ''} "
                      f"{np.mean((p[m] - o) ** 2):.3f}" for m in MODELOS), flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_risco.csv", index=False, float_format="%.5f")
    relatorio(t)


def relatorio(t):
    L_ = ["RISCO DE PASSAR DO LIMIAR (P75 do treino) — 7 dobras. Teste não usado.", ""]
    dob = t[t.janela != "2022–2023"]
    R = []
    for m in MODELOS[2:]:
        for ref in ("Persistência", "Frequência histórica"):
            cel = []
            for h in HORIZONTES:
                a = dob[(dob.modelo == m) & (dob.h == h)].set_index("janela").brier
                r = dob[(dob.modelo == ref) & (dob.h == h)].set_index("janela").brier
                d = r - a                                   # positivo = modelo melhor
                v = int((d > 0).sum())
                med = float(d.median())
                try:
                    pw = wilcoxon(d).pvalue
                except ValueError:
                    pw = np.nan
                L_.append(f"  h={h} {m:20s} contra {ref:20s}: vence {v}/7, "
                          f"ganho mediano no Brier {med:+.4f}, Wilcoxon p={pw:.3f}")
                cel += [f"{v} de 7", f"${med:+.3f}$".replace(".", "{,}"), br(pw, 2)]
            R.append(f"{m} & {ref.lower()} & " + " & ".join(cel) + r" \\")
        if m != MODELOS[-1]:
            R.append(r"\addlinespace")
    (SAIDA / "tab_risco_resumo.tex").write_text("\n".join(R), encoding="utf-8")

    L_ += ["", "SECUNDÁRIAS, somadas nas 7 dobras (alarme se p ≥ 0,5)"]
    S = []
    for m in MODELOS:
        cel = []
        for h in HORIZONTES:
            g = dob[(dob.modelo == m) & (dob.h == h)]
            ev, de, fa = g.eventos.sum(), g.detectados.sum(), g.alarmes_falsos.sum()
            cz, ca = g.cruzamentos.sum(), g.cruz_antecipados.sum()
            L_.append(f"  h={h} {m:20s} detectados {de}/{ev}  alarmes falsos {fa}  "
                      f"cruzamentos antecipados {ca}/{cz}  Brier médio {g.brier.mean():.4f}")
            cel += [f"{de} de {ev}", f"{fa}", f"{ca} de {cz}", br(g.brier.mean(), 3)]
        S.append(f"{m} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_risco_secundarias.tex").write_text("\n".join(S), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for rot in [j[0] for j in JANELAS]:
            if rot == "2022–2023":
                R.append(r"\midrule")
            g = t[(t.h == h) & (t.janela == rot)].set_index("modelo")
            v = [g.loc[m, "brier"] for m in MODELOS]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{rot.replace('–', '--')} & {g.L.iloc[0]:.0f} & {int(g.eventos.iloc[0])} & "
                     + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_risco_h{h}.tex").write_text("\n".join(R), encoding="utf-8")

    txt = "\n".join(L_)
    (SAIDA / "resumo-risco.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if "--so-relatorio" in sys.argv:
        relatorio(pd.read_csv(SAIDA / "tabela_risco.csv"))
    else:
        main()
