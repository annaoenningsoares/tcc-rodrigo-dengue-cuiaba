# -*- coding: utf-8 -*-
"""
25_tabela_rmse_dobras.py — RMSE de todos os modelos, dobra a dobra e na
                           janela de validação, nas MESMAS semanas.

MODELOS
  Referências (sem ajuste algum):
    Persistência        ŷ_{t+h} = y_t
    Sazonal-ingênuo     ŷ_{t+h} = y_{t+h-52}
    Climatologia        ŷ_{t+h} = expm1( média de log(1+y) na mesma semana
                        do ano, só nos anos de treino )  — a versão ótima na
                        escala log, a mesma corrigida nos documentos (410,82)
  Florestas (5 sementes, 500 árvores, min_samples_leaf=2, max_features='sqrt'):
    Sem clima           10 atributos — a floresta reportada
    Com clima           16 atributos
    Âncora              10 atributos, alvo = log(1+y) − climatologia

JANELAS
  Sete dobras de origem móvel: para cada ano Y de 2017 a 2023, treina em
  todos os anos anteriores e avalia em Y (como nos scripts 21 e 22).
  Janela única: treina em 2014–2021, avalia em 2022–2023 — a validação da
  fase 5, onde saíram os números reportados.

MESMAS SEMANAS. Em cada janela, todos os seis modelos são avaliados no
mesmo conjunto de semanas (a interseção das linhas válidas). Cada floresta
é treinada nas suas próprias linhas de treino válidas, como na fase 5.
A climatologia (referência e âncora) é recalculada em cada janela só com
os anos de treino daquela janela — nenhum vazamento.

PROTOCOLO. Nenhum modelo é avaliado no teste (2024+). Como na fase 5, o
alvo das últimas semanas de 2023 é y_{t+h}, que cai nas primeiras h
semanas de 2024; o recorte é o mesmo que gerou os números reportados.

Saídas: tabela_rmse_dobras.csv, tabela_rmse_dobras.tex (tabela 1),
        tabela_rmse_janela.tex (tabela 2)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, "/mnt/user-data/outputs")
from importlib import import_module
F = import_module("05_floresta")          # montar_atributos, SEMENTES, HORIZONTES

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path("/home/claude")
# (rótulo, primeiro ano avaliado, último ano avaliado); treino = anos < primeiro
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
MODELOS = ["Persistência", "Sazonal-ingênuo", "Climatologia",
           "Floresta sem clima", "Floresta com clima", "Floresta âncora"]
REFS = MODELOS[:3]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def floresta(X, alvo, tr, te, ancora=None):
    """Média do RMSE nas 5 sementes, na escala de casos."""
    out = []
    for s in F.SEMENTES:
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                   max_features="sqrt", random_state=s,
                                   n_jobs=-1)
        rf.fit(X[tr], alvo[tr])
        p = rf.predict(X[te])
        if ancora is not None:
            p = p + ancora[te].to_numpy()
        out.append(np.clip(np.expm1(p), 0, None))
    return out


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    b["log_casos"] = np.log1p(b["casos_est"])
    cc = ["tempmed", "umidmed", "chuva_semana", "chuva_4s", "chuva_8s"]
    b[cc] = b[cc].interpolate(limit_direction="both")

    reg = []
    for h in F.HORIZONTES:
        Xs, y = F.montar_atributos(b, h, False)
        Xc, _ = F.montar_atributos(b, h, True)
        obs = b["casos_est"].shift(-h)
        persist = b["casos_est"]
        sazonal = b["casos_est"].shift(52 - h)
        ok_s = Xs.notna().all(axis=1) & y.notna()
        ok_c = Xc.notna().all(axis=1) & y.notna()

        for rot, a0, a1 in JANELAS:
            i_tr = b["ano"] < a0
            i_te = (b["ano"] >= a0) & (b["ano"] <= a1)

            # climatologia só com os anos de treino desta janela
            tab = b.loc[i_tr].groupby("semana")["log_casos"].mean()
            clim = b["semana"].map(tab).fillna(float(b.loc[i_tr, "log_casos"].mean()))
            clim_alvo = clim.shift(-h)              # semana PREVISTA, t+h

            te = i_te & ok_s & ok_c & obs.notna() & sazonal.notna() & clim_alvo.notna()
            yobs = obs[te].to_numpy()
            linha = {"h": h, "janela": rot, "n_semanas": int(te.sum()),
                     "n_treino": int((i_tr & ok_s).sum()),
                     "pico": float(yobs.max())}

            linha["Persistência"] = rmse(yobs, persist[te].to_numpy())
            linha["Sazonal-ingênuo"] = rmse(yobs, sazonal[te].to_numpy())
            linha["Climatologia"] = rmse(yobs, np.expm1(clim_alvo[te].to_numpy()))

            for nome, X, alvo, anc, ok in (
                    ("Floresta sem clima", Xs, y, None, ok_s),
                    ("Floresta com clima", Xc, y, None, ok_c),
                    ("Floresta âncora", Xs, y - clim_alvo, clim_alvo,
                     ok_s & clim_alvo.notna())):
                ps = floresta(X, alvo, i_tr & ok, te, anc)
                rs = [rmse(yobs, p) for p in ps]
                linha[nome] = float(np.mean(rs))
                linha[nome + " dp"] = float(np.std(rs))
            reg.append(linha)
            print(f"h={h} {rot:>9s} n={linha['n_semanas']:3d}  " +
                  "  ".join(f"{linha[m]:7.2f}" for m in MODELOS), flush=True)

    t = pd.DataFrame(reg)
    t.to_csv(SAIDA / "tabela_rmse_dobras.csv", index=False, float_format="%.4f")

    # ---- resumo: quem vence a melhor referência, dobra a dobra -------------
    print("\nVITÓRIAS SOBRE A MELHOR REFERÊNCIA DA DOBRA (só as 7 dobras)")
    for h in F.HORIZONTES:
        g = t[(t.h == h) & (t.janela != "2022–2023")]
        melhor_ref = g[REFS].min(axis=1)
        for m in MODELOS[3:]:
            print(f"  h={h} {m:20s} {(g[m] < melhor_ref).sum()} de {len(g)}")
        venc = g[MODELOS].idxmin(axis=1).value_counts()
        print(f"  h={h} menor RMSE da dobra: " +
              ", ".join(f"{k} {v}" for k, v in venc.items()))

    # ---- LaTeX: tabela 1 (dobras) e tabela 2 (janela única) ------------------
    def f(x):
        return f"{x:.2f}".replace(".", "{,}")

    curto = ["Persist.", "Sazonal", "Climat.", "Sem clima", "Com clima", "Âncora"]
    L = [r"\begin{tabular}{c l r rrr rrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Referências} & "
         r"\multicolumn{3}{c}{Florestas} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         "$h$ & Dobra & Pico & " + " & ".join(curto) + r" \\", r"\midrule"]
    for h in F.HORIZONTES:
        g = t[(t.h == h) & (t.janela != "2022–2023")]
        for k, (_, r) in enumerate(g.iterrows()):
            v = [r[m] for m in MODELOS]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % f(x) for x in v]
            L.append((rf"\multirow{{7}}{{*}}{{{h}}}" if k == 0 else "")
                     + f" & {r['janela']} & {r['pico']:.0f} & " + " & ".join(cel) + r" \\")
        if h != F.HORIZONTES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (SAIDA / "tabela_rmse_dobras.tex").write_text("\n".join(L), encoding="utf-8")

    w = t[t.janela == "2022–2023"].set_index("h")
    L = [r"\begin{tabular}{l l rr}", r"\toprule",
         r" & Modelo & $h=1$ & $h=4$ \\", r"\midrule"]
    for k, m in enumerate(MODELOS):
        if k == 3:
            L.append(r"\midrule")
        grupo = ("Referências" if k == 0 else "Florestas" if k == 3 else "")
        cel = []
        for h in F.HORIZONTES:
            x = w.loc[h, m]
            txt = f(x) + (rf" $\pm$ {f(w.loc[h, m + ' dp'])}" if k >= 3 else "")
            cel.append(rf"\textbf{{{txt}}}" if x == w.loc[h, MODELOS].min() else txt)
        L.append(f"{grupo} & {m} & " + " & ".join(cel) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (SAIDA / "tabela_rmse_janela.tex").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
