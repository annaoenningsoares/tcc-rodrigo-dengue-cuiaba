# -*- coding: utf-8 -*-
"""
36_sir_dobras.py — SIR sazonal avaliado nas sete dobras de origem móvel.

Segue `protocolo-sir-dobras.md`, registrado em 22/10/2026 antes desta execução.

  * modelo e ajuste congelados: as funções `incidencia`, `ajustar_sir`,
    LIMITES e PARTIDAS vêm do script 07 (fase 7), sem alteração;
  * dobra Y (2017–2023): ajuste em 2014..Y−1, N = população média desses anos,
    integração desde a 1ª semana de 2014 e projeção livre sobre Y;
    previsão de t+h = incidência do modelo em t+h;
  * janela 2022–2023 (ajuste 2014–2021) como secundária e como conferência
    contra a fase 6 (SQR 229,19);
  * mesmas semanas dos scripts 33 e 34; o teste (2024+) NÃO é lido.

Determinístico (sem sementes: mínimos quadrados a partir de partidas fixas).

Saídas: tabela_sir_dobras.csv, parametros_sir_dobras.csv, tab_sirdob_*.tex,
        sir-dobras.pdf (figura), resumo-sir-dobras.txt
"""

import sys
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, "/mnt/user-data/outputs")
S7 = import_module("07_avaliacao_final")        # SIR da fase 7, congelado

ENTRADA = Path("/mnt/user-data/outputs/base_completa.csv")
SAIDA = Path(__file__).resolve().parent
HORIZONTES = (1, 4)
JANELAS = [(str(Y), Y, Y) for Y in range(2017, 2024)] + [("2022–2023", 2022, 2023)]
SQR_FASE6 = 229.19
REFS = ["Climatologia", "Sazonal-ingênuo", "Persistência", "Floresta atual", "V1"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def br(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def main():
    b = pd.read_csv(ENTRADA, parse_dates=["data_iniSE"]).sort_values("SE")
    b = b.reset_index(drop=True)
    b = b[b["SE"] // 100 <= 2024].reset_index(drop=True)   # só o necessário p/ alvos de dez/2023
    b["ano"] = b["SE"] // 100
    b["semana"] = b["SE"] % 100
    y = b["casos_est"].to_numpy(float)
    idx = pd.Series(b.index, index=b.index)
    dob = pd.read_csv(SAIDA / "tabela_rmse_dobras.csv")
    esc = pd.read_csv(SAIDA / "tabela_escalas.csv")
    esc = esc[esc.escala == "log"]

    # ---- ajuste do SIR por janela (uma vez por janela, vale para h=1 e h=4)
    sir, par = {}, []
    for rot, a0, a1 in JANELAS:
        i_tr = (b["ano"] < a0).to_numpy()
        N = float(b.loc[i_tr, "pop"].mean())
        tent = S7.ajustar_sir(y[i_tr], N)
        m = tent[0]
        inc = S7.incidencia(m["x"], len(b), N)
        sir[rot] = pd.Series(inc, index=b.index)
        fronteira = [n for n, v, lo, hi in zip(["beta0", "beta1", "phi", "S0", "I0"], m["x"],
                                               S7.LIMITES[0], S7.LIMITES[1])
                     if abs(v - hi) < 1e-4 * max(1, abs(hi)) or abs(v - lo) < 1e-4 * max(1, abs(lo))]
        aval = ((b["ano"] >= a0) & (b["ano"] <= a1)).to_numpy()
        par.append({"janela": rot, "anos_ajuste": f"2014–{a0-1}", "partida": m["partida"],
                    "SQR": m["sqr"], "beta0": m["x"][0], "beta1": m["x"][1], "phi": m["x"][2],
                    "S0": m["x"][3], "I0": m["x"][4], "R0": m["x"][0] / (S7.GAMMA + S7.MU),
                    "fronteira": ",".join(fronteira), "pico_sir": float(inc[aval].max()),
                    "pico_obs": float(y[aval].max()),
                    "segunda_SQR": tent[1]["sqr"] if len(tent) > 1 else np.nan})
        print(f"{rot:>9s}: SQR {m['sqr']:8.2f} ({m['partida']})  R0 {par[-1]['R0']:.3f}  "
              f"S0 {m['x'][3]:.3f}  pico SIR {par[-1]['pico_sir']:6.1f} obs {par[-1]['pico_obs']:6.1f}"
              f"  {('FRONTEIRA: ' + par[-1]['fronteira']) if fronteira else ''}", flush=True)
    P = pd.DataFrame(par)
    P.to_csv(SAIDA / "parametros_sir_dobras.csv", index=False, float_format="%.6g")

    # ---- avaliação ---------------------------------------------------------
    reg = []
    for h in HORIZONTES:
        obs = b["casos_est"].shift(-h)
        ok_te = (idx >= max(7, 10, 52 - h)) & obs.notna()
        for rot, a0, a1 in JANELAS:
            te = (b["ano"] >= a0) & (b["ano"] <= a1) & ok_te
            i_tr = b["ano"] < a0
            yo = obs[te].to_numpy()
            tab = np.log1p(b.loc[i_tr, "casos_est"]).groupby(b.loc[i_tr, "semana"]).mean()
            clim = np.expm1(b["semana"].shift(-h)[te].map(tab).fillna(
                float(np.log1p(b.loc[i_tr, "casos_est"]).mean())).to_numpy())
            prev = {"SIR sazonal": sir[rot].shift(-h)[te].to_numpy(),
                    "Persistência": b.loc[te, "casos_est"].to_numpy(),
                    "Climatologia (recalc.)": clim}
            linha = {"h": h, "janela": rot, "n": int(te.sum())}
            for k, p in prev.items():
                linha[f"RMSE_{k}"] = rmse(yo, p)
                linha[f"MAE_{k}"] = mae(yo, p)
            d = dob[(dob.h == h) & (dob.janela == rot)].iloc[0]
            for k in ("Climatologia", "Sazonal-ingênuo"):
                linha[f"RMSE_{k}"] = float(d[k])
            linha["RMSE_Persistência_tab"] = float(d["Persistência"])
            for k in ("Floresta atual", "V1"):
                linha[f"RMSE_{k}"] = float(esc[(esc.h == h) & (esc.janela == rot)
                                               & (esc.modelo == k)].RMSE.iloc[0])
            reg.append(linha)
    T = pd.DataFrame(reg)
    T.to_csv(SAIDA / "tabela_sir_dobras.csv", index=False, float_format="%.4f")
    relatorio(T, P, b, sir)


def relatorio(T, P, b, sir):
    L = ["SIR SAZONAL NAS SETE DOBRAS — projeção livre, reajuste por dobra. Teste não usado.", ""]
    dp = (T["RMSE_Persistência"].round(2) - T["RMSE_Persistência_tab"].round(2)).abs().max()
    s6 = float(P.loc[P.janela == "2022–2023", "SQR"].iloc[0])
    dc = (T["RMSE_Climatologia (recalc.)"] - T["RMSE_Climatologia"]).abs().max()
    ok = dp <= 0.011 and abs(s6 - SQR_FASE6) <= 0.05
    L += [f"Conferência: persistência × tabela_rmse_dobras, maior diferença {dp:.3f}; "
          f"SQR 2014–2021 = {s6:.2f} (fase 6: {SQR_FASE6}) -> " + ("OK" if ok else "FALHOU"),
          f"(informativo) climatologia recalculada × tabela: maior diferença {dc:.3f}", ""]
    if not ok:
        print("\n".join(L)); sys.exit("Conferência falhou: execução interrompida.")

    L.append("AJUSTE POR DOBRA")
    for _, r in P.iterrows():
        L.append(f"  {r.janela:>9s} ({r.anos_ajuste}): partida {r.partida:20s} SQR {r.SQR:8.2f} "
                 f"(2ª melhor {r.segunda_SQR:8.2f})  beta0 {r.beta0:.3f} beta1 {r.beta1:.3f} "
                 f"phi {r.phi:6.2f} S0 {r.S0:.3f}  R0 {r.R0:.3f}  pico SIR {r.pico_sir:6.1f} "
                 f"obs {r.pico_obs:6.1f}" + (f"  FRONTEIRA {r.fronteira}" if isinstance(r.fronteira, str) and r.fronteira else ""))

    D = T[T.janela != "2022–2023"]
    L += ["", "RMSE POR DOBRA"]
    for h in HORIZONTES:
        L.append(f"  h={h}  " + "".join(f"{c:>15s}" for c in ["SIR"] + REFS))
        for _, r in T[T.h == h].iterrows():
            L.append(f"  {r.janela:>9s}" + f"{r['RMSE_SIR sazonal']:15.2f}"
                     + "".join(f"{r['RMSE_' + k]:15.2f}" for k in REFS))

    L += ["", "SIR CONTRA CADA REFERÊNCIA (7 dobras): vitórias, ganho mediano de RMSE "
          "(positivo = SIR melhor), Wilcoxon"]
    R = []
    for k in REFS:
        cel = []
        for h in HORIZONTES:
            g = D[D.h == h]
            d = np.log(g["RMSE_SIR sazonal"] / g["RMSE_" + k])
            v = int((d < 0).sum())
            gan = float(((1 - g["RMSE_SIR sazonal"] / g["RMSE_" + k]) * 100).median())
            pw = wilcoxon(d).pvalue
            L.append(f"  h={h} contra {k:15s}: vence {v}/7, ganho mediano {gan:+6.1f}%, p={pw:.3f}")
            cel += [f"{v} de 7", f"${gan:+.1f}\\%$".replace(".", "{,}"), br(pw, 3)]
        R.append(f"{k} & " + " & ".join(cel) + r" \\")
    (SAIDA / "tab_sirdob_resumo.tex").write_text("\n".join(R), encoding="utf-8")

    for h in HORIZONTES:
        R = []
        for _, r in T[T.h == h].iterrows():
            if r.janela == "2022–2023":
                R.append(r"\midrule")
            v = [r["RMSE_SIR sazonal"]] + [r["RMSE_" + k] for k in REFS]
            cel = [(r"\textbf{%s}" if x == min(v) else "%s") % br(x) for x in v]
            R.append(f"{r.janela.replace('–', '--')} & " + " & ".join(cel) + r" \\")
        (SAIDA / f"tab_sirdob_h{h}.tex").write_text("\n".join(R), encoding="utf-8")
    R = []
    for _, r in P.iterrows():
        R.append(f"{r.janela.replace('–', '--')} & {r.anos_ajuste.replace('–', '--')} & "
                 f"{br(r.beta0, 3)} & {br(r.beta1, 3)} & {br(r.phi, 1)} & {br(r.S0, 3)} & "
                 f"{br(r.R0, 2)} & {br(r.SQR, 1)} & {br(r.pico_sir, 0)} & {br(r.pico_obs, 0)} \\\\")
    (SAIDA / "tab_sirdob_par.tex").write_text("\n".join(R), encoding="utf-8")

    figura(b, sir)
    txt = "\n".join(L)
    (SAIDA / "resumo-sir-dobras.txt").write_text(txt, encoding="utf-8")
    print(txt)


def figura(b, sir):
    """Série observada e, para cada dobra, a projeção do SIR no ano avaliado (h = 1)."""
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    s = (b["ano"] >= 2017) & (b["ano"] <= 2023)
    ax.plot(b.loc[s, "data_iniSE"], b.loc[s, "casos_est"], color="#1a1a19", lw=0.9,
            label="observado")
    for i, Y in enumerate(range(2017, 2024)):
        m = b["ano"] == Y
        ax.plot(b.loc[m, "data_iniSE"], sir[str(Y)][m], color="#4a3aa7", lw=1.2,
                label="SIR (projeção da dobra)" if i == 0 else None)
        ax.axvline(b.loc[m, "data_iniSE"].min(), color="#d9d8d4", lw=0.5)
    ax.set_ylabel("casos por semana")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#d9d8d4", lw=0.5)
    fig.savefig(SAIDA / "sir-dobras.pdf", format="pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
