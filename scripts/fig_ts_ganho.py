#!/usr/bin/env python3
"""Figura didática do TS servido: ganho sorteado de cada gatilho contra o custo de envio.

Uso (na raiz do spyno-service):

    uv run --with matplotlib python scripts/fig_ts_ganho.py OUT_DIR

Gera OUT_DIR/fig-ts-ganho.pdf, um PNG de conferência e OUT_DIR/fig-ts-ganho.json com os números
citados na legenda. Não treina nada: usa a política servida (`HybridServableTS`) com a posterior
inicial do serviço (`warmstart/ts_hybrid-v2-c0.1.json`, a mesma do docker-compose) e sorteia
parâmetros dela, como o serviço faz a cada decisão.

Para cada sorteio θ̃, o ganho do gatilho k é σ(θ̃ᵀφ(x,k)) − σ(θ̃ᵀφ(x,0)): o aumento da
probabilidade de treino sobre não notificar. A regra do TS com custo (equação `eq:ts-uplift` do TCC) envia o
gatilho de maior ganho quando esse ganho passa de c; senão, abstém-se. A figura mostra (a, b) a
distribuição do ganho em dois contextos e (c) os primeiros sorteios do contexto (a), sem escolha
a dedo. Os contextos são ilustrativos, com valores típicos dos atributos; o resultado é sintético
(posterior ajustada a dados simulados).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from spyno_decision.features import vectorize  # noqa: E402
from spyno_decision.hybrid import HDIM, hybrid_x  # noqa: E402
from spyno_decision.policy import N_ARMS, _sigmoid  # noqa: E402
from spyno_service.policies.bandit import _CompatibilidadeHerdada, _servable_classes  # noqa: E402
from spyno_service.posterior import apply_warmstart  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WARMSTART = REPO / "warmstart" / "ts_hybrid-v2-c0.1.json"
COST = 0.1
P_MIN, P_MAX = 0.05, 0.9

TIPOS = ("spark", "facilitator", "signal")

# Contextos ilustrativos no formato do contrato (notifs_today bruto). Diferem só na janela livre e
# no período do dia; o resto tem valores típicos: dia útil, último treino há 24 h, sem treino
# hoje, sequência de 1 dia, adesão de 40%, fadiga baixa, uma notificação já enviada hoje.
_BASE = {
    "valence_pos": 1.0, "is_weekend": 0.0,
    "recency": float(np.log(1 + 24) / np.log(49)), "already_trained": 0.0,
    "streak_norm": 1 / 14, "emp_adhesion": 0.4, "fatigue": 0.1, "notifs_today": 1.0,
    "fbm_obs": 0.0,
}
CONTEXTOS = {
    "livre_noite": {**_BASE, "in_free_window": 1.0, "morning": 0.0, "midday": 0.0, "evening": 1.0},
    "ocupado_dia": {**_BASE, "in_free_window": 0.0, "morning": 0.0, "midday": 1.0, "evening": 0.0},
}
TITULOS = {
    "livre_noite": "(a) janela livre, noite",
    "ocupado_dia": "(b) fora da janela livre, meio do dia",
}

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
CORES = {"spark": "#1c5cab", "facilitator": "#eb6834", "signal": "#1baf7a"}
LARGURA = 15 / 2.54

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
})


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def sortear(policy, contexto: dict, n: int, rng: np.random.Generator):
    """Probabilidades de treino sob cada braço em n sorteios da posterior: (n, 4)."""
    obs = _CompatibilidadeHerdada(policy)._obs(contexto)
    x = vectorize(obs)
    H = np.stack([hybrid_x(x, a) for a in range(N_ARMS)])
    W = policy.m + rng.standard_normal((n, HDIM)) / np.sqrt(policy.q)
    return _sigmoid(W @ H.T)


def decidir(P: np.ndarray) -> np.ndarray:
    """Braço do TS com custo em cada sorteio (0 = não notificar)."""
    util = P - COST * np.array([0.0, 1.0, 1.0, 1.0])
    return np.argmax(util, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=20000, help="sorteios por contexto")
    ap.add_argument("--draws", type=int, default=8, help="sorteios mostrados no painel (c)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    Policy = _servable_classes()[0]
    policy = Policy(cost=COST, seed=args.seed)
    warm = apply_warmstart(policy, "ts_hybrid", WARMSTART)

    rng = np.random.default_rng(args.seed)
    res, ganhos, Ps = {}, {}, {}
    for nome, ctx in CONTEXTOS.items():
        P = sortear(policy, ctx, args.n, rng)
        g = P[:, 1:] - P[:, [0]]
        braco = decidir(P)
        pi = np.bincount(braco, minlength=N_ARMS) / len(braco)
        envio = float(pi[1:].sum())
        res[nome] = {
            "contexto": ctx,
            "p_treino_sem_notificar_media": float(P[:, 0].mean()),
            "ganho_medio": {t: float(g[:, i].mean()) for i, t in enumerate(TIPOS)},
            "ganho_p05_p95": {t: [float(np.quantile(g[:, i], 0.05)),
                                  float(np.quantile(g[:, i], 0.95))] for i, t in enumerate(TIPOS)},
            "pi_ts": {"nao_notificar": float(pi[0]),
                      **{t: float(pi[i + 1]) for i, t in enumerate(TIPOS)}},
            "p_envio_ts": envio,
            "p_envio_apos_clipping": float(min(max(envio, P_MIN), P_MAX)),
        }
        ganhos[nome], Ps[nome] = g, P

    # ---- figura -------------------------------------------------------------------------------
    fig = plt.figure(figsize=(LARGURA, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.62, wspace=0.12)
    todos = np.concatenate([g.ravel() for g in ganhos.values()])
    lo, hi = np.quantile(todos, [0.001, 0.999])
    bins = np.linspace(min(lo, -0.02), max(hi, COST + 0.05), 70)
    eixos = []
    for j, nome in enumerate(CONTEXTOS):
        ax = fig.add_subplot(gs[0, j])
        eixos.append(ax)
        for i, t in enumerate(TIPOS):
            ax.hist(ganhos[nome][:, i], bins=bins, density=True, histtype="step",
                    color=CORES[t], lw=1.5, label=t)
        ax.axvline(COST, color=INK, ls="--", lw=1)
        ax.text(COST, 1.0, f" custo c = {num(COST, 1)}", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=INK, va="top", ha="left")
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        r = res[nome]
        if r["p_envio_ts"] >= 0.01:
            txt = f"envia em {pct(r['p_envio_ts'])}\ndos sorteios"
        else:
            txt = (f"envia em menos de 1%\ndos sorteios; com o piso\n"
                   f"$p_{{\\min}}$, em {pct(r['p_envio_apos_clipping'])}")
        ax.text(0.98, 0.72, txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color=INK2)
        ax.set_title(TITULOS[nome], loc="left")
        ax.set_xlabel("ganho sorteado")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: num(v, 2)))
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.03), handlelength=1.6)

    # (c) os primeiros sorteios do contexto (a)
    nome = "livre_noite"
    g = ganhos[nome][: args.draws]
    braco = decidir(Ps[nome][: args.draws])
    ax = fig.add_subplot(gs[1, :])
    ax.axhline(COST, color=INK, ls="--", lw=1)
    ax.text(args.draws + 0.45, COST, "c", va="center", ha="left", fontsize=8.5, color=INK)
    sorteios = []
    for s in range(args.draws):
        for i, t in enumerate(TIPOS):
            venceu = braco[s] == i + 1
            ax.plot(s + 1 + (i - 1) * 0.18, g[s, i], marker="o", ms=7 if venceu else 4.5,
                    color=CORES[t], mec=INK if venceu else CORES[t], mew=1.2 if venceu else 0,
                    ls="none", zorder=3)
        rot = TIPOS[braco[s] - 1] if braco[s] > 0 else "não envia"
        sorteios.append({"sorteio": s + 1, "ganhos": {t: float(g[s, i]) for i, t in
                                                       enumerate(TIPOS)}, "decisao": rot})
    ymin = min(-0.01, float(g.min()) - 0.02)
    ax.set_xlim(0.4, args.draws + 0.7)
    ax.set_ylim(ymin, max(float(g.max()) + 0.02, COST + 0.03))
    ax.set_xticks(range(1, args.draws + 1))
    ax.set_xticklabels([f"{d['sorteio']}º\n{d['decisao']}" for d in sorteios], fontsize=7)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlabel("sorteio da posterior no contexto (a) e decisão")
    ax.set_ylabel("ganho sorteado")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: num(v, 2)))
    ax.set_title("(c) primeiros sorteios: envia o gatilho de maior ganho, se ele passar de c",
                 loc="left")

    pdf = args.out / "fig-ts-ganho.pdf"
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(args.out / "fig-ts-ganho.png", dpi=150, bbox_inches="tight")

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    sujo = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "scripts",
                           "spyno_service", "spyno_decision", "warmstart"],
                          capture_output=True, text=True).stdout.strip()
    out = {
        "nota": "sintético: posterior inicial ajustada a dados simulados; contextos ilustrativos",
        "warmstart": {"path": str(WARMSTART.relative_to(REPO)), "sha256": warm["sha256"],
                      "posterior_digest": warm["posterior_digest"]},
        "custo": COST, "p_min": P_MIN, "p_max": P_MAX, "n_sorteios": args.n, "seed": args.seed,
        "spyno_service_commit": commit,
        "arvore_suja": bool(sujo),
        "contextos": res,
        "painel_c": sorteios,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
    }
    (args.out / "fig-ts-ganho.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: res[k][kk] for kk in ("ganho_medio", "pi_ts", "p_envio_ts",
                                                     "p_envio_apos_clipping")} for k in res},
                     indent=1, ensure_ascii=False))
    print(json.dumps(sorteios, ensure_ascii=False))


if __name__ == "__main__":
    main()
