"""
Vies de maximizacao e o minimo de dois estimadores (truque 1 do TD3).

Todas as acoes tem o mesmo valor verdadeiro, q(s, a) = 0, para k acoes. O
agente so ve estimativas ruidosas Q(s, a) = q(s, a) + ruido. O alvo do
Q-learning usa max_a Q(s, a); o do TD3 usa min(Q_1, Q_2) na acao escolhida.

O ponto da figura: o max de estimativas sem vies tem vies positivo, que cresce
com k e com o ruido (Sutton & Barto, 2018, sec. 6.7). O min de dois estimadores
independentes troca esse vies por um vies negativo, que nao se propaga pelo
bootstrapping do mesmo jeito (Fujimoto et al., 2018, sec. 4.2).

Requer numpy e matplotlib.

Usar:
    python vies_maximizacao.py
    python vies_maximizacao.py --sigma 0.5 --amostras 100000 --sem-figura
"""

import argparse
import os

import numpy as np


def vieses(k, sigma, amostras, rng):
    """Media de cada alvo menos o valor verdadeiro (0)."""
    Q1 = rng.normal(0.0, sigma, (amostras, k))   # estimativa 1 de q(s, a), sem vies
    Q2 = rng.normal(0.0, sigma, (amostras, k))   # estimativa 2, ruido independente
    a = Q1.argmax(1)                              # acao gulosa pela estimativa 1
    linhas = np.arange(amostras)
    return {
        "max_a Q_1 (Q-learning, DDPG)": Q1.max(1).mean(),
        "Q_2(argmax_a Q_1) (Double Q)": Q2[linhas, a].mean(),
        "min(Q_1, Q_2) em argmax_a Q_1 (TD3)": np.minimum(Q1[linhas, a], Q2[linhas, a]).mean(),
    }


def main():
    ap = argparse.ArgumentParser(description="Viés de maximização: max × Double Q × mínimo de dois estimadores")
    ap.add_argument("--sigma", type=float, default=1.0, help="desvio-padrão do erro de cada estimativa")
    ap.add_argument("--amostras", type=int, default=20_000)
    ap.add_argument("--k-max", type=int, default=20, help="número máximo de ações")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--sem-figura", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.semente)
    ks = np.arange(1, args.k_max + 1)
    res = [vieses(k, args.sigma, args.amostras, rng) for k in ks]

    print(f"valor verdadeiro de toda ação: 0; erro de cada estimativa ~ N(0, {args.sigma}²)")
    print(f"{'k':>3}  " + "  ".join(f"{nome:>38}" for nome in res[0]))
    for k in (1, 2, 5, 10, args.k_max):
        print(f"{k:>3}  " + "  ".join(f"{v:>+38.3f}" for v in res[k - 1].values()))

    if args.sem_figura:
        return
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for nome in res[0]:
        ax.plot(ks, [r[nome] for r in res], marker="o", ms=3, label=nome)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("número de ações k")
    ax.set_ylabel("viés do alvo (média − valor verdadeiro)")
    ax.set_title(f"Viés de maximização, σ = {args.sigma}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    caminho = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", "vies_maximizacao.png")
    fig.savefig(caminho, dpi=120)
    print(f"figura: {caminho}")


if __name__ == "__main__":
    main()
