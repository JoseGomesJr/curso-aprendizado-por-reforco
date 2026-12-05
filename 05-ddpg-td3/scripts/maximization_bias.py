"""
Vies de maximizacao e o minimo de dois estimadores (Q duplo truncado do TD3).

Todas as acoes tem o mesmo valor verdadeiro, q(s, a) = 0, para k acoes. O
agente so ve estimativas ruidosas Q(s, a) = q(s, a) + ruido. O alvo do
Q-learning usa max_a Q(s, a); o do TD3 usa min(Q_1, Q_2) na acao escolhida.

O ponto da figura: o max de estimativas sem vies tem vies positivo, que cresce
com k e com o ruido; e a superestimacao do DQN (Lapan, 2024, cap. 8). O Double
DQN avalia a acao escolhida com outra estimativa; o min de dois estimadores (o
"clipped double-Q" do TD3 no RLtools e do SAC no Lapan, cap. 16) troca o vies
positivo por um vies negativo.

Requer numpy e matplotlib.

Usar:
    python maximization_bias.py
    python maximization_bias.py --sigma 0.5 --samples 100000 --no-plot
"""

import argparse
import os

import numpy as np


def biases(k, sigma, samples, rng):
    """Media de cada alvo menos o valor verdadeiro (0)."""
    Q1 = rng.normal(0.0, sigma, (samples, k))   # estimativa 1 de q(s, a), sem vies
    Q2 = rng.normal(0.0, sigma, (samples, k))   # estimativa 2, ruido independente
    a = Q1.argmax(1)                             # acao gulosa pela estimativa 1
    rows = np.arange(samples)
    return {
        "max_a Q_1 (Q-learning, DDPG)": Q1.max(1).mean(),
        "Q_2(argmax_a Q_1) (Double DQN)": Q2[rows, a].mean(),
        "min(Q_1, Q_2) at argmax_a Q_1 (TD3)": np.minimum(Q1[rows, a], Q2[rows, a]).mean(),
    }


def main():
    ap = argparse.ArgumentParser(description="Maximization bias: max vs. Double DQN vs. minimum of two estimators")
    ap.add_argument("--sigma", type=float, default=1.0, help="standard deviation of each estimate's error")
    ap.add_argument("--samples", type=int, default=20_000)
    ap.add_argument("--k-max", type=int, default=20, help="maximum number of actions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    ks = np.arange(1, args.k_max + 1)
    res = [biases(k, args.sigma, args.samples, rng) for k in ks]

    print(f"true value of every action: 0; error of each estimate ~ N(0, {args.sigma}^2)")
    print(f"{'k':>3}  " + "  ".join(f"{name:>38}" for name in res[0]))
    for k in (1, 2, 5, 10, args.k_max):
        print(f"{k:>3}  " + "  ".join(f"{v:>+38.3f}" for v in res[k - 1].values()))

    if args.no_plot:
        return
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in res[0]:
        ax.plot(ks, [r[name] for r in res], marker="o", ms=3, label=name)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("number of actions k")
    ax.set_ylabel("target bias (mean - true value)")
    ax.set_title(f"Maximization bias, sigma = {args.sigma}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", "maximization_bias.png")
    fig.savefig(path, dpi=120)
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
