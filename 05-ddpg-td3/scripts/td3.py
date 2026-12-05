"""
TD3 no robo de autoequilibrio, com o TD3 do RLtools, e a ablacao das tres modificacoes do TD3.

Uma execucao treina uma variante com uma semente e avalia a politica ao longo do
treino. Com --ablation, roda todas as variantes x sementes em paralelo, avalia o
LQR e o controlador de fabrica (Yahboom) nas mesmas sementes e desenha a figura.

Variantes (cada uma remove uma modificacao do TD3; a ddpg remove as tres):
    td3                  Q duplo truncado + atraso do ator + suavizacao do alvo
    no_clipped_double_q  alvo com Q_1 apenas, em vez de min(Q_1, Q_2)
    no_delay             ator e redes-alvo atualizados a todo passo
    no_smoothing         alvo calculado na acao pi'(S_{t+1}) sem ruido
    ddpg                 as tres retiradas juntas

O laco de treino (replay buffer, Adam, redes) e o do RLtools, em C++. A primeira
execucao de cada variante compila a interface (~1 min).

Requer rltools, gymnasium, numpy, scipy e matplotlib.

Usar:
    python td3.py                                   # TD3, semente 0, 60 mil passos
    python td3.py --variant ddpg --seed 1
    python td3.py --ablation --quick                # ~10 min em 4+ nucleos
    python td3.py --ablation                        # execucao completa (resultados/ versionados)
    python td3.py --ablation --plot-only            # redesenha a partir do CSV
"""

import argparse
import csv
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from balancer import make  # noqa: E402
from balancer.baselines import LqrController, YahboomController  # noqa: E402

ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "resultados")
MEDIA_DIR = os.path.join(ROOT, "media")
MAX_STEPS = 200_000  # parametro de compilacao: fixo, para --quick e completo usarem o mesmo binario

# Hiperparametros: os padroes do RLtools (rl/algorithms/td3/td3.h), exceto o lote e as redes.
# Na notacao da disciplina: GAMMA = gamma; POLYAK = 1 - tau; *_INTERVAL = d (atraso);
# TARGET_NEXT_ACTION_NOISE_STD/CLIP = sigma~ e c (suavizacao); EXPLORATION_NOISE = sigma.
TD3_PARAMS = dict(
    GAMMA=0.99,
    ACTOR_BATCH_SIZE=256, CRITIC_BATCH_SIZE=256,
    CRITIC_TRAINING_INTERVAL=1,
    ACTOR_TRAINING_INTERVAL=2, ACTOR_TARGET_UPDATE_INTERVAL=2, CRITIC_TARGET_UPDATE_INTERVAL=2,
    ACTOR_POLYAK=1.0 - 0.005, CRITIC_POLYAK=1.0 - 0.005,
    TARGET_NEXT_ACTION_NOISE_STD=0.2, TARGET_NEXT_ACTION_NOISE_CLIP=0.5,
    EXPLORATION_NOISE=0.1,
    N_WARMUP_STEPS=10_000,
    STEP_LIMIT=MAX_STEPS, REPLAY_BUFFER_CAP=MAX_STEPS,
    ACTOR_HIDDEN_DIM=32, ACTOR_NUM_LAYERS=3, ACTOR_ACTIVATION_FUNCTION="FAST_TANH",
    CRITIC_HIDDEN_DIM=64, CRITIC_NUM_LAYERS=3, CRITIC_ACTIVATION_FUNCTION="RELU",
    OPTIMIZER_ALPHA=1e-3,
)
NO_DELAY = dict(ACTOR_TRAINING_INTERVAL=1, ACTOR_TARGET_UPDATE_INTERVAL=1, CRITIC_TARGET_UPDATE_INTERVAL=1)
NO_SMOOTHING = dict(TARGET_NEXT_ACTION_NOISE_STD=0.0)
VARIANTS = {  # (mudancas nos hiperparametros, usa min(Q_1, Q_2)?)
    "td3": ({}, True),
    "no_clipped_double_q": ({}, False),
    "no_delay": (NO_DELAY, True),
    "no_smoothing": (NO_SMOOTHING, True),
    "ddpg": ({**NO_DELAY, **NO_SMOOTHING}, False),
}


def rltools_include(clipped_double_q):
    """Aponta o compilador do RLtools para os headers originais ou para a copia sem Q duplo.

    O RLtools nao oferece parametro para desativar o Q duplo truncado. A modificacao corresponde a uma linha de
    rl/algorithms/td3/operations_generic.h (target_action_values):
        min_next_state_action_value = math::min(device.math, value_critic_1, value_critic_2);
    Na copia, ela e substituida por `= value_critic_1`. Os dois criticos continuam sendo treinados; so o alvo muda.
    """
    import rltools
    original = os.path.dirname(rltools.__file__)
    root = os.path.join(rltools.CACHE_PATH, "no_clipped_double_q")
    dest = os.path.join(root, "external", "rl_tools", "include")
    if not clipped_double_q and not os.path.exists(dest):
        tmp = f"{dest}.{os.getpid()}"
        shutil.copytree(os.path.join(original, "external", "rl_tools", "include"), tmp)
        header = os.path.join(tmp, "rl_tools", "rl", "algorithms", "td3", "operations_generic.h")
        text = open(header).read()
        old = "math::min(device.math, value_critic_1, value_critic_2)"
        assert text.count(old) == 1, "unexpected RLtools version (expected 2.2.1)"
        open(header, "w").write(text.replace(old, "value_critic_1"))
        try:
            os.rename(tmp, dest)  # atomico: se outro processo chegou antes, fica a copia dele
        except OSError:
            shutil.rmtree(tmp)
        os.makedirs(os.path.join(root, "src"), exist_ok=True)
    # compile.py monta o include como <absolute_path>/../external/rl_tools/include
    sys.modules["rltools.src.compile"].absolute_path = os.path.join(original if clipped_double_q else root, "src")


def make_td3(variant, seed):
    from rltools import TD3
    changes, clipped_double_q = VARIANTS[variant]
    rltools_include(clipped_double_q)

    def env_factory(**kw):
        env = make(**kw)
        env.reset(seed=seed)
        return env

    # interface_name separa o cache de compilacao de cada variante
    td3 = TD3(env_factory, interface_name=f"p1_{variant}", enable_evaluation=False, **{**TD3_PARAMS, **changes})
    return td3.State(seed)


def evaluate(pi, episodes, seed0=10_000):
    """Sucesso (fracao de episodios sem queda em 1000 passos) e retorno medio G_0, com gamma = 1."""
    env = make()
    successes, returns = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        if hasattr(pi, "reset"):
            pi.reset()
        G, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            obs, R, terminated, truncated, _ = env.step(pi(obs))  # R e a R_{t+1} que resulta de A_t
            G += R
        successes.append(not terminated)
        returns.append(G)
    return float(np.mean(successes)), float(np.mean(returns))


def train(variant, seed, steps, eval_every, eval_episodes=20, verbose=True):
    """Devolve [(passo, sucesso, retorno)] ao longo do treino e a avaliacao final em 100 episodios."""
    state = make_td3(variant, seed)
    pi = lambda obs: np.clip(state.action(np.asarray(obs, np.float32)), -1.0, 1.0)  # pi_theta(S_t), sem ruido
    curve = []
    for t in range(steps + 1):
        if t % eval_every == 0:
            curve.append((t, *evaluate(pi, eval_episodes)))
            if verbose:
                print(f"{variant:<20} s{seed} [{t:>7d}]  success {curve[-1][1]:.2f}  return {curve[-1][2]:6.1f}",
                      flush=True)
        if t < steps:
            state.step()  # um passo no ambiente + atualizacoes (criticos, e o ator a cada d passos)
    return curve, evaluate(pi, 100)


def _job(args):
    variant, seed, steps, eval_every = args
    return variant, seed, *train(variant, seed, steps, eval_every)


def _compile(variant):
    make_td3(variant, 0)


def plot(rows, baselines, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, (metric, ax) in enumerate(zip(("success", "return"), axes)):
        for variant in VARIANTS:
            vr = [r for r in rows if r["variant"] == variant]
            steps = sorted({int(r["step"]) for r in vr})
            Y = np.array([[float(r[metric]) for r in vr if int(r["step"]) == s] for s in steps])
            line, = ax.plot(steps, Y.mean(1), label=variant, lw=2 if variant == "td3" else 1.2)
            ax.fill_between(steps, Y.min(1), Y.max(1), color=line.get_color(), alpha=0.15)
        for (controller, values), style in zip(baselines.items(), (":", "--")):
            ax.axhline(values[k], color="k", ls=style, lw=1, label=controller)
        ax.set_xlabel("training steps")
        ax.set_ylabel("success rate (20 episodes)" if k == 0 else "mean return G_0 (20 episodes)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("TD3 ablation on the self-balancing robot: mean and min-max range across seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"figure: {path}")


def ablation(args):
    suffix = "_quick" if args.quick else ""
    curves_csv = os.path.join(RESULTS_DIR, f"ablation{suffix}.csv")
    final_csv = os.path.join(RESULTS_DIR, f"final{suffix}.csv")
    if not args.plot_only:
        # compila as cinco interfaces em paralelo antes, para os treinos nao disputarem o mesmo cache
        with Pool(len(VARIANTS)) as p:
            p.map(_compile, VARIANTS)
        jobs = [(v, s, args.steps, args.eval_every) for v in VARIANTS for s in range(args.seeds)]
        with Pool(args.processes) as p:
            results = p.map(_job, jobs)
        with open(curves_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "seed", "step", "success", "return"])
            for v, s, curve, _ in results:
                w.writerows((v, s, *point) for point in curve)
        with open(final_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["controller", "seed", "success", "return"])
            for v, s, _, (success, G) in results:
                w.writerow((v, s, success, G))
            for name, ctrl in (("lqr", LqrController()), ("yahboom", YahboomController())):
                w.writerow((name, "", *evaluate(ctrl, 100)))

    final = list(csv.DictReader(open(final_csv)))
    print("\nfinal evaluation, 100 episodes (seeds 10000-10099):")
    print(f"{'controller':<21}{'success':>18}{'return':>22}")
    baselines = {}
    for name in [*VARIANTS, "lqr", "yahboom"]:
        S = np.array([float(r["success"]) for r in final if r["controller"] == name])
        G = np.array([float(r["return"]) for r in final if r["controller"] == name])
        span = f" [{S.min():.2f}-{S.max():.2f}]" if len(S) > 1 else ""
        print(f"{name:<21}{S.mean():>8.2f}{span:>10}{G.mean():>10.1f}"
              + (f" [{G.min():.0f}-{G.max():.0f}]" if len(G) > 1 else ""))
        if name in ("lqr", "yahboom"):
            baselines[name] = (S.mean(), G.mean())
    plot(list(csv.DictReader(open(curves_csv))), baselines, os.path.join(MEDIA_DIR, f"ablation{suffix}.png"))


def main():
    ap = argparse.ArgumentParser(description="TD3 (RLtools) on the self-balancing robot and the ablation of its three modifications")
    ap.add_argument("--variant", choices=list(VARIANTS), default="td3")
    ap.add_argument("--seed", type=int, default=0, help="training seed (use 0-9999; 10000+ is reserved for evaluation)")
    ap.add_argument("--steps", type=int, default=None, help=f"training steps (max. {MAX_STEPS})")
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--ablation", action="store_true", help="all variants x seeds, in parallel")
    ap.add_argument("--seeds", type=int, default=None, help="seeds per variant in the ablation")
    ap.add_argument("--quick", action="store_true", help="60k steps and 3 seeds (< 10 min on 4+ cores)")
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    ap.add_argument("--plot-only", action="store_true", help="only redraw the figure from the CSV files")
    args = ap.parse_args()
    args.steps = args.steps or (60_000 if args.quick or not args.ablation else 150_000)
    args.seeds = args.seeds or (3 if args.quick else 5)
    assert args.steps <= MAX_STEPS

    if args.ablation:
        ablation(args)
    else:
        _, (success, G) = train(args.variant, args.seed, args.steps, args.eval_every)
        print(f"\n{args.variant}, seed {args.seed}: final evaluation over 100 episodes: "
              f"success {success:.2f}, return {G:.1f}")


if __name__ == "__main__":
    main()
