"""
TD3 no robo de autoequilibrio, com o TD3 do RLtools, e a ablacao dos tres truques.

Uma execucao treina uma variante com uma semente e avalia a politica ao longo do
treino. Com --ablacao, roda todas as variantes x sementes em paralelo, avalia o
LQR e o controlador de fabrica (Yahboom) nas mesmas sementes e desenha a figura.

Variantes (cada uma tira um truque do TD3; a ddpg tira os tres):
    td3             Q duplo truncado + atraso do ator + suavizacao do alvo
    sem_duplo_q     alvo com Q_1 apenas, em vez de min(Q_1, Q_2)
    sem_atraso      ator e redes-alvo atualizados a todo passo
    sem_suavizacao  alvo calculado na acao pi'(S_{t+1}) sem ruido
    ddpg            as tres retiradas juntas

O laco de treino (replay buffer, Adam, redes) e o do RLtools, em C++. A primeira
execucao de cada variante compila a interface (~1 min).

Requer rltools, gymnasium, numpy, scipy e matplotlib.

Usar:
    python td3.py                                   # TD3, semente 0, 60 mil passos
    python td3.py --variante ddpg --semente 1
    python td3.py --ablacao --rapido                # ~10 min em 4+ nucleos
    python td3.py --ablacao                         # execucao completa (resultados/ versionados)
    python td3.py --ablacao --so-figura             # redesenha a partir do CSV
"""

import argparse
import csv
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

from balancer import make  # noqa: E402
from balancer.baselines import LqrController, YahboomController  # noqa: E402

RAIZ = os.path.dirname(AQUI)
PASSOS_MAX = 200_000  # parametro de compilacao: fixo, para --rapido e completo usarem o mesmo binario

# Hiperparametros do TD3 (Fujimoto et al., 2018, tabela 3), nos nomes do RLtools.
# Na notacao da disciplina: GAMMA = gamma; POLYAK = 1 - tau; *_INTERVAL = d (atraso);
# TARGET_NEXT_ACTION_NOISE_STD/CLIP = sigma~ e c (suavizacao); EXPLORATION_NOISE = sigma.
TD3 = dict(
    GAMMA=0.99,
    ACTOR_BATCH_SIZE=256, CRITIC_BATCH_SIZE=256,
    CRITIC_TRAINING_INTERVAL=1,
    ACTOR_TRAINING_INTERVAL=2, ACTOR_TARGET_UPDATE_INTERVAL=2, CRITIC_TARGET_UPDATE_INTERVAL=2,
    ACTOR_POLYAK=1.0 - 0.005, CRITIC_POLYAK=1.0 - 0.005,
    TARGET_NEXT_ACTION_NOISE_STD=0.2, TARGET_NEXT_ACTION_NOISE_CLIP=0.5,
    EXPLORATION_NOISE=0.1,
    N_WARMUP_STEPS=10_000,
    STEP_LIMIT=PASSOS_MAX, REPLAY_BUFFER_CAP=PASSOS_MAX,
    ACTOR_HIDDEN_DIM=32, ACTOR_NUM_LAYERS=3, ACTOR_ACTIVATION_FUNCTION="FAST_TANH",
    CRITIC_HIDDEN_DIM=64, CRITIC_NUM_LAYERS=3, CRITIC_ACTIVATION_FUNCTION="RELU",
    OPTIMIZER_ALPHA=1e-3,
)
SEM_ATRASO = dict(ACTOR_TRAINING_INTERVAL=1, ACTOR_TARGET_UPDATE_INTERVAL=1, CRITIC_TARGET_UPDATE_INTERVAL=1)
SEM_SUAVIZACAO = dict(TARGET_NEXT_ACTION_NOISE_STD=0.0)
VARIANTES = {  # (mudancas nos hiperparametros, usa min(Q_1, Q_2)?)
    "td3": ({}, True),
    "sem_duplo_q": ({}, False),
    "sem_atraso": (SEM_ATRASO, True),
    "sem_suavizacao": (SEM_SUAVIZACAO, True),
    "ddpg": ({**SEM_ATRASO, **SEM_SUAVIZACAO}, False),
}


def rltools_include(duplo_q):
    """Aponta o compilador do RLtools para os headers originais ou para a copia sem Q duplo.

    O RLtools nao tem chave para o Q duplo truncado. O truque inteiro mora em uma linha de
    rl/algorithms/td3/operations_generic.h (target_action_values):
        min_next_state_action_value = math::min(device.math, value_critic_1, value_critic_2);
    Na copia ela vira `= value_critic_1`. Os dois criticos continuam sendo treinados; so o alvo muda.
    """
    import rltools
    original = os.path.dirname(rltools.__file__)
    raiz = os.path.join(rltools.CACHE_PATH, "sem_duplo_q")
    destino = os.path.join(raiz, "external", "rl_tools", "include")
    if not duplo_q and not os.path.exists(destino):
        tmp = f"{destino}.{os.getpid()}"
        shutil.copytree(os.path.join(original, "external", "rl_tools", "include"), tmp)
        h = os.path.join(tmp, "rl_tools", "rl", "algorithms", "td3", "operations_generic.h")
        texto = open(h).read()
        velho = "math::min(device.math, value_critic_1, value_critic_2)"
        assert texto.count(velho) == 1, "versao do RLtools diferente da 2.2.1"
        open(h, "w").write(texto.replace(velho, "value_critic_1"))
        try:
            os.rename(tmp, destino)  # atomico: se outro processo chegou antes, fica a copia dele
        except OSError:
            shutil.rmtree(tmp)
        os.makedirs(os.path.join(raiz, "src"), exist_ok=True)
    # compile.py monta o include como <absolute_path>/../external/rl_tools/include
    sys.modules["rltools.src.compile"].absolute_path = os.path.join(original if duplo_q else raiz, "src")


def criar_td3(variante, semente):
    from rltools import TD3 as RLtoolsTD3
    mudancas, duplo_q = VARIANTES[variante]
    rltools_include(duplo_q)

    def fabrica(**kw):
        env = make(**kw)
        env.reset(seed=semente)
        return env

    # interface_name separa o cache de compilacao de cada variante
    td3 = RLtoolsTD3(fabrica, interface_name=f"p1_{variante}", enable_evaluation=False, **{**TD3, **mudancas})
    return td3.State(semente)


def avaliar(pi, episodios, semente0=10_000):
    """Sucesso (fracao de episodios sem queda em 1000 passos) e retorno medio G_0, com gamma = 1."""
    env = make()
    sucessos, retornos = [], []
    for i in range(episodios):
        obs, _ = env.reset(seed=semente0 + i)
        if hasattr(pi, "reset"):
            pi.reset()
        G, terminou, truncou = 0.0, False, False
        while not (terminou or truncou):
            obs, R, terminou, truncou, _ = env.step(pi(obs))  # R e a R_{t+1} que resulta de A_t
            G += R
        sucessos.append(not terminou)
        retornos.append(G)
    return float(np.mean(sucessos)), float(np.mean(retornos))


def treinar(variante, semente, passos, avaliar_a_cada, episodios_aval=20, verbose=True):
    """Devolve [(passo, sucesso, retorno)] ao longo do treino e a avaliacao final em 100 episodios."""
    estado = criar_td3(variante, semente)
    pi = lambda obs: np.clip(estado.action(np.asarray(obs, np.float32)), -1.0, 1.0)  # mu(S_t), sem ruido
    curva = []
    for t in range(passos + 1):
        if t % avaliar_a_cada == 0:
            curva.append((t, *avaliar(pi, episodios_aval)))
            if verbose:
                print(f"{variante:<15} s{semente} [{t:>7d}]  sucesso {curva[-1][1]:.2f}  retorno {curva[-1][2]:6.1f}",
                      flush=True)
        if t < passos:
            estado.step()  # um passo no ambiente + atualizacoes (criticos, e o ator a cada d passos)
    return curva, avaliar(pi, 100)


def _job(args):
    variante, semente, passos, a_cada = args
    return variante, semente, *treinar(variante, semente, passos, a_cada)


def _compilar(variante):
    criar_td3(variante, 0)


def figura(linhas, base, caminho):
    import matplotlib.pyplot as plt
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, (nome, eixo) in enumerate(zip(("sucesso", "retorno"), eixos)):
        for variante in VARIANTES:
            ls = [l for l in linhas if l["variante"] == variante]
            passos = sorted({int(l["passo"]) for l in ls})
            Y = np.array([[float(l[nome]) for l in ls if int(l["passo"]) == p] for p in passos])
            linha, = eixo.plot(passos, Y.mean(1), label=variante, lw=2 if variante == "td3" else 1.2)
            eixo.fill_between(passos, Y.min(1), Y.max(1), color=linha.get_color(), alpha=0.15)
        for (controlador, valores), estilo in zip(base.items(), (":", "--")):
            eixo.axhline(valores[k], color="k", ls=estilo, lw=1, label=controlador)
        eixo.set_xlabel("passos de treino")
        eixo.set_ylabel(nome + (" (20 episódios)" if k == 0 else " G_0 médio (20 episódios)"))
        eixo.grid(alpha=0.3)
    eixos[0].legend(fontsize=8)
    fig.suptitle("Ablação do TD3 no robô de autoequilíbrio: média e faixa mín–máx entre sementes")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    print(f"figura: {caminho}")


def ablacao(args):
    sufixo = "_rapido" if args.rapido else ""
    csv_curvas = os.path.join(RAIZ, "resultados", f"ablacao{sufixo}.csv")
    csv_final = os.path.join(RAIZ, "resultados", f"final{sufixo}.csv")
    if not args.so_figura:
        sementes = range(args.sementes)
        # compila as cinco interfaces em paralelo antes, para os treinos nao disputarem o mesmo cache
        with Pool(len(VARIANTES)) as p:
            p.map(_compilar, VARIANTES)
        jobs = [(v, s, args.passos, args.avaliar_a_cada) for v in VARIANTES for s in sementes]
        with Pool(args.processos) as p:
            resultados = p.map(_job, jobs)
        with open(csv_curvas, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variante", "semente", "passo", "sucesso", "retorno"])
            for v, s, curva, _ in resultados:
                w.writerows((v, s, *ponto) for ponto in curva)
        with open(csv_final, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["controlador", "semente", "sucesso", "retorno"])
            for v, s, _, (suc, G) in resultados:
                w.writerow((v, s, suc, G))
            for nome, ctrl in (("lqr", LqrController()), ("yahboom", YahboomController())):
                w.writerow((nome, "", *avaliar(ctrl, 100)))

    finais = list(csv.DictReader(open(csv_final)))
    print(f"\navaliação final, 100 episódios (sementes 10000–10099):")
    print(f"{'controlador':<16}{'sucesso':>18}{'retorno':>22}")
    base = {}
    for nome in [*VARIANTES, "lqr", "yahboom"]:
        S = np.array([float(l["sucesso"]) for l in finais if l["controlador"] == nome])
        G = np.array([float(l["retorno"]) for l in finais if l["controlador"] == nome])
        faixa = f" [{S.min():.2f}–{S.max():.2f}]" if len(S) > 1 else ""
        print(f"{nome:<16}{S.mean():>8.2f}{faixa:>10}{G.mean():>10.1f}"
              + (f" [{G.min():.0f}–{G.max():.0f}]" if len(G) > 1 else ""))
        if nome in ("lqr", "yahboom"):
            base[nome] = (S.mean(), G.mean())
    figura(list(csv.DictReader(open(csv_curvas))), base, os.path.join(RAIZ, "media", f"ablacao{sufixo}.png"))


def main():
    ap = argparse.ArgumentParser(description="TD3 (RLtools) no robô de autoequilíbrio e a ablação dos três truques")
    ap.add_argument("--variante", choices=list(VARIANTES), default="td3")
    ap.add_argument("--semente", type=int, default=0, help="semente de treino (use 0–9999; 10000+ é da avaliação)")
    ap.add_argument("--passos", type=int, default=None, help=f"passos de treino (máx. {PASSOS_MAX})")
    ap.add_argument("--avaliar-a-cada", type=int, default=5_000)
    ap.add_argument("--ablacao", action="store_true", help="todas as variantes x sementes, em paralelo")
    ap.add_argument("--sementes", type=int, default=None, help="sementes por variante na ablação")
    ap.add_argument("--rapido", action="store_true", help="60 mil passos e 3 sementes (< 10 min em 4+ núcleos)")
    ap.add_argument("--processos", type=int, default=os.cpu_count())
    ap.add_argument("--so-figura", action="store_true", help="só redesenha a figura a partir do CSV")
    args = ap.parse_args()
    args.passos = args.passos or (60_000 if args.rapido or not args.ablacao else 150_000)
    args.sementes = args.sementes or (3 if args.rapido else 5)
    assert args.passos <= PASSOS_MAX

    if args.ablacao:
        ablacao(args)
    else:
        _, (suc, G) = treinar(args.variante, args.semente, args.passos, args.avaliar_a_cada)
        print(f"\n{args.variante}, semente {args.semente}: avaliação final em 100 episódios: "
              f"sucesso {suc:.2f}, retorno {G:.1f}")


if __name__ == "__main__":
    main()
