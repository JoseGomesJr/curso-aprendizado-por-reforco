# Scripts: DDPG e TD3

Dois scripts. O primeiro só precisa de NumPy; o segundo treina com o TD3 do RLtools, que compila uma interface em C++ na primeira execução (precisa de `g++`).

| Script | Para quê | Tempo |
|---|---|---|
| [`maximization_bias.py`](./maximization_bias.py) | o viés de maximização e o mínimo de dois estimadores, sem treinar nada | segundos |
| [`td3.py`](./td3.py) | treina o TD3 no robô; com `--ablation`, remove cada modificação e compara com o LQR e o Yahboom | ~2 min por execução; ablação rápida em 8 min e completa em 26 min (14 núcleos) |
| [`balancer/`](./balancer/) | o ambiente: robô de autoequilíbrio (Gymnasium), LQR e controlador de fábrica | |

Instalação, a partir da pasta do material:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts
```

## 1. Viés de maximização

```bash
python maximization_bias.py
python maximization_bias.py --sigma 0.5 --no-plot
```

Imprime o viés de três alvos quando todas as ações valem 0 e grava `media/maximization_bias.png`. Com σ = 1, o `max` superestima em cerca de 0,56 com 2 ações e 1,5 com 10; o alvo do Double DQN fica em torno de 0; o mínimo de dois fica abaixo de 0 e se aproxima de 0 quando k cresce. O viés escala com σ: com `--sigma 0.5`, todos os números caem pela metade.

## 2. TD3 no robô

```bash
python td3.py                                   # TD3, semente 0, 60 mil passos
python td3.py --variant ddpg --seed 1           # outra variante
```

A primeira execução de cada variante compila a interface do RLtools (cerca de 1 min; o cache fica em `/tmp/rltools`). A cada 5 mil passos, o script avalia a política sem ruído em 20 episódios (sementes 10000 a 10019) e imprime o sucesso (fração de episódios sem queda) e o retorno médio. No fim, avalia em 100 episódios (sementes 10000 a 10099).

Resultado esperado com a semente 0: nos primeiros 10 mil passos as ações são uniformes e o robô não sai da haste (sucesso 0, retorno abaixo de 150). Entre 20 mil e 25 mil passos, o retorno passa de cerca de 300 para cerca de 700. A partir daí, o sucesso varia entre 0,6 e 0,9 de uma avaliação para outra, comportamento discutido na seção Limites do material. Nesta máquina, a avaliação final deu sucesso 0,91 e retorno 868; em outra CPU os números mudam um pouco, porque o RLtools compila com `-march=native`.

Variantes: `td3`, `no_clipped_double_q`, `no_delay`, `no_smoothing`, `ddpg`. A `no_clipped_double_q` e a `ddpg` usam uma cópia dos headers do RLtools em que o alvo usa só o primeiro crítico (função `rltools_include` no `td3.py`).

## 3. Ablação

```bash
python td3.py --ablation --quick              # 5 variantes × 3 sementes × 60 mil passos
python td3.py --ablation                      # 5 variantes × 5 sementes × 150 mil passos
python td3.py --ablation --plot-only          # redesenha a partir de resultados/ablation.csv
```

Roda as 15 (ou 25) execuções em paralelo, um processo por núcleo, avalia o LQR e o Yahboom nas mesmas 100 sementes e grava:

- `resultados/ablation[_quick].csv`: sucesso e retorno de cada variante e semente ao longo do treino;
- `resultados/final[_quick].csv`: a avaliação final em 100 episódios, com as linhas de base;
- `media/ablation[_quick].png`: a figura, com média e faixa entre o mínimo e o máximo das sementes.

Os resultados da execução completa estão versionados em `resultados/`, então `--plot-only` reproduz a figura do README sem treinar.

Resultado esperado da ablação completa (tabela do material, seção Experimento): o TD3 termina com sucesso em torno de 0,9 e a faixa mais estreita entre sementes; o DDPG, em torno de 0,7, com uma semente abaixo de 0,3; o LQR, 0,94; o Yahboom, 0,84.

O modo rápido cobre apenas o início do treinamento. Com 60 mil passos, o DDPG tem sucesso semelhante ao do TD3 (0,94 e 0,92) e retorno menor (748 e 862), e a variante sem suavização tem o menor sucesso (0,31). A diferença entre TD3 e DDPG aparece após 100 mil passos.
