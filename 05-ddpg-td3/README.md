# DDPG e TD3: Q-learning com ações contínuas

Autoria: José Gomes · 2026.2 · PPGI071 Aprendizado por Reforço (UFAL)\
Referências: Sutton & Barto, §§ 6.5, 9.2, 9.4 e 9.5; Lapan (2024), caps. 6, 8, 15 e 16; Eschmann, Albani e Loianno (2024); implementação do TD3 no RLtools 2.2.1

[Versão em PDF](./material.pdf) · [scripts](./scripts/) · trilha C10 da [avaliação](../avaliacao/README.md)

Neste material, apresentamos o TD3 como uma extensão do Q-learning para espaços de ação contínuos. No TD3, a maximização $\max_a$ do alvo do Q-learning é substituída por uma política parametrizada, o ator, e três modificações do algoritmo reduzem a propagação dos erros de estimação do crítico para a política.

# Motivação

Consideramos o problema de controle do robô de autoequilíbrio da Yahboom (STM32 Balance Car), um pêndulo invertido sobre duas rodas. A cada 5 ms, o controlador lê os sensores e define o ciclo de trabalho do PWM dos motores, $A_t \in [-1, 1]$. Em metade dos episódios, o estado inicial é o robô apoiado na haste, inclinado cerca de 30° em relação à vertical. O objetivo é atingir a posição vertical e mantê-la por 5 s, sob parâmetros físicos, ruído de sensor e perturbações sorteados pelo simulador.

O método de controle visto anteriormente na disciplina é o Q-learning (Sutton & Barto, § 6.5):

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

Quando o conjunto de ações é finito, o termo $\max_a Q(S_{t+1}, a)$ é calculado por enumeração. Quando $a \in [-1, 1]$, ele exige a solução de um problema de otimização em cada atualização e para cada estado. Sutton & Barto (§ 9.4) registram que técnicas de controle para ações contínuas eram, naquela versão do livro, um tópico de pesquisa em andamento e sem solução estabelecida. A discretização do PWM em, por exemplo, 21 níveis torna o $\max$ calculável, mas introduz variações bruscas no comando, que a função de recompensa deste ambiente penaliza.

O DDPG (Lapan, 2024, cap. 15) resolve a maximização com uma segunda rede, o ator, treinada para produzir a ação de maior valor segundo o crítico. O TD3 acrescenta três modificações a esse esquema. O RLtools implementa o TD3 (Eschmann et al., 2024, § 3), e foi com essa implementação que treinamos a política executada no microcontrolador do robô.

# Onde isto se encaixa

## Classificação

O método é **por aproximação**: o valor e a política são representados por redes neurais, pois o estado é contínuo (8 variáveis reais) e não admite representação tabular.

É **model-free**: o agente não utiliza $p(s', r \mid s, a)$. O simulador contém as equações do pêndulo, e o controlador LQR usado como linha de base é calculado a partir delas; o TD3 utiliza apenas transições amostradas.

É **off-policy**: a política de comportamento (o ator acrescido de ruído gaussiano, além das versões anteriores do ator cujas transições permanecem no *replay buffer*) difere da política-alvo (o ator atual, sem ruído). Lapan (cap. 15) aponta essa propriedade como a principal vantagem do DDPG, pois ela permite reutilizar o *replay buffer* do DQN. Como no Q-learning, o alvo estima um valor de ação, no qual a primeira ação já está fixada, e por isso dispensa *importance sampling* (Sutton & Barto, § 5.5).

É um método de **controle**: o objetivo é obter a política, e o crítico é empregado para estimar o gradiente dessa política.

A tarefa é **episódica** (Sutton & Barto, § 3.3). O episódio termina quando o robô cai. O simulador também interrompe o episódio após 1000 passos; esse limite de tempo é uma restrição da simulação e não define um estado terminal da tarefa. Na formalização, mostramos como essa distinção entra no alvo.

## Genealogia

O TD3 deriva do Q-learning por três etapas sucessivas. Escrevendo as regras de atualização em sequência, verificamos que apenas o **alvo** se altera. Denotamos esse alvo por $U_t$; Sutton & Barto o denotam por $V_t$ no § 9.2 e por $Q_t$ no § 9.4.

| Método | Alvo $U_t$ | Alteração |
|---|---|---|
| Q-learning (S&B § 6.5) | $R_{t+1} + \gamma \max_a Q(S_{t+1}, a)$ | representação tabular |
| DQN (Lapan, cap. 6) | $R_{t+1} + \gamma \max_a \hat q(S_{t+1}, a, \mathbf w^-)$ | rede neural, *replay buffer* e rede-alvo $\mathbf w^-$ |
| DDPG (Lapan, cap. 15) | $R_{t+1} + \gamma\, \hat q(S_{t+1}, \pi_{\theta^-}(S_{t+1}), \mathbf w^-)$ | $\max_a$ substituído pelo ator $\pi_\theta$ |
| TD3 (RLtools) | $R_{t+1} + \gamma \min_{i=1,2} \hat q(S_{t+1}, \tilde A_{t+1}, \mathbf w_i^-)$ | dois críticos e o mínimo; $\tilde A_{t+1}$ com ruído; atualização atrasada do ator |

Nos quatro casos, o crítico é atualizado pela regra de gradiente para valores de ação de Sutton & Barto (§ 9.4):

$$\mathbf w \leftarrow \mathbf w + \alpha \left[ U_t - \hat q(S_t, A_t, \mathbf w) \right] \nabla \hat q(S_t, A_t, \mathbf w)$$

A forma da atualização é a mesma; o TD3 altera a origem da ação usada no alvo e o número de estimadores combinados nele.

## Tabela de símbolos

Lapan e o RLtools usam outra nomenclatura. O texto e o código adotam a notação da primeira coluna.

| Disciplina | Lapan (2024) | RLtools (`rl/algorithms/td3/`) | Significado |
|---|---|---|---|
| $S_t, A_t, R_{t+1}, S_{t+1}$ | $s, a, r, s'$ | `observations_current`, `actions_current`, `rewards`, `observations_next` | transição |
| $\pi_\theta(s)$ | $\mu(s)$ | `actor` | política determinística |
| $\hat q(s, a, \mathbf w_i)$, $i = 1, 2$ | $Q(s, a)$; $Q_1, Q_2$ no SAC | `critics[0]`, `critics[1]` | estimativa de $q_\pi(s, a)$ |
| $\theta^-$, $\mathbf w_i^-$ | rede-alvo (`tgt_act_net`, `tgt_crt_net`) | `actor_target`, `critics_target` | redes-alvo |
| $U_t$ | `q_ref_v` | `target_action_value` | alvo da atualização |
| $\text{term}_{t+1}$ | `dones_mask` | `terminated` | 1 se $S_{t+1}$ é terminal |
| $\mathcal D$ | *replay buffer* | `REPLAY_BUFFER_CAP` | memória de transições |
| $\alpha$ | `LEARNING_RATE` | `OPTIMIZER_ALPHA` | passo do Adam |
| $\gamma$ | $\gamma$ | `GAMMA` | desconto |
| $1 - \tau$ | `alpha` do `alpha_sync` | `ACTOR_POLYAK`, `CRITIC_POLYAK` | peso da rede-alvo na média de Polyak |
| $d$ | (não há) | `ACTOR_TRAINING_INTERVAL` | período de atualização do ator |
| $\sigma$ | $\epsilon$ (ou processo OU) | `EXPLORATION_NOISE` | desvio do ruído de exploração |
| $\tilde\sigma$, $c$ | (não há) | `TARGET_NEXT_ACTION_NOISE_STD`, `_CLIP` | suavização do alvo |

## Hipóteses

O método pressupõe um MDP, mas a observação do robô não é o estado. A observação tem 8 componentes: o ângulo estimado por um filtro de Kalman, a leitura do giroscópio, a velocidade e a posição medidas pelos encoders e as quatro ações anteriores. O estado da dinâmica (posição, velocidade, ângulo e velocidade angular) não é observado diretamente, e o simulador sorteia, por episódio, um atraso de 0 ou 1 período entre a decisão e a aplicação do PWM. O histórico de ações incluído na observação recupera parcialmente a propriedade de Markov perdida com esse atraso.

O método pressupõe estacionariedade. Cada episódio sorteia parâmetros físicos distintos (massa, atrito, ganho do motor, ângulo da haste), mas a mistura dessas dinâmicas, que é o ambiente visto pelo agente, é estacionária.

O alvo usa $\gamma = 0{,}99 < 1$, embora a tarefa seja episódica. Com 200 decisões por segundo, isso corresponde a um horizonte efetivo de aproximadamente 100 passos, ou 0,5 s.

A hipótese mais restritiva é a de melhoria da política. Sutton & Barto observam que métodos com *bootstrapping* são menos confiáveis sob aproximação de funções do que métodos sem *bootstrapping* (§ 9.5), e que o Q-learning com aproximação pode divergir (notas bibliográficas do cap. 9). O TD3 reúne essas condições: é Q-learning com redes neurais, com *bootstrapping* e com aprendizado off-policy. Não há garantia de convergência, e as três modificações não alteram essa conclusão.

# A ideia

O crítico estima o valor de cada par estado-ação, como no Q-learning. O ator é treinado para produzir, em cada estado, a ação de maior valor segundo o crítico, por ascensão do gradiente do crítico em relação à ação. Os dois são atualizados com minilotes de transições amostradas da memória $\mathcal D$.

Como o ator maximiza o crítico, ele é atraído pelas regiões em que o crítico superestima o valor. Quando isso ocorre, o alvo do crítico passa a incorporar o valor superestimado, e o erro se propaga pelo *bootstrapping*. Lapan (cap. 8) descreve o mesmo fenômeno no DQN, em que o $\max$ da equação de Bellman leva à superestimação de $Q$. No DDPG, o papel do $\max$ é desempenhado pelo ator.

O TD3 introduz três modificações. Treina dois críticos e usa o menor dos dois valores no alvo. Atualiza o ator com frequência menor que a dos críticos. Calcula o alvo com ruído na ação do ator-alvo, o que torna o alvo uma média do crítico em uma vizinhança da ação.

# Formalização

## Atualização do crítico

Para uma política determinística $\pi_\theta$, a equação de Bellman para o valor de ação dispensa a média sobre as ações:

$$q_\pi(s, a) = \mathbb E\left[ R_{t+1} + \gamma\, q_\pi(S_{t+1}, \pi_\theta(S_{t+1})) \mid S_t = s, A_t = a \right]$$

O treinamento do crítico é uma regressão para a versão amostral dessa equação. Para uma transição $(S_t, A_t, R_{t+1}, S_{t+1}, \text{term}_{t+1})$ amostrada de $\mathcal D$, o alvo do DDPG é

$$U_t = R_{t+1} + \gamma\, (1 - \text{term}_{t+1})\, \hat q(S_{t+1}, \pi_{\theta^-}(S_{t+1}), \mathbf w^-)$$

e a função de perda é o erro quadrático médio $\frac{1}{N} \sum (U_t - \hat q(S_t, A_t, \mathbf w))^2$ sobre um minilote de $N$ transições. Como o alvo depende de $\mathbf w^-$, a atualização resultante não é o gradiente de uma função de erro fixa, observação que Sutton & Barto (§ 9.2) fazem para todo alvo com *bootstrapping*.

O fator $(1 - \text{term}_{t+1})$ anula o termo futuro quando o robô cai, pois o estado de queda é terminal e tem valor nulo. No limite de 1000 passos, $\text{term}_{t+1} = 0$, e o alvo mantém o *bootstrapping*. Se o truncamento fosse tratado como estado terminal, o alvo atribuiria valor nulo a estados em que o robô permanece em equilíbrio, o que introduziria um viés na estimativa do crítico.

## Atualização da política

O ator maximiza $J(\theta) = \mathbb E_{S \sim \mathcal D}\left[\hat q(S, \pi_\theta(S), \mathbf w_1)\right]$. Como $\pi_\theta$ é determinística e diferenciável, a regra da cadeia fornece o gradiente sem amostragem de ações:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum \nabla_a \hat q(S, a, \mathbf w_1) \Big|_{a = \pi_\theta(S)} \nabla_\theta \pi_\theta(S)$$

Esse é o gradiente de política determinístico apresentado por Lapan (cap. 15) para o DDPG. O ator substitui o $\max_a$: em vez de resolver a maximização a cada passo, aproxima a ação de maior valor com um passo de gradiente por atualização. No RLtools, apenas o primeiro crítico entra nesse gradiente (`train_actor` usa `critics[0]`).

Uma política determinística não explora por si só. Na camada `td3_sampling` do RLtools, a política de comportamento soma ruído gaussiano à saída do ator e satura o resultado no intervalo do PWM:

$$A_t = \text{clip}\left(\pi_\theta(S_t) + \varepsilon,\ -1,\ 1\right), \qquad \varepsilon \sim \mathcal N(0, \sigma^2)$$

## Q duplo truncado

Lapan (cap. 8) mostra que o DQN superestima $Q$ e atribui a causa ao $\max$ da equação de Bellman: o máximo de estimativas ruidosas tende a exceder o máximo dos valores verdadeiros. O Double DQN corrige esse viés selecionando a ação com uma rede e avaliando-a com outra.

No DDPG, o ator realiza a maximização, e o mesmo viés pode ocorrer. O TD3 do RLtools treina dois críticos com o mesmo alvo e usa, no alvo, o menor dos dois valores:

$$U_t = R_{t+1} + \gamma\, (1 - \text{term}_{t+1}) \min_{i=1,2} \hat q(S_{t+1}, \tilde A_{t+1}, \mathbf w_i^-)$$

Lapan descreve o mesmo procedimento no SAC (cap. 16), sob o nome *clipped double-Q*, com a mesma finalidade: reduzir a superestimação de $Q$. Em contrapartida, o mínimo pode subestimar o valor. O script [`maximization_bias.py`](./scripts/maximization_bias.py) compara os três alvos num caso em que todas as ações têm valor verdadeiro nulo:

![viés de maximização](./media/maximization_bias.png)

Com 10 ações e erro de desvio-padrão 1, o $\max$ superestima o valor em 1,5; o alvo do Double DQN não apresenta viés médio; o mínimo de dois estimadores subestima em 0,05.

## Atualização atrasada

No RLtools, os críticos são atualizados a cada passo, e o ator e as redes-alvo a cada $d = 2$ passos (`ACTOR_TRAINING_INTERVAL`, `ACTOR_TARGET_UPDATE_INTERVAL` e `CRITIC_TARGET_UPDATE_INTERVAL` em `td3.h`). Nossa interpretação é a seguinte: como o gradiente do ator é calculado a partir do crítico, duas atualizações do crítico para cada atualização do ator fazem a política seguir uma estimativa de valor mais ajustada. O experimento testa essa interpretação.

As redes-alvo acompanham as redes treinadas por média de Polyak, o mesmo procedimento que Lapan (cap. 15) chama de *soft sync* no DDPG. Com $1 - \tau = 0{,}995$ (`POLYAK` no RLtools):

$$\mathbf w_i^- \leftarrow \tau\, \mathbf w_i + (1 - \tau)\, \mathbf w_i^-, \qquad \theta^- \leftarrow \tau\, \theta + (1 - \tau)\, \theta^-$$

## Suavização da política-alvo

O RLtools soma ruído truncado à ação do ator-alvo antes de calcular o alvo (`noisy_next_actions`):

$$\tilde A_{t+1} = \text{clip}\left( \pi_{\theta^-}(S_{t+1}) + \text{clip}(\tilde\varepsilon, -c, c),\ -1,\ 1 \right), \qquad \tilde\varepsilon \sim \mathcal N(0, \tilde\sigma^2)$$

com $\tilde\sigma = 0{,}2$ e $c = 0{,}5$. Em esperança sobre o ruído, o alvo passa a ser o valor médio do crítico em uma vizinhança da ação do ator-alvo. Erros de $\hat q$ restritos a uma região pequena do espaço de ações têm, portanto, peso reduzido no alvo.

# Pseudocódigo

```
TD3 (como no RLtools)

Entradas: σ, σ̃, c, d, τ, γ, α, N, N_warmup
Inicialize os críticos q̂(·,·,w_1), q̂(·,·,w_2) e o ator π_θ com pesos aleatórios
Inicialize as redes-alvo: w_1⁻ ← w_1, w_2⁻ ← w_2, θ⁻ ← θ
Inicialize a memória 𝒟 vazia
Para cada episódio:
    Inicialize S_0
    Para t = 0, 1, 2, ... até S_t ser terminal ou o corte de tempo:
        Se t < N_warmup: A_t ~ Uniforme(−1, 1)
        Senão:           A_t ← clip(π_θ(S_t) + ε, −1, 1),  ε ~ 𝒩(0, σ²)
        Execute A_t; observe R_{t+1}, S_{t+1} e term_{t+1}
        Guarde (S_t, A_t, R_{t+1}, S_{t+1}, term_{t+1}) em 𝒟
        Sorteie N transições (S, A, R, S', term) de 𝒟
        Ã' ← clip(π_θ⁻(S') + clip(ε̃, −c, c), −1, 1),  ε̃ ~ 𝒩(0, σ̃²)
        U ← R + γ (1 − term) min_{i=1,2} q̂(S', Ã', w_i⁻)
        Para i = 1, 2:  w_i ← w_i − α ∇ (1/N) Σ (U − q̂(S, A, w_i))²
        Se t mod d = 0:
            θ ← θ + α (1/N) Σ ∇_a q̂(S, a, w_1)|_{a=π_θ(S)} ∇_θ π_θ(S)
            w_i⁻ ← τ w_i + (1 − τ) w_i⁻,   θ⁻ ← τ θ + (1 − τ) θ⁻
```

O índice $t$ conta os passos de treino acumulados, e não os passos de cada episódio. Nos $N_{\text{warmup}} = 10\,000$ primeiros passos, as ações são amostradas de uma distribuição uniforme (comentário de `N_WARMUP_STEPS` em `rl/algorithms/td3/loop/core/config.h`).

# Implementação

## Ambiente

O `BalancerEnv` ([`scripts/balancer/`](./scripts/balancer/)) é um ambiente Gymnasium que modela o robô de autoequilíbrio da Yahboom, integrado a 1 kHz. O modelo inclui o motor DC com redução 1:30, os encoders, a IMU com filtro de Kalman e a haste de apoio. A observação $S_t \in \mathbb R^8$ coincide com a do firmware, normalizada, e a ação é o ciclo de trabalho do PWM, comum às duas rodas.

A recompensa combina um custo quadrático, na forma do custo de um LQR, com um bônus pela permanência fora da haste:

$$R_{t+1} = c\,[\text{fora da haste}] - \left( w_\theta \theta^2 + w_{\dot\theta} \dot\theta^2 + w_x x^2 + w_{\dot x} \dot x^2 \right) - C_a$$

em que $C_a$ é o custo associado à ação:

$$C_a = w_a A_t^2 + w_{\Delta a} (A_t - A_{t-1})^2 + w_{\Delta^2 a} (A_t - 2A_{t-1} + A_{t-2})^2$$

Os pesos são $c = 1$, $w_\theta = 1$, $w_{\dot\theta} = 0{,}05$, $w_x = 0{,}5$, $w_{\dot x} = 0{,}1$, $w_a = 0{,}01$ e $w_{\Delta a} = w_{\Delta^2 a} = 0{,}1$. Metade dos episódios começa com o robô na haste, e o bônus só é concedido depois que ele sai dela. Os dois últimos termos de $C_a$ penalizam oscilações de alta frequência no PWM. O episódio termina ($\text{term}_{t+1} = 1$) quando o robô retorna à haste depois de tê-la deixado, quando permanece nela por mais de 200 ms, ou quando se desloca mais de 1 m.

## Correspondência com o RLtools

O treinamento usa o TD3 do RLtools (pacote `rltools` 2.2.1), uma biblioteca de aprendizado por reforço profundo em C++, *header-only* e sem dependências, que executa o mesmo código em computadores e em microcontroladores (Eschmann et al., 2024, § 3). Os testes de inferência do artigo incluem o STM32H743 (Eschmann et al., 2024, Tabela 1 e Apêndice E), o mesmo microcontrolador que executa a política neste projeto. Cada símbolo do pseudocódigo corresponde a um parâmetro da biblioteca. Os valores são os padrões de `rl/algorithms/td3/td3.h`, exceto o tamanho do minilote e a arquitetura das redes:

| Pseudocódigo | RLtools | Valor |
|---|---|---|
| $\gamma$ | `GAMMA` | 0,99 |
| $N$ | `ACTOR_BATCH_SIZE`, `CRITIC_BATCH_SIZE` | 256 (padrão: 100) |
| $d$ | `ACTOR_TRAINING_INTERVAL`, `*_TARGET_UPDATE_INTERVAL` | 2 |
| $1 - \tau$ | `ACTOR_POLYAK`, `CRITIC_POLYAK` | 0,995 |
| $\tilde\sigma$, $c$ | `TARGET_NEXT_ACTION_NOISE_STD`, `_CLIP` | 0,2 e 0,5 |
| $\sigma$ | `EXPLORATION_NOISE` | 0,1 |
| $\alpha$ | `OPTIMIZER_ALPHA` (Adam) | $10^{-3}$ |
| $N_{\text{warmup}}$ | `N_WARMUP_STEPS` | 10 000 |
| $\pi_\theta$ | ator 8 → 32 → 32 → 1, `tanh` | executado no Cortex-M7 |
| $\hat q(\cdot, \cdot, \mathbf w_i)$ | crítico 9 → 64 → 64 → 1, ReLU | usado apenas no treino |

O RLtools não oferece parâmetro para desativar o Q duplo truncado. Essa modificação corresponde a uma única linha de `rl/algorithms/td3/operations_generic.h` (função `target_action_values`):

```cpp
T min_next_state_action_value = math::min(device.math, value_critic_1, value_critic_2);
```

Para a ablação, o script [`td3.py`](./scripts/td3.py) copia os headers e substitui essa linha por `= value_critic_1`. Os dois críticos continuam sendo treinados; altera-se apenas o alvo.

## Sensibilidade aos hiperparâmetros

- Com $\sigma$ muito pequeno, nenhuma transição com o bônus entra na memória e o agente não sai da haste; com $\sigma$ muito grande, o ruído desestabiliza o robô já equilibrado.
- Com $\tau$ grande, a rede-alvo acompanha de perto o crítico, e o alvo perde estabilidade.
- Com $\gamma \to 1$, o horizonte efetivo excede a escala de tempo do equilíbrio, e a variância do alvo aumenta.
- O ator tem dimensão reduzida porque é executado no microcontrolador a cada 5 ms; o crítico, usado apenas no treinamento, pode ser maior.

# Experimento: ablação das modificações

Perguntamos qual é o efeito de remover cada uma das três modificações do TD3. A partir da formalização, esperávamos que o DDPG, sem nenhuma delas, apresentasse desempenho inferior e maior variabilidade entre sementes, e que o Q duplo truncado fosse a modificação de maior efeito isolado, por ser a única que atua diretamente sobre o viés do $\max$.

Cada variante foi treinada por 150 mil passos com 5 sementes (0 a 4). A cada 5 mil passos, avaliamos a política sem ruído em 20 episódios; ao final, em 100 episódios com as sementes 10000 a 10099, as mesmas usadas para o LQR e para o controlador de fábrica. O experimento é reproduzido com `python scripts/td3.py --ablation` (26 min em 14 núcleos), e os dados estão em [`resultados/`](./resultados/).

![ablação](./media/ablation.png)

| Variante | Sucesso final (média e faixa) | Retorno final | Sucesso médio após 100 mil passos | Pior avaliação após 100 mil passos |
|---|---|---|---|---|
| TD3 | 0,92 (0,85 a 0,96) | 867 (767 a 927) | 0,90 | 0,65 |
| sem Q duplo truncado | 0,77 (0,57 a 0,92) | 768 | 0,82 | 0,20 |
| sem atualização atrasada | 0,86 (0,68 a 0,98) | 836 | 0,84 | 0,25 |
| sem suavização | 0,79 (0,44 a 0,95) | 805 | 0,73 | 0,10 |
| DDPG (sem as três) | 0,70 (0,27 a 0,96) | 740 | 0,72 | 0,05 |
| LQR (modelo linearizado) | 0,94 | 904 | | |
| Yahboom (firmware de fábrica) | 0,84 | 637 | | |

O TD3 completo apresenta o maior sucesso médio, o maior retorno e a menor faixa entre sementes. A remoção de qualquer modificação reduz a média e amplia a faixa, e a remoção das três produz o pior resultado: uma das sementes do DDPG termina com sucesso de 0,27. A última coluna mostra o mesmo efeito ao longo do treinamento. Após 100 mil passos, a pior avaliação do TD3 foi 0,65; nas variantes com uma modificação removida, ela chegou a 0,10 e 0,20, e no DDPG a 0,05. O resultado é consistente com a formulação inicial: com as três modificações, os erros do crítico deixam de degradar a política já obtida.

Nos primeiros passos, observamos o comportamento oposto. O DDPG atinge sucesso médio de 0,7 com 25 mil passos, antes do TD3 (30 mil). Uma explicação compatível com a formalização é que, sem atraso, o ator recebe o dobro de atualizações e, sem o mínimo, o crítico é otimista. A variante sem suavização é a que demora mais para atingir esse nível (70 mil passos). Nossa hipótese é que, com o alvo calculado em um único ponto, o crítico demora mais para se tornar suave o suficiente para fornecer gradientes úteis ao ator; o experimento não mede essa grandeza diretamente.

A hipótese de que o Q duplo truncado teria o maior efeito isolado não se confirmou. Com 5 sementes, as faixas das três ablações individuais se sobrepõem, e o experimento não permite ordenar as modificações por importância. Ele distingue o TD3 completo do DDPG e mostra a variabilidade entre sementes. Eschmann et al. (2024, Apêndice G) relatam que sementes atípicas afetam a média do retorno final mesmo com 100 sementes; por isso reportamos, além da média, a faixa entre o mínimo e o máximo.

As linhas de base situam esses valores. O LQR, calculado a partir do modelo do robô, atinge sucesso de 0,94 sem treinamento, valor ligeiramente superior ao do TD3. O controlador de fábrica atinge 0,84 e um retorno menor, pois seu PWM com zona morta produz variações bruscas de comando, penalizadas pela recompensa. O TD3, treinado apenas com transições, supera o controlador de fábrica e se aproxima do LQR.

# Limites

O TD3 não tem garantia de convergência (Sutton & Barto, § 9.5 e notas do cap. 9). As três modificações reduzem a frequência de degradações da política, mas não as eliminam: mesmo o TD3 completo oscila entre avaliações, e uma das sementes cai para sucesso de 0,65 25 mil passos depois de ter atingido 1,0. Por isso, a política embarcada é selecionada entre os *checkpoints* por uma avaliação com sementes distintas das de teste, etapa externa ao algoritmo.

O método é sensível a hiperparâmetros e a sementes. Usamos os valores padrão do RLtools, sem busca de hiperparâmetros para este ambiente. Com 5 sementes, as diferenças entre as três ablações individuais não são distinguíveis da variabilidade entre sementes.

O custo em amostras inviabiliza o treinamento no robô físico: 150 mil passos correspondem a 12,5 minutos de interação a 200 Hz, em grande parte com episódios que terminam em queda. O treinamento é feito em simulação, com parâmetros físicos sorteados a cada episódio, e a transferência para o robô permanece uma hipótese a ser verificada experimentalmente.

Quando há um modelo linear adequado, um controlador clássico como o LQR atinge desempenho equivalente sem treinamento. Esperamos que o TD3 seja vantajoso quando o modelo é impreciso ou fortemente não linear, ou quando o objetivo é expresso com mais facilidade como recompensa do que como custo quadrático.

A exploração é a principal limitação remanescente. A política é determinística, e a exploração depende de um ruído gaussiano de desvio fixo, escolhido manualmente. O SAC (Lapan, cap. 16) trata essa questão: a política passa a ser estocástica, $\pi_\theta(\cdot \mid s)$, e a recompensa recebe um bônus proporcional à entropia da política, de modo que o grau de exploração passa a fazer parte do problema de otimização. O SAC também utiliza o mínimo de dois críticos.

# Referências

- **Sutton, R. S.; Barto, A. G.** _Reinforcement Learning: An Introduction_. 2. ed., versão em preparação (2015), o PDF usado neste material. § 3.3 (retornos e tarefas episódicas), § 5.5 (predição off-policy e *importance sampling*), § 6.5 (Q-learning), § 9.2 (métodos de gradiente e alvos com *bootstrapping*), § 9.4 (controle com aproximação de funções; ações contínuas como problema em aberto), § 9.5 (*bootstrapping* com aproximação), notas bibliográficas do cap. 9 (divergência do Q-learning com aproximação), § 11.1 (ator-crítico).
- **Lapan, M.** _Deep Reinforcement Learning Hands-On_. 3. ed. Packt, 2024. Cap. 6 (DQN, *replay buffer* e rede-alvo), cap. 8 (superestimação de $Q$ e Double DQN), cap. 15 (_Continuous Action Space_: DDPG, gradiente determinístico, exploração gaussiana e por processo de Ornstein-Uhlenbeck, *soft sync* das redes-alvo), cap. 16 (_Trust Regions_, seção SAC: entropia e *clipped double-Q*).
- **Eschmann, J.; Albani, D.; Loianno, G.** RLtools: A Fast, Portable Deep Reinforcement Learning Library for Continuous Control. _Journal of Machine Learning Research_, v. 25, p. 1-19, 2024. arXiv:2306.03530. § 3 (arquitetura e algoritmos implementados, entre eles o TD3), Tabela 1 e Apêndice E (inferência em microcontroladores, incluindo o STM32H743), Apêndice G (variabilidade entre sementes e média interquantil).
- **RLtools**, pacote `rltools` 2.2.1. Implementação do TD3 usada no treino e fonte das três modificações: `rl/algorithms/td3/td3.h` (hiperparâmetros padrão), `rl/algorithms/td3/operations_generic.h` (`target_action_values`, `noisy_next_actions`, `train_actor`, atualização de Polyak), `rl/algorithms/td3/loop/core/` (intervalos de treino e aquecimento), `nn/layers/td3_sampling/` (ruído de exploração).
- O `BalancerEnv` e os controladores LQR e Yahboom vêm do projeto de mestrado do autor (repositório `embedded-rl`), reaproveitados sem alteração em `scripts/balancer/`.

## Uso de IA

Claude Code (Anthropic) ajudou a estruturar o texto, escrever e revisar a escrita.
