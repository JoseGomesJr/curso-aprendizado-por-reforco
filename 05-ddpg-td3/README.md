# DDPG e TD3: Q-learning com ações contínuas

Autoria: José Gomes · 2026.2 · PPGI071 Aprendizado por Reforço (UFAL)\
Referência: Fujimoto, van Hoof e Meger (2018); Lapan (2024), cap. 15; Sutton & Barto (2018), §§ 6.5, 6.7, 9.3, 11.3 e 13.7\

[Versão em PDF](./material.pdf) · [scripts](./scripts/) · trilha C10 da [avaliação](../avaliacao/README.md)

A ideia central desta aula: **o TD3 é o Q-learning levado a ações contínuas, e cada um dos seus três truques corrige um jeito de o $\max$ aproximado enganar o agente.**

# Motivação

O robô desta aula é um pêndulo invertido sobre duas rodas, do tamanho de um livro. A cada 5 ms ele lê os sensores e decide o PWM dos motores, um número real $A_t \in [-1, 1]$. Começa deitado sobre uma haste de apoio, a uns 30° da vertical, e precisa se levantar e ficar em pé por 5 s, enquanto o simulador sorteia massas, atritos, ruído de sensor e empurrões.

Com o que vimos até aqui, o caminho natural seria o Q-learning (Sutton & Barto, 2018, § 6.5):

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

O problema está no $\max_a$. Com um número finito de ações, ele é uma varredura. Com $a \in [-1, 1]$, é um problema de otimização a ser resolvido a cada passo de atualização, para cada estado. Discretizar o PWM em, digamos, 21 níveis resolve o $\max$, mas joga fora a suavidade que o motor pede: a recompensa deste ambiente pune trocas bruscas de PWM, e uma tabela de 21 níveis produz exatamente isso.

O DDPG troca o $\max$ por uma rede, o ator, que aprende a apontar a ação que maximiza o crítico. O TD3 percebe que esse $\max$ aprendido herda, e piora, os vícios do $\max$ exato, e acrescenta três correções. É o algoritmo que treinou a política que hoje roda no microcontrolador do robô.

# Onde isto se encaixa

## Classificação

O método é **por aproximação**: tanto o valor quanto a política são redes neurais, porque o estado é contínuo (8 números reais) e não cabe em tabela.

É **model-free**: o agente nunca consulta $p(s', r \mid s, a)$. O simulador tem as equações do pêndulo, e o controlador LQR que usamos como linha de base é calculado a partir delas. O TD3 só vê transições.

É **off-policy**: a política que gera os dados (o ator mais ruído gaussiano, e versões antigas dele, guardadas no *replay buffer*) é diferente da política-alvo (o ator atual, sem ruído). É o mesmo arranjo do Q-learning, e pelo mesmo motivo dispensa *importance sampling*: o alvo é um valor de ação, que já fixa a primeira ação.

É um método de **controle**: o objetivo é a política, e o crítico é um meio.

A tarefa é **episódica** (Sutton & Barto, 2018, § 3.4). O episódio termina quando o robô cai, e o simulador ainda corta o episódio em 1000 passos. O corte é um limite de tempo da simulação, e não faz parte da tarefa; a diferença aparece no alvo, na formalização.

## Genealogia

O TD3 descende do Q-learning em três gerações. As regras de atualização, uma embaixo da outra, mostram o que muda em cada uma: só o **alvo** $U_t$ (a notação do § 9.3 do Sutton & Barto para o alvo de uma atualização por gradiente).

| Método | Alvo $U_t$ | O que mudou |
|---|---|---|
| Q-learning (S&B § 6.5) | $R_{t+1} + \gamma \max_a Q(S_{t+1}, a)$ | tabela |
| DQN (Lapan, cap. 6; S&B § 16.5) | $R_{t+1} + \gamma \max_a \hat q(S_{t+1}, a, \mathbf w^-)$ | rede, *replay buffer* e rede-alvo $\mathbf w^-$ |
| DDPG (Lapan, cap. 15) | $R_{t+1} + \gamma\, \hat q(S_{t+1}, \pi_{\theta^-}(S_{t+1}), \mathbf w^-)$ | o $\max_a$ vira o ator $\pi_\theta$ |
| TD3 (Fujimoto et al., 2018) | $R_{t+1} + \gamma \min_{i=1,2} \hat q(S_{t+1}, \tilde A_{t+1}, \mathbf w_i^-)$ | dois críticos e o mínimo; $\tilde A_{t+1}$ com ruído; ator atualizado com atraso |

Nas quatro linhas, o crítico é atualizado por semigradiente (S&B § 9.3 e § 10.1):

$$\mathbf w \leftarrow \mathbf w + \alpha \left[ U_t - \hat q(S_t, A_t, \mathbf w) \right] \nabla \hat q(S_t, A_t, \mathbf w)$$

A forma é a mesma da linha de cima. O que o TD3 muda é de onde vem a ação no alvo e quantos críticos dão palpite.

## Tabela de símbolos

As fontes usam letras diferentes, e duas delas colidem com as nossas. O Fujimoto chama de $\theta$ os pesos do **crítico** e de $\phi$ os do ator; aqui $\theta$ é sempre a política, como no Sutton & Barto. O Fujimoto também usa $d$ para duas coisas: o indicador de fim de episódio e o atraso do ator.

| Disciplina | Fujimoto et al. (2018) | Lapan (2024) | RLtools (`td3.h`) | O que é |
|---|---|---|---|---|
| $S_t, A_t, R_{t+1}, S_{t+1}$ | $s, a, r, s'$ | $s, a, r, s'$ | `observation`, `action`, `reward`, `next_observation` | transição |
| $\pi_\theta(s)$ | $\pi_\phi(s)$ | $\mu(s)$ | ator | política determinística |
| $\hat q(s, a, \mathbf w_i)$, $i = 1, 2$ | $Q_{\theta_i}(s, a)$ | $Q(s, a)$ | `critic_1`, `critic_2` | estimativa de $q_\pi(s, a)$ |
| $\theta^-$, $\mathbf w_i^-$ | $\phi'$, $\theta_i'$ | redes-alvo | `actor_target`, `critic_target_*` | redes-alvo |
| $U_t$ | $y$ | $Q_{ref}$ | `target_action_value` | alvo da atualização |
| $\text{term}_{t+1}$ | $d$ | `done` | `terminated` | 1 se $S_{t+1}$ é terminal |
| $\mathcal D$ | $\mathcal B$ | *replay buffer* | `REPLAY_BUFFER_CAP` | memória de transições |
| $\alpha$ | (taxa do Adam) | `lr` | `OPTIMIZER_ALPHA` | passo |
| $\gamma$ | $\gamma$ | $\gamma$ | `GAMMA` | desconto |
| $\tau$ | $\tau$ | (`alpha` do *sync*) | `1 - POLYAK` | passo da média de Polyak |
| $d$ | $d$ | (não há) | `ACTOR_TRAINING_INTERVAL` | atraso do ator |
| $\sigma$ | $\sigma$ | $\epsilon$ (e processo OU) | `EXPLORATION_NOISE` | ruído de exploração |
| $\tilde\sigma$, $c$ | $\tilde\sigma$, $c$ | (não há) | `TARGET_NEXT_ACTION_NOISE_STD`, `_CLIP` | suavização do alvo |

## Hipóteses

O método assume um MDP, e a observação do robô não é o estado. São 8 números: o ângulo estimado por um filtro de Kalman, o giroscópio, a velocidade e a posição dos encoders, e as quatro últimas ações. O estado verdadeiro (posição, velocidade, ângulo, velocidade angular) não aparece, e o simulador ainda sorteia por episódio um atraso de 0 ou 1 período entre a decisão e o PWM. O histórico de ações na observação existe para recuperar, em parte, a propriedade de Markov que esse atraso quebra.

O método assume estacionariedade, e cada episódio sorteia outra física (massa, atrito, ganho do motor, ângulo da haste). Para o agente, o ambiente é a mistura dessas físicas, que é estacionária.

O alvo usa $\gamma = 0{,}99 < 1$ mesmo numa tarefa episódica. A 200 decisões por segundo, isso dá um horizonte efetivo de uns 100 passos (meio segundo), o que mantém limitada a variância do alvo do crítico.

A hipótese mais frágil é a da melhoria de política. O TD3 junta aproximação de funções, *bootstrapping* e aprendizado off-policy, os três ingredientes da **tríade mortal** (S&B § 11.3). Nada garante convergência, e os três truques reduzem o risco de divergência sem eliminá-lo.

# A ideia

O crítico aprende quanto vale cada par estado-ação, como no Q-learning. O ator aprende, para cada estado, a ação que o crítico avalia melhor. Para isso ele sobe o gradiente do crítico em relação à ação. A cada passo, o par se alimenta de transições antigas, sorteadas da memória.

O ponto fraco é que o ator procura picos no crítico, e um crítico treinado por regressão tem picos falsos. Quando o ator encontra um, o alvo do crítico passa a usar esse valor inflado, o erro entra no *bootstrapping* e se propaga para os estados anteriores. É o viés de maximização do § 6.7 do Sutton & Barto, agora com uma rede fazendo o papel do $\max$.

O TD3 ataca o problema por três lados. Treina dois críticos e usa o mais pessimista no alvo. Atualiza o ator com menos frequência que os críticos, para que ele não persiga um crítico que ainda está errado. E calcula o alvo numa vizinhança da ação do ator, para que um pico estreito não valha mais que o terreno em volta dele.

# Formalização

## O crítico: o alvo do Q-learning sem o $\max$

Para uma política determinística $\pi_\theta$, a equação de Bellman do valor de ação perde a média sobre as ações:

$$q_\pi(s, a) = \mathbb E\left[ R_{t+1} + \gamma\, q_\pi(S_{t+1}, \pi_\theta(S_{t+1})) \mid S_t = s, A_t = a \right]$$

O crítico vira uma regressão para o alvo amostral dessa equação. Com uma transição $(S_t, A_t, R_{t+1}, S_{t+1}, \text{term}_{t+1})$ tirada de $\mathcal D$, o alvo do DDPG é

$$U_t = R_{t+1} + \gamma\, (1 - \text{term}_{t+1})\, \hat q(S_{t+1}, \pi_{\theta^-}(S_{t+1}), \mathbf w^-)$$

e a perda é o erro quadrático médio $\frac{1}{N} \sum (U_t - \hat q(S_t, A_t, \mathbf w))^2$ num lote de $N$ transições.

O fator $(1 - \text{term}_{t+1})$ zera o futuro quando o robô cai, porque o estado de queda é terminal e vale zero. No corte de 1000 passos, $\text{term}_{t+1} = 0$: o robô não caiu, o futuro continua existindo, e o alvo mantém o *bootstrap*. Tratar o corte como queda ensinaria ao crítico que ficar em pé no passo 999 vale zero.

## O ator: subir o gradiente do crítico

O ator quer maximizar $J(\theta) = \mathbb E_{S \sim \mathcal D}\left[\hat q(S, \pi_\theta(S), \mathbf w_1)\right]$. Como $\pi_\theta$ é determinística e diferenciável, a regra da cadeia dá o gradiente sem amostrar ações:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum \nabla_a \hat q(S, a, \mathbf w_1) \Big|_{a = \pi_\theta(S)} \nabla_\theta \pi_\theta(S)$$

Esse é o teorema do gradiente de política determinístico (Silver et al., 2014), o análogo do teorema do gradiente de política do § 13.2 do Sutton & Barto quando a política deixa de ser uma distribuição. O ator faz o papel do $\max_a$: em vez de procurar a melhor ação a cada passo, ele a aproxima com um passo de gradiente por atualização.

Como $\pi_\theta$ é determinística, ela não explora sozinha. A política de comportamento soma ruído gaussiano e satura no intervalo do PWM:

$$A_t = \text{clip}\left(\pi_\theta(S_t) + \varepsilon,\ -1,\ 1\right), \qquad \varepsilon \sim \mathcal N(0, \sigma^2)$$

## Truque 1: Q duplo truncado

O § 6.7 do Sutton & Barto mostra que o máximo de estimativas sem viés é uma estimativa com viés para cima: $\mathbb E[\max_a Q(s, a)] \ge \max_a \mathbb E[Q(s, a)]$. O Double Q-learning corrige isso escolhendo a ação com uma estimativa e avaliando com outra.

No DDPG, o ator faz o $\max$, e o viés reaparece: Fujimoto et al. (2018, § 4.1) medem a superestimação no ator-crítico. No § 4.2 eles mostram que, como o ator muda devagar, duas estimativas treinadas no estilo Double Q ficam correlacionadas demais para se corrigirem. A solução do TD3 é mais conservadora: treinar dois críticos com o mesmo alvo e usar no alvo o menor dos dois.

$$U_t = R_{t+1} + \gamma\, (1 - \text{term}_{t+1}) \min_{i=1,2} \hat q(S_{t+1}, \tilde A_{t+1}, \mathbf w_i^-)$$

O mínimo pode subestimar, e essa troca é deliberada: uma ação subestimada é evitada pelo ator e para de receber atualização, enquanto uma superestimada atrai o ator e contamina os alvos dos estados anteriores. O script [`vies_maximizacao.py`](./scripts/vies_maximizacao.py) mede os três alvos num caso em que todas as ações valem zero:

![viés de maximização](./media/vies_maximizacao.png)

Com 10 ações e erro de desvio 1, o $\max$ superestima em 1,5, o Double Q acerta em média e o mínimo de dois erra 0,05 para baixo.

## Truque 2: atraso do ator e das redes-alvo

O gradiente do ator é o gradiente do crítico. Se o crítico ainda está errado, o ator sobe um morro que não existe, e a política piorada gera alvos piores para o crítico. Fujimoto et al. (2018, § 5.2) propõem atualizar o ator e as redes-alvo só a cada $d = 2$ atualizações dos críticos, para que o erro do crítico caia antes de ser usado.

As redes-alvo seguem as redes treinadas por média de Polyak, com $\tau = 0{,}005$:

$$\mathbf w_i^- \leftarrow \tau\, \mathbf w_i + (1 - \tau)\, \mathbf w_i^-, \qquad \theta^- \leftarrow \tau\, \theta + (1 - \tau)\, \theta^-$$

## Truque 3: suavização da política-alvo

Uma política determinística aproveita qualquer pico estreito do crítico, mesmo que ele seja um erro de regressão. O TD3 calcula o alvo numa vizinhança da ação do ator-alvo (Fujimoto et al., 2018, § 5.3):

$$\tilde A_{t+1} = \text{clip}\left( \pi_{\theta^-}(S_{t+1}) + \text{clip}(\tilde\varepsilon, -c, c),\ -1,\ 1 \right), \qquad \tilde\varepsilon \sim \mathcal N(0, \tilde\sigma^2)$$

com $\tilde\sigma = 0{,}2$ e $c = 0{,}5$. Em média sobre o ruído, o alvo passa a ser o valor esperado numa vizinhança da ação, a mesma intuição do Expected Sarsa (S&B § 6.6): trocar um valor pontual por uma média reduz a variância do alvo. Ações parecidas devem ter valores parecidos, e o alvo passa a impor isso.

# Pseudocódigo

```
TD3

Entradas: σ, σ̃, c, d, τ, γ, α, N
Inicialize os críticos q̂(·,·,w_1), q̂(·,·,w_2) e o ator π_θ com pesos aleatórios
Inicialize as redes-alvo: w_1⁻ ← w_1, w_2⁻ ← w_2, θ⁻ ← θ
Inicialize a memória 𝒟 vazia
Para cada episódio:
    Inicialize S_0
    Para t = 0, 1, 2, ... até S_t ser terminal ou o corte de tempo:
        A_t ← clip(π_θ(S_t) + ε, −1, 1),  ε ~ 𝒩(0, σ²)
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

No RLtools, os $N_{\text{warmup}} = 10\,000$ primeiros passos só enchem a memória, e o atraso vale também para as redes-alvo dos críticos (`CRITIC_TARGET_UPDATE_INTERVAL = 2`), como no código original do Fujimoto.

# Implementação

## O ambiente

O `BalancerEnv` ([`scripts/balancer/`](./scripts/balancer/)) é um ambiente Gymnasium com a dinâmica de um robô de autoequilíbrio comercial (Yahboom), integrada a 1 kHz, com motor DC, redução 1:30, encoders, uma IMU com filtro de Kalman e a haste de apoio. A observação $S_t \in \mathbb R^8$ é a do firmware, normalizada; a ação é o *duty* do PWM, igual nas duas rodas.

A recompensa é a da tarefa de equilíbrio, com o custo quadrático de um LQR e um bônus por estar em pé:

$$R_{t+1} = c\,[\text{fora da haste}] - \left( w_\theta \theta^2 + w_{\dot\theta} \dot\theta^2 + w_x x^2 + w_{\dot x} \dot x^2 \right) - C_a$$

em que $C_a$ é o custo da ação:

$$C_a = w_a A_t^2 + w_{\Delta a} (A_t - A_{t-1})^2 + w_{\Delta^2 a} (A_t - 2A_{t-1} + A_{t-2})^2$$

Os pesos são $c = 1$, $w_\theta = 1$, $w_{\dot\theta} = 0{,}05$, $w_x = 0{,}5$, $w_{\dot x} = 0{,}1$, $w_a = 0{,}01$, $w_{\Delta a} = w_{\Delta^2 a} = 0{,}1$. Metade dos episódios começa na haste, e o bônus só vem depois de sair dela; os dois últimos termos de $C_a$ punem o tremor do PWM, que um agente sem eles aprende a usar. O episódio termina ($\text{term}_{t+1} = 1$) quando o robô volta à haste depois de ter saído, quando passa 200 ms sem sair dela, ou quando anda mais de 1 m.

## Do pseudocódigo ao RLtools

O treino usa o TD3 do RLtools (Eschmann et al., 2024), uma biblioteca em C++ que roda o mesmo código no PC e num microcontrolador. Cada linha do pseudocódigo vira um parâmetro:

| Pseudocódigo | RLtools | Valor |
|---|---|---|
| $\gamma$ | `GAMMA` | 0,99 |
| $N$ | `ACTOR_BATCH_SIZE`, `CRITIC_BATCH_SIZE` | 256 |
| $d$ | `ACTOR_TRAINING_INTERVAL`, `*_TARGET_UPDATE_INTERVAL` | 2 |
| $\tau$ | `1 - ACTOR_POLYAK`, `1 - CRITIC_POLYAK` | 0,005 |
| $\tilde\sigma$, $c$ | `TARGET_NEXT_ACTION_NOISE_STD`, `_CLIP` | 0,2 e 0,5 |
| $\sigma$ | `EXPLORATION_NOISE` | 0,1 |
| $\alpha$ | `OPTIMIZER_ALPHA` (Adam) | $10^{-3}$ |
| $\pi_\theta$ | ator 8 → 32 → 32 → 1, `tanh` | cabe num Cortex-M7 |
| $\hat q(\cdot, \cdot, \mathbf w_i)$ | crítico 9 → 64 → 64 → 1, ReLU | só existe no treino |

O RLtools não tem uma chave para desligar o Q duplo truncado. O truque inteiro mora numa linha de `rl/algorithms/td3/operations_generic.h`:

```cpp
T min_next_state_action_value = math::min(device.math, value_critic_1, value_critic_2);
```

Para a ablação, [`td3.py`](./scripts/td3.py) copia os headers e troca essa linha por `= value_critic_1`. Os dois críticos continuam sendo treinados, e só o alvo muda. É um bom exercício de leitura: o truque que o artigo leva duas páginas para justificar ocupa uma linha de código.

## O que quebra quando muda

- $\sigma$ pequeno demais e o robô nunca sai da haste, porque nenhuma transição com o bônus chega à memória. Grande demais e o ruído derruba o robô que já está em pé.
- Com $\tau$ grande, a rede-alvo acompanha o crítico de perto e o alvo deixa de ser estável, que é o motivo de existir uma rede-alvo.
- Com $\gamma \to 1$, o horizonte cresce além do que importa para o equilíbrio, e a variância do alvo aumenta.
- O ator é pequeno de propósito, porque roda no microcontrolador, a cada 5 ms. O crítico só existe no PC e pode ser maior.

# Experimento: cada truque importa?

A pergunta: **o que acontece com o aprendizado quando tiramos cada um dos três truques?** Pela formalização, a expectativa era que o DDPG, sem nenhum deles, aprendesse pior e com mais variação entre sementes, e que o Q duplo truncado fosse o truque com mais efeito sozinho, porque ataca o viés que os outros dois só amortecem.

Cada variante treinou 150 mil passos com 5 sementes (0 a 4). A cada 5 mil passos, a política sem ruído foi avaliada em 20 episódios; no fim, em 100 episódios com as sementes 10000 a 10099, as mesmas do LQR e do controlador de fábrica. Comando: `python scripts/td3.py --ablacao` (26 min em 14 núcleos); os números estão em [`resultados/`](./resultados/).

![ablação](./media/ablacao.png)

| Variante | Sucesso final (média e faixa) | Retorno final | Sucesso médio após 100 mil passos | Pior avaliação após 100 mil passos |
|---|---|---|---|---|
| TD3 | 0,92 (0,85 a 0,96) | 867 (767 a 927) | 0,90 | 0,65 |
| sem Q duplo truncado | 0,77 (0,57 a 0,92) | 768 | 0,82 | 0,20 |
| sem atraso | 0,86 (0,68 a 0,98) | 836 | 0,84 | 0,25 |
| sem suavização | 0,79 (0,44 a 0,95) | 805 | 0,73 | 0,10 |
| DDPG (sem os três) | 0,70 (0,27 a 0,96) | 740 | 0,72 | 0,05 |
| LQR (modelo linearizado) | 0,94 | 904 | | |
| Yahboom (firmware de fábrica) | 0,84 | 637 | | |

O TD3 completo termina com o maior sucesso médio, o maior retorno e, principalmente, a menor faixa entre sementes. Tirar qualquer truque abaixa a média e alarga a faixa, e tirar os três dá o pior resultado: uma das sementes do DDPG termina com sucesso 0,27. A última coluna mostra o mesmo efeito ao longo do tempo. Depois de 100 mil passos, o TD3 nunca caiu abaixo de 0,65 numa avaliação; as variantes sem um truque chegam a 0,10 ou 0,20, e o DDPG a 0,05. É o que a ideia central da aula prevê: cada truque corrige um jeito de o $\max$ aproximado enganar o agente, e o efeito visível é que um crítico errado deixa de desfazer o que o ator já aprendeu.

No começo da curva, a ordem se inverte. O DDPG chega a 0,7 de sucesso médio em 25 mil passos, antes do TD3 (30 mil). Uma explicação compatível com a formalização: sem atraso, o ator recebe o dobro de atualizações, e sem o mínimo o crítico é otimista, o que empurra o robô para fora da haste mais cedo. A variante sem suavização é a mais lenta (70 mil passos). A hipótese é que, com o alvo calculado num único ponto, o crítico demora mais a ficar liso o bastante para o gradiente do ator apontar na direção certa; o experimento não mede isso diretamente.

A expectativa de que o Q duplo truncado teria, sozinho, o maior efeito não se confirmou. Com 5 sementes, as três ablações individuais ficam com faixas que se sobrepõem, e o experimento não separa qual truque pesa mais. O que ele separa é o TD3 completo do DDPG, e a variabilidade entre sementes como o efeito mais visível. Por isso a figura mostra a faixa entre o mínimo e o máximo e não só a média.

As duas linhas de base dão escala. O LQR, calculado a partir do modelo do robô, chega a 0,94 sem nenhum treino, um pouco acima do TD3. O controlador de fábrica cai mais (0,84) e tem retorno bem menor, porque seu PWM com zona morta é brusco e a recompensa pune isso. O TD3 aprendeu, só com transições, a fazer melhor que o firmware e quase tão bem quanto um controlador ótimo para o modelo linear.

# Limites

O TD3 não tem garantia de convergência. Ele vive dentro da tríade mortal (S&B § 11.3), e os três truques reduzem a frequência das quedas sem eliminá-las: na figura, mesmo o TD3 completo oscila entre avaliações, e uma semente cai a 0,65 de sucesso 25 mil passos depois de ter chegado a 1,0. Na prática, a política que vai para o robô não é a última do treino. Ela é escolhida entre os *checkpoints* por uma avaliação com sementes separadas das de teste, uma etapa que o algoritmo não resolve.

O método é sensível a hiperparâmetros e a sementes. Os valores aqui são os do artigo (Fujimoto et al., 2018, tabela 3), que foram ajustados para o MuJoCo; não fizemos busca para este ambiente. Com 5 sementes, as diferenças entre as três ablações individuais ficam dentro do ruído.

O custo em amostras é alto para um robô real. Cento e cinquenta mil passos são 12,5 minutos de interação a 200 Hz, a maior parte com o robô caindo. Por isso o treino é em simulação, com a física sorteada a cada episódio para que a política sobreviva às diferenças entre o modelo e o robô. Essa transferência é uma hipótese que só o robô testa.

O LQR mostra o limite do outro lado: com um bom modelo linear, um controlador clássico chega ao mesmo lugar sem treino. O TD3 deve valer a pena quando o modelo é ruim ou não linear demais, ou quando o objetivo (aqui, levantar da haste sem trepidar) é mais fácil de escrever como recompensa do que como custo quadrático.

A exploração é o ponto mais fraco que sobra. A política é determinística, e toda a exploração vem de um ruído gaussiano de desvio fixo, escolhido à mão. O passo seguinte é o SAC (Haarnoja et al., 2018), que aprende uma política estocástica e soma a entropia ao retorno, de modo que a quantidade de exploração passa a ser parte do problema de otimização. O SAC, por sua vez, adota o Q duplo truncado do TD3.

# Referências

- **Sutton, R. S.; Barto, A. G.** _Reinforcement Learning: An Introduction_. 2. ed. MIT Press, 2018. § 3.4 (tarefas episódicas), § 5.5 (off-policy), § 6.5 (Q-learning), § 6.6 (Expected Sarsa), § 6.7 (viés de maximização e Double Q-learning), § 9.3 (semigradiente e a notação $U_t$), § 10.1 (controle com semigradiente), § 11.3 (tríade mortal), § 13.2 (teorema do gradiente de política), § 13.7 (ações contínuas), § 16.5 (DQN).
- **Lapan, M.** _Deep Reinforcement Learning Hands-On_. 3. ed. Packt, 2024. Cap. 6 (DQN), cap. 8 (Double DQN), cap. 15 (_Continuous Action Space_, seções _Deep deterministic policy gradients_ e _Exploration_).
- **Fujimoto, S.; van Hoof, H.; Meger, D.** Addressing Function Approximation Error in Actor-Critic Methods. _ICML_, 2018. § 4 (viés no ator-crítico e Q duplo truncado), § 5.2 (atraso), § 5.3 (suavização), tabela 3 (hiperparâmetros). É a fonte principal do TD3.
- **Lillicrap, T. P. et al.** Continuous Control with Deep Reinforcement Learning. _ICLR_, 2016. O DDPG.
- **Silver, D. et al.** Deterministic Policy Gradient Algorithms. _ICML_, 2014. O teorema do gradiente determinístico.
- **van Hasselt, H.** Double Q-learning. _NeurIPS_, 2010.
- **Haarnoja, T. et al.** Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. _ICML_, 2018.
- **Eschmann, J.; Albani, D.; Loianno, G.** RLtools: A Fast, Portable Deep Reinforcement Learning Library for Continuous Control. _JMLR_ 25, 2024. Biblioteca usada no treino (pacote `rltools` 2.2.1).
- O `BalancerEnv` e os controladores LQR e Yahboom vêm do projeto de mestrado do autor (repositório `embedded-rl`), reaproveitados sem alteração em `scripts/balancer/`.

## Divergências entre as fontes

- **Exploração.** O DDPG original e o Lapan (cap. 15) usam um processo de Ornstein-Uhlenbeck. O TD3 usa ruído gaussiano independente, e Fujimoto et al. (2018) relatam que o OU não traz vantagem. Seguimos o TD3.
- **Q duplo.** O Double Q-learning do Sutton & Barto (§ 6.7) e o Double DQN do Lapan (cap. 8) escolhem a ação com uma estimativa e avaliam com a outra. O TD3 usa o mínimo das duas na mesma ação. São correções diferentes para o mesmo viés.
- **Polyak.** No artigo, $\tau$ é o peso da rede treinada; no RLtools, `POLYAK` é o peso da rede-alvo, ou seja, $1 - \tau$.
- **Capítulo do Lapan.** O cardápio da avaliação cita o cap. 16 do Lapan para DDPG e TD3. Na 3ª edição (2024), o DDPG está no cap. 15, e o TD3 não aparece no livro; por isso a fonte do TD3 é o artigo.

## Uso de IA

Claude Code (Anthropic) ajudou a estruturar o texto, escrever os scripts e revisar a escrita.
