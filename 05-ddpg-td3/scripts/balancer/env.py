"""BalancerEnv: ambiente Gymnasium do robô de autoequilíbrio (2D, sagital).

Um passo do ambiente = um período de controle (5 ms):
  1. a ação entra no atuador (atraso de k períodos, duty → tensão)
  2. a planta integra 5 subpassos RK4 de 1 ms com a tensão constante (ZOH)
  3. a IMU e o encoder são lidos; o Kalman atualiza θ̂
  4. a observação é montada (interface.py) e a recompensa é calculada sobre o estado verdadeiro
"""

import math
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np

from . import interface
from .actuator import Actuator
from .dynamics import derivatives, rk4_step
from .params import NOMINAL, DEFAULT_RANDOMIZATION, Params, Randomization, sample_params
from .sensors import Encoder, Imu, KalmanAngle, accel_angle

MAX_EPISODE_STEPS = 1000          # 5 s a 200 Hz
STRUT_MARGIN = math.radians(1.0)  # |θ| ≥ θ_rest − margem conta como apoiado na haste (= queda, depois de levantar)
STANDUP_STEPS = 40                # 200 ms para sair da haste: ~3× o pior caso do Yahboom/LQR (60 ms; mediana 35 ms)
X_LIMIT = 1.0                     # m


@dataclass(frozen=True)
class RewardWeights:
    c: float = 1.0          # bônus de sobrevivência por passo
    theta: float = 1.0
    theta_dot: float = 0.05
    x: float = 0.5
    x_dot: float = 0.1
    action: float = 0.01
    action_rate: float = 0.1
    action_jerk: float = 0.1  # (a − 2a₋₁ + a₋₂)²: zero numa rampa, alto no tremor que alterna o PWM


@dataclass(frozen=True)
class InitRanges:
    """Com prob. p_strut, o robô parte parado apoiado na haste (θ = ±θ_rest); senão, perto da vertical."""
    p_strut: float = 0.5
    theta: float = 0.3      # rad, uniforme em ± (partida perto da vertical)
    theta_dot: float = 1.0  # rad/s
    x: float = 0.2          # m
    x_dot: float = 0.3      # m/s


class BalancerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 200}

    def __init__(self, randomize: bool = True, params: Params = NOMINAL,
                 randomization: Randomization = DEFAULT_RANDOMIZATION,
                 reward: RewardWeights = RewardWeights(), init: InitRanges = InitRanges(),
                 disturbances: bool = True, render_mode: str = None):
        self.base_params = params
        self.randomize = randomize
        self.randomization = randomization
        self.w = reward
        self.init_ranges = init
        self.disturbances = disturbances
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self._viewer = None

        self.action_space = gym.spaces.Box(-1.0, 1.0, (interface.ACTION_DIM,), dtype=np.float32)
        high = np.full(interface.OBS_DIM, np.inf, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)

        self.p = params
        self._np_random = None

    # ------------------------------------------------------------------
    def _make_params(self) -> Params:
        rng = self.np_random
        if self.randomize:
            p = sample_params(rng, self.base_params, self.randomization)
        else:
            p = self.base_params
        if not self.disturbances:
            p = replace(p, force_bias=0.0, push_prob=0.0, push_std=0.0)
        return p

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        self.p = options.get("params") or self._make_params()
        p = self.p

        if "state" in options:
            s = tuple(float(v) for v in options["state"])
        else:
            ir = self.init_ranges
            if rng.random() < ir.p_strut:
                side = 1.0 if rng.random() < 0.5 else -1.0
                s = (rng.uniform(-ir.x, ir.x), 0.0, side * p.theta_rest, 0.0)
            else:
                s = (rng.uniform(-ir.x, ir.x), rng.uniform(-ir.x_dot, ir.x_dot),
                     rng.uniform(-ir.theta, ir.theta), rng.uniform(-ir.theta_dot, ir.theta_dot))
        self.s = s
        self.t = 0
        self.up = abs(s[2]) < p.theta_rest - STRUT_MARGIN
        self.fallen = False
        self.prev_action = 0.0
        self.prev2_action = 0.0
        self.push_force = 0.0
        self.push_left = 0

        self.actuator = Actuator(p)
        self.imu = Imu(p, rng)
        self.encoder = Encoder(p)
        self.encoder.reset(s)
        # o filtro começa convergido (o robô ficou parado antes de soltar)
        self.kalman = KalmanAngle(p.dt_ctrl)
        self.kalman.reset(s[2] + rng.normal(0.0, 0.02), p.gyro_bias)
        self.obs_builder = interface.ObservationBuilder(p.r, p.enc_cpr, p.dt_ctrl)

        _, xdd, _, thdd = derivatives(s, 0.0, 0.0, p)
        obs = self._observe(xdd, thdd)
        self._last_obs, self._last_action = obs, 0.0
        if self.render_mode == "human":
            self.render()
        return obs, self._info(0.0)

    # ------------------------------------------------------------------
    def _observe(self, xdd, thdd):
        gyro, acc_f, acc_u = self.imu.read(self.s, xdd, thdd)
        theta_hat = self.kalman.update(gyro, accel_angle(acc_f, acc_u))
        count, delta = self.encoder.read(self.s)
        self._last_sensors = (theta_hat, gyro, count, delta)
        return self.obs_builder.build(theta_hat, gyro, count, delta)

    def _external_force(self) -> float:
        p = self.p
        if self.push_left > 0:
            self.push_left -= 1
        elif p.push_prob > 0 and self.np_random.random() < p.push_prob:
            self.push_force = float(self.np_random.normal(0.0, p.push_std))
            self.push_left = max(1, int(round(p.push_duration / p.dt_ctrl)))
        push = self.push_force if self.push_left > 0 else 0.0
        return p.force_bias + push

    def step(self, action):
        p = self.p
        a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        v = self.actuator.apply(a)
        force = self._external_force()

        s = self.s
        for _ in range(p.substeps):
            s = rk4_step(s, v, force, p, p.dt_sim)
        self.s = s
        self.t += 1

        _, xdd, _, thdd = derivatives(s, v, force, p)
        self.obs_builder.push_action(a)
        obs = self._observe(xdd, thdd)

        x, xd, th, thd = s
        on_strut = abs(th) >= p.theta_rest - STRUT_MARGIN
        w = self.w
        cost = (w.theta * th * th + w.theta_dot * thd * thd + w.x * x * x + w.x_dot * xd * xd
                + w.action * a * a + w.action_rate * (a - self.prev_action) ** 2
                + w.action_jerk * (a - 2.0 * self.prev_action + self.prev2_action) ** 2)
        reward = (0.0 if on_strut else w.c) - cost  # sem bônus na haste: ficar nela ou arrastá-la nunca compensa
        self.prev2_action, self.prev_action = self.prev_action, a
        self._last_obs, self._last_action = obs, a
        if self.render_mode == "human":
            self.render()

        # queda = voltar à haste depois de levantar; na partida apoiada, até STANDUP_STEPS para sair dela
        self.up = self.up or not on_strut
        self.fallen = on_strut and (self.up or self.t > STANDUP_STEPS)
        terminated = bool(self.fallen or abs(x) > X_LIMIT
                          or not all(math.isfinite(v_) for v_ in s))
        return obs, float(reward), terminated, False, self._info(v, force)

    def _info(self, v_motor, force=0.0):
        x, xd, th, thd = self.s
        return {"x": x, "x_dot": xd, "theta": th, "theta_dot": thd,
                "v_motor": v_motor, "force": force, "t": self.t, "fallen": self.fallen}


    # ------------------------------------------------------------------
    def render(self):
        """rgb_array: quadro HxWx3 (uint8). human: janela matplotlib. Mesmo desenho do web/ui.esm.js."""
        if self.render_mode is None:
            return None
        from .render import draw_frame, HumanViewer
        from . import interface
        x, xd, th, thd = self.s
        state = {"x": x, "theta": th, "force": getattr(self, "push_force", 0.0) if self.push_left > 0 else 0.0,
                 "theta_hat": float(self._last_obs[0]) * interface.THETA_SCALE, "fallen": self.fallen}
        frame = draw_frame(state, self._last_action, self.p, self.t * self.p.dt_ctrl)
        if self.render_mode == "rgb_array":
            return frame
        if self._viewer is None:
            self._viewer = HumanViewer()
        self._viewer.show(frame, self.metadata["render_fps"])

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


ENV_ID = "Balancer-v0"


def register():
    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="balancer.env:BalancerEnv",
                     max_episode_steps=MAX_EPISODE_STEPS)


def make(**kwargs) -> gym.Env:
    """Ambiente com TimeLimit de 1000 passos (o rltools lê o limite de env.spec)."""
    register()
    return gym.make(ENV_ID, disable_env_checker=True, **kwargs)
