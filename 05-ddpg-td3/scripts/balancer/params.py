"""Parâmetros físicos do Yahboom MicroROS self-balancing robot e faixas de randomização.

Tag de cada número:
  C = confirmado em fonte primária (página do produto, datasheet do motor, firmware Yahboom)
  E = estimado; por isso é randomizado no treino e deve ser medido no robô real

Fontes:
  [prod]  ficha técnica do produto (category.yahboom.net, snapshot Wayback 2026-02-13)
  [mot]   github.com/YahboomTechnology/520-DC-Motor, "Motor parameters.doc" (MD520Z30_12V)
  [fw]    firmware STM32 Balance Car V2.0 (mesma placa STM32F103 e motores):
          APP/app_motor.h, APP/app_control.c, BSP/bsp.c, BSP/MPU6050/mpu6050.c
  [ardu]  ArduPilot Tools/Frame_params/Yahboom-balancebot.param
"""

from dataclasses import dataclass, field, asdict, replace
import math

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Params:
    # --- geometria e massa -------------------------------------------------
    m_total: float = 1.02          # kg, C [prod] (versão padrão, 1023,5 g)
    m_wheels: float = 0.08         # kg, as duas rodas com pneu, E
    r: float = 0.0335              # m, raio da roda, C [fw] Diameter_67
    l: float = 0.055               # m, CG do corpo acima do eixo, E (45-65 mm)
    I_b: float = 2.5e-3            # kg m^2, inércia do corpo no CG, E (caixa ~0,15 x 0,08 m)
    I_w: float = 4.5e-5            # kg m^2, inércia das duas rodas (disco, 0,5 m r^2), E
    J_rotor: float = 1.0e-6        # kg m^2, rotor de UM motor 520 (antes da redução), E
    h_imu: float = 0.04            # m, altura do MPU6050 acima do eixo, E

    # --- hastes de apoio (uma na frente, outra atrás, na base do corpo) -------
    theta_rest: float = math.radians(30.0)  # rad, |θ| em que a haste toca o chão, E: o firmware Yahboom levanta da base, e no modelo o YahboomController só levanta com θ_rest ≲ 32°
    strut_mu: float = 0.5          # atrito haste-chão, E
    strut_k: float = 250.0         # N m/rad, rigidez do contato (numérica: ~30 Hz, afunda ~0,1°)
    strut_c: float = 1.9           # N m s/rad, amortecimento do contato (ζ ≈ 0,7)

    # --- motor + redução (por motor; são dois em paralelo) ------------------
    gear: float = 30.0             # C [mot][fw] Reduction_Ratio
    v_nom: float = 12.0            # V, tensão nominal do datasheet, C [mot]
    tau_stall: float = 0.47        # N m na saída a 12 V (4,8 kg cm), C [mot]
    omega_nl: float = 34.9         # rad/s na saída a 12 V (333 rpm), C [mot]
    coulomb: float = 0.05          # N m, atrito seco da caixa por motor (zona morta efetiva), E
    viscous: float = 1.0e-3        # N m s/rad, atrito viscoso por motor, E

    # --- ponte H / PWM ------------------------------------------------------
    v_bat: float = 12.0            # V, pack 3S: 12,6 cheio, corte em 9,6, C [prod][fw]
    pwm_limit: float = 2600 / 2880 # duty máximo usado pelo firmware, C [fw] (ARR 2880, clamp 2600)

    # --- sensores -----------------------------------------------------------
    enc_cpr: int = 1320            # contagens por volta da roda: 11 x 4 x 30, C [fw][ardu]
    gyro_noise: float = 0.01       # rad/s (desvio por amostra), E (datasheet ~0,005 °/s/sqrt(Hz))
    gyro_bias: float = 0.0         # rad/s, sorteado por episódio, E
    acc_noise: float = 0.05        # m/s^2 (desvio por amostra), E

    # --- temporização -------------------------------------------------------
    dt_sim: float = 0.001          # s, passo do integrador
    dt_ctrl: float = 0.005         # s, malha de controle a 200 Hz, C [fw] (EXTI do MPU6050)
    action_delay: int = 0          # períodos de controle entre a decisão e o PWM, E

    # --- perturbações -------------------------------------------------------
    force_bias: float = 0.0        # N, força horizontal constante no CG (vento, cabo, rampa)
    push_prob: float = 0.0         # probabilidade por passo de começar um empurrão
    push_std: float = 0.0          # N, amplitude do empurrão
    push_duration: float = 0.1     # s

    # --- derivados ------------------------------------------------------------
    @property
    def M(self) -> float:
        """Massa do corpo (tudo menos as rodas; os motores estão no corpo)."""
        return self.m_total - self.m_wheels

    @property
    def J_m(self) -> float:
        """Inércia dos dois rotores refletida na saída: 2 n^2 J_rotor."""
        return 2.0 * self.gear ** 2 * self.J_rotor

    @property
    def substeps(self) -> int:
        return int(round(self.dt_ctrl / self.dt_sim))

    def to_dict(self) -> dict:
        return asdict(self)


NOMINAL = Params()


@dataclass(frozen=True)
class Randomization:
    """Faixas de randomização de domínio, sorteadas uniformemente a cada reset.

    Fatores multiplicativos (rel) aplicam-se ao valor nominal; faixas absolutas (abs)
    substituem o valor.
    """
    m_total_rel: tuple = (0.8, 1.2)
    l_abs: tuple = (0.040, 0.070)
    I_b_rel: tuple = (0.7, 1.3)
    J_rotor_rel: tuple = (0.5, 1.5)
    tau_stall_rel: tuple = (0.85, 1.15)
    omega_nl_rel: tuple = (0.85, 1.15)
    coulomb_abs: tuple = (0.01, 0.10)
    viscous_rel: tuple = (0.5, 2.0)
    v_bat_abs: tuple = (11.1, 12.6)
    gyro_bias_abs: tuple = (-0.02, 0.02)     # ±1,1 °/s
    gyro_noise_rel: tuple = (0.5, 2.0)
    acc_noise_rel: tuple = (0.5, 2.0)
    action_delay_choices: tuple = (0, 1)
    theta_rest_abs: tuple = (math.radians(28.0), math.radians(32.0))
    strut_mu_abs: tuple = (0.3, 0.8)
    force_bias_std: float = 0.1              # N
    push_prob: float = 0.004                 # ~1 empurrão a cada 1,25 s
    push_std: float = 1.0                    # N


DEFAULT_RANDOMIZATION = Randomization()


def sample_params(rng: np.random.Generator, base: Params = NOMINAL,
                  rand: Randomization = DEFAULT_RANDOMIZATION) -> Params:
    u = lambda lo_hi: float(rng.uniform(*lo_hi))
    return replace(
        base,
        m_total=base.m_total * u(rand.m_total_rel),
        l=u(rand.l_abs),
        I_b=base.I_b * u(rand.I_b_rel),
        J_rotor=base.J_rotor * u(rand.J_rotor_rel),
        tau_stall=base.tau_stall * u(rand.tau_stall_rel),
        omega_nl=base.omega_nl * u(rand.omega_nl_rel),
        coulomb=u(rand.coulomb_abs),
        viscous=base.viscous * u(rand.viscous_rel),
        v_bat=u(rand.v_bat_abs),
        gyro_bias=u(rand.gyro_bias_abs),
        gyro_noise=base.gyro_noise * u(rand.gyro_noise_rel),
        acc_noise=base.acc_noise * u(rand.acc_noise_rel),
        action_delay=int(rng.choice(rand.action_delay_choices)),
        theta_rest=u(rand.theta_rest_abs),
        strut_mu=u(rand.strut_mu_abs),
        force_bias=float(rng.normal(0.0, rand.force_bias_std)),
        push_prob=rand.push_prob,
        push_std=rand.push_std,
    )
