"""Sensores simulados, no formato que o firmware vê.

MPU6050 (200 Hz):
  gyro  = θ̇ + bias + ruído
  accel = força específica no ponto da IMU (a 'h_imu' acima do eixo), no referencial do corpo.
          Inclui a aceleração linear do corpo: é isso que faz o ângulo do acelerômetro mentir
          quando o robô acelera, e é por isso que o firmware funde com o gyro.

Estimador de pitch: filtro de Kalman 1D com estado (ângulo, bias do gyro), a mesma estrutura
usada no firmware Yahboom (Get_Angle(2), Ts = 5 ms). Implementação própria, formulação padrão.

Encoder: Hall AB em quadratura, 1320 contagens por volta da roda. Mede a rotação da roda
RELATIVA ao corpo (o motor está preso no corpo): φ_rel = x/r − θ.
"""

import math

from .params import Params, G


class Imu:
    def __init__(self, p: Params, rng):
        self.p = p
        self.rng = rng

    def read(self, s, xdd: float, thdd: float):
        """Retorna (gyro, acc_forward, acc_up) para o estado s e as acelerações atuais."""
        p = self.p
        _, _, th, thd = s
        h = p.h_imu
        c, sn = math.cos(th), math.sin(th)
        # aceleração do ponto da IMU no referencial do mundo (x para a frente, z para cima)
        ax = xdd + h * c * thdd - h * sn * thd * thd
        az = -h * sn * thdd - h * c * thd * thd
        # força específica = a − g, com g = (0, −G)
        fx, fz = ax, az + G
        # eixos do corpo: frente = (cosθ, −sinθ), cima = (sinθ, cosθ)
        acc_f = fx * c - fz * sn
        acc_u = fx * sn + fz * c
        gyro = thd + p.gyro_bias + self.rng.normal(0.0, p.gyro_noise)
        acc_f += self.rng.normal(0.0, p.acc_noise)
        acc_u += self.rng.normal(0.0, p.acc_noise)
        return gyro, acc_f, acc_u


def accel_angle(acc_f: float, acc_u: float) -> float:
    """Pitch pelo acelerômetro (válido só parado): em repouso acc_f = −g sinθ, acc_u = g cosθ."""
    return math.atan2(-acc_f, acc_u)


class KalmanAngle:
    """Kalman 1D: x = [θ, b]; predição com o gyro, correção com o ângulo do acelerômetro."""

    def __init__(self, dt: float, q_angle=0.001, q_bias=0.003, r_measure=0.03):
        self.dt = dt
        self.q_angle = q_angle
        self.q_bias = q_bias
        self.r = r_measure
        self.reset(0.0)

    def reset(self, angle: float, bias: float = 0.0):
        self.angle = angle
        self.bias = bias
        self.P = [[0.0, 0.0], [0.0, 0.0]]

    def update(self, gyro: float, acc_angle: float) -> float:
        dt = self.dt
        rate = gyro - self.bias
        self.angle += dt * rate
        P = self.P
        P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + self.q_angle)
        P[0][1] -= dt * P[1][1]
        P[1][0] -= dt * P[1][1]
        P[1][1] += self.q_bias * dt
        S = P[0][0] + self.r
        k0 = P[0][0] / S
        k1 = P[1][0] / S
        y = acc_angle - self.angle
        self.angle += k0 * y
        self.bias += k1 * y
        p00, p01 = P[0][0], P[0][1]
        P[0][0] -= k0 * p00
        P[0][1] -= k0 * p01
        P[1][0] -= k1 * p00
        P[1][1] -= k1 * p01
        return self.angle


class Encoder:
    """Contador de quadratura: só entrega contagens inteiras."""

    def __init__(self, p: Params):
        self.p = p
        self.k = p.enc_cpr / (2.0 * math.pi)
        self.last_count = 0
        self.offset = 0.0

    def reset(self, s):
        x, _, th, _ = s
        # o contador começa em zero na posição inicial, como no firmware ao ligar
        self.offset = (x / self.p.r - th) * self.k
        self.last_count = 0

    def read(self, s):
        """Retorna (contagens acumuladas, contagens neste período)."""
        x, _, th, _ = s
        count = math.floor((x / self.p.r - th) * self.k - self.offset + 0.5)
        delta = count - self.last_count
        self.last_count = count
        return count, delta
