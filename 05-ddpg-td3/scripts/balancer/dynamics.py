"""Planta: pêndulo invertido sobre rodas (WIP) no plano sagital.

Coordenadas generalizadas q = (x, θ):
  x  posição do eixo das rodas (m), positivo para a frente
  θ  pitch do corpo a partir da vertical (rad), positivo inclinado para a frente

Energia cinética (rodas rolando sem deslizar, φ = x/r):
  T = ½(m_w + I_w/r²)ẋ² + ½M[(ẋ + lcosθ θ̇)² + (l sinθ θ̇)²] + ½I_b θ̇² + ½J_m(ẋ/r − θ̇)²
  J_m = 2 n² J_rotor: os rotores giram com a velocidade RELATIVA roda–corpo vezes n.
Energia potencial: V = M g l cosθ.

Lagrange, com o torque τ do eixo (motor + atritos, aplicado entre roda e corpo) e uma força
horizontal F no CG do corpo:

  [M11 M12] [ẍ]   [ M l sinθ θ̇² + τ/r + F        ]
  [M12 M22] [θ̈] = [ M g l sinθ − τ + F l cosθ    ]

  M11 = M + m_w + I_w/r² + J_m/r²
  M12 = M l cosθ − J_m/r
  M22 = I_b + M l² + J_m

Com |θ| > θ_rest, as hastes de apoio tocam o chão: torque de contato em θ e atrito haste-chão
(ver derivatives).

Tudo em `math` escalar: para 4 estados, é bem mais rápido que numpy.
"""

import math

from .params import Params, G
from .actuator import axle_torque

STRUT_EPS = 0.02  # m/s; suavização do sinal do atrito haste-chão (estável com RK4 a 1 ms)


def derivatives(s, v_motor, force, p: Params):
    """Retorna (ẋ, ẍ, θ̇, θ̈) para o estado s = (x, ẋ, θ, θ̇).

    v_motor: tensão aplicada em cada motor (V), já depois da ponte H.
    force:   força horizontal externa no CG do corpo (N).
    """
    x, xd, th, thd = s
    M = p.M
    l = p.l
    r = p.r
    Jm = p.J_m
    c = math.cos(th)
    sn = math.sin(th)

    omega_rel = xd / r - thd
    tau = axle_torque(v_motor, omega_rel, p)

    m11 = M + p.m_wheels + p.I_w / (r * r) + Jm / (r * r)
    m12 = M * l * c - Jm / r
    m22 = p.I_b + M * l * l + Jm
    b1 = M * l * sn * thd * thd + tau / r + force
    b2 = M * G * l * sn - tau + force * l * c

    # Hastes de apoio: a ponta fica a d = r/sin(θ_rest) do eixo, na frente (θ > 0) ou atrás (θ < 0),
    # e toca o chão em |θ| = θ_rest. Contato por penalidade (mola + amortecedor, só compressivo);
    # a normal N tem braço r/tan(θ_rest) em torno do eixo; o atrito −μN·sinal(v_ponta) age na ponta,
    # com v_ponta = ẋ − r·θ̇ e torque generalizado −r·F (iguais para as duas hastes).
    pen = abs(th) - p.theta_rest
    if pen > 0.0:
        sg = 1.0 if th > 0.0 else -1.0
        t_c = p.strut_k * pen + p.strut_c * thd * sg
        if t_c > 0.0:
            b2 -= sg * t_c
            f = -p.strut_mu * (t_c * math.tan(p.theta_rest) / r) * math.tanh((xd - r * thd) / STRUT_EPS)
            b1 += f
            b2 -= r * f

    det = m11 * m22 - m12 * m12
    xdd = (m22 * b1 - m12 * b2) / det
    thdd = (m11 * b2 - m12 * b1) / det
    return xd, xdd, thd, thdd


def rk4_step(s, v_motor, force, p: Params, dt: float):
    """Um passo RK4 com entrada constante (ZOH: o PWM só muda a cada período de controle)."""
    x, xd, th, thd = s
    k1 = derivatives(s, v_motor, force, p)
    h = 0.5 * dt
    s2 = (x + h * k1[0], xd + h * k1[1], th + h * k1[2], thd + h * k1[3])
    k2 = derivatives(s2, v_motor, force, p)
    s3 = (x + h * k2[0], xd + h * k2[1], th + h * k2[2], thd + h * k2[3])
    k3 = derivatives(s3, v_motor, force, p)
    s4 = (x + dt * k3[0], xd + dt * k3[1], th + dt * k3[2], thd + dt * k3[3])
    k4 = derivatives(s4, v_motor, force, p)
    w = dt / 6.0
    return (
        x + w * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        xd + w * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
        th + w * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
        thd + w * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
    )


def linearize(p: Params, eps: float = 1e-6):
    """Jacobianos (A, B) em torno de s = 0, u = 0, por diferenças centrais.

    Entrada u = tensão por motor (V). O atrito de Coulomb é suavizado com tanh, então o
    jacobiano existe; no ponto de operação ele aparece como um amortecimento extra.
    """
    import numpy as np

    s0 = (0.0, 0.0, 0.0, 0.0)
    A = np.zeros((4, 4))
    for j in range(4):
        sp = list(s0); sm = list(s0)
        sp[j] += eps; sm[j] -= eps
        A[:, j] = (np.array(derivatives(sp, 0.0, 0.0, p)) - np.array(derivatives(sm, 0.0, 0.0, p))) / (2 * eps)
    B = ((np.array(derivatives(s0, eps, 0.0, p)) - np.array(derivatives(s0, -eps, 0.0, p))) / (2 * eps)).reshape(4, 1)
    return A, B
