"""Atuador: ponte H (AT8236, PWM 25 kHz) + dois motores 520 com redução 1:30.

Cadeia, a cada período de controle:
  a_t ∈ [-1, 1]  --(atraso de k períodos)-->  duty = a·pwm_limit  -->  V = duty·V_bat

Torque no eixo da roda, por motor, com a reta torque×velocidade do datasheet (indutância
desprezada: L/R ~ 1 ms ≪ 5 ms da malha):
  τ_m = τ_stall · (V/V_nom − ω_rel/ω_nl),  saturado em ±τ_stall·V_bat/V_nom
mais atrito da caixa de redução:
  τ_f = −b·ω_rel − τ_c·tanh(ω_rel/ε)
O atrito de Coulomb τ_c produz a zona morta: com duty < τ_c/τ_stall·V_nom/V_bat a roda não sai do lugar.
"""

import math
from collections import deque

from .params import Params

COULOMB_EPS = 0.3  # rad/s; suavização do sinal do atrito seco (estável com RK4 a 1 ms)


def axle_torque(v_motor: float, omega_rel: float, p: Params) -> float:
    """Torque total (dois motores) entre roda e corpo, em N m."""
    tau_max = p.tau_stall * p.v_bat / p.v_nom
    tau_m = p.tau_stall * (v_motor / p.v_nom - omega_rel / p.omega_nl)
    tau_m = max(-tau_max, min(tau_max, tau_m))
    tau_f = -p.viscous * omega_rel - p.coulomb * math.tanh(omega_rel / COULOMB_EPS)
    return 2.0 * (tau_m + tau_f)


class Actuator:
    """Converte a ação normalizada em tensão por motor, com atraso de transporte."""

    def __init__(self, p: Params):
        self.p = p
        self.queue = deque([0.0] * p.action_delay, maxlen=p.action_delay + 1)

    def reset(self):
        self.queue = deque([0.0] * self.p.action_delay, maxlen=self.p.action_delay + 1)

    def apply(self, action: float) -> float:
        """Recebe a_t e devolve a tensão por motor que vale durante este período."""
        a = max(-1.0, min(1.0, float(action)))
        self.queue.append(a)
        applied = self.queue.popleft()
        return applied * self.p.pwm_limit * self.p.v_bat
