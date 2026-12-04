"""Contrato política ↔ planta: o que a política vê e o que ela comanda.

Este arquivo é a ESPECIFICAÇÃO que o firmware terá de reproduzir em C: as mesmas grandezas,
nas mesmas unidades, divididas pelas mesmas escalas, na mesma ordem. Na fase de RL online
(arquitetura híbrida), as transições que a placa envia ao host também seguem este formato.

Nada aqui usa o estado verdadeiro: só leituras de sensor e ações passadas.
"""

import math
from collections import deque

import numpy as np

# ---- formato da observação (índice: grandeza, unidade, escala) ------------------------
THETA_SCALE = 0.7      # rad      (≈ 40°, o corte de segurança)
GYRO_SCALE = 5.0       # rad/s
VEL_SCALE = 1.0        # m/s      (velocidade máxima do robô ≈ 1,05 m/s)
POS_SCALE = 1.0        # m
ACTION_HISTORY = 4     # ações passadas na observação (cobre o atraso de até 1 período e a inércia)

OBS_NAMES = (
    ["theta_hat", "gyro", "vel_enc", "pos_enc"]
    + [f"a_t-{i}" for i in range(1, ACTION_HISTORY + 1)]
)
OBS_DIM = len(OBS_NAMES)
ACTION_DIM = 1

SCALES = np.array([THETA_SCALE, GYRO_SCALE, VEL_SCALE, POS_SCALE] + [1.0] * ACTION_HISTORY,
                  dtype=np.float32)


class ObservationBuilder:
    """Monta o vetor de observação a partir das leituras do período de controle."""

    def __init__(self, wheel_radius: float, enc_cpr: int, dt_ctrl: float):
        self.m_per_count = 2.0 * math.pi * wheel_radius / enc_cpr
        self.dt = dt_ctrl
        self.history = deque([0.0] * ACTION_HISTORY, maxlen=ACTION_HISTORY)

    def reset(self):
        self.history = deque([0.0] * ACTION_HISTORY, maxlen=ACTION_HISTORY)

    def push_action(self, a: float):
        self.history.appendleft(float(a))

    def build(self, theta_hat: float, gyro: float, enc_count: int, enc_delta: int) -> np.ndarray:
        raw = [
            theta_hat,
            gyro,
            enc_delta * self.m_per_count / self.dt,   # m/s, quantizado em ~0,032 m/s
            enc_count * self.m_per_count,             # m
            *self.history,
        ]
        return (np.asarray(raw, dtype=np.float32) / SCALES).astype(np.float32)


def describe() -> dict:
    """Metadados gravados junto do checkpoint (config.json)."""
    return {
        "obs_names": OBS_NAMES,
        "obs_scales": SCALES.tolist(),
        "action": "duty normalizado em [-1, 1]; PWM = a * 2600 (ARR 2880), igual nas duas rodas",
    }
