"""Render do BalancerEnv para o Gymnasium (render_mode "rgb_array" / "human").

Mesmo desenho do web/ui.esm.js (ExTrack UI), feito com Pillow para ser rápido o bastante para o
gymnasium.wrappers.RecordVideo, que chama render() a cada passo (200 por segundo simulado).
"""

import math

import numpy as np
from PIL import Image, ImageDraw

W, H = 640, 360
VIEW_WIDTH_M = 0.7
BODY_H, BODY_W = 0.15, 0.08

C = dict(bg=(255, 255, 255), ground=(74, 79, 87), tick=(196, 201, 208), text=(29, 33, 39),
         body=(40, 100, 216), cg=(217, 154, 0), wheel=(48, 53, 60), est=(230, 97, 0),
         pos=(31, 157, 90), neg=(198, 70, 0), force=(208, 49, 45), fall=(252, 226, 226))


def _rot(px, py, ang, ox, oy):
    """Gira (px, py) do referencial do corpo (y para cima) por ang (horário na tela) e translada."""
    c, s = math.cos(ang), math.sin(ang)
    return ox + px * c + py * s, oy + px * s - py * c


def draw_frame(state: dict, action: float, params, t: float) -> np.ndarray:
    x, th = state["x"], state["theta"]
    th_hat = state.get("theta_hat")
    force = state.get("force", 0.0)
    r, l = params.r, params.l
    s = W / VIEW_WIDTH_M
    gy = int(H * 0.78)
    to_px = lambda wx: W / 2 + (wx - x) * s

    fallen = state.get("fallen", False)
    img = Image.new("RGB", (W, H), C["fall"] if fallen else C["bg"])
    d = ImageDraw.Draw(img)

    m = math.floor((x - VIEW_WIDTH_M) * 10) / 10
    while m <= x + VIEW_WIDTH_M:
        px = to_px(m)
        origin = abs(m) < 1e-6
        d.line([(px, gy), (px, gy + (14 if origin else 8))], fill=C["ground"] if origin else C["tick"],
               width=2 if origin else 1)
        if origin or abs(round(m * 10) % 5) == 0:
            d.text((px - 12, gy + 16), f"{0.0 if origin else m:.1f} m", fill=C["text"])
        m = round(m + 0.1, 6)
    d.line([(0, gy), (W, gy)], fill=C["ground"], width=2)

    ax, ay = W / 2, gy - r * s
    hw, hh = BODY_W / 2 * s, BODY_H * s
    body = [_rot(-hw, 0, th, ax, ay), _rot(hw, 0, th, ax, ay), _rot(hw, hh, th, ax, ay), _rot(-hw, hh, th, ax, ay)]
    d.polygon(body, fill=C["body"])
    cgx, cgy = _rot(0, l * s, th, ax, ay)
    d.ellipse([cgx - 4, cgy - 4, cgx + 4, cgy + 4], fill=C["cg"])
    if th_hat is not None:
        ex, ey = _rot(0, (BODY_H + 0.03) * s, th_hat, ax, ay)
        d.line([(ax, ay), (ex, ey)], fill=C["est"], width=2)

    rr = r * s
    d.ellipse([ax - rr, ay - rr, ax + rr, ay + rr], fill=C["wheel"])
    phi = x / r
    for k in range(3):
        ang = phi + k * 2 * math.pi / 3
        d.line([(ax, ay), (ax + 0.8 * rr * math.cos(ang), ay + 0.8 * rr * math.sin(ang))], fill=C["bg"], width=2)

    if abs(force) > 0.2:
        ln = min(0.25, 0.08 * abs(force)) * s * math.copysign(1, force)
        d.line([(cgx - ln, cgy), (cgx, cgy)], fill=C["force"], width=3)
        d.polygon([(cgx, cgy), (cgx - math.copysign(10, ln), cgy - 5), (cgx - math.copysign(10, ln), cgy + 5)],
                  fill=C["force"])

    a = max(-1.0, min(1.0, float(action)))
    bw, bh, bx, by = W * 0.35, 10, W - W * 0.35 / 2 - 16, 30
    d.rectangle([bx - bw / 2, by, bx + bw / 2, by + bh], outline=C["tick"])
    x0, x1 = (bx, bx + a * bw / 2) if a >= 0 else (bx + a * bw / 2, bx)
    d.rectangle([x0, by, x1, by + bh], fill=C["pos"] if a >= 0 else C["neg"])
    d.text((bx - 40, by - 14), f"PWM a = {a:+.2f}", fill=C["text"])

    deg = math.degrees
    txt = f"t = {t:.2f} s\ntheta = {deg(th):.1f} deg" + (f"   est = {deg(th_hat):.1f} deg" if th_hat is not None else "")
    txt += f"\nx = {x:.3f} m"
    d.multiline_text((16, 14), txt, fill=C["text"], spacing=4)
    if fallen:
        d.text((W / 2 - 50, H * 0.2), "QUEDA (voltou a haste)", fill=C["force"])
    return np.asarray(img)


class HumanViewer:
    """Janela matplotlib atualizada a cada render()."""

    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
        self.ax.axis("off")
        self.im = None

    def show(self, frame, fps):
        if self.im is None:
            self.im = self.ax.imshow(frame)
        else:
            self.im.set_data(frame)
        self.plt.pause(1.0 / fps)

    def close(self):
        self.plt.close(self.fig)
