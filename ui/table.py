"""Meja tampak atas (SVG) dengan DATA CONTOH; angka dihitung oleh modules/."""
import numpy as np
from modules.angle_calculation import calculate_incident_and_reflection
from modules.trajectory_estimation import estimate_velocity

START, HIT, END, OBJ = (230, 360), (520, 52), (760, 318), (795, 357)
CUE_PREV = tuple(np.subtract(START, (9.4, -10)))


def demo_metrics():
    move = estimate_velocity(CUE_PREV, START, fps=30)
    angle = calculate_incident_and_reflection(
        np.subtract(HIT, START), np.subtract(END, HIT), (0, 1))
    return {**move, **angle}


def _line(a, b, color, extra=""):
    return f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{color}" stroke-width="3" {extra}/>'


def _ball(p, color):
    return f'<circle cx="{p[0]}" cy="{p[1]}" r="12" fill="{color}"/>'


def _text(x, y, label, color="#E8E6E1"):
    return f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif" font-size="17" text-anchor="middle">{label}</text>'


def table_svg(mode="path"):
    """mode: tracking | path | angle"""
    m = demo_metrics()
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 590">',
         '<rect width="1000" height="540" rx="26" fill="#2B2420"/>',
         '<rect x="40" y="40" width="920" height="460" fill="#1D5A45"/>']
    s += [f'<circle cx="{x}" cy="{y}" r="21" fill="#0C0D0E"/>' for x in (40, 500, 960) for y in (40, 500)]
    s += [f'<circle cx="{40 + 115 * i}" cy="{y}" r="3" fill="#C9C3B5"/>' for i in (1, 2, 3, 5, 6, 7) for y in (20, 520)]
    s.append(_line(START, HIT, "#F2EFE6"))
    if mode == "tracking":
        s += [f'<circle cx="{START[0] - 19 * i}" cy="{START[1] + 20 * i}" r="{9 - i}" fill="#F2EFE6" opacity="{.6 - i * .1}"/>' for i in range(1, 5)]
        s.append(_text(START[0], START[1] + 38, "ID 1"))
        s.append(_text(OBJ[0], OBJ[1] + 38, "ID 2"))
    else:
        s.append(_line(HIT, END, "#E3B65B", 'stroke-dasharray="10 8"'))
        s.append(f'<circle cx="{HIT[0]}" cy="{HIT[1]}" r="10" fill="none" stroke="#E3B65B" stroke-width="3"/>')
    if mode == "angle":
        s.append(_line(HIT, (HIT[0], 230), "#9BB8AE", 'stroke-dasharray="3 6"'))
        for end, color in ((START, "#F2EFE6"), (END, "#E3B65B")):
            v = np.subtract(end, HIT) / np.linalg.norm(np.subtract(end, HIT)) * 80
            s.append(f'<path d="M{HIT[0]} {HIT[1] + 80} A80 80 0 0 {int(v[0] < 0)} {HIT[0] + v[0]:.1f} {HIT[1] + v[1]:.1f}" fill="none" stroke="{color}" stroke-width="2"/>')
        s.append(_text(HIT[0] - 70, 190, f'θi {m["incident_angle_deg"]:.1f}°'))
        s.append(_text(HIT[0] + 75, 190, f'θr {m["reflection_angle_deg"]:.1f}°', "#E3B65B"))
    s += [_ball(START, "#F2EFE6"), _ball(OBJ, "#C9503F")]
    for x, color, label in ((60, "#F2EFE6", "Bola putih / lintasan datang"), (380, "#C9503F", "Bola objek"), (560, "#E3B65B", "Prediksi pantulan")):
        s += [f'<circle cx="{x}" cy="570" r="7" fill="{color}"/>',
              f'<text x="{x + 16}" y="576" fill="#939A97" font-family="sans-serif" font-size="17">{label}</text>']
    return "".join(s) + "</svg>"
