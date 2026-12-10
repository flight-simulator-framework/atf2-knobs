"""Betatron resonance geometry shared by the tune diagram and XSR beta scan."""
from math import gcd, hypot

import numpy as np

DEFAULT_TUNE_CLEARANCE = .002
DEFAULT_RESONANCE_ORDER = 2


def resonance_lines(max_order=DEFAULT_RESONANCE_ORDER):
    """Unique lines m Qx + n Qy = p in the fractional tune plane."""
    for order in range(1, max_order+1):
        for m in range(order + 1):
            for n in sorted({order - m, m - order}):
                if m == 0 and n < 0:
                    continue
                for p in range(min(0, n), m + max(0, n) + 1):
                    if gcd(gcd(m, abs(n)), abs(p)) != 1:
                        continue
                    if n:
                        segment = [(0, p/n), (1, (p-m)/n)]
                    else:
                        segment = [(p/m, 0), (p/m, 1)]
                    yield order, m, n, p, segment


def resonance_label(m, n, p):
    terms = []
    for coefficient, variable in ((m, 'Qx'), (n, 'Qy')):
        if coefficient:
            number = str(abs(coefficient)) if abs(coefficient) != 1 else ''
            sign = (' − ' if coefficient < 0 else ' + ') if terms else ('−' if coefficient < 0 else '')
            terms.append(sign + number + variable)
    return "".join(terms) + f" = {p}"


def fractional_pair(tunes):
    pair = np.asarray(tunes, dtype=float)
    if pair.shape != (2,) or not np.isfinite(pair).all() or np.any((pair < 0) | (pair >= 1)):
        raise ValueError('Expected a valid fractional H/V tune pair')
    return pair


def resonance_on_path(start, end, clearance, max_order=DEFAULT_RESONANCE_ORDER):
    """Find the closest protected line along a straight segment, including crossings."""
    if not np.isfinite([start, end]).all():
        raise ValueError('Nonfinite tune path')
    nearest = None
    for order, m, n, p, _ in resonance_lines(max_order):
        a = m*start[0] + n*start[1] - p
        b = m*end[0] + n*end[1] - p
        distance = 0. if a*b <= 0 else min(abs(a), abs(b))/hypot(m, n)
        if distance <= clearance and (nearest is None or distance < nearest['distance']):
            nearest = dict(order=order, m=m, n=n, p=p, distance=float(distance))
    return nearest


def predict_tunes(history, target_k1l, reference_beta):
    """Anchor the predicted change at the last observation using dQ/d(K1L)."""
    strengths = np.array([k for k, _ in history])
    last_k, last_pair = history[-1]
    delta = target_k1l-last_k
    if np.ptp(strengths) > 1.e-12:
        centered = strengths-strengths.mean()
        slope = centered @ np.array([q for _, q in history]) / (centered @ centered)
        return [last_pair + delta*slope]
    # A folded tune readout can reverse the observed slope in either plane.
    shift = abs(delta)*reference_beta/(4*np.pi)
    return last_pair + np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*shift
