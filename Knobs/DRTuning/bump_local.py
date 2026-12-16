"""Local bump optics. Only the transport is nominal. Live target and COD use BPM data."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bump_maps import BumpGeometryUnavailable, constrained_step
from .model import name


@lru_cache(maxsize=1)
def optics():
    with np.load(Path(__file__).with_name('local_bump_optics.npz'), allow_pickle=False) as data:
        return dict(data)


def distances(target):
    t = optics()
    labels = [*t['bpms'], *t['targets'], *t['actuators']]
    s = t['s']
    length = float(t['length'])
    return dict(zip(map(str, labels), (s-s[labels.index(target)]+length/2) % length-length/2))


def response_at(labels, magnets):
    """Rows ordered as X for all locations followed by Y for all locations."""
    t = optics()
    points = [*t['bpms'], *t['targets']]
    index = {n: i for i, n in enumerate(points)}
    columns = list(t['actuators'])
    rows = np.array([index[n] for n in labels], int)
    return t['response'][np.ix_(np.r_[rows, rows+len(points)], [columns.index(n) for n in magnets])]


def observer(target, pair):
    t = optics()
    points = [*t['bpms'], *t['targets']]
    i = points.index(target)
    inv = np.linalg.inv(t['maps'][i])
    rows = []
    for bpm in pair:
        j = points.index(bpm)
        turn = round(float((t['s'][i]-t['s'][j])/t['length']))
        rows.append((t['maps'][j] @ np.linalg.matrix_power(t['turn'], turn) @ inv)[[0, 2]])
    h = np.vstack(rows)
    if np.linalg.cond(h) > 1.e4:
        raise BumpGeometryUnavailable('Local BPMs cannot resolve both position and angle')
    return np.linalg.inv(h)


def local_preset(target, preset, usable, available):
    """Keep the original outer boundary. Never put a selected kick between observers."""
    d = distances(target)
    core = preset['actuators']
    lo, hi = min(map(d.get, core)), max(map(d.get, core))
    before = max(d[n] for n in core if d[n] < 0)
    after = min(d[n] for n in core if d[n] > 0)
    bpms = [str(b) for b in optics()['bpms'] if b in usable]
    left = sorted((b for b in bpms if before < d[b] < 0), key=lambda b: -d[b])
    right = sorted((b for b in bpms if 0 < d[b] < after), key=d.get)
    if not left or not right:
        raise BumpGeometryUnavailable('Need usable BPMs on both sides inside the inner correctors')
    for _, pair in sorted((d[r]-d[l], [l, r]) for l in left for r in right):
        try:
            reconstruction = observer(target, pair)
            break
        except BumpGeometryUnavailable:
            continue
    else:
        raise BumpGeometryUnavailable('No well-conditioned local BPM pair')
    outside = [b for b in bpms if not lo <= d[b] <= hi]
    # Extra vertical kicks supply shape freedom without extending the bump.
    extras = [n for n in available if n in d and n.startswith('ZV') and n not in core
              and (lo < d[n] < d[pair[0]] or d[pair[1]] < d[n] < hi)]
    extras.sort(key=lambda n: (abs(d[n]), n))
    auxiliaries = []
    for sign in (-1, 1):
        choices = [n for n in extras if sign*d[n] > 0]
        if choices:
            auxiliaries.append(choices[0])
    return dict(preset, internal_bpms=pair, outside_bpms=outside,
                reconstruction=reconstruction, actuators=core+auxiliaries,
                shape_helpers=auxiliaries,
                local_bpms=[b for b in bpms if lo <= d[b] <= hi],
                sextupoles=[str(n) for n in optics()['targets'] if lo <= d[n] <= hi and n != target])


def shape_response(g, response):
    """Correct nominal sextupole predictions with measured BPM response residuals.

    On either side of a sextupole, residual transport is valid only in a
    continuous kick-free section. Otherwise keep the nominal row and label it.
    """
    acts = [name(n) for n in g['actuators']]
    shape = g['local_shape']
    bpms = shape['bpms']
    index = {name(n): i for i, n in enumerate(g['bpm_names'])}
    rows = np.array([index[b] for b in bpms], int)
    observed = response[np.r_[rows, rows+len(index)]]
    expected = response_at(bpms, acts)
    diff = observed-expected
    good = np.isfinite(diff).reshape(2, len(bpms), -1).all(axis=(0, 2))
    sexts = shape['sextupoles']
    y = response_at(sexts, acts)[len(sexts):].copy()
    sources = {}
    for i, sext in enumerate(sexts):
        d = distances(sext)
        lo = max((d[n] for n in acts if d[n] < 0), default=-np.inf)
        hi = min((d[n] for n in acts if d[n] > 0), default=np.inf)
        valid = [b for b, ok in zip(bpms, good) if ok]
        left = max((b for b in valid if lo < d[b] < 0), key=d.get, default=None)
        right = min((b for b in valid if 0 < d[b] < hi), key=d.get, default=None)
        if left and right:
            try:
                reconstruction = observer(sext, [left, right])
            except BumpGeometryUnavailable:
                continue
            j, k = bpms.index(left), bpms.index(right)
            y[i] += reconstruction[2] @ diff[[j, j+len(bpms), k, k+len(bpms)]]
            sources[sext] = [left, right]
    shape.update(nominal_bpm_response=expected, sext_response=y, bpm_pairs=sources)
    return y


def helper_count(g):
    return len(g.get('closure_helpers', ())) + len(g.get('selection', {}).get('shape_helpers', ()))


def solve_step(g, outside, residual, constraint, target, lower, upper, *, refining=False):
    """Keep exact target constraints. Limit the COD price of suppressing other sextupoles."""
    args = (constraint, target, lower, upper)
    basic = constrained_step(outside, residual, *args)
    if not g.get('local_shape'):
        return basic
    y = np.asarray(g['local_shape']['sext_response'])
    if not len(y):
        return basic
    # At most 1% of the requested height in additional predicted leakage.
    # During closure, prioritize the observed residual and preserve the shape.
    budget = .0005 if refining else .01*abs(target[2])
    initial = outside @ basic-residual
    limit = max(abs(initial)) + budget
    for weight in (1., .3, .12, .03):
        try:
            candidate = constrained_step(np.vstack((outside, weight*y)),
                                         np.r_[residual, np.zeros(len(y))], *args,
                                         residual_limit=(outside, residual, limit))
        except ValueError:
            continue
        leak = outside @ candidate-residual
        if (max(abs(leak)) <= limit+1.e-9 and
                np.linalg.norm(leak) <= np.linalg.norm(initial)+budget*np.sqrt(len(leak)) and
                np.linalg.norm(y @ candidate) <= np.linalg.norm(y @ basic) and
                max(abs(y @ candidate)) <= max(abs(y @ basic))+1.e-8):
            return candidate
    return basic


def shape_diagnostics(g, observed, change, baseline):
    shape = g['local_shape']
    n = len(g['bpm_names'])
    idx = {name(b): i for i, b in enumerate(g['bpm_names'])}
    delta = observed['orbit_mm']-baseline
    nominal = np.asarray(shape['nominal_bpm_response']) @ change
    residuals = {}
    for j, bpm in enumerate(shape['bpms']):
        i = idx[bpm]
        if g['bpm_names'][i] in observed.get('ignored_bpms', ()):
            continue
        if observed['valid'][i] and np.isfinite(delta[[i, i+n]]).all():
            residuals[bpm] = delta[[i, i+n]]-nominal[[j, j+len(shape['bpms'])]]
    sexts = shape['sextupoles']
    estimates = response_at(sexts, [name(a) for a in g['actuators']])[len(sexts):] @ change
    pairs = {}
    for j, sext in enumerate(sexts):
        pair = shape['bpm_pairs'].get(sext)
        if pair and all(b in residuals for b in pair):
            estimates[j] += observer(sext, pair)[2] @ np.concatenate([residuals[b] for b in pair])
            pairs[sext] = pair
    return dict(internal_error_xy_mm=residuals, estimate_bpm_pairs=pairs,
                other_sextupoles_y_mm=dict(zip(sexts, estimates)))

