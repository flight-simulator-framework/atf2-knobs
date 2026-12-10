"""Run the op-base QM BETAFIT with a private input file and read back SR optics."""
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

DATA = Path(__file__).with_name('sad_fit')
METHOD = 'op-base SAD QM BETAFIT'
OP_BASE_OPTICS = Path('/atf/sad/operation/ringoptics')
QUADRUPOLES = {f'QM{i}R.{side}' for i in range(1, 24) for side in (1, 2)}
QUADRUPOLES.update(f'QF{family}R.{i}' for family, count in ((1, 28), (2, 26))
                   for i in range(1, count + 1))
SITE_EXECUTABLES = ('/atf/tools/SAD/obj/AMD64-Linux5/sad1.exe',
                    '/usr/local/SAD-2958/arch/i386-Linux2/bin/sad1.exe',
                    '/usr/local/SAD/arch/i386-Linux2/bin/sad1.exe')


def sad_executable():
    override = os.environ.get('DRTUNING_SAD_EXE')
    for candidate in ([override] if override else ['sad1.exe', *SITE_EXECUTABLES, Path.home()/'bin/sad1.exe']):
        found = shutil.which(candidate)
        if found:
            return str(Path(found).resolve())
    return None


def qm_inputs(sessions):
    measurements = {}
    for session in sessions:
        name = session['name']
        if name not in QUADRUPOLES:
            raise ValueError(f'Invalid SAD quadrupole name: {name}')
        if name in measurements:
            raise ValueError(f'Duplicate QM measurement: {name}')
        x, y = session['fit']['beta_m']
        # op-base receives DBR_FLOAT and writes each beta with %12.6f.
        values = [round(struct.unpack('f', struct.pack('f', float(v)))[0], 6) for v in (x, y)]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f'SAD needs positive finite X and Y beta at {name}')
        measurements[name] = values
    if len(measurements) < 3:
        raise ValueError('SAD fit requires at least three measured quadrupoles.')
    return measurements


def run_sad_fit(sessions, executable, *, timeout=90):
    measurements = qm_inputs(sessions)
    rows = [f'{{"{name}",{x:12.6f},{y:12.6f}}}' for name, (x, y) in measurements.items()]
    override = os.environ.get('DRTUNING_SAD_OPTICS')
    site_files = (OP_BASE_OPTICS / name for name in ('SR_Betafit', 'SR_betafit'))
    optics = (Path(override).expanduser() if override else
              next((path for path in site_files if path.is_file()), DATA/'ringoptics/SR_Betafit'))
    optics_bytes = optics.read_bytes()
    script = (DATA/'sr_betafit.sad').read_text()
    with tempfile.TemporaryDirectory(prefix='drtuning-sad-') as directory:
        root = Path(directory)
        for name in ('lib', 'daihon'):
            (root/name).symlink_to(DATA/name, target_is_directory=True)
        (root/'ringoptics').mkdir()
        (root/'ringoptics/SR_Betafit').write_bytes(optics_bytes)
        (root/'input').mkdir()
        (root/'input/SR_BETA.DAT').write_text('beta = {\n' + ',\n'.join(rows) +
                                                '\n};\nname = "SR1";\noffset = 0;\n')
        try:
            process = subprocess.run([executable], input=script, cwd=root, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     errors='replace', timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f'SAD timed out after {timeout} s') from exc
    log = process.stdout
    before, marker, after = log.partition('DRTUNING_GO_BEGIN')
    diagnostic = re.search(r'\?\?\?[^\n]+|LALR\(1\) parser: [^\n]+|(?:file not found|cannot open file)[^\n]*',
                           log, re.IGNORECASE)
    if diagnostic or process.returncode or not marker or re.search(r'unstable|diverg|failed', after, re.I):
        raise ValueError('SAD fit failed: ' + (diagnostic[0] if diagnostic else log[-600:].strip()))
    values = {}
    for label, first, second in re.findall(r'DRTUNING_(SR2?|QM\s+\S+)\s+(\S+)\s+(\S+)', after):
        pair = [float(v.replace('D', 'E')) for v in (first, second)]
        if label in values or not all(math.isfinite(v) and v > 0 for v in pair):
            raise ValueError(f'Invalid SAD beta readback for {label}')
        values[label] = pair
    aliases = {'QM7R.2': 'QM7R', 'QM7R.1': 'QM7AR'}
    labels = ['QM ' + aliases.get(name, name) for name in measurements]
    if set(values) != {'SR', 'SR2', *labels}:
        raise ValueError('SAD did not return all requested QM and SR beta values.')
    def numbers(tokens):
        row = [float(token.replace('D', 'E')) for token in tokens]
        if not all(map(math.isfinite, row)):
            raise ValueError('Non-finite SAD profile value')
        return row

    curve = []
    qm_positions = {}
    info = []
    for tag, fields in re.findall(r'DRTUNING_(CURVE|QMS|SR_INFO) ([^\n]+)', after):
        tokens = fields.split()
        if tag == 'CURVE':
            s, bx, by = numbers(tokens)
            curve.append((s, bx, by))
        elif tag == 'QMS':
            name, s = tokens
            qm_positions[name], = numbers([s])
        else:
            info = numbers(tokens)
    if len(curve) < 2 or len(info) != 5 or set(qm_positions) != {s[3:] for s in labels}:
        raise ValueError('SAD did not return the full longitudinal beta profile.')
    s_m, bx_m, by_m = zip(*curve)
    sr_s, ax, ay, bmag_x, bmag_y = info
    warnings = re.findall(r'(?:Horizontal|Vertical) Unstable\.', before, re.I)
    version = re.search(r'Welcome to SAD (\S+)', log)
    results = {}
    for i, axis in enumerate(('x', 'y')):
        measured = [pair[i] for pair in measurements.values()]
        fitted = [values[label][i] for label in labels]
        mean_square = sum(((m - f) / m)**2 for m, f in zip(measured, fitted)) / len(measured)
        results[axis] = dict(method=METHOD, source=str(optics.resolve()),
                             optics_sha256=hashlib.sha256(optics_bytes).hexdigest(),
                             sad_version=version[1] if version else 'unknown', warnings=warnings,
                             names=list(measurements), measured_beta_m=measured, fitted_beta_m=fitted,
                             relative_residual_rms=math.sqrt(mean_square),
                             profile=dict(s_m=list(s_m), beta_m=list((bx_m, by_m)[i]),
                                          qm_s_m=[qm_positions[label[3:]] for label in labels],
                                          sr_s_m=sr_s, sr_alpha=(ax, ay)[i], sr_bmag=(bmag_x, bmag_y)[i]),
                             monitors=[dict(name=n, beta_m=values[n][i]) for n in ('SR', 'SR2')])
    return results
