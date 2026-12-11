"""Frequency-grouped bump dispersion measurements and local XSR source estimates."""
import json
import time

import numpy as np

from Knobs.DRCorrection.probe_quality import mean_variance
from .coupling import restore_correctors
from .emittance import estimate_emittance
from .model import name
from .qmod_reference import REFERENCE
from .rf_blocks import ScanFrequency


def rf_plan(backend, options):
    rf = ScanFrequency(backend)
    excursion = options.frequency_change_khz * 500.
    conversion = backend.nominal_frequency_hz * options.momentum_compaction
    if not np.isfinite([excursion, conversion]).all() or min(excursion, conversion) <= 0:
        raise ValueError('Positive RF span, frequency and momentum compaction required')
    backend.validate_frequency_targets([rf.origin + excursion, rf.origin - excursion])
    return rf, excursion, -2 * excursion / conversion


def dispersion_blocks(service, opt, options, expected, probes, stage, event, raw, checkpoint):
    """Replay verified on-energy current vectors at each RF; interpolate bracketing reference drift."""
    backend = service.backend
    rf, excursion, delta = rf_plan(backend, options)
    bpms = list(backend.bpm_names)
    spectra = {}
    variance = {}
    def sample(label):
        service.check()
        if list(backend.bpm_names) != bpms:
            raise ValueError('BPM mapping changed during RF block')
        stage(f'RF {rf.target-rf.origin:+g} Hz · {label}')
        start = time.monotonic()
        orbit, _ = service.orbit(opt, event=event)
        frame = service.reader.orbit_measurements[-1]
        return dict(xy=orbit.reshape(2,-1), var_y=mean_variance(frame,'y'),
                    time_s=(start+time.monotonic())/2)
    try:
        for sign in (1,-1):
            service.check()
            rf.move(rf.origin + sign*excursion)
            at_rf = rf.expected_settings(expected)
            def check_state():
                if not backend.same_settings(backend.snapshot(), at_rf):
                    raise ValueError('RF block settings differ from the reference')
            check_state()
            block = dict(offset_hz=rf.target, samples={})
            raw.append(block)
            first = block['start'] = sample('reference')
            for label, names, currents in probes:
                original = [expected['correctors'][n] for n in names]
                try:
                    service.move(names, np.asarray(currents), opt)
                    block['samples'][label] = sample(label)
                finally:
                    restore_correctors(backend,names,original)
                check_state()
            if probes and service.cancel.wait(opt.settle_s):
                service.check()
            last = block['end'] = sample('reference repeat') if probes else first
            check_state()
            readings = {'reference': (first['xy']+last['xy'])/2}
            errors = {'reference': (first['var_y']+last['var_y'])/4 if probes else first['var_y']}
            for label, row in block['samples'].items():
                t = (row['time_s']-first['time_s'])/(last['time_s']-first['time_s'])
                readings[label] = row['xy'] + (.5-t)*(last['xy']-first['xy'])
                errors[label] = row['var_y'] + (.5-t)**2*(first['var_y']+last['var_y'])
            spectra[sign], variance[sign] = readings, errors
            checkpoint()
    finally:
        rf.restore()
    if not backend.same_settings(backend.snapshot(),expected):
        raise RuntimeError('RF block restoration unconfirmed')
    return {key: dict(xy_mm=(value-spectra[-1][key])/delta,
                      var_y=(variance[1][key]+variance[-1][key])/delta**2)
            for key,value in spectra[1].items()}


def source_comparison(data, inputs, enabled):
    """Fit local vertical transport of measured dispersion to SR1, using common BPMs."""
    optics = [json.loads(p.read_text()) for p in
              (REFERENCE.with_name('qmod_tbt_transport.json'), REFERENCE)]
    if optics[0]['sha256'] != optics[1]['sha256']:
        raise ValueError('Inconsistent local BPM and XSR source transport')
    rows, source = [{m['name']: [m['r11'],m['r12_m']] for m in d['planes']['y']['monitors']} for d in optics]
    names = [name(n) for n in data['bpm_names']]
    measurements = np.array([data[k]['xy_mm'][1] for k in ('baseline_dispersion','half_dispersion')])
    local = [i for i,n in enumerate(names) if n in ('MB64R','MB65R','MB66R') and enabled[i]
             and np.isfinite(measurements[:,i]).all()]
    result = dict(inputs=inputs, source='XSR (SR1)', transport=optics[0]['source'],
                  optics_sha256=optics[0]['sha256'], bpms=[names[i] for i in local])
    if len(local)<2:
        return dict(result,status='Insufficient common local BPMs for SR1 dispersion')
    matrix = np.array([rows[names[i]] for i in local])
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, measurements[:,local].T, rcond=.04)
    if rank<2:
        return dict(result,status='Unresolved SR1 dispersion transport')
    dispersion = source['SR'] @ coefficients
    result['transport_residual_rms_mm'] = np.sqrt(np.mean((matrix@coefficients-measurements[:,local].T)**2,axis=0))
    for key,eta in zip(('baseline','half'),dispersion):
        result[key] = estimate_emittance(data[key+'_xsr']['mean'],inputs['beta_m'],eta,
                                         inputs['sigma_delta'],correct_dispersion=True)
    return dict(result,status='estimated',dispersion_mm=dispersion)
