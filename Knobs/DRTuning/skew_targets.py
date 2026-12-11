"""Apply the Nov 26 absolute SD/SF trim settings through the configured current backend."""
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QIODevice, QLockFile, QSaveFile
from .power_pause import restoration

DATA = Path(__file__).with_name('reference_rings') / 'extraction_skew_targets.json'
COILS = tuple(f'{family}1R.{i}' for family in ('SD', 'SF') for i in range(1, 35))
TRIAL = '10-dec-beta-xsr'
EMITTANCE = '10-dec-beta-emittance'
FOUR_PM = '10-dec-beta-4pm'
MIN_EMITTANCE = '10-dec-beta-min-emittance'
DEC11_JOINT_FOUR_PM = '11-dec-joint-52-model-4pm'
DEC11_FOUR_PM = '11-dec-five-model-4pm'
DEC11_PREVIOUS_FOUR_PM = '11-dec-4pm'
DEC11_HALF_DIAGNOSTICS = (DEC11_JOINT_FOUR_PM, DEC11_FOUR_PM, DEC11_PREVIOUS_FOUR_PM)
DEC11_MINIMUM = '11-dec-min-emittance'
LEGACY_TRIAL = '09-dec-xsr'
TRIAL_LABELS = {
    DEC11_JOINT_FOUR_PM: 'Dec 11 | 4 pm target (52 models)',
    DEC11_FOUR_PM: 'Dec 11 | 4 pm target (5 XSR-matched models only)',
    DEC11_PREVIOUS_FOUR_PM: 'Dec 11 | Previous 4 pm target (2 models)',
    DEC11_MINIMUM: 'Dec 11 | Minimum vertical emittance',
}
SETPOINT_TOLERANCE_A = .001


def trial_model(proposal=TRIAL):
    if proposal==LEGACY_TRIAL:
        return dict(json.loads(DATA.with_name('skew_trial_20261209.json').read_text()),
                    proposal=proposal,objective='xsr')
    if proposal in (*DEC11_HALF_DIAGNOSTICS, DEC11_MINIMUM):
        model = json.loads(DATA.with_name('skew_beta_20261211.json').read_text())
        candidates = model.pop('candidates')
        if proposal == DEC11_JOINT_FOUR_PM:
            candidate = json.loads(DATA.with_name('skew_joint_52_model_20261211.json').read_text())
        elif proposal == DEC11_FOUR_PM:
            candidate = json.loads(DATA.with_name('skew_five_model_20261211.json').read_text())
        else:
            candidate = candidates['minimum' if proposal == DEC11_MINIMUM else 'near4']
        return dict(model, **candidate, proposal=proposal, objective='emittance')
    candidate_key={TRIAL:'xsr',EMITTANCE:'emittance',FOUR_PM:'near_4',MIN_EMITTANCE:'best'}[proposal]
    model=json.loads(DATA.with_name('skew_beta_20261210.json').read_text())
    candidate=model.pop('candidates')[candidate_key]
    return dict(model,**candidate,proposal=proposal,objective='xsr' if proposal==TRIAL else 'emittance')


def vector(values):
    if set(values) != set(COILS):
        raise ValueError('Expected 34 SD and 34 SF supplies.')
    result = np.array([values[n] for n in COILS], dtype=float)
    if result.shape != (68,) or not np.isfinite(result).all():
        raise ValueError('Expected 68 finite current values.')
    return result


def read_skew_calibration(backend):
    values = {}
    for family in ('SD', 'SF'):
        pv = f'SAD:SKEWCOR_{family}CALIB'
        try:
            value = float(backend.get(pv))
        except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
            raise ValueError(f'{pv} calibration read failed: {exc}') from exc
        if not np.isfinite(value) or value == 0:
            raise ValueError(f'{pv} has invalid calibration ({value}).')
        values[family] = value
    return values


def calibrated_plan(model, calibration, anchor, lo, hi):
    reference = model['calibration_per_m_per_A']
    nominal = vector(model['delta_A'])
    with np.errstate(over='ignore', invalid='ignore'):
        reference_gain = np.array([reference[n[:2]] for n in COILS])
        live_gain = np.array([calibration[n[:2]] for n in COILS])
        delta = nominal * reference_gain / live_gain
    if not np.isfinite(delta).all():
        raise ValueError('Live calibration produced a nonfinite current change.')
    # Scale all field changes together when a supply reaches its current limit.
    active = delta != 0
    if not active.any() or np.any(anchor < lo) or np.any(anchor > hi):
        raise ValueError('Starting current or calibrated current change is outside limits.')
    room = np.where(delta > 0, hi-anchor, anchor-lo)
    change_limit = model.get('max_current_change_A', .2)
    if change_limit is not None:
        room = np.minimum(change_limit, room)
    with np.errstate(over='ignore'):
        scale = min(1., float(np.min(room[active] / abs(delta[active]))))
    if scale <= 0:
        raise ValueError('No current margin in this direction.')
    plan = dict(proposal=model['proposal'],source_model=model['lattice_sha256'],
                calibration_per_m_per_A=calibration,reference_per_m_per_A=reference,
                field_scale=scale,delta_A=dict(zip(COILS,(scale*delta).tolist())))
    if 'half_delta_A' in model:
        plan['half_delta_A'] = dict(zip(COILS, (vector(model['half_delta_A'])*reference_gain/live_gain*scale).tolist()))
        plan['fit_sha256'] = model['fit_sha256']
    return plan


def stage_delta(plan, fraction):
    if fraction == .5 and 'half_delta_A' in plan:
        return vector(plan['half_delta_A'])
    return fraction * vector(plan['delta_A'])


def replay_value(replay, fraction, field):
    return float(np.interp(fraction, [p['fraction'] for p in replay], [p[field] for p in replay]))


def predicted_xsr(model, fraction):
    if 'model_replays' in model:
        curves = model['model_replays']
        return float(np.median([replay_value(curves[name], fraction, 'xsr_um')
                                for name in model.get('priority_models', curves)]))
    return replay_value(model['replay'], fraction, 'xsr_um')


def target(optics, choice):
    reference = json.loads(DATA.read_text())[optics]
    if choice == 'half':
        return (vector(reference['base_A']) + vector(reference['protected-small_target_A'])) / 2
    return vector(reference[choice])


def next_step(current, goal):
    difference = goal - current
    distance = np.max(np.abs(difference))
    if distance <= .5:
        return goal.copy()
    # Preserve the straight current path on which the protected orbit was evaluated.
    return current + (.5 / distance) * difference


def _trial_level(current, command, currents, write, cancelled, sample, check_calibration, start_label, test_label):
    def measure(label):
        if cancelled():raise RuntimeError('Operation cancelled.')
        data=sample(label)
        if (data.get('count')!=10 or not data.get('update_verified')
                or not np.isfinite([data['mean'],data['sem']]).all()
                or data['mean']<=0 or data['sem']<0):
            raise ValueError('10 valid fresh XSR updates are required.')
        return data['mean']

    def check_point(expected):
        check,_=currents()
        if cancelled() or np.any(abs(check-expected)>SETPOINT_TOLERANCE_A):
            raise RuntimeError('XSR measurement was interrupted or the currents changed during acquisition.')

    first=measure(f'Before test ({start_label})')
    check_point(current)
    check_calibration()
    try:
        write(command)
        test=measure(f'Testing {test_label}')
        check_point(command)
        check_calibration()
        write(current)
        last=measure(f'Restored to {start_label}')
        check_point(current)
        improvement=(first+last)/2-test
        accepted=improvement>0
        if cancelled():raise RuntimeError('Operation cancelled.')
        if accepted:
            check_calibration()
            write(command)
        if cancelled():raise RuntimeError('Operation cancelled.')
    except BaseException:
        restoration(write)(current)
        raise
    kept=test_label if accepted else start_label
    message=(f'Kept {kept}. XSR before {first:.3f}, at {test_label} {test:.3f}, '
             f'after return {last:.3f} µm. XSR reduction {improvement:+.3f} µm.')
    return accepted,message


def operate(backend, path, mode, goal, cancelled, *, proposal=TRIAL, sample=None, preview_anchor=None, visit=None, level_done=None, preview_plan=None, on_exclude=None, on_warning=None, repeat_half=False):
    if mode not in ('read', 'apply', 'step', 'restore', 'read_trial', 'set_currents', 'trial', 'sequence', 'diagnose'):
        raise ValueError('Unknown skew operation')
    if repeat_half and (mode != 'diagnose' or proposal not in DEC11_HALF_DIAGNOSTICS):
        raise ValueError('Repeated half diagnostics require the Dec 11 4 pm proposal.')
    if backend.unit('skews') != 'A':
        raise ValueError('Skew trim supply interface must support current in amperes.')
    mapping = {n.removeprefix('dr:').removesuffix('$SKEW'): n for n in backend.skews}
    if len(backend.skews) != 68 or set(mapping) != set(COILS):
        raise ValueError('Could not verify the 34 SD and 34 SF supply mappings.')
    names = [mapping[n] for n in COILS]
    pvs = [backend.mapping[n]['set'] for n in names]
    read_pvs = [backend.mapping[n]['read'] for n in names]
    if len(set(pvs)) != 68 or len(set(read_pvs)) != 68:
        raise ValueError('Multiple supplies share the same PV.')

    tolerance = float(backend.profile['current_tolerance_A'])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid current readback tolerance.')
    warned = set()
    def write_settings(affected, values):
        if hasattr(backend,'write_skew_setpoints'):
            backend.write_skew_setpoints(affected,values,tolerance=SETPOINT_TOLERANCE_A)
        else:
            backend.write('skews',affected,values)

    def currents():
        settings = np.array([float(backend.get(pv)) for pv in pvs])
        readings = np.asarray(backend.read('skews', names), dtype=float)
        if readings.shape != (68,) or not np.isfinite([settings, readings]).all():
            raise ValueError('Invalid setpoint or current readback.')
        rows=[]
        for i in np.flatnonzero(abs(settings-readings)>tolerance):
            key=(i,settings[i])
            if key not in warned:
                warned.add(key)
                rows.append(dict(coil=COILS[i],set_A=settings[i],read_A=readings[i],
                                 difference_A=readings[i]-settings[i],set_pv=pvs[i],read_pv=read_pvs[i]))
        if rows:
            event=dict(time=datetime.now().astimezone().isoformat(),mode=mode,tolerance_A=tolerance,warnings=rows)
            with path.with_suffix('.readback-warnings.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            if on_warning:on_warning(event)
        return settings, readings

    def save(record):
        file = QSaveFile(str(path))
        content = json.dumps(record, allow_nan=False).encode()
        if (not file.open(QIODevice.OpenModeFlag.WriteOnly) or
                file.write(content) != len(content) or not file.commit()):
            raise OSError('Could not save the starting currents: ' + str(path))

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + '.lock')
    # A live write can take longer than the default stale lock timeout.
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError('Another 68-skew operation is running.')
    try:
        identity = dict(backend=backend.identity, set_pvs=pvs, read_pvs=read_pvs)
        origin = None
        saved = dict(mapping=identity)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['mapping'] != identity:
                raise ValueError('Saved currents belong to a different supply configuration.')
            origin = vector(saved['start_A'])
        current, readings = currents()
        if mode == 'read':
            return current, readings, origin
        saved_anchor=saved.get('trial_anchor_A',saved.get('dec09_anchor_A'))
        anchor = vector(saved_anchor) if saved_anchor is not None else current.copy()
        if mode == 'restore' and origin is None:
            raise ValueError('No starting currents have been recorded for restoration.')
        goal = origin if mode == 'restore' else np.asarray(goal, dtype=float)
        lo, hi = (np.asarray(v, dtype=float) for v in backend.limits('skews', names))
        if lo.shape != (68,) or hi.shape != (68,) or not np.isfinite([lo, hi]).all():
            raise ValueError('Individual supply limits are unavailable.')
        lo, hi = np.maximum(lo, -10.), np.minimum(hi, 10.)
        if mode in ('read_trial','set_currents','trial','sequence','diagnose'):
            model=trial_model(proposal)
            calibration=read_skew_calibration(backend)
            plan=calibrated_plan(model,calibration,anchor,lo,hi)
            delta=vector(plan['delta_A'])
            if mode=='read_trial':
                return current,readings,origin,anchor,dict(plan, excluded_coils=saved.get('excluded_coils', []))
            if preview_anchor is None or not np.allclose(anchor,preview_anchor,rtol=0,atol=.001):
                raise ValueError('Starting settings changed after preview. Read currents to update targets.')
            if preview_plan is not None and {k:v for k,v in preview_plan.items() if k!='excluded_coils'}!=plan:
                raise ValueError('Calibration or current margin changed after preview. Read currents to recalculate.')
            if mode=='diagnose' and visit is None:
                raise ValueError('Diagnostic acquisition procedure is missing.')
            if mode=='set_currents' and preview_plan is None:
                raise ValueError('Read currents to preview calibrated targets.')
            if mode in ('set_currents','trial') and not any(np.allclose(goal,stage_delta(plan,f),atol=1e-9,rtol=0) for f in (.5,1)):
                raise ValueError('Select the recalculated half or full amplitude.')
            if mode in ('trial','sequence') and sample is None:raise ValueError('XSR acquisition procedure is missing.')
        def within_limits(values):
            if values.shape != (68,) or not np.isfinite(values).all():
                raise ValueError('Expected 68 finite target currents.')
            invalid = active & ((values < lo) | (values > hi))
            if np.any(invalid):
                raise ValueError('Current outside limits: ' + ', '.join(np.array(COILS)[invalid]))
        managed = set(saved.get('managed_coils', COILS if origin is not None else ()))
        excluded = set(saved.get('excluded_coils', ())) if mode != 'restore' else set(COILS)-managed
        active = np.array([name not in excluded for name in COILS])
        initial = current.copy()
        if np.any(active & (abs(current-readings) > tolerance)):
            # A physical readback offset alone is only a warning. Confirm the IOC
            # setting independently while keeping the original preview as the reference.
            timeout = float(backend.profile['readback_timeout_s'])
            if not np.isfinite(timeout) or timeout < 0:
                raise ValueError('Invalid setpoint verification timeout.')
            deadline = time.monotonic() + timeout
            while True:
                if cancelled():raise RuntimeError('Setpoint verification cancelled.')
                settings, readings = currents()
                bad = np.flatnonzero(active & (abs(settings-initial)>SETPOINT_TOLERANCE_A))
                if not bad.size:break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    excluded.update(COILS[j] for j in bad)
                    active[bad] = False
                    current[bad] = settings[bad]
                    break
                time.sleep(min(.25,remaining))
        held = [n for n in COILS if n in excluded and (mode!='restore' or n in managed)]
        if held:
            rows = [dict(coil=n,expected_set_A=float(initial[i]),set_A=float(current[i]),read_A=float(readings[i]),
                         difference_A=float(readings[i]-current[i]),set_pv=pvs[i],read_pv=read_pvs[i])
                    for i,n in enumerate(COILS) if n in held]
            event = dict(time=datetime.now().astimezone().isoformat(),mode=mode,tolerance_A=tolerance,
                         setpoint_tolerance_A=SETPOINT_TOLERANCE_A,excluded=rows)
            with path.with_suffix('.exclusions.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            if on_exclude:on_exclude(event)
        if not active.any() and (mode!='restore' or managed):
            raise ValueError('All supplies excluded. No commands issued.')
        if mode!='restore':
            saved['excluded_coils'] = [n for n in COILS if n in excluded]
        def remember(changed):
            managed.update(COILS[j] for j in changed)
            saved['managed_coils'] = [n for n in COILS if n in managed]
            save(saved)
        def needs_write(command):
            dropped = active & (command!=0) & (readings==0)
            return np.flatnonzero(active & ((abs(command-current)>1e-10) | dropped))
        if mode in ('set_currents','trial','sequence','diagnose'):
            levels = [np.where(active,anchor+stage_delta(plan,f),current) for f in (0,.5,1)]
            distances=[np.max(abs(current-v)) for v in levels]
            level=int(np.argmin(distances)) if min(distances)<=.001 else None
            if repeat_half and level != 0:
                raise ValueError('Restore the trial baseline before the two half-amplitude diagnostic cycles.')
            previous_plan=saved.get('trial_plan',saved.get('dec09_plan'))
            if previous_plan and 'proposal' not in previous_plan:
                previous_plan=dict(previous_plan,proposal=LEGACY_TRIAL,
                                   source_model=trial_model(LEGACY_TRIAL)['lattice_sha256'])
            if saved_anchor is not None and level!=0:
                if (previous_plan or {}).get('proposal',LEGACY_TRIAL)!=proposal:
                    raise ValueError('Another skew proposal is active. Restore starting currents before switching proposals.')
                previous_cal=(previous_plan or {}).get('calibration_per_m_per_A',model['calibration_per_m_per_A'])
                if previous_cal!=calibration or (previous_plan and previous_plan!=plan):
                    raise ValueError('Conditions changed for the accepted currents. Restore starting currents before recalculating.')
            if mode!='trial' and level is None:
                raise ValueError('Current settings match neither the starting point nor half or full amplitude. Check the restoration target.')
            if mode in ('set_currents','trial'):
                stages=[1 if np.allclose(goal,stage_delta(plan,.5),atol=1e-9,rtol=0) else 2]
            elif mode=='sequence':
                if level and saved.get('confirmed_fraction')!=level/2:
                    raise ValueError('No XSR acceptance record for current settings. Restore starting currents before starting the trial.')
                stages=list(range(level+1,3))
            else:
                stages=[level+1 if level<2 else 1]
            messages=[]
            if not stages:
                dropped=needs_write(current)
                if dropped.size:
                    if cancelled():raise RuntimeError('Operation cancelled.')
                    write_settings([names[j] for j in dropped],current[dropped])
                    current,readings=currents()
                return current,readings,origin,anchor,'Full amplitude already reached.'
            for i in stages:
                command=levels[i]
                within_limits(command)
                if np.max(abs(command-current))>np.max(abs(delta))+.005:
                    raise ValueError('Currents changed from the starting settings. Check currents and the restoration target.')
                changed=needs_write(command)
                if not changed.size:
                    if repeat_half:raise ValueError('No active skew change at half amplitude.')
                    return current,readings,origin,anchor,'Selected setting already reached.'
                if cancelled():raise RuntimeError('Operation cancelled.')
                if origin is None:
                    within_limits(current)
                    origin=current.copy()
                    saved['start_A']=dict(zip(COILS,origin.tolist()))
                if previous_plan!=plan or mode=='set_currents':
                    saved.pop('confirmed_fraction',None)
                saved['trial_plan']=plan
                saved['trial_anchor_A']=dict(zip(COILS,anchor.tolist()))
                saved.pop('dec09_plan',None)
                saved.pop('dec09_anchor_A',None)
                previous_plan=plan
                remember(changed)
                affected=[names[j] for j in changed]
                def write(values):
                    write_settings(affected,values[changed])
                    settings,actual=currents()
                    if np.any(abs(settings-values)>SETPOINT_TOLERANCE_A):
                        raise RuntimeError('Skew setpoints differ from the commanded values.')
                    return settings,actual
                def check_calibration():
                    if read_skew_calibration(backend)!=calibration:
                        raise ValueError('Calibration changed during the trial. Read currents to recalculate.')
                if mode=='set_currents':
                    check_calibration()
                    if cancelled():raise RuntimeError('Operation cancelled.')
                    try:
                        settings,actual=write(command)
                        if cancelled():raise RuntimeError('Operation cancelled.')
                    except BaseException:
                        restoration(write)(current)
                        raise
                    return settings,actual,origin,anchor,f'{50*i}% currents set.'
                # A is measured before the first new setting is applied.
                dropped=needs_write(current)
                if dropped.size:
                    write_settings([names[j] for j in dropped],current[dropped])
                if mode=='diagnose':
                    for prefix in (('1.', '2.') if repeat_half else ('',)):
                        if cancelled():raise RuntimeError('Diagnostics cancelled.')
                        visit(prefix+'A',level/2)
                        settings,actual=currents()
                        if np.any(abs(settings-current)>SETPOINT_TOLERANCE_A):
                            raise RuntimeError('Starting currents changed during diagnostics.')
                        check_calibration()
                        if cancelled():raise RuntimeError('Diagnostics cancelled.')
                        try:
                            write(command)
                            visit(prefix+'B',i/2)
                        finally:
                            restoration(write)(current)
                        visit(prefix+'A2',level/2)
                    settings,actual=currents()
                    return settings,actual,origin,anchor,'Diagnostics complete. Starting currents restored.'
                start_label={0:'starting currents',1:'50% change',2:'100% change'}.get(level,'pre-test currents')
                test_label=f'{50*i}% change'
                accepted,message=_trial_level(current,command,currents,write,cancelled,sample,check_calibration,
                                              start_label,test_label)
                if accepted:
                    saved['confirmed_fraction']=i/2
                    try:
                        save(saved)
                    except OSError:
                        restoration(write)(current)
                        raise
                current,readings=currents()
                messages.append(message)
                if level_done:level_done(i/2,accepted,current,readings,message)
                if not accepted:break
                level=i
            return current,readings,origin,anchor,'\n'.join(messages)
        if goal.shape != (68,):
            raise ValueError('Expected targets for all 68 supplies.')
        goal = np.where(active,goal,current)
        within_limits(goal)
        command = next_step(current, goal) if mode == 'step' else goal
        within_limits(command)
        if cancelled():
            raise RuntimeError('Operation cancelled.')
        changed = needs_write(command)
        if changed.size:
            if origin is None:
                within_limits(current)
                origin = current.copy()
                saved['start_A']=dict(zip(COILS, origin.tolist()))
            if mode != 'restore':remember(changed)
            if cancelled():
                raise RuntimeError('Operation cancelled. Starting currents have been saved.')
            affected = [names[i] for i in changed]
            before_click = current[changed].copy()
            write_settings(affected, command[changed])
            current, readings = currents()
            if mode != 'restore' and cancelled():
                write_settings(affected, before_click)
                raise RuntimeError('Operation cancelled. Settings restored to their values before this operation.')
        if np.any(abs(current-command) > SETPOINT_TOLERANCE_A):
            raise RuntimeError('Setpoint verification failed. Starting currents have been saved.')
        if mode == 'restore':
            if held:
                raise RuntimeError('Restoration pending for supplies with mismatched setpoints. Starting currents retained.')
            path.unlink()
            origin = None
        return current, readings, origin
    finally:
        lock.unlock()
