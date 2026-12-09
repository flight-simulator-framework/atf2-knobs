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
TRIAL = '09-dec-xsr'
SETPOINT_TOLERANCE_A = .001


def trial_model():
    with DATA.with_name('skew_trial_20261209.json').open() as stream:
        return json.load(stream)


def vector(values):
    if set(values) != set(COILS):
        raise ValueError('SD/SF 各34台の電源名が一致しません。')
    result = np.array([values[n] for n in COILS], dtype=float)
    if result.shape != (68,) or not np.isfinite(result).all():
        raise ValueError('68台分の有限な電流値が必要です。')
    return result


def read_skew_calibration(backend):
    values = {}
    for family in ('SD', 'SF'):
        pv = f'SAD:SKEWCOR_{family}CALIB'
        try:
            value = float(backend.get(pv))
        except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
            raise ValueError(f'{pv} の校正値を読み取れません: {exc}') from exc
        if not np.isfinite(value) or value == 0:
            raise ValueError(f'{pv} の校正値が無効です ({value})。')
        values[family] = value
    return values


def calibrated_plan(model, calibration, anchor, lo, hi):
    reference = model['calibration_per_m_per_A']
    nominal = vector(model['delta_A'])
    with np.errstate(over='ignore', invalid='ignore'):
        delta = nominal * np.array([reference[n[:2]] for n in COILS]) / np.array([calibration[n[:2]] for n in COILS])
    if not np.isfinite(delta).all():
        raise ValueError('実機校正で有限な電流差を計算できません。')
    # Keep the coordinated magnetic-strength direction and the original 0.2 A budget.
    active = delta != 0
    if not active.any() or np.any(anchor < lo) or np.any(anchor > hi):
        raise ValueError('基準電流または校正後の電流差が範囲外です。')
    room = np.minimum(.2, np.where(delta > 0, hi-anchor, anchor-lo))
    with np.errstate(over='ignore'):
        scale = min(1., float(np.min(room[active] / abs(delta[active]))))
    if scale <= 0:
        raise ValueError('この方向の電流余裕がありません。')
    return dict(calibration_per_m_per_A=calibration,reference_per_m_per_A=reference,
                field_scale=scale,delta_A=dict(zip(COILS,(scale*delta).tolist())))


def predicted_xsr(model, fraction):
    replay=model['replay']
    return float(np.interp(fraction,[p['fraction'] for p in replay],[p['xsr_um'] for p in replay]))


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


def _trial_level(current, command, currents, write, cancelled, sample, check_calibration):
    def measure(label):
        if cancelled():raise RuntimeError('操作をキャンセルしました。')
        data=sample(label)
        if (data.get('count')!=10 or not data.get('update_verified')
                or not np.isfinite([data['mean'],data['sem']]).all()
                or data['mean']<=0 or data['sem']<0):
            raise ValueError('有効なXSRの新規10更新が必要です。')
        return data['mean']

    def check_point(expected):
        check,_=currents()
        if cancelled() or np.any(abs(check-expected)>SETPOINT_TOLERANCE_A):
            raise RuntimeError('XSR測定が中断されたか、測定中に電流が変わりました。')

    first=measure('開始 A')
    check_point(current)
    check_calibration()
    try:
        write(command)
        test=measure('候補 B')
        check_point(command)
        check_calibration()
        write(current)
        last=measure('復帰 A')
        check_point(current)
        improvement=(first+last)/2-test
        accepted=improvement>0
        if cancelled():raise RuntimeError('操作をキャンセルしました。')
        if accepted:
            check_calibration()
            write(command)
        if cancelled():raise RuntimeError('操作をキャンセルしました。')
    except BaseException:
        restoration(write)(current)
        raise
    message=(f'XSR A/B/A = {first:.3f} / {test:.3f} / {last:.3f} µm。改善量 {improvement:+.4g} µm。'
             + ('候補を設定しました。' if accepted else '操作前の設定を維持しました。'))
    return accepted,message


def operate(backend, path, mode, goal, cancelled, *, sample=None, preview_anchor=None, visit=None, level_done=None, preview_plan=None, on_exclude=None, on_warning=None):
    if mode not in ('read', 'apply', 'step', 'restore', 'read_trial', 'trial', 'sequence', 'diagnose'):
        raise ValueError('Unknown skew operation')
    if backend.unit('skews') != 'A':
        raise ValueError('スキュートリムの単位が A の電源インターフェースが必要です。')
    mapping = {n.removeprefix('dr:').removesuffix('$SKEW'): n for n in backend.skews}
    if len(backend.skews) != 68 or set(mapping) != set(COILS):
        raise ValueError('SD/SF 各34台の電源対応を確認できません。')
    names = [mapping[n] for n in COILS]
    pvs = [backend.mapping[n]['set'] for n in names]
    read_pvs = [backend.mapping[n]['read'] for n in names]
    if len(set(pvs)) != 68 or len(set(read_pvs)) != 68:
        raise ValueError('複数の電源に同じPVが割り当てられています。')

    tolerance = float(backend.profile['current_tolerance_A'])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('電流の読戻し許容差が不正です。')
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
            raise ValueError('有効な設定・読戻し電流を取得できません。')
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
            raise OSError('開始電流を保存できません: ' + str(path))

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + '.lock')
    # A live write can take longer than the default stale lock timeout.
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError('他の68台電流操作が進行中です。')
    try:
        identity = dict(backend=backend.identity, set_pvs=pvs, read_pvs=read_pvs)
        origin = None
        saved = dict(mapping=identity)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['mapping'] != identity:
                raise ValueError('保存した開始電流と現在の電源構成が異なります。')
            origin = vector(saved['start_A'])
        current, readings = currents()
        if mode == 'read':
            return current, readings, origin
        anchor = vector(saved['dec09_anchor_A']) if 'dec09_anchor_A' in saved else current.copy()
        if mode == 'restore' and origin is None:
            raise ValueError('復帰する開始電流はまだ記録されていません。')
        goal = origin if mode == 'restore' else np.asarray(goal, dtype=float)
        lo, hi = (np.asarray(v, dtype=float) for v in backend.limits('skews', names))
        if lo.shape != (68,) or hi.shape != (68,) or not np.isfinite([lo, hi]).all():
            raise ValueError('電源ごとの上下限が不明です。')
        lo, hi = np.maximum(lo, -10.), np.minimum(hi, 10.)
        if mode in ('read_trial','trial','sequence','diagnose'):
            model=trial_model()
            calibration=read_skew_calibration(backend)
            plan=calibrated_plan(model,calibration,anchor,lo,hi)
            delta=vector(plan['delta_A'])
            if mode=='read_trial':
                return current,readings,origin,anchor,dict(plan, excluded_coils=saved.get('excluded_coils', []))
            if preview_anchor is None or not np.allclose(anchor,preview_anchor,rtol=0,atol=.001):
                raise ValueError('表示後に開始設定が変わりました。「現在値を読む」で目標を更新してください。')
            if preview_plan is not None and {k:v for k,v in preview_plan.items() if k!='excluded_coils'}!=plan:
                raise ValueError('表示後に校正値または電流余裕が変わりました。「現在値を読む」で再計算してください。')
            if mode=='diagnose' and visit is None:
                raise ValueError('診断の測定手順がありません。')
            if mode=='trial' and not any(np.allclose(goal,f*delta,atol=1e-9,rtol=0) for f in (.5,1)):
                raise ValueError('再計算後の半幅または全幅を選んでください。')
            if mode!='diagnose' and sample is None:raise ValueError('XSRの測定手順がありません。')
        def within_limits(values):
            if values.shape != (68,) or not np.isfinite(values).all():
                raise ValueError('68台分の有限な目標電流が必要です。')
            invalid = active & ((values < lo) | (values > hi))
            if np.any(invalid):
                raise ValueError('電流範囲外: ' + ', '.join(np.array(COILS)[invalid]))
        managed = set(saved.get('managed_coils', COILS if origin is not None else ()))
        excluded = set(saved.get('excluded_coils', ())) if mode != 'restore' else set(COILS)-managed
        active = np.array([name not in excluded for name in COILS])
        initial = current.copy()
        if np.any(active & (abs(current-readings) > tolerance)):
            # A physical readback offset alone is only a warning. Confirm the IOC
            # setting independently while keeping the original preview as the reference.
            timeout = float(backend.profile['readback_timeout_s'])
            if not np.isfinite(timeout) or timeout < 0:
                raise ValueError('設定確認の待機時間が不正です。')
            deadline = time.monotonic() + timeout
            while True:
                if cancelled():raise RuntimeError('設定の確認をキャンセルしました。')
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
            raise ValueError('対象電源がすべて除外されました。書き込みはしていません。')
        if mode!='restore':
            saved['excluded_coils'] = [n for n in COILS if n in excluded]
        def remember(changed):
            managed.update(COILS[j] for j in changed)
            saved['managed_coils'] = [n for n in COILS if n in managed]
            save(saved)
        if mode in ('trial','sequence','diagnose'):
            levels = [np.where(active,anchor+f*delta,current) for f in (0,.5,1)]
            distances=[np.max(abs(current-v)) for v in levels]
            level=int(np.argmin(distances)) if min(distances)<=.001 else None
            previous_plan=saved.get('dec09_plan')
            if 'dec09_anchor_A' in saved and level!=0:
                previous_cal=(previous_plan or {}).get('calibration_per_m_per_A',model['calibration_per_m_per_A'])
                if previous_cal!=calibration or (previous_plan and previous_plan!=plan):
                    raise ValueError('採用済み電流の計算条件が変わりました。「最初に戻す」で復帰してから再計算してください。')
            if mode!='trial' and level is None:
                raise ValueError('現在設定が開始・半幅・全幅のいずれとも一致しません。復帰先を確認してください。')
            if mode=='trial':
                stages=[1 if np.allclose(goal,.5*delta) else 2]
            elif mode=='sequence':
                if level and saved.get('confirmed_fraction')!=level/2:
                    raise ValueError('現在設定のXSR採用記録がありません。「最初に戻す」で復帰してから試験を開始してください。')
                stages=list(range(level+1,3))
            else:
                stages=[level+1 if level<2 else 1]
            messages=[]
            if not stages:
                return current,readings,origin,anchor,'全幅に到達済みです。'
            for i in stages:
                command=levels[i]
                within_limits(command)
                if np.max(abs(command-current))>np.max(abs(delta))+.005:
                    raise ValueError('開始設定から電流が変わっています。現在値と復帰先を確認してください。')
                changed=np.flatnonzero(abs(command-current)>1e-10)
                if not changed.size:
                    return current,readings,origin,anchor,'選択した設定に到達済みです。'
                if cancelled():raise RuntimeError('操作をキャンセルしました。')
                if origin is None:
                    within_limits(current)
                    origin=current.copy()
                    saved['start_A']=dict(zip(COILS,origin.tolist()))
                saved['dec09_plan']=plan
                saved['dec09_anchor_A']=dict(zip(COILS,anchor.tolist()))
                remember(changed)
                affected=[names[j] for j in changed]
                def write(values):
                    write_settings(affected,values[changed])
                    settings,actual=currents()
                    if np.any(abs(settings-values)>SETPOINT_TOLERANCE_A):
                        raise RuntimeError('68台の電流が指令と一致しません。')
                def check_calibration():
                    if read_skew_calibration(backend)!=calibration:
                        raise ValueError('試験中に校正値が変わりました。「現在値を読む」で再計算してください。')
                if mode=='diagnose':
                    visit('A',level/2)
                    settings,actual=currents()
                    if np.any(abs(settings-current)>SETPOINT_TOLERANCE_A):
                        raise RuntimeError('診断中に開始電流が変わりました。')
                    check_calibration()
                    if cancelled():raise RuntimeError('診断をキャンセルしました。')
                    try:
                        write(command)
                        visit('B',i/2)
                    finally:
                        restoration(write)(current)
                    visit('A2',level/2)
                    settings,actual=currents()
                    return settings,actual,origin,anchor,'診断完了。診断開始時の電流に復帰しました。'
                label='半幅' if i==1 else '全幅'
                callback=(lambda phase:sample(label+' '+phase)) if mode=='sequence' else sample
                accepted,message=_trial_level(current,command,currents,write,cancelled,callback,check_calibration)
                if accepted:
                    saved['confirmed_fraction']=i/2
                    try:
                        save(saved)
                    except OSError:
                        restoration(write)(current)
                        raise
                current,readings=currents()
                messages.append(label+' '+message)
                if level_done:level_done(i/2,accepted,current,readings,message)
                if not accepted:break
            return current,readings,origin,anchor,' '.join(messages)
        if goal.shape != (68,):
            raise ValueError('68台分の目標電流が必要です。')
        goal = np.where(active,goal,current)
        within_limits(goal)
        command = next_step(current, goal) if mode == 'step' else goal
        within_limits(command)
        if cancelled():
            raise RuntimeError('操作をキャンセルしました。')
        changed = np.flatnonzero(abs(command-current) > 1e-10)
        if changed.size:
            if origin is None:
                within_limits(current)
                origin = current.copy()
                saved['start_A']=dict(zip(COILS, origin.tolist()))
            if mode != 'restore':remember(changed)
            if cancelled():
                raise RuntimeError('操作をキャンセルしました。開始電流は保存されています。')
            affected = [names[i] for i in changed]
            before_click = current[changed].copy()
            write_settings(affected, command[changed])
            current, readings = currents()
            if mode != 'restore' and cancelled():
                write_settings(affected, before_click)
                raise RuntimeError('操作をキャンセルし、今回の操作直前の設定に戻しました。')
        if np.any(abs(current-command) > SETPOINT_TOLERANCE_A):
            raise RuntimeError('設定後の電流照合に失敗。開始電流は保存されています。')
        if mode == 'restore':
            if held:
                raise RuntimeError('対象電源の一部が設定不一致で復帰保留です。復帰用の開始電流を保持しました。')
            path.unlink()
            origin = None
        return current, readings, origin
    finally:
        lock.unlock()
