"""Apply the Nov 26 absolute SD/SF trim settings through the configured current backend."""
import json
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QIODevice, QLockFile, QSaveFile

DATA = Path(__file__).with_name('reference_rings') / 'extraction_skew_targets.json'
COILS = tuple(f'{family}1R.{i}' for family in ('SD', 'SF') for i in range(1, 35))


def vector(values):
    if set(values) != set(COILS):
        raise ValueError('SD/SF 各34台の電源名が一致しません。')
    result = np.array([values[n] for n in COILS], dtype=float)
    if result.shape != (68,) or not np.isfinite(result).all():
        raise ValueError('68台分の有限な電流値が必要です。')
    return result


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


def operate(backend, path, mode, goal, cancelled):
    if mode not in ('read', 'apply', 'step', 'restore'):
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

    def currents():
        settings = np.array([float(backend.get(pv)) for pv in pvs])
        readings = np.asarray(backend.read('skews', names), dtype=float)
        if readings.shape != (68,) or not np.isfinite([settings, readings]).all():
            raise ValueError('有効な設定・読戻し電流を取得できません。')
        return settings, readings

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path) + '.lock')
    # A live write can take longer than the default stale lock timeout.
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError('他の68台電流操作が進行中です。')
    try:
        identity = dict(backend=backend.identity, set_pvs=pvs, read_pvs=read_pvs)
        origin = None
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['mapping'] != identity:
                raise ValueError('保存した開始電流と現在の電源構成が異なります。')
            origin = vector(saved['start_A'])
        current, readings = currents()
        if mode == 'read':
            return current, readings, origin
        if mode == 'restore' and origin is None:
            raise ValueError('復帰する開始電流はまだ記録されていません。')
        goal = origin if mode == 'restore' else np.asarray(goal, dtype=float)
        lo, hi = (np.asarray(v, dtype=float) for v in backend.limits('skews', names))
        if lo.shape != (68,) or hi.shape != (68,) or not np.isfinite([lo, hi]).all():
            raise ValueError('電源ごとの上下限が不明です。')
        lo, hi = np.maximum(lo, -10.), np.minimum(hi, 10.)
        def within_limits(values):
            if values.shape != (68,) or not np.isfinite(values).all():
                raise ValueError('68台分の有限な目標電流が必要です。')
            invalid = (values < lo) | (values > hi)
            if np.any(invalid):
                raise ValueError('電流範囲外: ' + ', '.join(np.array(COILS)[invalid]))
        within_limits(goal)
        tolerance = float(backend.profile['current_tolerance_A'])
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('電流の読戻し許容差が不正です。')
        if mode != 'restore' and np.any(abs(current-readings) > tolerance):
            raise ValueError('設定電流と読戻しが一致していません。')
        command = next_step(current, goal) if mode == 'step' else goal
        within_limits(command)
        if cancelled():
            raise RuntimeError('操作をキャンセルしました。')
        changed = np.flatnonzero(abs(command-current) > 1e-10)
        if mode == 'restore':
            changed = np.flatnonzero((abs(command-current) > 1e-10) | (abs(command-readings) > tolerance))
        if changed.size:
            if origin is None:
                within_limits(current)
                origin = current.copy()
                record = dict(mapping=identity, start_A=dict(zip(COILS, origin.tolist())))
                file = QSaveFile(str(path))
                content = json.dumps(record, allow_nan=False).encode()
                if (not file.open(QIODevice.OpenModeFlag.WriteOnly) or
                        file.write(content) != len(content) or not file.commit()):
                    raise OSError('開始電流を保存できません: ' + str(path))
            if cancelled():
                raise RuntimeError('操作をキャンセルしました。開始電流は保存されています。')
            affected = [names[i] for i in changed]
            before_click = current[changed].copy()
            backend.write('skews', affected, command[changed])
            current, readings = currents()
            if mode != 'restore' and cancelled():
                backend.write('skews', affected, before_click)
                raise RuntimeError('操作をキャンセルし、今回の操作直前の設定に戻しました。')
        if np.any(abs(current-command) > tolerance) or np.any(abs(readings-command) > tolerance):
            raise RuntimeError('設定後の電流照合に失敗。開始電流は保存されています。')
        if mode == 'restore':
            path.unlink()
            origin = None
        return current, readings, origin
    finally:
        lock.unlock()
