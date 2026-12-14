"""One-coil-at-a-time XSR minimization using measured SD/SF trim currents."""
import numpy as np

from Knobs.DRCorrection.core import Cancelled
from .bump_fit import NoXSRMinimum, best_measured_command, next_xsr_point, size_fit
from .dr_ict import DRICT, DRICTTrip
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint
from .shift_package import now
from .skew_coil_scan import TrimReadbackError, _ScanSupply, scan_lock, scan_supplies, validate_scan
from .skew_targets import COILS, SETPOINT_TOLERANCE_A


DRIFT_LIMIT_UM = .10
MAX_EXTRA_BATCHES = 2


def xsr_drift(xsr):
    """Signed change across one batch, in µm. Keep the accepted sample count at ten."""
    values = np.asarray(xsr.get('values'), dtype=float)
    if (xsr['count'] != 10 or not xsr.get('update_verified') or values.shape != (10,)
            or not np.isfinite(values).all() or (values <= 0).any()
            or not np.isfinite([xsr['mean'], xsr['sem']]).all()
            or xsr['mean'] <= 0 or xsr['sem'] < 0):
        raise ValueError('Ten fresh positive XSR measurements required')
    return float(values[-3:].mean() - values[:3].mean())


def verification_start(points, command, step):
    """Repeat the original approach if known. Stay inside the measured window."""
    previous = next((p for p in points if abs(p['command_A'] - command) < SETPOINT_TOLERANCE_A), None)
    if previous is not None and previous['approach_direction'] != 'hold':
        return previous['approach_from_A']
    low = min(p['command_A'] for p in points)
    high = max(p['command_A'] for p in points)
    if command - low >= SETPOINT_TOLERANCE_A:
        return max(low, command - step)
    return min(high, command + step)


def repeat_difference(previous, point):
    return dict(delta_xsr_um=point['xsr']['mean'] - previous['xsr']['mean'],
                combined_sem_um=float(np.hypot(point['xsr']['sem'], previous['xsr']['sem'])),
                delta_read_A=point['read_A'] - previous['read_A'],
                delta_command_A=point['command_A'] - previous['command_A'],
                previous_direction=previous['approach_direction'],
                direction=point['approach_direction'])


def initial_offsets(base, lo, hi, step):
    """Choose five uniformly spaced points including zero, favoring a centered window."""
    if not np.isfinite([base,lo,hi,step]).all() or not lo <= base <= hi or step <= 0:
        raise ValueError('Invalid starting current or scan limits')
    best_spacing = 0.
    for left in (2,1,3,0,4):
        right = 4-left
        spacing = min(step, (base-lo)/left if left else step, (hi-base)/right if right else step)
        if spacing > best_spacing+1.e-12:
            best_spacing = spacing
            first = -left
    if best_spacing < SETPOINT_TOLERANCE_A:
        raise NoXSRMinimum('Insufficient current range for five distinct points')
    grid = np.arange(first,first+5)*best_spacing
    return [0., *(float(x) for x in grid if x!=0.)]


def optimize_coil(row,supply,service,ict,step,bounds,publish,progress,percent,trouble):
    base = supply.base
    lo,hi = bounds
    offsets = initial_offsets(base,lo,hi,step)

    def restore():
        if supply.dirty:
            supply.restore()
        row.pop('active_command_A',None)

    def pause():
        restore()
        row.update(status='Paused at start')
        publish()
        service.pause_checkpoint(progress,percent)

    def measure(offset, phase):
        command = float(np.clip(base+offset,lo,hi))
        points = row['points']
        approach = verification_start(points,command,step) if phase=='Verify optimum' else None
        rejected = []

        def read_batches(start):
            direction = 'up' if command > start else 'down' if command < start else 'hold'

            def sample(result):
                ict.good(fresh=False)
                progress(percent,f"{row['coil']} · {row['status']} · {command:.3f} A · XSR {result['count']}/10")
                publish(live=(command,result),persist=False)

            while True:
                xsr = supply.backend.sample_xsr(service.cancel,count=10,callback=sample)
                drift = xsr_drift(xsr)
                supply.verify_sets(command)
                final_read = supply.settle(command,service.cancel)
                point = dict(phase=phase,command_A=command,read_A=final_read,amplitude_A=command-base,
                             requested_amplitude_A=command-base,xsr=xsr,drift_um=drift,
                             approach_from_A=start,approach_direction=direction,
                             extra_batches=len(rejected))
                for index in reversed(range(len(points))):
                    previous = points[index]
                    if abs(previous['command_A']-command) < SETPOINT_TOLERANCE_A:
                        point['repeat'] = dict(previous_point_index=index,**repeat_difference(previous,point))
                        break
                if rejected:
                    point['vs_previous_batch'] = repeat_difference(rejected[-1],point)
                if abs(drift) <= DRIFT_LIMIT_UM + 1.e-12:
                    return point
                rejected.append(point)
                row['drift_batches'].append(dict(point_index=len(points),**point))
                row['status'] = f'XSR drift {drift:+.3f} µm'
                publish()
                service.check_cancel()
                if len(rejected) > MAX_EXTRA_BATCHES:
                    raise NoXSRMinimum('Persistent XSR drift after three batches')
                if service.pause_requested.is_set():
                    return None
                row['status'] += f' · Retry {len(rejected)}/{MAX_EXTRA_BATCHES}'
                publish(persist=False)
                ict.good()
                supply.verify_sets(command)

        while True:
            service.check_cancel()
            if service.pause_requested.is_set():
                pause()
            supply.verify_sets(supply.expected)
            try:
                ict.good()
                row.update(status=phase,active_command_A=command)
                publish()
                if approach is not None and supply.expected != approach:
                    supply.move_to(approach,service.cancel)
                    supply.settle(approach,service.cancel)
                    supply.verify_sets(approach)
                    service.check_cancel()
                    if service.pause_requested.is_set():
                        pause()
                        continue
                start = supply.expected
                if command != supply.expected:
                    supply.move_to(command,service.cancel)
                reading = supply.settle(command,service.cancel)
                if supply.reference_read is None:
                    supply.reference_read = reading

                point = read_batches(start)
                if point is None:
                    pause()
                    continue
            except (NoXSRMinimum,Cancelled):
                raise
            except (ValueError,RuntimeError,OSError) as exc:
                restore()
                if isinstance(exc, TrimReadbackError):
                    raise
                row.update(status='Paused',reason=str(exc))
                publish()
                kwargs = dict(recovery_check=ict.recovery_check(exc.minimum)) if isinstance(exc,DRICTTrip) else {}
                trouble(f"{row['coil']} at {command:.3f} A: {exc}",**kwargs)
                row.pop('reason',None)
                continue
            row['status'] = phase
            points.append(point)
            publish()
            service.check_cancel()
            if phase=='Verify optimum' and service.pause_requested.is_set():
                pause()
                continue
            return point

    for offset in offsets:
        measure(offset,'Initial scan')
    points = row['points']
    floor = float(np.median([p['xsr']['sem'] for p in points]))
    while True:
        fit = row['fit'] = size_fit(points,(lo-base,hi-base),floor,unit='A')
        publish()
        decision = next_xsr_point(fit,points,[],unit='A',extension=step)
        if decision is None:
            optimum = fit['best_A']
            break
        offset,phase = decision
        if phase=='measured optimum':
            optimum = offset
            break
        offset = float(np.clip(offset,lo-base,hi-base))
        if any(abs(offset-p['amplitude_A']) < SETPOINT_TOLERANCE_A for p in points):
            optimum = best_measured_command(points,'A')
            row['edge_limit_A'] = base+offset
            break
        measure(offset,'Extend edge')
    best = min(points,key=lambda p:p['xsr']['mean'])['xsr']
    if abs(optimum)<=SETPOINT_TOLERANCE_A:
        optimum=0.
    final = measure(optimum,'Verify optimum')
    xsr = final['xsr']
    row['verification_delta_from_start_um'] = xsr['mean'] - points[0]['xsr']['mean']
    if row['verification_delta_from_start_um'] >= 0:
        raise NoXSRMinimum('Verification did not improve on starting XSR')
    tolerance = 3*np.hypot(max(floor,xsr['sem']),max(floor,best['sem']))+.001
    if xsr['mean'] > best['mean']+tolerance:
        raise NoXSRMinimum('Verification was worse than the best measured XSR')
    return final['command_A']


def run_trim_scan(backend,service,lock_path,path,selected,step,fixed,progress,update,trouble):
    validate_scan(selected,step)
    prepare_destination(path)
    with scan_lock(lock_path):
        names,sets,held,setpoints,expected,tol = scan_supplies(backend,lock_path,fixed)
        ict = DRICT(backend,service.cancel)
        record = dict(schema='dr-sd-sf-trim-xsr-1',machine=backend.identity,started=now(),step_A=step,
                      selected=list(selected),baseline_set_A=dict(zip(COILS,expected)),status='Running',coils={},
                      drift_limit_um=DRIFT_LIMIT_UM,max_extra_batches=MAX_EXTRA_BATCHES)
        save_checkpoint(path,record)
        try:
            for index,coil in enumerate(selected):
                service.check_cancel()
                i=COILS.index(coil)
                supply=_ScanSupply(backend,sets,i,names[i],expected,step,tol,setpoints)
                row=record['coils'][coil]=dict(coil=coil,baseline_A=supply.base,status='Starting',points=[],
                                              drift_batches=[])
                percent=int(100*index/len(selected))

                def publish(*,live=None,persist=True):
                    if persist:
                        save_checkpoint(path,record)
                    update(row,live)

                committed=False
                try:
                    if coil in held:
                        raise NoXSRMinimum('Excluded or fixed supply')
                    lo,hi=np.asarray(backend.limits('skews',[names[i]]),float).reshape(2)
                    bounds=(max(lo,-10.),min(hi,10.))
                    row['limits_A']=bounds
                    final=optimize_coil(row,supply,service,ict,step,bounds,publish,progress,percent,trouble)
                    service.check_cancel()
                    row.pop('active_command_A',None)
                    row.update(status='Kept start' if final==supply.base else 'Optimum set',final_A=final)
                    publish()
                    expected[i]=final
                    committed=True
                except TrimReadbackError as exc:
                    service.check_cancel()
                    supply.verify_sets(supply.base)
                    row.update(status='Skipped',final_A=supply.base,reason=str(exc))
                    publish()
                except NoXSRMinimum as exc:
                    if supply.dirty:
                        supply.restore()
                    row.pop('active_command_A',None)
                    row.update(status='Kept start',final_A=supply.base,reason=str(exc))
                    publish()
                finally:
                    if supply.dirty and not committed:
                        try:
                            supply.restore()
                        except Exception as exc:
                            row.pop('final_A',None)
                            row.update(status='Restore failed',reason=str(exc))
                            raise
                        row.pop('active_command_A',None)
                        row.update(status='Start restored',final_A=supply.base)
                        publish()
            record['status']='Complete'
        except BaseException as exc:
            record.update(status='Saved and ended' if isinstance(exc,SaveAndEnd) else 'Interrupted',error=str(exc))
            raise
        finally:
            record['finished']=now()
            save_checkpoint(path,record)
        progress(100,'Trim scan complete')
        return record
