"""One-coil-at-a-time XSR minimization using measured SD/SF trim currents."""
import numpy as np

from Knobs.DRCorrection.core import Cancelled
from .bump_fit import NoXSRMinimum, best_measured_command, next_xsr_point, size_fit
from .dr_ict import DRICT, DRICTTrip
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint
from .shift_package import now
from .skew_coil_scan import _ScanSupply, scan_lock, scan_supplies, validate_scan
from .skew_targets import COILS, SETPOINT_TOLERANCE_A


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
        while True:
            service.check_cancel()
            if service.pause_requested.is_set():
                pause()
            supply.verify_sets(supply.expected)
            try:
                ict.good()
                row.update(status=phase,active_command_A=command)
                publish()
                if command != supply.expected:
                    supply.move_to(command,service.cancel)
                reading = supply.settle(command,service.cancel)
                if supply.reference_read is None:
                    supply.reference_read = reading

                def sample(result):
                    ict.good(fresh=False)
                    progress(percent,f"{row['coil']} · {phase} · {command:.3f} A · XSR {result['count']}/10")
                    publish(live=(command,result),persist=False)

                xsr = supply.backend.sample_xsr(service.cancel,count=10,callback=sample)
                if (xsr['count']!=10 or not xsr.get('update_verified') or
                        not np.isfinite([xsr['mean'],xsr['sem']]).all() or xsr['mean']<=0 or xsr['sem']<0):
                    raise ValueError('Ten fresh positive XSR measurements required')
                supply.verify_sets(command)
                final_read = supply.settle(command,service.cancel)
            except Cancelled:
                raise
            except (ValueError,RuntimeError,OSError) as exc:
                restore()
                row.update(status='Paused',reason=str(exc))
                publish()
                kwargs = dict(recovery_check=ict.recovery_check(exc.minimum)) if isinstance(exc,DRICTTrip) else {}
                trouble(f"{row['coil']} at {command:.3f} A: {exc}",**kwargs)
                row.pop('reason',None)
                continue
            point = dict(phase=phase,command_A=command,read_A=final_read,amplitude_A=command-base,
                         requested_amplitude_A=command-base,xsr=xsr)
            row['points'].append(point)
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
                      selected=list(selected),baseline_set_A=dict(zip(COILS,expected)),status='Running',coils={})
        save_checkpoint(path,record)
        try:
            for index,coil in enumerate(selected):
                service.check_cancel()
                i=COILS.index(coil)
                supply=_ScanSupply(backend,sets,i,names[i],expected,step,tol,setpoints)
                row=record['coils'][coil]=dict(coil=coil,baseline_A=supply.base,status='Starting',points=[])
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
