"""Sequential ICT-qualified Q modulation measurements at the five XSR trims."""
from pathlib import Path
import json
import numpy as np
from Knobs.DRCorrection.core import Cancelled
from .dispersion import quad_limits
from .fresh import updates
from .hardware import quadrupole_supply
from .power_pause import restoration
from .optics import fit_qmod
from .qm_checkpoint import prepare_destination, save_checkpoint
from .qmod_reference import PRESETS, REFERENCE
from .sr_beta import fit_sr_beta

ICT = 'BIM:DR:nparticles'


def run_batch(backend,cancel,path,progress=lambda *_:None,*,on_tune=None):
    path=Path(path)
    prepare_destination(path)
    transport=json.loads(REFERENCE.read_text())
    data=dict(schema='dr-qmod-xsr-1',status='preflight',source=backend.label,
              ict_pv=ICT,charge_fraction=.90,presets_A=PRESETS,transport=transport,
              sessions=[],attempts=[],restorations=[])
    def save():save_checkpoint(path,data)
    def check():
        if cancel.is_set():raise Cancelled('QM beta measurement cancelled.')
    def ict():
        r=next(updates(backend.metadata,[ICT],1,cancel,timeout_s=backend.profile.get('update_timeout_s',15.)))[ICT]
        value=float(r['value'])
        if not np.isfinite(value) or value<0:raise ValueError('Invalid DR ICT')
        return dict(value=value,timestamp=float(r['timestamp']))
    def guarded(name):
        p=quadrupole_supply(backend,name)
        setting=float(backend.get(p['set']))
        actual=float(backend.quadrupole_current(name))
        if not np.isfinite([setting,actual]).all() or abs(actual-setting)>backend.quadrupole_tolerance(name,setting):
            raise ValueError(f'{name} starting setpoint {setting:g} A differs from readback {actual:g} A.')
        return setting

    try:
        backend.validate_tune_measurement()
        origins={};ranges={}
        for name,(low,high) in PRESETS.items():
            check();origin=guarded(name);lo,hi=quad_limits(backend,name)
            if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('Invalid limits: '+name)
            low,high=max(lo,low),min(hi,high)
            if high<=low:raise ValueError('Supply limits do not overlap the preset for '+name)
            backend.validate_quadrupole_targets(name,[origin,low,high])
            origins[name]=origin;ranges[name]=[low,high]
        data.update(origin_A=origins,limited_ranges_A=ranges)
        baseline=[ict() for _ in range(3)]
        start=float(np.median([r['value'] for r in baseline]))
        if start<=0:raise ValueError('Starting ICT must be positive.')
        threshold=.9*start
        data.update(status='measuring',baseline_ict=baseline,reference_ict=start,minimum_ict=threshold)
        save()
        def recovered():
            for _ in range(3):
                if ict()['value']>=threshold:return
            raise RuntimeError('ICT did not recover to 90% at the starting current.')
        for index,name in enumerate(PRESETS):
            check();origin=origins[name];low,high=ranges[name]
            if guarded(name)!=origin:raise RuntimeError('Setpoint changed after start: '+name)
            recovered()
            @restoration
            def restore():
                backend.restore_quadrupole_current(name,origin)
                if abs(guarded(name)-origin)>1.e-6:raise RuntimeError('Could not verify restoration to the starting current: '+name)
            dirty=False
            try:
                for attempt in range(1,10):
                    check()
                    grid=np.linspace(low,high,5)
                    if np.min(np.diff(grid))<=2*backend.quadrupole_tolerance(name,origin):
                        raise ValueError(name+' has insufficient range for five distinguishable readbacks.')
                    rows=[];failed=None
                    entry=dict(name=name,range_A=[low,high],points=[])
                    data['attempts'].append(entry)
                    for j,value in enumerate(sorted(grid,key=lambda v:abs(v-origin))):
                        check()
                        progress(index*20+j*4,f'{name} ({index+1}/5) {j+1}/5 points, {value:+.3f} A, range {low:.3f} – {high:.3f} A')
                        dirty=True
                        backend.set_quadrupole_current(name,float(value))
                        point=dict(target_A=float(value),before_ict=ict());entry['points'].append(point)
                        if point['before_ict']['value']<threshold:
                            failed=value;break
                        reading=backend.measure_tunes(cancel=cancel)
                        if on_tune:on_tune(name,float(value),reading['tunes'])
                        point['after_ict']=ict()
                        if point['after_ict']['value']<threshold:
                            failed=value;break
                        actual=backend.quadrupole_current(name)
                        if not np.isfinite(actual) or abs(actual-value)>backend.quadrupole_tolerance(name,value):
                            raise ValueError(name+' current changed during tune acquisition.')
                        field=backend.quadrupole_field_check(name,actual)
                        if field is not None and not field['within_tolerance']:raise ValueError(name+' field calibration differs.')
                        rows.append(dict(used=True,current_A=actual,k1l=backend.quadrupole_k1l(name,actual),
                                         tunes=reading['tunes'],measurement=reading,field_check=field,**point))
                    if failed is None:break
                    entry['rejected_A']=float(failed)
                    progress(index*20,f'{name}: ICT below 90%. Restoring the starting current and narrowing the range.')
                    restore();dirty=False;save();recovered()
                    if failed>origin:high=min(high,(failed+origin)/2)
                    elif failed<origin:low=max(low,(failed+origin)/2)
                    else:low,high=(low+origin)/2,(high+origin)/2
                else:raise ValueError(name+' has no five-point range meeting the ICT threshold.')
            finally:
                if dirty:
                    restore()
                    data['restorations'].append(dict(name=name,setting_A=origin))
            rows.sort(key=lambda r:r['current_A'])
            fit=fit_qmod([r['k1l'] for r in rows],[r['tunes'] for r in rows])
            data['sessions'].append(dict(schema='dr-qmod-1',name=name,source=backend.label,origin_A=origin,
                                         restored=True,range_A=[low,high],rows=rows,fit=fit))
            save()
        check()
        for name,origin in origins.items():
            if abs(guarded(name)-origin)>1.e-6:raise RuntimeError('Final setting differs from the starting value: '+name)
        progress(99,'All five QMs restored. Fitting beta at XSR.')
        data['sr_beta']={axis:fit_sr_beta(list(PRESETS),[r['fit']['beta_m'][i] for r in data['sessions']],
                                           transport['planes'][axis]) for i,axis in enumerate(('x','y'))}
        if any(len(fit['names'])!=5 for fit in data['sr_beta'].values()):raise ValueError('XSR fit requires five valid quadrupole betas')
        data['status']='complete';save()
        return data
    except Exception as exc:
        data.update(status='interrupted',error=str(exc));save()
        raise
