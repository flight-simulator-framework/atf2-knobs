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


def run_batch(backend,cancel,path,progress=lambda *_:None):
    path=Path(path)
    prepare_destination(path)
    transport=json.loads(REFERENCE.read_text())
    data=dict(schema='dr-qmod-xsr-1',status='preflight',source=backend.label,
              ict_pv=ICT,charge_fraction=.90,presets_A=PRESETS,transport=transport,
              sessions=[],attempts=[],restorations=[])
    def save():save_checkpoint(path,data)
    def check():
        if cancel.is_set():raise Cancelled('QM β 測定をキャンセルしました。')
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
            raise ValueError(f'{name} 開始設定 {setting:g} A と実電流 {actual:g} A が一致しません。')
        return setting

    try:
        backend.validate_tune_measurement()
        origins={};ranges={}
        for name,(low,high) in PRESETS.items():
            check();origin=guarded(name);lo,hi=quad_limits(backend,name)
            if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('Invalid limits: '+name)
            low,high=max(lo,low),min(hi,high)
            if high<=low:raise ValueError('電源範囲とプリセットの重なりがありません '+name)
            backend.validate_quadrupole_targets(name,[origin,low,high])
            origins[name]=origin;ranges[name]=[low,high]
        data.update(origin_A=origins,limited_ranges_A=ranges)
        baseline=[ict() for _ in range(3)]
        start=float(np.median([r['value'] for r in baseline]))
        if start<=0:raise ValueError('正の開始ICTが得られません。')
        threshold=.9*start
        data.update(status='measuring',baseline_ict=baseline,reference_ict=start,minimum_ict=threshold)
        save()
        def recovered():
            for _ in range(3):
                if ict()['value']>=threshold:return
            raise RuntimeError('開始電流でICTが開始時の90%まで回復しません。')
        for index,name in enumerate(PRESETS):
            check();origin=origins[name];low,high=ranges[name]
            if guarded(name)!=origin:raise RuntimeError('開始後に設定が変わりました '+name)
            recovered()
            @restoration
            def restore():
                backend.restore_quadrupole_current(name,origin)
                if abs(guarded(name)-origin)>1.e-6:raise RuntimeError('開始設定への復帰未確認 '+name)
            dirty=False
            try:
                for attempt in range(1,10):
                    check()
                    grid=np.linspace(low,high,5)
                    if np.min(np.diff(grid))<=2*backend.quadrupole_tolerance(name,origin):
                        raise ValueError(name+' 読戻し精度で区別できる5点の範囲がありません。')
                    rows=[];failed=None
                    entry=dict(name=name,range_A=[low,high],points=[])
                    data['attempts'].append(entry)
                    for j,value in enumerate(sorted(grid,key=lambda v:abs(v-origin))):
                        check()
                        progress(index*20+j*4,f'{name} ({index+1}/5)　{j+1}/5点　{value:+.3f} A　範囲 {low:.3f} ～ {high:.3f} A')
                        dirty=True
                        backend.set_quadrupole_current(name,float(value))
                        point=dict(target_A=float(value),before_ict=ict());entry['points'].append(point)
                        if point['before_ict']['value']<threshold:
                            failed=value;break
                        reading=backend.measure_tunes(cancel=cancel)
                        point['after_ict']=ict()
                        if point['after_ict']['value']<threshold:
                            failed=value;break
                        actual=backend.quadrupole_current(name)
                        if not np.isfinite(actual) or abs(actual-value)>backend.quadrupole_tolerance(name,value):
                            raise ValueError(name+' チューン取得中に電流が変わりました。')
                        field=backend.quadrupole_field_check(name,actual)
                        if field is not None and not field['within_tolerance']:raise ValueError(name+' 磁場校正が一致しません。')
                        rows.append(dict(used=True,current_A=actual,k1l=backend.quadrupole_k1l(name,actual),
                                         tunes=reading['tunes'],measurement=reading,field_check=field,**point))
                    if failed is None:break
                    entry['rejected_A']=float(failed)
                    progress(index*20,f'{name}　ICT 90%未満。開始電流に戻して範囲を縮小')
                    restore();dirty=False;save();recovered()
                    if failed>origin:high=min(high,(failed+origin)/2)
                    elif failed<origin:low=max(low,(failed+origin)/2)
                    else:low,high=(low+origin)/2,(high+origin)/2
                else:raise ValueError(name+' ICT条件を満たす5点を確定できません。')
            finally:
                if dirty:
                    restore()
                    data['restorations'].append(dict(name=name,setting_A=origin))
            rows.sort(key=lambda r:r['current_A'])
            fit=fit_qmod([r['k1l'] for r in rows],[r['tunes'] for r in rows])
            data['sessions'].append(dict(schema='dr-qmod-1',name=name,source=backend.label,origin_A=origin,
                                         restored=True,range_A=[low,high],rows=rows,fit=fit))
            save()
        check();progress(99,'5台復帰完了。XSR位置のβをフィット')
        data['sr_beta']={axis:fit_sr_beta(list(PRESETS),[r['fit']['beta_m'][i] for r in data['sessions']],
                                           transport['planes'][axis]) for i,axis in enumerate(('x','y'))}
        if any(len(fit['names'])!=5 for fit in data['sr_beta'].values()):raise ValueError('XSR fit requires five valid quadrupole betas')
        data['status']='complete';save()
        return data
    except Exception as exc:
        data.update(status='interrupted',error=str(exc));save()
        raise
