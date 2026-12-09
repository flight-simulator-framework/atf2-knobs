"""Connect the procedure to the existing LinacOpt Group BO worker.

No worker/interface is constructed by default. The caller must inject the
existing OptimizationWorker factory and a qualified measured I/O interface.
Offline tests inject a fake worker. There is deliberately no live CLI.
"""
from math import isfinite
from pathlib import Path
from uuid import uuid4
from Knobs.injection_execution import ToolOutcome
from Knobs.injection_measurement import AcquisitionError

SOURCE_PVS=('RFGUN:PHASE_WRITE','SOLENOIDE:currentWrite','CM0L:phaseWrite')


class CheckedWrites:
    def __init__(self, interface, limits, context):
        self.interface=interface;self.limits=limits;self.context=context

    def __getattr__(self,name):return getattr(self.interface,name)

    def pv_put(self,pv,value):self.pv_put_many({pv:value})

    def pv_put_many(self,values):
        self.context.before_write()
        if not values or any(pv not in self.limits or not isfinite(v) or
            not self.limits[pv][0]<=v<=self.limits[pv][1] for pv,v in values.items()):
            raise ValueError('Unverified/out-of-range Group BO command')
        # Contract: this injected method confirms all actual readbacks and
        # settling, then establishes the barrier used by measure().
        self.interface.write_setpoints_and_wait(dict(values))

    def write_setpoints_and_wait(self,values):self.pv_put_many(values)


class LinacOptGroupTool:
    def __init__(self, *, worker_factory, interface, output_dir, limits, steps,
                 measure, observe, snapshot, restore, invalidate_response,
                 rf_score, random_seed=5611711):
        if not callable(getattr(interface,'write_setpoints_and_wait',None)):
            raise ValueError('Qualified readback/settling interface required; no pv_put fallback')
        self.worker_factory=worker_factory;self.interface=interface;self.output_dir=output_dir
        self.limits={k:tuple(v) for k,v in limits.items()};self.steps=dict(steps)
        for pv,(lo,hi) in self.limits.items():
            if not all(isfinite(v) for v in (lo,hi)) or lo>=hi:
                raise ValueError('Finite ordered actuator limits required')
            if pv not in self.steps or not isfinite(self.steps[pv]) or self.steps[pv]<=0:
                raise ValueError('Positive hardware step required')
        self.measure=measure;self.observe=observe;self.snapshot=snapshot;self.restore=restore
        self.invalidate_response=invalidate_response;self.rf_score=rf_score;self.random_seed=random_seed

    def __call__(self,action,context):
        kind=action['kind']
        if kind=='source_bo':
            if action.get('downstream')!='BTE':raise ValueError('Initial source tool requires BTE')
            pvs=SOURCE_PVS;group='GUN, Solenoid, L0'
        elif kind=='rf_bo':
            if action['group'] not in ('RF1-4','RF5-8'):raise ValueError('Unknown RF group')
            first=1 if action['group']=='RF1-4' else 5
            pvs=tuple(f'CM{i}L:phaseWrite' for i in range(first,first+4));group=action['group']
        else:raise ValueError('Not a Group BO request')
        half=action['half'];budget=action['budget']
        if not isfinite(half) or half<=0 or type(budget) is not int or budget<10:
            raise ValueError('Positive phase window and >=10 evaluations required')
        context.checkpoint();parameters=[];used_limits={}
        for pv in pvs:
            if pv not in self.limits:raise ValueError('No verified range for '+pv)
            value=self.interface.read_current(pv,quantize_phase=False)
            lo,hi=self.limits[pv]
            if not isfinite(value) or not lo<=value<=hi:raise ValueError('Invalid initial readback for '+pv)
            if pv!='SOLENOIDE:currentWrite':lo,hi=max(lo,value-half),min(hi,value+half)
            used_limits[pv]=(lo,hi)
            parameters.append((pv,pv,self.steps[pv],half,lo,hi))
        before=self.snapshot()
        proxy=CheckedWrites(self.interface,used_limits,context)
        config=dict(mode='GROUP_BO',gun_orbit_compensation=False,downstream_ict='BTE',
            settle_sec=0.,post_put_wait_sec=0.,reuse_initial_eval=False,
            score_w_ttot=1.,score_w_downstream=1.,gbo_min_init=9,gbo_max_evals=budget,
            gbo_candidate_pool=512,gbo_random_seed=self.random_seed,
            bo_hyperparameter_mode='learned_fixed',bo_ei_tol=0.,
            gbo_uncertainty_rel_tol=0.,gbo_uncertainty_abs_tol=0.)
        # settle_sec=0 prevents double waiting: the mandatory proxy interface
        # already completes readback AND physical settling for each vector.
        # LinacOpt's inner folder has second resolution. Keep each invocation
        # distinct even when offline calls or early failures finish rapidly.
        output=Path(self.output_dir)/f'{kind}-{uuid4().hex}'
        worker=self.worker_factory(config,output,interface=proxy)
        def objective():
            context.checkpoint()
            batch=self.measure(action,context)
            if not batch.records:raise AcquisitionError('Empty objective batch')
            if kind=='source_bo':
                if batch.charge_unit!='electrons':raise AcquisitionError('Calibrated electron units required')
                if any(not r.valid or not isfinite(r.values['L0']) or r.values['L0']<=0
                    or not isfinite(r.values['BTE']) or r.values['BTE']<0 for r in batch.records):
                    raise AcquisitionError('Invalid source charge measurement')
                l0=batch.mean('L0');bte=batch.mean('BTE')
                ict={k:batch.mean(k)/1e10 for k in ('L0','BTE')}
                ict['Ttot']=bte/l0;value=bte/1e10;score=ict['Ttot']+value
            else:
                score=float(self.rf_score(batch));value=score;ict={}
            if not isfinite(score):raise AcquisitionError('Nonfinite Group BO objective')
            # Existing LinacOpt evaluation contract. Bypass its legacy polling,
            # ratio clipping/rejection and invalid-measurement zero substitution.
            return ict,0.,value,group,float(score),True,''
        worker._measure_objective=objective
        try:
            if kind=='source_bo':self.invalidate_response()
            worker._group_bo_simultaneous(group,parameters)
            context.checkpoint()
            return ToolOutcome(self.observe())
        except BaseException:
            # The injected restorer owns verified bounds/settling and must
            # remove temporary changes even after cancellation.
            self.restore(before)
            raise
