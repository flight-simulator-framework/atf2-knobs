"""Explainable procedure adapter with explicit tool ownership.

The runner constructs no machine connection. Tool bindings are mandatory and
own existing LinacOpt/SysID/correction calls, readback, settling and cleanup.
The included tests use offline fakes. A production hardware binding is NOT
provided here; unqualified capture diagnostics cannot confirm success.
"""
from dataclasses import asdict, dataclass
from math import isfinite
import time
from Knobs.injection_measurement import capture_confirmation


@dataclass(frozen=True)
class ToolOutcome:
    state: object
    verification: tuple = ()


class ToolContext:
    def __init__(self, *, max_attempts, max_seconds, reserve_attempts=20,
                 cancelled=lambda: False, event=lambda **kw: None, clock=time.monotonic):
        if type(max_attempts) is not int or max_attempts<=reserve_attempts or reserve_attempts<0:
            raise ValueError('Attempt budget must include final verification reserve')
        if not isfinite(max_seconds) or max_seconds<=0:raise ValueError('Finite duration required')
        self.max_attempts=max_attempts;self.reserve=reserve_attempts;self.attempts=0
        self.clock=clock;self.deadline=clock()+max_seconds;self.cancelled=cancelled
        self.event=event;self.finalizing=False

    def checkpoint(self):
        if self.cancelled():raise InterruptedError('Procedure cancelled')
        if self.clock()>=self.deadline:raise TimeoutError('Procedure time budget exhausted')

    def before_write(self):
        self.checkpoint()
        if self.attempts>=self.max_attempts-self.reserve:raise TimeoutError('No acquisition budget for a new setting')

    def measurement_event(self, **details):
        self.checkpoint()
        if details['kind']=='read_attempt':
            limit=self.max_attempts if self.finalizing else self.max_attempts-self.reserve
            if self.attempts>=limit:raise TimeoutError('Read-attempt budget exhausted')
            self.attempts+=1
        self.event(**details)


class ProcedureAdapter:
    """Implements the frozen controller.run adapter contract.

    Bindings: source_bo, rf_bo, orbit_fresh, orbit_reuse, verify. Every binding
    takes (action, context) and returns ToolOutcome with newly observed State.
    It must call context.before_write and account reads via measurement_event.
    finalize(reason, context) must undo its temporary probes, retain/report the
    actual settings and return a serializable report. Restoration itself must
    remain possible after cancellation; it is NOT gated by checkpoint().
    """
    def __init__(self, *, initial_state, initial_l0, tools, finalize, context, event,
                 min_verify_samples=10):
        required={'source_bo','rf_bo','orbit_fresh','orbit_reuse','verify'}
        if set(tools)!=required or not all(callable(v) for v in tools.values()):
            raise ValueError('Explicit bindings for all five existing tools required')
        if not isfinite(initial_l0) or initial_l0<=0:raise ValueError('Positive calibrated initial L0 required')
        if type(min_verify_samples) is not int or min_verify_samples<1:raise ValueError('Positive verification count required')
        self._state=initial_state;self.initial_l0=initial_l0;self.tools=tools
        self.finalizer=finalize;self.context=context;self.event=event
        self.min_verify_samples=min_verify_samples;self._confirmed=False;self.steps=0
        self._finished=False

    def state(self):return self._state

    def available(self, action):
        self.context.checkpoint()
        return (action['kind'] in self.tools and self.context.attempts<self.context.max_attempts-self.context.reserve
                and (action['kind']!='orbit_reuse' or self._state.compatible))

    def execute(self, action, explanation):
        if self._finished:raise RuntimeError('Procedure already finished')
        if not self.available(action):raise RuntimeError('Unavailable tool')
        self._confirmed=False
        self.event(kind='decision',step=self.steps+1,action=dict(action),explanation=explanation)
        result=self.tools[action['kind']](dict(action),self.context)
        if not isinstance(result,ToolOutcome):raise TypeError('Tool must return ToolOutcome')
        self._state=result.state;self.steps+=1
        if result.verification:
            if action['kind']!='verify':raise ValueError('Only verify may confirm capture')
            self._confirmed=capture_confirmation(result.verification,initial_l0=self.initial_l0,
                                                 min_samples=self.min_verify_samples)
        self.event(kind='tool_finished',step=self.steps,state=asdict(self._state),confirmed=self._confirmed,
                   attempted_reads=self.context.attempts)

    def confirmed(self):return self._confirmed

    def finish(self, reason):
        if self._finished:raise RuntimeError('Finalizer already invoked')
        self._finished=True;self.context.finalizing=True
        report=self.finalizer(reason,self.context)
        if not isinstance(report,dict):raise TypeError('Finalizer must report actual final state')
        # A restoration can change the held settings: finalizer must explicitly
        # say whether the verified setting was retained, or supply new evidence.
        success=self._confirmed and report.get('verified_setting_retained') is True
        if report.get('verification'):
            success=capture_confirmation(report['verification'],initial_l0=self.initial_l0,
                                         min_samples=self.min_verify_samples)
            report=dict(report,verification=[asdict(batch) for batch in report['verification']])
        self.event(kind='finished',reason=reason,success=success,attempted_reads=self.context.attempts)
        return dict(reason=reason,success=success,steps=self.steps,attempted_reads=self.context.attempts,
                    final=report)


def run_procedure(procedure, adapter, *, max_steps=60):
    """Run injected frozen decision generator; finalize on normal/error paths."""
    if type(max_steps) is not int or max_steps<1:raise ValueError('Positive step limit required')
    try:
        for index,decision in enumerate(procedure(adapter.state)):
            if index>=max_steps:return adapter.finish('step_limit')
            if not adapter.available(decision.action):return adapter.finish('budget_or_unavailable')
            adapter.execute(decision.action,asdict(decision))
            if adapter.confirmed():return adapter.finish('verified_success')
        return adapter.finish('recipe_end')
    except BaseException:
        if not adapter._finished:adapter.finish('interrupted_or_error')
        raise
