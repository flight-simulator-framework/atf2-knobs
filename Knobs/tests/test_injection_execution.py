import dataclasses
import json
import unittest
from Knobs.injection_measurement import Record, Batch, collect, capture_confirmation, AcquisitionError
from Knobs.injection_execution import ToolContext, ToolOutcome, ProcedureAdapter, run_procedure


def record(stamp, down=1., settings='s', pulse_ids=None):
    return Record(dict(L0=1.,BTE=down,DR=down),dict.fromkeys(('L0','BTE','DR'),stamp),settings,pulse_ids=pulse_ids)


def batch(start, down=1.):
    return Batch(tuple(record(i,down) for i in range(start+1,start+11)),10,0,'s',
                 dict.fromkeys(('L0','BTE','DR'),start),300,True,'electrons')


class MeasurementTests(unittest.TestCase):
    def collect(self, records, **kw):
        stream=iter(records)
        return collect(lambda: next(stream),barrier=dict.fromkeys(('L0','BTE','DR'),0),
                       settings_id='s',clock=lambda:0.,idle=lambda:None,
                       positive=('L0',),nonnegative=('BTE','DR'),**kw)

    def test_duplicate_and_zero_loss(self):
        b=self.collect([record(0),record(1,0.),record(1,0.),record(2,1.)],count=2)
        self.assertEqual(b.attempted_reads,4)
        self.assertEqual(b.mean('DR'),.5)
        self.assertFalse(b.pulse_matched)

    def test_invalid_and_misaligned_pulse(self):
        bad=dataclasses.replace(record(1),valid=False)
        b=self.collect([bad,record(2,pulse_ids=dict(L0=2,BTE=3,DR=3)),
                        record(3,pulse_ids=dict.fromkeys(('L0','BTE','DR'),4))],count=1)
        self.assertEqual(b.rejected_records,2)
        self.assertTrue(b.pulse_matched)

    def test_changed_settings(self):
        with self.assertRaises(AcquisitionError):self.collect([record(1,settings='new')],count=1)

    def test_nonconsecutive_duplicate_pulse(self):
        samples=[record(i,pulse_ids=dict.fromkeys(('L0','BTE','DR'),p))
                 for i,p in enumerate((1,2,1,3),1)]
        b=self.collect(samples,count=3)
        self.assertEqual(b.attempted_reads,4)
        self.assertEqual(b.rejected_records,1)

    def test_bounded_retries(self):
        with self.assertRaises(TimeoutError):self.collect([record(0)]*3,count=1,max_attempts=3)

    def test_cancellation(self):
        with self.assertRaises(InterruptedError):self.collect([],count=1,cancelled=lambda:True)

    def test_capture_calibration_freshness_and_fixed_denominator(self):
        good=(batch(0),batch(10))
        self.assertTrue(capture_confirmation(good,initial_l0=1.))
        self.assertFalse(capture_confirmation((good[0],good[0]),initial_l0=1.))
        self.assertFalse(capture_confirmation(good,initial_l0=2.))
        self.assertFalse(capture_confirmation((good[0],dataclasses.replace(good[1],capture_calibrated=False)),initial_l0=1.))
        self.assertFalse(capture_confirmation((good[0],dataclasses.replace(good[1],turn=1)),initial_l0=1.))
        self.assertFalse(capture_confirmation((good[0],dataclasses.replace(good[1],settings_id='changed')),initial_l0=1.))

    def test_repeated_pulse_ids_are_not_independent_confirmation(self):
        batches=[]
        for start in (0,10):
            b=batch(start)
            samples=tuple(dataclasses.replace(r,pulse_ids=dict.fromkeys(('L0','BTE','DR'),i))
                          for i,r in enumerate(b.records))
            batches.append(dataclasses.replace(b,records=samples))
        self.assertFalse(capture_confirmation(batches,initial_l0=1.))

    def test_unqualified_barrier_does_not_confirm_capture(self):
        bad=dataclasses.replace(batch(0),barrier=dict.fromkeys(('L0','BTE','DR'),float('nan')))
        self.assertFalse(capture_confirmation((bad,batch(10)),initial_l0=1.))


@dataclasses.dataclass
class FakeState:
    compatible: bool=True

@dataclasses.dataclass
class FakeDecision:
    action: dict


class RunnerTests(unittest.TestCase):
    def adapter(self, tool=None, finalize=None):
        events=[]
        context=ToolContext(max_attempts=40,max_seconds=100,reserve_attempts=20,
                            event=lambda **k:events.append(k))
        if tool is None:tool=lambda a,c:ToolOutcome(FakeState(),(batch(0),batch(10)) if a['kind']=='verify' else ())
        tools=dict.fromkeys(('source_bo','rf_bo','orbit_fresh','orbit_reuse','verify'),tool)
        if finalize is None:finalize=lambda reason,c:dict(verified_setting_retained=True)
        return ProcedureAdapter(initial_state=FakeState(),initial_l0=1.,tools=tools,finalize=finalize,
                                context=context,event=lambda **k:events.append(k)),events

    def test_success_stops_and_logs_reason(self):
        adapter,events=self.adapter()
        def procedure(observe):
            yield FakeDecision(dict(kind='source_bo'))
            yield FakeDecision(dict(kind='verify',turns=300))
            raise AssertionError('must stop at verification')
        result=run_procedure(procedure,adapter)
        self.assertTrue(result['success']);self.assertEqual(result['steps'],2)
        self.assertEqual(events[0]['kind'],'decision')

    def test_error_finalizes_once(self):
        finalized=[]
        def fail(a,c):raise RuntimeError('readback failed')
        adapter,_=self.adapter(fail,lambda reason,c:finalized.append(reason) or {})
        with self.assertRaisesRegex(RuntimeError,'readback failed'):
            run_procedure(lambda s:iter([FakeDecision(dict(kind='source_bo'))]),adapter)
        self.assertEqual(finalized,['interrupted_or_error'])

    def test_changed_final_settings_not_success(self):
        adapter,_=self.adapter(finalize=lambda r,c:dict(verified_setting_retained=False))
        result=run_procedure(lambda s:iter([FakeDecision(dict(kind='verify'))]),adapter)
        self.assertFalse(result['success'])

    def test_final_verification_can_be_saved_as_json(self):
        adapter,_=self.adapter(finalize=lambda r,c:dict(verification=(batch(20),batch(30))))
        result=run_procedure(lambda s:iter([]),adapter)
        self.assertTrue(result['success'])
        saved=json.loads(json.dumps(result,allow_nan=False))
        self.assertEqual(len(saved['final']['verification'][0]['records']),10)

    def test_budget_reserve_and_cancel(self):
        c=ToolContext(max_attempts=3,max_seconds=10,reserve_attempts=2)
        c.measurement_event(kind='read_attempt')
        with self.assertRaises(TimeoutError):c.before_write()
        with self.assertRaises(TimeoutError):c.measurement_event(kind='read_attempt')
        c.finalizing=True
        c.measurement_event(kind='read_attempt');c.measurement_event(kind='read_attempt')
        with self.assertRaises(TimeoutError):c.measurement_event(kind='read_attempt')

if __name__=='__main__':unittest.main()
