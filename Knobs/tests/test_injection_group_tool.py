import tempfile
import unittest
from Knobs.injection_group_tool import LinacOptGroupTool,SOURCE_PVS
from Knobs.injection_execution import ToolContext
from Knobs.injection_measurement import Batch,Record


class Interface:
    def __init__(self):self.values=dict(zip(SOURCE_PVS,[120.,100.,-110.]));self.writes=[]
    def read_current(self,pv,quantize_phase=False):return self.values[pv]
    def write_setpoints_and_wait(self,values):self.writes.append(values);self.values.update(values)


class GroupToolTests(unittest.TestCase):
    def make(self,factory,measure=None):
        self.interface=Interface();self.restored=[];self.invalidated=[]
        def measured(action,context):
            context.measurement_event(kind='read_attempt')
            return Batch((Record(dict(L0=1e10,BTE=1.1e10),dict(L0=1,BTE=1),'s'),),1,0,'s',
                         dict(L0=0,BTE=0),charge_unit='electrons')
        return LinacOptGroupTool(worker_factory=factory,interface=self.interface,output_dir='unused',
            limits=dict(zip(SOURCE_PVS,[(110,130),(95,105),(-120,-100)])),
            steps=dict(zip(SOURCE_PVS,[.1,.5,.1])),measure=measure or measured,observe=lambda:'state',
            snapshot=lambda:dict(self.interface.values),restore=lambda s:self.restored.append(s),
            invalidate_response=lambda:self.invalidated.append(True),rf_score=lambda b:0.)

    def test_source_domain_units_and_legacy_measurement_bypass(self):
        captured={}
        class Worker:
            def __init__(self,config,out,interface):captured.update(config=config,interface=interface)
            def _group_bo_simultaneous(self,group,parameters):
                captured['parameters']=parameters
                captured['interface'].pv_put_many(dict(zip(SOURCE_PVS,[121.,101.,-111.])))
                captured['objective']=self._measure_objective()
        tool=self.make(Worker)
        result=tool(dict(kind='source_bo',downstream='BTE',half=5.,budget=24),
                    ToolContext(max_attempts=100,max_seconds=10))
        self.assertEqual(result.state,'state')
        self.assertEqual([p[4:] for p in captured['parameters']],[(115.,125.),(95,105),(-115.,-105.)])
        self.assertAlmostEqual(captured['objective'][4],2.2)  # ratio >1 retained, not clipped
        self.assertEqual(captured['config']['gbo_max_evals'],24)
        self.assertEqual(len(self.interface.writes),1)
        self.assertEqual(self.invalidated,[True])

    def test_outside_range_is_rejected_before_any_write_and_restored(self):
        class Worker:
            def __init__(self,config,out,interface):self.interface=interface
            def _group_bo_simultaneous(self,group,parameters):
                self.interface.pv_put_many({SOURCE_PVS[0]:121.,SOURCE_PVS[1]:500.})
        tool=self.make(Worker)
        with self.assertRaises(ValueError):tool(dict(kind='source_bo',downstream='BTE',half=5.,budget=24),
                                               ToolContext(max_attempts=100,max_seconds=10))
        self.assertEqual(self.interface.writes,[])
        self.assertEqual(len(self.restored),1)

    def test_missing_verified_interface_is_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            LinacOptGroupTool(worker_factory=None,interface=object(),output_dir='unused',limits={},steps={},
                measure=None,observe=None,snapshot=None,restore=None,invalidate_response=None,rf_score=None)

if __name__=='__main__':unittest.main()
