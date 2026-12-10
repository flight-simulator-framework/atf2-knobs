import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from Knobs.DRTuning import sad_beta


# Accepted QM measurements from 2026-12-10 13:57. The archived op-base
# sr_betafit.sad was independently run on the corresponding SR_BETA.DAT.
SESSIONS = [
    {'name': name, 'fit': {'beta_m': [x, y]}}
    for name, x, y in (
        ('QM3R.2', 1.742891225650264, 2.6724334750862657),
        ('QM4R.2', 5.822209463311453, 0.5769765682221031),
        ('QM5R.2', 12.060991457480005, 1.5450018169465525),
        ('QM6R.2', 7.704433571042469, 11.55665274041212),
    )
]
ARCHIVE = sad_beta.DATA / 'ringoptics' / 'SR_Betafit'


class SadBetaTests(unittest.TestCase):
    def test_input_rounding_matches_op_base(self):
        values = sad_beta.qm_inputs(SESSIONS)
        self.assertEqual(values['QM3R.2'], [1.742891, 2.672433])
        self.assertEqual(values['QM4R.2'], [5.822209, .576977])

    def test_rejects_invalid_or_duplicate_measurements(self):
        for sessions in (SESSIONS[:2], SESSIONS + SESSIONS[:1],
                         [*SESSIONS, {'name': 'QM7R.2', 'fit': {'beta_m': [1, float('nan')]}}]):
            with self.subTest(sessions=sessions), self.assertRaises(ValueError):
                sad_beta.qm_inputs(sessions)

    @patch.dict(os.environ, DRTUNING_SAD_OPTICS=str(ARCHIVE))
    def test_rejects_partial_readback_and_unstable_transport(self):
        for output, reason in (('DRTUNING_GO_BEGIN\nDRTUNING_SR 1 2\n', 'all requested'),
                               ('DRTUNING_GO_BEGIN\nHorizontal Unstable.', 'SAD fit failed')):
            with self.subTest(output=output), patch.object(
                    subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output)):
                with self.assertRaisesRegex(ValueError, reason):
                    sad_beta.run_sad_fit(SESSIONS, 'sad1.exe')

    @unittest.skipUnless(sad_beta.sad_executable(), 'SAD executable unavailable')
    @patch.dict(os.environ, DRTUNING_SAD_OPTICS=str(ARCHIVE))
    def test_native_sad_reproduces_op_base(self):
        results = sad_beta.run_sad_fit(SESSIONS, sad_beta.sad_executable())
        vertical = results['y']
        self.assertEqual(vertical['method'], sad_beta.METHOD)
        self.assertEqual(Path(vertical['source']), ARCHIVE)
        sr, sr2 = vertical['monitors']
        self.assertEqual((sr['name'], sr2['name']), ('SR', 'SR2'))
        self.assertAlmostEqual(sr['beta_m'], 2.320087128784161, places=7)
        self.assertAlmostEqual(sr2['beta_m'], 2.49017992831349, places=7)
        self.assertAlmostEqual(results['x']['monitors'][0]['beta_m'], .5013104205086859, places=7)
        profile=vertical['profile']
        self.assertEqual(len(profile['qm_s_m']),len(SESSIONS))
        self.assertAlmostEqual(profile['sr_s_m'],89.47992945186536,places=7)
        self.assertAlmostEqual(profile['sr_alpha'],-.9138313247169005,places=7)
        self.assertAlmostEqual(profile['sr_bmag'],1.0562029602529723,places=7)
        for s,fit in zip(profile['qm_s_m'],vertical['fitted_beta_m']):
            i=min(range(len(profile['s_m'])),key=lambda j:abs(profile['s_m'][j]-s))
            self.assertAlmostEqual(profile['s_m'][i],s)
            self.assertAlmostEqual(profile['beta_m'][i],fit)
