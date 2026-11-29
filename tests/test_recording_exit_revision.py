import tempfile
import unittest
from pathlib import Path

from scripts.experiments.gp_event_20261130.revise_recording_exit import revise
import test_event_only_monitor


class RecordingRecoveryTest(unittest.TestCase):
    def test_revision_preserves_entry_and_model_context(self):
        original = dict(entry_score=.612, exit_score=.278, model_hash='pinned')
        changed = revise(original)
        self.assertEqual(original['exit_score'], .278)
        self.assertEqual(changed['entry_score'], .612)
        self.assertEqual(changed['model_hash'], 'pinned')
        self.assertAlmostEqual(changed['exit_score'], .5508)

    def test_recovery_stops_after_low_observations_and_post_context(self):
        fixture = test_event_only_monitor.EventOnlyMonitorTest()
        with tempfile.TemporaryDirectory() as tmp:
            core = fixture.make(Path(tmp) / 'session', continuous=True)
            core.failure_gate.threshold = .612
            core.exit_score = revise(dict(entry_score=.612, exit_score=.278))['exit_score']
            for second in range(40):
                fixture.frame(core, second, score=.75)
                core.tick(second + .2)
                if second >= 1:
                    self.assertTrue(core.status()['recording'])
            for second in range(40, 43):
                fixture.frame(core, second, score=.324)
            self.assertFalse(core.status()['predicted_failure_episode_active'])
            core.tick(54)
            self.assertFalse(core.status()['recording'])
            self.assertEqual(core.status()['failure_review_requests'], 1)
            core.close()
