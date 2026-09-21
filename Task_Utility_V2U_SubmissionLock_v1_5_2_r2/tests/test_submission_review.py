import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from review_submission_results import BASELINES, ci_gates, predictor_gate, review


class SubmissionReviewTests(unittest.TestCase):
    def test_missing_oof_is_pending_even_when_validation_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'T2_submission_predictor').mkdir()
            pd.DataFrame([{'spearman': .31, 'auroc_beneficial': .60}]).to_csv(
                root / 'T2_submission_predictor/T2_validation_metrics.csv', index=False)
            result = review(root)
            self.assertEqual(result['gates']['validation_predictor'], 'FAIL')
            self.assertEqual(result['pdf_OOF_gate_status'], 'PENDING')
            self.assertFalse(result['pipeline_complete'])

    def test_ci_requires_four_unique_baselines_and_locked_statistics(self):
        rows = [dict(baseline=b, method='temporal_tu', metric='AMOTA', ci_low=.01,
                     ci_high=.2, mean_difference=.1, n_sequences=25,
                     bootstrap_samples=2000, confidence=.95, rate_bps_target=140.)
                for b in BASELINES]
        self.assertTrue(all(v == 'PASS' for v in ci_gates(pd.DataFrame(rows), 'AMOTA').values()))
        duplicate = ci_gates(pd.DataFrame(rows + [rows[0]]), 'AMOTA')
        self.assertEqual(duplicate['uncertainty'], 'INVALID')
        rows[0]['ci_low'] = 0.
        rows[1]['rate_bps_target'] = 300.
        rows[2]['bootstrap_samples'] = 10
        rows[3]['ci_high'] = float('nan')
        self.assertEqual(list(ci_gates(pd.DataFrame(rows), 'AMOTA').values()),
                         ['FAIL', 'INVALID', 'INVALID', 'INVALID'])

    def test_predictor_thresholds_and_nonfinite_values(self):
        self.assertEqual(predictor_gate(None), 'PENDING')
        self.assertEqual(predictor_gate({'spearman': .2, 'auroc_beneficial': .62}), 'PASS')
        self.assertEqual(predictor_gate({'spearman': .3, 'auroc_beneficial': .6199}), 'FAIL')
        self.assertEqual(predictor_gate({'spearman': float('inf'), 'auroc_beneficial': .7}), 'INVALID')


if __name__ == '__main__':
    unittest.main()
