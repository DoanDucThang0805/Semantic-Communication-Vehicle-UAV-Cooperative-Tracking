import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from run_frozen_external_test import verify_roles, ci_pass


class FrozenExternalTests(unittest.TestCase):
    def test_overlapping_previously_seen_sequence_is_rejected(self):
        table = pd.DataFrame({'sequence_id': ['seen'], 'split': ['test']})
        with self.assertRaisesRegex(ValueError, 'overlap'):
            verify_roles(table, table, ['seen'], ['seen'])

    def test_missing_sequence_and_wrong_role_are_rejected(self):
        table = pd.DataFrame({'sequence_id': ['a'], 'split': ['test']})
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            verify_roles(table, table, ['a', 'b'], ['train'])
        with self.assertRaisesRegex(ValueError, 'roles'):
            verify_roles(table.assign(split='val'), table, ['a'], ['train'])

    def test_valid_disjoint_roles_proceed_to_schema_validation(self):
        table = pd.DataFrame({'sequence_id': ['a'], 'split': ['test']})
        with patch('run_frozen_external_test.validate_tables') as validate:
            verify_roles(table, table, ['a'], ['train'])
            validate.assert_called_once_with(table, table)

    def test_ci_requires_coverage_and_strictly_positive_lower_bound(self):
        rows = [dict(baseline='a', metric='AMOTA', ci_low=.01, ci_high=.2, n_sequences=9),
                dict(baseline='b', metric='AMOTA', ci_low=0., ci_high=.2, n_sequences=9),
                dict(baseline='c', metric='AMOTA', ci_low=.01, ci_high=.2, n_sequences=8)]
        self.assertEqual(ci_pass(pd.DataFrame(rows), 'AMOTA', ['a', 'b', 'c', 'd'], 9),
                         {'a': 'PASS', 'b': 'FAIL', 'c': 'INVALID', 'd': 'INVALID'})

    def test_external_runner_has_no_model_training_calls(self):
        tree = ast.parse((ROOT / 'tools/run_frozen_external_test.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
                self.assertNotIn(name, {'fit', 'fit_transform', 'partial_fit', 'fit_submission_predictor'})


if __name__ == '__main__':
    unittest.main()
