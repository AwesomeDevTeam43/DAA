"""Regression checks for response parsing and competition output alignment."""

import unittest
import pandas as pd

from projeto.features import DROP_COLUMNS, duration_minutes, prepare_features
from projeto.submit import validate_submission


class WorkflowTests(unittest.TestCase):
    def test_duration_keeps_missing_distinct_from_zero(self):
        result = duration_minutes(pd.Series(["0130", "0000", "Não aplicável", "Sem resposta", None]))
        self.assertEqual(result.iloc[:2].tolist(), [90, 0])
        self.assertTrue(result.iloc[2:].isna().all())

    def test_zero_activity_requires_both_original_conditions(self):
        frame = pd.DataFrame({column: [0] * 3 for column in DROP_COLUMNS})
        frame = frame.assign(BM1=["170.0"] * 3, BM2=["70.0"] * 3,
                             PE6=["0.0", "1.0", "0.0"],
                             PE7=["Não aplicável", "Não aplicável", "Sem resposta"],
                             PE9=["0130"] * 3)
        result = prepare_features(frame)
        self.assertEqual(result.PE7.iloc[0], 0)
        self.assertTrue(result.PE7.iloc[1:].isna().all())
        self.assertEqual(frame.PE7.iloc[0], "Não aplicável")
        self.assertEqual(result.BM1.iloc[0], 170)

    def test_submission_rejects_reordered_ids_and_bad_classes(self):
        sample = pd.DataFrame({"RowId": [5, 8], "AGE_RANGE": [0, 0]})
        validate_submission(sample.assign(AGE_RANGE=[0, 15]), sample)
        for bad in (sample.iloc[::-1].reset_index(drop=True),
                    sample.assign(AGE_RANGE=[0, 16]),
                    sample.assign(AGE_RANGE=[0, None]),
                    sample.assign(AGE_RANGE=[0, 1.5])):
            with self.assertRaises(ValueError):
                validate_submission(bad, sample)


if __name__ == "__main__":
    unittest.main()
