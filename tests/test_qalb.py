import unittest

import numpy as np
import pandas as pd

from qalb.data import FEATURES, parse_frame, validate_patient
from qalb.model import build_candidates, build_preprocessor
from qalb.predict import predict_patient, risk_band

VALID = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
    "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
    "ca": 0, "thal": 6,
}


class TestParsing(unittest.TestCase):
    def test_question_mark_becomes_nan_and_target_binarised(self):
        raw = pd.DataFrame([
            ["63", "1", "1", "145", "233", "1", "2", "150", "0", "2.3", "3", "0", "6", "0"],
            ["67", "1", "4", "160", "286", "0", "2", "108", "1", "1.5", "2", "?", "?", "2"],
        ])
        X, y = parse_frame(raw)
        self.assertEqual(list(X.columns), FEATURES)
        self.assertTrue(np.isnan(X.loc[1, "ca"]))
        self.assertTrue(np.isnan(X.loc[1, "thal"]))
        self.assertEqual(y.tolist(), [0, 1])  # 0 stays 0, any value > 0 becomes 1

    def test_preprocessor_handles_missing_values(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({f: rng.normal(size=30) for f in FEATURES})
        for col in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]:
            frame[col] = rng.integers(0, 3, size=30).astype(float)
        frame.loc[0, "ca"] = np.nan
        frame.loc[1, "chol"] = np.nan
        transformed = build_preprocessor().fit_transform(frame)
        self.assertFalse(np.isnan(np.asarray(transformed, dtype=float)).any())


class TestValidation(unittest.TestCase):
    def test_valid_patient_passes(self):
        self.assertEqual(validate_patient(VALID)["age"], 63.0)

    def test_out_of_range_rejected(self):
        for field, bad in [("age", 300), ("trestbps", 10), ("oldpeak", -1), ("thalach", 999)]:
            with self.assertRaises(ValueError, msg=field):
                validate_patient({**VALID, field: bad})

    def test_bad_categorical_code_rejected(self):
        with self.assertRaises(ValueError):
            validate_patient({**VALID, "thal": 5})
        with self.assertRaises(ValueError):
            validate_patient({**VALID, "sex": 2})

    def test_missing_feature_rejected(self):
        incomplete = dict(VALID)
        del incomplete["chol"]
        with self.assertRaises(ValueError):
            validate_patient(incomplete)


class _StubModel:
    def predict_proba(self, frame):
        return np.array([[0.25, 0.75]])


class TestPredict(unittest.TestCase):
    def test_probability_in_unit_interval_and_band(self):
        result = predict_patient(VALID, model=_StubModel())
        self.assertGreaterEqual(result["risk_probability"], 0.0)
        self.assertLessEqual(result["risk_probability"], 1.0)
        self.assertEqual(result["risk_band"], "high")

    def test_risk_bands(self):
        self.assertEqual(risk_band(0.05), "low")
        self.assertEqual(risk_band(0.35), "moderate")
        self.assertEqual(risk_band(0.90), "high")

    def test_candidates_build(self):
        self.assertEqual(set(build_candidates()),
                         {"logistic_regression", "random_forest"})


if __name__ == "__main__":
    unittest.main()
