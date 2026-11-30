import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from api import create_app
from modelo import ROOT, Model
from verificar_http import invalid, validate_response


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "artifacts/fraud-v1.json"
        cls.artifact = json.loads(cls.path.read_text())
        cls.rows = json.loads((ROOT / "artifacts/referencia-teste.json").read_text())

    def test_reference_for_entire_held_out(self):
        model = Model.load(self.path)
        for row in self.rows:
            p = model.predict(row["input"])
            self.assertLessEqual(abs(p["score"] - row["score"]), 1e-12)
            self.assertEqual(p["decision"], row["decision"])

    def test_decision_threshold_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tie.json"
            artifact = {**self.artifact, "coefficients": [0] * 7, "intercept": 0, "threshold": .5}
            path.write_text(json.dumps(artifact))
            with TestClient(create_app(path)) as client:
                self.assertEqual(client.post("/predict/fraud", json=self.rows[0]["input"]).json()["decision"], "review")

    def test_health_versions(self):
        with TestClient(create_app(self.path)) as client:
            self.assertEqual(client.get("/health").json(),
                             {"status": "ok", **Model.load(self.path).ids})

    def test_http_score_and_reported_artifact(self):
        with TestClient(create_app(self.path)) as client:
            for row in self.rows[::97]:
                validate_response(client.post("/predict/fraud", json=row["input"]), row, self.artifact)

    def test_invalid_inputs(self):
        with TestClient(create_app(self.path)) as client:
            for payload in invalid(self.rows[0]["input"]):
                self.assertEqual(client.post("/predict/fraud", json=payload).status_code, 422)
            self.assertEqual(client.post("/predict/fraud", content="{",
                                         headers={"Content-Type": "application/json"}).status_code, 422)

    def test_model_with_bad_scaler_never_becomes_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({**self.artifact, "scale": [0] * 7}))
            with self.assertRaises(ValueError), TestClient(create_app(path)):
                pass


if __name__ == "__main__":
    unittest.main()
