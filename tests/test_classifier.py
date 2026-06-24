"""
Tests for the SerenityAI mood classifier.

Validates:
  - Data generation produces expected shapes and distributions
  - Training runs without error
  - Model beats the majority-class baseline
  - Core ML export succeeds and produces a valid model
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


class TestDataGeneration:
    """Verify the synthetic datasets."""

    def setup_method(self):
        self.train = pd.read_csv(os.path.join(DATA_DIR, "serenity_training.csv"))
        self.test = pd.read_csv(os.path.join(DATA_DIR, "serenity_test.csv"))
        self.edge = pd.read_csv(os.path.join(DATA_DIR, "serenity_edge_cases.csv"))

        self.expected_features = [
            "sleepHours", "hrv", "restingHeartRate", "steps", "activeEnergy",
            "temperature", "humidity", "isExtremeWeather",
            "previousMoodIndex", "hourOfDay", "dayOfWeek", "streakLength",
        ]
        self.n_classes = 7

    def test_shapes(self):
        assert self.train.shape[0] == 40_000, f"Expected 40000 train, got {self.train.shape[0]}"
        assert self.test.shape[0] == 10_000, f"Expected 10000 test, got {self.test.shape[0]}"
        assert self.edge.shape[0] == 500, f"Expected 500 edge, got {self.edge.shape[0]}"
        # 12 features + 1 target
        assert self.train.shape[1] == 14  # 12 features + moodIndex + user_id
        assert self.test.shape[1] == 13  # 12 features + moodIndex

    def test_all_features_present(self):
        for col in self.expected_features + ["moodIndex"]:
            assert col in self.train.columns, f"Missing column: {col}"

    def test_mood_range(self):
        for mood in self.train["moodIndex"]:
            assert 0 <= mood < self.n_classes, f"Invalid mood index: {mood}"

    def test_each_class_represented(self):
        counts = self.train["moodIndex"].value_counts()
        print(f"\nTrain class distribution: {dict(counts)}")
        for c in range(self.n_classes):
            assert c in counts.index, f"Class {c} missing from training data"

    def test_all_classes_above_5pct(self):
        total = len(self.train)
        counts = self.train["moodIndex"].value_counts()
        for c in range(self.n_classes):
            pct = counts.get(c, 0) / total
            assert pct >= 0.05, f"Class {c} only {pct*100:.1f}%"

    def test_feature_ranges(self):
        df = pd.concat([self.train, self.test])

        assert df["sleepHours"].between(4, 10).all(), "sleepHours out of range"
        assert df["hrv"].between(15, 100).all(), "hrv out of range"
        assert df["restingHeartRate"].between(48, 90).all(), "RHR out of range"
        assert df["steps"].between(0, 20000).all(), "steps out of range"
        assert df["temperature"].between(5, 45).all(), "temperature out of range"
        assert df["humidity"].between(10, 95).all(), "humidity out of range"
        assert df["hourOfDay"].between(0, 23).all(), "hour out of range"
        assert df["dayOfWeek"].between(0, 6).all(), "dayOfWeek out of range"

    def test_prev_mood_is_valid(self):
        vals = set(self.train["previousMoodIndex"].unique())
        valid = set(range(-1, self.n_classes))
        assert vals.issubset(valid), f"Invalid previousMoodIndex values: {vals - valid}"


class TestClassifier:
    """Verify the trained model."""

    def setup_method(self):
        from sklearn.ensemble import RandomForestClassifier

        self.features = [
            "sleepHours", "hrv", "restingHeartRate", "steps", "activeEnergy",
            "temperature", "humidity", "isExtremeWeather",
            "previousMoodIndex", "hourOfDay", "dayOfWeek", "streakLength",
        ]

        train = pd.read_csv(os.path.join(DATA_DIR, "serenity_training.csv"))
        test = pd.read_csv(os.path.join(DATA_DIR, "serenity_test.csv"))

        X_train = train[self.features].values.astype(np.float64)
        y_train = train["moodIndex"].values.astype(int)
        X_test = test[self.features].values.astype(np.float64)
        y_test = test["moodIndex"].values.astype(int)

        self.model = RandomForestClassifier(
            n_estimators=300, max_depth=20, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        self.model.fit(X_train, y_train)
        self.X_test = X_test
        self.y_test = y_test

    def test_beats_baseline(self):
        from sklearn.dummy import DummyClassifier
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(self.X_test, self.y_test)
        baseline = (dummy.predict(self.X_test) == self.y_test).mean()

        preds = self.model.predict(self.X_test)
        acc = (preds == self.y_test).mean()
        print(f"\n  Baseline: {baseline:.4f}  Model: {acc:.4f}")
        assert acc > baseline, f"Model ({acc:.4f}) did not beat baseline ({baseline:.4f})"

    def test_accuracy_above_45pct(self):
        from sklearn.metrics import accuracy_score
        preds = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test, preds)
        assert acc >= 0.45, f"Accuracy {acc:.4f} below threshold 0.45"

    def test_all_classes_have_nonzero_f1(self):
        from sklearn.metrics import f1_score
        preds = self.model.predict(self.X_test)
        f1_per_class = f1_score(self.y_test, preds, average=None)
        for i, f1 in enumerate(f1_per_class):
            assert f1 > 0, f"Class {i} has zero F1 score"

    def test_probabilities_sum_to_one(self):
        probs = self.model.predict_proba(self.X_test[:100])
        sums = probs.sum(axis=1)
        assert np.allclose(sums, 1.0), "Probabilities don't sum to 1"

    def test_output_is_multiclass(self):
        preds = self.model.predict(self.X_test)
        n_unique = len(np.unique(preds))
        assert n_unique >= 2, f"Expected at least 2 classes predicted, got {n_unique}"


class TestCoreMLExport:
    """Verify the Core ML model file is valid."""

    def setup_method(self):
        self.mlpackage_path = os.path.join(ROOT, "MoodClassifier.mlpackage")
        self.manifest_path = os.path.join(self.mlpackage_path, "Manifest.json")

    def test_mlpackage_exists(self):
        assert os.path.exists(self.mlpackage_path), f"Missing {self.mlpackage_path}"

    def test_manifest_exists(self):
        assert os.path.exists(self.manifest_path), "Missing Manifest.json"

    def test_manifest_valid_json(self):
        import json
        with open(self.manifest_path) as f:
            manifest = json.load(f)
        assert "fileFormatVersion" in manifest
        assert "itemInfoEntries" in manifest

    def test_coreml_loads(self):
        try:
            import coremltools as ct
            model = ct.models.MLModel(self.mlpackage_path)
            assert model is not None
            print(f"\n  Core ML model loaded: {model}")
        except Exception as e:
            pytest.fail(f"Failed to load Core ML model: {e}")

    def test_coreml_prediction(self):
        import coremltools as ct
        model = ct.models.MLModel(self.mlpackage_path)

        # 12 feature inputs
        input_dict = {
            "sleepHours": 7.5,
            "hrv": 55.0,
            "restingHeartRate": 62.0,
            "steps": 8000.0,
            "activeEnergy": 350.0,
            "temperature": 24.0,
            "humidity": 50.0,
            "isExtremeWeather": 0.0,
            "previousMoodIndex": 4.0,
            "hourOfDay": 10.0,
            "dayOfWeek": 2.0,
            "streakLength": 14.0,
        }
        result = model.predict(input_dict)
        assert "moodIndex" in result, f"Missing moodIndex in output: {result.keys()}"
        mood = int(result["moodIndex"])
        assert 0 <= mood < 7, f"Invalid predicted mood: {mood}"
        print(f"\n  Sample prediction: moodIndex={mood}")
