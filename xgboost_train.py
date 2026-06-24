"""
Train an XGBoost classifier on the SerenityAI synthetic mood data.
Uses 9 features (weather features removed).

Outputs:
    xgboost_metrics.txt            — metrics report
    xgboost_confusion_matrix.png   — confusion matrix
    xgboost_feature_importance.png — feature importance chart
    MoodClassifier.mlpackage        — CoreML model (replaces existing)
"""

import os
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import coremltools as ct

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score, log_loss,
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
TRAIN_PATH = os.path.join(DATA_DIR, "serenity_training.csv")
TEST_PATH = os.path.join(DATA_DIR, "serenity_test.csv")
EDGE_PATH = os.path.join(DATA_DIR, "serenity_edge_cases.csv")
OUTPUT_DIR = ROOT

MOOD_LABELS = ["Calm", "Anxious", "LowEnergy", "Focused", "Elevated", "Overwhelmed", "Neutral"]
N_MOODS = len(MOOD_LABELS)

# 9 features — weather features removed
FEATURE_NAMES = [
    "sleepHours", "hrv", "restingHeartRate", "steps", "activeEnergy",
    "previousMoodIndex", "hourOfDay", "dayOfWeek", "streakLength"
]

TARGET = "moodIndex"

# ── Load data ─────────────────────────────────────────────────────────────

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_train = train[FEATURE_NAMES].values.astype(np.float64)
    y_train = train[TARGET].values.astype(int)
    X_test = test[FEATURE_NAMES].values.astype(np.float64)
    y_test = test[TARGET].values.astype(int)
    return X_train, y_train, X_test, y_test


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(model, X, y, label="Test"):
    preds = model.predict(X)
    probs = model.predict_proba(X)

    acc = accuracy_score(y, preds)
    f1_w = f1_score(y, preds, average="weighted")
    f1_m = f1_score(y, preds, average="macro")
    prec_w = precision_score(y, preds, average="weighted")
    rec_w = recall_score(y, preds, average="weighted")

    report = classification_report(y, preds, target_names=MOOD_LABELS, digits=3)

    n_classes = len(MOOD_LABELS)
    y_bin = label_binarize(y, classes=range(n_classes))
    if probs.shape[1] < n_classes:
        full_probs = np.zeros((probs.shape[0], n_classes))
        full_probs[:, :probs.shape[1]] = probs
        probs = full_probs
    ll = log_loss(y_bin, probs)

    cm = confusion_matrix(y, preds)

    print(f"\n── {label} Set ──")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1 (weighted): {f1_w:.4f}  F1 (macro): {f1_m:.4f}")
    print(f"  Precision (weighted): {prec_w:.4f}")
    print(f"  Recall (weighted):    {rec_w:.4f}")
    print(f"  Log-loss: {ll:.4f}")
    print(f"\n{classification_report(y, preds, target_names=MOOD_LABELS, digits=3)}")

    return {
        "accuracy": acc,
        "f1_weighted": f1_w,
        "f1_macro": f1_m,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "log_loss": ll,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }, cm, y, preds


# ── Plotting ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm, title, filename):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=MOOD_LABELS, yticklabels=MOOD_LABELS)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close()
    print(f"  Saved {filename}")


def plot_feature_importance(model, filename):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    colors = plt.cm.Oranges(np.linspace(0.4, 0.9, len(importances)))
    plt.bar(range(len(importances)), importances[indices], color=colors)
    plt.xticks(range(len(importances)),
               [FEATURE_NAMES[i] for i in indices], rotation=45, ha="right")
    plt.title("Feature Importance (XGBoost — 9 Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close()
    print(f"  Saved {filename}")

    print("\nFeature ranking:")
    for i in indices:
        print(f"  {FEATURE_NAMES[i]:20s}  {importances[i]:.4f}")


# ── Save metrics ──────────────────────────────────────────────────────────

def save_metrics(metrics, filename="xgboost_metrics.txt"):
    lines = [
        "=" * 50,
        "SerenityAI Mood Classifier — XGBoost Training Report (No Weather)",
        "=" * 50,
        "\nClassifier: XGBoost (default params)",
        f"\n── Cross-Validation ──",
        f"  CV Accuracy:  {metrics['cv_acc']:.4f}",
        f"  CV F1 (weighted): {metrics['cv_f1']:.4f}",
        f"\n── Test Set ──",
        f"  Accuracy:           {metrics['accuracy']:.4f}",
        f"  F1 (weighted):      {metrics['f1_weighted']:.4f}",
        f"  F1 (macro):         {metrics['f1_macro']:.4f}",
        f"  Precision (weighted): {metrics['precision_weighted']:.4f}",
        f"  Recall (weighted):  {metrics['recall_weighted']:.4f}",
        f"  Log-loss:           {metrics['log_loss']:.4f}",
        f"\n── Per-Class Report ──",
        metrics["classification_report"],
        "=" * 50,
    ]
    text = "\n".join(lines)
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        f.write(text)
    print(f"  Saved {filename}")


# ── CoreML Conversion ─────────────────────────────────────────────────────

def convert_to_coreml(xgb_model, output_dir):
    """
    Convert the trained XGBoost model to CoreML .mlpackage format.
    Uses coremltools.converters.xgboost.convert with 9 input features.
    """
    mlpackage_path = os.path.join(output_dir, "MoodClassifier.mlpackage")

    # Remove existing .mlpackage if present
    if os.path.exists(mlpackage_path):
        shutil.rmtree(mlpackage_path)
        print(f"  Removed existing {mlpackage_path}")

    # Convert XGBoost model to CoreML via the xgboost converter API.
    # Use the sklearn XGBClassifier wrapper — the converter handles it.
    coreml_model = ct.converters.xgboost.convert(
        model=xgb_model,
        feature_names=FEATURE_NAMES,
        target="moodIndex",
        mode="classifier",
        class_labels=list(range(N_MOODS)),
        n_classes=N_MOODS,
        force_32bit_float=True,
    )

    # Update model metadata
    coreml_model.author = "SerenityAI"
    coreml_model.short_description = "Mood classifier using 9 on-device biometric features"
    coreml_model.version = "2.0.0"
    coreml_model.license = "Proprietary — SerenityAI"

    # Update input descriptions
    desc_map = {
        "sleepHours": "Hours of sleep (4.0-10.0)",
        "hrv": "Heart rate variability in ms (15-100)",
        "restingHeartRate": "Resting heart rate in bpm (48-90)",
        "steps": "Daily step count",
        "activeEnergy": "Active energy in kcal",
        "previousMoodIndex": "Previous mood index (0-6, -1 for none)",
        "hourOfDay": "Hour of day (0-23)",
        "dayOfWeek": "Day of week (0=Monday, 6=Sunday)",
        "streakLength": "Consecutive check-in streak",
    }
    for fname in FEATURE_NAMES:
        if fname in desc_map:
            coreml_model.input_description[fname] = desc_map[fname]

    # Output descriptions
    for out in coreml_model._spec.description.output:
        if out.name == "moodIndex":
            coreml_model.output_description[out.name] = "Predicted mood class index (0-6)"
        elif "prob" in out.name.lower():
            coreml_model.output_description[out.name] = "Probability distribution over the 7 mood classes"

    # Add metadata
    coreml_model.user_defined_metadata["com.serenityai.poweredByOnDeviceAI"] = "true"
    coreml_model.user_defined_metadata["com.serenityai.featureCount"] = str(len(FEATURE_NAMES))
    coreml_model.user_defined_metadata["com.serenityai.moodLabels"] = ",".join(MOOD_LABELS)

    # Save as .mlpackage
    coreml_model.save(mlpackage_path)
    print(f"  Saved CoreML model to {mlpackage_path}")

    # Verify
    if os.path.isdir(mlpackage_path) and os.path.exists(
        os.path.join(mlpackage_path, "Manifest.json")
    ):
        print(f"  Verified: {mlpackage_path} is a valid .mlpackage")
    else:
        print(f"  WARNING: {mlpackage_path} may not be a valid .mlpackage")

    return mlpackage_path


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("SerenityAI Mood Classifier — XGBoost Training (No Weather Features)")
    print("=" * 50)

    # Load data (using existing CSVs; only 9 features will be selected)
    X_train, y_train, X_test, y_test = load_data()

    print(f"\nTraining data: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test data:     {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"Features: {FEATURE_NAMES}")

    # Baseline
    from sklearn.dummy import DummyClassifier
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(X_train, y_train)
    dummy_acc = accuracy_score(y_test, dummy.predict(X_test))
    print(f"\nBaseline (always majority class): {dummy_acc:.4f} accuracy")

    # Train XGBoost
    print("\n── Training ──")
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=12,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Cross-validation
    print("\n── 5-Fold Cross-Validation ──")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    cv_f1_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted")
    cv_acc = cv_acc_scores.mean()
    cv_f1 = cv_f1_scores.mean()
    print(f"  Accuracy:  {cv_acc:.4f} ± {cv_acc_scores.std():.4f}")
    print(f"  F1 (weighted): {cv_f1:.4f} ± {cv_f1_scores.std():.4f}")

    # Evaluate test
    test_metrics, cm, _, _ = evaluate(model, X_test, y_test, label="Test")

    # Edge-case evaluation
    if os.path.exists(EDGE_PATH):
        edge = pd.read_csv(EDGE_PATH)
        # Only select available feature columns (handle old-format CSVs with weather)
        available_features = [f for f in FEATURE_NAMES if f in edge.columns]
        if len(available_features) < len(FEATURE_NAMES):
            print(f"  WARNING: Edge-case CSV missing some features. Using {len(available_features)} features.")
        X_edge = edge[available_features].values.astype(np.float64)
        y_edge = edge[TARGET].values.astype(int)
        edge_metrics, _, _, _ = evaluate(model, X_edge, y_edge, label="Edge-Case")
        test_metrics["edge_accuracy"] = edge_metrics["accuracy"]

    # Plots
    plot_confusion_matrix(cm, "Confusion Matrix — XGBoost Test Set (No Weather)",
                          "xgboost_confusion_matrix.png")
    plot_feature_importance(model, "xgboost_feature_importance.png")

    # Save metrics
    test_metrics["cv_acc"] = cv_acc
    test_metrics["cv_f1"] = cv_f1
    save_metrics(test_metrics)

    # Convert to CoreML
    print("\n── CoreML Conversion ──")
    mlpackage_path = convert_to_coreml(model, OUTPUT_DIR)

    print(f"\n✓ XGBoost training (no weather) complete.")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  F1 (weighted): {test_metrics['f1_weighted']:.4f}")
    print(f"  CoreML model: {mlpackage_path}")


if __name__ == "__main__":
    main()
