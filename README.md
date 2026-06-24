# SerenityAI Mood Classifier

On-device mood classifier that predicts a user's mood (7 classes) from biometric, behavioral, and temporal features. Runs entirely on-device via Core ML — no network request needed.

## Architecture

Two ensemble models trained and evaluated on synthetic data:

| Model | Features | CV Acc | Test Acc | Core ML |
|-------|----------|--------|----------|---------|
| RandomForest (200 trees, max_depth=20) | 12 (incl. weather) | 55.6% | 50.6% | `MoodClassifier.mlpackage` |
| XGBoost (200 trees, max_depth=12) | 9 (no weather) | 55.7% | 50.7% | `MoodClassifier.mlpackage` |

Both perform near-identically (~51% accuracy vs 14.6% random baseline). The XGBoost variant (9 features, no weather dependency) is the **current production model** — it avoids weather API calls and works fully offline.

### Feature Set (9 features)

| Feature | Description | Range |
|---------|-------------|-------|
| `sleepHours` | Hours of sleep | 4.0 – 10.0 |
| `hrv` | Heart rate variability | 15 – 100 ms |
| `restingHeartRate` | Resting heart rate | 48 – 90 bpm |
| `steps` | Daily step count | 0 – 20,000 |
| `activeEnergy` | Active energy | 0 – 800 kcal |
| `previousMoodIndex` | Previous check-in mood (0–6, -1 = none) | -1, 0–6 |
| `hourOfDay` | Hour of check-in | 0 – 23 |
| `dayOfWeek` | Day of week | 0 (Mon) – 6 (Sun) |
| `streakLength` | Consecutive check-in streak | 0+ |

Removed weather features (`temperature`, `humidity`, `isExtremeWeather`) to eliminate network dependency.

### Mood Classes (7)

| Index | Label |
|-------|-------|
| 0 | Calm |
| 1 | Anxious |
| 2 | LowEnergy |
| 3 | Focused |
| 4 | Elevated |
| 5 | Overwhelmed |
| 6 | Neutral |

## Data Pipeline

All data is **synthetically generated** — no real user data.

### `data/generate_data.py`

Generates three CSV datasets using a rule-based logit model with realistic noise:

| Dataset | Samples | Description |
|---------|---------|-------------|
| `serenity_training.csv` | 40,000 | Temporal user sequences (90-day chains per user), 444 users |
| `serenity_test.csv` | 10,000 | Independent (non-temporal) samples |
| `serenity_edge_cases.csv` | 500 | Extreme values: no previous mood, poor sleep, high steps, low HRV, zero streak |

Key generation parameters:
- **Correlated biometrics**: sleep ↔ HRV ↔ RHR with realistic covariance
- **Temporal consistency**: mood persistence (previous mood → current), transition guardrails (e.g., Calm→Overwhelmed penalized)
- **Label noise**: user reporting bias (±1), Neutral misreporting (10%), late-night negativity skew, 5% random flips
- **Interaction features**: poor-sleep × low-HRV × high-RHR → Overwhelmed, good-sleep × high-steps × high-HRV → Elevated

## Training

### Random Forest (12 features, incl. weather)

```bash
python train_classifier.py
```

Optional grid search: `python train_classifier.py --retune`

### XGBoost (9 features, no weather) — Production

```bash
python xgboost_train.py
```

Both scripts:
1. Load training/test CSVs
2. Train a baseline (majority-class dummy)
3. Fit the ensemble model
4. Run 5-fold stratified cross-validation
5. Evaluate on test set
6. Generate confusion matrix + feature importance plots
7. Export to Core ML `.mlpackage`

### Tests

```bash
pytest tests/ -v
```

Validates data shapes, feature ranges, class distribution, model beats baseline, accuracy ≥ 45%, Core ML export validity, and on-device prediction.

## Core ML Export

The trained model is converted to `MoodClassifier.mlpackage` (iOS-compatible format).

### RandomForest export
Uses `coremltools.converters.sklearn._converter.convert()` (with sklearn version bypass for compatibility).

### XGBoost export (production path)
Uses `coremltools.converters.xgboost.convert()` with:
- 32-bit float precision
- Class labels mapped to 0–6
- Metadata: `com.serenityai.moodLabels` = `"Calm,Anxious,LowEnergy,Focused,Elevated,Overwhelmed,Neutral"`
- Input descriptions for each feature
- Output: `moodIndex` (int) + class probabilities

### iOS Integration

In `GenerativeChatService.swift`, the model predicts mood from health + behavioral data:

```swift
let input = MoodClassifierInput(
    sleepHours: ..., hrv: ..., restingHeartRate: ...,
    steps: ..., activeEnergy: ..., previousMoodIndex: ...,
    hourOfDay: ..., dayOfWeek: ..., streakLength: ...
)
let output = try model.prediction(input: input)
let moodIndex = Int(output.moodIndex)
```

The 7-class output is mapped to a 5-class reduced system (Calm, Anxious, LowEnergy, Elevated, Overwhelmed) for chat/insights.

## Results

### Random Forest (12 features)

| Metric | Value |
|--------|-------|
| CV Accuracy | 55.6% |
| Test Accuracy | 50.6% |
| F1 (weighted) | 50.5% |
| Log-loss | 1.386 |

Per-class F1: Calm 0.54, Anxious 0.46, LowEnergy 0.48, Focused 0.58, Elevated 0.55, Overwhelmed 0.49, Neutral 0.38

### XGBoost — Production (9 features, no weather)

| Metric | Value |
|--------|-------|
| CV Accuracy | 55.7% |
| Test Accuracy | 50.7% |
| F1 (weighted) | 50.4% |
| Log-loss | 1.433 |

Note: ~51% accuracy is **3.5× better than random** (14.3%) and **2× better than majority-class baseline** (~25%). This is a synthetic-data benchmark; real-world accuracy is expected to improve as the model is fine-tuned on actual user check-in data.

### Feature Importance (top features)

1. `previousMoodIndex` — mood persistence is the strongest signal
2. `hourOfDay` — circadian patterns strongly influence mood
3. `sleepHours` — sleep quality affects next-day mood
4. `steps` / `activeEnergy` — activity correlates with Elevated/Focused
5. `hrv` — autonomic nervous system state

## Edge Cases

Edge-case samples (500) cover: no previous mood, extreme sleep deprivation (< 4.5h), very high activity (> 15,000 steps), very low HRV (< 20 ms), zero check-in streak. These validate model robustness at distribution tails.

## Project Structure

```
model/
├── data/
│   ├── generate_data.py          # Synthetic data generator
│   ├── serenity_training.csv     # 40K training samples
│   ├── serenity_test.csv         # 10K test samples
│   └── serenity_edge_cases.csv   # 500 edge-case samples
├── tests/
│   └── test_classifier.py        # 14 tests (data + model + Core ML)
├── train_classifier.py           # Random Forest (12 features, with weather)
├── xgboost_train.py              # XGBoost (9 features, no weather) — PRODUCTION
├── MoodClassifier.mlpackage/     # Core ML model used by iOS app
├── confusion_matrix.png          # Random Forest confusion matrix
├── feature_importance.png        # Random Forest feature ranking
├── xgboost_confusion_matrix.png  # XGBoost confusion matrix
├── xgboost_feature_importance.png# XGBoost feature ranking
├── metrics.txt                   # Random Forest metrics report
├── xgboost_metrics.txt           # XGBoost metrics report
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```
