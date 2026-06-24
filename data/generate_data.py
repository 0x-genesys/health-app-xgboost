"""
Generate synthetic training/evaluation data for the SerenityAI mood classifier.

Produces a CSV with 9 feature columns + 1 target label (moodIndex).
Weather features (temperature, humidity, isExtremeWeather) removed.

Outputs:
  data/serenity_training.csv   — 40,000 training samples
  data/serenity_test.csv       — 10,000 test samples
  data/serenity_edge_cases.csv —   500 edge-case samples
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

MOOD_LABELS = ["Calm", "Anxious", "LowEnergy", "Focused", "Elevated", "Overwhelmed", "Neutral"]
N_MOODS = len(MOOD_LABELS)  # 7

FEATURE_NAMES = [
    "sleepHours", "hrv", "restingHeartRate", "steps", "activeEnergy",
    "previousMoodIndex", "hourOfDay", "dayOfWeek", "streakLength"
]

# ── Helper utilities ──────────────────────────────────────────────────────

def truncated_normal(size, loc, scale, low, high):
    samples = np.random.normal(loc=loc, scale=scale, size=size)
    return np.clip(samples, low, high)


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    logits -= np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=-1, keepdims=True)


# ── Correlated biometrics ─────────────────────────────────────────────────

def sample_biometrics():
    """
    Generate correlated sleep, HRV, and resting heart rate.
    """
    sleep = truncated_normal(1, 7.0, 1.4, 4.0, 10.0)[0]

    hrv_base = 45.0 + (sleep - 7.0) * 6.0 + np.random.normal(0, 9)
    hrv = np.clip(hrv_base, 15.0, 100.0)[()]

    rhr_base = 72.0 - (hrv - 50.0) * 0.22 + np.random.normal(0, 5)
    rhr = np.clip(rhr_base, 48.0, 90.0)[()]

    return sleep, hrv, rhr


def sample_activity(sleep):
    """Steps and activeEnergy. Sleep quality weakly influences next-day activity."""
    mean_steps = 7000 if sleep >= 7 else 5500
    steps = int(truncated_normal(1, mean_steps, 3200, 0, 20000)[0])
    active_energy = truncated_normal(1, 180 + steps * 0.025, 120, 0, 800)[0]
    return steps, active_energy


# ── Label noise model ─────────────────────────────────────────────────────

def apply_label_noise(mood, hour, user_bias):
    """
    Apply realistic label noise to the true mood.
    """
    p = np.random.random()

    # User bias (~20% of users have +1/-1 reporting bias)
    if user_bias != 0 and 0 <= mood + user_bias < N_MOODS:
        if p < 0.08:
            return mood + user_bias

    # Neutral has higher noise (people don't report Neutral accurately)
    if mood == 6:  # Neutral
        if np.random.random() < 0.10:
            return int(np.random.choice([0, 1, 2, 3, 4, 5]))

    # Late-night reporting skews negative
    if 22 <= hour <= 23 or 0 <= hour <= 3:
        if np.random.random() < 0.10 and mood > 0:
            return mood - 1

    # Uniform random flip (5% residual noise)
    if np.random.random() < 0.04:
        return int(np.random.randint(0, N_MOODS))

    return mood


# ── Mood transition guardrails ────────────────────────────────────────────

MOOD_TRANSITION_PENALTIES = {
    # (prev, current) -> logit penalty
    0: {5: -2.0, 1: -1.0},    # Calm -> Overwhelmed/Anxious: unlikely
    5: {0: -1.5, 4: -1.0},    # Overwhelmed -> Calm/Elevated: unlikely
    4: {2: -1.0, 5: -1.5},    # Elevated -> LowEnergy/Overwhelmed: unlikely
    1: {4: -1.0, 0: -0.5},    # Anxious -> Elevated/Calm: unlikely
    2: {4: -1.5, 3: -0.5},    # LowEnergy -> Elevated/Focused: unlikely
    3: {2: -1.5, 5: -1.0},    # Focused -> LowEnergy/Overwhelmed: unlikely
}


# ── Rule-based logit computation ──────────────────────────────────────────

def compute_logits(
    sleepHours, hrv, restingHeartRate, steps, activeEnergy,
    previousMoodIndex, hourOfDay, dayOfWeek, streakLength,
    sleep_debt_days=0,
    consecutive_poor_sleep=0,
):
    logits = np.zeros(N_MOODS)

    # Baseline logits (Neutral as the fallback default)
    baselines = np.array([0.5, 0.2, 0.3, 0.5, 0.3, 0.0, 1.8])
    logits += baselines

    # ── Sleep ─────────────────────────────────────────────────────────────
    poor_sleep = sleepHours < 5.5
    good_sleep = 7.0 <= sleepHours <= 9.0
    oversleep = sleepHours > 9.0

    if poor_sleep:
        logits[2] += 2.5   # LowEnergy
        logits[5] += 3.0   # Overwhelmed
        logits[1] += 1.5   # Anxious
        logits[0] -= 2.0
        logits[3] -= 2.0
        logits[4] -= 1.0
    elif good_sleep:
        logits[0] += 1.5
        logits[3] += 1.5
        logits[4] += 0.8
        logits[2] -= 1.5
        logits[1] -= 0.5
        logits[5] -= 0.5
    elif oversleep:
        logits[2] += 2.0
        logits[6] += 1.0
        logits[3] -= 1.0

    # ── Cumulative sleep debt ─────────────────────────────────────────────
    if sleep_debt_days >= 3:
        logits[5] += 2.0   # Overwhelmed from accumulated poor sleep
        logits[2] += 1.0
        logits[0] -= 0.5
    if consecutive_poor_sleep >= 2:
        logits[5] += 1.0
        logits[1] += 0.5

    # ── HRV ───────────────────────────────────────────────────────────────
    low_hrv = hrv < 30
    moderate_hrv = 40 <= hrv <= 60
    high_hrv = hrv > 60

    if low_hrv:
        logits[1] += 2.5
        logits[5] += 2.0
        logits[0] -= 1.5
        logits[3] -= 1.0
    elif high_hrv:
        logits[0] += 2.0
        logits[3] += 1.0
        logits[1] -= 1.0
        logits[5] -= 0.5
    elif moderate_hrv:
        logits[0] += 0.5

    # ── Resting Heart Rate ────────────────────────────────────────────────
    if restingHeartRate > 75:
        logits[1] += 1.5
        logits[5] += 0.5
        logits[0] -= 0.5
    elif restingHeartRate < 58:
        logits[0] += 0.5
        logits[3] += 0.3

    # ── Steps / Activity ──────────────────────────────────────────────────
    high_steps = steps > 10000
    moderate_steps = 7000 < steps <= 10000
    low_steps = steps < 2000

    if high_steps:
        logits[4] += 2.5
        logits[3] += 1.0
        logits[2] -= 1.5
        logits[5] -= 0.5
    elif moderate_steps:
        logits[4] += 1.0
        logits[3] += 0.5
        logits[2] -= 0.5
    elif low_steps:
        logits[2] += 2.0
        logits[6] += 0.5
        logits[4] -= 1.5

    # ── Active Energy ─────────────────────────────────────────────────────
    if activeEnergy > 500:
        logits[4] += 1.0
        logits[2] -= 0.5
    elif activeEnergy < 100:
        logits[2] += 1.0

    # ── Interaction: poor sleep + low HRV + high RHR = overwhelmed ────────
    if poor_sleep and low_hrv and restingHeartRate > 70:
        logits[5] += 2.0
        logits[1] += 1.0
    elif poor_sleep and low_hrv:
        logits[5] += 1.0
        logits[2] += 1.0

    # ── Interaction: good sleep + high HRV = calm (when not active) ───────
    if good_sleep and high_hrv and not high_steps:
        logits[0] += 1.5
        logits[3] -= 0.5

    # ── Interaction: good sleep + high steps + high HRV = elevated ────────
    if good_sleep and high_steps and hrv > 50:
        logits[4] += 2.0
        logits[3] += 1.0

    # ── Previous Mood (mood persistence + transition guardrails) ──────────
    if 0 <= previousMoodIndex < N_MOODS:
        pm = int(previousMoodIndex)
        logits[pm] += 2.0
        adj = pm
        if adj > 0:
            logits[adj - 1] += 0.2
        if adj < N_MOODS - 1:
            logits[adj + 1] += 0.2

        # Mood transition guardrails
        penalties = MOOD_TRANSITION_PENALTIES.get(pm, {})
        for target_class, penalty in penalties.items():
            logits[target_class] += penalty

    # ── Hour of Day ───────────────────────────────────────────────────────
    morning = 6 <= hourOfDay <= 10
    afternoon_slump = 14 <= hourOfDay <= 16
    evening = 18 <= hourOfDay <= 21
    night = hourOfDay >= 22 or hourOfDay <= 5

    if morning:
        logits[3] += 1.5
        logits[0] += 0.5
        logits[2] -= 0.5
    elif afternoon_slump:
        logits[2] += 1.0
        logits[3] -= 0.5
    elif evening:
        logits[4] += 1.0
        logits[0] += 0.5
        logits[6] += 0.3
    elif night:
        logits[2] += 1.0
        logits[6] += 0.5
        logits[3] -= 0.5

    # ── Interaction: morning + good sleep + moderate steps = focused ──────
    if morning and good_sleep and steps > 3000 and hrv > 35:
        logits[3] += 2.0
        logits[4] += 0.5

    # ── Interaction: evening + high steps + good sleep = elevated ─────────
    if evening and high_steps and good_sleep:
        logits[4] += 2.0
        logits[0] += 0.5

    # ── Day of Week ───────────────────────────────────────────────────────
    weekend = dayOfWeek >= 5
    if weekend:
        logits[0] += 0.5
        logits[4] += 0.5
        logits[1] -= 0.3
        logits[5] -= 0.3
    else:
        logits[1] += 0.3
        logits[5] += 0.2

    # ── Streak Length ─────────────────────────────────────────────────────
    if streakLength > 30:
        logits[4] += 1.5
        logits[0] += 0.5
        logits[2] -= 0.5
    elif streakLength > 7:
        logits[4] += 0.5
        logits[3] += 0.5
    elif streakLength == 0:
        logits[2] += 0.3

    # ── No previous mood -> neutral ───────────────────────────────────────
    if previousMoodIndex < 0:
        logits[6] += 0.5

    return logits


# ── Temporal user sequence generation ─────────────────────────────────────

def generate_user_sequence(user_id, n_days=90, user_bias=0):
    """
    Generate n_days for a single user with temporal consistency.
    """
    rows = []
    prev_mood = None
    sleep_debt_days = 0
    consecutive_poor_sleep = 0
    streak = 0

    for day in range(n_days):
        sleep, hrv, rhr = sample_biometrics()
        steps, active_energy = sample_activity(sleep)

        hour = int(truncated_normal(1, 14, 5, 0, 23)[0])
        dow = day % 7

        # Track sleep debt
        if sleep < 6.5:
            sleep_debt_days += 1
            consecutive_poor_sleep += 1
        else:
            sleep_debt_days = max(0, sleep_debt_days - 1)
            if sleep >= 7:
                consecutive_poor_sleep = 0

        # Check-in streak
        if prev_mood is not None:
            streak += 1
        else:
            streak = 1

        prev_idx = prev_mood if prev_mood is not None else -1

        features = {
            "sleepHours": round(sleep, 1),
            "hrv": round(hrv, 1),
            "restingHeartRate": round(rhr, 1),
            "steps": steps,
            "activeEnergy": round(active_energy, 1),
            "previousMoodIndex": prev_idx,
            "hourOfDay": hour,
            "dayOfWeek": dow,
            "streakLength": streak,
        }

        logits = compute_logits(
            **features,
            sleep_debt_days=sleep_debt_days,
            consecutive_poor_sleep=consecutive_poor_sleep,
        )
        probs = softmax(logits)
        true_mood = int(np.random.choice(N_MOODS, p=probs))

        # Apply label noise
        reported_mood = apply_label_noise(true_mood, hour, user_bias)

        features["moodIndex"] = reported_mood
        features["user_id"] = user_id
        rows.append(features)

        prev_mood = reported_mood

    return pd.DataFrame(rows)


# ── Batch generation ──────────────────────────────────────────────────────

def generate_dataset(n_samples):
    """
    Generate n_samples as a mix of user sequences.
    """
    rows = []
    users_needed = max(1, n_samples // 90 + 1)
    samples_per_user = n_samples // users_needed

    for uid in range(users_needed):
        user_bias = np.random.choice([-1, 0, 1], p=[0.1, 0.7, 0.2])
        n_days = samples_per_user if uid < users_needed - 1 else n_samples - len(rows)
        if n_days <= 0:
            break
        df = generate_user_sequence(uid, n_days=n_days, user_bias=user_bias)
        rows.append(df)

    df = pd.concat(rows, ignore_index=True)
    df = df.iloc[:n_samples]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ── Independent test set ──────────────────────────────────────────────────

def generate_independent_samples(n_samples):
    """
    Generate n_samples that are NOT temporally chained.
    """
    rows = []
    for _ in range(n_samples):
        sleep, hrv, rhr = sample_biometrics()
        steps, active_energy = sample_activity(sleep)

        hour = int(truncated_normal(1, 14, 5, 0, 23)[0])
        dow = int(np.random.randint(0, 7))
        streak = int(truncated_normal(1, 14, 20, 0, 365)[0])

        # No previous mood (independent)
        prev_idx = np.random.choice(
            [-1] + list(range(N_MOODS)),
            p=[0.15] + [0.85 / N_MOODS] * N_MOODS
        )

        features = {
            "sleepHours": round(sleep, 1),
            "hrv": round(hrv, 1),
            "restingHeartRate": round(rhr, 1),
            "steps": steps,
            "activeEnergy": round(active_energy, 1),
            "previousMoodIndex": prev_idx,
            "hourOfDay": hour,
            "dayOfWeek": dow,
            "streakLength": streak,
        }

        logits = compute_logits(**features)
        probs = softmax(logits)
        true_mood = int(np.random.choice(N_MOODS, p=probs))

        # Noise without user bias (test set has no user assignment)
        reported_mood = apply_label_noise(true_mood, hour, user_bias=0)

        features["moodIndex"] = reported_mood
        rows.append(features)

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ── Edge cases ────────────────────────────────────────────────────────────

def generate_edge_cases(n=500):
    """Generate edge cases: extreme values, no previous mood, etc."""
    rows = []

    for _ in range(n // 5):
        s = generate_independent_samples(1).iloc[0].to_dict()
        s["previousMoodIndex"] = -1
        rows.append(s)

    for _ in range(n // 5):
        s = generate_independent_samples(1).iloc[0].to_dict()
        s["sleepHours"] = round(np.random.uniform(2.0, 4.5), 1)
        rows.append(s)

    for _ in range(n // 5):
        s = generate_independent_samples(1).iloc[0].to_dict()
        s["steps"] = int(np.random.uniform(15000, 25000))
        rows.append(s)

    for _ in range(n // 5):
        s = generate_independent_samples(1).iloc[0].to_dict()
        s["hrv"] = round(np.random.uniform(10, 20), 1)
        rows.append(s)

    for _ in range(n // 5):
        s = generate_independent_samples(1).iloc[0].to_dict()
        s["streakLength"] = 0
        rows.append(s)

    df = pd.DataFrame(rows)
    return df


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("Generating 40,000 training samples (temporal user sequences)...")
    train_df = generate_dataset(40_000)
    train_path = os.path.join(out_dir, "serenity_training.csv")
    train_df.to_csv(train_path, index=False)
    print(f"  Saved to {train_path}")
    print(f"  Shape: {train_df.shape}")
    print(f"  Users: {train_df['user_id'].nunique()}")
    print(f"  Class distribution:\n{train_df['moodIndex'].value_counts().sort_index()}")

    print("\nGenerating 10,000 independent test samples...")
    test_df = generate_independent_samples(10_000)
    test_path = os.path.join(out_dir, "serenity_test.csv")
    test_df.to_csv(test_path, index=False)
    print(f"  Saved to {test_path}")
    print(f"  Shape: {test_df.shape}")
    print(f"  Class distribution:\n{test_df['moodIndex'].value_counts().sort_index()}")

    print("\nGenerating 500 edge-case samples...")
    edge_df = generate_edge_cases(500)
    edge_path = os.path.join(out_dir, "serenity_edge_cases.csv")
    edge_df.to_csv(edge_path, index=False)
    print(f"  Saved to {edge_path}")
    print(f"  Shape: {edge_df.shape}")

    print("\nDone.")
