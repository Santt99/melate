import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

CSV_PATH = "Melate.csv"
N_NUM = 56
MAIN_COLS = ["R1","R2","R3","R4","R5","R6"]
LOOKBACK = 50
VAL_RATIO = 0.2
RANDOM_SEED = None

USE_ORDERED = True
USE_ATTENTION = True
USE_RESIDUAL = True
AUGMENT_WITH_FEATURES = True

if RANDOM_SEED is not None:
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().upper() for c in df.columns]
    df["FECHA"] = pd.to_datetime(df["FECHA"], format="%d/%m/%Y", errors="coerce")
    for c in MAIN_COLS + ["R7"] if "R7" in df.columns else MAIN_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("FECHA").reset_index(drop=True)
    return df

def window_contains_high_set(vals: np.ndarray, high_set={54,55,56}) -> bool:
    s = set(pd.Series(vals).dropna().astype(int).tolist())
    return high_set.issubset(s)

def find_modern_start_index(df: pd.DataFrame,
                            main_cols=MAIN_COLS,
                            look_ahead=0,
                            past_window=400,
                            high_set={54,55,56}) -> int:
    for i in range(len(df)):
        lo = max(0, i - past_window)
        hist_vals = df.iloc[lo:i][main_cols].to_numpy().ravel()
        if len(hist_vals) == 0:
            continue
        if window_contains_high_set(hist_vals, high_set=high_set):
            return i
    fallback = pd.Timestamp("2015-01-01")
    idx = int(df.index[df["FECHA"] >= fallback][0]) if (df["FECHA"] >= fallback).any() else 0
    return idx

def filter_modern_era(df: pd.DataFrame, n_num=56) -> pd.DataFrame:
    start_idx = find_modern_start_index(df)
    modern = df.iloc[start_idx:].copy()
    mask_le_n = (modern[MAIN_COLS] <= n_num).all(axis=1)
    modern = modern[mask_le_n].reset_index(drop=True)
    return modern

def draw_to_onehot(row, n=N_NUM):
    v = np.zeros(n, dtype=np.float32)
    for c in MAIN_COLS:
        v[int(row[c]) - 1] = 1.0
    return v

def draw_to_ordered_vector(row, n=N_NUM):
    v = np.zeros(6, dtype=np.float32)
    for i, c in enumerate(MAIN_COLS):
        v[i] = (float(row[c]) - 1) / (n - 1)
    return v

def compute_features(row, prev_row=None):
    features = []
    nums = [row[c] for c in MAIN_COLS]
    gaps = [nums[i+1] - nums[i] for i in range(5)]
    features.extend([g / (N_NUM - 1) for g in gaps])
    features.append(np.std(nums) / (N_NUM - 1))
    features.append((np.mean(nums) - 1) / (N_NUM - 1))
    low = sum(1 for n in nums if n <= 18)
    mid = sum(1 for n in nums if 19 <= n <= 38)
    high = sum(1 for n in nums if n >= 39)
    features.extend([low/6, mid/6, high/6])
    even = sum(1 for n in nums if n % 2 == 0)
    features.append(even / 6)
    return np.array(features, dtype=np.float32)

def draw_to_enhanced_vector(row, prev_row=None):
    ordered = draw_to_ordered_vector(row)
    if AUGMENT_WITH_FEATURES:
        features = compute_features(row, prev_row)
        return np.concatenate([ordered, features])
    return ordered

def make_sequences(data: np.ndarray, lookback=LOOKBACK):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def topk_from_probs(p, k=6):
    return np.argsort(-p)[:k] + 1

def ordered_to_numbers(ordered_vector, n=N_NUM):
    return np.round(ordered_vector * (n - 1) + 1).astype(int)

def eval_hits_top6(model, X_eval, y_eval) -> float:
    hits = []
    for xi, yi in zip(X_eval, y_eval):
        probs = model.predict(xi[None, ...], verbose=0)[0]
        pick = set(topk_from_probs(probs, 6))
        actual = set(np.where(yi >= 0.5)[0] + 1)
        hits.append(len(pick & actual))
    return float(np.mean(hits))

def baseline_random(y_eval, n=N_NUM, rng=None) -> float:
    rng = rng or np.random.default_rng(None)
    numbers = np.arange(1, n + 1)
    hits = []
    for yi in y_eval:
        actual = set(np.where(yi >= 0.5)[0] + 1)
        pick = set(rng.choice(numbers, size=6, replace=False))
        hits.append(len(pick & actual))
    return float(np.mean(hits))

def baseline_frequency(X_eval, y_eval) -> float:
    hits = []
    for xi, yi in zip(X_eval, y_eval):
        freq = xi.sum(axis=0)
        top6 = set(np.argsort(-freq)[:6] + 1)
        actual = set(np.where(yi >= 0.5)[0] + 1)
        hits.append(len(top6 & actual))
    return float(np.mean(hits))

# Load and prepare data
df = load_and_clean(CSV_PATH)
modern = filter_modern_era(df, n_num=N_NUM)

if USE_ORDERED:
    if AUGMENT_WITH_FEATURES:
        print("Using ORDERED + FEATURES encoding")
        data = np.stack(modern.apply(draw_to_enhanced_vector, axis=1).values)
        INPUT_DIM = 17
    else:
        print("Using ORDERED encoding")
        data = np.stack(modern.apply(draw_to_ordered_vector, axis=1).values)
        INPUT_DIM = 6
    OUTPUT_DIM = 6
else:
    print("Using ONE-HOT encoding")
    data = np.stack(modern.apply(draw_to_onehot, axis=1).values)
    INPUT_DIM = N_NUM
    OUTPUT_DIM = N_NUM

X, y = make_sequences(data, lookback=LOOKBACK)

split = int((1.0 - VAL_RATIO) * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

if USE_ORDERED and AUGMENT_WITH_FEATURES:
    y_train = y_train[:, :6]
    y_val = y_val[:, :6]

print(f"Modern draws: {len(modern)} | Sequences: {len(X)} | Train: {len(X_train)} | Val: {len(X_val)}")
print(f"Input shape: {X_train.shape}, Output shape: {y_train.shape}")

# Build model
if USE_ORDERED:
    inputs = layers.Input(shape=(LOOKBACK, INPUT_DIM))
    
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    
    if USE_ATTENTION:
        attention = layers.Dense(1, activation='tanh')(x)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(128)(attention)
        attention = layers.Permute([2, 1])(attention)
        x_attended = layers.Multiply()([x, attention])
        x = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(x_attended)
    else:
        x = layers.LSTM(64)(x)
    
    if USE_RESIDUAL:
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        shortcut = x
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Add()([x, shortcut])
        x = layers.Dropout(0.2)(x)
    else:
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
    
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(6, activation="sigmoid")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    def diverse_loss(y_true, y_pred):
        mse = tf.keras.losses.mse(y_true, y_pred)
        position_means = tf.constant([(8.08-1)/55, (15.98-1)/55, (24.41-1)/55, (32.59-1)/55, (40.67-1)/55, (49.05-1)/55], dtype=tf.float32)
        mean_penalty = tf.reduce_mean(tf.square(y_pred - position_means))
        pred_var = tf.math.reduce_variance(y_pred, axis=1)
        diversity_bonus = -0.1 * tf.reduce_mean(pred_var)
        return mse + 0.5 * mean_penalty + diversity_bonus
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=diverse_loss,
        metrics=["mae"]
    )
else:
    model = keras.Sequential([
        layers.Input(shape=(LOOKBACK, N_NUM)),
        layers.LSTM(64),
        layers.Dense(N_NUM, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")

callbacks = [
    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
    keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    verbose=1,
    callbacks=callbacks
)

# Evaluate model performance
if USE_ORDERED:
    predictions = model.predict(X_val, verbose=0)
    mae_per_position = np.mean(np.abs(predictions - y_val), axis=0) * (N_NUM - 1)
    overall_mae = np.mean(mae_per_position)
    
    print("\nValidation Results (MAE per position):")
    for i, mae in enumerate(mae_per_position, 1):
        print(f"  R{i}: {mae:.2f} numbers off on average")
    print(f"  Overall MAE: {overall_mae:.2f}")
    
    if len(X) > 0:
        last_seq = X[-1][None, ...]
        pred = model.predict(last_seq, verbose=0)[0]
        
        noise_scale = 0.05
        pred_with_noise = pred + np.random.normal(0, noise_scale, pred.shape)
        pred_with_noise = np.clip(pred_with_noise, 0, 1)
        
        predicted_numbers = ordered_to_numbers(pred_with_noise)
        predicted_numbers = np.clip(predicted_numbers, 1, N_NUM)
        predicted_numbers = np.sort(np.unique(predicted_numbers))
        
        if len(predicted_numbers) < 6:
            recent_draws = modern.tail(100)[MAIN_COLS].values.flatten()
            unique_recent, counts_recent = np.unique(recent_draws, return_counts=True)
            
            probs = np.zeros(N_NUM)
            for num, count in zip(unique_recent, counts_recent):
                if 1 <= num <= N_NUM:
                    probs[num-1] = count
            probs = probs / np.sum(probs) if np.sum(probs) > 0 else np.ones(N_NUM) / N_NUM
            
            all_nums = set(range(1, N_NUM + 1))
            missing = sorted(all_nums - set(predicted_numbers))
            
            missing_probs = [probs[num-1] for num in missing]
            missing_probs = np.array(missing_probs)
            if np.sum(missing_probs) > 0:
                missing_probs = missing_probs / np.sum(missing_probs)
                needed = 6 - len(predicted_numbers)
                additional = np.random.choice(missing, size=min(needed, len(missing)), 
                                            replace=False, p=missing_probs)
                predicted_numbers = np.concatenate([predicted_numbers, additional])
            else:
                predicted_numbers = np.concatenate([predicted_numbers, missing[:6-len(predicted_numbers)]])
        
        final_prediction = sorted(predicted_numbers[:6])
        print(f"\nModel's ordered prediction for next draw: {final_prediction}")
else:
    lstm_hits = eval_hits_top6(model, X_val, y_val)
    rand_hits  = baseline_random(y_val)
    freq_hits  = baseline_frequency(X_val, y_val)
    
    print("\nValidation Results (average matches per draw):")
    print(f"  LSTM        : {lstm_hits:.4f}")
    print(f"  Random      : {rand_hits:.4f}")
    print(f"  Frequency   : {freq_hits:.4f}")
    
    if len(X) > 0:
        last_seq = X[-1][None, ...]
        probs = model.predict(last_seq, verbose=0)[0]
        top6 = topk_from_probs(probs, 6)
        print(f"\nModel's top-6 prediction for next draw: {sorted(top6)}")