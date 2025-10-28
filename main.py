import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configuration
CSV_PATH = "Melate.csv"
N_NUM = 56
MAIN_COLS = ["R1","R2","R3","R4","R5","R6"]
LOOKBACK = 50
VAL_RATIO = 0.2
RANDOM_SEED = 42

# Improvements
USE_ORDERED = True  # Use ordered encoding (preserves position info)
USE_ATTENTION = True  # Add attention mechanism to focus on recent draws
USE_RESIDUAL = True  # Add skip connections for better gradient flow
AUGMENT_WITH_FEATURES = True  # Add engineered features (trends, gaps, etc.)

tf.keras.utils.set_random_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load CSV data and prepare it for processing."""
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
    """Find the start of the modern era (1..56 range) by detecting when numbers 54-56 first appear."""
    for i in range(len(df)):
        lo = max(0, i - past_window)
        hist_vals = df.iloc[lo:i][main_cols].to_numpy().ravel()
        if len(hist_vals) == 0:
            continue
        if window_contains_high_set(hist_vals, high_set=high_set):
            return i
    # Fallback to 2015 if not detected
    fallback = pd.Timestamp("2015-01-01")
    idx = int(df.index[df["FECHA"] >= fallback][0]) if (df["FECHA"] >= fallback).any() else 0
    return idx

def filter_modern_era(df: pd.DataFrame, n_num=56) -> pd.DataFrame:
    """Filter data to only include draws from the modern era (1..56 range)."""
    start_idx = find_modern_start_index(df)
    modern = df.iloc[start_idx:].copy()
    mask_le_n = (modern[MAIN_COLS] <= n_num).all(axis=1)
    modern = modern[mask_le_n].reset_index(drop=True)
    return modern

def draw_to_onehot(row, n=N_NUM):
    """Convert a draw row to one-hot encoding (set-based, ignores position)."""
    v = np.zeros(n, dtype=np.float32)
    for c in MAIN_COLS:
        v[int(row[c]) - 1] = 1.0
    return v

def draw_to_ordered_vector(row, n=N_NUM):
    """Convert a draw row to ordered vector (preserves R1 < R2 < ... < R6 position info)."""
    v = np.zeros(6, dtype=np.float32)
    for i, c in enumerate(MAIN_COLS):
        v[i] = (float(row[c]) - 1) / (n - 1)  # Normalize to [0,1] range
    return v

def compute_features(row, prev_row=None):
    """Compute engineered features from a draw."""
    features = []
    
    # Gaps between consecutive numbers
    nums = [row[c] for c in MAIN_COLS]
    gaps = [nums[i+1] - nums[i] for i in range(5)]
    features.extend([g / (N_NUM - 1) for g in gaps])  # 5 features
    
    # Distribution metrics
    features.append(np.std(nums) / (N_NUM - 1))  # spread
    features.append((np.mean(nums) - 1) / (N_NUM - 1))  # center (normalized from [1,N] to [0,1])
    
    # Low/mid/high count
    low = sum(1 for n in nums if n <= 18)
    mid = sum(1 for n in nums if 19 <= n <= 38)
    high = sum(1 for n in nums if n >= 39)
    features.extend([low/6, mid/6, high/6])  # 3 features
    
    # Even/odd count
    even = sum(1 for n in nums if n % 2 == 0)
    features.append(even / 6)  # 1 feature
    
    return np.array(features, dtype=np.float32)  # 11 features total

def draw_to_enhanced_vector(row, prev_row=None):
    """Combine ordered values with engineered features."""
    ordered = draw_to_ordered_vector(row)
    if AUGMENT_WITH_FEATURES:
        features = compute_features(row, prev_row)
        return np.concatenate([ordered, features])
    return ordered

def make_sequences(data: np.ndarray, lookback=LOOKBACK):
    """Create sequences for time-series training (X=history, y=next draw)."""
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def topk_from_probs(p, k=6):
    """Extract top-k numbers from probability distribution."""
    return np.argsort(-p)[:k] + 1

def ordered_to_numbers(ordered_vector, n=N_NUM):
    """Convert normalized ordered vector back to actual numbers."""
    # Convert from [0,1] back to [1, n] range
    return np.round(ordered_vector * (n - 1) + 1).astype(int)

def eval_hits_top6(model, X_eval, y_eval) -> float:
    """Evaluate model by counting average matches between predicted and actual top-6 numbers."""
    hits = []
    for xi, yi in zip(X_eval, y_eval):
        probs = model.predict(xi[None, ...], verbose=0)[0]
        pick = set(topk_from_probs(probs, 6))
        actual = set(np.where(yi >= 0.5)[0] + 1)
        hits.append(len(pick & actual))
    return float(np.mean(hits))

def baseline_random(y_eval, n=N_NUM, rng=None) -> float:
    """Baseline: pick 6 random numbers."""
    rng = rng or np.random.default_rng(RANDOM_SEED)
    numbers = np.arange(1, n + 1)
    hits = []
    for yi in y_eval:
        actual = set(np.where(yi >= 0.5)[0] + 1)
        pick = set(rng.choice(numbers, size=6, replace=False))
        hits.append(len(pick & actual))
    return float(np.mean(hits))

def baseline_frequency(X_eval, y_eval) -> float:
    """Baseline: pick most frequent numbers from recent history."""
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
        print("Using ORDERED + FEATURES encoding (position + engineered features)")
        data = np.stack(modern.apply(draw_to_enhanced_vector, axis=1).values)
        INPUT_DIM = 17  # 6 ordered + 11 features
    else:
        print("Using ORDERED encoding (preserves R1 < R2 < ... < R6 position)")
        data = np.stack(modern.apply(draw_to_ordered_vector, axis=1).values)
        INPUT_DIM = 6
    OUTPUT_DIM = 6  # Predict 6 ordered values
else:
    print("Using ONE-HOT encoding (set-based, ignores position)")
    data = np.stack(modern.apply(draw_to_onehot, axis=1).values)
    INPUT_DIM = N_NUM
    OUTPUT_DIM = N_NUM

X, y = make_sequences(data, lookback=LOOKBACK)

# Split into train/validation sets (temporal split)
split = int((1.0 - VAL_RATIO) * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# Extract only ordered values for y (first 6 dimensions)
if USE_ORDERED and AUGMENT_WITH_FEATURES:
    y_train = y_train[:, :6]
    y_val = y_val[:, :6]

print(f"Modern draws: {len(modern)} | Sequences: {len(X)} | Train: {len(X_train)} | Val: {len(X_val)}")
print(f"Input shape: {X_train.shape}, Output shape: {y_train.shape}")

# Build improved LSTM model
if USE_ORDERED:
    inputs = layers.Input(shape=(LOOKBACK, INPUT_DIM))
    
    # First LSTM layer
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    
    if USE_ATTENTION:
        # Attention mechanism: learn which past draws are most important
        attention = layers.Dense(1, activation='tanh')(x)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(128)(attention)
        attention = layers.Permute([2, 1])(attention)
        x_attended = layers.Multiply()([x, attention])
        x = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(x_attended)
    else:
        x = layers.LSTM(64)(x)
    
    # Dense layers with residual connection
    if USE_RESIDUAL:
        x = layers.Dense(64, activation="relu")(x)
        shortcut = x
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Add()([x, shortcut])  # Residual connection
    else:
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
    
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(6, activation="sigmoid")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
else:
    # Model for set-based predictions (56 probabilities)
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
    # For ordered model, evaluate MAE (Mean Absolute Error) per position
    predictions = model.predict(X_val, verbose=0)
    mae_per_position = np.mean(np.abs(predictions - y_val), axis=0) * N_NUM
    overall_mae = np.mean(mae_per_position)
    
    print("\nValidation Results (MAE per position):")
    for i, mae in enumerate(mae_per_position, 1):
        print(f"  R{i}: {mae:.2f} numbers off on average")
    print(f"  Overall MAE: {overall_mae:.2f}")
    
    # Predict next draw
    if len(X) > 0:
        last_seq = X[-1][None, ...]
        pred = model.predict(last_seq, verbose=0)[0]
        predicted_numbers = ordered_to_numbers(pred)
        # Ensure sorted and valid
        predicted_numbers = np.clip(predicted_numbers, 1, N_NUM)
        predicted_numbers = np.sort(np.unique(predicted_numbers))
        if len(predicted_numbers) < 6:
            # If duplicates, fill with missing numbers
            all_nums = set(range(1, N_NUM + 1))
            missing = sorted(all_nums - set(predicted_numbers))
            predicted_numbers = np.concatenate([predicted_numbers, missing[:6-len(predicted_numbers)]])
        print(f"\nModel's ordered prediction for next draw: {sorted(predicted_numbers[:6])}")
else:
    # For one-hot model, use existing evaluation
    lstm_hits = eval_hits_top6(model, X_val, y_val)
    rand_hits  = baseline_random(y_val)
    freq_hits  = baseline_frequency(X_val, y_val)
    
    print("\nValidation Results (average matches per draw):")
    print(f"  LSTM        : {lstm_hits:.4f}")
    print(f"  Random      : {rand_hits:.4f}")
    print(f"  Frequency   : {freq_hits:.4f}")
    
    # Predict next draw
    if len(X) > 0:
        last_seq = X[-1][None, ...]
        probs = model.predict(last_seq, verbose=0)[0]
        top6 = topk_from_probs(probs, 6)
        print(f"\nModel's top-6 prediction for next draw: {sorted(top6)}")