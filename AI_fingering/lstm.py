import os
import glob
import re
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 1. 工具函式
# ==========================================
def note_to_midi(note_str):
    if pd.isna(note_str):
        return 0
    pitch_map = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    match = re.match(r"([A-G])([#b]*)(-?\d+)", str(note_str))
    if not match:
        return 0
    note_name, accidentals, octave = match.groups()
    midi = pitch_map[note_name]
    midi += accidentals.count('#')
    midi -= accidentals.count('b')
    midi += (int(octave) + 1) * 12
    return midi


def parse_pig_txt(file_path):
    """讀取資料並排序，讓同時刻的和弦以音高由低到高排序。"""
    column_names = [
        'note_id', 'onset_time', 'offset_time', 'spelled_pitch',
        'onset_vel', 'offset_vel', 'channel', 'finger_number'
    ]
    try:
        df = pd.read_csv(file_path, sep=r'\s+', names=column_names, comment='//', engine='python')
        df['finger_number'] = df['finger_number'].astype(str).apply(lambda x: x.split('_')[0])
        df = df[df['finger_number'].apply(lambda x: x.lstrip('-').isdigit())]
        df['finger_number'] = df['finger_number'].astype(int)

        df['temp_midi'] = df['spelled_pitch'].apply(note_to_midi)
        df = df.sort_values(by=['onset_time', 'temp_midi'], ascending=[True, True])
        return df
    except Exception:
        return None


def build_sequences(df, hand_channel, window_radius=5):
    """以當前音符為中心，取前後各 5 個音符的 pitch 視窗。"""
    df_hand = df[df['channel'] == hand_channel]
    if len(df_hand) <= window_radius * 2:
        return [], []

    pitches = df_hand['temp_midi'].values.astype(np.float32)
    labels = df_hand['finger_number'].abs().values - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    pitches = pitches[valid_mask]
    labels = labels[valid_mask]

    all_X, all_y = [], []
    for i in range(window_radius, len(pitches) - window_radius):
        window = pitches[i - window_radius:i + window_radius + 1]
        all_X.append(window)
        all_y.append(labels[i])

    return all_X, all_y


def collect_data(file_list, hand_channel, window_radius=5):
    all_X, all_y = [], []
    for file_path in file_list:
        df = parse_pig_txt(file_path)
        if df is None:
            continue
        X, y = build_sequences(df, hand_channel, window_radius=window_radius)
        all_X.extend(X)
        all_y.extend(y)

    X_arr = np.array(all_X, dtype=np.float32)
    y_arr = np.array(all_y, dtype=np.int64)
    if len(X_arr) > 0:
        X_arr = X_arr.reshape((-1, window_radius * 2 + 1, 1))
    return X_arr, y_arr


def build_lstm_model(input_shape):
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(LSTM(32, return_sequences=True))
    model.add(LSTM(32, return_sequences=True))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dense(5, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def save_confusion_matrix(cm, labels, title, output_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap='Oranges')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)

    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_sum[cm_sum == 0] = 1
    cm_norm = cm.astype(np.float32) / cm_sum

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f"{cm_norm[i, j]:.1%}",
                     ha="center", va="center",
                     color="white" if cm_norm[i, j] > 0.5 else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ==========================================
# 2. 資料準備
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_lstm_all")
os.makedirs(checkpoint_dir, exist_ok=True)
output_dir = os.path.join(os.getcwd(), "outputs_lstm_all")
os.makedirs(output_dir, exist_ok=True)

WINDOW_RADIUS = 5

train_ids = set(range(31, 151))  # Miscellaneous 子集 (120 首)
test_ids_map = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}

all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
train_files = []
test_files_map = {k: [] for k in test_ids_map.keys()}

for file_path in all_files:
    file_name = os.path.basename(file_path)
    try:
        piece_id = int(file_name.split('-')[0])
    except (ValueError, IndexError):
        continue

    if piece_id in train_ids:
        train_files.append(file_path)
    else:
        for composer, ids in test_ids_map.items():
            if piece_id in ids:
                test_files_map[composer].append(file_path)
                break


# ==========================================
# 3. 右手 / 左手 分開訓練與測試
# ==========================================
hand_map = {"RH": 0, "LH": 1}
for hand_name, hand_channel in hand_map.items():
    print("\n==============================")
    print(f"🎹 開始訓練 {hand_name} (單次訓練，使用所有訓練資料)")

    X_train, y_train = collect_data(train_files, hand_channel, window_radius=WINDOW_RADIUS)
    print(f"✅ {hand_name} 訓練資料形狀: {X_train.shape}")

    if len(X_train) == 0:
        print(f"⚠️ {hand_name} 訓練資料不足，略過。")
        continue

    model = build_lstm_model(input_shape=(WINDOW_RADIUS * 2 + 1, 1))
    checkpoint_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_lstm.weights.h5")

    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
    ]

    model.fit(
        X_train, y_train,
        epochs=60,
        batch_size=3,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)

    results_rows = []
    print(f"\n🧪 {hand_name} 測試結果 (Bach/Mozart/Chopin)")
    for composer, files in test_files_map.items():
        X_test, y_test = collect_data(files, hand_channel, window_radius=WINDOW_RADIUS)
        if len(X_test) == 0:
            print(f"{composer}: ⚠️ 無測試資料")
            continue

        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"{composer}: accuracy={acc:.4f} (samples={len(X_test)})")

        y_pred_prob = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)
        cm = confusion_matrix(y_test, y_pred)
        acc_by_finger = cm.diagonal() / cm.sum(axis=1)
        fingers = ['1', '2', '3', '4', '5']
        print("各手指準確率:", ", ".join([f"{f}:{a:.2%}" for f, a in zip(fingers, acc_by_finger)]))

        cm_path = os.path.join(
            output_dir,
            f"{hand_name.lower()}_{composer.lower()}_confusion_matrix.png"
        )
        save_confusion_matrix(
            cm,
            labels=fingers,
            title=f"{hand_name} - {composer} Confusion Matrix",
            output_path=cm_path
        )

        results_rows.append({
            "hand": hand_name,
            "composer": composer,
            "loss": float(loss),
            "accuracy": float(acc),
            "samples": int(len(X_test)),
            "acc_finger_1": float(acc_by_finger[0]) if len(acc_by_finger) > 0 else 0.0,
            "acc_finger_2": float(acc_by_finger[1]) if len(acc_by_finger) > 1 else 0.0,
            "acc_finger_3": float(acc_by_finger[2]) if len(acc_by_finger) > 2 else 0.0,
            "acc_finger_4": float(acc_by_finger[3]) if len(acc_by_finger) > 3 else 0.0,
            "acc_finger_5": float(acc_by_finger[4]) if len(acc_by_finger) > 4 else 0.0,
            "confusion_matrix_path": cm_path
        })

    model_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_lstm_full.keras")
    model.save(model_path)

    if results_rows:
        results_df = pd.DataFrame(results_rows)
        results_csv = os.path.join(output_dir, f"{hand_name.lower()}_test_results.csv")
        results_df.to_csv(results_csv, index=False)
        print(f"✅ {hand_name} 結果已存檔: {results_csv}")
        print(f"✅ {hand_name} 模型已存檔: {model_path}")
