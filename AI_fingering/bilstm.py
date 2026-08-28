import os
import glob
import re
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input, Bidirectional, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# 設定環境
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 1. 工具函式與特徵工程優化
# ==========================================
def is_black_key(midi_note):
    """判斷是否為黑鍵：C#, D#, F#, G#, A# (MIDI % 12 落在 1, 3, 6, 8, 10)"""
    return 1 if (int(midi_note) % 12) in [1, 3, 6, 8, 10] else 0

def note_to_midi(note_str):
    if pd.isna(note_str): return 0
    pitch_map = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    match = re.match(r"([A-G])([#b]*)(-?\d+)", str(note_str))
    if not match: return 0
    note_name, accidentals, octave = match.groups()
    midi = pitch_map[note_name] + accidentals.count("#") - accidentals.count("b")
    midi += (int(octave) + 1) * 12
    return midi

def parse_pig_txt(file_path):
    column_names = ["note_id", "onset_time", "offset_time", "spelled_pitch", "onset_vel", "offset_vel", "channel", "finger_number"]
    try:
        df = pd.read_csv(file_path, sep=r"\s+", names=column_names, comment="//", engine="python")
        df["finger_number"] = df["finger_number"].astype(str).apply(lambda x: x.split("_")[0])
        df = df[df["finger_number"].apply(lambda x: x.lstrip("-").isdigit())]
        df["finger_number"] = df["finger_number"].astype(int)
        df["temp_midi"] = df["spelled_pitch"].apply(note_to_midi)
        
        # 排序
        df = df.sort_values(by=["onset_time", "temp_midi"]).reset_index(drop=True)
        return df
    except Exception as e:
        print(f"解析錯誤 {file_path}: {e}")
        return None

def build_sequences(df, hand_channel, window_radius=7):
    df_hand = df[df["channel"] == hand_channel].copy()
    if len(df_hand) <= window_radius * 2:
        return [], []

    # --- 特徵提取 ---
    midis = df_hand["temp_midi"].values.astype(np.float32)
    pitches = (midis - 60.0) / 12.0 # 正規化
    intervals = np.diff(midis, prepend=midis[0]) / 12.0
    
    # 時間特徵 (IOI)
    onsets = df_hand["onset_time"].values
    ioi = np.log1p(np.diff(onsets, prepend=onsets[0]).astype(np.float32))
    
    # 黑白鍵特徵 (0 或 1)
    black_keys = np.array([is_black_key(m) for m in midis], dtype=np.float32)

    # 合併為 4 個特徵
    features = np.stack([pitches, intervals, ioi, black_keys], axis=1)
    
    # 指法標籤 (1~5 轉為 0~4)
    labels = df_hand["finger_number"].abs().values - 1
    valid_mask = (labels >= 0) & (labels <= 4)
    features = features[valid_mask]
    labels = labels[valid_mask]

    all_X, all_y = [], []
    for i in range(window_radius, len(features) - window_radius):
        window = features[i - window_radius : i + window_radius + 1]
        all_X.append(window)
        all_y.append(labels[i])

    return all_X, all_y

def collect_data(file_list, hand_channel, window_radius=7):
    all_X, all_y = [], []
    for file_path in file_list:
        df = parse_pig_txt(file_path)
        if df is None: continue
        X, y = build_sequences(df, hand_channel, window_radius=window_radius)
        all_X.extend(X)
        all_y.extend(y)
    return np.array(all_X, dtype=np.float32), np.array(all_y, dtype=np.int64)

# ==========================================
# 2. 模型架構與 Debug 分析工具
# ==========================================
def build_improved_bilstm(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        Bidirectional(LSTM(128, return_sequences=True)),
        BatchNormalization(),
        Dropout(0.4),
        
        Bidirectional(LSTM(64, return_sequences=False)),
        BatchNormalization(),
        Dropout(0.4),
        
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(5, activation="softmax")
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def analyze_results(y_true, y_pred, hand_name):
    """繪製混淆矩陣與列印分類報告"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', 
                xticklabels=[1, 2, 3, 4, 5], yticklabels=[1, 2, 3, 4, 5])
    plt.title(f'Confusion Matrix - {hand_name}')
    plt.xlabel('Predicted Finger')
    plt.ylabel('Actual Finger')
    plt.show()
    
    print(f"\n===== {hand_name} 詳細分類報告 =====")
    print(classification_report(y_true, y_pred, target_names=['F1', 'F2', 'F3', 'F4', 'F5']))

# ==========================================
# 3. 主程序執行
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = "checkpoints_optimized"
os.makedirs(checkpoint_dir, exist_ok=True)

WINDOW_RADIUS = 7 # 視窗半徑 (總長度 15)
train_ids, test_ids = set(range(1, 121)), set(range(121, 151))

all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
train_files = [f for f in all_files if int(os.path.basename(f).split("-")[0]) in train_ids]
test_files = [f for f in all_files if int(os.path.basename(f).split("-")[0]) in test_ids]

hand_map = {"RH": 0, "LH": 1}

for hand_name, hand_channel in hand_map.items():
    print(f"\n>>> 正在準備 {hand_name} 手資料...")
    X_train, y_train = collect_data(train_files, hand_channel, WINDOW_RADIUS)
    X_test, y_test = collect_data(test_files, hand_channel, WINDOW_RADIUS)

    if len(X_train) == 0: 
        print(f"警告: {hand_name} 訓練資料為空，跳過。")
        continue

    # 類別權重
    cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict = dict(enumerate(cw))

    model = build_improved_bilstm(input_shape=(WINDOW_RADIUS * 2 + 1, 4)) # 現在有 4 個特徵
    
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        ModelCheckpoint(os.path.join(checkpoint_dir, f"{hand_name}_best.keras"), save_best_only=True, save_weights_only=False),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.00001, verbose=1)
    ]

    print(f"開始訓練 {hand_name}... 樣本數: {len(X_train)}")
    history = model.fit(
        X_train, y_train, 
        epochs=80, 
        batch_size=64, 
        validation_split=0.15, 
        class_weight=cw_dict,
        callbacks=callbacks, 
        verbose=1
    )

    # 測試與診斷
    if len(X_test) > 0:
        y_pred_prob = model.predict(X_test)
        y_pred = np.argmax(y_pred_prob, axis=1)
        
        # 顯示準確率
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"\n[結果] {hand_name} 測試準確率: {acc:.4f}")
        
        # 啟動 Debug 分析圖表
        analyze_results(y_test, y_pred, hand_name)

    model.save(os.path.join(checkpoint_dir, f"{hand_name}_final.keras"))
    print(f"[INFO] 模型已儲存：{hand_name}_final.keras")

print("\n所有工作已完成！")