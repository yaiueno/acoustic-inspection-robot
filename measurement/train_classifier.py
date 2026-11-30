"""
Piezo Impact Classifier: Desk vs Finger Tap
scikit-learn を用いたピエゾ衝突波形分類学習スクリプト
"""

import os
import glob
import numpy as np
import scipy.signal as signal
from sklearn.model_selection import StratifiedKFold, cross_val_score, LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "model_desk_vs_finger.joblib")


def extract_features_from_raw(time_axis, raw_v):
    """時間軸と電圧配列から、多次元の物理・形状・音響特徴量を抽出"""
    n = len(raw_v)
    fs = 1.0 / (time_axis[1] - time_axis[0])

    # 1. 物理・振幅特徴量
    v_max = np.max(raw_v)
    v_min = np.min(raw_v)
    v_pp = v_max - v_min
    rms = np.sqrt(np.mean(raw_v ** 2))
    energy = np.sum(raw_v ** 2)

    # 2. 立ち上がり・接触時間
    peak_idx = np.argmax(np.abs(raw_v))
    peak_val = np.abs(raw_v[peak_idx])

    # 10% - 90% Rise Time
    th_low = 0.1 * peak_val
    th_high = 0.9 * peak_val
    pre = np.abs(raw_v[:peak_idx])
    if len(pre) > 0 and np.any(pre >= th_high) and np.any(pre >= th_low):
        idx_low = np.where(pre >= th_low)[0][0]
        idx_high = np.where(pre >= th_high)[0][0]
        rise_time = (time_axis[idx_high] - time_axis[idx_low]) * 1e6  # us
    else:
        rise_time = 0.0

    # 3. 減衰時間 (Decay Time)
    post = np.abs(raw_v[peak_idx:])
    above = np.where(post >= 0.1 * peak_val)[0]
    if len(above) > 0:
        decay_time = (time_axis[peak_idx + above[-1]] - time_axis[peak_idx]) * 1e3  # ms
    else:
        decay_time = 0.0

    # 4. 正規化波形 (打撃力の強弱ブレを排除した波形形状評価)
    v_norm = raw_v / (peak_val + 1e-6)
    kurtosis = float(np.mean(v_norm ** 4) / ((np.mean(v_norm ** 2) + 1e-6) ** 2))  # 尖度
    skewness = float(np.mean(v_norm ** 3) / ((np.mean(v_norm ** 2) + 1e-6) ** 1.5))  # 歪度

    # 5. FFT & スペクトル特徴量
    window = np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(raw_v * window))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    mask = freqs > 50
    f_sub = freqs[mask]
    fft_sub = fft_vals[mask]
    total_fft_power = np.sum(fft_sub) + 1e-9

    spectral_centroid = np.sum(f_sub * fft_sub) / total_fft_power
    spectral_spread = np.sqrt(np.sum(((f_sub - spectral_centroid) ** 2) * fft_sub) / total_fft_power)

    # 帯域比率
    b1_ratio = np.sum(fft_sub[f_sub < 500]) / total_fft_power
    b2_ratio = np.sum(fft_sub[(f_sub >= 500) & (f_sub < 2000)]) / total_fft_power
    b3_ratio = np.sum(fft_sub[(f_sub >= 2000) & (f_sub < 10000)]) / total_fft_power
    b4_ratio = np.sum(fft_sub[f_sub >= 10000]) / total_fft_power

    feature_vec = [
        v_pp,
        rms,
        energy,
        rise_time,
        decay_time,
        kurtosis,
        skewness,
        spectral_centroid,
        spectral_spread,
        b1_ratio,
        b2_ratio,
        b3_ratio,
        b4_ratio,
    ]
    return np.array(feature_vec, dtype=np.float64)


def extract_features_from_csv(csv_path):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    return extract_features_from_raw(data[:, 0], data[:, 1])


FEATURE_NAMES = [
    "Vpp [V]",
    "RMS [V]",
    "Energy",
    "Rise Time [us]",
    "Decay Time [ms]",
    "Kurtosis (尖度)",
    "Skewness (歪度)",
    "Spectral Centroid [Hz]",
    "Spectral Spread [Hz]",
    "Band 50-500Hz Ratio",
    "Band 500-2kHz Ratio",
    "Band 2k-10kHz Ratio",
    "Band >10kHz Ratio",
]


def load_dataset():
    desk_files = sorted(glob.glob(os.path.join(DATA_DIR, "desk_*.csv")))
    finger_files = sorted(glob.glob(os.path.join(DATA_DIR, "finger_tap_*.csv")))

    print(f"データセット読み込み中...")
    print(f"・デスク (desk): {len(desk_files)} 件")
    print(f"・フィンガータップ (finger_tap): {len(finger_files)} 件")

    X, y = [], []
    for f in desk_files:
        X.append(extract_features_from_csv(f))
        y.append("desk")

    for f in finger_files:
        X.append(extract_features_from_csv(f))
        y.append("finger_tap")

    return np.array(X), np.array(y)


def train_and_evaluate():
    X, y = load_dataset()
    if len(X) < 6:
        print("エラー: 学習データが不足しています。")
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)

    loo = LeaveOneOut()
    scores_rf = cross_val_score(rf, X_scaled, y, cv=loo)
    scores_svm = cross_val_score(svm, X_scaled, y, cv=loo)

    print("\n=======================================================")
    print(f"【交差検証結果 (LOOCV: 全{len(y)}サンプルで未知データ検証)】")
    print(f"・Random Forest 正解率: {scores_rf.mean() * 100:.1f}% ({int(scores_rf.sum())}/{len(y)} 正解)")
    print(f"・SVM (RBF)   正解率: {scores_svm.mean() * 100:.1f}% ({int(scores_svm.sum())}/{len(y)} 正解)")
    print("=======================================================\n")

    rf.fit(X_scaled, y)
    svm.fit(X_scaled, y)

    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("【どの特徴量が『デスク vs 指』の識別に効いたか？ (Top 6)】")
    for rank, idx in enumerate(indices[:6], 1):
        print(f"  {rank}. {FEATURE_NAMES[idx]:24s}: 重要度 {importances[idx] * 100:5.2f}%")

    preds = rf.predict(X_scaled)
    print("\n【混同行列 (Confusion Matrix)】")
    classes = sorted(list(set(y)))
    cm = confusion_matrix(y, preds, labels=classes)
    print(f"               予測: {classes[0]:8s}  予測: {classes[1]:8s}")
    print(f"正解: {classes[0]:8s}       {cm[0, 0]:4d}            {cm[0, 1]:4d}")
    print(f"正解: {classes[1]:8s}       {cm[1, 0]:4d}            {cm[1, 1]:4d}")

    model_bundle = {
        "scaler": scaler,
        "rf_model": rf,
        "svm_model": svm,
        "classes": classes,
        "feature_names": FEATURE_NAMES,
    }
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\n[保存完了] 学習済みモデルを保存しました: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
