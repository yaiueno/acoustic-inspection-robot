"""
WaveForms SDK (Analog Discovery 3) を用いたピエゾ素子打撃・接触波形キャプチャ＆解析スクリプト
"""

import sys
import os
import time
import ctypes
from ctypes import byref, c_int, c_byte, c_double, create_string_buffer
import numpy as np
import matplotlib.pyplot as plt

# WaveForms SDK インストールパスから dwfconstants を探索・インポート
wf_sdk_samples = r"C:\Program Files (x86)\Digilent\WaveFormsSDK\samples\py"
if os.path.exists(wf_sdk_samples) and wf_sdk_samples not in sys.path:
    sys.path.append(wf_sdk_samples)

try:
    from dwfconstants import *
except ImportError:
    # 最小限の定数フォールバック
    class DwfState:
        DwfStateReady = 1
        DwfStateArmed = 3
        DwfStateDone = 2
    trigsrcDetectorAnalogIn = c_byte(2)
    trigtypeEdge = c_int(0)
    filterDecimate = c_int(0)
    DwfTriggerSlopeRise = c_int(0)


def extract_features(time_axis, data, sampling_rate):
    """
    ピエゾ衝突波形から代表的な物理・音響特徴量を抽出
    """
    v_max = np.max(data)
    v_min = np.min(data)
    v_pp = v_max - v_min
    rms = np.sqrt(np.mean(data ** 2))
    energy = np.sum(data ** 2)

    # ピーク位置
    peak_idx = np.argmax(np.abs(data))
    peak_time = time_axis[peak_idx]

    # 立ち上がり時間 (10% - 90% rise time)
    threshold_low = 0.1 * np.abs(data[peak_idx])
    threshold_high = 0.9 * np.abs(data[peak_idx])
    pre_peak = np.abs(data[:peak_idx]) if peak_idx > 0 else np.array([])
    if len(pre_peak) > 0 and np.any(pre_peak >= threshold_high) and np.any(pre_peak >= threshold_low):
        idx_low = np.where(pre_peak >= threshold_low)[0][0]
        idx_high = np.where(pre_peak >= threshold_high)[0][0]
        rise_time = (time_axis[idx_high] - time_axis[idx_low]) * 1e6  # [us]
    else:
        rise_time = 0.0

    # 減衰時間 (Decay time: ピーク以降で振幅が最大値の 10% 以下に落ち着くまでの時間)
    post_peak = np.abs(data[peak_idx:])
    decay_threshold = 0.1 * np.abs(data[peak_idx])
    above_decay = np.where(post_peak >= decay_threshold)[0]
    if len(above_decay) > 0:
        decay_idx = peak_idx + above_decay[-1]
        decay_time = (time_axis[decay_idx] - peak_time) * 1e3  # [ms]
    else:
        decay_time = 0.0

    # FFT 解析
    n = len(data)
    # ハニング窓
    window = np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(data * window))
    freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate)

    # 支配的周波数 (Peak Frequency)
    # 直流成分 (DC, 0〜100Hz) を除外して探索
    valid_freq_idx = np.where(freqs > 100)[0]
    if len(valid_freq_idx) > 0:
        peak_freq_idx = valid_freq_idx[np.argmax(fft_vals[valid_freq_idx])]
        dominant_freq = freqs[peak_freq_idx]
    else:
        dominant_freq = 0.0

    # スペクトル重心 (Spectral Centroid: 音色・硬さの指標)
    if np.sum(fft_vals) > 0:
        spectral_centroid = np.sum(freqs * fft_vals) / np.sum(fft_vals)
    else:
        spectral_centroid = 0.0

    features = {
        "Vpp [V]": v_pp,
        "Vmax [V]": v_max,
        "Vmin [V]": v_min,
        "RMS [V]": rms,
        "Energy": energy,
        "Rise Time [us]": rise_time,
        "Decay Time [ms]": decay_time,
        "Dominant Freq [kHz]": dominant_freq / 1000.0,
        "Spectral Centroid [kHz]": spectral_centroid / 1000.0,
    }
    return features, freqs, fft_vals


def capture_impact(
    channel=0,             # 0 = Scope 1 (1+ / 1-), 1 = Scope 2 (2+ / 2-)
    sample_rate=1_000_000, # 1 MS/s
    buffer_size=8192,      # 8192サンプル (約8.19ms)
    trigger_level=0.2,     # トリガー閾値 [V] (ピエゾを叩いた時の立ち上がり)
    voltage_range=10.0,    # レンジ [V pk-pk] (±5V)
    trigger_pos_ratio=0.1, # バッファの10%位置にトリガーを配置 (打撃前後の比較)
    save_dir=None
):
    """
    Analog Discovery 3 からトリガー待機でピエゾ打撃波形をキャプチャし解析
    """
    if save_dir is None:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(save_dir, exist_ok=True)
    dwf = ctypes.cdll.dwf

    hdwf = c_int()
    print("=== Analog Discovery 3 に接続中... ===")
    dwf.FDwfDeviceOpen(c_int(-1), byref(hdwf))

    if hdwf.value == 0:
        szerr = create_string_buffer(512)
        dwf.FDwfGetLastErrorMsg(szerr)
        print(f"エラー: デバイスを開けませんでした: {szerr.value.decode()}")
        return

    try:
        print("オシロスコープ設定中...")
        dwf.FDwfDeviceAutoConfigureSet(hdwf, c_int(0))

        # チャンネル設定 (1: Enable, 0: Disable)
        dwf.FDwfAnalogInChannelEnableSet(hdwf, c_int(channel), c_int(1))
        dwf.FDwfAnalogInChannelRangeSet(hdwf, c_int(channel), c_double(voltage_range))
        dwf.FDwfAnalogInChannelFilterSet(hdwf, c_int(channel), filterDecimate)

        # サンプリングレートとバッファサイズ
        dwf.FDwfAnalogInFrequencySet(hdwf, c_double(sample_rate))
        dwf.FDwfAnalogInBufferSizeSet(hdwf, c_int(buffer_size))

        # トリガー設定 (打撃検知用)
        # トリガー位置: バッファ先頭からどれくらい前を記録するか (秒)
        # trigger_pos_ratio = 0.1 の場合、打撃前の10%を記録
        record_duration = buffer_size / sample_rate
        trig_pos = (0.5 - trigger_pos_ratio) * record_duration
        dwf.FDwfAnalogInTriggerPositionSet(hdwf, c_double(trig_pos))

        # トリガーソース: アナログ入力
        dwf.FDwfAnalogInTriggerSourceSet(hdwf, trigsrcDetectorAnalogIn)
        dwf.FDwfAnalogInTriggerTypeSet(hdwf, trigtypeEdge)
        dwf.FDwfAnalogInTriggerChannelSet(hdwf, c_int(channel))
        dwf.FDwfAnalogInTriggerLevelSet(hdwf, c_double(trigger_level))
        dwf.FDwfAnalogInTriggerConditionSet(hdwf, DwfTriggerSlopeRise)
        dwf.FDwfAnalogInTriggerAutoTimeoutSet(hdwf, c_double(0)) # タイムアウト無効 (打撃まで永久待機)

        dwf.FDwfAnalogInConfigure(hdwf, c_int(1), c_int(0))
        time.sleep(1.0) # オフセット安定待ち

        print("--------------------------------------------------")
        print(f"オシロスコープ待機中 (Ch {channel + 1})...")
        print(f"・トリガー閾値: {trigger_level} V (立ち上がり)")
        print(f"・サンプリング周波数: {sample_rate / 1e6:.2f} MS/s, バッファ長: {buffer_size} 点 ({record_duration*1000:.2f} ms)")
        print(">>> ピエゾ素子を叩く / 物体を接触させてください... <<<")
        print("--------------------------------------------------")

        # キャプチャ開始
        dwf.FDwfAnalogInConfigure(hdwf, c_int(0), c_int(1))

        sts = c_byte()
        while True:
            dwf.FDwfAnalogInStatus(hdwf, c_int(1), byref(sts))
            # DwfStateDone = 2
            if sts.value == 2:
                break
            time.sleep(0.01)

        print("\n打撃を検知しました！ データ取得中...")
        samples = (c_double * buffer_size)()
        dwf.FDwfAnalogInStatusData(hdwf, c_int(channel), samples, c_int(buffer_size))

        data = np.fromiter(samples, dtype=np.float64)
        time_axis = (np.arange(buffer_size) - (buffer_size * trigger_pos_ratio)) / sample_rate

        # 特徴量抽出
        features, freqs, fft_vals = extract_features(time_axis, data, sample_rate)

        print("\n=== 特徴量抽出結果 ===")
        for k, v in features.items():
            print(f"  {k:25s}: {v:10.4f}")

        # プロット作成
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

        # 時間波形
        ax1.plot(time_axis * 1000, data, color='tab:blue', lw=1.2, label='Piezo Signal')
        ax1.axhline(trigger_level, color='tab:red', linestyle='--', alpha=0.7, label=f'Trigger Level ({trigger_level}V)')
        ax1.set_xlabel('Time [ms]')
        ax1.set_ylabel('Voltage [V]')
        ax1.set_title(f'Piezo Impact Waveform (Ch{channel + 1}) - Vpp: {features["Vpp [V]"]:.3f}V')
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='upper right')

        # 周波数スペクトル (0〜100kHzまで表示)
        max_plot_freq = min(sample_rate / 2, 100_000)
        mask = (freqs <= max_plot_freq)
        ax2.plot(freqs[mask] / 1000, fft_vals[mask], color='tab:orange', lw=1.2)
        ax2.axvline(features["Dominant Freq [kHz]"], color='tab:green', linestyle='--',
                    label=f'Dominant Freq: {features["Dominant Freq [kHz]"]:.2f} kHz')
        ax2.axvline(features["Spectral Centroid [kHz]"], color='tab:purple', linestyle=':',
                    label=f'Spectral Centroid: {features["Spectral Centroid [kHz]"]:.2f} kHz')
        ax2.set_xlabel('Frequency [kHz]')
        ax2.set_ylabel('Amplitude (a.u.)')
        ax2.set_title('Frequency Spectrum (FFT)')
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend(loc='upper right')

        plt.tight_layout()

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(save_dir, f"impact_{timestamp}.png")
        csv_path = os.path.join(save_dir, f"impact_{timestamp}.csv")

        plt.savefig(img_path, dpi=150)
        print(f"\n[保存完了]")
        print(f"・波形画像: {img_path}")

        # CSV保存
        np.savetxt(csv_path, np.column_stack([time_axis, data]), delimiter=',',
                   header='Time_s,Voltage_V', comments='')
        print(f"・生データCSV: {csv_path}")

        plt.show()

    finally:
        print("デバイスを切断します。")
        dwf.FDwfDeviceCloseAll()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Piezo Impact Capture & Analysis via WaveForms SDK")
    parser.add_argument("--ch", type=int, default=0, help="Channel index (0: Scope 1, 1: Scope 2)")
    parser.add_argument("--rate", type=float, default=1_000_000, help="Sampling rate in Hz (default: 1MHz)")
    parser.add_argument("--samples", type=int, default=8192, help="Buffer size in samples (default: 8192)")
    parser.add_argument("--trig", type=float, default=0.2, help="Trigger level in Volts (default: 0.2V)")
    parser.add_argument("--range", type=float, default=10.0, help="Voltage range in Volts pk-pk (default: 10.0V)")
    args = parser.parse_args()

    capture_impact(
        channel=args.ch,
        sample_rate=args.rate,
        buffer_size=args.samples,
        trigger_level=args.trig,
        voltage_range=args.range
    )
