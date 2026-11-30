"""
Piezo Impact Analyzer GUI (v3: リアルタイムAI判定機能搭載)
- Python 純正 (Tkinter + Matplotlib)
- Analog Discovery 3 (WaveForms SDK) 対応
- scikit-learn 学習済みモデルによる「デスク vs 指」のリアルタイム判定バッジ表示
"""

import os
import sys
import time
import threading
import queue
import ctypes
from ctypes import byref, c_int, c_byte, c_double, create_string_buffer

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import scipy.signal as signal
import joblib

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

wf_sdk_samples = r"C:\Program Files (x86)\Digilent\WaveFormsSDK\samples\py"
if os.path.exists(wf_sdk_samples) and wf_sdk_samples not in sys.path:
    sys.path.append(wf_sdk_samples)

try:
    from dwfconstants import *
except ImportError:
    class DwfState:
        DwfStateReady = 1
        DwfStateArmed = 3
        DwfStateDone = 2
    trigsrcDetectorAnalogIn = c_byte(2)
    trigtypeEdge = c_int(0)
    filterDecimate = c_int(0)
    DwfTriggerSlopeRise = c_int(0)

# 分類器モジュールインポート
try:
    from train_classifier import extract_features_from_raw
except ImportError:
    from measurement.train_classifier import extract_features_from_raw


def extract_impact_features(time_axis, data, sampling_rate, apply_hpf=False, hpf_cutoff=500.0):
    processed_data = data
    if apply_hpf and len(data) > 30:
        nyq = 0.5 * sampling_rate
        norm_cutoff = min(max(hpf_cutoff / nyq, 0.001), 0.99)
        b, a = signal.butter(4, norm_cutoff, btype='high')
        processed_data = signal.filtfilt(b, a, data)

    v_max = float(np.max(processed_data))
    v_min = float(np.min(processed_data))
    v_pp = v_max - v_min
    rms = float(np.sqrt(np.mean(processed_data ** 2)))
    energy = float(np.sum(processed_data ** 2))

    peak_idx = int(np.argmax(np.abs(processed_data)))
    peak_time = float(time_axis[peak_idx])

    threshold_low = 0.1 * np.abs(processed_data[peak_idx])
    threshold_high = 0.9 * np.abs(processed_data[peak_idx])
    pre_peak = np.abs(processed_data[:peak_idx]) if peak_idx > 0 else np.array([])
    if len(pre_peak) > 0 and np.any(pre_peak >= threshold_high) and np.any(pre_peak >= threshold_low):
        idx_low = np.where(pre_peak >= threshold_low)[0][0]
        idx_high = np.where(pre_peak >= threshold_high)[0][0]
        rise_time = float((time_axis[idx_high] - time_axis[idx_low]) * 1e6)
    else:
        rise_time = 0.0

    post_peak = np.abs(processed_data[peak_idx:])
    decay_threshold = 0.1 * np.abs(processed_data[peak_idx])
    above_decay = np.where(post_peak >= decay_threshold)[0]
    if len(above_decay) > 0:
        decay_idx = peak_idx + above_decay[-1]
        decay_time = float((time_axis[decay_idx] - peak_time) * 1e3)
    else:
        decay_time = 0.0

    n = len(processed_data)
    window = np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(processed_data * window))
    freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate)

    valid_idx = np.where(freqs > (hpf_cutoff if apply_hpf else 100))[0]
    if len(valid_idx) > 0:
        peak_freq_idx = valid_idx[np.argmax(fft_vals[valid_idx])]
        dominant_freq = float(freqs[peak_freq_idx])
    else:
        dominant_freq = 0.0

    if np.sum(fft_vals) > 0:
        spectral_centroid = float(np.sum(freqs * fft_vals) / np.sum(fft_vals))
    else:
        spectral_centroid = 0.0

    features = {
        "Vpp": v_pp,
        "Vmax": v_max,
        "Vmin": v_min,
        "RMS": rms,
        "Energy": energy,
        "RiseTime_us": rise_time,
        "DecayTime_ms": decay_time,
        "DominantFreq_kHz": dominant_freq / 1000.0,
        "SpectralCentroid_kHz": spectral_centroid / 1000.0,
    }
    return processed_data, features, freqs, fft_vals


class PiezoAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Piezo Impact Waveform Analyzer v3 (Real-time AI)")
        self.root.geometry("1260x860")
        self.root.minsize(1050, 720)

        self.dwf = ctypes.cdll.dwf
        self.hdwf = c_int(0)
        self.is_running = False
        self.worker_thread = None
        self.data_queue = queue.Queue()

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.save_dir = os.path.join(base_dir, "data")
        os.makedirs(self.save_dir, exist_ok=True)
        self.model_path = os.path.join(base_dir, "model_desk_vs_finger.joblib")
        self.ai_model_bundle = None
        self._load_ai_model()

        self.raw_data = None
        self.current_data = None
        self.current_time = None
        self.current_rate_hz = 1_000_000.0
        self.current_features = None

        self._setup_style()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.root.after(50, self._check_queue)

    def _load_ai_model(self):
        if os.path.exists(self.model_path):
            try:
                self.ai_model_bundle = joblib.load(self.model_path)
                print(f"AIモデル読み込み完了: {self.model_path}")
            except Exception as e:
                print(f"モデル読み込み失敗: {e}")

    def _setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TLabel", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 11, "bold"), foreground="#1a365d")
        style.configure("Value.TLabel", font=("Consolas", 10, "bold"), foreground="#2b6cb0")
        style.configure("AIPred.TLabel", font=("Segoe UI", 13, "bold"), foreground="#2b6cb0")

    def _build_ui(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        left_frame = ttk.Frame(main_paned, width=340, padding=10)
        main_paned.add(left_frame, weight=0)

        # 0. ★ AI リアルタイム判定バッジ (最上部)
        ai_group = ttk.LabelFrame(left_frame, text=" 🤖 AIリアルタイム判定 (学習モデル) ", padding=8)
        ai_group.pack(fill=tk.X, pady=(0, 6))

        self.lbl_ai_result = ttk.Label(
            ai_group, text="待機中 (ピエゾを叩いてください)",
            font=("Segoe UI", 11, "bold"), foreground="#4a5568", anchor=tk.CENTER
        )
        self.lbl_ai_result.pack(fill=tk.X, pady=4)

        self.lbl_ai_prob = ttk.Label(ai_group, text="確信度: ---", font=("Consolas", 9), foreground="gray", anchor=tk.CENTER)
        self.lbl_ai_prob.pack(fill=tk.X)

        # 1. デバイスステータス
        dev_group = ttk.LabelFrame(left_frame, text=" デバイス接続 (AD3) ", padding=6)
        dev_group.pack(fill=tk.X, pady=(0, 6))

        self.lbl_device = ttk.Label(dev_group, text="未接続", foreground="gray", font=("Segoe UI", 9, "bold"))
        self.lbl_device.pack(anchor=tk.W, pady=2)

        btn_conn_box = ttk.Frame(dev_group)
        btn_conn_box.pack(fill=tk.X, pady=2)
        self.btn_connect = ttk.Button(btn_conn_box, text="接続", command=self.connect_device)
        self.btn_connect.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.btn_disconnect = ttk.Button(btn_conn_box, text="切断", command=self.disconnect_device, state=tk.DISABLED)
        self.btn_disconnect.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)

        # 2. 測定パラメータ設定
        param_group = ttk.LabelFrame(left_frame, text=" 測定・トリガー設定 ", padding=6)
        param_group.pack(fill=tk.X, pady=(0, 6))
        grid_kwargs = {"padx": 4, "pady": 2, "sticky": tk.W}

        ttk.Label(param_group, text="チャンネル:").grid(row=0, column=0, **grid_kwargs)
        self.var_channel = tk.IntVar(value=0)
        cbo_ch = ttk.Combobox(param_group, textvariable=self.var_channel, values=[0, 1], width=10, state="readonly")
        cbo_ch.grid(row=0, column=1, **grid_kwargs)
        cbo_ch.bind("<<ComboboxSelected>>", lambda e: self.lbl_ch_hint.config(
            text="Scope 1 (1+/1-)" if self.var_channel.get() == 0 else "Scope 2 (2+/2-)"))
        self.lbl_ch_hint = ttk.Label(param_group, text="Scope 1 (1+/1-)", foreground="gray")
        self.lbl_ch_hint.grid(row=0, column=2, **grid_kwargs)

        ttk.Label(param_group, text="入力レンジ:").grid(row=1, column=0, **grid_kwargs)
        self.var_range = tk.DoubleVar(value=20.0)
        cbo_range = ttk.Combobox(param_group, textvariable=self.var_range, values=[5.0, 10.0, 20.0, 50.0], width=10)
        cbo_range.grid(row=1, column=1, **grid_kwargs)
        ttk.Label(param_group, text="V pk-pk").grid(row=1, column=2, **grid_kwargs)

        ttk.Label(param_group, text="サンプリング:").grid(row=2, column=0, **grid_kwargs)
        self.var_rate_khz = tk.IntVar(value=1000)
        cbo_rate = ttk.Combobox(param_group, textvariable=self.var_rate_khz, values=[200, 500, 1000, 2000], width=10)
        cbo_rate.grid(row=2, column=1, **grid_kwargs)
        ttk.Label(param_group, text="kHz").grid(row=2, column=2, **grid_kwargs)

        ttk.Label(param_group, text="トリガー閾値:").grid(row=3, column=0, **grid_kwargs)
        self.var_trig_level = tk.DoubleVar(value=0.20)
        ent_trig = ttk.Entry(param_group, textvariable=self.var_trig_level, width=12)
        ent_trig.grid(row=3, column=1, **grid_kwargs)
        ttk.Label(param_group, text="V").grid(row=3, column=2, **grid_kwargs)

        # 3. 信号処理モード
        dsp_group = ttk.LabelFrame(left_frame, text=" 信号処理 (HPF & dB表示) ", padding=6)
        dsp_group.pack(fill=tk.X, pady=(0, 6))

        self.var_hpf = tk.BooleanVar(value=True)
        chk_hpf = ttk.Checkbutton(dsp_group, text="HPF (>500Hz 低周波カット)", variable=self.var_hpf, command=self._reprocess_display)
        chk_hpf.pack(anchor=tk.W, pady=1)

        self.var_fft_db = tk.BooleanVar(value=True)
        chk_db = ttk.Checkbutton(dsp_group, text="FFTを対数 (dB) 表示にする", variable=self.var_fft_db, command=self._reprocess_display)
        chk_db.pack(anchor=tk.W, pady=1)

        # 4. 計測コントロール
        ctrl_group = ttk.LabelFrame(left_frame, text=" 計測コントロール ", padding=6)
        ctrl_group.pack(fill=tk.X, pady=(0, 6))

        self.var_mode = tk.StringVar(value="Continuous")
        rb_frame = ttk.Frame(ctrl_group)
        rb_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(rb_frame, text="連続 (Continuous)", variable=self.var_mode, value="Continuous").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(rb_frame, text="単発 (Single)", variable=self.var_mode, value="Single").pack(side=tk.LEFT, padx=4)

        btn_run_frame = ttk.Frame(ctrl_group)
        btn_run_frame.pack(fill=tk.X, pady=3)
        self.btn_arm = ttk.Button(btn_run_frame, text="▶ 待機開始", command=self.start_capture, state=tk.DISABLED)
        self.btn_arm.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.btn_stop = ttk.Button(btn_run_frame, text="■ 停止", command=self.stop_capture, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=2)

        self.lbl_status = ttk.Label(ctrl_group, text="状態: 停止中", foreground="blue", font=("Segoe UI", 9, "bold"))
        self.lbl_status.pack(anchor=tk.W, pady=1)

        # 5. 特徴量
        feat_group = ttk.LabelFrame(left_frame, text=" 抽出特徴量 ", padding=6)
        feat_group.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        self.lbl_features = {}
        features_def = [
            ("Vpp (ピーク間電圧)", "Vpp", "V"),
            ("立ち上がり時間", "RiseTime_us", "μs"),
            ("減衰時間", "DecayTime_ms", "ms"),
            ("主共振周波数", "DominantFreq_kHz", "kHz"),
            ("スペクトル重心", "SpectralCentroid_kHz", "kHz"),
        ]
        for row_i, (disp_name, key, unit) in enumerate(features_def):
            ttk.Label(feat_group, text=f"{disp_name}:").grid(row=row_i, column=0, sticky=tk.W, pady=1)
            lbl_val = ttk.Label(feat_group, text="---", style="Value.TLabel")
            lbl_val.grid(row=row_i, column=1, sticky=tk.E, padx=4, pady=1)
            ttk.Label(feat_group, text=unit, foreground="gray").grid(row=row_i, column=2, sticky=tk.W, pady=1)
            self.lbl_features[key] = lbl_val
        feat_group.columnconfigure(1, weight=1)

        # 6. ラベル & 保存
        save_group = ttk.LabelFrame(left_frame, text=" ラベル付与 & 自動保存 ", padding=6)
        save_group.pack(fill=tk.X)

        self.var_label = tk.StringVar(value="desk")
        cbo_label = ttk.Combobox(save_group, textvariable=self.var_label,
                                 values=["desk", "finger_tap", "iron_metal", "acrylic_plastic", "wood", "rubber"])
        cbo_label.pack(fill=tk.X, pady=2)

        self.var_autosave = tk.BooleanVar(value=True)
        chk_auto = ttk.Checkbutton(save_group, text="自動保存 (CSV & PNG)", variable=self.var_autosave)
        chk_auto.pack(anchor=tk.W, pady=1)

        # --- 右パネル (Matplotlib グラフ) ---
        right_frame = ttk.Frame(main_paned, padding=4)
        main_paned.add(right_frame, weight=1)

        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax_time = self.fig.add_subplot(211)
        self.ax_freq = self.fig.add_subplot(212)
        self.fig.tight_layout(pad=3.0)

        self._init_plots()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, right_frame)
        toolbar.update()
        toolbar.pack(fill=tk.X)

        self.root.after(200, self.connect_device)

    def _init_plots(self):
        self.ax_time.clear()
        self.ax_time.set_title("Time Domain Waveform", fontsize=10, fontweight="bold")
        self.ax_time.set_xlabel("Time [ms]")
        self.ax_time.set_ylabel("Voltage [V]")
        self.ax_time.grid(True, linestyle=":", alpha=0.6)
        (self.line_time,) = self.ax_time.plot([], [], color="#0052cc", lw=1.2, label="Signal")
        self.line_trig = self.ax_time.axhline(0.2, color="#ff3333", linestyle="--", alpha=0.7, label="Trigger")
        self.ax_time.legend(loc="upper right", fontsize=8)

        self.ax_freq.clear()
        self.ax_freq.set_title("Frequency Spectrum (FFT)", fontsize=10, fontweight="bold")
        self.ax_freq.set_xlabel("Frequency [kHz]")
        self.ax_freq.set_ylabel("Magnitude [dB]" if self.var_fft_db.get() else "Amplitude (a.u.)")
        self.ax_freq.grid(True, linestyle=":", alpha=0.6)
        (self.line_freq,) = self.ax_freq.plot([], [], color="#ff8800", lw=1.2, label="FFT")
        self.line_dominant = self.ax_freq.axvline(0, color="green", linestyle="--", alpha=0.8, label="Dominant Freq")
        self.line_centroid = self.ax_freq.axvline(0, color="purple", linestyle=":", alpha=0.8, label="Centroid")
        self.ax_freq.legend(loc="upper right", fontsize=8)

        self.fig.tight_layout()

    def connect_device(self):
        cdevices = c_int()
        self.dwf.FDwfEnum(c_int(0), byref(cdevices))
        if cdevices.value == 0:
            self.lbl_device.config(text="未検出", foreground="red")
            return

        name = create_string_buffer(64)
        sn = create_string_buffer(64)
        self.dwf.FDwfEnumDeviceName(c_int(0), name)
        self.dwf.FDwfEnumSN(c_int(0), sn)

        self.dwf.FDwfDeviceOpen(c_int(0), byref(self.hdwf))
        if self.hdwf.value == 0:
            self.lbl_device.config(text="オープン失敗", foreground="red")
            return

        dev_str = f"接続済: {name.value.decode()} ({sn.value.decode()[:12]}...)"
        self.lbl_device.config(text=dev_str, foreground="#1b5e20")
        self.btn_connect.config(state=tk.DISABLED)
        self.btn_disconnect.config(state=tk.NORMAL)
        self.btn_arm.config(state=tk.NORMAL)

    def disconnect_device(self):
        if self.is_running:
            self.stop_capture()
        if self.hdwf.value != 0:
            self.dwf.FDwfDeviceClose(self.hdwf)
            self.hdwf = c_int(0)
        self.lbl_device.config(text="未接続", foreground="gray")
        self.btn_connect.config(state=tk.NORMAL)
        self.btn_disconnect.config(state=tk.DISABLED)
        self.btn_arm.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.DISABLED)

    def start_capture(self):
        if self.hdwf.value == 0:
            messagebox.showwarning("警告", "デバイスが接続されていません。")
            return

        self.is_running = True
        self.btn_arm.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.lbl_status.config(text="状態: 待機中 (叩いてください)", foreground="#c53030")

        self.worker_thread = threading.Thread(target=self._capture_worker, daemon=True)
        self.worker_thread.start()

    def stop_capture(self):
        self.is_running = False
        if self.hdwf.value != 0:
            self.dwf.FDwfAnalogInConfigure(self.hdwf, c_int(0), c_int(0))
        self.btn_arm.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.lbl_status.config(text="状態: 停止中", foreground="blue")

    def _capture_worker(self):
        channel = self.var_channel.get()
        rate_hz = float(self.var_rate_khz.get() * 1000)
        buffer_size = 8192
        trig_level = float(self.var_trig_level.get())
        v_range = float(self.var_range.get())

        self.dwf.FDwfDeviceAutoConfigureSet(self.hdwf, c_int(0))
        self.dwf.FDwfAnalogInChannelEnableSet(self.hdwf, c_int(channel), c_int(1))
        self.dwf.FDwfAnalogInChannelRangeSet(self.hdwf, c_int(channel), c_double(v_range))
        self.dwf.FDwfAnalogInChannelFilterSet(self.hdwf, c_int(channel), filterDecimate)

        self.dwf.FDwfAnalogInFrequencySet(self.hdwf, c_double(rate_hz))
        self.dwf.FDwfAnalogInBufferSizeSet(self.hdwf, c_int(buffer_size))

        record_duration = buffer_size / rate_hz
        trig_pos = (0.5 - 0.1) * record_duration
        self.dwf.FDwfAnalogInTriggerPositionSet(self.hdwf, c_double(trig_pos))

        self.dwf.FDwfAnalogInTriggerSourceSet(self.hdwf, trigsrcDetectorAnalogIn)
        self.dwf.FDwfAnalogInTriggerTypeSet(self.hdwf, trigtypeEdge)
        self.dwf.FDwfAnalogInTriggerChannelSet(self.hdwf, c_int(channel))
        self.dwf.FDwfAnalogInTriggerLevelSet(self.hdwf, c_double(trig_level))
        self.dwf.FDwfAnalogInTriggerConditionSet(self.hdwf, DwfTriggerSlopeRise)
        self.dwf.FDwfAnalogInTriggerAutoTimeoutSet(self.hdwf, c_double(0))

        self.dwf.FDwfAnalogInConfigure(self.hdwf, c_int(1), c_int(0))
        time.sleep(0.3)

        while self.is_running:
            self.dwf.FDwfAnalogInConfigure(self.hdwf, c_int(0), c_int(1))
            sts = c_byte()

            while self.is_running:
                self.dwf.FDwfAnalogInStatus(self.hdwf, c_int(1), byref(sts))
                if sts.value == 2:
                    break
                time.sleep(0.01)

            if not self.is_running:
                break

            samples = (c_double * buffer_size)()
            self.dwf.FDwfAnalogInStatusData(self.hdwf, c_int(channel), samples, c_int(buffer_size))
            data = np.fromiter(samples, dtype=np.float64)
            time_axis = (np.arange(buffer_size) - (buffer_size * 0.1)) / rate_hz

            self.data_queue.put((time_axis, data, rate_hz, trig_level))

            if self.var_mode.get() == "Single":
                self.is_running = False
                break

            time.sleep(0.08)

    def _check_queue(self):
        try:
            while not self.data_queue.empty():
                time_axis, data, rate_hz, trig_level = self.data_queue.get_nowait()
                self.raw_data = data
                self.current_time = time_axis
                self.current_rate_hz = rate_hz
                self._update_display(trig_level, auto_save=True)
                if not self.is_running:
                    self.stop_capture()
        finally:
            self.root.after(50, self._check_queue)

    def _reprocess_display(self):
        if self.raw_data is not None:
            self._update_display(self.var_trig_level.get(), auto_save=False)

    def _predict_ai(self, time_axis, raw_v):
        """AIモデルによるリアルタイム推論"""
        if self.ai_model_bundle is None:
            return "モデル未学習", 0.0

        try:
            feat_vec = extract_features_from_raw(time_axis, raw_v).reshape(1, -1)
            scaler = self.ai_model_bundle["scaler"]
            rf_model = self.ai_model_bundle["rf_model"]
            classes = self.ai_model_bundle["classes"]

            feat_scaled = scaler.transform(feat_vec)
            probs = rf_model.predict_proba(feat_scaled)[0]
            best_idx = np.argmax(probs)
            pred_class = classes[best_idx]
            conf = probs[best_idx] * 100.0
            return pred_class, conf
        except Exception as e:
            return f"推論エラー", 0.0

    def _update_display(self, trig_level, auto_save=False):
        if self.raw_data is None:
            return

        # ★ AI 推論実行
        pred_label, conf = self._predict_ai(self.current_time, self.raw_data)
        if pred_label == "desk":
            self.lbl_ai_result.config(text=f"🎯 デスク (desk)", foreground="#2b6cb0")
            self.lbl_ai_prob.config(text=f"確信度: {conf:.1f}% (Random Forest)")
        elif pred_label == "finger_tap":
            self.lbl_ai_result.config(text=f"👆 フィンガータップ (finger)", foreground="#276749")
            self.lbl_ai_prob.config(text=f"確信度: {conf:.1f}% (Random Forest)")
        else:
            self.lbl_ai_result.config(text=f"判定: {pred_label}", foreground="#4a5568")
            self.lbl_ai_prob.config(text=f"確信度: {conf:.1f}%")

        apply_hpf = self.var_hpf.get()
        use_db = self.var_fft_db.get()

        proc_data, features, freqs, fft_vals = extract_impact_features(
            self.current_time, self.raw_data, self.current_rate_hz,
            apply_hpf=apply_hpf, hpf_cutoff=500.0
        )
        self.current_data = proc_data
        self.current_features = features

        self.lbl_features["Vpp"].config(text=f"{features['Vpp']:.3f}")
        self.lbl_features["RiseTime_us"].config(text=f"{features['RiseTime_us']:.1f}")
        self.lbl_features["DecayTime_ms"].config(text=f"{features['DecayTime_ms']:.2f}")
        self.lbl_features["DominantFreq_kHz"].config(text=f"{features['DominantFreq_kHz']:.2f}")
        self.lbl_features["SpectralCentroid_kHz"].config(text=f"{features['SpectralCentroid_kHz']:.2f}")

        # 時間波形
        time_ms = self.current_time * 1000.0
        self.line_time.set_data(time_ms, proc_data)
        self.line_trig.set_ydata([trig_level, trig_level])
        self.ax_time.set_xlim(np.min(time_ms), np.max(time_ms))
        ymin = np.min(proc_data) * 1.15
        ymax = np.max(proc_data) * 1.15
        self.ax_time.set_ylim(min(ymin, -0.2), max(ymax, trig_level * 1.2))

        filter_status = " [HPF>500Hz]" if apply_hpf else " [Raw]"
        self.ax_time.set_title(
            f"Waveform{filter_status} - Vpp: {features['Vpp']:.2f}V, Rise: {features['RiseTime_us']:.0f}μs",
            fontsize=10, fontweight="bold"
        )

        # FFT プロット
        max_f = min(self.current_rate_hz / 2.0, 50_000.0)
        mask = (freqs <= max_f)
        freq_khz = freqs[mask] / 1000.0
        fft_sub = fft_vals[mask]

        if use_db:
            max_amp = np.max(fft_sub) if len(fft_sub) > 0 and np.max(fft_sub) > 0 else 1.0
            plot_vals = 20.0 * np.log10(np.maximum(fft_sub / max_amp, 1e-4))
            self.line_freq.set_data(freq_khz, plot_vals)
            self.ax_freq.set_ylabel("Magnitude [dB]")
            self.ax_freq.set_ylim(-60, 5)
        else:
            self.line_freq.set_data(freq_khz, fft_sub)
            self.ax_freq.set_ylabel("Amplitude")
            if len(fft_sub) > 0 and np.max(fft_sub) > 0:
                self.ax_freq.set_ylim(0, np.max(fft_sub) * 1.15)

        self.line_dominant.set_xdata([features["DominantFreq_kHz"], features["DominantFreq_kHz"]])
        self.line_centroid.set_xdata([features["SpectralCentroid_kHz"], features["SpectralCentroid_kHz"]])
        self.ax_freq.set_xlim(0, max_f / 1000.0)

        self.canvas.draw_idle()

        if auto_save and self.var_autosave.get():
            self._save_data_auto(pred_label, conf)

    def _save_data_auto(self, pred_label, conf):
        label = self.var_label.get().strip() or "unlabeled"
        ts = time.strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.save_dir, f"{label}_{ts}")

        csv_file = f"{prefix}.csv"
        np.savetxt(csv_file, np.column_stack([self.current_time, self.raw_data]),
                   delimiter=",", header="Time_s,Voltage_V", comments="")

        feat_file = f"{prefix}_features.txt"
        with open(feat_file, "w", encoding="utf-8") as f:
            f.write(f"Label: {label}\nTimestamp: {ts}\nPredicted: {pred_label} ({conf:.1f}%)\n")
            for k, v in self.current_features.items():
                f.write(f"{k}: {v}\n")

        img_file = f"{prefix}.png"
        self.fig.savefig(img_file, dpi=120)

    def on_close(self):
        self.is_running = False
        time.sleep(0.1)
        if self.hdwf.value != 0:
            self.dwf.FDwfDeviceCloseAll()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = PiezoAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
