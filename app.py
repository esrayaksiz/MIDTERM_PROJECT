import io

import librosa
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

SR = 16000
CLASSES = ["Male", "Female", "Child"]
EMOTIONS = ["Notr", "Mutlu", "Uzgun", "Kizgin", "Korkmus"]


def predict_class_from_f0(f0_hz: float) -> str:
    # Match `/Users/esra/Desktop/yenikod.py` thresholds:
    # E (Male): f0 < 224
    # K (Female): 224 <= f0 < 298
    # C (Child): f0 >= 298
    if not np.isfinite(f0_hz):
        return "Male"
    if f0_hz < 224:
        return "Male"
    if f0_hz < 298:
        return "Female"
    return "Child"


def calculate_autocorrelation_f0(y: np.ndarray, sr: int, frame_length: int = 1024, hop_length: int = 512):
    """
    Port of `calculate_autocorrelation_f0` from `/Users/esra/Desktop/yenikod.py`.
    Returns mean f0 over voiced frames, or None.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.size < frame_length:
        return None

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    thres = float(np.mean(rms)) * 0.5

    f0_list: list[float] = []
    d_min = int(sr // 450)  # ~450 Hz
    d_max = int(sr // 80)   # ~80 Hz

    for i in range(0, len(y) - frame_length, hop_length):
        window = y[i : i + frame_length]
        if float(np.mean(window**2)) < thres:
            continue

        corr = np.correlate(window, window, mode="full")
        corr = corr[len(corr) // 2 :]
        if corr.size <= d_max:
            continue

        peak = int(np.argmax(corr[d_min:d_max]) + d_min)
        if peak > 0:
            f0_list.append(float(sr) / float(peak))

    return float(np.mean(f0_list)) if f0_list else None


def _normalize_emotion(s: str) -> str | None:
    s = (s or "").lower()
    # tolerate Turkish characters & common variants
    if "mutlu" in s or "happy" in s:
        return "Mutlu"
    if "üzg" in s or "uzg" in s or "sad" in s:
        return "Uzgun"
    if "kızg" in s or "kizg" in s or "angry" in s:
        return "Kizgin"
    if "kork" in s or "fear" in s:
        return "Korkmus"
    if "notr" in s or "nötr" in s or "neutral" in s or "normal" in s:
        return "Notr"
    return None


def _normalize_label(s: str) -> str | None:
    import re

    s = (s or "").strip()
    if not s:
        return None

    s_lower = s.lower()

    # Full-word / substring matches
    if "male" in s_lower or "erkek" in s_lower:
        return "Male"
    if "female" in s_lower or "kadin" in s_lower or "kadın" in s_lower:
        return "Female"
    if "child" in s_lower or "cocuk" in s_lower or "çocuk" in s_lower:
        return "Child"

    # Single-letter class markers anywhere in the name, e.g. "..._K_...", "...-E-...", "... M ..."
    # Turkish: E=Erkek(Male), K=Kadın(Female), C=Çocuk(Child)
    # English: M=Male, F=Female, C=Child
    m = re.search(r"(^|[^A-Za-z])([MEFKC])([^A-Za-z]|$)", s.upper())
    if m:
        ch = m.group(2).upper()
        if ch in {"M", "E"}:
            return "Male"
        if ch in {"F", "K"}:
            return "Female"
        if ch == "C":
            return "Child"

    # Fallback: token scan (covers cases like "C2" or "K1" etc.)
    tokens = [t for t in re.split(r"[^A-Za-z0-9ÇçİıÖöŞşÜü]+", s) if t]
    for tok in tokens:
        if not tok:
            continue
        ch = tok[0].upper()
        if ch in {"M", "E"}:
            return "Male"
        if ch in {"F", "K"}:
            return "Female"
        if ch == "C":
            return "Child"

    return None


def _dataset_fingerprint(dir_path: str) -> str:
    from pathlib import Path

    root = Path(dir_path)
    if not root.exists():
        return "missing"
    parts = [str(root.resolve())]
    wavs = sorted(root.rglob("*.wav"))
    parts.append(f"n={len(wavs)}")
    for p in wavs[:3000]:
        try:
            st_ = p.stat()
            parts.append(f"{p.as_posix()}:{st_.st_size}:{int(st_.st_mtime)}")
        except OSError:
            parts.append(f"{p.as_posix()}:stat_error")
    return "|".join(parts)


@st.cache_data(show_spinner=False)
def train_emotion_model(dataset_dir: str, fp: str):
    """
    Trains an emotion classifier from files whose emotion can be read from filename.
    Returns dict with model + evaluation metrics.
    """
    from pathlib import Path

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    root = Path(dataset_dir)
    wav_paths = sorted(root.rglob("*.wav"))
    if not wav_paths:
        raise ValueError("Dataset klasöründe hiç `.wav` bulunamadı.")

    X = []
    y = []
    used = 0
    for p in wav_paths:
        emo = _normalize_emotion(p.name)
        if emo not in EMOTIONS:
            continue
        sig, sr = librosa.load(p, sr=SR, mono=True)
        feats, _ = extract_features_from_signal(sig, sr)
        X.append(feats)
        y.append(emo)
        used += 1

    if used < 10:
        raise ValueError(
            f"Duygu modeli için yeterli etiketli dosya yok (bulunan: {used}). "
            "Dosya adlarında `Mutlu/Uzgun/Kizgin/Korkmus/Notr` geçmeli."
        )

    X = np.stack(X, axis=0)
    y = np.array(y, dtype=object)

    # need at least 2 classes
    uniq = sorted(set(y.tolist()))
    if len(uniq) < 2:
        raise ValueError(f"Duygu modeli için en az 2 duygu sınıfı lazım (bulunan: {uniq}).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(uniq) > 1 else None
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, n_jobs=None, multi_class="auto")),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=EMOTIONS)

    return {
        "model": model,
        "accuracy": acc,
        "confusion_matrix": cm,
        "train_n": int(X_train.shape[0]),
        "test_n": int(X_test.shape[0]),
        "classes": EMOTIONS,
        "labeled_files": int(used),
    }


@st.cache_data(show_spinner=False)
def evaluate_dataset_accuracy(dataset_dir: str, fp: str):
    from pathlib import Path

    root = Path(dataset_dir)
    wav_paths = sorted(root.rglob("*.wav"))
    if not wav_paths:
        raise ValueError("Dataset klasöründe hiç `.wav` bulunamadı.")

    y_true: list[str] = []
    y_pred: list[str] = []
    predicted_counts = {c: 0 for c in CLASSES}
    f0_values: list[float] = []

    # Etiketleme önceliği: klasör adı -> dosya adı
    for p in wav_paths:
        folder_label = _normalize_label(p.parent.name)
        file_label = _normalize_label(p.name)
        true_label = folder_label or file_label

        sig, sr = librosa.load(p, sr=SR, mono=True)
        _, stats = extract_features_from_signal(sig, sr)
        f0_hz = float(stats["f0_hz"])
        if not np.isfinite(f0_hz):
            # Match `yenikod.py`: drop rows where F0 couldn't be computed
            continue

        pred_label = predict_class_from_f0(f0_hz)
        predicted_counts[pred_label] += 1
        f0_values.append(f0_hz)

        if true_label in CLASSES:
            y_true.append(true_label)
            y_pred.append(pred_label)

    # Eğer etiket yoksa accuracy hesaplanamaz; yine de tüm dosyalar için tahmin özetini döndür.
    if not y_true:
        f0_arr = np.array(f0_values, dtype=float) if f0_values else np.array([], dtype=float)
        f0_summary = {
            "median": float(np.median(f0_arr)) if f0_arr.size else 0.0,
            "mean": float(np.mean(f0_arr)) if f0_arr.size else 0.0,
        }
        return {
            "has_labels": False,
            "total_files": len(wav_paths),
            "predicted_counts": predicted_counts,
            "f0_summary": f0_summary,
        }

    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    acc = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))

    return {
        "has_labels": True,
        "accuracy": acc,
        "confusion_matrix": cm,
        "labeled_files": len(y_true),
        "total_files": len(wav_paths),
        "predicted_counts": predicted_counts,
    }


def _safe_mean_std(x: np.ndarray, axis: int = -1):
    if x.size == 0:
        return np.array([0.0]), np.array([0.0])
    return np.mean(x, axis=axis), np.std(x, axis=axis)


def extract_features_from_signal(y: np.ndarray, sr: int = SR):
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return np.zeros(64, dtype=np.float32), {"f0_hz": 0.0, "voiced_ratio": 0.0}

    y = librosa.util.normalize(y)

    # F0 (autocorrelation-based, matching `yenikod.py`)
    f0_val = calculate_autocorrelation_f0(y, sr)
    f0_hz = float(f0_val) if f0_val is not None else float("nan")
    voiced_ratio = 0.0

    # MFCC (+ delta)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    mfcc_m, mfcc_s = _safe_mean_std(mfcc, axis=1)
    d1_m, d1_s = _safe_mean_std(d1, axis=1)
    d2_m, d2_s = _safe_mean_std(d2, axis=1)

    # Spectral / energy features
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    ste = rms**2  # short-time energy proxy
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    zcr_m, zcr_s = _safe_mean_std(zcr)
    rms_m, rms_s = _safe_mean_std(rms)
    ste_m, ste_s = _safe_mean_std(ste)
    cen_m, cen_s = _safe_mean_std(centroid)
    bw_m, bw_s = _safe_mean_std(bandwidth)
    ro_m, ro_s = _safe_mean_std(rolloff)
    con_m, con_s = _safe_mean_std(contrast, axis=1)

    features = np.concatenate(
        [
            mfcc_m,
            mfcc_s,
            d1_m,
            d1_s,
            d2_m,
            d2_s,
            con_m,
            con_s,
            np.array([zcr_m.item(), zcr_s.item(), rms_m.item(), rms_s.item()], dtype=np.float32),
            np.array([cen_m.item(), cen_s.item(), bw_m.item(), bw_s.item()], dtype=np.float32),
            np.array([ro_m.item(), ro_s.item(), 0.0 if not np.isfinite(f0_hz) else f0_hz, voiced_ratio], dtype=np.float32),
        ]
    ).astype(np.float32)

    stats = {
        "f0_hz": f0_hz,
        "voiced_ratio": voiced_ratio,
        "zcr_mean": float(zcr_m.item()),
        "rms_mean": float(rms_m.item()),
        "ste_mean": float(ste_m.item()),
        "spectral_centroid_mean": float(cen_m.item()),
    }
    return features, stats


def plot_confusion_matrix(cm: np.ndarray, classes: list[str]):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
    )

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    return fig


def plot_autocorrelation(y: np.ndarray, sr: int, max_lag: int = 1100):
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.set_title("Otokorelasyon Fonksiyonu R(τ)")
        ax.text(0.5, 0.5, "Empty signal", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    # Use a short segment for speed/clarity
    max_len = min(int(2.0 * sr), y.size)  # 2 seconds max
    seg = y[:max_len]
    seg = seg - float(np.mean(seg))
    seg = seg / (float(np.max(np.abs(seg))) + 1e-8)

    ac = np.correlate(seg, seg, mode="full")[max_len - 1 :]
    ac = ac / (float(np.max(np.abs(ac))) + 1e-8)
    lags = np.arange(ac.size)
    if max_lag is not None:
        max_lag = int(max_lag)
        ac = ac[: max_lag + 1]
        lags = lags[: max_lag + 1]

    # Scale to fit requested display range without clipping
    ac = 0.2 * ac

    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(lags, ac, linewidth=1.4, color="#1f77b4")
    ax.set_title("Otokorelasyon", fontsize=11)
    ax.set_xlabel("Gecikme", fontsize=10)
    ax.set_ylabel("", fontsize=10)
    ax.set_xlim(0, lags[-1] if lags.size else 0)
    ax.set_ylim(-0.2, 0.2)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()
    return fig


def plot_fft_spectrum(y: np.ndarray, sr: int, max_freq_hz: float = 1000.0):
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.set_title("FFT Spektrumu |X(f)|")
        ax.text(0.5, 0.5, "Empty signal", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        return fig

    max_len = min(int(2.0 * sr), y.size)
    seg = y[:max_len]
    seg = seg - float(np.mean(seg))

    # Window + rFFT
    win = np.hanning(seg.size).astype(np.float32)
    segw = seg * win
    spec = np.fft.rfft(segw)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(segw.size, d=1.0 / float(sr))

    # Normalize so peak fits in [0, 7] without clipping
    peak = float(np.max(mag)) if mag.size else 0.0
    if peak > 0:
        mag = mag * (7.0 / peak)

    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.plot(freqs, mag, linewidth=1.4, color="#1f77b4")
    ax.set_title("FFT Spektrumu", fontsize=11)
    ax.set_xlabel("Frekans (Hz)", fontsize=10)
    ax.set_ylabel("", fontsize=10)
    ax.set_xlim(0, min(float(max_freq_hz), float(sr) / 2.0))
    ax.set_ylim(0, 7)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Audio Classifier", layout="wide")

    st.title("Single File Analysis (Pitch-based)")
    if "dataset_dir" not in st.session_state:
        st.session_state["dataset_dir"] = ""

    dataset_dir = st.session_state.get("dataset_dir", "")

    col_left, col_right = st.columns([1.1, 1])

    with col_left:
        st.subheader("Single File Analysis")
        uploaded_file = st.file_uploader("Select an audio file (.wav)", type=["wav"])

        if uploaded_file is not None:
            data_bytes = uploaded_file.read()
            audio_buf = io.BytesIO(data_bytes)
            y_sig, sr = librosa.load(audio_buf, sr=SR, mono=True)

            st.audio(data_bytes, format="audio/wav")

            _, stats = extract_features_from_signal(y_sig, sr)

            pred_class = predict_class_from_f0(stats["f0_hz"])

            # Emotion (single-file): predict from audio features via model trained on dataset
            emotion_pred = "Bilinmiyor"
            emotion_conf = None
            if dataset_dir:
                fp = _dataset_fingerprint(dataset_dir)
                try:
                    emo_pack = train_emotion_model(dataset_dir, fp)
                    emo_model = emo_pack["model"]
                    feats, _ = extract_features_from_signal(y_sig, sr)
                    if hasattr(emo_model, "predict_proba"):
                        probs = emo_model.predict_proba(feats.reshape(1, -1))[0]
                        idx = int(np.argmax(probs))
                        emotion_pred = emo_pack["classes"][idx]
                        emotion_conf = float(probs[idx])
                    else:
                        emotion_pred = str(emo_model.predict(feats.reshape(1, -1))[0])
                except Exception:
                    emotion_pred = "Bilinmiyor"

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(label="F0", value=f"{stats['f0_hz']:.1f} Hz")
            with c2:
                st.metric(label="ZCR", value=f"{stats['zcr_mean']:.4f}")
            with c3:
                st.metric(label="STE", value=f"{stats['ste_mean']:.6f}")

            st.markdown("---")
            st.markdown("**Prediction Result**")
            st.write(f"Predicted class: **{pred_class}**")
            if emotion_conf is None or emotion_pred == "Bilinmiyor":
                st.write(f"Predicted emotion: **{emotion_pred}**")
            else:
                st.write(f"Predicted emotion: **{emotion_pred}** (conf: {emotion_conf:.2f})")

            st.markdown("---")
            st.subheader("Signal Plots")
            p1, p2 = st.columns(2)
            with p1:
                st.pyplot(plot_autocorrelation(y_sig, sr), clear_figure=True)
            with p2:
                st.pyplot(plot_fft_spectrum(y_sig, sr), clear_figure=True)
        else:
            st.info("Lütfen soldan bir `.wav` dosyası seçin.")

        st.markdown("---")
        st.subheader("Decision Rule (Pitch)")
        st.write(
            "Karar kuralı:\n\n"
            "- Male: f0 ≤ 155 Hz\n"
            "- Child: f0 ≥ 210 Hz\n"
            "- Female: 155 Hz < f0 < 210 Hz"
        )

    with col_right:
        st.subheader("Dataset Accuracy")
        st.text_input(
            "Dataset klasör yolu (içinde `.wav` dosyaları olsun).",
            key="dataset_dir",
            placeholder="/Users/esra/.../ses kayıtları",
        )
        if dataset_dir:
            fp = _dataset_fingerprint(dataset_dir)
            try:
                with st.spinner("Dataset değerlendiriliyor..."):
                    result = evaluate_dataset_accuracy(dataset_dir, fp)

                st.caption(f"Total .wav files found: {result['total_files']}")
                st.write("**Predicted class counts (all files)**")
                st.json(result["predicted_counts"])

                if result["has_labels"]:
                    st.metric("Accuracy (labeled files only)", f"{100 * result['accuracy']:.2f} %")
                    st.caption(f"Labeled files used for accuracy: {result['labeled_files']}")
                    st.pyplot(plot_confusion_matrix(result["confusion_matrix"], CLASSES))
                else:
                    st.warning(
                        "Bu klasörde etiket (ground-truth) bulunamadığı için accuracy hesaplanamaz. "
                        "Yine de tüm dosyalar için tahmin dağılımını gösteriyorum."
                    )
                    st.write(
                        f"Median f0: {result['f0_summary']['median']:.1f} Hz, "
                        f"Mean f0: {result['f0_summary']['mean']:.1f} Hz"
                    )
            except Exception as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
