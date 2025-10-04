# neobreath_full.py
# NeoBreath — Combined image & audio assist + optional ML training (hackathon demo)
# Not medical advice / not a medical device.

import io
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import cv2
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="NeoBreath – Full Demo", page_icon="👶", layout="centered")

st.title("👶 NeoBreath — Full Demo")
st.caption("Early-response helper for the Golden Minute. Includes image & audio assist + optional few-shot ML. *Hackathon demo.*")
st.write("---")

# -----------------------------
# Session State
# -----------------------------
def ss_init():
    ss = st.session_state
    ss.setdefault("case_log", [])
    ss.setdefault("img_samples_X", [])   # list of feature vectors
    ss.setdefault("img_samples_y", [])   # labels: 'Pink','Blue','Yellow','Pale'
    ss.setdefault("img_model", None)

    ss.setdefault("aud_samples_X", [])   # feature vectors
    ss.setdefault("aud_samples_y", [])   # labels: 'Cry','No-Cry'
    ss.setdefault("aud_model", None)

    ss.setdefault("case_id", f"NB-{datetime.now().strftime('%Y%m%d-%H%M%S')}")

ss_init()

# -----------------------------
# Utils
# -----------------------------
def center_crop_rgb(rgb: np.ndarray, frac=0.4):
    h, w, _ = rgb.shape
    ch, cw = int(h * frac), int(w * frac)
    y1, y2 = (h - ch) // 2, (h + ch) // 2
    x1, x2 = (w - cw) // 2, (w + cw) // 2
    return rgb[y1:y2, x1:x2]

def image_features(pil_img: Image.Image):
    """Extract simple color features (HSV + Lab means/stds) from center crop."""
    rgb = np.array(pil_img.convert("RGB"))
    crop = center_crop_rgb(rgb, 0.5)

    bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)

    H, S, V = cv2.split(hsv)
    Lc, ac, bc = cv2.split(lab)

    # mask away extreme highlights/shadows
    mask = (S > 5) & (V > 30)
    if mask.sum() < 100:
        mask = np.ones_like(S, dtype=bool)

    feats = []
    for ch in (H, S, V, Lc, ac, bc):
        vals = ch[mask].astype(np.float32)
        feats.extend([float(vals.mean()), float(vals.std())])

    # mean skin hue/sat/value + Lab a*/b* are informative
    return np.array(feats, dtype=np.float32), Image.fromarray(crop)

def image_rule_label(feats):
    """Heuristic fallback if no model is trained yet. Returns Pink/Blue/Yellow/Pale."""
    mean_H, std_H, mean_S, std_S, mean_V, std_V, mean_L, std_L, mean_a, std_a, mean_b, std_b = feats
    # OpenCV H: 0..179, S/V: 0..255 ; Lab a*,b*: ~-128..127
    is_blue   = (90 <= mean_H <= 130) and (mean_S > 40)
    is_yellow = (mean_b > 20) and (mean_S > 30) and (mean_V > 80)
    is_pale   = (mean_S < 35) and (mean_V > 150)

    if is_blue:
        return "Blue"
    if is_yellow:
        return "Yellow"
    if is_pale:
        return "Pale"
    return "Pink"

def audio_features(wav_bytes):
    """Extract audio features: duration, RMS, ZCR, spectral centroid."""
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if mono.size < 2:
        return None
    # trim light silence
    thr = 0.003
    nz = np.where(np.abs(mono) > thr)[0]
    if nz.size > 10:
        mono = mono[nz[0]:nz[-1]+1]

    dur = len(mono) / sr
    rms = float(np.sqrt(np.mean(mono**2)))
    zcr = float(np.mean((mono[:-1] * mono[1:]) < 0))

    win = np.hanning(len(mono)) if len(mono) > 1024 else np.ones_like(mono)
    X = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), 1.0/sr)
    centroid = float((freqs * X).sum() / (X.sum() + 1e-9))

    return np.array([dur, rms, zcr, centroid], dtype=np.float32)

def audio_rule_label(feats):
    """Heuristic fallback for cry detection."""
    dur, rms, zcr, centroid = feats
    loud = rms > 0.01
    voiced = zcr > 0.03
    long_enough = dur >= 1.5
    return "Cry" if (loud and voiced and long_enough) else "No-Cry"

# -----------------------------
# Image Assist + ML
# -----------------------------
st.header("📷 Skin Color Assist (Image)")

img_in = st.file_uploader("Upload a newborn photo (JPG/PNG). Frame face/torso if possible.", type=["jpg","jpeg","png"])
img_label_pred = None
img_feats = None
preview = None

if img_in:
    pil = Image.open(img_in)
    img_feats, preview = image_features(pil)
    st.image(preview, caption="Center crop analyzed", use_container_width=True)

    # ML prediction if model exists
    if st.session_state.img_model is not None:
        pred_idx = int(st.session_state.img_model.predict(img_feats.reshape(1,-1))[0])
        classes = ["Pink","Blue","Yellow","Pale"]
        img_label_pred = classes[pred_idx]
        st.success(f"ML prediction: **{img_label_pred}**")
    else:
        # heuristic
        img_label_pred = image_rule_label(img_feats)
        st.info(f"Heuristic suggestion: **{img_label_pred}** (train ML below to override)")

with st.expander("🤖 Train Image Classifier (few-shot)"):
    st.caption("Add a few labeled examples, then train a tiny model. Labels: Pink / Blue / Yellow / Pale.")
    train_cols = st.columns(3)
    with train_cols[0]:
        lbl = st.selectbox("Label this uploaded image as:", ["—", "Pink", "Blue", "Yellow", "Pale"])
        if img_in and img_feats is not None and lbl != "—" and st.button("➕ Add image sample"):
            st.session_state.img_samples_X.append(img_feats)
            st.session_state.img_samples_y.append(lbl)
            st.success(f"Added sample: {lbl} (total: {len(st.session_state.img_samples_y)})")

    with train_cols[1]:
        if st.button("🧹 Clear image dataset"):
            st.session_state.img_samples_X, st.session_state.img_samples_y = [], []
            st.session_state.img_model = None
            st.warning("Image dataset cleared.")

    with train_cols[2]:
        if st.session_state.img_samples_X:
            X = np.vstack(st.session_state.img_samples_X)
            y_str = np.array(st.session_state.img_samples_y)
            # map labels to 0..3
            classes = ["Pink","Blue","Yellow","Pale"]
            y = np.array([classes.index(s) for s in y_str])
            # simple train/test split for show
            try:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
                model = LogisticRegression(max_iter=2000, multi_class="auto")
                model.fit(Xtr, ytr)
                acc = accuracy_score(yte, model.predict(Xte))
                st.info(f"Test accuracy (demo): {acc:.2f}")
            except Exception:
                model = LogisticRegression(max_iter=2000, multi_class="auto")
                model.fit(X, y)
                st.caption("Not enough samples for a test split — trained on all data.")

            st.session_state.img_model = model
            st.success("✅ Image model trained!")

# -----------------------------
# Audio Assist + ML
# -----------------------------
st.header("🎙️ Cry Detection (Audio)")

aud_in = st.file_uploader("Upload a short audio of the newborn (WAV/OGG recommended)", type=["wav","ogg"])
aud_label_pred = None
aud_feats = None

if aud_in:
    wav_bytes = aud_in.read()
    aud_feats = audio_features(wav_bytes)
    if aud_feats is None:
        st.error("Could not read audio. Please upload WAV/OGG.")
    else:
        # ML prediction if model exists
        if st.session_state.aud_model is not None:
            proba = float(st.session_state.aud_model.predict_proba(aud_feats.reshape(1,-1))[0,1])
            aud_label_pred = "Cry" if proba >= 0.5 else "No-Cry"
            st.success(f"ML prediction: **{aud_label_pred}** (p={proba:.2f})")
        else:
            aud_label_pred = audio_rule_label(aud_feats)
            st.info(f"Heuristic suggestion: **{aud_label_pred}** (train ML below to override)")

with st.expander("🤖 Train Audio Classifier (few-shot)"):
    st.caption("Add a few labeled clips (Cry / No-Cry), then train a tiny model.")
    cols = st.columns(3)
    with cols[0]:
        lbl = st.selectbox("Label uploaded clip:", ["—", "Cry", "No-Cry"])
        if aud_in and aud_feats is not None and lbl != "—" and st.button("➕ Add audio sample"):
            st.session_state.aud_samples_X.append(aud_feats)
            st.session_state.aud_samples_y.append(1 if lbl == "Cry" else 0)
            st.success(f"Added sample: {lbl} (total: {len(st.session_state.aud_samples_y)})")
    with cols[1]:
        if st.button("🧹 Clear audio dataset"):
            st.session_state.aud_samples_X, st.session_state.aud_samples_y = [], []
            st.session_state.aud_model = None
            st.warning("Audio dataset cleared.")
    with cols[2]:
        if st.session_state.aud_samples_X:
            X = np.vstack(st.session_state.aud_samples_X)
            y = np.array(st.session_state.aud_samples_y)
            try:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
                model = LogisticRegression(max_iter=1000)
                model.fit(Xtr, ytr)
                acc = accuracy_score(yte, model.predict(Xte))
                st.info(f"Test accuracy (demo): {acc:.2f}")
            except Exception:
                model = LogisticRegression(max_iter=1000)
                model.fit(X, y)
                st.caption("Not enough samples for test split — trained on all data.")
            st.session_state.aud_model = model
            st.success("✅ Audio model trained!")

st.write("---")

# -----------------------------
# Assessment (prefilled from assists)
# -----------------------------
st.header("🩺 Newborn Assessment")

col1, col2 = st.columns(2)
with col1:
    # Prefill 'crying' from audio suggestion/pred
    crying_idx = 0 if aud_label_pred == "Cry" else 1 if aud_label_pred else 0
    crying = st.radio("Crying within 30 sec?", ["Yes", "No"], index=crying_idx)

    # Prefill 'color' from image suggestion/pred
    color_options = ["Pink", "Blue", "Yellow", "Pale"]
    color_idx = color_options.index(img_label_pred) if img_label_pred in color_options else 0
    color = st.radio("Skin color", color_options, index=color_idx)

with col2:
    breathing = st.radio("Visible chest movement?", ["Yes", "No"], index=0)
    movement = st.radio("Any body movement?", ["Yes", "No"], index=0)
    hr = st.slider("Heart Rate (bpm)", 0, 200, 120, step=5, help="Optional")
    cry_time = st.slider("Time to first cry (sec)", 0, 180, 20, step=5)

st.caption("You can override any prefilled value. Assists are suggestions only.")

# -----------------------------
# Risk Engine
# -----------------------------
def compute_risk(crying, breathing, color, movement, hr, cry_time, img_src=None, aud_src=None):
    score = 0
    why = []

    if crying == "No":
        score += 3; why.append("No cry within 30s")
    if breathing == "No":
        score += 4; why.append("No visible breathing")
    if color in ["Blue", "Pale", "Yellow"]:
        score += 2; why.append(f"Skin color: {color}")
    if movement == "No":
        score += 2; why.append("No body movement")
    if hr < 100:
        score += 3; why.append(f"Low heart rate ({hr} bpm)")
    if cry_time > 30:
        score += 2; why.append(f"Delayed first cry ({cry_time}s)")

    # Assist provenance
    if img_src:
        why.append(f"Image assist: {img_src}")
    if aud_src:
        why.append(f"Audio assist: {aud_src}")

    if score >= 7 or (crying == "No" and breathing == "No"):
        level, color_code = "Critical", "red"
    elif score >= 3:
        level, color_code = "Caution", "yellow"
    else:
        level, color_code = "Normal", "green"
    return {"score": score, "level": level, "badge": color_code, "why": why}

img_src = f"pred={img_label_pred}" if img_label_pred else None
aud_src = f"pred={aud_label_pred}" if aud_label_pred else None

if st.button("🧠 Analyze Risk"):
    result = compute_risk(crying, breathing, color, movement, hr, cry_time, img_src, aud_src)

    if result["badge"] == "red":
        st.error(f"🔴 Risk: {result['level']} (score {result['score']})")
        st.markdown("- Begin **ventilation** if trained\n- **Stimulate**: rub back, flick soles\n- **Keep warm**\n- **Escalate immediately**\n- **Reassess in 30s**")
    elif result["badge"] == "yellow":
        st.warning(f"🟡 Risk: {result['level']} (score {result['score']})")
        st.markdown("- **Stimulate** gently & clear airway\n- **Keep warm** (skin-to-skin)\n- **Reassess in 30s**")
    else:
        st.success(f"🟢 Risk: {result['level']} (score {result['score']})")
        st.markdown("- **Keep warm** & monitor\n- Initiate early breastfeeding when appropriate")

    st.markdown("**Why:** " + "; ".join(result["why"]))

    # Log case
    st.session_state.case_log.append({
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "case_id": st.session_state.case_id,
        "crying": crying, "breathing": breathing, "color": color, "movement": movement,
        "hr": hr, "cry_time": cry_time,
        "img_pred": img_label_pred, "aud_pred": aud_label_pred,
        "score": result["score"], "risk": result["level"]
    })
    st.write("---")

# -----------------------------
# History / Export
# -----------------------------
st.header("🗂️ Case Log")
if st.session_state.case_log:
    df = pd.DataFrame(st.session_state.case_log)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{st.session_state.case_id}_log.csv", mime="text/csv")
else:
    st.caption("No cases yet. Run an analysis to log one.")

st.caption("© NeoBreath Hackathon Demo — Image & audio assists are suggestions only; clinical validation required.")
