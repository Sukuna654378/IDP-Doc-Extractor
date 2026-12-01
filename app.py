import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow import keras

from pipeline.confidence_gate import tokenize_bilingual, aggregate_entities_with_gate

st.set_page_config(
    page_title="IDP Bilingual Extractor | Vision CNN + Bi-RNN NER",
    page_icon="📄",
    layout="wide",
)

# Subtle dark-friendly styling for entity badges and KPI cards
st.markdown("""
<style>
.ent-badge {
    display: inline-block;
    padding: 3px 8px;
    margin: 2px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.92rem;
}
.ent-PER { background-color: #1e3a5f; color: #93c5fd; border: 1px solid #3b82f6; }
.ent-ORG { background-color: #14532d; color: #86efac; border: 1px solid #22c55e; }
.ent-LOC { background-color: #581c87; color: #d8b4fe; border: 1px solid #a855f7; }
.ent-O   { color: #e5e7eb; padding: 3px 2px; }
.ent-tag { font-size: 0.72rem; opacity: 0.85; margin-left: 4px; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    custom_cnn = keras.models.load_model("artifacts/best_vision_custom_cnn.keras")
    mobilenet = keras.models.load_model("artifacts/best_vision_mobilenetv2.keras")
    bigru_ner = keras.models.load_model("artifacts/best_ner_bigru.keras")
    bilstm_ner = keras.models.load_model("artifacts/best_ner_bilstm.keras")

    with open("artifacts/ahcd_meta.json", "r", encoding="utf-8") as f:
        ahcd_meta = json.load(f)
    with open("artifacts/vision_metrics.json", "r", encoding="utf-8") as f:
        vision_metrics = json.load(f)
    with open("artifacts/ner_vocab.pkl", "rb") as f:
        ner_vocab = pickle.load(f)
    with open("artifacts/ner_metrics.json", "r", encoding="utf-8") as f:
        ner_metrics = json.load(f)

    demo_npz = np.load("artifacts/vision_demo_samples.npz")
    ner_df = pd.read_csv("artifacts/ner_comparison.csv")

    return {
        "custom_cnn": custom_cnn,
        "mobilenet": mobilenet,
        "bigru_ner": bigru_ner,
        "bilstm_ner": bilstm_ner,
        "ahcd_meta": ahcd_meta,
        "vision_metrics": vision_metrics,
        "ner_vocab": ner_vocab,
        "ner_metrics": ner_metrics,
        "demo_X": demo_npz["X_demo"],
        "demo_y": demo_npz["y_demo"],
        "ner_df": ner_df,
    }

def compute_gradcam_overlay(model: keras.Model, img_32: np.ndarray) -> Image.Image:
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer("last_conv").output, model.output],
    )
    batch = tf.convert_to_tensor(img_32[np.newaxis, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(batch, training=False)
        if isinstance(conv_out, (list, tuple)):
            conv_out = conv_out[0]
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        pred_idx = int(tf.argmax(preds[0]))
        loss = preds[:, pred_idx]

    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0.0) / (tf.reduce_max(cam) + 1e-8)
    cam_np = cam.numpy()

    # Resize heatmap to 160x160 for crisp UI rendering
    base_gray = Image.fromarray((img_32.squeeze() * 255).astype(np.uint8)).resize((160, 160), Image.NEAREST).convert("RGB")
    cam_resized = np.array(Image.fromarray((cam_np * 255).astype(np.uint8)).resize((160, 160), Image.BILINEAR)) / 255.0

    # Apply red-yellow-blue heat tint
    heat_rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    heat_rgb[..., 0] = (np.clip(1.5 - np.abs(4 * cam_resized - 3), 0, 1) * 255).astype(np.uint8)
    heat_rgb[..., 1] = (np.clip(1.5 - np.abs(4 * cam_resized - 2), 0, 1) * 255).astype(np.uint8)
    heat_rgb[..., 2] = (np.clip(1.5 - np.abs(4 * cam_resized - 1), 0, 1) * 255).astype(np.uint8)

    blended = Image.blend(base_gray, Image.fromarray(heat_rgb), alpha=0.48)
    return blended

assets = load_assets()

# --- SIDEBAR: MODEL & BUSINESS RISK CONTROLS ---
st.sidebar.title("⚙️ IDP Control Plane")
ner_choice = st.sidebar.selectbox(
    "Sequence NER Backbone (Volet RNN)",
    ["Bi-GRU (Best Overall F1: 74.74%)", "Bi-LSTM (Best Recall: 75.05%)"],
)
vision_choice = st.sidebar.selectbox(
    "Vision Glyph Backbone (Volet CNN)",
    ["Custom 2D-CNN (93.61% Acc | 160K params)", "MobileNetV2 Transfer (62.82% Acc | 2.29M params)"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ Business Confidence Gate")
conf_threshold = st.sidebar.slider(
    "Automation Confidence Threshold (%)",
    min_value=50,
    max_value=99,
    value=80,
    step=1,
    help="Tokens or characters below this threshold are automatically routed to the Human Audit Queue.",
) / 100.0

manual_mins = st.sidebar.number_input("Manual Review Time / Doc (mins)", min_value=1.0, max_value=30.0, value=4.5, step=0.5)
hourly_rate = st.sidebar.number_input("Analyst Hourly Cost ($)", min_value=5.0, max_value=100.0, value=18.0, step=1.0)

st.title("📄 Intelligent Document Processing (IDP) & Bilingual Entity Extractor")
st.caption("End-to-End Document Automation: 2D-CNN + Grad-CAM Vision Verification paired with Bilingual French/Arabic Bi-RNN Named Entity Recognition.")

tab1, tab2, tab3 = st.tabs([
    "1. Bilingual NER & ERP Confidence Gate",
    "2. Arabic Glyph Vision & Grad-CAM",
    "3. Architecture Benchmarks & Report Artifacts",
])

# ==============================================================================
# TAB 1: BILINGUAL NER & CONFIDENCE GATE
# ==============================================================================
with tab1:
    presets = {
        "French Corporate Dispatch (FR)": "Le directeur général Karim Bennani a signé un partenariat stratégique entre Attijariwafa Bank et Maroc Telecom à Casablanca.",
        "Arabic Business News (AR)": "أعلن الوزير ناصر بوريطة عن اتفاقية اقتصادية جديدة بين المملكة المغربية والاتحاد الأوروبي في مدينة الرباط .",
        "French Legal / KYC Memo (FR)": "La société OCP Group basée à Khouribga a mandaté Claire Moreau pour auditer les opérations logistiques de Tanger Med.",
        "Arabic Institutional Record (AR)": "استقبلت جامعة محمد الخامس في الرباط وفدا من منظمة اليونسكو برئاسة أحمد التوفيق لمناقشة مشاريع الذكاء الاصطناعي .",
    }

    col_preset, col_lang = st.columns([2, 1])
    with col_preset:
        selected_preset = st.selectbox("Load Sample B2B Document Snippet", list(presets.keys()))
    with col_lang:
        st.info(f"Active Gate: **{conf_threshold*100:.0f}%** min confidence")

    doc_text = st.text_area("Document Text (French or Arabic)", value=presets[selected_preset], height=95)

    if st.button("🚀 Extract Entities & Run Confidence Gate", type="primary"):
        tokens = tokenize_bilingual(doc_text)
        if not tokens:
            st.warning("Please enter at least one word.")
        else:
            vocab = assets["ner_vocab"]
            max_len = vocab["max_len"]
            word2idx = vocab["word2idx"]
            idx2tag = vocab["idx2tag"]

            clipped_tokens = tokens[:max_len]
            seq = np.zeros((1, max_len), dtype=np.int32)
            for j, tok in enumerate(clipped_tokens):
                seq[0, j] = word2idx.get(tok.lower(), 1)

            ner_model = assets["bigru_ner"] if "Bi-GRU" in ner_choice else assets["bilstm_ner"]
            probs = ner_model.predict(seq, verbose=0)[0][: len(clipped_tokens)]
            pred_ids = np.argmax(probs, axis=-1)
            pred_tags = [idx2tag[int(i)] for i in pred_ids]
            pred_confs = [float(probs[j, pred_ids[j]]) for j in range(len(clipped_tokens))]

            gate_res = aggregate_entities_with_gate(
                clipped_tokens,
                pred_tags,
                pred_confs,
                threshold=conf_threshold,
                manual_mins_per_doc=manual_mins,
                hourly_analyst_cost=hourly_rate,
            )

            # KPI Metrics Row
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Routing Decision", "AUTO-ERP" if gate_res["stp_approved"] else "HUMAN AUDIT")
            k2.metric("Entities Extracted", gate_res["entities_count"])
            k3.metric("Flagged Uncertain Tokens", gate_res["flagged_tokens_count"])
            k4.metric("Est. Time & Cost Saved", f"{gate_res['minutes_saved']}m (${gate_res['cost_saved_usd']})")

            # Highlighted Token Stream
            st.subheader("Annotated Entity Stream")
            html_tokens = []
            for tok, tag, conf in zip(clipped_tokens, pred_tags, pred_confs):
                if tag == "O":
                    html_tokens.append(f'<span class="ent-O">{tok}</span>')
                else:
                    ent_cat = tag.split("-")[1]
                    html_tokens.append(
                        f'<span class="ent-badge ent-{ent_cat}" title="Conf: {conf*100:.1f}%">'
                        f'{tok}<span class="ent-tag">{tag} ({conf*100:.0f}%)</span></span>'
                    )
            st.markdown(f'<div style="line-height: 2.2; padding: 12px; border-radius: 8px; border: 1px solid #374151;">{" ".join(html_tokens)}</div>', unsafe_allow_html=True)

            # Split Output: Structured ERP JSON vs. Human Audit Queue
            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("📦 ERP-Ready Structured JSON")
                st.json({
                    "routing_status": gate_res["stp_status"],
                    "automation_rate_pct": gate_res["automation_rate_pct"],
                    "extracted_entities": gate_res["structured_entities"],
                })
            with c_right:
                st.subheader("🔍 Human-in-the-Loop Audit Queue")
                if gate_res["audit_queue"]:
                    st.dataframe(pd.DataFrame(gate_res["audit_queue"]), use_container_width=True)
                else:
                    st.success("All tokens cleared the confidence threshold. Zero manual review required.")

# ==============================================================================
# TAB 2: VISION CNN & GRAD-CAM GLYPH VERIFIER
# ==============================================================================
with tab2:
    st.subheader("Handwritten Arabic Character Recognition & Grad-CAM Explainability")
    class_names = assets["ahcd_meta"]["class_names"]

    mode = st.radio("Input Source", ["Select AHCD Test Glyph (28 Classes)", "Upload Custom Character Image"], horizontal=True)

    if mode == "Select AHCD Test Glyph (28 Classes)":
        chosen_idx = st.selectbox(
            "Choose Test Character",
            range(len(class_names)),
            format_func=lambda i: f"Class {i:02d} — {class_names[i]}",
        )
        img_32 = assets["demo_X"][chosen_idx]
        true_label = class_names[int(assets["demo_y"][chosen_idx])]
    else:
        uploaded = st.file_uploader("Upload a character image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("L").resize((32, 32))
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0
            # Invert automatically if background is bright (paper scan)
            if arr.mean() > 0.5:
                arr = 1.0 - arr
            img_32 = arr[..., np.newaxis]
            true_label = "Custom Upload"
        else:
            img_32 = assets["demo_X"][0]
            true_label = class_names[0]

    v_model = assets["custom_cnn"] if "Custom" in vision_choice else assets["mobilenet"]
    probs = v_model.predict(img_32[np.newaxis, ...], verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx])
    pred_label = class_names[pred_idx]

    col_img, col_cam, col_stats = st.columns([1, 1, 2])
    with col_img:
        st.image(
            Image.fromarray((img_32.squeeze() * 255).astype(np.uint8)).resize((160, 160), Image.NEAREST),
            caption=f"Input 32×32 Glyph ({true_label})",
        )
    with col_cam:
        cam_img = compute_gradcam_overlay(assets["custom_cnn"], img_32)
        st.image(cam_img, caption="Grad-CAM Stroke Attribution")
    with col_stats:
        st.metric("Predicted Arabic Character", pred_label, delta=f"Confidence: {pred_conf*100:.2f}%")
        if pred_conf >= conf_threshold:
            st.success(f"OCR Gate: **AUTO-VERIFIED** (≥ {conf_threshold*100:.0f}% threshold)")
        else:
            st.warning(f"OCR Gate: **FLAGGED FOR VISUAL REVIEW** (< {conf_threshold*100:.0f}% threshold)")

        top3_idx = np.argsort(probs)[::-1][:3]
        top3_df = pd.DataFrame({
            "Candidate Character": [class_names[i] for i in top3_idx],
            "Probability (%)": [round(float(probs[i]) * 100, 2) for i in top3_idx],
        })
        st.table(top3_df)

# ==============================================================================
# TAB 3: ARCHITECTURE BENCHMARKS & REPORT ARTIFACTS
# ==============================================================================
with tab3:
    st.subheader("Volet RNN: Bilingual French & Arabic NER Benchmark (seqeval Entity F1)")
    st.dataframe(assets["ner_df"], use_container_width=True)
    if os.path.exists("artifacts/plots/ner_benchmark.png"):
        st.image("artifacts/plots/ner_benchmark.png", use_container_width=True)

    st.markdown("---")
    st.subheader("Volet CNN: AHCD Custom 2D-CNN vs. MobileNetV2 Transfer Learning")
    st.dataframe(pd.DataFrame(assets["vision_metrics"]).T, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("artifacts/plots/vision_benchmark.png"):
            st.image("artifacts/plots/vision_benchmark.png", caption="Validation Accuracy Curves")
    with c2:
        if os.path.exists("artifacts/plots/vision_gradcam_grid.png"):
            st.image("artifacts/plots/vision_gradcam_grid.png", caption="Grad-CAM Attribution Grid")