import streamlit as st
import numpy as np
from PIL import Image
import io
import os
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Image Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }

  .stApp {
    background-color: #0d0f14;
    color: #e0e4ef;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background-color: #131620;
    border-right: 1px solid #1e2235;
  }

  section[data-testid="stSidebar"] .stMarkdown h2,
  section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #7b8cde;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }

  /* Hero header */
  .hero-header {
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid #1e2235;
    margin-bottom: 2rem;
  }

  .hero-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2rem;
    font-weight: 600;
    color: #ffffff;
    letter-spacing: -0.02em;
    margin: 0;
  }

  .hero-title span {
    color: #5b6af0;
  }

  .hero-sub {
    font-size: 0.9rem;
    color: #6b7499;
    margin-top: 0.4rem;
    font-weight: 300;
  }

  /* Upload zone */
  .upload-zone {
    border: 1.5px dashed #2a3050;
    border-radius: 10px;
    padding: 2.5rem;
    text-align: center;
    background: #111420;
    transition: border-color 0.2s;
  }

  /* Prediction card */
  .pred-card {
    background: #131620;
    border: 1px solid #1e2235;
    border-radius: 10px;
    padding: 1.5rem;
    margin-bottom: 1rem;
  }

  .pred-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #5b6af0;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
  }

  .pred-class {
    font-size: 1.8rem;
    font-weight: 600;
    color: #ffffff;
    line-height: 1.2;
  }

  .pred-confidence {
    font-size: 0.9rem;
    color: #6b7499;
    margin-top: 0.3rem;
  }

  /* Confidence bar custom */
  .conf-bar-wrap {
    background: #1e2235;
    border-radius: 4px;
    height: 6px;
    margin-top: 0.8rem;
    overflow: hidden;
  }

  .conf-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #5b6af0, #7b8cde);
  }

  /* Tag badge */
  .badge {
    display: inline-block;
    background: #1a1f35;
    border: 1px solid #2a3050;
    border-radius: 4px;
    padding: 0.15rem 0.5rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #7b8cde;
    margin-right: 0.4rem;
    margin-top: 0.4rem;
  }

  /* Metric strip */
  .metric-strip {
    display: flex;
    gap: 1rem;
    padding: 1rem 1.2rem;
    background: #111420;
    border: 1px solid #1e2235;
    border-radius: 8px;
    margin-bottom: 1.5rem;
  }

  .metric-item {
    flex: 1;
    text-align: center;
  }

  .metric-val {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.2rem;
    font-weight: 600;
    color: #ffffff;
  }

  .metric-lbl {
    font-size: 0.7rem;
    color: #6b7499;
    letter-spacing: 0.05em;
    margin-top: 0.2rem;
  }

  /* Divider */
  .section-divider {
    border: none;
    border-top: 1px solid #1e2235;
    margin: 1.5rem 0;
  }

  /* Streamlit overrides */
  .stFileUploader > label { color: #6b7499 !important; font-size: 0.85rem; }
  .stSelectbox > label, .stSlider > label { color: #6b7499 !important; font-size: 0.8rem; }
  div[data-testid="stFileUploadDropzone"] {
    background: #111420 !important;
    border: 1.5px dashed #2a3050 !important;
    border-radius: 8px !important;
  }
  .stButton > button {
    background: #5b6af0 !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    width: 100%;
  }
  .stButton > button:hover {
    background: #4a58d8 !important;
  }
  .element-container .stMarkdown p { color: #9ba3c0; }
</style>
""", unsafe_allow_html=True)


# ─── Model Loading ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_type: str, model_path: str = None):
    """Load model; falls back to demo mode if no file provided."""
    if model_path and os.path.exists(model_path):
        try:
            if model_type == "Keras (.h5)" and model_path.endswith(".h5"):
                import tensorflow as tf
                return tf.keras.models.load_model(model_path), "keras"
            elif model_type == "PyTorch (.pt)" and model_path.endswith(".pt"):
                import torch
                model = torch.load(model_path, map_location="cpu")
                model.eval()
                return model, "torch"
        except Exception as e:
            st.warning(f"Could not load model: {e}. Running in demo mode.")
    return None, "demo"


# ─── Preprocessing ───────────────────────────────────────────────────────────
def preprocess_image(img: Image.Image, target_size=(224, 224), framework="demo"):
    img = img.convert("RGB").resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    if framework == "keras":
        return np.expand_dims(arr, axis=0)
    elif framework == "torch":
        import torch
        return torch.tensor(arr.transpose(2, 0, 1)).unsqueeze(0)
    return np.expand_dims(arr, axis=0)


# ─── Prediction ──────────────────────────────────────────────────────────────
IMAGENET_LABELS = [
    "tench", "goldfish", "great white shark", "tiger shark", "hammerhead shark",
    "electric ray", "stingray", "cock", "hen", "ostrich", "brambling", "goldfinch",
    "house finch", "junco", "indigo bunting", "American robin", "bulbul", "jay",
    "magpie", "chickadee", "water ouzel", "kite", "bald eagle", "vulture",
    "great grey owl", "fire salamander", "smooth newt", "newt", "spotted salamander",
    "axolotl", "American bullfrog", "tree frog", "tailed frog", "loggerhead turtle",
]

DEMO_CLASSES = {
    "cat": 0.72, "dog": 0.15, "bird": 0.08, "rabbit": 0.03, "hamster": 0.02
}

def predict(model, framework: str, img_tensor, top_k: int = 5, labels=None):
    if framework == "demo":
        time.sleep(0.4)
        classes = list(DEMO_CLASSES.keys())
        probs = list(DEMO_CLASSES.values())
        noise = np.random.dirichlet(np.ones(len(classes)) * 0.3)
        probs = np.array(probs) * 0.8 + noise * 0.2
        probs /= probs.sum()
        sorted_idx = np.argsort(probs)[::-1][:top_k]
        return [(classes[i], float(probs[i])) for i in sorted_idx]

    if framework == "keras":
        preds = model.predict(img_tensor)[0]
    elif framework == "torch":
        import torch
        with torch.no_grad():
            preds = torch.softmax(model(img_tensor), dim=1)[0].numpy()

    top_idx = np.argsort(preds)[::-1][:top_k]
    label_list = labels or [f"Class {i}" for i in range(len(preds))]
    return [(label_list[i], float(preds[i])) for i in top_idx]


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### Model")
    model_type = st.selectbox(
        "Framework",
        ["Demo Mode", "Keras (.h5)", "PyTorch (.pt)"],
        help="Select the framework of your saved model.",
    )

    model_file = None
    if model_type != "Demo Mode":
        model_file = st.file_uploader(
            "Upload model file",
            type=["h5", "pt"],
            help="Upload your trained model weights file.",
        )

    st.markdown("### Preprocessing")
    input_size = st.selectbox("Input resolution", ["224×224", "256×256", "299×299", "512×512"])
    w, h = [int(x) for x in input_size.replace("×", "x").split("x")]

    st.markdown("### Output")
    top_k = st.slider("Top-K predictions", 1, 10, 5)

    st.markdown("---")
    st.markdown("### Labels (optional)")
    labels_text = st.text_area(
        "One label per line",
        placeholder="cat\ndog\nbird\n...",
        height=120,
        help="Paste your class labels, one per line. Must match model output order.",
    )
    user_labels = [l.strip() for l in labels_text.strip().splitlines() if l.strip()] or None

    st.markdown("---")
    st.caption("Built with Streamlit · Supports Keras & PyTorch")


# ─── Main Layout ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <h1 class="hero-title">Image <span>Classifier</span></h1>
  <p class="hero-sub">Upload an image → get real-time predictions from your model</p>
</div>
""", unsafe_allow_html=True)

# Load model
model_path = None
if model_file:
    tmp_path = f"/tmp/{model_file.name}"
    with open(tmp_path, "wb") as f:
        f.write(model_file.getbuffer())
    model_path = tmp_path

framework_key = "demo" if model_type == "Demo Mode" else ("keras" if "Keras" in model_type else "torch")
model, framework = load_model(model_type, model_path)

# Status strip
mode_label = "Demo Mode" if framework == "demo" else f"{model_type} — loaded ✓"
st.markdown(f"""
<div class="metric-strip">
  <div class="metric-item">
    <div class="metric-val">{mode_label}</div>
    <div class="metric-lbl">Active model</div>
  </div>
  <div class="metric-item">
    <div class="metric-val">{w}×{h}</div>
    <div class="metric-lbl">Input resolution</div>
  </div>
  <div class="metric-item">
    <div class="metric-val">Top-{top_k}</div>
    <div class="metric-lbl">Predictions shown</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Two-column layout
col_upload, col_results = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("#### Upload Image")
    uploaded = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tiff"],
        label_visibility="collapsed",
    )

    if uploaded:
        img = Image.open(io.BytesIO(uploaded.read()))
        st.image(img, caption=f"{uploaded.name}  ·  {img.size[0]}×{img.size[1]}px", use_container_width=True)

        st.markdown(f"""
        <div style="margin-top:0.6rem;">
          <span class="badge">Format: {img.format or uploaded.name.split('.')[-1].upper()}</span>
          <span class="badge">Mode: {img.mode}</span>
          <span class="badge">Size: {round(uploaded.size/1024, 1)} KB</span>
        </div>
        """, unsafe_allow_html=True)

        run_btn = st.button("▶ Run Prediction", use_container_width=True)
    else:
        st.markdown("""
        <div class="upload-zone">
          <div style="font-size:2rem;margin-bottom:0.5rem;">📂</div>
          <div style="color:#6b7499;font-size:0.9rem;">Drag & drop or click to upload</div>
          <div style="color:#3a4060;font-size:0.75rem;margin-top:0.4rem;">JPG · PNG · BMP · WebP · TIFF</div>
        </div>
        """, unsafe_allow_html=True)
        run_btn = False

with col_results:
    st.markdown("#### Predictions")

    if not uploaded:
        st.markdown("""
        <div style="color:#3a4060;font-size:0.9rem;padding:3rem 1rem;text-align:center;border:1px dashed #1e2235;border-radius:10px;">
          Upload an image to see predictions
        </div>
        """, unsafe_allow_html=True)

    elif run_btn or (uploaded and "last_file" not in st.session_state):
        st.session_state["last_file"] = uploaded.name

        with st.spinner("Running inference..."):
            img_rgb = img.convert("RGB")
            tensor = preprocess_image(img_rgb, target_size=(w, h), framework=framework)
            results = predict(model, framework, tensor, top_k=top_k, labels=user_labels)
            st.session_state["results"] = results

    if "results" in st.session_state and uploaded:
        results = st.session_state["results"]
        top_class, top_conf = results[0]

        # Top prediction card
        st.markdown(f"""
        <div class="pred-card">
          <div class="pred-label">Top prediction</div>
          <div class="pred-class">{top_class.title()}</div>
          <div class="pred-confidence">{top_conf*100:.1f}% confidence</div>
          <div class="conf-bar-wrap">
            <div class="conf-bar-fill" style="width:{top_conf*100:.1f}%"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("**All predictions**")

        # Probability chart
        chart_data = {cls.title(): round(prob * 100, 2) for cls, prob in results}
        st.bar_chart(chart_data, height=200, color="#5b6af0")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Ranked list
        for rank, (cls, prob) in enumerate(results, 1):
            pct = prob * 100
            bar_w = int(pct)
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.6rem;">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#3a4060;width:1.2rem;">#{rank}</div>
              <div style="flex:1;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                  <span style="font-size:0.85rem;color:#c0c6e0;">{cls.title()}</span>
                  <span style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;color:#7b8cde;">{pct:.1f}%</span>
                </div>
                <div class="conf-bar-wrap">
                  <div class="conf-bar-fill" style="width:{bar_w}%;opacity:{0.4 + 0.6*(1-rank/len(results)):.2f}"></div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        if framework == "demo":
            st.info("ℹ️ Running in Demo Mode — upload a real `.h5` or `.pt` model via the sidebar to get true predictions.")
