import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import config
from model import get_model

# ── Load Model ────────────────────────────────────────────────
print("Loading model...")
model = get_model()
ckpt = torch.load(
    os.path.join(config.MODEL_DIR, "best_model.pth"),
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
classes = ckpt["classes"]
print("Model ready!")

transform = A.Compose([
    A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# ── Disease Info ──────────────────────────────────────────────
DISEASE_INFO = {
    "Apple___Apple_scab": "🍎 Fungal disease causing dark scab lesions on apple leaves and fruit.",
    "Apple___Black_rot": "🍎 Fungal infection causing black rotting of fruit and leaf spots.",
    "Apple___Cedar_apple_rust": "🍎 Orange-yellow rust spots caused by Gymnosporangium fungi.",
    "Apple___healthy": "🍎 Your apple plant looks perfectly healthy!",
    "Blueberry___healthy": "🫐 Your blueberry plant looks perfectly healthy!",
    "Cherry_(including_sour)___healthy": "🍒 Your cherry plant looks perfectly healthy!",
    "Cherry_(including_sour)___Powdery_mildew": "🍒 White powdery fungal coating on cherry leaves.",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "🌽 Gray rectangular lesions caused by Cercospora fungi.",
    "Corn_(maize)___Common_rust_": "🌽 Orange pustules on leaves caused by Puccinia sorghi.",
    "Corn_(maize)___Northern_Leaf_Blight": "🌽 Large tan lesions caused by Exserohilum turcicum.",
    "Corn_(maize)___healthy": "🌽 Your corn plant looks perfectly healthy!",
    "Grape___Black_rot": "🍇 Causes brown lesions and shriveled mummified fruit.",
    "Grape___Esca_(Black_Measles)": "🍇 Complex fungal disease with striped leaf discoloration.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "🍇 Dark brown spots with yellow halos on grape leaves.",
    "Grape___healthy": "🍇 Your grape plant looks perfectly healthy!",
    "Orange___Haunglongbing_(Citrus_greening)": "🍊 Serious bacterial disease causing yellowing and fruit drop.",
    "Peach___Bacterial_spot": "🍑 Water-soaked lesions that turn dark brown and crack.",
    "Peach___healthy": "🍑 Your peach plant looks perfectly healthy!",
    "Pepper,_bell___Bacterial_spot": "🫑 Dark water-soaked spots on pepper leaves and fruits.",
    "Pepper,_bell___healthy": "🫑 Your pepper plant looks perfectly healthy!",
    "Potato___Early_blight": "🥔 Concentric ring lesions on leaves from Alternaria solani.",
    "Potato___Late_blight": "🥔 Rapid water-soaked lesions from Phytophthora infestans.",
    "Potato___healthy": "🥔 Your potato plant looks perfectly healthy!",
    "Raspberry___healthy": "🍓 Your raspberry plant looks perfectly healthy!",
    "Soybean___healthy": "🌱 Your soybean plant looks perfectly healthy!",
    "Squash___Powdery_mildew": "🎃 White powdery fungal coating on squash leaves.",
    "Strawberry___Leaf_scorch": "🍓 Purple-red spots merging to cause leaf edge browning.",
    "Strawberry___healthy": "🍓 Your strawberry plant looks perfectly healthy!",
    "Tomato___Bacterial_spot": "🍅 Small dark spots with yellow halos on tomato leaves.",
    "Tomato___Early_blight": "🍅 Concentric ring lesions starting on older leaves.",
    "Tomato___Late_blight": "🍅 Water-soaked lesions turning brown-black very rapidly.",
    "Tomato___Leaf_Mold": "🍅 Pale yellow spots with olive-green mold on leaf underside.",
    "Tomato___Septoria_leaf_spot": "🍅 Small circular spots with dark borders and gray centers.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "🍅 Tiny mites causing bronze stippled leaf damage.",
    "Tomato___Target_Spot": "🍅 Circular brown spots with concentric target-like rings.",
    "Tomato___Tomato_mosaic_virus": "🍅 Mosaic pattern of light and dark green on leaves.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "🍅 Severe yellowing and upward curling of leaves.",
    "Tomato___healthy": "🍅 Your tomato plant looks perfectly healthy!",
}

TREATMENT = {
    "healthy":   "✅ No treatment needed. Maintain good watering and nutrition.",
    "Bacterial": "💊 Apply copper-based bactericides. Remove and destroy infected leaves.",
    "blight":    "🧪 Apply chlorothalonil or mancozeb fungicide. Improve drainage.",
    "rust":      "🧪 Apply sulfur-based fungicide. Improve air circulation around plants.",
    "mildew":    "🧪 Apply potassium bicarbonate or neem oil. Reduce humidity.",
    "rot":       "✂️ Remove infected tissue immediately. Apply copper fungicide.",
    "mite":      "🐛 Apply miticide or neem oil spray. Increase ambient humidity.",
    "virus":     "⚠️ No chemical cure exists. Remove infected plants to prevent spread.",
    "mold":      "💨 Improve air ventilation. Apply appropriate fungicide.",
    "scab":      "🧪 Apply fungicide early in season before symptoms appear.",
    "spot":      "🧪 Apply fungicide spray. Remove fallen infected leaves.",
}

def get_treatment(disease_name):
    for key, advice in TREATMENT.items():
        if key in disease_name.lower():
            return advice
    return "🔬 Consult a local agricultural expert for specific treatment advice."

CONFIDENCE_THRESHOLD = 60.0

def predict(image):
    if image is None:
        return {"Upload an image to begin": 1.0}, build_welcome()

    img_array = np.array(image.convert("RGB"))
    tensor = transform(image=img_array)["image"].unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)
        top5  = torch.topk(probs, 5)

    top_conf  = top5.values[0][0].item() * 100
    top_class = classes[top5.indices[0][0].item()]

    if top_conf < CONFIDENCE_THRESHOLD:
        details = f"""
## ❌ Image Not Recognized

**Confidence: {top_conf:.1f}%** — Below {CONFIDENCE_THRESHOLD}% threshold

---

This image does not appear to be a supported plant leaf, or the image quality is insufficient for reliable detection.

**Common Reasons:**
- Not a plant leaf image
- Image is blurry or poorly lit
- Leaf not from our 14 supported species
- Complex background interfering

**Tips for Better Results:**
- Use a clear, well-lit leaf photo
- Ensure the leaf fills most of the frame
- Use a plain or simple background
- Avoid blurry or dark images
        """
        return {"❌ Image not recognized": 1.0}, details

    results = {}
    for i in range(5):
        idx   = top5.indices[0][i].item()
        conf  = top5.values[0][i].item() * 100
        label = classes[idx].replace("___", " — ").replace("_", " ")
        results[label] = round(conf / 100, 4)

    top_label  = top_class.replace("___", " — ").replace("_", " ")
    info       = DISEASE_INFO.get(top_class, "No information available.")
    treatment  = get_treatment(top_class)
    is_healthy = "healthy" in top_class.lower()

    status     = "✅ HEALTHY" if is_healthy else "⚠️ DISEASE DETECTED"
    status_col = "#00ff88" if is_healthy else "#ff6b6b"

    if top_conf >= 95:
        conf_badge = "🟢 Very High"
        conf_note  = "Result is highly reliable"
    elif top_conf >= 80:
        conf_badge = "🟡 High"
        conf_note  = "Result is reliable"
    else:
        conf_badge = "🟠 Medium"
        conf_note  = "Consider a second image for confirmation"

    details = f"""
## {status}

**Detected:** {top_label}
**Confidence:** {top_conf:.2f}% — {conf_badge}
*{conf_note}*

---

### About This Condition
{info}

---

### Recommended Treatment
{treatment}

---

*Model: EfficientNetB0 · Dataset: PlantVillage · Accuracy: 99.80%*
    """
    return results, details


def build_welcome():
    return """
## 🌿 Welcome to PhytoScan AI

Upload a plant leaf image to instantly detect diseases using advanced deep learning.

---

### Supported Plants
Apple · Blueberry · Cherry · Corn · Grape · Orange
Peach · Pepper · Potato · Raspberry · Soybean
Squash · Strawberry · Tomato

### Model Information
- **Architecture:** EfficientNetB0
- **Accuracy:** 99.80% validation
- **Training:** 54,000+ images
- **Classes:** 38 disease categories
    """


# ── Premium CSS ───────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --green:       #00ff88;
    --green-dim:   #00cc66;
    --green-dark:  #004d26;
    --glass-bg:    rgba(255, 255, 255, 0.04);
    --glass-brd:   rgba(0, 255, 136, 0.18);
    --glass-blur:  blur(24px);
    --bg-dark:     #050a08;
    --text-bright: rgba(255, 255, 255, 0.92);
    --text-dim:    rgba(255, 255, 255, 0.45);
}

* {
    font-family: 'DM Sans', sans-serif !important;
    box-sizing: border-box;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

/* ── Animated background ── */
body, .gradio-container {
    background: var(--bg-dark) !important;
    min-height: 100vh;
    position: relative;
    overflow-x: hidden;
}

body::before {
    content: '';
    position: fixed;
    top: -40%;
    left: -20%;
    width: 700px;
    height: 700px;
    background: radial-gradient(circle,
        rgba(0, 255, 136, 0.12) 0%,
        transparent 70%);
    border-radius: 50%;
    animation: glow-drift-1 12s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}

body::after {
    content: '';
    position: fixed;
    bottom: -30%;
    right: -15%;
    width: 600px;
    height: 600px;
    background: radial-gradient(circle,
        rgba(0, 204, 102, 0.10) 0%,
        transparent 70%);
    border-radius: 50%;
    animation: glow-drift-2 15s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}

@keyframes glow-drift-1 {
    0%   { transform: translate(0px, 0px) scale(1); }
    33%  { transform: translate(60px, 40px) scale(1.1); }
    66%  { transform: translate(-40px, 60px) scale(0.95); }
    100% { transform: translate(80px, -30px) scale(1.05); }
}

@keyframes glow-drift-2 {
    0%   { transform: translate(0px, 0px) scale(1); }
    33%  { transform: translate(-50px, -40px) scale(1.08); }
    66%  { transform: translate(40px, -60px) scale(0.92); }
    100% { transform: translate(-70px, 30px) scale(1.06); }
}

/* ── Extra glow orbs via JS injection ── */
.glow-orb-mid {
    position: fixed;
    top: 40%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 400px;
    height: 400px;
    background: radial-gradient(circle,
        rgba(0, 255, 136, 0.06) 0%,
        transparent 70%);
    border-radius: 50%;
    animation: glow-pulse 8s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}

@keyframes glow-pulse {
    0%, 100% { opacity: 0.6; transform: translate(-50%,-50%) scale(1); }
    50%       { opacity: 1;   transform: translate(-50%,-50%) scale(1.15); }
}

/* ── Gradio container ── */
.gradio-container {
    max-width: 1160px !important;
    margin: 0 auto !important;
    padding: 24px !important;
    position: relative;
    z-index: 1;
}

/* ── Glass card base ── */
.glass-card {
    background: var(--glass-bg) !important;
    backdrop-filter: var(--glass-blur) !important;
    -webkit-backdrop-filter: var(--glass-blur) !important;
    border: 1px solid var(--glass-brd) !important;
    border-radius: 20px !important;
}

/* ── Gradio panels ── */
.gr-panel, .gr-box, .gr-form,
div[data-testid="column"] > div {
    background: var(--glass-bg) !important;
    backdrop-filter: var(--glass-blur) !important;
    border: 1px solid var(--glass-brd) !important;
    border-radius: 20px !important;
}

/* ── Image upload ── */
div[data-testid="image"] {
    border: 2px dashed rgba(0,255,136,0.35) !important;
    border-radius: 18px !important;
    background: rgba(0,255,136,0.025) !important;
    transition: all 0.4s cubic-bezier(0.23,1,0.32,1) !important;
}

div[data-testid="image"]:hover {
    border-color: var(--green) !important;
    background: rgba(0,255,136,0.055) !important;
    box-shadow:
        0 0 40px rgba(0,255,136,0.15),
        inset 0 0 40px rgba(0,255,136,0.04) !important;
}

/* ── Buttons ── */
button.primary {
    background: linear-gradient(135deg,
        #00ff88 0%, #00e077 50%, #00cc66 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    color: #021a0e !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    letter-spacing: 0.3px !important;
    padding: 14px 32px !important;
    box-shadow:
        0 4px 24px rgba(0,255,136,0.35),
        0 1px 0 rgba(255,255,255,0.2) inset !important;
    transition: all 0.3s cubic-bezier(0.23,1,0.32,1) !important;
    cursor: pointer !important;
}

button.primary:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow:
        0 12px 40px rgba(0,255,136,0.5),
        0 1px 0 rgba(255,255,255,0.25) inset !important;
}

button.primary:active {
    transform: translateY(-1px) scale(0.99) !important;
}

button.secondary {
    background: rgba(0,255,136,0.07) !important;
    border: 1px solid rgba(0,255,136,0.35) !important;
    border-radius: 14px !important;
    color: var(--green) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    transition: all 0.3s ease !important;
}

button.secondary:hover {
    background: rgba(0,255,136,0.15) !important;
    border-color: var(--green) !important;
    box-shadow: 0 4px 20px rgba(0,255,136,0.2) !important;
}

/* ── Label / results ── */
div[data-testid="label-output"] {
    background: rgba(0,255,136,0.04) !important;
    border: 1px solid rgba(0,255,136,0.12) !important;
    border-radius: 16px !important;
    padding: 16px !important;
}

/* Label bars */
div[data-testid="label-output"] .label-item {
    background: rgba(0,255,136,0.08) !important;
    border-radius: 8px !important;
    margin-bottom: 6px !important;
}

/* ── Markdown output ── */
div[data-testid="markdown"] {
    background: rgba(0,255,136,0.03) !important;
    border: 1px solid rgba(0,255,136,0.10) !important;
    border-radius: 16px !important;
    padding: 24px !important;
    color: var(--text-bright) !important;
}

div[data-testid="markdown"] h2 {
    font-family: 'Syne', sans-serif !important;
    color: var(--green) !important;
    font-size: 20px !important;
    margin-bottom: 8px !important;
}

div[data-testid="markdown"] h3 {
    font-family: 'Syne', sans-serif !important;
    color: rgba(255,255,255,0.85) !important;
    font-size: 14px !important;
    margin: 16px 0 6px !important;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

div[data-testid="markdown"] strong {
    color: var(--green) !important;
}

div[data-testid="markdown"] p {
    color: rgba(255,255,255,0.75) !important;
    line-height: 1.7 !important;
    font-size: 14px !important;
}

div[data-testid="markdown"] hr {
    border-color: rgba(0,255,136,0.15) !important;
    margin: 16px 0 !important;
}

div[data-testid="markdown"] em {
    color: rgba(255,255,255,0.4) !important;
    font-size: 12px !important;
}

/* ── Labels ── */
label span, .label-wrap span {
    color: rgba(255,255,255,0.55) !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}

/* ── Tabs ── */
div[data-testid="tabs"] > div:first-child {
    background: rgba(0,255,136,0.06) !important;
    border-radius: 14px !important;
    padding: 5px !important;
    border: 1px solid rgba(0,255,136,0.12) !important;
    gap: 4px !important;
}

div[data-testid="tabs"] button {
    border-radius: 10px !important;
    color: rgba(255,255,255,0.5) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    transition: all 0.3s ease !important;
    border: none !important;
}

div[data-testid="tabs"] button[aria-selected="true"] {
    background: linear-gradient(135deg, #00ff88, #00cc66) !important;
    color: #021a0e !important;
    box-shadow: 0 4px 16px rgba(0,255,136,0.4) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(0,255,136,0.35);
    border-radius: 10px;
}

/* ── Global text ── */
p, span, div, li {
    color: rgba(255,255,255,0.82) !important;
}

footer { display: none !important; }

/* ── Upload zone text ── */
.upload-text {
    color: rgba(255,255,255,0.4) !important;
    font-size: 13px !important;
}

/* ── Shimmer animation for header ── */
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position: 200% center; }
}

.shimmer-text {
    background: linear-gradient(
        90deg,
        #00ff88 0%,
        #ffffff 30%,
        #00cc66 50%,
        #ffffff 70%,
        #00ff88 100%
    );
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 4s linear infinite;
}

/* ── Floating particles canvas ── */
#particle-canvas {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0;
    opacity: 0.5;
}
"""

# ── Header HTML ───────────────────────────────────────────────
HEADER = """
<canvas id="particle-canvas"></canvas>
<div class="glow-orb-mid"></div>

<div style="
    text-align: center;
    padding: 52px 32px 36px;
    background: rgba(0,255,136,0.04);
    backdrop-filter: blur(30px);
    border: 1px solid rgba(0,255,136,0.18);
    border-radius: 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
">
    <!-- Corner glow accents -->
    <div style="
        position: absolute; top: -60px; left: -60px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(0,255,136,0.15), transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    "></div>
    <div style="
        position: absolute; bottom: -60px; right: -60px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(0,204,102,0.12), transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    "></div>

    <!-- Badge -->
    <div style="
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(0,255,136,0.1);
        border: 1px solid rgba(0,255,136,0.3);
        border-radius: 100px;
        padding: 6px 16px;
        margin-bottom: 20px;
    ">
        <span style="
            width: 8px; height: 8px;
            background: #00ff88;
            border-radius: 50%;
            display: inline-block;
            box-shadow: 0 0 8px #00ff88;
            animation: ping 1.5s ease infinite;
        "></span>
        <span style="
            color: #00ff88 !important;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 1.5px;
            text-transform: uppercase;
        ">AI-Powered · Real-time Detection</span>
    </div>

    <!-- Title -->
    <h1 class="shimmer-text" style="
        font-family: 'Syne', sans-serif;
        font-size: 56px;
        font-weight: 800;
        margin: 0 0 12px 0;
        letter-spacing: -2px;
        line-height: 1;
    ">🌿 PhytoScan AI</h1>

    <!-- Subtitle -->
    <p style="
        color: rgba(255,255,255,0.5) !important;
        font-size: 16px;
        margin: 0 0 28px 0;
        font-weight: 300;
        letter-spacing: 0.3px;
    ">Advanced Plant Disease Detection · EfficientNet Deep Learning</p>

    <!-- Stats pills -->
    <div style="
        display: flex;
        justify-content: center;
        gap: 12px;
        flex-wrap: wrap;
    ">
        <div style="
            background: rgba(0,255,136,0.08);
            border: 1px solid rgba(0,255,136,0.2);
            border-radius: 100px;
            padding: 8px 20px;
        ">
            <span style="color:#00ff88 !important; font-size:13px; font-weight:600;">
                ✅ 99.80% Accuracy
            </span>
        </div>
        <div style="
            background: rgba(0,255,136,0.08);
            border: 1px solid rgba(0,255,136,0.2);
            border-radius: 100px;
            padding: 8px 20px;
        ">
            <span style="color:#00ff88 !important; font-size:13px; font-weight:600;">
                🌱 38 Disease Classes
            </span>
        </div>
        <div style="
            background: rgba(0,255,136,0.08);
            border: 1px solid rgba(0,255,136,0.2);
            border-radius: 100px;
            padding: 8px 20px;
        ">
            <span style="color:#00ff88 !important; font-size:13px; font-weight:600;">
                ⚡ Instant Results
            </span>
        </div>
        <div style="
            background: rgba(0,255,136,0.08);
            border: 1px solid rgba(0,255,136,0.2);
            border-radius: 100px;
            padding: 8px 20px;
        ">
            <span style="color:#00ff88 !important; font-size:13px; font-weight:600;">
                🤖 EfficientNetB0
            </span>
        </div>
    </div>
</div>

<style>
@keyframes ping {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.6; transform: scale(1.3); }
}
</style>

<script>
// ── Floating particles ──────────────────────────────────────
window.addEventListener('load', () => {
    const canvas = document.getElementById('particle-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;

    window.addEventListener('resize', () => {
        canvas.width  = window.innerWidth;
        canvas.height = window.innerHeight;
    });

    const particles = Array.from({ length: 55 }, () => ({
        x:    Math.random() * canvas.width,
        y:    Math.random() * canvas.height,
        r:    Math.random() * 1.8 + 0.4,
        dx:   (Math.random() - 0.5) * 0.4,
        dy:   (Math.random() - 0.5) * 0.4,
        a:    Math.random() * 0.5 + 0.1,
    }));

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach(p => {
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(0, 255, 136, ${p.a})`;
            ctx.shadowBlur  = 6;
            ctx.shadowColor = '#00ff88';
            ctx.fill();

            p.x += p.dx;
            p.y += p.dy;

            if (p.x < 0 || p.x > canvas.width)  p.dx *= -1;
            if (p.y < 0 || p.y > canvas.height)  p.dy *= -1;
        });
        requestAnimationFrame(draw);
    }
    draw();
});
</script>
"""

STATS = """
<div style="
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-top: 28px;
">
    <div style="
        background: rgba(0,255,136,0.05);
        border: 1px solid rgba(0,255,136,0.15);
        border-radius: 20px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.3s ease;
        cursor: default;
    " onmouseover="this.style.boxShadow='0 8px 32px rgba(0,255,136,0.2)';this.style.borderColor='rgba(0,255,136,0.4)'"
       onmouseout="this.style.boxShadow='none';this.style.borderColor='rgba(0,255,136,0.15)'">
        <div style="
            font-family:'Syne',sans-serif;
            font-size:32px; font-weight:800;
            color:#00ff88 !important;
            text-shadow: 0 0 20px rgba(0,255,136,0.5);
        ">99.80%</div>
        <div style="
            color:rgba(255,255,255,0.45) !important;
            font-size:11px; margin-top:6px;
            text-transform:uppercase; letter-spacing:1px;
        ">Val Accuracy</div>
    </div>

    <div style="
        background: rgba(0,255,136,0.05);
        border: 1px solid rgba(0,255,136,0.15);
        border-radius: 20px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.3s ease;
        cursor: default;
    " onmouseover="this.style.boxShadow='0 8px 32px rgba(0,255,136,0.2)';this.style.borderColor='rgba(0,255,136,0.4)'"
       onmouseout="this.style.boxShadow='none';this.style.borderColor='rgba(0,255,136,0.15)'">
        <div style="
            font-family:'Syne',sans-serif;
            font-size:32px; font-weight:800;
            color:#00ff88 !important;
            text-shadow: 0 0 20px rgba(0,255,136,0.5);
        ">38</div>
        <div style="
            color:rgba(255,255,255,0.45) !important;
            font-size:11px; margin-top:6px;
            text-transform:uppercase; letter-spacing:1px;
        ">Disease Classes</div>
    </div>

    <div style="
        background: rgba(0,255,136,0.05);
        border: 1px solid rgba(0,255,136,0.15);
        border-radius: 20px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.3s ease;
        cursor: default;
    " onmouseover="this.style.boxShadow='0 8px 32px rgba(0,255,136,0.2)';this.style.borderColor='rgba(0,255,136,0.4)'"
       onmouseout="this.style.boxShadow='none';this.style.borderColor='rgba(0,255,136,0.15)'">
        <div style="
            font-family:'Syne',sans-serif;
            font-size:32px; font-weight:800;
            color:#00ff88 !important;
            text-shadow: 0 0 20px rgba(0,255,136,0.5);
        ">54K+</div>
        <div style="
            color:rgba(255,255,255,0.45) !important;
            font-size:11px; margin-top:6px;
            text-transform:uppercase; letter-spacing:1px;
        ">Training Images</div>
    </div>

    <div style="
        background: rgba(0,255,136,0.05);
        border: 1px solid rgba(0,255,136,0.15);
        border-radius: 20px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.3s ease;
        cursor: default;
    " onmouseover="this.style.boxShadow='0 8px 32px rgba(0,255,136,0.2)';this.style.borderColor='rgba(0,255,136,0.4)'"
       onmouseout="this.style.boxShadow='none';this.style.borderColor='rgba(0,255,136,0.15)'">
        <div style="
            font-family:'Syne',sans-serif;
            font-size:32px; font-weight:800;
            color:#00ff88 !important;
            text-shadow: 0 0 20px rgba(0,255,136,0.5);
        ">14</div>
        <div style="
            color:rgba(255,255,255,0.45) !important;
            font-size:11px; margin-top:6px;
            text-transform:uppercase; letter-spacing:1px;
        ">Plant Species</div>
    </div>
</div>
"""

# ── Build UI ──────────────────────────────────────────────────
with gr.Blocks(title="PhytoScan AI") as demo:

    gr.HTML(HEADER)

    with gr.Row(equal_height=False):

        # ── Left Column — Upload ──────────────────────────────
        with gr.Column(scale=1):
            gr.HTML("""
            <div style="
                background: rgba(0,255,136,0.05);
                border: 1px solid rgba(0,255,136,0.2);
                border-radius: 18px;
                padding: 18px 22px;
                margin-bottom: 16px;
            ">
                <h3 style="
                    font-family:'Syne',sans-serif;
                    color:#00ff88 !important;
                    margin:0 0 4px 0;
                    font-size:16px;
                    font-weight:700;
                ">📸 Upload Leaf Image</h3>
                <p style="
                    color:rgba(255,255,255,0.4) !important;
                    margin:0; font-size:12px;
                ">JPG · PNG · JPEG · Max 10MB · Auto-predicts on upload</p>
            </div>
            """)

            image_input = gr.Image(
            type="pil",
            label="",
            height=360,
            )

            with gr.Row():
                predict_btn = gr.Button(
                    "🔍  Analyze Plant",
                    variant="primary",
                    size="lg"
                )
                clear_btn = gr.Button(
                    "✕  Clear",
                    variant="secondary",
                    size="lg"
                )

            gr.HTML("""
            <div style="
                background: rgba(0,255,136,0.03);
                border: 1px solid rgba(0,255,136,0.08);
                border-radius: 14px;
                padding: 14px 18px;
                margin-top: 14px;
            ">
                <p style="
                    color:rgba(255,255,255,0.35) !important;
                    font-size:12px; margin:0; text-align:center;
                    line-height: 1.8;
                ">
                    💡 For best accuracy: use clear single-leaf photos
                    with good lighting and minimal background clutter
                </p>
            </div>

            <div style="
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 10px;
                margin-top: 14px;
            ">
                <div style="
                    background: rgba(0,255,136,0.04);
                    border: 1px solid rgba(0,255,136,0.1);
                    border-radius: 12px;
                    padding: 12px;
                    text-align: center;
                ">
                    <div style="font-size:20px; margin-bottom:4px;">🌿</div>
                    <div style="
                        color:rgba(255,255,255,0.5) !important;
                        font-size:11px; text-transform:uppercase;
                        letter-spacing:0.5px;
                    ">Single Leaf</div>
                </div>
                <div style="
                    background: rgba(0,255,136,0.04);
                    border: 1px solid rgba(0,255,136,0.1);
                    border-radius: 12px;
                    padding: 12px;
                    text-align: center;
                ">
                    <div style="font-size:20px; margin-bottom:4px;">💡</div>
                    <div style="
                        color:rgba(255,255,255,0.5) !important;
                        font-size:11px; text-transform:uppercase;
                        letter-spacing:0.5px;
                    ">Good Light</div>
                </div>
            </div>
            """)

        # ── Right Column — Results ────────────────────────────
        with gr.Column(scale=1):
            gr.HTML("""
            <div style="
                background: rgba(0,255,136,0.05);
                border: 1px solid rgba(0,255,136,0.2);
                border-radius: 18px;
                padding: 18px 22px;
                margin-bottom: 16px;
            ">
                <h3 style="
                    font-family:'Syne',sans-serif;
                    color:#00ff88 !important;
                    margin:0 0 4px 0;
                    font-size:16px;
                    font-weight:700;
                ">📊 Detection Results</h3>
                <p style="
                    color:rgba(255,255,255,0.4) !important;
                    margin:0; font-size:12px;
                ">Top 5 predictions with confidence scores</p>
            </div>
            """)

            label_output = gr.Label(
                label="",
                num_top_classes=5,
            )

            details_output = gr.Markdown(
                value=build_welcome(),
                label=""
            )

    gr.HTML(STATS)

    # ── Footer ────────────────────────────────────────────────
    gr.HTML("""
    <div style="
        text-align: center;
        padding: 24px;
        margin-top: 8px;
        border-top: 1px solid rgba(0,255,136,0.08);
    ">
        <p style="
            color:rgba(255,255,255,0.2) !important;
            font-size:12px; margin:0;
            letter-spacing: 0.5px;
        ">
            PhytoScan AI · Built with EfficientNetB0 + PyTorch ·
            PlantVillage Dataset · Made with ❤️ for Agriculture
        </p>
    </div>
    """)

    # ── Connections ───────────────────────────────────────────
    predict_btn.click(
        fn=predict,
        inputs=[image_input],
        outputs=[label_output, details_output]
    )

    clear_btn.click(
        fn=lambda: (None, {"Upload an image to begin": 1.0}, build_welcome()),
        outputs=[image_input, label_output, details_output]
    )

    image_input.change(
        fn=predict,
        inputs=[image_input],
        outputs=[label_output, details_output]
    )

# ── Launch ────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True,
        css=css,
        theme=gr.themes.Base(
            primary_hue="green",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Syne")
        )
    )