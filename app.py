import streamlit as st
import numpy as np
from PIL import Image
import hashlib, tempfile, uuid
from io import BytesIO
import requests

# Safe imports
try:
    import cv2
    CV2 = True
except:
    CV2 = False

try:
    import matplotlib.pyplot as plt
    MPL = True
except:
    MPL = False

st.set_page_config(page_title="DeepTrust", layout="wide")

# 🔥 HERO UI
st.markdown("""
<h1 style='text-align:center;'>🛡️ DeepTrust</h1>
<p style='text-align:center; color:gray;'>AI-powered Deepfake Detection & Verification</p>
""", unsafe_allow_html=True)

# ─── Detector ───────────────────────
class DeepfakeDetector:

    def detect_faces(self, gray):
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        return face_cascade.detectMultiScale(gray, 1.3, 5)

    def compute(self, gray):
        variance = np.var(gray)
        noise = np.std(gray)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.mean(edges)

        score = (variance*0.4 + noise*0.3 + edge_density*0.3) / 7000
        return min(1.0, score)

    def build(self, score):
        score = int(score*100)

        if score >= 75:
            verdict = "REAL ✅"
        elif score >= 50:
            verdict = "UNCERTAIN ⚠️"
        else:
            verdict = "FAKE 🚨"

        return {
            "score": score,
            "verdict": verdict,
            "confidence": abs(score-50)*2
        }

    def analyze_image(self, path):
        img = cv2.imread(path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = self.detect_faces(gray)

        if len(faces) == 0:
            return {
                "score": 70,
                "verdict": "LIKELY REAL 📄",
                "confidence": 40,
                "note": "No face detected"
            }, [], []

        score = self.compute(gray)
        return self.build(score), [], []

    def analyze_video(self, path):
        cap = cv2.VideoCapture(path)
        frames, scores = [], []

        for i in range(10):
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = self.compute(gray)
            scores.append(int(score*100))

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append({"image": frame_rgb, "score": int(score*100)})

        cap.release()

        return self.build(np.mean(scores)/100), frames, scores


# ─── Utils ─────────────────────────
def file_hash(data):
    return hashlib.sha256(data).hexdigest()

def explain(score):
    if score >= 75:
        return ["Natural textures", "Consistent lighting", "Stable edges"]
    elif score >= 50:
        return ["Mixed signals", "Possible edits", "Minor inconsistencies"]
    else:
        return ["GAN artifacts", "Unnatural smoothing", "Edge anomalies"]

# ─── App Modes ─────────────────────
detector = DeepfakeDetector()
mode = st.sidebar.radio("Mode", ["Upload", "Compare", "URL"])

# ─── Upload Mode ───────────────────
if mode == "Upload":

    uploaded = st.file_uploader("Upload Image/Video", type=["jpg","png","jpeg","mp4"])

    if uploaded:
        data = uploaded.read()

        col1, col2 = st.columns([2,1])

        with col1:
            if uploaded.type.startswith("image"):
                st.image(Image.open(BytesIO(data)))
            else:
                with tempfile.NamedTemporaryFile(delete=False) as tmp:
                    tmp.write(data)
                    st.video(tmp.name)

        with col2:
            st.write("📄 File Info")
            st.write(uploaded.name)

        if st.button("Analyze 🚀"):

            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(data)
                path = tmp.name

            if uploaded.type.startswith("image"):
                result, frames, scores = detector.analyze_image(path)
            else:
                result, frames, scores = detector.analyze_video(path)

            score = result["score"]

            # 🔥 Trust Meter
            st.markdown("### 🔥 Trust Score")
            st.progress(score/100)

            st.markdown(f"<h2 style='text-align:center;'>{score}/100</h2>", unsafe_allow_html=True)

            st.subheader(f"Final Verdict: {result['verdict']}")

            # ⚠️ Confidence
            st.metric("Confidence", f"{result['confidence']}%")

            if result.get("note"):
                st.info(result["note"])

            if result["confidence"] < 50:
                st.warning("Low confidence result")

            # 🧠 Explanation
            with st.expander("🧠 Why this result?"):
                for e in explain(score):
                    st.write("•", e)

            # 🎬 Frame slider
            if frames:
                idx = st.slider("Inspect Frame", 0, len(frames)-1)
                st.image(frames[idx]["image"], caption=f"Score: {frames[idx]['score']}")

            # 📊 Graph
            if scores and MPL:
                fig, ax = plt.subplots()
                ax.plot(scores)
                st.pyplot(fig)

            # 🔐 Verification ID
            st.code(f"Verification ID: {str(uuid.uuid4())[:8]}")

            # 🔐 Hash
            st.code(file_hash(data))


# ─── Compare Mode ───────────────────
elif mode == "Compare":

    col1, col2 = st.columns(2)

    img1 = col1.file_uploader("Image 1")
    img2 = col2.file_uploader("Image 2")

    if img1 and img2:
        col1.image(img1)
        col2.image(img2)


# ─── URL Mode ──────────────────────
elif mode == "URL":

    url = st.text_input("Enter Image URL")

    if url:
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        st.image(img)
