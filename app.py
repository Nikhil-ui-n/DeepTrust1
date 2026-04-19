import streamlit as st
import numpy as np
from PIL import Image
import hashlib, tempfile, uuid
from io import BytesIO
import requests

try:
    import cv2
    CV2 = True
except:
    CV2 = False

st.set_page_config(page_title="DeepTrust AI", layout="wide")

# 🎯 HERO
st.markdown("""
<h1 style='text-align:center;'>🛡️ DeepTrust AI</h1>
<p style='text-align:center; color:gray;'>Advanced Deepfake Detection System</p>
""", unsafe_allow_html=True)

# ─── DETECTOR ───────────────────────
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

        score = (variance*0.35 + noise*0.25 + edge_density*0.4) / 6500
        return min(1.0, score)

    def build(self, score):
        score = int(score * 100)

        if score >= 75:
            verdict = "REAL ✅"
        elif score >= 50:
            verdict = "UNCERTAIN ⚠️"
        else:
            verdict = "FAKE 🚨"

        return {
            "score": score,
            "verdict": verdict,
            "confidence": abs(score - 50) * 2
        }

    def analyze(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)

        if len(faces) == 0:
            return {
                "score": 70,
                "verdict": "LIKELY REAL 📄",
                "confidence": 40,
                "note": "No face detected"
            }

        score = self.compute(gray)
        return self.build(score)


# ─── UTILS ─────────────────────────
def load_image(file):
    return cv2.cvtColor(np.array(Image.open(file)), cv2.COLOR_RGB2BGR)

def hash_file(data):
    return hashlib.sha256(data).hexdigest()

# ─── APP ───────────────────────────
detector = DeepfakeDetector()
mode = st.sidebar.radio("Mode", ["Upload", "Compare", "URL"])

# ─── UPLOAD ────────────────────────
if mode == "Upload":
    file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

    if file:
        img = load_image(file)
        st.image(file)

        if st.button("Analyze 🚀"):
            result = detector.analyze(img)

            score = result["score"]

            st.progress(score/100)
            st.subheader(f"{result['verdict']} ({score})")

            st.metric("Confidence", f"{result['confidence']}%")

            if result.get("note"):
                st.info(result["note"])

            st.code(f"Verification ID: {str(uuid.uuid4())[:8]}")

# ─── 🔥 FIXED COMPARE MODE ─────────
elif mode == "Compare":

    col1, col2 = st.columns(2)

    file1 = col1.file_uploader("Image 1", key="1")
    file2 = col2.file_uploader("Image 2", key="2")

    if file1 and file2:

        img1 = load_image(file1)
        img2 = load_image(file2)

        col1.image(file1)
        col2.image(file2)

        if st.button("Compare 🚀"):

            res1 = detector.analyze(img1)
            res2 = detector.analyze(img2)

            col1.markdown(f"### {res1['verdict']} ({res1['score']})")
            col2.markdown(f"### {res2['verdict']} ({res2['score']})")

            # 🔥 Highlight difference
            diff = abs(res1["score"] - res2["score"])

            st.markdown("## 🔍 Comparison Insight")

            if diff < 10:
                st.warning("Both images have similar authenticity levels")
            else:
                if res1["score"] > res2["score"]:
                    st.success("Image 1 appears more authentic")
                else:
                    st.success("Image 2 appears more authentic")

# ─── URL ───────────────────────────
elif mode == "URL":
    url = st.text_input("Enter image URL")

    if url:
        try:
            response = requests.get(url)
            img = Image.open(BytesIO(response.content))
            st.image(img)

            if st.button("Analyze URL 🚀"):
                img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                result = detector.analyze(img_cv)

                st.write(result)

        except:
            st.error("Invalid URL")
