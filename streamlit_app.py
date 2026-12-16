
import streamlit as st
import os
from datetime import datetime
from PIL import Image

from kidney_utils import (
    load_kidney_model,
    predict_kidney_image,
    load_rag_resources,
    ask_kidney_ai,
    generate_kidney_report
)

# ==================================================
# 1. PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. SESSION STATE
# ==================================================

defaults = {
    "history": [],
    "messages": [],
    "videos": [],
    "hospitals": [],
    "latest_report": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==================================================
# 3. PREMIUM DARK THEME
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #081522 0%,
        #0b1c2b 50%,
        #102536 100%
    );
    color: #e8f1f7;
}

[data-testid="stSidebar"] {
    background: #071522;
    border-right: 1px solid #1d394b;
}

[data-testid="stSidebar"] * {
    color: #e8f1f7;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #43d9c5;
    letter-spacing: -1px;
}

.subtitle {
    font-size: 15px;
    color: #9bb3c5;
}

.section-title {
    color: #43d9c5;
    font-size: 25px;
    font-weight: 700;
}

.kidney-card {
    background: linear-gradient(
        135deg,
        #142e43,
        #102536
    );
    border: 1px solid #28516a;
    border-radius: 17px;
    padding: 22px;
    min-height: 145px;
    margin-bottom: 12px;
}

.kidney-card h3 {
    color: #43d9c5;
    margin-bottom: 8px;
}

.kidney-card p {
    color: #b9cbd8;
    font-size: 14px;
}

.hero {
    background: linear-gradient(
        110deg,
        #10354b,
        #0d263b,
        #124b50
    );
    padding: 30px;
    border-radius: 20px;
    border: 1px solid #286778;
    margin-bottom: 25px;
}

.hero h1 {
    color: #55e6d0;
    font-size: 35px;
}

.hero p {
    color: #d0e4ed;
}

div[data-testid="stMetric"] {
    background: #142d40;
    border: 1px solid #28516a;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetricLabel"] {
    color: #a8c2d2;
}

div[data-testid="stMetricValue"] {
    color: #43d9c5;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #087f83,
        #19b7a5
    );
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover {
    background: #25cdb8;
    color: #071522;
}

.stTextInput input,
.stTextArea textarea {
    background: #14283a;
    color: white;
    border: 1px solid #31536a;
    border-radius: 9px;
}

[data-testid="stFileUploader"] {
    background: #14283a;
    border: 1px dashed #43d9c5;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #29465a;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("# 🩺 KidneyCare AI")
    st.caption("SMART HEALTHCARE PLATFORM")

    st.divider()

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Dashboard",
            "Kidney Scan AI",
            "AI Health Assistant",
            "Education Studio",
            "Diet & Nutrition",
            "Medical Reports",
            "Patient History",
            "Hospital Directory",
            "About"
        ]
    )

    st.divider()

    st.markdown("### 🟢 System")
    st.caption("KidneyCare AI Educational Prototype")

# ==================================================
# 5. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">KIDNEYCARE AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Kidney Health Education & Image Analysis</div>',
    unsafe_allow_html=True
)

st.divider()

# ==================================================
# 6. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to KidneyCare AI 👋</h1>
        <p>
        Your intelligent healthcare education assistant.
        Explore kidney image classification, AI medical
        information, educational videos and reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Scan Records",
            len(st.session_state.history)
        )

    with c2:
        st.metric(
            "Chat Messages",
            len(st.session_state.messages)
        )

    with c3:
        st.metric(
            "Education Videos",
            len(st.session_state.videos)
        )

    st.markdown(
        '<div class="section-title">Explore Features</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="kidney-card">
            <h3>🔬 Kidney Scan AI</h3>
            <p>Upload kidney images and analyse
            them using the trained classification model.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="kidney-card">
            <h3>💬 AI Health Assistant</h3>
            <p>Ask questions using Groq and
            your kidney medical knowledge base.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="kidney-card">
            <h3>🎬 Education Studio</h3>
            <p>Explore kidney education videos
            and visual learning resources.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="kidney-card">
            <h3>🥗 Diet & Nutrition</h3>
            <p>Learn about kidney nutrition,
            sodium, hydration and food information.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="kidney-card">
            <h3>📄 Medical Reports</h3>
            <p>Generate downloadable educational
            scan analysis reports.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="kidney-card">
            <h3>🏥 Hospital Directory</h3>
            <p>Maintain a directory of verified
            hospitals and doctors.</p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "Educational prototype only. AI predictions are "
        "not confirmed medical diagnoses."
    )

# ==================================================
# 7. KIDNEY SCAN AI
# ==================================================

elif page == "Kidney Scan AI":

    st.markdown(
        '<div class="section-title">🔬 AI Kidney Scan Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload an image for four-class kidney "
        "classification."
    )

    uploaded = st.file_uploader(
        "Upload Kidney Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:

            st.image(
                image,
                caption="Uploaded Scan Image",
                use_container_width=True
            )

        with col2:

            st.markdown("### Scan Information")

            st.write("Filename:", uploaded.name)
            st.write("Image size:", image.size)

            st.info(
                "The current model predicts Cyst, Normal, "
                "Stone or Tumor classes."
            )

        if st.button(
            "🚀 Analyse Scan",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "AI model is analysing the image..."
                ):

                    model = load_kidney_model()

                    predicted_class, confidence, scores = (
                        predict_kidney_image(image, model)
                    )

                st.success("Analysis completed")

                st.markdown("### AI Prediction")

                a, b = st.columns(2)

                with a:
                    st.metric(
                        "Predicted Class",
                        predicted_class
                    )

                with b:
                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                st.markdown("### Class Probability Scores")

                for name, score in scores.items():

                    st.write(
                        f"**{name} – {score:.2f}%**"
                    )

                    st.progress(
                        min(1.0, max(0.0, score / 100))
                    )

                record = {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    ),
                    "Image": uploaded.name,
                    "Prediction": predicted_class,
                    "Confidence": confidence,
                    "Scores": scores
                }

                st.session_state.history.append(record)

                st.session_state.latest_report = record

                st.warning(
                    "This is an image classification result, "
                    "not a confirmed diagnosis. The current "
                    "model does not measure stone or tumor "
                    "size in millimetres or determine treatment."
                )

            except Exception as e:

                st.error(f"Analysis error: {e}")

# ==================================================
# 8. GROQ + RAG CHATBOT
# ==================================================

elif page == "AI Health Assistant":

    st.markdown(
        '<div class="section-title">💬 KidneyCare AI Assistant</div>',
        unsafe_allow_html=True
    )

    language = st.selectbox(
        "Response Language",
        ["Tamil", "English"]
    )

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input(
        "Ask about kidney health..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching your medical knowledge base..."
                ):

                    index, chunks, encoder = load_rag_resources()

                    answer = ask_kidney_ai(
                        question,
                        index,
                        chunks,
                        encoder,
                        language
                    )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Chatbot error: {e}")

# ==================================================
# 9. EDUCATION STUDIO
# ==================================================

elif page == "Education Studio":

    st.markdown(
        '<div class="section-title">🎬 Kidney Education Studio</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Build a kidney health learning library "
        "using educational videos."
    )

    topics = [
        "How Human Kidneys Work",
        "How Kidney Stones Form",
        "Understanding Kidney Cysts",
        "Understanding Kidney Tumors",
        "Kidney Health and Prevention"
    ]

    for topic in topics:

        with st.expander("📚 " + topic):

            st.write(
                "Add a verified educational video URL "
                "for this learning topic."
            )

            video_url = st.text_input(
                "Video URL",
                key="url_" + topic
            )

            if st.button(
                "Save Video",
                key="save_" + topic
            ):

                if video_url:

                    existing = [
                        v for v in st.session_state.videos
                        if v["title"] == topic
                    ]

                    if existing:
                        st.session_state.videos = [
                            v for v in st.session_state.videos
                            if v["title"] != topic
                        ]

                    st.session_state.videos.append({
                        "title": topic,
                        "url": video_url
                    })

                    st.success("Video saved!")

    st.divider()

    st.subheader("Your Video Library")

    for video in st.session_state.videos:

        st.markdown("### " + video["title"])

        st.video(video["url"])

# ==================================================
# 10. DIET & NUTRITION
# ==================================================

elif page == "Diet & Nutrition":

    st.markdown(
        '<div class="section-title">🥗 Kidney Nutrition Center</div>',
        unsafe_allow_html=True
    )

    st.write(
        "General nutrition education. Individual "
        "dietary needs depend on kidney function and "
        "laboratory results."
    )

    topics = {
        "Sodium & Salt": (
            "Excess sodium can increase blood pressure "
            "and fluid retention. Ask your clinician "
            "about your appropriate sodium limit."
        ),

        "Hydration": (
            "Fluid requirements vary. Some kidney "
            "patients need fluid restrictions. Follow "
            "your healthcare professional's advice."
        ),

        "Protein": (
            "Protein requirements depend on kidney "
            "function, treatment and nutritional status."
        ),

        "Potassium": (
            "Potassium restrictions depend on blood "
            "test results and kidney function. Ask "
            "your renal dietitian before restricting foods."
        ),

        "Phosphorus": (
            "Phosphorus needs vary between patients. "
            "Discuss food choices and blood results "
            "with your healthcare team."
        )
    }

    for title, description in topics.items():

        with st.container(border=True):

            st.subheader("🥬 " + title)
            st.write(description)

    st.warning(
        "This is general education, not a personal "
        "diet prescription."
    )

# ==================================================
# 11. PDF MEDICAL REPORTS
# ==================================================

elif page == "Medical Reports":

    st.markdown(
        '<div class="section-title">📄 Medical Report Center</div>',
        unsafe_allow_html=True
    )

    report = st.session_state.latest_report

    if report:

        st.subheader("Latest Scan Result")

        st.metric(
            "Prediction",
            report["Prediction"]
        )

        st.metric(
            "Confidence",
            f"{report['Confidence']:.2f}%"
        )

        st.write("Class Scores")

        for name, score in report["Scores"].items():

            st.write(
                f"{name}: {score:.2f}%"
            )

        if st.button("Generate PDF Report"):

            try:

                path = generate_kidney_report(
                    report["Prediction"],
                    report["Confidence"],
                    report["Scores"]
                )

                with open(path, "rb") as file:

                    pdf_data = file.read()

                st.download_button(
                    "⬇ Download KidneyCare Report",
                    data=pdf_data,
                    file_name="KidneyCare_Report.pdf",
                    mime="application/pdf"
                )

            except Exception as e:

                st.error(f"Report error: {e}")

    else:

        st.info(
            "Please complete a scan analysis first."
        )

# ==================================================
# 12. PATIENT HISTORY
# ==================================================

elif page == "Patient History":

    st.markdown(
        '<div class="section-title">🗂️ Patient Scan History</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Records are stored in the current session only. "
        "They are not permanent patient records."
    )

    if st.session_state.history:

        for i, record in enumerate(
            reversed(st.session_state.history),
            start=1
        ):

            with st.expander(
                f"Scan {i} – {record['Prediction']}"
            ):

                st.write("Date:", record["Date"])
                st.write("Image:", record["Image"])

                st.write(
                    "Confidence:",
                    f"{record['Confidence']:.2f}%"
                )

                for name, score in record["Scores"].items():

                    st.write(
                        f"{name}: {score:.2f}%"
                    )

        if st.button("Clear Session History"):

            st.session_state.history = []

            st.success("History cleared.")

    else:

        st.info("No scan history available.")

# ==================================================
# 13. HOSPITAL DIRECTORY
# ==================================================

elif page == "Hospital Directory":

    st.markdown(
        '<div class="section-title">🏥 Hospital Directory</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Add verified hospital and doctor details."
    )

    with st.form("hospital_form"):

        name = st.text_input("Hospital Name")
        doctor = st.text_input("Doctor Name")
        location = st.text_input("City / Location")
        contact = st.text_input("Contact Number")
        website = st.text_input("Official Website URL")

        submit = st.form_submit_button(
            "Add Hospital"
        )

        if submit:

            if name and location:

                st.session_state.hospitals.append({
                    "Hospital": name,
                    "Doctor": doctor,
                    "Location": location,
                    "Contact": contact,
                    "Website": website
                })

                st.success("Hospital entry added.")

            else:

                st.warning(
                    "Hospital name and location are required."
                )

    st.divider()

    for hospital in st.session_state.hospitals:

        with st.container(border=True):

            st.subheader("🏥 " + hospital["Hospital"])

            st.write(
                "Doctor:",
                hospital["Doctor"] or "Not provided"
            )

            st.write(
                "Location:",
                hospital["Location"]
            )

            st.write(
                "Contact:",
                hospital["Contact"] or "Not provided"
            )

            if hospital["Website"].startswith("https://"):

                st.link_button(
                    "Visit Official Website",
                    hospital["Website"]
                )

    if not st.session_state.hospitals:

        st.info(
            "No hospital details added yet."
        )

    st.caption(
        "Verify all contact details before relying on them."
    )

# ==================================================
# 14. ABOUT
# ==================================================

elif page == "About":

    st.markdown(
        '<div class="section-title">ℹ️ About KidneyCare AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    KidneyCare AI combines artificial intelligence,
    medical education and image classification.

    Technologies:
    - Streamlit
    - TensorFlow / Keras
    - Hugging Face
    - Groq API
    - FAISS
    - Sentence Transformers
    """)

    st.warning(
        "This application is an educational prototype, "
        "not a clinical diagnostic or treatment system."
    )

# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <center>
    <p style="color:#7895a9;">
    🩺 KidneyCare AI | Intelligent Healthcare Education
    <br>
    Educational prototype – Not a substitute for medical care
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
