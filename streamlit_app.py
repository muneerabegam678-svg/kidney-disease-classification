
import streamlit as st
import os
import pandas as pd
from datetime import datetime
from PIL import Image

from kidney_utils import (
    load_kidney_model,
    predict_kidney_image,
    load_rag_resources,
    ask_kidney_ai,
    generate_kidney_report
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "videos" not in st.session_state:
    st.session_state.videos = []

if "hospital_list" not in st.session_state:
    st.session_state.hospital_list = []

# ==========================================
# 3. CUSTOM STYLE
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f8fc;
}
[data-testid="stSidebar"] {
    background-color: #10243a;
}
[data-testid="stSidebar"] * {
    color: white;
}
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #176b87;
}
.subtitle {
    color: #657b91;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background-color: #eaf3fa;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🩺 KidneyCare AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered Kidney Health Education and Image Analysis</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Kidney Image Analysis",
        "AI Medical Chatbot",
        "Kidney Education Videos",
        "Diet Assistant",
        "PDF Medical Reports",
        "Patient History",
        "Hospital Directory",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("KidneyCare AI | Educational Prototype")

# ==========================================
# 6. HOME DASHBOARD
# ==========================================

if page == "Home Dashboard":

    st.header("Welcome to KidneyCare AI 👋")

    st.write(
        "Your AI-powered educational assistant "
        "for kidney health information."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Scan Records",
            len(st.session_state.history)
        )

    with col2:
        st.metric(
            "Chat Messages",
            len(st.session_state.messages)
        )

    with col3:
        st.metric(
            "Video Library",
            len(st.session_state.videos)
        )

    st.subheader("Explore KidneyCare AI")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🔬 Kidney Image Analysis")
        st.write(
            "Upload a kidney image and view "
            "the trained model prediction."
        )

        st.info("💬 Groq AI Chatbot")
        st.write(
            "Ask kidney-related questions in "
            "Tamil or English."
        )

    with col2:
        st.info("🎬 Education Videos")
        st.write(
            "Learn about kidney functions, "
            "stones and prevention."
        )

        st.info("📄 Medical Reports")
        st.write(
            "Generate and download an educational "
            "image-analysis report."
        )

    st.warning(
        "This application is an educational prototype. "
        "AI predictions are not medical diagnoses."
    )

# ==========================================
# 7. KIDNEY IMAGE ANALYSIS
# ==========================================

elif page == "Kidney Image Analysis":

    st.header("🔬 Kidney Image Analysis")

    uploaded_file = st.file_uploader(
        "Upload Kidney Scan Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Kidney Image",
            width=350
        )

        if st.button("Analyse Kidney Image"):

            try:
                with st.spinner("Loading AI model..."):

                    model = load_kidney_model()

                    predicted_class, confidence, scores = (
                        predict_kidney_image(image, model)
                    )

                st.success("Image analysis completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Class",
                        predicted_class
                    )

                with col2:
                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                st.subheader("Class-wise Scores")

                for name, score in scores.items():

                    st.write(
                        f"**{name}: {score:.2f}%**"
                    )

                    st.progress(
                        max(0.0, min(1.0, score / 100))
                    )

                record = {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    ),
                    "Image": uploaded_file.name,
                    "Prediction": predicted_class,
                    "Confidence": round(confidence, 2),
                    "Scores": scores
                }

                st.session_state.history.append(record)

                st.session_state.latest_report = {
                    "prediction": predicted_class,
                    "confidence": confidence,
                    "scores": scores
                }

                st.warning(
                    "AI prediction only. This is not a "
                    "confirmed diagnosis. Please consult "
                    "a qualified medical professional."
                )

            except Exception as e:
                st.error(f"Image analysis error: {e}")

# ==========================================
# 8. GROQ + RAG CHATBOT
# ==========================================

elif page == "AI Medical Chatbot":

    st.header("💬 KidneyCare AI Chatbot")

    language = st.selectbox(
        "Select Response Language",
        ["Tamil", "English"]
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your kidney-related question..."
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
                    "Searching medical knowledge..."
                ):

                    index, chunks, encoder = (
                        load_rag_resources()
                    )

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

# ==========================================
# 9. KIDNEY EDUCATION VIDEOS
# ==========================================

elif page == "Kidney Education Videos":

    st.header("🎬 Kidney Education Center")

    st.write(
        "Add educational YouTube videos or video URLs "
        "for kidney health learning."
    )

    with st.form("video_form"):

        video_title = st.text_input(
            "Video Title"
        )

        video_url = st.text_input(
            "YouTube or MP4 Video URL"
        )

        add_video = st.form_submit_button(
            "Add Video"
        )

        if add_video:

            if video_title and video_url:

                st.session_state.videos.append({
                    "title": video_title,
                    "url": video_url
                })

                st.success("Video added successfully!")

            else:
                st.warning("Enter both title and URL.")

    st.divider()

    st.subheader("Educational Video Library")

    for video in st.session_state.videos:

        st.subheader(video["title"])

        st.video(video["url"])

    if not st.session_state.videos:

        st.info(
            "No videos added yet. Add a video URL above."
        )

# ==========================================
# 10. DIET ASSISTANT
# ==========================================

elif page == "Diet Assistant":

    st.header("🥗 Kidney Diet Education Assistant")

    st.write(
        "General kidney nutrition education. "
        "Individual dietary needs vary."
    )

    diet_topic = st.selectbox(
        "Choose a topic",
        [
            "Kidney-friendly food information",
            "Salt and sodium",
            "Hydration",
            "Protein information",
            "Foods to discuss with a doctor"
        ]
    )

    diet_information = {

        "Kidney-friendly food information": """
        Food choices depend on kidney function and blood tests.
        Fresh, minimally processed foods can be useful choices.
        Discuss your personal diet with a renal dietitian.
        """,

        "Salt and sodium": """
        Excess sodium can contribute to high blood pressure
        and fluid retention. Check food labels and discuss
        an appropriate sodium limit with your clinician.
        """,

        "Hydration": """
        Fluid needs vary between individuals.
        Some kidney patients need fluid restrictions.
        Follow your doctor's advice about daily fluid intake.
        """,

        "Protein information": """
        Protein requirements depend on kidney function,
        treatment and nutritional status. Avoid changing
        protein intake without professional guidance.
        """,

        "Foods to discuss with a doctor": """
        Potassium and phosphorus restrictions depend on
        laboratory results and kidney function.
        Ask your renal dietitian which foods suit you.
        """
    }

    st.info(diet_information[diet_topic])

    st.warning(
        "This is general educational information, "
        "not a personalized meal plan or treatment."
    )

# ==========================================
# 11. PDF MEDICAL REPORTS
# ==========================================

elif page == "PDF Medical Reports":

    st.header("📄 KidneyCare AI PDF Reports")

    if "latest_report" in st.session_state:

        report = st.session_state.latest_report

        st.subheader("Latest Image Analysis")

        st.write(
            "Prediction:",
            report["prediction"]
        )

        st.write(
            "Confidence:",
            f"{report['confidence']:.2f}%"
        )

        for name, score in report["scores"].items():

            st.write(
                f"{name}: {score:.2f}%"
            )

        if st.button("Generate PDF Report"):

            try:

                path = generate_kidney_report(
                    report["prediction"],
                    report["confidence"],
                    report["scores"]
                )

                with open(path, "rb") as file:

                    pdf_data = file.read()

                st.download_button(
                    "⬇️ Download PDF Report",
                    data=pdf_data,
                    file_name="KidneyCare_AI_Report.pdf",
                    mime="application/pdf"
                )

            except Exception as e:

                st.error(f"PDF generation error: {e}")

    else:

        st.info(
            "Analyse a kidney image first to generate "
            "a report."
        )

# ==========================================
# 12. PATIENT HISTORY
# ==========================================

elif page == "Patient History":

    st.header("🗂️ Patient Scan History")

    st.info(
        "Records are stored only in the current "
        "Streamlit session. They are not permanent."
    )

    if st.session_state.history:

        history_data = []

        for record in st.session_state.history:

            history_data.append({
                "Date": record["Date"],
                "Image": record["Image"],
                "Prediction": record["Prediction"],
                "Confidence": record["Confidence"]
            })

        df = pd.DataFrame(history_data)

        st.dataframe(
            df,
            use_container_width=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="kidney_scan_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Session History"):

            st.session_state.history = []

            st.success("History cleared.")

    else:

        st.info("No scan records available yet.")

# ==========================================
# 13. HOSPITAL DIRECTORY
# ==========================================

elif page == "Hospital Directory":

    st.header("🏥 Hospital & Doctor Directory")

    st.write(
        "Add verified hospital and doctor information "
        "to create your directory."
    )

    with st.form("hospital_form"):

        hospital_name = st.text_input(
            "Hospital Name"
        )

        doctor_name = st.text_input(
            "Doctor Name"
        )

        location = st.text_input(
            "City / Location"
        )

        contact = st.text_input(
            "Contact Information"
        )

        add_hospital = st.form_submit_button(
            "Add Directory Entry"
        )

        if add_hospital:

            if hospital_name and location:

                st.session_state.hospital_list.append({
                    "Hospital": hospital_name,
                    "Doctor": doctor_name,
                    "Location": location,
                    "Contact": contact
                })

                st.success(
                    "Directory entry added."
                )

            else:

                st.warning(
                    "Hospital name and location are required."
                )

    st.divider()

    for hospital in st.session_state.hospital_list:

        with st.container(border=True):

            st.subheader(
                hospital["Hospital"]
            )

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

    if not st.session_state.hospital_list:

        st.info(
            "No hospital entries yet. Add verified details above."
        )

    st.caption(
        "Please independently verify hospital and doctor "
        "details before contacting or visiting."
    )

# ==========================================
# 14. ABOUT
# ==========================================

elif page == "About":

    st.header("ℹ️ About KidneyCare AI")

    st.write("""
    KidneyCare AI is an educational prototype that combines:

    - TensorFlow kidney image classification
    - Groq-powered RAG medical knowledge chatbot
    - Kidney education videos
    - Educational PDF reports
    - General diet information
    - Session-based scan history
    - Hospital and doctor directory
    """)

    st.warning(
        "This project is not a substitute for medical "
        "diagnosis, professional advice or treatment."
    )

# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "© 2026 KidneyCare AI | AI Healthcare Education Project"
)
