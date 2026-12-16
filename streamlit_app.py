
import streamlit as st
import os
from datetime import datetime
from PIL import Image

from auth_ui import render_auth, logout_ui

from database import (
    get_supabase,
    save_scan_record,
    get_scan_history,
    get_patient_profile,
    save_patient_profile,
    save_appointment,
    get_appointments
)

from kidney_utils import (
    load_kidney_model,
    predict_kidney_image,
    load_rag_resources,
    ask_kidney_ai,
    generate_kidney_report
)


# =====================================================
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. AUTHENTICATION
# =====================================================

if not render_auth():
    st.stop()

if "user_id" not in st.session_state:
    st.error("Please login to continue.")
    st.stop()

user_id = st.session_state.user_id
patient_name = st.session_state.get(
    "patient_name", "Patient"
)

try:
    supabase = get_supabase()
except Exception as e:
    st.error(f"Database connection error: {e}")
    st.stop()


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "messages": [],
    "videos": [],
    "hospitals": [],
    "latest_report": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. PREMIUM DARK BLUE THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #071522,
        #0b1c2b,
        #102536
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
    font-size: 44px;
    font-weight: 900;
    color: #43d9c5;
    letter-spacing: -1px;
}

.subtitle {
    color: #9bb3c5;
    font-size: 16px;
}

.section-title {
    color: #43d9c5;
    font-size: 27px;
    font-weight: 800;
}

.hero {
    background: linear-gradient(
        110deg,
        #10354b,
        #0d263b,
        #124b50
    );
    padding: 32px;
    border-radius: 20px;
    border: 1px solid #286778;
    margin-bottom: 25px;
}

.hero h1 {
    color: #55e6d0;
    font-size: 36px;
}

.hero p {
    color: #d0e4ed;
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
}

.kidney-card p {
    color: #b9cbd8;
    font-size: 14px;
}

div[data-testid="stMetric"] {
    background: #142d40;
    border: 1px solid #28516a;
    padding: 18px;
    border-radius: 15px;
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


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🩺 KidneyCare AI")
    st.caption("SMART HEALTHCARE PLATFORM")

    st.divider()

    st.success(f"Welcome, {patient_name}")

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Dashboard",
            "Patient Profile",
            "Kidney Scan AI",
            "AI Health Assistant",
            "Education Studio",
            "Diet & Nutrition",
            "Medical Reports",
            "Patient History",
            "Hospital Directory",
            "My Appointments",
            "About"
        ]
    )

    st.divider()

    st.caption(
        "Sethu Institute of Technology"
    )
    st.caption(
        "Department of Artificial Intelligence and Data Science"
    )

    st.divider()

    if st.button(
        "🚪 Logout",
        use_container_width=True
    ):
        logout_ui()
        st.rerun()


# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">KIDNEYCARE AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sethu Institute of Technology | '
    'Department of Artificial Intelligence and Data Science'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Kidney Health Education & Image Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 7. PATIENT PROFILE
# =====================================================

if page == "Patient Profile":

    st.markdown(
        '<div class="section-title">👤 Patient Profile</div>',
        unsafe_allow_html=True
    )

    try:
        profile = get_patient_profile(
            supabase, user_id
        )
    except Exception as e:
        profile = None
        st.error(f"Could not load profile: {e}")

    if profile is None:
        profile = {}

    with st.form("patient_profile_form"):

        name = st.text_input(
            "Full Name",
            value=profile.get(
                "full_name", patient_name
            )
        )

        dob = st.date_input(
            "Date of Birth",
            value=None
        )

        gender = st.selectbox(
            "Gender",
            ["Prefer not to say", "Female", "Male", "Other"]
        )

        blood_group = st.selectbox(
            "Blood Group",
            [
                "Not provided", "A+", "A-", "B+",
                "B-", "AB+", "AB-", "O+", "O-"
            ]
        )

        email = st.text_input(
            "Email",
            value=st.session_state.get(
                "patient_email", ""
            )
        )

        phone = st.text_input(
            "Phone Number",
            value=st.session_state.get(
                "patient_phone", ""
            )
        )

        city = st.text_input("City")

        emergency_contact = st.text_input(
            "Emergency Contact"
        )

        medical_history = st.text_area(
            "Previous Medical History"
        )

        submitted = st.form_submit_button(
            "Save Patient Profile"
        )

        if submitted:

            if not name.strip():
                st.error("Please enter patient name.")
            else:
                try:
                    profile_data = {
                        "full_name": name.strip(),
                        "date_of_birth": (
                            dob.isoformat()
                            if dob else None
                        ),
                        "gender": gender,
                        "blood_group": blood_group,
                        "email": email,
                        "phone": phone,
                        "city": city,
                        "emergency_contact": emergency_contact,
                        "medical_history": {
                            "description": medical_history
                        }
                    }

                    save_patient_profile(
                        supabase,
                        user_id,
                        profile_data
                    )

                    st.success(
                        "Patient profile saved successfully!"
                    )

                except Exception as e:
                    st.error(
                        f"Profile save error: {e}"
                    )


# =====================================================
# 8. DASHBOARD
# =====================================================

elif page == "Dashboard":

    st.markdown(f"""
    <div class="hero">
        <h1>Welcome, {patient_name} 👋</h1>
        <p>
        Welcome to KidneyCare AI. Explore kidney scan
        analysis, AI medical assistance, education,
        nutrition and patient reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

    try:
        records = get_scan_history(
            supabase, user_id
        )
    except Exception:
        records = []

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Saved Scan Records", len(records))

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
            <p>AI image classification using your trained model.</p>
        </div>

        <div class="kidney-card">
            <h3>💬 AI Health Assistant</h3>
            <p>Groq + RAG kidney health chatbot in Tamil and English.</p>
        </div>

        <div class="kidney-card">
            <h3>🎬 Education Studio</h3>
            <p>Kidney health educational video library.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="kidney-card">
            <h3>🥗 Diet & Nutrition</h3>
            <p>General kidney nutrition education.</p>
        </div>

        <div class="kidney-card">
            <h3>📄 Medical Reports</h3>
            <p>Downloadable educational scan reports.</p>
        </div>

        <div class="kidney-card">
            <h3>🏥 Hospital Directory</h3>
            <p>Hospital and doctor information.</p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "Educational prototype only. AI predictions "
        "are not confirmed medical diagnoses."
    )


# =====================================================
# 9. KIDNEY SCAN AI
# =====================================================

elif page == "Kidney Scan AI":

    st.markdown(
        '<div class="section-title">🔬 AI Kidney Scan Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a kidney image for four-class classification."
    )

    uploaded = st.file_uploader(
        "Upload Kidney Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        try:
            image = Image.open(uploaded).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="Uploaded Scan",
                    use_container_width=True
                )

            with col2:
                st.subheader("Scan Information")
                st.write("Filename:", uploaded.name)
                st.write("Image dimensions:", image.size)

                st.info(
                    "The current model predicts Cyst, "
                    "Normal, Stone or Tumor."
                )

            if st.button(
                "🚀 Analyse Scan",
                use_container_width=True
            ):

                with st.spinner(
                    "AI model is analysing the image..."
                ):

                    model = load_kidney_model()

                    predicted_class, confidence, scores = (
                        predict_kidney_image(image, model)
                    )

                st.success("Analysis completed!")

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

                st.subheader("Class Probability Scores")

                for class_name, score in scores.items():

                    st.write(
                        f"**{class_name}: {score:.2f}%**"
                    )

                    st.progress(
                        min(1.0, max(0.0, score / 100))
                    )

                # Save scan result in Supabase
                try:
                    save_scan_record(
                        supabase,
                        user_id,
                        uploaded.name,
                        predicted_class,
                        confidence,
                        scores
                    )

                    st.success(
                        "Scan result saved to patient history."
                    )

                except Exception as e:
                    st.error(
                        f"Scan was analysed but database save failed: {e}"
                    )

                report = {
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    ),
                    "Image": uploaded.name,
                    "Prediction": predicted_class,
                    "Confidence": confidence,
                    "Scores": scores
                }

                st.session_state.latest_report = report

                st.warning(
                    "This is an AI image classification result, "
                    "not a confirmed diagnosis. This model does "
                    "not measure stone or tumour size in mm, "
                    "determine exact location, or decide treatment."
                )

        except Exception as e:
            st.error(f"Image analysis error: {e}")


# =====================================================
# 10. GROQ + RAG CHATBOT
# =====================================================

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


# =====================================================
# 11. EDUCATION STUDIO
# =====================================================

elif page == "Education Studio":

    st.markdown(
        '<div class="section-title">🎬 Kidney Education Studio</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Add verified kidney health educational videos."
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

            video_url = st.text_input(
                "YouTube or MP4 Video URL",
                key="url_" + topic
            )

            if st.button(
                "Save Video",
                key="save_" + topic
            ):

                if video_url.startswith(
                    ("https://", "http://")
                ):

                    st.session_state.videos = [
                        v for v in st.session_state.videos
                        if v["title"] != topic
                    ]

                    st.session_state.videos.append({
                        "title": topic,
                        "url": video_url
                    })

                    st.success("Video saved!")
                else:
                    st.error("Enter a valid video URL.")

    st.divider()

    st.subheader("📺 Educational Video Library")

    if st.session_state.videos:

        for video in st.session_state.videos:

            st.markdown("### " + video["title"])
            st.video(video["url"])

    else:
        st.info("No videos added yet.")


# =====================================================
# 12. DIET & NUTRITION
# =====================================================

elif page == "Diet & Nutrition":

    st.markdown(
        '<div class="section-title">🥗 Kidney Nutrition Center</div>',
        unsafe_allow_html=True
    )

    st.write(
        "General kidney nutrition education. "
        "Personal diet depends on kidney function and lab results."
    )

    topics = {
        "Sodium & Salt": (
            "Excess sodium can increase blood pressure "
            "and fluid retention. Ask your clinician "
            "about your appropriate sodium limit."
        ),
        "Hydration": (
            "Fluid requirements vary. Some kidney patients "
            "need fluid restrictions. Follow your clinician's advice."
        ),
        "Protein": (
            "Protein requirements depend on kidney function, "
            "treatment and nutritional status."
        ),
        "Potassium": (
            "Potassium restrictions depend on blood test results. "
            "Ask your renal dietitian before restricting foods."
        ),
        "Phosphorus": (
            "Phosphorus needs vary between patients. "
            "Discuss food choices with your healthcare team."
        )
    }

    for title, description in topics.items():

        with st.container(border=True):
            st.subheader("🥬 " + title)
            st.write(description)

    st.warning(
        "This is general education, not a personal diet prescription."
    )


# =====================================================
# 13. PDF MEDICAL REPORTS
# =====================================================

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
            st.write(f"{name}: {score:.2f}%")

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


# =====================================================
# 14. PATIENT HISTORY
# =====================================================

elif page == "Patient History":

    st.markdown(
        '<div class="section-title">🗂️ Patient Scan History</div>',
        unsafe_allow_html=True
    )

    try:
        records = get_scan_history(
            supabase, user_id
        )

        if records:

            for i, record in enumerate(records, start=1):

                with st.expander(
                    f"Scan {i} – {record.get('prediction', 'Result')}"
                ):

                    st.write(
                        "Filename:",
                        record.get("filename", "")
                    )

                    st.write(
                        "Prediction:",
                        record.get("prediction", "")
                    )

                    st.write(
                        "Confidence:",
                        record.get("confidence", "")
                    )

                    st.write(
                        "Date:",
                        record.get("created_at", "")
                    )

                    scores = record.get("class_scores", {})

                    if isinstance(scores, dict):
                        for name, score in scores.items():
                            st.write(f"{name}: {score}%")

        else:
            st.info("No saved scan history available.")

    except Exception as e:
        st.error(f"History loading error: {e}")


# =====================================================
# 15. HOSPITAL DIRECTORY
# =====================================================

elif page == "Hospital Directory":

    st.markdown(
        '<div class="section-title">🏥 Hospital Directory</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Hospital details shown here are demonstration entries. "
        "Verify contact information before relying on it."
    )

    demo_hospitals = [
        {
            "name": "Government Rajaji Hospital",
            "city": "Madurai",
            "doctor": "Nephrology Department",
            "phone": "0452-2532535",
            "website": "https://madurai.nic.in/"
        },
        {
            "name": "Government Hospital",
            "city": "Kariapatti",
            "doctor": "Duty Medical Officer",
            "phone": "Not verified",
            "website": "https://virudhunagar.nic.in/"
        }
    ]

    for hospital in demo_hospitals:

        with st.container(border=True):

            st.subheader("🏥 " + hospital["name"])

            st.write("Location:", hospital["city"])
            st.write("Department / Doctor:", hospital["doctor"])
            st.write("Contact:", hospital["phone"])

            st.link_button(
                "Official Information",
                hospital["website"]
            )

    st.divider()

    st.subheader("Request an Appointment")

    with st.form("appointment_form"):

        hospital_name = st.selectbox(
            "Select Hospital",
            [h["name"] for h in demo_hospitals]
        )

        doctor_name = st.text_input(
            "Doctor / Department"
        )

        appointment_date = st.date_input(
            "Preferred Date"
        )

        appointment_time = st.selectbox(
            "Preferred Time",
            [
                "09:00 AM",
                "10:00 AM",
                "11:00 AM",
                "02:00 PM",
                "03:00 PM"
            ]
        )

        submit_appointment = st.form_submit_button(
            "Submit Appointment Request"
        )

        if submit_appointment:

            try:
                save_appointment(
                    supabase,
                    user_id,
                    {
                        "hospital_name": hospital_name,
                        "doctor_name": doctor_name,
                        "requested_date": appointment_date.isoformat(),
                        "requested_time": appointment_time
                    }
                )

                st.success(
                    "Appointment request saved. "
                    "This is a request, not a confirmed booking."
                )

            except Exception as e:
                st.error(
                    f"Appointment request error: {e}"
                )


# =====================================================
# 16. MY APPOINTMENTS
# =====================================================

elif page == "My Appointments":

    st.markdown(
        '<div class="section-title">📅 My Appointment Requests</div>',
        unsafe_allow_html=True
    )

    try:
        appointments = get_appointments(
            supabase, user_id
        )

        if appointments:

            for appointment in appointments:

                with st.container(border=True):

                    st.subheader(
                        appointment.get("hospital_name", "Hospital")
                    )

                    st.write(
                        "Doctor:",
                        appointment.get("doctor_name", "")
                    )

                    st.write(
                        "Date:",
                        appointment.get("requested_date", "")
                    )

                    st.write(
                        "Time:",
                        appointment.get("requested_time", "")
                    )

                    st.write(
                        "Status:",
                        appointment.get("status", "Pending")
                    )

        else:
            st.info("No appointment requests found.")

    except Exception as e:
        st.error(f"Appointment loading error: {e}")


# =====================================================
# 17. ABOUT
# =====================================================

elif page == "About":

    st.markdown(
        '<div class="section-title">ℹ️ About KidneyCare AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    ### Sethu Institute of Technology

    **Department of Artificial Intelligence and Data Science**

    KidneyCare AI combines:

    - Artificial Intelligence
    - TensorFlow / Keras
    - Hugging Face
    - Groq API
    - Retrieval-Augmented Generation
    - FAISS Vector Search
    - Supabase Database
    - Streamlit

    This project is an educational prototype.
    It is not a clinical diagnostic or treatment system.
    """)


# =====================================================
# 18. FOOTER
# =====================================================

st.divider()

st.markdown("""
<center>
<p style="color:#7895a9;">
🩺 KidneyCare AI | Sethu Institute of Technology
<br>
Department of Artificial Intelligence and Data Science
<br>
Educational Prototype – Not a substitute for medical care
</p>
</center>
""", unsafe_allow_html=True)
