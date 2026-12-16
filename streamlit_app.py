
import os
import io
import uuid
import pickle
import datetime
import smtplib
from email.message import EmailMessage
import numpy as np
import streamlit as st
import tensorflow as tf
import faiss

from PIL import Image
from groq import Groq
from supabase import create_client
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071725, #0D2235);
    color: #F4F8FC;
}

section[data-testid="stSidebar"] {
    background: #061522;
    border-right: 1px solid #24445A;
}

h1, h2, h3 {
    color: #40DCC5 !important;
    font-weight: 800 !important;
}

p, label, span {
    color: #E5EDF5;
}

div.stButton > button {
    background: linear-gradient(90deg, #087F8C, #20BFA9);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #35DCC5;
    color: #061522;
    border: 1px solid white;
}

div[data-testid="stForm"] {
    background: #102B40;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #31546B;
}

.hero {
    background: linear-gradient(120deg, #103B52, #075B63);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #287E87;
    margin-bottom: 25px;
}

.hero h1 {
    color: #40DCC5 !important;
}

.small-note {
    color: #A8C4D8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. PROJECT SETTINGS
# =====================================================

REPO_ID = "MuneeraBegam/kidney-disease-classification"
MODEL_FILE = "kidney_model.h5"

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

RAG_FOLDER = "rag-kidneycare"

INDEX_PATH = os.path.join(
    RAG_FOLDER, "kidneycare_faiss.index"
)

CHUNKS_PATH = os.path.join(
    RAG_FOLDER, "kidneycare_chunks.pkl"
)


# =====================================================
# 4. SUPABASE CONNECTION
# =====================================================

def create_supabase_client():

    url = st.secrets.get("SUPABASE_URL")
    key = st.secrets.get("SUPABASE_KEY")

    if not url or not key:
        raise ValueError(
            "SUPABASE_URL or SUPABASE_KEY missing in Secrets."
        )

    return create_client(url, key)


def get_supabase():

    if "supabase_client" not in st.session_state:
        st.session_state.supabase_client = (
            create_supabase_client()
        )

    return st.session_state.supabase_client


# =====================================================
# 5. AUTHENTICATION
# =====================================================

def register_patient(email, password, full_name):

    client = get_supabase()

    return client.auth.sign_up({
        "email": email,
        "password": password,
        "options": {
            "data": {
                "full_name": full_name
            }
        }
    })


def login_patient(email, password):

    client = get_supabase()

    result = client.auth.sign_in_with_password({
        "email": email,
        "password": password
    })

    if not result.user or not result.session:
        raise ValueError("Login failed. Please verify your account.")

    st.session_state.user_id = str(result.user.id)

    st.session_state.patient_name = (
        result.user.user_metadata.get(
            "full_name", "Patient"
        )
    )

    return result


def logout_patient():

    try:
        get_supabase().auth.sign_out()
    except Exception:
        pass

    for key in [
        "user_id",
        "patient_name",
        "messages",
        "last_prediction",
        "last_confidence",
        "last_scores",
        "last_filename"
    ]:
        st.session_state.pop(key, None)

    st.rerun()


# =====================================================
# 6. AUTHENTICATION UI
# =====================================================

def render_auth():

    st.markdown("""
    <div class="hero">
        <h1>🩺 KIDNEYCARE AI</h1>
        <h3>Sethu Institute of Technology</h3>
        <p>Department of Artificial Intelligence and Data Science</p>
        <p>Intelligent Kidney Health Education & Image Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.header("👋 Welcome, Patient")

    tab1, tab2 = st.tabs([
        "📝 Create Account",
        "🔐 Patient Login"
    ])

    with tab1:

        st.subheader("Create Patient Account")

        with st.form("registration_form"):

            name = st.text_input("Patient Full Name")
            email = st.text_input("Email Address")
            password = st.text_input(
                "Create Password",
                type="password"
            )
            confirm = st.text_input(
                "Confirm Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if submitted:

            if not name.strip() or not email.strip():
                st.error("Enter your name and email.")

            elif len(password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif password != confirm:
                st.error("Passwords do not match.")

            else:

                try:

                    result = register_patient(
                        email.strip(),
                        password,
                        name.strip()
                    )

                    if result.session and result.user:

                        st.session_state.user_id = str(
                            result.user.id
                        )

                        st.session_state.patient_name = name.strip()

                        st.success("Account created successfully!")
                        st.rerun()

                    else:

                        st.success(
                            "Registration submitted. "
                            "Check your email and confirm your account, "
                            "then login."
                        )

                except Exception as e:
                    st.error(f"Registration error: {e}")

    with tab2:

        st.subheader("Patient Login")

        with st.form("login_form"):

            email = st.text_input("Registered Email")
            password = st.text_input(
                "Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if submitted:

            try:

                login_patient(
                    email.strip(),
                    password
                )

                st.success("Login successful!")
                st.rerun()

            except Exception as e:
                st.error(f"Login error: {e}")

    st.info(
        "Use your own patient account. "
        "Your medical information should remain private."
    )


# =====================================================
# 7. DATABASE FUNCTIONS
# =====================================================

def get_patient_profile(user_id):

    client = get_supabase()

    result = (
        client.table("patients")
        .select("*")
        .eq("user_id", user_id)
        .limit(1)
        .execute()
    )

    if result.data:
        return result.data[0]

    return None


def save_patient_profile(user_id, data):

    client = get_supabase()

    patient_data = {
        "user_id": user_id,
        "patient_id": data["patient_id"],
        "full_name": data["full_name"],
        "date_of_birth": data["date_of_birth"],
        "gender": data["gender"],
        "blood_group": data["blood_group"],
        "email": data["email"],
        "phone": data["phone"],
        "city": data["city"],
        "emergency_contact": data["emergency_contact"],
        "medical_history": data["medical_history"]
    }

    return (
        client.table("patients")
        .upsert(
            patient_data,
            on_conflict="user_id"
        )
        .execute()
    )


def save_scan_record(
    user_id,
    filename,
    prediction,
    confidence,
    class_scores
):

    client = get_supabase()

    data = {
        "user_id": user_id,
        "filename": filename,
        "prediction": prediction,
        "confidence": float(confidence),
        "class_scores": class_scores
    }

    return (
        client.table("scan_records")
        .insert(data)
        .execute()
    )


def get_scan_history(user_id):

    client = get_supabase()

    result = (
        client.table("scan_records")
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return result.data or []


def save_appointment(user_id, data):

    client = get_supabase()

    appointment_data = {
        "user_id": user_id,
        "hospital_name": data["hospital_name"],
        "doctor_name": data["doctor_name"],
        "requested_date": str(data["requested_date"]),
        "requested_time": data["requested_time"],
        "status": "Pending"
    }

    return (
        client.table("appointment_requests")
        .insert(appointment_data)
        .execute()
    )


def get_appointments(user_id):

    client = get_supabase()

    result = (
        client.table("appointment_requests")
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return result.data or []


# =====================================================
# 8. LOAD KIDNEY MODEL
# =====================================================

@st.cache_resource
def load_kidney_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILE
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


# =====================================================
# 9. LOAD RAG RESOURCES
# =====================================================

@st.cache_resource
def load_rag_resources():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_PATH}"
        )

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"RAG chunks not found: {CHUNKS_PATH}"
        )

    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "rb") as file:
        chunks = pickle.load(file)

    if isinstance(chunks, dict):
        chunks = chunks.get(
            "chunks",
            chunks.get("texts", [])
        )

    encoder = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return index, chunks, encoder


# =====================================================
# 10. GROQ RAG CHATBOT
# =====================================================

def get_groq_client():

    api_key = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    return Groq(api_key=api_key)


def retrieve_context(question, index, chunks, encoder):

    embedding = encoder.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        embedding,
        3
    )

    results = []

    for idx in indices[0]:

        if 0 <= idx < len(chunks):
            results.append(str(chunks[idx]))

    return "\n\n".join(results)


def ask_rag(question, language):

    index, chunks, encoder = load_rag_resources()

    context = retrieve_context(
        question,
        index,
        chunks,
        encoder
    )

    client = get_groq_client()

    language_instruction = (
        "Answer in Tamil."
        if language == "Tamil"
        else "Answer in English."
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are KidneyCare AI, an educational "
                    "kidney health assistant. "
                    "Use only the supplied document context. "
                    "If information is unavailable, say so. "
                    "Do not diagnose or prescribe medicines. "
                    + language_instruction
                )
            },
            {
                "role": "user",
                "content": (
                    f"Document context:\n{context}\n\n"
                    f"Question: {question}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# =====================================================
# 11. SIDEBAR NAVIGATION
# =====================================================

PAGE_ORDER = [
    "Dashboard", "Patient Profile", "Kidney Scan AI", "AI Health Assistant",
    "Education Studio", "Diet & Nutrition", "Patient History",
    "Hospital Directory", "My Appointments", "About", "Medical Reports"
]


def sidebar():

    st.sidebar.markdown("## 🩺 KidneyCare AI")
    st.sidebar.caption("Sethu Institute of Technology")
    st.sidebar.success(f"Welcome, {st.session_state.patient_name}")

    if "nav_page" not in st.session_state or st.session_state.nav_page not in PAGE_ORDER:
        st.session_state.nav_page = PAGE_ORDER[0]

    page = st.sidebar.radio(
        "MAIN NAVIGATION",
        PAGE_ORDER,
        key="nav_page"
    )

    st.sidebar.divider()
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        logout_patient()
    return page


def render_page_navigation(current_page):
    """Consistent Back/Next controls for every main application page."""
    try:
        index = PAGE_ORDER.index(current_page)
    except ValueError:
        return

    st.divider()
    st.progress((index + 1) / len(PAGE_ORDER), text=f"Page {index + 1} of {len(PAGE_ORDER)} — {current_page}")
    back_col, spacer_col, next_col = st.columns([1, 2, 1])
    with back_col:
        if index > 0:
            if st.button("← Back", key=f"page_back_{index}", use_container_width=True):
                st.session_state.nav_page = PAGE_ORDER[index - 1]
                st.rerun()
        else:
            st.button("← Back", disabled=True, key="page_back_disabled", use_container_width=True)
    with next_col:
        if index < len(PAGE_ORDER) - 1:
            if st.button("Next →", key=f"page_next_{index}", use_container_width=True):
                st.session_state.nav_page = PAGE_ORDER[index + 1]
                st.rerun()
        else:
            st.button("Next →", disabled=True, key="page_next_disabled", use_container_width=True)


# =====================================================
# 12. DASHBOARD
# =====================================================

def dashboard():

    st.markdown("""
    <div class="hero">
        <h1>WELCOME TO KIDNEYCARE AI 👋</h1>
        <h3>Your Intelligent Kidney Health Education Platform</h3>
        <p>
        AI-powered kidney image classification,
        medical knowledge assistance and patient management.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    try:
        history = get_scan_history(
            st.session_state.user_id
        )
        scan_count = len(history)
    except Exception:
        scan_count = 0

    try:
        appointments = get_appointments(
            st.session_state.user_id
        )
        appointment_count = len(appointments)
    except Exception:
        appointment_count = 0

    with col1:
        st.metric("🧪 Scan Records", scan_count)

    with col2:
        st.metric("📅 Appointment Requests", appointment_count)

    with col3:
        st.metric("👤 Account", "Active")

    st.divider()

    st.subheader("✨ Platform Features")

    c1, c2 = st.columns(2)

    with c1:
        st.info("🧠 Kidney Image Classification")
        st.info("💬 Groq + RAG Medical Assistant")
        st.info("📁 Patient Medical History")

    with c2:
        st.info("🥗 Diet and Nutrition Education")
        st.info("🎬 Kidney Education Videos")
        st.info("📄 Downloadable Medical Reports")

    st.warning(
        "Educational prototype only. "
        "AI predictions are not medical diagnoses."
    )


# =====================================================
# 13. PATIENT PROFILE
# =====================================================

def patient_profile():

    st.header("👤 Patient Details & Medical History")
    user_id = st.session_state.user_id

    try:
        profile = get_patient_profile(user_id) or {}
    except Exception as e:
        st.error(f"Could not load profile: {e}")
        profile = {}

    saved = profile.get("medical_history") or {}
    if not isinstance(saved, dict):
        saved = {"notes": str(saved)}

    # Reuse the existing medical_history database column as JSON.
    # This avoids requiring extra Supabase columns for each health question.
    with st.form("patient_profile_form"):
        st.subheader("Personal Details")
        full_name = st.text_input("Full Name", value=profile.get("full_name", st.session_state.get("patient_name", "")))
        existing_dob = profile.get("date_of_birth")
        if isinstance(existing_dob, str):
            try:
                existing_dob = datetime.date.fromisoformat(existing_dob[:10])
            except ValueError:
                existing_dob = None
        if not isinstance(existing_dob, datetime.date):
            existing_dob = datetime.date(2000, 1, 1)
        existing_dob = min(existing_dob, datetime.date.today())
        dob = st.date_input("Date of Birth", value=existing_dob, min_value=datetime.date(1900, 1, 1), max_value=datetime.date.today(), format="DD/MM/YYYY")
        gender_options = ["Prefer not to say", "Female", "Male", "Other"]
        gender = st.selectbox("Gender", gender_options, index=gender_options.index(profile.get("gender")) if profile.get("gender") in gender_options else 0)
        blood_options = ["Unknown", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
        blood_group = st.selectbox("Blood Group", blood_options, index=blood_options.index(profile.get("blood_group")) if profile.get("blood_group") in blood_options else 0)
        email = st.text_input("Email", value=profile.get("email", ""))
        phone = st.text_input("Phone Number", value=profile.get("phone", ""))
        city = st.text_input("City", value=profile.get("city", ""))
        emergency_contact = st.text_input("Emergency Contact", value=profile.get("emergency_contact", ""))

        st.divider()
        st.subheader("Previous Medical History")
        diabetes = st.checkbox("Do you have Diabetes?", value=bool(saved.get("diabetes", False)))
        hypertension = st.checkbox("Do you have High Blood Pressure?", value=bool(saved.get("hypertension", False)))
        other_conditions = st.text_area("Other existing diseases / conditions", value=saved.get("other_conditions", ""))
        allergies = st.text_area("Known allergies", value=saved.get("allergies", ""))
        surgeries = st.text_area("Previous surgeries / treatments", value=saved.get("surgeries", ""))
        previous_kidney_history = st.text_area("Previous kidney-related history", value=saved.get("previous_kidney_history", ""))
        current_symptoms = st.text_area("Current symptoms", value=saved.get("current_symptoms", ""), placeholder="Example: back pain, fever, pain during urination...")
        medicines = st.text_area("Current medicines (name only; do not enter dosage advice)", value=saved.get("medicines", ""))
        submitted = st.form_submit_button("💾 Save Patient Details & History", use_container_width=True)

    if submitted:
        if not full_name.strip():
            st.error("Please enter your full name.")
        else:
            history_data = {
                "diabetes": diabetes,
                "hypertension": hypertension,
                "other_conditions": other_conditions,
                "allergies": allergies,
                "surgeries": surgeries,
                "previous_kidney_history": previous_kidney_history,
                "current_symptoms": current_symptoms,
                "medicines": medicines,
            }
            data = {
                "patient_id": profile.get("patient_id", "KCAI-" + uuid.uuid4().hex[:8].upper()),
                "full_name": full_name.strip(),
                "date_of_birth": str(dob),
                "gender": gender,
                "blood_group": blood_group,
                "email": email.strip(),
                "phone": phone.strip(),
                "city": city.strip(),
                "emergency_contact": emergency_contact.strip(),
                "medical_history": history_data,
            }
            try:
                save_patient_profile(user_id, data)
                st.success("Patient details and medical history saved successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Profile save error: {e}")

    st.caption("Share only information you are comfortable storing. This app is an educational prototype, not a clinical record system.")


def kidney_scan():

    st.header("🔬 AI Kidney Scan Analysis")

    st.write(
        "Upload a kidney image for four-class classification."
    )

    uploaded_file = st.file_uploader(
        "Upload Kidney Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded Kidney Image",
            width=400
        )

        if st.button(
            "🚀 Analyse Kidney Image",
            use_container_width=True
        ):

            try:

                with st.spinner("Loading model and analysing..."):

                    model = load_kidney_model()

                    resized = image.resize((224, 224))

                    image_array = np.array(
                        resized,
                        dtype=np.float32
                    ) / 255.0

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    if len(predictions) != len(CLASS_NAMES):
                        raise ValueError(
                            "Model output does not match "
                            "the four configured classes."
                        )

                    predicted_index = int(
                        np.argmax(predictions)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = float(
                        predictions[predicted_index]
                    ) * 100

                    scores = {
                        name: float(score) * 100
                        for name, score in zip(
                            CLASS_NAMES,
                            predictions
                        )
                    }

                    st.session_state.last_prediction = predicted_class
                    st.session_state.last_confidence = confidence
                    st.session_state.last_scores = scores
                    st.session_state.last_filename = uploaded_file.name

                st.success(
                    f"Model Prediction: {predicted_class}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader("📊 Class Scores")

                st.bar_chart(scores)

                for name, score in scores.items():
                    st.write(
                        f"**{name}:** {score:.2f}%"
                    )

                try:

                    save_scan_record(
                        st.session_state.user_id,
                        uploaded_file.name,
                        predicted_class,
                        confidence,
                        scores
                    )

                    st.success("Scan result saved to patient history.")

                except Exception as db_error:
                    st.warning(
                        f"Prediction completed, but database save failed: {db_error}"
                    )

                st.warning(
                    "This is an educational AI model prediction, "
                    "not a confirmed diagnosis. "
                    "A qualified clinician must review medical images."
                )

            except Exception as e:
                st.error(f"Image analysis error: {e}")
                st.info(
                    "If the error mentions InputLayer, batch_shape or optional, "
                    "the H5 file may have been saved with Keras 3 but the app is "
                    "running TensorFlow/Keras 2. Use the updated requirements.txt "
                    "with TensorFlow 2.16.1 or newer, then reboot the Streamlit app."
                )


# =====================================================
# 15. AI HEALTH ASSISTANT
# =====================================================

def chatbot():

    st.header("💬 KidneyCare AI Health Assistant")

    language = st.selectbox(
        "Choose Language / மொழியைத் தேர்வு செய்க",
        ["English", "Tamil"]
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your kidney-related question..."
        if language == "English"
        else "சிறுநீரகம் தொடர்பான கேள்வியைக் கேளுங்கள்..."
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

                with st.spinner("Searching medical knowledge..."):

                    answer = ask_rag(
                        question,
                        language
                    )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Chatbot error: {e}")

    st.caption(
        "Medical education only. Not a substitute for a doctor."
    )


# =====================================================
# 16. EDUCATION VIDEO LIBRARY
# =====================================================

def education_studio():

    st.header("🎬 Kidney Education Studio")
    st.write("Choose a video card. The player opens here when you select Play.")

    # Public educational videos. These are hosted by the named publishers;
    # the app embeds the media rather than downloading/re-uploading copyrighted videos.
    videos = [
        {
            "title": "How Kidney Stones Form – TED-Ed Animation",
            "description": "Animated explanation of how kidney stones develop.",
            "kind": "youtube",
            "url": "https://www.youtube.com/watch?v=W0GpIMNTPYg",
            "source": "TED-Ed"
        },
        {
            "title": "Kidney Stones – MedlinePlus Health Video",
            "description": "Medical animation explaining the urinary tract and kidney stones.",
            "kind": "mp4",
            "url": "https://medlineplus.gov/ency/anatomyvideos/mov/200031_eng.mp4",
            "source": "MedlinePlus / U.S. National Library of Medicine"
        },
        {
            "title": "Kidney Cancer Animated Education Library",
            "description": "Official educational animation collection about kidney cancer.",
            "kind": "link",
            "url": "https://www.kidney.org/kidney-topics/patient-education-library-videos",
            "source": "National Kidney Foundation"
        }
    ]

    if "selected_education_video" not in st.session_state:
        st.session_state.selected_education_video = None

    cols = st.columns(2)
    for i, video in enumerate(videos):
        with cols[i % 2]:
            with st.container(border=True):
                st.subheader("🎞️ " + video["title"])
                st.write(video["description"])
                st.caption("Source: " + video["source"])
                if st.button("▶ Play / Open", key=f"edu_play_{i}", use_container_width=True):
                    st.session_state.selected_education_video = i
                    st.rerun()

    selected = st.session_state.selected_education_video
    if selected is not None:
        video = videos[selected]
        st.divider()
        st.subheader("▶ " + video["title"])
        if video["kind"] == "youtube":
            st.video(video["url"])
        elif video["kind"] == "mp4":
            st.video(video["url"])
        else:
            st.info("This publisher hosts the animation library on its official website.")
            st.link_button("Open official video library", video["url"], use_container_width=True)
        if st.button("Close video", key="close_education_video"):
            st.session_state.selected_education_video = None
            st.rerun()

    st.info("Videos are third-party educational resources. Their publishers retain ownership. They are not personalized medical advice.")


# =====================================================
# 17. DIET ASSISTANT
# =====================================================

def diet_assistant():

    st.header("🥗 Kidney Diet & Nutrition Assistant")

    st.write(
        "General kidney health education. "
        "Diet requirements depend on medical reports and kidney function."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Healthy Habits")

        st.markdown("""
        - Follow a balanced diet.
        - Avoid excessive salt.
        - Maintain healthy blood pressure.
        - Follow your doctor's fluid advice.
        - Attend regular medical check-ups.
        """)

    with col2:

        st.subheader("Important Precautions")

        st.markdown("""
        - Do not self-prescribe supplements.
        - Avoid unnecessary pain medicines.
        - Do not follow extreme diets.
        - Ask a clinician about potassium and phosphorus restrictions.
        """)

    st.info(
        "People with kidney disease may need individual restrictions. "
        "Do not change your diet or fluid intake without medical advice."
    )

    symptoms = st.multiselect(
        "Select symptoms you are experiencing",
        [
            "Pain in side or back",
            "Pain during urination",
            "Blood in urine",
            "Frequent urination",
            "Fever",
            "Nausea or vomiting",
            "Swelling in legs",
            "No symptoms"
        ]
    )

    if st.button("Get General Guidance"):

        if symptoms:

            st.write("Selected symptoms:")

            for symptom in symptoms:
                st.write("- " + symptom)

            st.warning(
                "Symptoms alone cannot identify kidney stones, "
                "cysts or tumors. Seek medical evaluation. "
                "Fever with severe flank pain, inability to urinate, "
                "or severe illness needs urgent medical attention."
            )

        else:
            st.info("Select symptoms to continue.")


# =====================================================
# 18. PDF MEDICAL REPORT
# =====================================================

def create_pdf_report():
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 55
    pdf.setTitle("KidneyCare AI Patient Summary")

    def line(text, bold=False, size=10, gap=18):
        nonlocal y
        if y < 65:
            pdf.showPage()
            y = height - 55
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        safe = str(text).encode("latin-1", "replace").decode("latin-1")
        pdf.drawString(48, y, safe[:105])
        y -= gap

    profile = get_patient_profile(st.session_state.user_id) or {}
    history = profile.get("medical_history") or {}
    if not isinstance(history, dict):
        history = {"notes": str(history)}

    line("KIDNEYCARE AI", True, 20, 28)
    line("Sethu Institute of Technology", False, 11)
    line("Department of Artificial Intelligence and Data Science", False, 9, 26)
    line("PATIENT HEALTH SUMMARY", True, 14, 25)
    line("Generated: " + datetime.datetime.now().strftime("%d-%m-%Y %H:%M"), False, 9, 24)

    line("PERSONAL DETAILS", True, 12, 22)
    for label, value in [
        ("Patient ID", profile.get("patient_id", "Not provided")),
        ("Name", profile.get("full_name", st.session_state.get("patient_name", "Patient"))),
        ("Date of Birth", profile.get("date_of_birth", "Not provided")),
        ("Gender", profile.get("gender", "Not provided")),
        ("Blood Group", profile.get("blood_group", "Not provided")),
        ("Email", profile.get("email", "Not provided")),
        ("Phone", profile.get("phone", "Not provided")),
        ("City", profile.get("city", "Not provided")),
        ("Emergency Contact", profile.get("emergency_contact", "Not provided")),
    ]:
        line(f"{label}: {value}")

    line("PREVIOUS MEDICAL HISTORY", True, 12, 22)
    for label, value in [
        ("Diabetes", "Yes" if history.get("diabetes") else "No / Not reported"),
        ("High Blood Pressure", "Yes" if history.get("hypertension") else "No / Not reported"),
        ("Other Conditions", history.get("other_conditions", "Not provided")),
        ("Allergies", history.get("allergies", "Not provided")),
        ("Previous Surgeries / Treatments", history.get("surgeries", "Not provided")),
        ("Previous Kidney History", history.get("previous_kidney_history", "Not provided")),
        ("Current Symptoms", history.get("current_symptoms", "Not provided")),
        ("Current Medicines", history.get("medicines", "Not provided")),
    ]:
        line(f"{label}: {value}", gap=20)

    line("LATEST AI SCAN RESULT", True, 12, 22)
    line("Image: " + st.session_state.get("last_filename", "No scan recorded"))
    line("Model category: " + st.session_state.get("last_prediction", "No prediction recorded"))
    line("Model score: %.2f%%" % float(st.session_state.get("last_confidence", 0.0)))
    scores = st.session_state.get("last_scores", {})
    if isinstance(scores, dict):
        for name, score in scores.items():
            line(f"{name}: {float(score):.2f}%")

    line("IMPORTANT DISCLAIMER", True, 11, 20)
    line("This report summarizes information entered by the patient and an AI model output.", False, 9)
    line("It is not a medical diagnosis and must not guide treatment decisions.", False, 9)
    line("Please consult a qualified doctor / radiologist for clinical interpretation.", False, 9)
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


def send_report_email(receiver_email, pdf_data):
    sender_email = st.secrets.get("SENDER_EMAIL", "")
    sender_password = st.secrets.get("SENDER_APP_PASSWORD", "")
    if not sender_email or not sender_password:
        raise ValueError("Email settings missing. Add SENDER_EMAIL and SENDER_APP_PASSWORD in Streamlit Secrets.")
    message = EmailMessage()
    message["Subject"] = "Your KidneyCare AI Patient Summary"
    message["From"] = sender_email
    message["To"] = receiver_email
    message.set_content(
        "Hello,\n\nYour KidneyCare AI patient summary is attached. "
        "This is an educational summary, not a medical diagnosis. "
        "Please consult a qualified healthcare professional.\n\nKidneyCare AI"
    )
    message.add_attachment(pdf_data, maintype="application", subtype="pdf", filename="KidneyCare_AI_Report.pdf")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, sender_password)
        server.send_message(message)


def medical_reports():
    st.header("📄 Final Medical Report")
    st.write("Your report is available here after entering your patient details and scan information.")
    try:
        profile = get_patient_profile(st.session_state.user_id) or {}
    except Exception as e:
        st.error(f"Could not load patient profile: {e}")
        profile = {}
    default_email = profile.get("email", "")
    receiver_email = st.text_input("Email address to receive the PDF", value=default_email, key="report_receiver_email")

    if not profile:
        st.warning("Please complete and save Patient Profile before generating the final report.")
        return

    st.success("Patient profile found. Your report will include saved medical history and the latest scan result.")
    if "last_prediction" not in st.session_state:
        st.info("No scan prediction is available in this session yet. The report can still include your saved patient history.")

    pdf_data = create_pdf_report()
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download Final PDF Report",
            data=pdf_data,
            file_name="KidneyCare_AI_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    with col2:
        if st.button("📧 Email PDF Report", use_container_width=True):
            if not receiver_email.strip() or "@" not in receiver_email:
                st.error("Enter a valid email address.")
            else:
                try:
                    send_report_email(receiver_email.strip(), pdf_data)
                    st.success("Report email sent successfully.")
                except Exception as e:
                    st.error(f"Email sending failed: {e}")

    st.caption("The email is sent only after you press the Email PDF Report button. Gmail App Password must be configured in Streamlit Secrets.")


# =====================================================
# 19. PATIENT HISTORY
# =====================================================

def patient_history():

    st.header("📁 Patient Scan History")

    try:

        records = get_scan_history(
            st.session_state.user_id
        )

        if not records:

            st.info("No scan history available.")

        else:

            for record in records:

                with st.expander(
                    f"🧪 {record.get('filename', 'Scan')} - "
                    f"{record.get('prediction', 'Unknown')}"
                ):

                    st.write(
                        "Prediction:",
                        record.get("prediction")
                    )

                    st.write(
                        "Confidence:",
                        record.get("confidence")
                    )

                    st.write(
                        "Date:",
                        record.get("created_at")
                    )

                    st.json(
                        record.get("class_scores", {})
                    )

    except Exception as e:
        st.error(f"History error: {e}")


# =====================================================
# 20. HOSPITAL DIRECTORY
# =====================================================

def hospital_directory():

    st.header("🏥 Hospital Directory")

    st.write(
        "Demo directory. Verify hospital and doctor details "
        "before contacting or visiting."
    )

    demo_hospitals = [
        {
            "name": "Government Rajaji Hospital",
            "city": "Madurai",
            "doctor": "Contact hospital for nephrology availability",
            "phone": "Verify through official hospital directory"
        },
        {
            "name": "Meenakshi Mission Hospital",
            "city": "Madurai",
            "doctor": "Contact hospital for nephrology availability",
            "phone": "Verify through official hospital directory"
        }
    ]

    for hospital in demo_hospitals:

        with st.container(border=True):

            st.subheader("🏥 " + hospital["name"])

            st.write("City:", hospital["city"])

            st.write("Doctor:", hospital["doctor"])

            st.write("Contact:", hospital["phone"])

            st.caption(
                "Demo listing. Not a confirmed appointment."
            )

    st.divider()

    st.subheader("📅 Request an Appointment")

    with st.form("appointment_form"):

        hospital_name = st.text_input("Hospital Name")
        doctor_name = st.text_input("Doctor Name")

        requested_date = st.date_input(
            "Preferred Date",
            value=datetime.date.today(),
            min_value=datetime.date.today(),
            max_value=datetime.date.today() + datetime.timedelta(days=365)
        )

        requested_time = st.selectbox(
            "Preferred Time",
            [
                "09:00 AM",
                "10:00 AM",
                "11:00 AM",
                "02:00 PM",
                "03:00 PM",
                "04:00 PM"
            ]
        )

        submitted = st.form_submit_button(
            "Submit Appointment Request"
        )

    if submitted:

        if not hospital_name.strip():

            st.error("Enter a hospital name.")

        else:

            try:

                save_appointment(
                    st.session_state.user_id,
                    {
                        "hospital_name": hospital_name,
                        "doctor_name": doctor_name,
                        "requested_date": requested_date,
                        "requested_time": requested_time
                    }
                )

                st.success(
                    "Appointment request submitted. "
                    "The hospital must confirm it separately."
                )

            except Exception as e:
                st.error(f"Appointment error: {e}")


# =====================================================
# 21. MY APPOINTMENTS
# =====================================================

def my_appointments():

    st.header("📅 My Appointment Requests")

    try:

        records = get_appointments(
            st.session_state.user_id
        )

        if not records:

            st.info("No appointment requests available.")

        else:

            for item in records:

                with st.container(border=True):

                    st.subheader(
                        item.get("hospital_name", "Hospital")
                    )

                    st.write(
                        "Doctor:",
                        item.get("doctor_name")
                    )

                    st.write(
                        "Date:",
                        item.get("requested_date")
                    )

                    st.write(
                        "Time:",
                        item.get("requested_time")
                    )

                    st.write(
                        "Status:",
                        item.get("status")
                    )

    except Exception as e:
        st.error(f"Appointment history error: {e}")


# =====================================================
# 22. ABOUT
# =====================================================

def about_page():

    st.header("ℹ️ About KidneyCare AI")

    st.markdown("""
    **KidneyCare AI** is an educational healthcare technology
    prototype developed under:

    **Sethu Institute of Technology**

    Department of Artificial Intelligence and Data Science.

    ### Technologies

    - Python
    - Streamlit
    - TensorFlow
    - Hugging Face
    - Groq API
    - FAISS
    - Sentence Transformers
    - Supabase

    ### Important Notice

    This application is for educational and research purposes.
    It is not a certified medical device and does not provide
    confirmed diagnoses, prescriptions or treatment decisions.

    Always consult a qualified healthcare professional.
    """)


# =====================================================
# 23. MAIN APPLICATION
# =====================================================

def main():

    if "user_id" not in st.session_state:

        render_auth()

        return

    page = sidebar()

    if page == "Dashboard":
        dashboard()

    elif page == "Patient Profile":
        patient_profile()

    elif page == "Kidney Scan AI":
        kidney_scan()

    elif page == "AI Health Assistant":
        chatbot()

    elif page == "Education Studio":
        education_studio()

    elif page == "Diet & Nutrition":
        diet_assistant()

    elif page == "Medical Reports":
        medical_reports()

    elif page == "Patient History":
        patient_history()

    elif page == "Hospital Directory":
        hospital_directory()

    elif page == "My Appointments":
        my_appointments()

    elif page == "About":
        about_page()

    render_page_navigation(page)

    st.divider()

    st.markdown(
        "<center>🩺 KidneyCare AI | Sethu Institute of Technology"
        "<br>Department of Artificial Intelligence and Data Science"
        "<br>Educational Prototype – Not a substitute for medical care"
        "</center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()