
import os
import io
import uuid
import pickle
import datetime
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
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #287E87;
    margin-bottom: 22px;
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

def render_header():
    """Compact, single branded header for the signed-in application."""
    st.markdown("""
    <div style="background:linear-gradient(110deg,#102B40,#075B63);
                border:1px solid #287E87;border-radius:16px;
                padding:20px 26px;margin:4px 0 22px 0;">
      <div style="font-size:30px;font-weight:800;color:#40DCC5;">
        🩺 KIDNEYCARE AI
      </div>
      <div style="font-size:15px;color:#F4F8FC;margin-top:7px;">
        Sethu Institute of Technology
      </div>
      <div style="font-size:13px;color:#A8C4D8;margin-top:4px;">
        Department of Artificial Intelligence and Data Science
      </div>
    </div>
    """, unsafe_allow_html=True)


def dashboard():

    render_header()
    st.markdown("## Welcome, " + str(st.session_state.get("patient_name", "Patient")) + " 👋")
    st.caption("Your kidney health information and application tools in one place.")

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

    st.header("👤 Patient Profile")

    user_id = st.session_state.user_id

    try:
        profile = get_patient_profile(user_id)
    except Exception as e:
        st.error(f"Could not load profile: {e}")
        st.info(
            "Check Supabase RLS policies and table permissions."
        )
        profile = None

    if profile is None:
        profile = {}

    default_name = profile.get(
        "full_name",
        st.session_state.patient_name
    )

    st.write("Enter your personal information.")

    with st.form("patient_profile_form"):

        full_name = st.text_input(
            "Full Name",
            value=default_name
        )

        # Keep the field editable across the full valid date range.
        existing_dob = profile.get("date_of_birth")
        if isinstance(existing_dob, str):
            try:
                existing_dob = datetime.date.fromisoformat(existing_dob[:10])
            except ValueError:
                existing_dob = None
        if not isinstance(existing_dob, datetime.date):
            existing_dob = datetime.date(2000, 1, 1)
        existing_dob = min(existing_dob, datetime.date.today())

        dob = st.date_input(
            "Date of Birth",
            value=existing_dob,
            min_value=datetime.date(1900, 1, 1),
            max_value=datetime.date.today(),
            format="DD/MM/YYYY",
            key="patient_dob"
        )

        gender_options = [
            "Prefer not to say",
            "Female",
            "Male",
            "Other"
        ]

        gender = st.selectbox(
            "Gender",
            gender_options,
            index=(
                gender_options.index(profile["gender"])
                if profile.get("gender") in gender_options
                else 0
            )
        )

        blood_options = [
            "Unknown", "A+", "A-", "B+", "B-",
            "AB+", "AB-", "O+", "O-"
        ]

        blood_group = st.selectbox(
            "Blood Group",
            blood_options,
            index=(
                blood_options.index(profile["blood_group"])
                if profile.get("blood_group") in blood_options
                else 0
            )
        )

        email = st.text_input(
            "Email",
            value=profile.get("email", "")
        )

        phone = st.text_input(
            "Phone Number",
            value=profile.get("phone", "")
        )

        city = st.text_input(
            "City",
            value=profile.get("city", "")
        )

        emergency_contact = st.text_input(
            "Emergency Contact",
            value=profile.get("emergency_contact", "")
        )

        st.subheader("Medical History")

        saved_history = profile.get("medical_history") or {}
        if not isinstance(saved_history, dict):
            saved_history = {"notes": str(saved_history)}

        has_diabetes = st.selectbox(
            "Do you have diabetes?",
            ["Not reported", "Yes", "No"],
            index=["Not reported", "Yes", "No"].index(saved_history.get("diabetes", "Not reported"))
            if saved_history.get("diabetes", "Not reported") in ["Not reported", "Yes", "No"] else 0
        )
        has_bp = st.selectbox(
            "Do you have high blood pressure?",
            ["Not reported", "Yes", "No"],
            index=["Not reported", "Yes", "No"].index(saved_history.get("blood_pressure", "Not reported"))
            if saved_history.get("blood_pressure", "Not reported") in ["Not reported", "Yes", "No"] else 0
        )
        symptoms = st.text_area(
            "Current symptoms",
            value=saved_history.get("symptoms", ""),
            placeholder="Example: back pain, fever, pain during urination..."
        )
        allergies = st.text_area(
            "Known allergies",
            value=saved_history.get("allergies", "")
        )
        medical_history = st.text_area(
            "Previous medical conditions / surgeries / treatments",
            value=saved_history.get("notes", "")
        )

        submitted = st.form_submit_button(
            "💾 Save Patient Profile",
            use_container_width=True
        )

    if submitted:

        if not full_name.strip():
            st.error("Please enter your full name.")

        else:

            data = {
                "patient_id": profile.get(
                    "patient_id",
                    "KCAI-" + uuid.uuid4().hex[:8].upper()
                ),
                "full_name": full_name.strip(),
                "date_of_birth": (
                    str(dob) if dob else None
                ),
                "gender": gender,
                "blood_group": blood_group,
                "email": email,
                "phone": phone,
                "city": city,
                "emergency_contact": emergency_contact,
                "medical_history": {
                    "diabetes": has_diabetes,
                    "blood_pressure": has_bp,
                    "symptoms": symptoms,
                    "allergies": allergies,
                    "notes": medical_history
                }
            }

            try:

                save_patient_profile(
                    user_id,
                    data
                )

                st.success("Patient profile saved successfully!")

            except Exception as e:
                st.error(f"Profile save error: {e}")


# =====================================================
# 14. KIDNEY IMAGE ANALYSIS
# =====================================================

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
    """Create a downloadable PDF containing saved profile, history and scan data."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    pdf.setTitle("KidneyCare AI Patient Report")

    user_id = st.session_state.user_id
    try:
        profile = get_patient_profile(user_id) or {}
    except Exception:
        profile = {}
    try:
        scans = get_scan_history(user_id)
    except Exception:
        scans = []
    try:
        appointments = get_appointments(user_id)
    except Exception:
        appointments = []

    y = height - 55
    def line(text, bold=False, size=10):
        nonlocal y
        if y < 60:
            pdf.showPage()
            y = height - 55
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        safe = str(text).encode("latin-1", "replace").decode("latin-1")
        # Wrap long text into printable lines.
        max_chars = 95
        parts = [safe[i:i + max_chars] for i in range(0, max(len(safe), 1), max_chars)]
        for part in parts:
            if y < 60:
                pdf.showPage(); y = height - 55
                pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
            pdf.drawString(45, y, part)
            y -= 16

    line("KIDNEYCARE AI", True, 20)
    line("Sethu Institute of Technology", False, 12)
    line("Department of Artificial Intelligence and Data Science", False, 10)
    y -= 12
    line("PATIENT HEALTH REPORT", True, 15)
    y -= 8

    line("1. PATIENT INFORMATION", True, 12)
    for label, key in [
        ("Patient ID", "patient_id"), ("Full Name", "full_name"),
        ("Date of Birth", "date_of_birth"), ("Gender", "gender"),
        ("Blood Group", "blood_group"), ("Email", "email"),
        ("Phone", "phone"), ("City", "city"),
        ("Emergency Contact", "emergency_contact")
    ]:
        line(f"{label}: {profile.get(key) or 'Not provided'}")

    history = profile.get("medical_history") or {}
    if not isinstance(history, dict):
        history = {"notes": str(history)}
    y -= 8
    line("2. MEDICAL HISTORY", True, 12)
    line(f"Diabetes: {history.get('diabetes', 'Not reported')}")
    line(f"High blood pressure: {history.get('blood_pressure', 'Not reported')}")
    line(f"Current symptoms: {history.get('symptoms') or 'Not provided'}")
    line(f"Allergies: {history.get('allergies') or 'Not provided'}")
    line(f"Previous conditions / surgeries / treatments: {history.get('notes') or 'Not provided'}")

    y -= 8
    line("3. KIDNEY SCAN HISTORY", True, 12)
    if scans:
        for item in scans[:10]:
            line(f"File: {item.get('filename', 'N/A')}")
            line(f"Model output: {item.get('prediction', 'N/A')}")
            line(f"Model score: {item.get('confidence', 'N/A')}%")
            line(f"Date: {item.get('created_at', 'N/A')}")
            y -= 4
    elif st.session_state.get("last_prediction"):
        line(f"Latest model output: {st.session_state.get('last_prediction')}")
        line(f"Model score: {st.session_state.get('last_confidence', 0):.2f}%")
    else:
        line("No scan prediction is available yet.")

    y -= 8
    line("4. APPOINTMENT REQUESTS", True, 12)
    if appointments:
        for item in appointments[:10]:
            line(f"Hospital: {item.get('hospital_name', 'N/A')}")
            line(f"Doctor / Department: {item.get('doctor_name', 'N/A')}")
            line(f"Preferred date: {item.get('requested_date', 'N/A')}")
            line(f"Status: {item.get('status', 'Pending')}")
            y -= 4
    else:
        line("No appointment requests recorded.")

    y -= 10
    line("IMPORTANT MEDICAL DISCLAIMER", True, 11)
    line("This report is generated by an educational AI prototype.")
    line("Model outputs are not confirmed diagnoses or treatment advice.")
    line("Consult a qualified doctor or radiologist for clinical interpretation.")
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


def medical_reports():
    st.header("📄 Final Medical Report")
    st.write("Download a summary of your saved patient details, medical history, scan records and appointment requests.")

    user_id = st.session_state.user_id
    try:
        profile = get_patient_profile(user_id)
        scans = get_scan_history(user_id)
        if profile:
            st.success("Patient profile found. Your report will include saved medical history.")
        else:
            st.info("No saved patient profile was found yet. You can still download a report.")
        if scans:
            st.info("Latest scan record: " + str(scans[0].get("prediction", "Available")))
        else:
            st.info("No scan prediction is available yet. The report can still include saved patient history.")
    except Exception as e:
        st.warning(f"Some database information could not be loaded: {e}")

    try:
        pdf_data = create_pdf_report()
        st.download_button(
            "⬇️ Download Final PDF Report",
            data=pdf_data,
            file_name="KidneyCare_AI_Patient_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    except Exception as e:
        st.error(f"Report generation failed: {e}")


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