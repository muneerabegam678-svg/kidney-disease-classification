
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
INDEX_PATH = os.path.join(RAG_FOLDER, "kidneycare_faiss.index")
CHUNKS_PATH = os.path.join(RAG_FOLDER, "kidneycare_chunks.pkl")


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
        st.session_state.supabase_client = create_supabase_client()
    return st.session_state.supabase_client


# =====================================================
# 5. AUTHENTICATION
# =====================================================

def register_patient(email, password, full_name):
    client = get_supabase()
    return client.auth.sign_up({
        "email": email,
        "password": password,
        "options": {"data": {"full_name": full_name}}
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
        result.user.user_metadata.get("full_name", "Patient")
    )
    return result


def logout_patient():
    try:
        get_supabase().auth.sign_out()
    except Exception:
        pass

    for key in [
        "user_id", "patient_name", "messages",
        "last_prediction", "last_confidence",
        "last_scores", "last_filename"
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

    tab1, tab2 = st.tabs(["📝 Create Account", "🔐 Patient Login"])

    with tab1:
        st.subheader("Create Patient Account")

        with st.form("registration_form"):
            name = st.text_input("Patient Full Name")
            email = st.text_input("Email Address")
            password = st.text_input("Create Password", type="password")
            confirm = st.text_input("Confirm Password", type="password")
            submitted = st.form_submit_button(
                "Create Account", use_container_width=True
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
                        email.strip(), password, name.strip()
                    )
                    if result.session and result.user:
                        st.session_state.user_id = str(result.user.id)
                        st.session_state.patient_name = name.strip()
                        st.success("Account created successfully!")
                        st.rerun()
                    else:
                        st.success(
                            "Registration submitted. Check your email "
                            "and confirm your account, then login."
                        )
                except Exception as e:
                    st.error(f"Registration error: {e}")

    with tab2:
        st.subheader("Patient Login")

        with st.form("login_form"):
            email = st.text_input("Registered Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button(
                "Login", use_container_width=True
            )

        if submitted:
            try:
                login_patient(email.strip(), password)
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
    return result.data[0] if result.data else None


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
        .upsert(patient_data, on_conflict="user_id")
        .execute()
    )


def save_scan_record(
    user_id, filename, prediction, confidence, class_scores
):
    client = get_supabase()
    data = {
        "user_id": user_id,
        "filename": filename,
        "prediction": prediction,
        "confidence": float(confidence),
        "class_scores": class_scores,
        "created_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
    }
    return client.table("scan_records").insert(data).execute()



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
        chunks = chunks.get("chunks", chunks.get("texts", []))

    encoder = SentenceTransformer("all-MiniLM-L6-v2")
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

    scores, indices = index.search(embedding, 3)
    results = []

    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(str(chunks[idx]))

    return "\n\n".join(results)


def ask_rag(question, language):
    index, chunks, encoder = load_rag_resources()
    context = retrieve_context(question, index, chunks, encoder)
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
                    "kidney health assistant. Use only the supplied "
                    "document context. If information is unavailable, "
                    "say so. Do not diagnose or prescribe medicines. "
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
    "Dashboard", "Patient Profile", "Kidney Scan AI",
    "AI Health Assistant", "Education Studio",
    "Diet & Nutrition", "Medical Reports",
    "Patient History", "Hospital Directory",
    "My Appointments", "About"
]


def sidebar():
    st.sidebar.markdown("## 🩺 KidneyCare AI")
    st.sidebar.caption("Sethu Institute of Technology")
    st.sidebar.success(
        f"Welcome, {st.session_state.patient_name}"
    )

    if (
        "nav_page" not in st.session_state
        or st.session_state.nav_page not in PAGE_ORDER
    ):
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
    try:
        index = PAGE_ORDER.index(current_page)
    except ValueError:
        return

    st.divider()
    st.progress(
        (index + 1) / len(PAGE_ORDER),
        text=f"Page {index + 1} of {len(PAGE_ORDER)} — {current_page}"
    )

    back_col, spacer_col, next_col = st.columns([1, 2, 1])

    with back_col:
        if index > 0:
            if st.button(
                "← Back",
                key=f"page_back_{index}",
                use_container_width=True
            ):
                st.session_state.nav_page = PAGE_ORDER[index - 1]
                st.rerun()
        else:
            st.button(
                "← Back",
                disabled=True,
                key="page_back_disabled",
                use_container_width=True
            )

    with next_col:
        if index < len(PAGE_ORDER) - 1:
            if st.button(
                "Next →",
                key=f"page_next_{index}",
                use_container_width=True
            ):
                st.session_state.nav_page = PAGE_ORDER[index + 1]
                st.rerun()
        else:
            st.button(
                "Next →",
                disabled=True,
                key="page_next_disabled",
                use_container_width=True
            )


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
        history = get_scan_history(st.session_state.user_id)
        scan_count = len(history)
    except Exception:
        scan_count = 0

    try:
        appointments = get_appointments(st.session_state.user_id)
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
