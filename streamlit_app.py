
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
# 7. PATIENT PROFILE DATABASE
# =====================================================

def get_patient_profile():

    client = get_supabase()

    result = (
        client.table("patients")
        .select("*")
        .eq("user_id", st.session_state.user_id)
        .limit(1)
        .execute()
    )

    if result.data:
        return result.data[0]

    return None


def save_patient_profile(profile_data):

    client = get_supabase()

    existing = get_patient_profile()

    profile_data["user_id"] = st.session_state.user_id
    profile_data["updated_at"] = datetime.datetime.now().isoformat()

    if existing:

        client.table("patients").update(
            profile_data
        ).eq(
            "user_id",
            st.session_state.user_id
        ).execute()

    else:

        client.table("patients").insert(
            profile_data
        ).execute()


# =====================================================
# 8. SCAN RECORD DATABASE
# =====================================================

def save_scan_record(filename, prediction, confidence):

    client = get_supabase()

    record = {
        "user_id": st.session_state.user_id,
        "filename": filename,
        "prediction": prediction,
        "confidence": float(confidence),
        "created_at": datetime.datetime.now().isoformat()
    }

    client.table("scan_records").insert(
        record
    ).execute()


def get_scan_records():

    client = get_supabase()

    result = (
        client.table("scan_records")
        .select("*")
        .eq("user_id", st.session_state.user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return result.data or []


# =====================================================
# 9. APPOINTMENT DATABASE
# =====================================================


def save_appointment(
    hospital,
    doctor,
    appointment_date,
    reason
):

    client = get_supabase()

    data = {
        "user_id": st.session_state.user_id,
        "hospital_name": hospital,
        "doctor": doctor,
        "appointment_date": str(appointment_date),
        "reason": reason,
        "status": "Pending",
        "created_at": datetime.datetime.now().isoformat()
    }

    client.table("appointment_requests").insert(
        data
    ).execute()


def get_appointments():

    client = get_supabase()

    result = (
        client.table("appointment_requests")
        .select("*")
        .eq("user_id", st.session_state.user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return result.data or []



def get_appointments():

    client = get_supabase()

    result = (
        client.table("appointment_requests")
        .select("*")
        .eq("user_id", st.session_state.user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return result.data or []


# =====================================================
# 10. LOAD KIDNEY AI MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading Kidney AI Model...")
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
# 11. IMAGE PREPROCESSING
# =====================================================

def preprocess_kidney_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================================
# 12. KIDNEY IMAGE PREDICTION
# =====================================================

def predict_kidney_image(image):

    model = load_kidney_model()

    processed_image = preprocess_kidney_image(
        image
    )

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    scores = predictions[0]

    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not match the four class names."
        )

    predicted_index = int(np.argmax(scores))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(scores[predicted_index]) * 100

    return predicted_class, confidence, scores


# =====================================================
# 13. KIDNEY SCAN PAGE
# =====================================================

def render_kidney_scan():

    st.title("🧠 Kidney Scan AI")

    st.write(
        "Upload your kidney MRI or CT image "
        "for AI model classification."
    )

    st.warning(
        "This is an educational prototype. "
        "It cannot provide a medical diagnosis."
    )

    uploaded_file = st.file_uploader(
        "Upload Kidney Scan Image",
        type=["jpg", "jpeg", "png"],
        key="kidney_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Kidney Scan",
            use_container_width=True
        )

        if st.button(
            "🔍 Analyze Scan",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing scan..."):

                    prediction, confidence, scores = (
                        predict_kidney_image(image)
                    )

                st.session_state.last_prediction = prediction
                st.session_state.last_confidence = confidence
                st.session_state.last_scores = scores.tolist()
                st.session_state.last_filename = uploaded_file.name

                try:

                    save_scan_record(
                        uploaded_file.name,
                        prediction,
                        confidence
                    )

                    st.success("Scan history saved!")

                except Exception as db_error:

                    st.warning(
                        f"Scan result could not be saved: {db_error}"
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")

    if "last_prediction" in st.session_state:

        st.divider()

        st.subheader("AI Prediction Result")

        st.metric(
            "Predicted Category",
            st.session_state.last_prediction
        )

        st.metric(
            "Model Score",
            f"{st.session_state.last_confidence:.2f}%"
        )

        st.caption(
            "Model score is not a confirmed probability "
            "of disease or a clinical diagnosis."
        )

        st.subheader("Class-wise Scores")

        for name, score in zip(
            CLASS_NAMES,
            st.session_state.last_scores
        ):

            st.write(
                f"**{name}:** {score * 100:.2f}%"
            )

            st.progress(
                min(max(float(score), 0.0), 1.0)
            )

        st.info(
            "Please consult a radiologist or qualified doctor "
            "to interpret your scan."
        )

# =====================================================
# 14. PATIENT PROFILE AND MEDICAL HISTORY
# =====================================================

def render_patient_profile():

    st.title("👤 Patient Details & Medical History")

    st.write(
        "Please provide your personal and medical information."
    )

    profile = get_patient_profile() or {}

    with st.form("patient_profile_form"):

        st.header("Personal Information")

        full_name = st.text_input(
            "Full Name",
            value=profile.get(
                "full_name",
                st.session_state.get("patient_name", "")
            )
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=int(profile.get("age") or 20)
        )

        gender_options = [
            "Select", "Female", "Male", "Other"
        ]

        saved_gender = profile.get("gender", "Select")

        gender = st.selectbox(
            "Gender",
            gender_options,
            index=(
                gender_options.index(saved_gender)
                if saved_gender in gender_options else 0
            )
        )

        blood_options = [
            "Select", "A+", "A-", "B+", "B-",
            "AB+", "AB-", "O+", "O-"
        ]

        saved_blood = profile.get("blood_group", "Select")

        blood_group = st.selectbox(
            "Blood Group",
            blood_options,
            index=(
                blood_options.index(saved_blood)
                if saved_blood in blood_options else 0
            )
        )

        phone = st.text_input(
            "Phone Number",
            value=profile.get("phone", "")
        )

        city = st.text_input(
            "City",
            value=profile.get("city", "")
        )

        st.divider()

        st.header("Previous Medical History")

        has_diabetes = st.checkbox(
            "Do you have Diabetes?",
            value=bool(profile.get("has_diabetes", False))
        )

        has_blood_pressure = st.checkbox(
            "Do you have High Blood Pressure?",
            value=bool(profile.get("has_blood_pressure", False))
        )

        other_conditions = st.text_area(
            "Other Existing Diseases",
            value=profile.get("other_conditions", ""),
            placeholder="Mention other diagnosed conditions"
        )

        allergies = st.text_area(
            "Known Allergies",
            value=profile.get("allergies", ""),
            placeholder="Mention any known allergies"
        )

        previous_treatment = st.text_area(
            "Previous Surgeries or Treatments",
            value=profile.get("previous_treatment", "")
        )

        medical_history = st.text_area(
            "Previous Medical History",
            value=profile.get("medical_history", "")
        )

        st.divider()

        st.header("Current Symptoms")

        symptoms = st.text_area(
            "Describe Your Current Symptoms",
            value=profile.get("symptoms", ""),
            placeholder=(
                "Example: Back pain, fever, "
                "pain during urination, blood in urine..."
            )
        )

        duration = st.text_input(
            "How long have you had these symptoms?",
            value=profile.get("symptom_duration", "")
        )

        submitted = st.form_submit_button(
            "💾 Save Patient Details",
            use_container_width=True
        )

        if submitted:

            if not full_name.strip():

                st.error("Please enter your full name.")

            else:

                data = {
                    "full_name": full_name,
                    "age": int(age),
                    "gender": gender,
                    "blood_group": blood_group,
                    "phone": phone,
                    "city": city,
                    "has_diabetes": has_diabetes,
                    "has_blood_pressure": has_blood_pressure,
                    "other_conditions": other_conditions,
                    "allergies": allergies,
                    "previous_treatment": previous_treatment,
                    "medical_history": medical_history,
                    "symptoms": symptoms,
                    "symptom_duration": duration
                }

                try:

                    save_patient_profile(data)

                    st.success(
                        "Patient details and medical history saved!"
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Unable to save profile: {e}"
                    )


# =====================================================
# 15. DASHBOARD
# =====================================================

def render_dashboard():

    st.markdown("""
    <div class="hero">
        <h1>🩺 KidneyCare AI Dashboard</h1>
        <p>AI-powered Kidney Health Support System</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader(
        "Welcome, "
        + st.session_state.get("patient_name", "Patient")
        + "!"
    )

    try:

        records = get_scan_records()

        appointments = get_appointments()

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Scans",
                len(records)
            )

        with col2:

            st.metric(
                "Appointment Requests",
                len(appointments)
            )

        with col3:

            st.metric(
                "Latest Prediction",
                records[0]["prediction"] if records else "No scans"
            )

        st.divider()

        st.subheader("Recent Scan History")

        if records:

            for record in records[:5]:

                with st.container(border=True):

                    st.write(
                        "**Prediction:** "
                        + str(record.get("prediction", "N/A"))
                    )

                    st.write(
                        "**Model Score:** "
                        + f"{float(record.get('confidence', 0)):.2f}%"
                    )

                    st.caption(
                        record.get("created_at", "")
                    )

        else:

            st.info(
                "No scan history available. "
                "Upload a scan in Kidney Scan AI."
            )

    except Exception as e:

        st.warning(
            f"Dashboard data unavailable: {e}"
        )

    st.divider()

    st.subheader("Quick Navigation")

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button("👤 Patient Profile", use_container_width=True):

            st.session_state.page = "Patient Profile"
            st.rerun()

    with col2:

        if st.button("🧠 Kidney Scan AI", use_container_width=True):

            st.session_state.page = "Kidney Scan AI"
            st.rerun()

    with col3:

        if st.button("🤖 AI Assistant", use_container_width=True):

            st.session_state.page = "AI Health Assistant"
            st.rerun()

# =====================================================
# 16. LOAD RAG KNOWLEDGE BASE
# =====================================================

@st.cache_resource(show_spinner="Loading Kidney Knowledge Base...")
def load_rag():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_PATH}"
        )

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Knowledge chunks not found: {CHUNKS_PATH}"
        )

    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "rb") as file:
        chunks = pickle.load(file)

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return index, chunks, embedding_model


# =====================================================
# 17. GROQ CLIENT
# =====================================================

def get_groq_client():

    api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY missing in Streamlit Secrets."
        )

    return Groq(api_key=api_key)


# =====================================================
# 18. RETRIEVE KIDNEY KNOWLEDGE
# =====================================================

def retrieve_kidney_context(question):

    index, chunks, embedding_model = load_rag()

    vector = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    distances, indices = index.search(vector, 4)

    retrieved = []

    for idx in indices[0]:

        if idx < 0 or idx >= len(chunks):
            continue

        chunk = chunks[idx]

        if isinstance(chunk, dict):
            content = (
                chunk.get("text")
                or chunk.get("content")
                or str(chunk)
            )
        else:
            content = str(chunk)

        retrieved.append(content)

    return "\n\n".join(retrieved)


# =====================================================
# 19. ASK KIDNEYCARE AI
# =====================================================

def ask_kidney_assistant(question, language):

    context = retrieve_kidney_context(question)

    client = get_groq_client()

    system_prompt = f"""
You are KidneyCare AI, an educational kidney-health assistant.

Answer in {language}.

Use the following retrieved knowledge:
{context}

Rules:
1. Do not invent medical information.
2. If the context is insufficient, say so.
3. Never diagnose a patient.
4. Never prescribe medicine or dosage.
5. Encourage consultation with qualified doctors.
6. Use simple language.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0.3,
        max_tokens=1000
    )

    return response.choices[0].message.content


# =====================================================
# 20. AI HEALTH ASSISTANT PAGE
# =====================================================

def render_health_assistant():

    st.title("🤖 AI Kidney Health Assistant")

    st.write(
        "Ask questions about kidney health and general care."
    )

    language = st.selectbox(
        "Select Language",
        ["English", "Tamil"]
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask your kidney health question..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching knowledge..."):

                try:

                    answer = ask_kidney_assistant(
                        question,
                        language
                    )

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(
                        f"Assistant error: {e}"
                    )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []
        st.rerun()


# =====================================================
# 21. DIET AND NUTRITION
# =====================================================

def render_diet_nutrition():

    st.title("🥗 Kidney Diet & Nutrition")

    st.warning(
        "Diet depends on kidney function and blood test results. "
        "Consult a renal dietitian before changing your diet."
    )

    tab1, tab2, tab3 = st.tabs([
        "Healthy Habits",
        "Food Information",
        "Daily Tips"
    ])

    with tab1:

        st.subheader("Healthy Kidney Habits")

        st.markdown("""
        - Follow a balanced diet.
        - Reduce excess salt when advised.
        - Maintain a healthy body weight.
        - Avoid unnecessary painkillers.
        - Follow your doctor's fluid recommendations.
        - Attend regular medical check-ups.
        """)

    with tab2:

        st.subheader("Food Information")

        foods = {
            "Fruits": [
                "Apple",
                "Grapes",
                "Pineapple",
                "Strawberries"
            ],
            "Vegetables": [
                "Cabbage",
                "Cauliflower",
                "Cucumber",
                "Capsicum"
            ],
            "Protein Sources": [
                "Egg",
                "Fish",
                "Chicken",
                "Dal"
            ]
        }

        for category, items in foods.items():

            with st.expander(category):

                for item in items:
                    st.write("• " + item)

        st.info(
            "Potassium, phosphorus and protein needs "
            "vary according to individual kidney function."
        )

    with tab3:

        tips = [
            "Take prescribed medicines as directed.",
            "Monitor blood pressure if advised.",
            "Avoid excessive salt.",
            "Do not ignore urinary symptoms.",
            "Follow your doctor's fluid advice.",
            "Attend scheduled check-ups."
        ]

        for tip in tips:
            st.success("✓ " + tip)


# =====================================================
# 22. KIDNEY ANIMATION VIDEO STUDIO
# =====================================================

def render_education_studio():



    st.title("🎬 Kidney Animation Studio")

    st.write(
        "Watch medical animations to understand "
        "kidney functions and kidney diseases."
    )

    videos = {
        "Kidney Stones - Medical Animation": {
            "url": "https://medlineplus.gov/ency/videos/mov/200031_eng.mp4",
            "description": "Animation explaining how kidney stones form."
        }
    }

    selected = st.selectbox(
        "Choose Animation Video",
        list(videos.keys())
    )

    st.subheader(selected)

    st.write(videos[selected]["description"])

    try:

        st.video(videos[selected]["url"])

    except Exception as e:

        st.error(f"Video could not be loaded: {e}")

    st.divider()

    st.subheader("More Kidney Learning Videos")

    st.markdown("""
    **1. Kidney Function 101**

    [Watch Kidney Function Video](https://www.youtube.com/watch?v=FN3MFhYPWWo)

    **2. Kidney Stones Animation**

    [Watch MedlinePlus Animation](https://medlineplus.gov/ency/anatomyvideos/000075.htm)

    **3. NHS Kidney Stones Animation**

    [Watch NHS Animation](https://www.nhs.uk/conditions/kidney-stones/)

    **4. National Kidney Foundation Videos**

    [Open Video Library](https://www.kidney.org/kidney-topics/patient-education-library-videos)
    """)

    st.info(
        "Educational videos only. They do not replace "
        "professional medical advice."
    )


# =====================================================
# 23. PATIENT HISTORY
# =====================================================

def render_patient_history():

    st.title("📋 Patient Medical & Scan History")

    try:

        profile = get_patient_profile() or {}

        st.subheader("Previous Medical Information")

        st.write(
            "**Diabetes:**",
            "Yes" if profile.get("has_diabetes") else "No"
        )

        st.write(
            "**High Blood Pressure:**",
            "Yes" if profile.get("has_blood_pressure") else "No"
        )

        st.write(
            "**Other Conditions:**",
            profile.get("other_conditions") or "Not provided"
        )

        st.write(
            "**Allergies:**",
            profile.get("allergies") or "Not provided"
        )

        st.write(
            "**Previous Treatment:**",
            profile.get("previous_treatment") or "Not provided"
        )

        st.write(
            "**Symptoms:**",
            profile.get("symptoms") or "Not provided"
        )

        st.write(
            "**Symptom Duration:**",
            profile.get("symptom_duration") or "Not provided"
        )

        st.divider()

        st.subheader("Previous Scan History")

        records = get_scan_records()

        if not records:

            st.info("No scan records available.")

        else:

            for i, record in enumerate(records, start=1):

                with st.expander(f"Scan Record {i}"):

                    st.write(
                        "**File:**",
                        record.get("filename", "N/A")
                    )

                    st.write(
                        "**Prediction:**",
                        record.get("prediction", "N/A")
                    )

                    st.write(
                        "**Model Score:**",
                        f"{float(record.get('confidence', 0)):.2f}%"
                    )

                    st.caption(
                        record.get("created_at", "")
                    )

    except Exception as e:

        st.error(f"History loading error: {e}")


# =====================================================
# 24. HOSPITAL DIRECTORY
# =====================================================

def render_hospital_directory():

    st.title("🏥 Hospital Directory")

    st.write(
        "Explore hospitals in Madurai. "
        "Verify services and availability directly with each hospital."
    )

    hospitals = [

        {
            "name": "Government Rajaji Hospital",
            "location": "Panagal Road, Madurai",
            "type": "Government Hospital",
            "url": "https://madurai.nic.in/"
        },

        {
            "name": "Meenakshi Mission Hospital",
            "location": "Melur Road, Madurai",
            "type": "Multi-speciality Hospital",
            "url": "https://www.meenakshimission.org/"
        }

    ]

    for hospital in hospitals:

        with st.container(border=True):

            st.subheader(hospital["name"])

            st.write("📍 " + hospital["location"])

            st.write("Type: " + hospital["type"])

            st.link_button(
                "Visit Hospital Website",
                hospital["url"]
            )

    st.info(
        "This directory does not confirm doctor availability "
        "or provide emergency services."
    )


# =====================================================
# 25. APPOINTMENT DATABASE
# =====================================================


def render_appointments():

    st.title("📅 My Appointments")

    st.subheader("Request a Hospital Appointment")

    with st.form("appointment_form"):

        hospital = st.selectbox(
            "Select Hospital",
            [
                "Government Rajaji Hospital",
                "Meenakshi Mission Hospital"
            ]
        )

        doctor = st.text_input(
            "Doctor / Department",
            placeholder="Example: Nephrology Department"
        )

        appointment_date = st.date_input(
            "Preferred Appointment Date",
            min_value=datetime.date.today()
        )

        reason = st.text_area(
            "Reason for Appointment"
        )

        submitted = st.form_submit_button(
            "Submit Appointment Request",
            use_container_width=True
        )

    if submitted:

        if not doctor.strip():

            st.warning(
                "Please enter doctor or department."
            )

        else:

            try:

                save_appointment(
                    hospital,
                    doctor,
                    appointment_date,
                    reason
                )

                st.success(
                    "Appointment request submitted. Status: Pending."
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Appointment submission failed: {e}"
                )

    st.divider()

    st.subheader("Appointment History")

    try:

        appointments = get_appointments()

        if appointments:

            for appointment in appointments:

                with st.container(border=True):

                    st.write(
                        "**Hospital:** "
                        + str(appointment.get("hospital_name", ""))
                    )

                    st.write(
                        "**Doctor:** "
                        + str(appointment.get("doctor", ""))
                    )

                    st.write(
                        "**Date:** "
                        + str(appointment.get("appointment_date", ""))
                    )

                    st.write(
                        "**Reason:** "
                        + str(appointment.get("reason", ""))
                    )

                    st.write(
                        "**Status:** "
                        + str(appointment.get("status", "Pending"))
                    )

        else:

            st.info("No appointment requests found.")

    except Exception as e:

        st.error(f"Unable to load appointments: {e}")



# =====================================================
# 26. ABOUT PAGE
# =====================================================

def render_about():

    st.title("ℹ️ About KidneyCare AI")

    st.markdown("""
    ## KidneyCare AI

    An AI-powered educational prototype for kidney
    image classification and kidney health information.

    ### Main Features

    - Patient registration and login
    - Patient medical history
    - Diabetes and blood pressure information
    - Kidney image classification
    - AI health assistant with RAG
    - Kidney education videos
    - Diet and nutrition information
    - Patient scan history
    - Hospital directory
    - Appointment requests
    - PDF medical report
    - Email report delivery

    ### Technology Stack

    - Python
    - Streamlit
    - TensorFlow / Keras
    - Hugging Face
    - FAISS
    - Sentence Transformers
    - Groq API
    - Supabase
    - ReportLab

    ### Institution

    Sethu Institute of Technology

    Department of Artificial Intelligence and Data Science
    """)

    st.warning(
        "This is an educational prototype, not a medical device "
        "or a substitute for professional diagnosis."
    )

# =====================================================
# 27. GENERATE COMPLETE PDF REPORT
# =====================================================

def generate_medical_report():

    buffer = io.BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    profile = get_patient_profile() or {}

    records = get_scan_records()

    appointments = get_appointments()

    y = height - 50

    def write_line(text, bold=False, size=10):

        nonlocal y

        if y < 65:

            pdf.showPage()
            y = height - 50

        if bold:

            pdf.setFont("Helvetica-Bold", size)

        else:

            pdf.setFont("Helvetica", size)

        text = str(text).encode(
            "latin-1",
            "replace"
        ).decode("latin-1")

        pdf.drawString(
            45,
            y,
            text[:105]
        )

        y -= 18

    # Header

    write_line("KIDNEYCARE AI", True, 20)

    write_line(
        "Patient Health and AI Scan Report",
        False,
        12
    )

    write_line(
        "Sethu Institute of Technology",
        False,
        10
    )

    y -= 15

    pdf.line(45, y, width - 45, y)

    y -= 30

    # Personal information

    write_line("1. PATIENT INFORMATION", True, 14)

    patient_fields = [
        ("Name", profile.get("full_name")),
        ("Age", profile.get("age")),
        ("Gender", profile.get("gender")),
        ("Blood Group", profile.get("blood_group")),
        ("Phone", profile.get("phone")),
        ("City", profile.get("city"))
    ]

    for label, value in patient_fields:

        write_line(
            f"{label}: {value if value not in (None, '') else 'Not provided'}"
        )

    y -= 12

    # Medical history

    write_line("2. PREVIOUS MEDICAL HISTORY", True, 14)

    history_fields = [
        ("Diabetes", "Yes" if profile.get("has_diabetes") else "No / Not reported"),
        ("High Blood Pressure", "Yes" if profile.get("has_blood_pressure") else "No / Not reported"),
        ("Other Conditions", profile.get("other_conditions")),
        ("Allergies", profile.get("allergies")),
        ("Previous Treatment", profile.get("previous_treatment")),
        ("Medical History", profile.get("medical_history")),
        ("Current Symptoms", profile.get("symptoms")),
        ("Symptom Duration", profile.get("symptom_duration"))
    ]

    for label, value in history_fields:

        write_line(
            f"{label}: {value if value not in (None, '') else 'Not provided'}"
        )

    y -= 12

    # Scan information

    write_line("3. KIDNEY AI SCAN RESULTS", True, 14)

    if records:

        for record in records[:5]:

            write_line(
                "File: " + str(record.get("filename", "N/A"))
            )

            write_line(
                "Prediction: " + str(record.get("prediction", "N/A"))
            )

            write_line(
                "Model Score: "
                + f"{float(record.get('confidence', 0)):.2f}%"
            )

            write_line(
                "Date: " + str(record.get("created_at", ""))
            )

            y -= 8

    elif "last_prediction" in st.session_state:

        write_line(
            "Latest Prediction: "
            + st.session_state.last_prediction
        )

        write_line(
            "Model Score: "
            + f"{st.session_state.last_confidence:.2f}%"
        )

    else:

        write_line("No scan results available.")

    y -= 12

    # Appointments

    write_line("4. APPOINTMENT HISTORY", True, 14)

    if appointments:

        for appointment in appointments[:5]:

            write_line(
                "Hospital: " + str(appointment.get("hospital", ""))
            )

            write_line(
                "Doctor: " + str(appointment.get("doctor", ""))
            )

            write_line(
                "Date: " + str(appointment.get("appointment_date", ""))
            )

            write_line(
                "Status: " + str(appointment.get("status", "Pending"))
            )

            y -= 8

    else:

        write_line("No appointment requests available.")

    y -= 15

    # Disclaimer

    write_line("5. IMPORTANT MEDICAL DISCLAIMER", True, 12)

    write_line(
        "This report is generated by an educational AI prototype."
    )

    write_line(
        "Model predictions are not confirmed medical diagnoses."
    )

    write_line(
        "Consult a qualified doctor or radiologist for interpretation."
    )

    write_line(
        "Do not use this report alone to make treatment decisions."
    )

    y -= 20

    write_line(
        "Generated by KidneyCare AI",
        True,
        11
    )

    pdf.save()

    buffer.seek(0)

    return buffer


# =====================================================
# 28. EMAIL PDF REPORT
# =====================================================



def send_report_email(receiver_email, pdf_buffer):

    import requests

    api_key = st.secrets.get("RESEND_API_KEY")
    sender_email = st.secrets.get("SENDER_EMAIL")

    if not api_key or not sender_email:
        raise ValueError(
            "RESEND_API_KEY or SENDER_EMAIL missing in Secrets."
        )

    payload = {
        "from": sender_email,
        "to": [receiver_email],
        "subject": "Your KidneyCare AI Patient Report",
        "text": (
            "Hello,\n\n"
            "Your KidneyCare AI patient report is attached.\n\n"
            "This is an educational AI report, "
            "not a confirmed medical diagnosis.\n\n"
            "Thank you,\nKidneyCare AI"
        ),
        "attachments": [
            {
                "filename": "KidneyCare_AI_Report.pdf",
                "content": __import__("base64").b64encode(
                    pdf_buffer.getvalue()
                ).decode("utf-8")
            }
        ]
    }

    response = requests.post(
        "https://api.resend.com/emails",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=30
    )

    if response.status_code not in (200, 201):
        raise Exception(
            f"Email API error {response.status_code}: "
            f"{response.text}"
        )

    return response.json()


# =====================================================
# 29. FINAL MEDICAL REPORT PAGE
# =====================================================

def render_medical_reports():

    st.title("📄 Final Patient Medical Report")

    st.write(
        "Your personal information, medical history, "
        "scan records and appointment details are combined here."
    )

    profile = get_patient_profile() or {}

    st.subheader("Patient Summary")

    st.write(
        "**Patient:** "
        + str(profile.get("full_name", "Not provided"))
    )

    st.write(
        "**Diabetes:** "
        + ("Yes" if profile.get("has_diabetes") else "No / Not reported")
    )

    st.write(
        "**High Blood Pressure:** "
        + ("Yes" if profile.get("has_blood_pressure") else "No / Not reported")
    )

    st.write(
        "**Symptoms:** "
        + str(profile.get("symptoms") or "Not provided")
    )

    st.divider()

    st.subheader("Download Your PDF")

    receiver_email = st.text_input(
        "Patient Email Address",
        placeholder="patient@gmail.com"
    )

    try:

        pdf_file = generate_medical_report()

        st.download_button(
            label="⬇️ Download Complete PDF Report",
            data=pdf_file.getvalue(),
            file_name="KidneyCare_AI_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        if st.button(
            "📧 Send PDF to Email",
            use_container_width=True
        ):

            if not receiver_email.strip():

                st.warning(
                    "Please enter the patient email address."
                )

            else:

                try:

                    send_report_email(
                        receiver_email.strip(),
                        pdf_file
                    )

                    st.success(
                        "PDF report sent successfully to "
                        + receiver_email
                    )

                except Exception as e:

                    st.error(
                        f"Email sending failed: {e}"
                    )

    except Exception as e:

        st.error(
            f"Report generation error: {e}"
        )

# =====================================================
# 30. APPLICATION PAGE ORDER
# =====================================================

PAGES = [
    "Dashboard",
    "Patient Profile",
    "Kidney Scan AI",
    "AI Health Assistant",
    "Education Studio",
    "Diet & Nutrition",
    "Patient History",
    "Hospital Directory",
    "My Appointments",
    "About",
    "Medical Reports"
]


# =====================================================
# 31. PAGE ICONS
# =====================================================

PAGE_ICONS = {
    "Dashboard": "🏠",
    "Patient Profile": "👤",
    "Kidney Scan AI": "🧠",
    "AI Health Assistant": "🤖",
    "Education Studio": "🎬",
    "Diet & Nutrition": "🥗",
    "Patient History": "📋",
    "Hospital Directory": "🏥",
    "My Appointments": "📅",
    "About": "ℹ️",
    "Medical Reports": "📄"
}


# =====================================================
# 32. PAGE RENDER FUNCTION
# =====================================================

def render_page(page):

    if page == "Dashboard":
        render_dashboard()

    elif page == "Patient Profile":
        render_patient_profile()

    elif page == "Kidney Scan AI":
        render_kidney_scan()

    elif page == "AI Health Assistant":
        render_health_assistant()

    elif page == "Education Studio":
        render_education_studio()

    elif page == "Diet & Nutrition":
        render_diet_nutrition()

    elif page == "Patient History":
        render_patient_history()

    elif page == "Hospital Directory":
        render_hospital_directory()

    elif page == "My Appointments":
        render_appointments()

    elif page == "About":
        render_about()

    elif page == "Medical Reports":
        render_medical_reports()


# =====================================================
# 33. BACK AND NEXT NAVIGATION
# =====================================================

def render_navigation():

    current_page = st.session_state.get(
        "page",
        "Dashboard"
    )

    current_index = PAGES.index(current_page)

    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:

        if current_index > 0:

            if st.button(
                "⬅️ Back",
                use_container_width=True,
                key="navigation_back"
            ):

                st.session_state.page = PAGES[
                    current_index - 1
                ]

                st.rerun()

    with col2:

        progress = (current_index + 1) / len(PAGES)

        st.progress(progress)

        st.caption(
            f"{PAGE_ICONS[current_page]} "
            f"{current_page} | "
            f"Page {current_index + 1} of {len(PAGES)}"
        )

    with col3:

        if current_index < len(PAGES) - 1:

            if st.button(
                "Next ➡️",
                use_container_width=True,
                key="navigation_next"
            ):

                st.session_state.page = PAGES[
                    current_index + 1
                ]

                st.rerun()


# =====================================================
# 34. MAIN APPLICATION
# =====================================================

def main():

    # Authentication check

    if "user_id" not in st.session_state:

        render_auth()

        return

    # Initialize navigation

    if st.session_state.get("page") not in PAGES:

        st.session_state.page = "Dashboard"

    # Sidebar

    with st.sidebar:

        st.markdown("""
        <div style="text-align:center;padding:15px;">

            <h1 style="color:#40DCC5;">🩺</h1>

            <h2>KidneyCare AI</h2>

            <p>Smart Kidney Health Support</p>

        </div>
        """, unsafe_allow_html=True)

        st.divider()

        st.caption("APPLICATION MENU")

        selected_page = st.radio(
            "Navigate",
            PAGES,
            index=PAGES.index(st.session_state.page),
            format_func=lambda page: (
                PAGE_ICONS[page] + "  " + page
            ),
            label_visibility="collapsed"
        )

        if selected_page != st.session_state.page:

            st.session_state.page = selected_page

            st.rerun()

        st.divider()

        st.markdown("### 👤 Patient Account")

        st.write(
            st.session_state.get(
                "patient_name",
                "Patient"
            )
        )

        if st.button(
            "🚪 Logout",
            use_container_width=True
        ):

            logout_patient()

    # Render current page

    render_page(st.session_state.page)

    # Back and Next buttons

    render_navigation()

    # Footer

  
    # FOOTER

    st.markdown(
        """
        <div style="
            text-align:center;
            padding:20px;
            color:#A8C4D8;
        ">
            <h3 style="color:#40DCC5;">
                🩺 KidneyCare AI
            </h3>
            <p>Sethu Institute of Technology</p>
            <p>
                Department of Artificial Intelligence
                and Data Science
            </p>
            <small>
                Educational Prototype -
                Not a Medical Diagnosis
            </small>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 35. APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
