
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
        raise ValueError(
            "Login failed. Please verify your account."
        )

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
        <p>AI-powered Kidney Health Support System</p>
    </div>
    """, unsafe_allow_html=True)

    login_tab, register_tab = st.tabs([
        "Login",
        "Create Account"
    ])

    with login_tab:

        st.subheader("Patient Login")

        email = st.text_input(
            "Email Address",
            key="login_email"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", use_container_width=True):

            if not email or not password:
                st.warning("Enter email and password.")

            else:
                try:
                    login_patient(email, password)
                    st.success("Login successful!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Login error: {e}")

    with register_tab:

        st.subheader("Create Patient Account")

        full_name = st.text_input(
            "Full Name",
            key="register_name"
        )

        email = st.text_input(
            "Email Address",
            key="register_email"
        )

        password = st.text_input(
            "Create Password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button(
            "Register",
            use_container_width=True
        ):

            if not full_name or not email or not password:
                st.warning("Please fill all fields.")

            elif password != confirm_password:
                st.error("Passwords do not match.")

            elif len(password) < 6:
                st.error(
                    "Password must contain at least 6 characters."
                )

            else:
                try:
                    result = register_patient(
                        email,
                        password,
                        full_name
                    )

                    if result.session:
                        login_patient(email, password)
                        st.success("Account created!")
                        st.rerun()
                    else:
                        st.success(
                            "Registration successful. "
                            "Please confirm your email, then login."
                        )

                except Exception as e:
                    st.error(f"Registration error: {e}")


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
    profile_data["updated_at"] = (
        datetime.datetime.now().isoformat()
    )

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

def save_scan_record(
    filename,
    prediction,
    confidence
):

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
        "hospital": hospital,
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
        "Upload a kidney scan image to view the "
        "AI model's predicted category."
    )

    st.warning(
        "Educational prototype only. This prediction "
        "is not a medical diagnosis."
    )

    uploaded_file = st.file_uploader(
        "Upload Kidney CT / MRI Image",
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

                with st.spinner(
                    "Analyzing image..."
                ):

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

                    st.success(
                        "Scan result saved to patient history."
                    )

                except Exception as db_error:

                    st.warning(
                        f"Could not save scan history: {db_error}"
                    )

            except Exception as e:

                st.error(
                    f"Model prediction failed: {e}"
                )

    if "last_prediction" in st.session_state:

        prediction = st.session_state.last_prediction

        confidence = st.session_state.last_confidence

        st.divider()

        st.subheader("AI Prediction Result")

        st.metric(
            "Predicted Category",
            prediction
        )

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence is the model's output score, "
            "not the probability of having a disease."
        )

        st.subheader("Class-wise Model Scores")

        scores = st.session_state.last_scores

        for name, score in zip(CLASS_NAMES, scores):

            st.write(
                f"**{name}** – {score * 100:.2f}%"
            )

            st.progress(
                min(max(float(score), 0.0), 1.0)
            )

        st.info(
            "Please consult a qualified medical professional "
            "for interpretation of your scan."
        )


# =====================================================
# 14. LOAD RAG KNOWLEDGE BASE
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
# 15. GROQ CLIENT
# =====================================================

def get_groq_client():

    api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:

        raise ValueError(
            "GROQ_API_KEY is missing in Streamlit Secrets."
        )

    return Groq(api_key=api_key)


# =====================================================
# 16. RETRIEVE KNOWLEDGE
# =====================================================

def retrieve_kidney_context(question):

    index, chunks, embedding_model = load_rag()

    question_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    distances, indices = index.search(
        question_vector,
        4
    )

    retrieved = []

    for index_number in indices[0]:

        if index_number < 0:
            continue

        if index_number >= len(chunks):
            continue

        chunk = chunks[index_number]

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
# 17. KIDNEY HEALTH AI ASSISTANT
# =====================================================

def ask_kidney_assistant(question, language):

    context = retrieve_kidney_context(question)

    if not context.strip():

        context = (
            "No relevant information was retrieved "
            "from the kidney knowledge base."
        )

    client = get_groq_client()

    system_prompt = f"""
You are KidneyCare AI, an educational kidney-health
information assistant.

Answer in {language}.

Rules:
1. Use the supplied knowledge context.
2. Do not invent medical facts.
3. If the context does not contain the answer,
   clearly say that the information is unavailable.
4. Never claim to diagnose a patient.
5. Never prescribe medicines or dosages.
6. Encourage professional medical consultation.
7. Use simple language.

Knowledge context:
{context}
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
# 18. AI HEALTH ASSISTANT PAGE
# =====================================================

def render_health_assistant():

    st.title("🤖 AI Kidney Health Assistant")

    st.write(
        "Ask questions about kidney health, "
        "kidney stones, cysts, and general care."
    )

    language = st.selectbox(
        "Choose Answer Language",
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

            with st.spinner(
                "Searching kidney health knowledge..."
            ):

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


# =====================================================
# 19. CLEAR CHAT
# =====================================================

def clear_chat():

    st.session_state.messages = []

    st.rerun()

# =====================================================
# 20. PATIENT PROFILE PAGE
# =====================================================

def render_patient_profile():

    st.title("👤 Patient Profile")

    profile = get_patient_profile()

    if profile is None:
        profile = {}

    with st.form("patient_profile_form"):

        st.subheader("Personal Information")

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

        gender = st.selectbox(
            "Gender",
            ["Select", "Female", "Male", "Other"],
            index=(
                ["Select", "Female", "Male", "Other"].index(
                    profile.get("gender", "Select")
                )
                if profile.get("gender", "Select")
                in ["Select", "Female", "Male", "Other"]
                else 0
            )
        )

        blood_group = st.selectbox(
            "Blood Group",
            [
                "Select",
                "A+",
                "A-",
                "B+",
                "B-",
                "AB+",
                "AB-",
                "O+",
                "O-"
            ],
            index=(
                [
                    "Select", "A+", "A-", "B+", "B-",
                    "AB+", "AB-", "O+", "O-"
                ].index(profile.get("blood_group", "Select"))
                if profile.get("blood_group", "Select")
                in [
                    "Select", "A+", "A-", "B+", "B-",
                    "AB+", "AB-", "O+", "O-"
                ]
                else 0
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

        medical_history = st.text_area(
            "Previous Medical History",
            value=profile.get("medical_history", "")
        )

        symptoms = st.text_area(
            "Current Symptoms",
            value=profile.get("symptoms", "")
        )

        submitted = st.form_submit_button(
            "💾 Save Patient Profile",
            use_container_width=True
        )

        if submitted:

            if not full_name.strip():

                st.error("Please enter your name.")

            else:

                data = {
                    "full_name": full_name,
                    "age": int(age),
                    "gender": gender,
                    "blood_group": blood_group,
                    "phone": phone,
                    "city": city,
                    "medical_history": medical_history,
                    "symptoms": symptoms
                }

                try:

                    save_patient_profile(data)

                    st.success(
                        "Patient profile saved successfully!"
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Unable to save profile: {e}"
                    )


# =====================================================
# 21. DASHBOARD PAGE
# =====================================================

def render_dashboard():

    st.markdown("""
    <div class="hero">
        <h1>🩺 KidneyCare AI Dashboard</h1>
        <p>Your AI-powered kidney health support system</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader(
        f"Welcome, {st.session_state.get('patient_name', 'Patient')}!"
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
                "Appointments",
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
                        f"**Prediction:** {record.get('prediction', 'N/A')}"
                    )

                    st.write(
                        f"**Confidence:** "
                        f"{float(record.get('confidence', 0)):.2f}%"
                    )

                    st.caption(
                        record.get("created_at", "")
                    )

        else:

            st.info(
                "No scan records found. Upload a scan in Kidney Scan AI."
            )

    except Exception as e:

        st.warning(
            f"Dashboard data unavailable: {e}"
        )

    st.divider()

    st.subheader("Quick Navigation")

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button(
            "🔍 Kidney Scan AI",
            use_container_width=True
        ):

            st.session_state.page = "Kidney Scan AI"
            st.rerun()

    with col2:

        if st.button(
            "🤖 AI Assistant",
            use_container_width=True
        ):

            st.session_state.page = "AI Health Assistant"
            st.rerun()

    with col3:

        if st.button(
            "🥗 Diet & Nutrition",
            use_container_width=True
        ):

            st.session_state.page = "Diet & Nutrition"
            st.rerun()


# =====================================================
# 22. DIET AND NUTRITION PAGE
# =====================================================

def render_diet_nutrition():

    st.title("🥗 Kidney Diet & Nutrition")

    st.write(
        "General educational information about "
        "healthy eating and kidney care."
    )

    st.warning(
        "Diet requirements vary by kidney function, "
        "blood tests, and medical conditions. "
        "Consult a renal dietitian before making major changes."
    )

    tab1, tab2, tab3 = st.tabs([
        "Healthy Habits",
        "Food Information",
        "Daily Tips"
    ])

    with tab1:

        st.subheader("General Healthy Habits")

        st.markdown("""
        - Follow a balanced eating pattern.
        - Reduce excess salt when advised by your clinician.
        - Maintain a healthy body weight.
        - Avoid unnecessary painkillers or supplements.
        - Follow your doctor's fluid advice.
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

                    st.write(f"• {item}")

        st.info(
            "Some foods may need restriction depending on "
            "potassium, phosphorus, and kidney function."
        )

    with tab3:

        st.subheader("Daily Kidney Care Tips")

        tips = [
            "Take prescribed medicines as directed.",
            "Monitor blood pressure if advised.",
            "Avoid excessive salt.",
            "Do not ignore urinary symptoms.",
            "Keep medical appointments.",
            "Follow individualized fluid recommendations."
        ]

        for tip in tips:

            st.success(f"✓ {tip}")


# =====================================================
# 23. EDUCATION STUDIO
# =====================================================

def render_education_studio():

    st.title("🎓 Kidney Education Studio")

    st.write(
        "Learn about kidney health using educational videos."
    )

    videos = {

        "Kidney Function": (
            "https://www.youtube.com/watch?v=F7w5x0r0m2Y"
        ),

        "Kidney Stones": (
            "https://www.youtube.com/watch?v=W0GpIMNTPYg"
        ),

        "Kidney Health Education": (
            "https://www.kidney.org/kidney-topics"
        )
    }

    st.subheader("📺 Educational Video Library")

    for title, url in videos.items():

        with st.container(border=True):

            st.markdown(f"### {title}")

            if "youtube.com" in url:

                st.video(url)

            else:

                st.markdown(
                    f"[Open Educational Resource]({url})"
                )

    st.divider()

    st.subheader("📚 Kidney Health Topics")

    topics = {

        "Kidney Functions":
            "The kidneys filter waste and excess fluid from blood.",

        "Kidney Cysts":
            "Kidney cysts are fluid-filled sacs. Their significance "
            "depends on their type and clinical findings.",

        "Kidney Stones":
            "Kidney stones are hard deposits that can form in the kidneys.",

        "Kidney Tumors":
            "A kidney mass requires medical assessment and "
            "appropriate imaging and tests."
    }

    for topic, description in topics.items():

        with st.expander(topic):

            st.write(description)

            st.caption(
                "This information is educational and "
                "does not replace professional medical advice."
            )

# =====================================================
# 24. GENERATE PDF MEDICAL REPORT
# =====================================================

def generate_medical_report():

    buffer = io.BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    y = height - 60

    pdf.setTitle("KidneyCare AI Medical Report")

    pdf.setFont("Helvetica-Bold", 20)

    pdf.drawString(
        50,
        y,
        "KIDNEYCARE AI"
    )

    y -= 30

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        50,
        y,
        "AI Kidney Scan Educational Report"
    )

    y -= 35

    pdf.line(
        50,
        y,
        width - 50,
        y
    )

    y -= 35

    profile = get_patient_profile() or {}

    pdf.setFont("Helvetica-Bold", 13)

    pdf.drawString(
        50,
        y,
        "Patient Information"
    )

    y -= 25

    pdf.setFont("Helvetica", 11)

    details = [
        f"Name: {profile.get('full_name', 'Not provided')}",
        f"Age: {profile.get('age', 'Not provided')}",
        f"Gender: {profile.get('gender', 'Not provided')}",
        f"Blood Group: {profile.get('blood_group', 'Not provided')}",
        f"City: {profile.get('city', 'Not provided')}",
        f"Phone: {profile.get('phone', 'Not provided')}"
    ]

    for detail in details:

        pdf.drawString(
            50,
            y,
            detail[:100]
        )

        y -= 20

    y -= 15

    pdf.setFont("Helvetica-Bold", 13)

    pdf.drawString(
        50,
        y,
        "Latest AI Scan Result"
    )

    y -= 25

    pdf.setFont("Helvetica", 11)

    prediction = st.session_state.get(
        "last_prediction",
        "No recent prediction"
    )

    confidence = st.session_state.get(
        "last_confidence",
        0
    )

    pdf.drawString(
        50,
        y,
        f"Predicted Category: {prediction}"
    )

    y -= 20

    pdf.drawString(
        50,
        y,
        f"Model Score: {confidence:.2f}%"
    )

    y -= 40

    pdf.setFont("Helvetica-Bold", 11)

    pdf.drawString(
        50,
        y,
        "Important Medical Disclaimer"
    )

    y -= 20

    pdf.setFont("Helvetica", 9)

    disclaimer = (
        "This is an educational AI-generated report. "
        "It is not a medical diagnosis or a substitute "
        "for a radiologist or qualified doctor. "
        "Please consult a medical professional."
    )

    pdf.drawString(
        50,
        y,
        disclaimer
    )

    y -= 50

    pdf.setFont("Helvetica", 9)

    pdf.drawString(
        50,
        y,
        "Generated by KidneyCare AI"
    )

    pdf.save()

    buffer.seek(0)

    return buffer


# =====================================================
# 25. MEDICAL REPORTS PAGE
# =====================================================

def render_medical_reports():

    st.title("📄 Medical Reports")

    st.write(
        "Generate a PDF containing your profile "
        "and latest AI scan result."
    )

    if st.button(
        "Generate Medical Report",
        use_container_width=True
    ):

        try:

            pdf_file = generate_medical_report()

            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_file,
                file_name="KidneyCare_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Report generation failed: {e}"
            )

    st.info(
        "The report contains an AI model prediction, "
        "not a confirmed clinical diagnosis."
    )


# =====================================================
# 26. PATIENT HISTORY PAGE
# =====================================================

def render_patient_history():

    st.title("📋 Patient Scan History")

    try:

        records = get_scan_records()

        if not records:

            st.info(
                "No scan history available yet."
            )

            return

        st.subheader("Previous Scan Records")

        for number, record in enumerate(records, start=1):

            with st.expander(
                f"Scan {number} - {record.get('prediction', 'Unknown')}"
            ):

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        "**Image File:**"
                    )

                    st.write(
                        record.get("filename", "N/A")
                    )

                with col2:

                    st.write(
                        "**Prediction:**"
                    )

                    st.write(
                        record.get("prediction", "N/A")
                    )

                st.write(
                    "**Model Score:** "
                    f"{float(record.get('confidence', 0)):.2f}%"
                )

                st.caption(
                    record.get("created_at", "")
                )

    except Exception as e:

        st.error(
            f"Unable to load patient history: {e}"
        )


# =====================================================
# 27. HOSPITAL DIRECTORY
# =====================================================

def render_hospital_directory():

    st.title("🏥 Hospital Directory")

    st.write(
        "Explore hospitals in Madurai. "
        "Contact details and availability should be verified directly."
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

            st.subheader(
                hospital["name"]
            )

            st.write(
                f"📍 {hospital['location']}"
            )

            st.write(
                f"Type: {hospital['type']}"
            )

            st.link_button(
                "Visit Hospital Website",
                hospital["url"]
            )

    st.info(
        "This directory is informational. "
        "It does not confirm doctor availability or appointments."
    )


# =====================================================
# 28. MY APPOINTMENTS PAGE
# =====================================================

def render_appointments():

    st.title("📅 My Appointments")

    st.subheader("Request a Hospital Appointment")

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
        "Reason for Appointment",
        placeholder="Briefly describe your concern"
    )

    if st.button(
        "Submit Appointment Request",
        use_container_width=True
    ):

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
                    "Appointment request submitted. "
                    "Status: Pending."
                )

            except Exception as e:

                st.error(
                    f"Unable to submit request: {e}"
                )

    st.divider()

    st.subheader("Appointment History")

    try:

        appointments = get_appointments()

        if appointments:

            for appointment in appointments:

                with st.container(border=True):

                    st.write(
                        f"**Hospital:** {appointment.get('hospital', '')}"
                    )

                    st.write(
                        f"**Doctor / Department:** "
                        f"{appointment.get('doctor', '')}"
                    )

                    st.write(
                        f"**Date:** "
                        f"{appointment.get('appointment_date', '')}"
                    )

                    st.write(
                        f"**Status:** "
                        f"{appointment.get('status', 'Pending')}"
                    )

        else:

            st.info(
                "No appointment requests yet."
            )

    except Exception as e:

        st.error(
            f"Unable to load appointments: {e}"
        )


# =====================================================
# 29. ABOUT PAGE
# =====================================================

def render_about():

    st.title("ℹ️ About KidneyCare AI")

    st.markdown("""
    ### KidneyCare AI

    An AI-based educational prototype developed to
    demonstrate kidney scan image classification and
    kidney-health information support.

    **Project Features**

    - Patient registration and login
    - Patient profile management
    - Kidney image classification
    - AI health assistant with RAG
    - Kidney health education
    - Diet and nutrition information
    - Patient scan history
    - PDF report generation
    - Hospital directory
    - Appointment request management

    **Technology Stack**

    - Python
    - Streamlit
    - TensorFlow / Keras
    - Hugging Face
    - FAISS
    - Sentence Transformers
    - Groq API
    - Supabase
    - ReportLab

    **Institution**

    Sethu Institute of Technology

    Department of Artificial Intelligence and Data Science
    """)

    st.warning(
        "This prototype is not a medical device. "
        "AI predictions must not be used to make "
        "medical decisions without professional evaluation."
    )

# =====================================================
# 35. KIDNEY ANIMATION VIDEO LIBRARY
# =====================================================

def render_education_studio():

    st.title("🎬 Kidney Animation Studio")

    st.write(
        "Watch educational kidney animations and learn "
        "how the kidneys work."
    )

    videos = {
        "Kidney Stones - 3D Medical Animation": {
            "url": "https://www.youtube.com/watch?v=DK9AkAVDoho",
            "description": "Understand how kidney stones form."
        },
        "Kidney Stones - MedlinePlus Animation": {
            "url": "https://medlineplus.gov/ency/videos/mov/200031_eng.mp4",
            "description": "Medical animation showing kidney stone formation."
        }
    }

    selected_video = st.selectbox(
        "Choose an Animation",
        list(videos.keys())
    )

    st.subheader(selected_video)

    st.info(videos[selected_video]["description"])

    st.video(videos[selected_video]["url"])

    st.divider()

    st.subheader("📚 More Kidney Animation Resources")

    st.markdown("""
    **1. NHS – What are Kidney Stones?**

    [Watch NHS Kidney Stone Animation](https://www.nhs.uk/conditions/kidney-stones/)

    **2. TED-Ed – What Causes Kidney Stones?**

    [Watch TED-Ed Animation](https://ed.ted.com/lessons/what-causes-kidney-stones-arash-shadman)

    **3. National Kidney Foundation – Animated Kidney Cancer Series**

    [Watch Animation Library](https://www.kidney.org/kidney-topics/patient-education-library-videos)

    **4. Kidney Function – Khan Academy**

    [Watch Kidney Function Video](https://www.khanacademy.org/science/health-and-medicine/human-anatomy-and-physiology/introduction-to-the-kidneys/v/how-do-our-kidneys-work)
    """)

    st.warning(
        "These are educational videos, not a substitute "
        "for medical consultation."
    )

import smtplib
from email.message import EmailMessage

# =====================================================
# 36. SEND PDF REPORT THROUGH EMAIL
# =====================================================

def send_report_email(receiver_email, pdf_buffer):

    sender_email = st.secrets.get("SENDER_EMAIL")
    sender_password = st.secrets.get("SENDER_APP_PASSWORD")

    if not sender_email or not sender_password:
        raise ValueError(
            "Email settings are missing in Streamlit Secrets."
        )

    message = EmailMessage()

    message["Subject"] = "Your KidneyCare AI Report"
    message["From"] = sender_email
    message["To"] = receiver_email

    message.set_content("""
Hello,

Your KidneyCare AI report is attached.

Please remember that this report contains an
AI model prediction and is not a medical diagnosis.

Consult a qualified medical professional for
interpretation of your scan.

Thank you,
KidneyCare AI
""")

    message.add_attachment(
        pdf_buffer.getvalue(),
        maintype="application",
        subtype="pdf",
        filename="KidneyCare_AI_Report.pdf"
    )

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465
    ) as server:

        server.login(
            sender_email,
            sender_password
        )

        server.send_message(message)


# =====================================================
# 37. UPDATED MEDICAL REPORT PAGE
# =====================================================

def render_medical_reports():

    st.title("📄 Medical Reports")

    st.write(
        "Generate, download and email your KidneyCare AI report."
    )

    receiver_email = st.text_input(
        "Patient Email Address",
        placeholder="patient@gmail.com"
    )

    try:

        pdf_file = generate_medical_report()

        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_file.getvalue(),
            file_name="KidneyCare_AI_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        if st.button(
            "📧 Send Report to Email",
            use_container_width=True
        ):

            if not receiver_email.strip():

                st.warning(
                    "Please enter the patient's email address."
                )

            else:

                try:

                    send_report_email(
                        receiver_email.strip(),
                        pdf_file
                    )

                    st.success(
                        "PDF report successfully sent to "
                        + receiver_email
                    )

                except Exception as e:

                    st.error(
                        f"Email sending failed: {e}"
                    )

    except Exception as e:

        st.error(
            f"Report generation failed: {e}"
        )

    st.info(
        "The report is an educational AI output, "
        "not a confirmed medical diagnosis."
    )

# =====================================================
# APPLICATION NAVIGATION
# =====================================================

PAGES = [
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


PAGE_ICONS = {
    "Dashboard": "🏠",
    "Patient Profile": "👤",
    "Kidney Scan AI": "🧠",
    "AI Health Assistant": "🤖",
    "Education Studio": "🎬",
    "Diet & Nutrition": "🥗",
    "Medical Reports": "📄",
    "Patient History": "📋",
    "Hospital Directory": "🏥",
    "My Appointments": "📅",
    "About": "ℹ️"
}


# =====================================================
# RENDER PAGE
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

    elif page == "Medical Reports":
        render_medical_reports()

    elif page == "Patient History":
        render_patient_history()

    elif page == "Hospital Directory":
        render_hospital_directory()

    elif page == "My Appointments":
        render_appointments()

    elif page == "About":
        render_about()


# =====================================================
# BACK AND NEXT BUTTONS
# =====================================================

def render_navigation():

    current_page = st.session_state.page

    index = PAGES.index(current_page)

    st.divider()

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:

        if index > 0:

            if st.button("⬅️ Back", key="nav_back"):

                st.session_state.page = PAGES[index - 1]

                st.rerun()

    with col2:

        st.progress((index + 1) / len(PAGES))

        st.caption(
            f"Page {index + 1} / {len(PAGES)}"
        )

    with col3:

        if index < len(PAGES) - 1:

            if st.button("Next ➡️", key="nav_next"):

                st.session_state.page = PAGES[index + 1]

                st.rerun()


# =====================================================
# MAIN APPLICATION
# =====================================================

def main():

    if "user_id" not in st.session_state:

        render_auth()

        return

    if "page" not in st.session_state:

        st.session_state.page = "Dashboard"

    with st.sidebar:

        st.markdown("""
        <div style="text-align:center;">
            <h1 style="color:#40DCC5;">🩺</h1>
            <h2>KidneyCare AI</h2>
            <p>Smart Kidney Health Support</p>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=PAGES.index(st.session_state.page),
            format_func=lambda p: PAGE_ICONS[p] + " " + p
        )

        if selected_page != st.session_state.page:

            st.session_state.page = selected_page

            st.rerun()

        st.divider()

        st.write(
            "👤 " + st.session_state.get(
                "patient_name", "Patient"
            )
        )

        if st.button("🚪 Logout"):

            logout_patient()

    render_page(st.session_state.page)

    render_navigation()

    st.divider()

    st.markdown("""
    <div style="text-align:center;padding:15px;">
        <h3 style="color:#40DCC5;">KidneyCare AI</h3>
        Sethu Institute of Technology<br>
        Department of Artificial Intelligence and Data Science<br>
        <small>Educational Prototype – Not a Medical Diagnosis</small>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
