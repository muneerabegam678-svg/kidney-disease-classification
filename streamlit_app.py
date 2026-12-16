
import os
import pickle
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
import faiss

from PIL import Image
from groq import Groq
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="KidneyCare AI",
    page_icon="🩺",
    layout="wide"
)

# ---------------- SETTINGS ----------------

st.title("🩺 KidneyCare AI")
st.caption("AI-powered Kidney Image Analysis and Medical Knowledge Assistant")

REPO_ID = "MuneeraBegam/kidney-disease-classification"
MODEL_FILE = "kidney_model.h5"

RAG_FOLDER = "rag-kidneycare"
INDEX_PATH = os.path.join(RAG_FOLDER, "kidneycare_faiss.index")
CHUNKS_PATH = os.path.join(RAG_FOLDER, "kidneycare_chunks.pkl")

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

# ---------------- LOAD RESOURCES ----------------

@st.cache_resource
def load_kidney_model():
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILE
    )
    return tf.keras.models.load_model(
        model_path,
        compile=False
    )

@st.cache_resource
def load_rag_resources():
    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    if isinstance(chunks, dict):
        chunks = chunks.get("chunks", chunks.get("texts", []))

    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    return index, chunks, encoder

# ---------------- GROQ CLIENT ----------------

def get_groq_client():
    api_key = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    return Groq(api_key=api_key)

# ---------------- RAG RETRIEVAL ----------------

def retrieve_context(question, index, chunks, encoder):
    query_embedding = encoder.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_embedding, 3)

    results = []

    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            results.append(str(chunks[idx]))

    return "\n\n".join(results)

# ---------------- GROQ ANSWER ----------------

def ask_rag(question, index, chunks, encoder):
    context = retrieve_context(
        question, index, chunks, encoder
    )

    client = get_groq_client()

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are KidneyCare AI, an educational "
                    "kidney health assistant. Answer using "
                    "only the supplied document context. "
                    "If the answer is not available in the "
                    "context, clearly say so. Do not diagnose "
                    "or prescribe medicines."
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

# ---------------- SIDEBAR ----------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Kidney Image Analysis",
        "AI Medical Chatbot"
    ]
)

# ---------------- HOME ----------------

if page == "Home":
    st.header("Welcome to KidneyCare AI")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🧠 Kidney Image Classification")
        st.write(
            "Analyse an uploaded kidney image "
            "using the trained classification model."
        )

    with col2:
        st.info("💬 Groq + RAG Medical Chatbot")
        st.write(
            "Ask kidney-related questions using "
            "the uploaded medical knowledge PDF."
        )

    st.warning(
        "Educational prototype only. "
        "Results are not a medical diagnosis."
    )

# ---------------- IMAGE ANALYSIS ----------------

elif page == "Kidney Image Analysis":
    st.header("Kidney Image Analysis")

    uploaded_file = st.file_uploader(
        "Upload Kidney Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Kidney Image",
            width=350
        )

        if st.button("Analyse Image"):
            try:
                with st.spinner("Analysing image..."):
                    model = load_kidney_model()

                    resized = image.resize((224, 224))
                    image_array = np.array(
                        resized, dtype=np.float32
                    ) / 255.0

                    image_array = np.expand_dims(
                        image_array, axis=0
                    )

                    predictions = model.predict(
                        image_array, verbose=0
                    )[0]

                    if len(predictions) != len(CLASS_NAMES):
                        raise ValueError(
                            "Model output does not match "
                            "the four expected classes."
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

                st.success(
                    f"Predicted Class: {predicted_class}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader("Class Scores")

                for name, score in zip(
                    CLASS_NAMES, predictions
                ):
                    st.write(
                        f"{name}: {float(score) * 100:.2f}%"
                    )

                st.warning(
                    "This is an AI model prediction, "
                    "not a confirmed diagnosis. "
                    "Consult a qualified doctor."
                )

            except Exception as e:
                st.error(f"Image analysis error: {e}")

# ---------------- CHATBOT ----------------

elif page == "AI Medical Chatbot":
    st.header("KidneyCare AI Chatbot")
    st.write("Ask questions from the kidney medical knowledge base.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a kidney-related question..."
    )

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching medical knowledge..."):
                    index, chunks, encoder = load_rag_resources()

                    answer = ask_rag(
                        question, index, chunks, encoder
                    )

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:
                st.error(f"Chatbot error: {e}")
