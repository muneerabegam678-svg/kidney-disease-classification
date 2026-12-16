
import streamlit as st
import uuid
from supabase import create_client


# ==========================================
# SUPABASE CONNECTION
# ==========================================

def get_supabase():

    try:
        # Reuse the same client during this user's session
        if "supabase_client" not in st.session_state:

            url = st.secrets["SUPABASE_URL"]
            key = st.secrets["SUPABASE_KEY"]

            st.session_state.supabase_client = create_client(
                url,
                key
            )

        return st.session_state.supabase_client

    except Exception as e:
        raise RuntimeError(
            f"Supabase connection failed: {e}"
        )


# ==========================================
# PATIENT REGISTRATION
# ==========================================

def register_patient(email, password, full_name):

    client = get_supabase()

    response = client.auth.sign_up({
        "email": email,
        "password": password,
        "options": {
            "data": {
                "full_name": full_name
            }
        }
    })

    return response


# ==========================================
# PATIENT LOGIN
# ==========================================

def login_patient(email, password):

    client = get_supabase()

    response = client.auth.sign_in_with_password({
        "email": email,
        "password": password
    })

    # Confirm that an authenticated session exists
    if response.session:
        client.auth.set_session(
            response.session.access_token,
            response.session.refresh_token
        )

        st.session_state["patient_user_id"] = (
            response.user.id
        )

        st.session_state["patient_email"] = (
            response.user.email
        )

    return response


# ==========================================
# LOGOUT
# ==========================================

def logout_patient(client=None):

    if client is None:
        client = get_supabase()

    try:
        client.auth.sign_out()
    finally:
        st.session_state.pop("patient_user_id", None)
        st.session_state.pop("patient_email", None)
        st.session_state.pop("supabase_client", None)


# ==========================================
# GET LOGGED-IN USER
# ==========================================

def get_current_user(client=None):

    if client is None:
        client = get_supabase()

    response = client.auth.get_user()

    return response.user


# ==========================================
# SAVE PATIENT PROFILE
# ==========================================

def save_patient_profile(client, user_id, data):

    patient_data = {
        "user_id": user_id,
        "patient_id": data.get(
            "patient_id",
            "KCAI-" + uuid.uuid4().hex[:8].upper()
        ),
        "full_name": data["full_name"],
        "date_of_birth": data.get("date_of_birth"),
        "gender": data.get("gender"),
        "blood_group": data.get("blood_group"),
        "email": data.get("email"),
        "phone": data.get("phone"),
        "city": data.get("city"),
        "emergency_contact": data.get(
            "emergency_contact"
        ),
        "profile_photo_path": data.get(
            "profile_photo_path"
        ),
        "medical_history": data.get(
            "medical_history", {}
        )
    }

    response = (
        client.table("patients")
        .upsert(
            patient_data,
            on_conflict="user_id"
        )
        .execute()
    )

    return response.data


# ==========================================
# GET PATIENT PROFILE
# ==========================================

def get_patient_profile(client, user_id):

    response = (
        client.table("patients")
        .select("*")
        .eq("user_id", user_id)
        .maybe_single()
        .execute()
    )

    return response.data


# ==========================================
# SAVE KIDNEY SCAN RESULT
# ==========================================

def save_scan_record(
    client,
    user_id,
    filename,
    prediction,
    confidence,
    class_scores
):

    scan_data = {
        "user_id": user_id,
        "filename": filename,
        "prediction": prediction,
        "confidence": float(confidence),
        "class_scores": class_scores
    }

    response = (
        client.table("scan_records")
        .insert(scan_data)
        .execute()
    )

    return response.data


# ==========================================
# GET PATIENT SCAN HISTORY
# ==========================================

def get_scan_history(client, user_id):

    response = (
        client.table("scan_records")
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return response.data


# ==========================================
# SAVE APPOINTMENT REQUEST
# ==========================================

def save_appointment(client, user_id, data):

    appointment_data = {
        "user_id": user_id,
        "hospital_name": data["hospital_name"],
        "doctor_name": data.get("doctor_name"),
        "requested_date": data.get("requested_date"),
        "requested_time": data.get("requested_time"),
        "status": "Pending"
    }

    response = (
        client.table("appointment_requests")
        .insert(appointment_data)
        .execute()
    )

    return response.data


# ==========================================
# GET PATIENT APPOINTMENTS
# ==========================================

def get_appointments(client, user_id):

    response = (
        client.table("appointment_requests")
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return response.data
