
import streamlit as st

from database import (
    get_supabase,
    register_patient,
    login_patient
)


def render_auth():

    # ---------- INSTITUTE BRANDING ----------

    st.markdown("""
    <style>
    .auth-title {
        text-align: center;
        color: #36D6C0;
        font-size: 38px;
        font-weight: 800;
    }
    .auth-subtitle {
        text-align: center;
        color: #A9C2D8;
        font-size: 16px;
        line-height: 1.8;
    }
    </style>

    <div class="auth-title">🩺 KIDNEYCARE AI</div>
    <div class="auth-subtitle">
        Sethu Institute of Technology<br>
        Department of Artificial Intelligence and Data Science
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ---------- SUPABASE CONNECTION ----------

    try:
        if "supabase_client" not in st.session_state:
            st.session_state.supabase_client = get_supabase()

        client = st.session_state.supabase_client

    except Exception as e:
        st.error(f"Database connection failed: {e}")
        return False

    # ---------- EXISTING LOGIN SESSION ----------

    if st.session_state.get("user_id"):
        return True

    st.markdown("## 👋 Welcome, Patient")
    st.write("Create your patient account or login.")

    tab1, tab2 = st.tabs([
        "📝 Patient Registration",
        "🔐 Patient Login"
    ])

    # ==========================================
    # REGISTRATION
    # ==========================================

    with tab1:

        st.subheader("Create Patient Account")

        name = st.text_input(
            "Patient Full Name",
            key="reg_name"
        )

        email = st.text_input(
            "Email Address",
            key="reg_email"
        )

        password = st.text_input(
            "Create Password",
            type="password",
            key="reg_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="reg_confirm"
        )

        if st.button("Create Account", use_container_width=True):

            if not name.strip() or not email.strip():
                st.error("Please enter your name and email.")

            elif len(password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif password != confirm_password:
                st.error("Passwords do not match.")

            else:
                try:
                    result = register_patient(
                        email.strip(),
                        password,
                        name.strip()
                    )

                    if result.user is None:
                        st.error("Registration failed. Please try again.")

                    elif result.session is not None:

                        st.session_state.user_id = str(
                            result.user.id
                        )

                        st.session_state.patient_name = name.strip()

                        st.success("Account created successfully!")
                        st.rerun()

                    else:
                        st.success(
                            "Registration submitted successfully. "
                            "Please confirm your email and then login."
                        )

                except Exception as e:
                    st.error(f"Registration failed: {e}")

    # ==========================================
    # LOGIN
    # ==========================================

    with tab2:

        st.subheader("Patient Login")

        login_email = st.text_input(
            "Registered Email",
            key="login_email"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", use_container_width=True):

            if not login_email.strip() or not login_password:
                st.error("Enter your email and password.")

            else:
                try:
                    result = login_patient(
                        login_email.strip(),
                        login_password
                    )

                    if result.user is None:
                        st.error("Login failed. Please check your details.")

                    else:
                        st.session_state.user_id = str(
                            result.user.id
                        )

                        metadata = result.user.user_metadata or {}

                        st.session_state.patient_name = (
                            metadata.get("full_name", "Patient")
                        )

                        st.success("Login successful!")
                        st.rerun()

                except Exception as e:
                    st.error(f"Login failed: {e}")

    st.info(
        "Your account is for accessing your own patient records. "
        "Keep your password private."
    )

    return False


# ==========================================
# LOGOUT
# ==========================================

def logout_ui():

    if "supabase_client" in st.session_state:
        try:
            st.session_state.supabase_client.auth.sign_out()
        except Exception:
            pass

    for key in [
        "user_id",
        "patient_name",
        "supabase_client"
    ]:
        st.session_state.pop(key, None)

    st.rerun()
