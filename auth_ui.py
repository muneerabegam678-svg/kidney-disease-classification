
import streamlit as st
from database import (
    get_supabase,
    register_patient,
    login_patient,
)


def render_auth():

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
    }
    </style>
    <div class="auth-title">🩺 KIDNEYCARE AI</div>
    <div class="auth-subtitle">
        Sethu Institute of Technology<br>
        Department of Artificial Intelligence and Data Science
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    if "supabase_client" not in st.session_state:
        st.session_state.supabase_client = get_supabase()

    client = st.session_state.supabase_client

    if "user_id" in st.session_state:
        return True

    st.markdown("## 👋 Welcome, Patient")
    st.write("Register or login to continue.")

    tab1, tab2 = st.tabs([
        "📝 Patient Registration",
        "🔐 Patient Login"
    ])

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

        if st.button(
            "Create Account",
            use_container_width=True
        ):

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

                    if result.session:
                        st.session_state.supabase_client = client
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
                            "then use Patient Login."
                        )

                except Exception as e:
                    st.error(f"Registration failed: {e}")

    with tab2:

        st.subheader("Patient Login")

        email = st.text_input(
            "Registered Email",
            key="login_email"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button(
            "Login",
            use_container_width=True
        ):

            try:
                result = login_patient(
                    email.strip(),
                    password
                )

                if result.user:
                    st.session_state.supabase_client = client
                    st.session_state.user_id = str(
                        result.user.id
                    )
                    st.session_state.patient_name = (
                        result.user.user_metadata.get(
                            "full_name", "Patient"
                        )
                    )

                    st.success("Login successful!")
                    st.rerun()

            except Exception as e:
                st.error(f"Login failed: {e}")

    st.info(
        "Your account is for accessing your own patient records. "
        "Do not use another person's account."
    )

    return False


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
