import streamlit as st

def login():

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:

        # -----------------------------
        # CSS ALIGNEMENT PARFAIT
        # -----------------------------
        st.markdown("""
        <style>
        .center-container {
            max-width: 420px;
            margin: auto;
            padding-top: 120px;
            text-align: center;
        }

        .logo {
            font-size: 60px;
            margin-bottom: 10px;
        }

        .title {
            font-size: 28px;
            font-weight: bold;
            margin-bottom: 30px;
        }
        </style>
        """, unsafe_allow_html=True)

        # -----------------------------
        # CONTENEUR GLOBAL
        # -----------------------------
        st.markdown("<div class='center-container'>", unsafe_allow_html=True)

        # LOGO
        st.markdown("<div class='logo'>🫀</div>", unsafe_allow_html=True)

        # TITRE
        st.markdown("<div class='title'>Connexion médecin</div>", unsafe_allow_html=True)

        # -----------------------------
        # INPUTS
        # -----------------------------
        username = st.text_input("👤 Utilisateur")
        password = st.text_input("🔒 Mot de passe", type="password")

        col1, col2 = st.columns(2)

        with col1:
            login_btn = st.button("Login")

        with col2:
            demo_btn = st.button("🔓 Demo")

        # -----------------------------
        # LOGIC
        # -----------------------------
        if login_btn:
            if username == "admin" and password == "1234":
                st.session_state.logged_in = True
                st.success("✅ Connexion réussie")
                st.rerun()
            else:
                st.error("❌ Identifiants incorrects")

        if demo_btn:
            st.session_state.logged_in = True
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        st.stop()