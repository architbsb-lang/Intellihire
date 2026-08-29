import streamlit as st


st.set_page_config(
    page_title="IntelliHire",
    page_icon="💼",
    layout="wide"
)


# ---------- HEADER ----------

st.title("💼 IntelliHire")
st.subheader("AI-Powered Recruitment Decision-Support Platform")

st.write(
    "IntelliHire helps recruiters analyze candidates intelligently "
    "and helps candidates discover suitable opportunities."
)

st.divider()


# ---------- ROLE SELECTION ----------

# ---------------- ROLE SELECTION ----------------

st.subheader("Choose your role")

col1, col2 = st.columns(2)

# ================= RECRUITER =================

with col1:

    st.markdown(
        """
        <h2 style="margin-bottom: 15px;">
            👨‍💼 Recruiter
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="
            height: 58px;
            line-height: 1.5;
            font-size: 16px;
        ">
            Create jobs, review applicants, analyze resumes and videos,
            and view AI-powered candidate insights.
        </div>
        """,
        unsafe_allow_html=True
    )

    recruiter_clicked = st.button(
        "Continue as Recruiter",
        use_container_width=True
    )


# ================= CANDIDATE =================

with col2:

    st.markdown(
        """
        <h2 style="margin-bottom: 15px;">
            👨‍🎓 Candidate
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="
            height: 58px;
            line-height: 1.5;
            font-size: 16px;
        ">
            Explore job opportunities, submit applications,
            and upload your resume and video introduction.
        </div>
        """,
        unsafe_allow_html=True
    )

    candidate_clicked = st.button(
        "Continue as Candidate",
        use_container_width=True
    )


# ---------------- ROLE LOGIC ----------------

if recruiter_clicked:
    st.session_state["role"] = "recruiter"

if candidate_clicked:
    st.session_state["role"] = "candidate"


# ---------------- SELECTED ROLE ----------------

if "role" in st.session_state:

    st.divider()

    if st.session_state["role"] == "recruiter":
        st.success("Recruiter selected.")

    elif st.session_state["role"] == "candidate":
        st.success("Candidate selected.")