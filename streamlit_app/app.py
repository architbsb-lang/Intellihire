from pathlib import Path
from html import escape
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from streamlit_app.api_client import APIRequestFailure, api_request, build_recruiter_assistant_payload


st.set_page_config(page_title="IntelliHire", page_icon="💼", layout="wide")


def _landing_styles():
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(ellipse at 78% 4%, rgba(88, 74, 196, .20), transparent 34%),
                        radial-gradient(ellipse at 12% 20%, rgba(36, 112, 198, .15), transparent 33%), #080d18;
            color: #edf2ff;
        }
        [data-testid="stHeader"] { background: rgba(8, 13, 24, .82); }
        #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
        .block-container { max-width: 1240px; padding-top: 1.35rem; padding-bottom: 2.5rem; }
        .ih-brand { color: #f4f7ff; font-size: 1.12rem; font-weight: 750; letter-spacing: -.03em; }
        .ih-brand-mark { display: inline-grid; place-items: center; width: 2rem; height: 2rem; margin-right: .55rem;
            border: 1px solid rgba(146, 164, 255, .45); border-radius: .7rem;
            background: linear-gradient(145deg, rgba(76, 139, 255, .35), rgba(137, 94, 245, .3)); color: #dce6ff; }
        .ih-nav { display: flex; flex-wrap: wrap; align-items: center; gap: .25rem; }
        .ih-nav a { color: #aeb9d0; text-decoration: none; margin: 0 .45rem; font-size: .9rem; white-space: nowrap; }
        .ih-nav a:hover { color: white; }
        .ih-eyebrow { color: #a9b8ff; font-size: .78rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
        .ih-hero-title { max-width: 760px; margin: 1rem 0 1.25rem; color: #f5f7ff; font-size: clamp(2.65rem, 6vw, 4.65rem);
            line-height: 1.04; font-weight: 780; letter-spacing: -.055em; }
        .ih-gradient-text { background: linear-gradient(100deg, #a8c8ff, #c5adff 72%); -webkit-background-clip: text; background-clip: text; color: transparent; }
        .ih-lede { max-width: 670px; margin-bottom: 1.6rem; color: #aeb9cc; font-size: 1.13rem; line-height: 1.75; }
        .ih-section-title { color: #f2f5ff; font-size: clamp(1.8rem, 4vw, 2.5rem); font-weight: 740; letter-spacing: -.04em; }
        .ih-section-copy { max-width: 680px; color: #aab5c9; line-height: 1.7; }
        .ih-card { height: 100%; min-height: 150px; padding: 1.25rem 1.3rem; border: 1px solid rgba(151, 168, 205, .16);
            border-radius: 1rem; background: linear-gradient(145deg, rgba(20, 29, 48, .88), rgba(13, 20, 35, .82));
            box-shadow: 0 18px 45px rgba(0, 0, 0, .12); }
        .ih-card h3 { color: #edf2ff; margin: .45rem 0 .55rem; font-size: 1.05rem; }
        .ih-card p { color: #aab5c9; margin: 0; font-size: .92rem; line-height: 1.6; }
        .ih-icon { font-size: 1.35rem; }
        .ih-step { color: #91aaff; font-weight: 750; font-size: .78rem; letter-spacing: .1em; }
        .ih-trust { padding: 1.8rem; border: 1px solid rgba(151, 168, 205, .18); border-radius: 1.2rem;
            background: linear-gradient(120deg, rgba(32, 58, 99, .53), rgba(58, 42, 99, .42)); }
        .ih-footer { color: #98a5bb; border-top: 1px solid rgba(151, 168, 205, .16); padding-top: 1.4rem; font-size: .88rem; }
        div[data-testid="stButton"] button { border-radius: .72rem; min-height: 2.65rem; font-weight: 650; }
        .st-key-landing_login button { color: #f0f4ff !important; border: 1px solid rgba(180, 194, 225, .42) !important;
            background: rgba(18, 27, 45, .86) !important; }
        .st-key-landing_login button:hover { border-color: #a8baff !important; color: #fff !important; }
        .st-key-landing_get_started button, .st-key-hero_get_started button { color: #fff !important;
            border: 1px solid #ff7a68 !important; background: linear-gradient(135deg, #f36b5c, #e95855) !important;
            box-shadow: 0 8px 24px rgba(236, 93, 82, .22); }
        .st-key-landing_get_started button:hover, .st-key-hero_get_started button:hover {
            border-color: #ff9b87 !important; background: linear-gradient(135deg, #ff7a68, #ef625d) !important; }
        .ih-preview-card { padding: .9rem; margin: .35rem 0; border: 1px solid rgba(151, 168, 205, .16);
            border-radius: .85rem; background: rgba(8, 14, 26, .6); }
        .ih-preview-name { color: #eff3ff; font-weight: 700; }
        .ih-preview-label { color: #97a7c2; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }
        .ih-preview-badge { display: inline-block; padding: .2rem .5rem; border-radius: 999px; color: #c8d3ff;
            border: 1px solid rgba(148, 162, 230, .28); background: rgba(85, 93, 165, .18); font-size: .72rem; }
        @media (max-width: 700px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .ih-nav a { margin: 0 .3rem; font-size: .78rem; }
            .ih-hero-title { font-size: 2.65rem; }
            .ih-card { min-height: 0; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _set_auth_view(mode: str):
    st.session_state["public_view"] = "auth"
    st.session_state["auth_mode"] = mode
    st.rerun()


def landing_page():
    _landing_styles()
    nav_brand, nav_links, nav_login, nav_start = st.columns([1.4, 3.5, 1.1, 1.35], vertical_alignment="center")
    with nav_brand:
        st.markdown('<div class="ih-brand"><span class="ih-brand-mark">✦</span>IntelliHire</div>', unsafe_allow_html=True)
    with nav_links:
        st.markdown(
            '<div class="ih-nav"><a href="#home">Home</a><a href="#features">Features</a>'
            '<a href="#how-it-works">How It Works</a><a href="#about">About</a></div>',
            unsafe_allow_html=True,
        )
    with nav_login:
        if st.button("Log in", key="landing_login", use_container_width=True):
            _set_auth_view("Log in")
    with nav_start:
        if st.button("Get started", key="landing_get_started", type="primary", use_container_width=True):
            _set_auth_view("Register")

    st.markdown('<div id="home"></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    hero, preview = st.columns([1.12, .88], gap="large", vertical_alignment="center")
    with hero:
        st.markdown('<div class="ih-eyebrow">Explainable AI for recruitment</div>', unsafe_allow_html=True)
        st.markdown('<h1 class="ih-hero-title">Smarter Hiring.<br><span class="ih-gradient-text">Backed by Explainable AI.</span></h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="ih-lede">Transform recruitment with intelligent resume analysis, semantic job matching, '
            'evidence-based video assessment and transparent candidate rankings.</p>',
            unsafe_allow_html=True,
        )
        action, explore = st.columns([1, 1.15])
        with action:
            if st.button("Get started", key="hero_get_started", type="primary", use_container_width=True):
                _set_auth_view("Register")
        with explore:
            st.markdown('<a href="#features" target="_self" style="display:block;text-align:center;padding:.67rem 1rem;'
                        'border:1px solid rgba(160,177,213,.28);border-radius:.72rem;color:#dce5fa;text-decoration:none;'
                        'font-weight:650">Explore features ↓</a>', unsafe_allow_html=True)
        st.caption("Built to support human judgment with traceable, job-relevant evidence.")
    with preview:
        with st.container(border=True):
            st.caption("PRODUCT PREVIEW · FICTIONAL / ILLUSTRATIVE DATA")
            st.markdown("### Recruiter evaluation")
            st.caption("Example layout only · these candidate cards and scores are fictional.")
            st.divider()
            candidate_columns = st.columns(2, gap="small")
            preview_candidates = (
                ("Candidate A", "Illustrative", "86%", "82%", "74%", "Complete"),
                ("Candidate B", "Illustrative", "78%", "76%", "—", "Partial · video unavailable"),
            )
            for column, (name, label, resume_score, semantic_score, video_score, status) in zip(candidate_columns, preview_candidates):
                with column:
                    st.markdown(
                        f'<div class="ih-preview-card"><div class="ih-preview-label">{label}</div>'
                        f'<div class="ih-preview-name">{name}</div></div>',
                        unsafe_allow_html=True,
                    )
                    score_a, score_b = st.columns(2)
                    score_a.metric("Resume score", resume_score)
                    score_b.metric("Semantic match", semantic_score)
                    st.metric("Video evidence", video_score)
                    st.markdown(f'<span class="ih-preview-badge">Evaluation: {status}</span>', unsafe_allow_html=True)
            st.divider()
            st.caption("Fictional values are shown only to preview the interface. Real evaluations depend on current source evidence.")

    st.markdown('<div id="features"></div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown('<div class="ih-eyebrow">A clearer view of every application</div><div class="ih-section-title">Tools for thoughtful hiring</div>'
                '<p class="ih-section-copy">Bring structured evidence, job requirements and recruiter workflows together in one place.</p>',
                unsafe_allow_html=True)
    feature_cards = [
        ("🧠", "AI Resume Intelligence", "Extract structured skills, experience, education and projects from candidate resumes."),
        ("🔗", "Semantic Job Matching", "Compare resume evidence with job requirements and inspect the supporting matches."),
        ("🎙️", "Video Evidence Analysis", "Review job-relevant transcript evidence with source excerpts and timestamps."),
        ("◎", "Unified Candidate Scoring", "Review the two-component evaluation, availability and supporting evidence."),
        ("✦", "Recruiter AI Assistant", "Ask grounded questions about applicants and review the evidence behind responses."),
        ("✎", "Candidate Interview Preparation", "Help candidates prepare with role-specific practice questions and answer guidance."),
    ]
    for offset in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, (icon, title, copy) in zip(cols, feature_cards[offset:offset + 3]):
            with col:
                st.markdown(f'<div class="ih-card"><div class="ih-icon">{icon}</div><h3>{title}</h3><p>{copy}</p></div>', unsafe_allow_html=True)

    st.markdown('<div id="how-it-works"></div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown('<div class="ih-eyebrow">A practical workflow</div><div class="ih-section-title">From opening to informed review</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Job creation", "Recruiters define and publish role requirements."),
        ("02", "Candidate application", "Candidates apply and share professional materials."),
        ("03", "Resume analysis", "Resume information is structured into relevant evidence."),
        ("04", "Video evidence", "When provided, transcript evidence is analyzed with timestamps."),
        ("05", "Candidate ranking", "Current evaluations support recruiter comparison."),
        ("06", "Interview preparation", "Candidates practice with role-specific questions."),
    ]
    for offset in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, (number, title, copy) in zip(cols, steps[offset:offset + 3]):
            with col:
                st.markdown(f'<div class="ih-card"><div class="ih-step">STEP {number}</div><h3>{title}</h3><p>{copy}</p></div>', unsafe_allow_html=True)

    st.markdown('<div id="about"></div>', unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)
    with st.container():
        st.markdown('<div class="ih-trust"><div class="ih-eyebrow">Trust and transparency</div>'
                    '<div class="ih-section-title">Decision support, with people in control.</div>'
                    '<p class="ih-section-copy">IntelliHire supports human recruitment decisions and does not autonomously make hiring decisions. '
                    'Evaluations focus on job-relevant professional evidence; recruiters must review context, verify claims and make all final decisions.</p></div>',
                    unsafe_allow_html=True)
        trust_cols = st.columns(4, gap="medium")
        for col, title, copy in zip(
            trust_cols,
            ("Evidence-based scoring", "Transparent evaluation", "Human-controlled decisions", "Privacy-conscious assessment"),
            ("Scores connect to job-relevant sources.", "Unavailable and stale inputs are identified.", "Recruiters remain responsible for every decision.", "Assessment avoids personality and sensitive-trait judgments."),
        ):
            with col:
                st.markdown(f'<div class="ih-card"><h3>{title}</h3><p>{copy}</p></div>', unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="ih-footer"><span class="ih-brand"><span class="ih-brand-mark">✦</span>IntelliHire</span>'
        '<p>Explainable AI for recruitment decision support.</p>'
        '<div class="ih-nav"><a href="#home">Home</a><a href="#features">Features</a>'
        '<a href="#how-it-works">How It Works</a><a href="#about">About</a></div></div>',
        unsafe_allow_html=True,
    )


def _dashboard_styles():
    """Shared dark SaaS styling for authenticated workspaces only."""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(ellipse at 88% 0%, rgba(91, 77, 190, .16), transparent 30%),
                        radial-gradient(ellipse at 4% 30%, rgba(40, 105, 180, .12), transparent 32%), #080d18;
            color: #edf2ff;
        }
        [data-testid="stHeader"] { background: rgba(8, 13, 24, .78); }
        .block-container { max-width: 1420px; padding-top: 1.5rem; padding-bottom: 3rem; }
        [data-testid="stSidebar"] > div { background: linear-gradient(180deg, #0d1423, #090e19); border-right: 1px solid rgba(151,168,205,.12); }
        [data-testid="stSidebar"] [data-testid="stButton"] button { background: rgba(22,31,51,.9); border: 1px solid rgba(151,168,205,.22); }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color: rgba(151,168,205,.16) !important; border-radius: 1rem !important;
            background: linear-gradient(145deg, rgba(18,27,45,.84), rgba(11,17,30,.88)); box-shadow: 0 14px 38px rgba(0,0,0,.12); }
        [data-testid="stMetric"] { padding: .8rem .9rem; border: 1px solid rgba(151,168,205,.15); border-radius: .85rem;
            background: linear-gradient(145deg, rgba(22,32,52,.92), rgba(13,20,34,.94)); min-height: 106px; }
        [data-testid="stMetricLabel"] { color: #aab7cf !important; }
        [data-testid="stMetricValue"] { color: #f3f6ff !important; }
        [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, #5965dd, #9572f2); }
        [data-testid="stExpander"] { border: 1px solid rgba(151,168,205,.16); border-radius: .9rem; background: rgba(15,23,39,.72); }
        [data-testid="stChatMessage"] { border: 1px solid rgba(151,168,205,.12); border-radius: .9rem; background: rgba(18,27,45,.65); }
        div[data-testid="stButton"] button { border-radius: .72rem; min-height: 2.55rem; font-weight: 650; }
        div[data-testid="stButton"] button[kind="primary"] { color: #fff; border: 1px solid #ff7a68;
            background: linear-gradient(135deg, #f36b5c, #e95855); box-shadow: 0 7px 20px rgba(236,93,82,.17); }
        div[data-testid="stButton"] button[kind="secondary"] { border: 1px solid rgba(160,177,213,.28); background: rgba(18,27,45,.82); }
        [data-testid="stDataFrame"] { border: 1px solid rgba(151,168,205,.16); border-radius: .85rem; overflow: hidden; }
        .ih-dashboard-subtitle { color: #aab7cf; margin-top: -.45rem; margin-bottom: 1.1rem; }
        .ih-dashboard-eyebrow { color: #aab8ff; font-size: .76rem; font-weight: 720; letter-spacing: .13em; text-transform: uppercase; }
        .ih-status-pill { display: inline-block; padding: .25rem .65rem; border-radius: 999px; border: 1px solid rgba(145,164,210,.24);
            background: rgba(74,89,145,.18); color: #dbe4ff; font-size: .78rem; font-weight: 650; }
        @media (max-width: 700px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            [data-testid="stMetric"] { min-height: 90px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _dashboard_welcome(name: str, role_label: str, subtitle: str):
    st.markdown(f'<div class="ih-dashboard-eyebrow">{escape(role_label)}</div>', unsafe_allow_html=True)
    st.title(f"Welcome back, {name or 'there'}")
    st.markdown(f'<div class="ih-dashboard-subtitle">{escape(subtitle)}</div>', unsafe_allow_html=True)


def _dashboard_metrics(items: list[tuple[str, object, str]]):
    columns = st.columns(len(items), gap="medium")
    for column, (label, value, hint) in zip(columns, items):
        with column:
            st.metric(label, value)
            st.caption(hint)


def _status_pill(value: str):
    label = str(value or "unknown").replace("_", " ").title()
    st.markdown(f'<span class="ih-status-pill">{escape(label)}</span>', unsafe_allow_html=True)

def clear_auth_state():
    st.session_state.clear()


def handle_api_failure(response, operation: str):
    if isinstance(response, APIRequestFailure):
        if response.category == "timeout" and response.write_may_have_succeeded:
            st.warning(
                f"{operation} timed out. The operation may have succeeded; check the latest state before trying again."
            )
        elif response.category == "timeout":
            st.error(f"{operation} timed out. Please try again.")
        elif response.category == "connection":
            st.error("Could not connect to IntelliHire API. Check that the backend is running.")
        else:
            st.error("A network error prevented the request from completing. Please try again.")
        return
    if response is None:
        st.error("Could not connect to IntelliHire API. Check that the backend is running.")
        return
    try:
        payload = response.json()
        detail = payload.get("detail", operation) if isinstance(payload, dict) else operation
    except (ValueError, TypeError, AttributeError):
        detail = operation
    if not isinstance(detail, str):
        detail = operation
    detail = detail.strip()[:500] or operation
    if response.status_code == 404 and detail.casefold() == "not found":
        st.error(
            f"{operation} (HTTP 404): FastAPI did not recognize this endpoint. "
            "Restart the IntelliHire backend so it loads the current API routes."
        )
    else:
        st.error(f"{detail} (HTTP {response.status_code})")


def _handle_recruiter_assistant_failure(response):
    """Present provider retry conditions separately from permanent API errors."""
    if isinstance(response, APIRequestFailure):
        handle_api_failure(response, "Recruiter assistant request")
        return
    if response is None:
        st.error("Could not connect to IntelliHire API. Check that the backend is running.")
        return
    status_code = getattr(response, "status_code", None)
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
            detail = payload["detail"].casefold()
    except (ValueError, TypeError, AttributeError):
        pass
    if status_code == 413:
        st.warning("This assistant request is too large. Select fewer applicants or ask a narrower question.")
    elif status_code == 429:
        st.warning("The AI provider is temporarily rate limited. Please retry shortly.")
    elif status_code in {503, 504}:
        if status_code == 503 and any(term in detail for term in ("not configured", "configuration", "invalid")):
            st.error("The recruiter assistant provider needs configuration by the IntelliHire administrator.")
        else:
            st.warning("The AI provider is temporarily unavailable or timed out. Please retry shortly.")
    elif status_code == 502:
        st.error("The assistant could not process this answer. Check provider configuration or try again later.")
    else:
        handle_api_failure(response, "Could not answer this recruiter question.")


def submit_login(email: str, password: str):
    response = api_request("POST", "/auth/login", json={"email": email, "password": password})
    if response is None or response.status_code != 200:
        handle_api_failure(response, "Login failed.")
        return
    body = response.json()
    st.session_state["access_token"] = body["access_token"]
    st.session_state["current_user"] = body["user"]
    st.session_state["_clear_auth_form_inputs"] = True
    st.rerun()


def login_screen():
    _landing_styles()
    pending_mode = st.session_state.pop("_auth_mode_after_register", None)
    if pending_mode:
        st.session_state["auth_mode"] = pending_mode
    top, back = st.columns([4, 1])
    with top:
        st.markdown('<div class="ih-brand"><span class="ih-brand-mark">✦</span>IntelliHire</div>', unsafe_allow_html=True)
    with back:
        if st.button("← Home", key="auth_home", use_container_width=True):
            st.session_state["public_view"] = "landing"
            st.rerun()
    st.markdown("## Welcome to IntelliHire")
    st.write("Sign in, create an account, or set up an existing account to continue.")
    notice = st.session_state.pop("auth_notice", None)
    if notice:
        st.success(notice)

    if st.session_state.get("auth_mode") not in {"Log in", "Register", "Set up existing account"}:
        st.session_state["auth_mode"] = "Log in"
    auth_mode = st.radio(
        "Account access",
        ["Log in", "Register", "Set up existing account"],
        horizontal=True,
        key="auth_mode",
        label_visibility="collapsed",
    )

    if auth_mode == "Log in":
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", use_container_width=True)
        if submitted:
            submit_login(email, password)

    elif auth_mode == "Register":
        with st.form("register_form"):
            name = st.text_input("Full name", key="register_name")
            email = st.text_input("Email", key="register_email")
            role = st.selectbox("Account type", ["candidate", "recruiter"])
            password = st.text_input(
                "Password (at least 12 characters)",
                type="password",
                key="register_password",
            )
            confirm = st.text_input("Confirm password", type="password", key="register_password_confirm")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("The passwords do not match.")
            else:
                response = api_request(
                    "POST",
                    "/auth/register",
                    json={"name": name, "email": email, "role": role, "password": password},
                )
                if response is None or response.status_code != 201:
                    handle_api_failure(response, "Registration failed.")
                else:
                    st.session_state["auth_notice"] = "Account created. Please log in."
                    st.session_state["_auth_mode_after_register"] = "Log in"
                    st.session_state["_clear_auth_form_inputs"] = True
                    st.rerun()

    else:
        st.caption(
            "Existing accounts have no default password. Ask an administrator to issue a one-time setup token."
        )
        with st.form("legacy_password_setup_form"):
            email = st.text_input("Existing account email", key="setup_email")
            setup_token = st.text_input("One-time setup token", type="password", key="setup_token")
            password = st.text_input(
                "New password (at least 12 characters)", type="password", key="setup_password"
            )
            confirm = st.text_input(
                "Confirm new password", type="password", key="setup_password_confirm"
            )
            submitted = st.form_submit_button("Set password", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("The passwords do not match.")
            else:
                response = api_request(
                    "POST",
                    "/auth/setup-password",
                    json={"email": email, "setup_token": setup_token, "new_password": password},
                )
                if response is None or response.status_code != 204:
                    handle_api_failure(response, "Password setup failed.")
                else:
                    st.session_state["auth_notice"] = "Password set. You can now log in."
                    st.session_state["_clear_auth_form_inputs"] = True
                    st.rerun()


def fetch_current_user():
    token = st.session_state.get("access_token")
    response = api_request("GET", "/users/me", token=token)
    if response is None:
        st.error("Could not connect to IntelliHire API.")
        return None
    if response.status_code == 401:
        clear_auth_state()
        st.warning("Your session expired. Please log in again.")
        st.rerun()
    if response.status_code != 200:
        handle_api_failure(response, "Could not load your account.")
        return None
    user = response.json()
    st.session_state["current_user"] = user
    return user


def dashboard_sidebar(user: dict):
    _dashboard_styles()
    st.sidebar.title("IntelliHire")
    st.sidebar.markdown("### Workspace")
    st.sidebar.write(f"**{user.get('name') or 'Account'}**")
    st.sidebar.caption(f"{str(user.get('role', 'user')).title()} account")
    st.sidebar.divider()
    st.sidebar.caption("Your workspace data is scoped to your authenticated account.")
    if st.sidebar.button("Log out", use_container_width=True):
        token = st.session_state.get("access_token")
        api_request("POST", "/auth/logout", token=token)
        clear_auth_state()
        st.rerun()


def _analysis_status(response) -> tuple[str, str | None]:
    """Convert a version-aware analysis response into a short dashboard status."""
    if isinstance(response, APIRequestFailure):
        detail = {
            "timeout": "The request timed out; refresh this status before retrying an action.",
            "connection": "Could not connect to IntelliHire API.",
        }.get(response.category, "A network error prevented loading this status.")
        return "Analysis not available", detail
    if response is None:
        return "Analysis not available", "Could not connect to IntelliHire API."
    if response.status_code == 404:
        return "Analysis not available", None
    if response.status_code != 200:
        try:
            detail = response.json().get("detail")
        except (ValueError, TypeError, AttributeError):
            detail = None
        return "Analysis not available", detail if isinstance(detail, str) else f"API returned HTTP {response.status_code}."
    try:
        data = response.json()
    except (ValueError, TypeError, AttributeError):
        return "Analysis not available", "The analysis status response was invalid."
    if not isinstance(data, dict) or "is_stale" not in data:
        return "Analysis not available", "The API did not return analysis freshness information."
    return ("Analysis outdated" if data["is_stale"] else "Analysis current"), None


def _video_transcript_status(response) -> str:
    if isinstance(response, APIRequestFailure):
        return "Status unavailable — request timed out" if response.category == "timeout" else "Status unavailable — API connection failed"
    if response is None or response.status_code not in {200, 404}:
        return "Status unavailable"
    if response.status_code == 404:
        return "Not available — no video uploaded"
    try:
        data = response.json()
    except (ValueError, TypeError, AttributeError):
        return "Status unavailable"
    transcription = data.get("transcription_status", "pending")
    if transcription == "completed" and data.get("status") == "completed":
        return "Transcript available"
    if transcription == "failed" or data.get("status") == "failed":
        return "Transcription failed"
    return f"Processing — {str(transcription).replace('_', ' ')}"


def _display_analysis_status(label: str, status: str, detail: str | None = None):
    st.write(f"**{label}:** {status}")
    if detail and status == "Analysis not available":
        st.caption(detail[:300])


def _render_recruiter_assistant_answer(result: dict):
    if result.get("answer_status") == "insufficient_evidence":
        st.info(result.get("answer") or "There is not enough current evidence to answer.")
    elif result.get("answer_status") == "declined":
        st.warning(result.get("answer") or "This request is outside job-relevant criteria.")
    else:
        st.write(result.get("answer") or "No grounded answer was returned.")

    kind_labels = {
        "fact": "Retrieved fact",
        "calculated_score": "Saved calculated score",
        "interpretation": "AI-generated interpretation",
    }
    for claim in result.get("claims") or []:
        application_ref = claim.get("application_id")
        attribution = f" · Application #{application_ref}" if application_ref is not None else ""
        st.caption(
            f"{kind_labels.get(claim.get('kind'), 'Interpretation')} · "
            f"Sources: {', '.join(claim.get('source_ids') or []) or 'none'}{attribution}"
        )
    citations = result.get("citations") or []
    if citations:
        with st.expander(f"Review evidence and sources ({len(citations)})", expanded=False):
            for citation in citations:
                st.markdown(
                    f"**{citation.get('label', 'Evidence')}** · "
                    f"{citation.get('source_type', 'source').replace('_', ' ').title()} · "
                    f"Application #{citation.get('application_id') or '—'}"
                )
                if citation.get("section"):
                    st.caption("Section: " + str(citation["section"]))
                start, end = citation.get("timestamp_start"), citation.get("timestamp_end")
                if start is not None:
                    timestamp = f" · {float(start):.2f}s"
                    if end is not None:
                        timestamp += f"–{float(end):.2f}s"
                    st.caption("Transcript timestamp" + timestamp)
                st.write(citation.get("excerpt", ""))
    for warning in result.get("warnings") or []:
        st.caption("Note: " + warning)


def _sync_recruiter_assistant_suggestion(job_id: int, placeholder: str):
    selected = st.session_state.get(f"recruiter_ai_suggestion_{job_id}", placeholder)
    st.session_state[f"recruiter_ai_question_{job_id}"] = "" if selected == placeholder else selected


def _recruiter_assistant_panel(job: dict, token: str, applications: list[dict]):
    job_id = job["id"]
    history_key = f"recruiter_ai_history_{job_id}"
    with st.expander("Recruiter AI assistant · grounded job Q&A", expanded=False):
        st.caption(
            "Ask about applicants to this job, compare current saved evaluations, or explore job-related evidence. "
            "Stale scores are excluded from current comparisons. This is decision support only."
        )
        job_applications = [item for item in applications if item.get("job_id") == job_id]
        if len(job_applications) > 25:
            st.info("This job has more than 25 applicants. Select a group of up to 25 for one assistant request.")
        application_labels = {
            item["id"]: (
                f"{(item.get('candidate') or {}).get('name', 'Candidate')} · "
                f"Application #{item['id']}"
            )
            for item in job_applications
        }
        selected_application_ids = st.multiselect(
            "Limit this question to selected applicants (leave blank for the job)",
            options=list(application_labels),
            format_func=lambda application_id: application_labels[application_id],
            max_selections=25,
            key=f"recruiter_ai_apps_{job_id}",
        )
        suggestions = [
            "Select a suggested question…",
            "Compare applicants using current saved evaluations and show which are partial or unavailable.",
            "Which applicants have resume evidence for the mandatory requirements?",
            "Summarize the current project and work evidence relevant to this job.",
            "What evidence and skill gaps are recorded for the applicants?",
        ]
        st.selectbox(
            "Suggested questions",
            suggestions,
            on_change=_sync_recruiter_assistant_suggestion,
            args=(job_id, suggestions[0]),
            key=f"recruiter_ai_suggestion_{job_id}",
        )
        with st.form(f"recruiter_ai_form_{job_id}"):
            question = st.text_area(
                "Ask a job-related question",
                value="",
                max_chars=2000,
                key=f"recruiter_ai_question_{job_id}",
            )
            submitted = st.form_submit_button("Ask IntelliHire", use_container_width=True)
        if submitted:
            normalized_question = question.strip() if isinstance(question, str) else ""
            if not normalized_question:
                st.error("Enter a question or select a suggested question before submitting.")
            else:
                with st.spinner("Retrieving authorized evidence and preparing a grounded answer…"):
                    payload = build_recruiter_assistant_payload(
                        normalized_question,
                        selected_application_ids,
                        st.session_state.get(history_key, []),
                    )
                    response = api_request(
                        "POST",
                        f"/jobs/{job_id}/assistant/ask",
                        token=token,
                        json=payload,
                        timeout=60,
                    )
                if normalized_question:
                    if response is None or response.status_code != 200:
                        _handle_recruiter_assistant_failure(response)
                    else:
                        history = st.session_state.setdefault(history_key, [])
                        history.append({"question": normalized_question, "result": response.json()})
                        st.rerun()

        history = st.session_state.get(history_key, [])
        for turn in history[-8:]:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                _render_recruiter_assistant_answer(turn["result"])
        if history and st.button("Clear this job's assistant history", key=f"recruiter_ai_clear_{job_id}"):
            st.session_state.pop(history_key, None)
            st.rerun()
        st.caption(
            "Video transcript evidence is limited to communicated job-related content. "
            "The assistant does not evaluate personality, appearance, confidence, emotion, accent, voice, or protected traits. "
            "Verify claims independently; recruiters make all hiring decisions."
        )


def recruiter_dashboard(user: dict):
    token = st.session_state["access_token"]
    _dashboard_welcome(
        user.get("name", ""),
        "Recruiter workspace",
        "Review job-relevant candidate evidence, current evaluations, and application activity.",
    )
    status_flash = st.session_state.pop("application_status_flash", None)
    if status_flash:
        application_id, status_value = status_flash
        st.success(f"Application #{application_id} status updated to {status_value.replace('_', ' ')}.")

    with st.expander("Create a job", expanded=False):
        with st.form("create_job_form"):
            title = st.text_input("Job title")
            description = st.text_area("Job description", height=180)
            location = st.text_input("Location")
            submitted = st.form_submit_button("Create job", use_container_width=True)
        if submitted:
            with st.spinner("Creating job…"):
                response = api_request(
                    "POST",
                    "/jobs",
                    token=token,
                    json={"title": title, "description": description, "location": location or None},
                )
            if response is None or response.status_code != 200:
                handle_api_failure(response, "Job creation failed.")
            else:
                st.success("Job created.")
                st.rerun()

    jobs_response = api_request("GET", "/jobs", token=token)
    applications_response = api_request("GET", "/applications", token=token)
    if jobs_response is None or jobs_response.status_code != 200:
        handle_api_failure(jobs_response, "Could not load your jobs.")
        return
    if applications_response is None or applications_response.status_code != 200:
        handle_api_failure(applications_response, "Could not load applications.")
        return

    jobs = jobs_response.json()
    applications = applications_response.json()
    statuses = [str(item.get("status", "")).casefold() for item in applications]
    shortlisted_count = sum(status == "shortlisted" for status in statuses)
    pending_count = sum(status in {"applied", "reviewing", "pending", "submitted"} for status in statuses)
    _dashboard_metrics([
        ("Jobs posted", len(jobs), "Published jobs in your workspace"),
        ("Total applicants", len(applications), "Applications to your jobs"),
        ("Shortlisted", shortlisted_count, "Applications marked shortlisted"),
        ("Pending review", pending_count, "Applied or reviewing status"),
    ])

    st.subheader("Your jobs")
    if not jobs:
        st.info("You have not created a job yet.")
    job_analysis_cache = {}
    resume_analysis_cache = {}
    for job in jobs:
        with st.container(border=True):
            st.markdown(f"### {job['title']}")
            st.caption(f"{job.get('location') or 'Location not specified'} · Job #{job['id']}")
            st.write(job["description"])
            job_analysis_response = api_request("GET", f"/jobs/{job['id']}/analysis", token=token)
            job_analysis_cache[job["id"]] = job_analysis_response
            job_status, job_status_detail = _analysis_status(job_analysis_response)
            if st.button("Structured requirements", key=f"job_intel_{job['id']}"):
                if job_analysis_response is None or job_analysis_response.status_code != 200:
                    response = job_analysis_response
                    handle_api_failure(response, "Could not load structured job requirements.")
                else:
                    _render_job_intelligence(job_analysis_response.json())
            if st.button("Reanalyse Job Description", key=f"reanalyze_job_{job['id']}"):
                with st.spinner("Reanalysing the job description…"):
                    response = api_request("POST", f"/jobs/{job['id']}/analysis/reanalyze", token=token)
                if response is None or response.status_code != 200:
                    handle_api_failure(response, "Could not reanalyze this job description.")
                else:
                    st.success("Job description reanalysis completed. Existing match, score, and video intelligence results were preserved; refresh them manually to update their status.")
                    job_analysis_response = api_request("GET", f"/jobs/{job['id']}/analysis", token=token)
                    job_analysis_cache[job["id"]] = job_analysis_response
                    job_status, job_status_detail = _analysis_status(job_analysis_response)
                    if response.status_code == 200:
                        _render_job_intelligence(response.json())
            _display_analysis_status("Job analysis", job_status, job_status_detail)
            if job_analysis_response is not None and job_analysis_response.status_code == 404:
                st.info("No saved job description analysis is available. Use Reanalyse Job Description to generate it; this is not run automatically.")
            _recruiter_assistant_panel(job, token, applications)

    ranking_cache = {}
    generated_evaluation_notice = st.session_state.pop("unified_evaluation_flash", None)
    if jobs:
        st.subheader("Candidate ranking by combined score")
        st.caption("Rankings use the saved, current combined evaluation only. Partial evaluations remain labelled; stale and unscored applications are not ranked.")
        for job in jobs:
            ranking_response = api_request(
                "GET", f"/jobs/{job['id']}/candidate-ranking", token=token
            )
            if ranking_response is None or ranking_response.status_code != 200:
                if ranking_response is not None and ranking_response.status_code == 404:
                    ranking_cache[job["id"]] = []
                    continue
                handle_api_failure(ranking_response, f"Could not load saved ranking for Job #{job['id']}.")
                ranking_cache[job["id"]] = []
                continue
            rows = ranking_response.json()
            ranking_cache[job["id"]] = rows
            with st.expander(f"Job #{job['id']} · {job['title']} ranking", expanded=False):
                if rows:
                    ranking_rows = [{
                        "Rank": row.get("rank") if row.get("rank") is not None else "—",
                        "Candidate": row.get("candidate_name", "Candidate"),
                        # Stale or unranked values are omitted from visual score columns.
                        "Overall score": row.get("overall_score") if not row.get("is_stale") and row.get("rank") is not None else None,
                        "Resume score": row.get("resume_score") if not row.get("is_stale") and row.get("rank") is not None else None,
                        "Video score": row.get("video_analysis_score") if not row.get("is_stale") and row.get("rank") is not None else None,
                        "Status": "Stale" if row.get("is_stale") else str(row.get("analysis_status", "not_scored")).replace("_", " ").title(),
                    } for row in rows]
                    st.dataframe(
                        ranking_rows,
                        column_config={
                            "Overall score": st.column_config.ProgressColumn("Overall score", format="%.1f%%", min_value=0, max_value=100),
                            "Resume score": st.column_config.ProgressColumn("Resume score", format="%.1f%%", min_value=0, max_value=100),
                            "Video score": st.column_config.ProgressColumn("Video score", format="%.1f%%", min_value=0, max_value=100),
                        },
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No applications have been submitted for this job.")
                for row in rows:
                    if row.get("rank") is not None:
                        continue
                    label = (
                        f"Refresh evaluation · Application #{row['application_id']}"
                        if row.get("is_stale")
                        else f"Generate evaluation · Application #{row['application_id']}"
                    )
                    if st.button(label, key=f"ranking_generate_{row['application_id']}"):
                        application_id = row["application_id"]
                        with st.spinner("Calculating the combined evaluation from current saved evidence…"):
                            response = api_request(
                                "POST",
                                f"/applications/{application_id}/unified-score",
                                token=token,
                                timeout=120,
                            )
                        if response is None or response.status_code != 200:
                            handle_api_failure(response, "Could not generate the combined evaluation.")
                        else:
                            st.session_state["unified_evaluation_flash"] = (application_id, response.json())
                            st.rerun()

    if generated_evaluation_notice:
        application_id, evaluation = generated_evaluation_notice
        with st.expander(f"Just generated · Application #{application_id}", expanded=True):
            _render_unified_evaluation(evaluation)

    st.subheader("Application activity")
    if not applications:
        st.info("No applications have been submitted to your jobs yet.")
    for application in applications:
        candidate = application.get("candidate") or {}
        label = f"{candidate.get('name', 'Candidate')} · Job #{application['job_id']} · Application #{application['id']}"
        detail_key = f"recruiter_details_{user.get('id')}_{application['id']}"
        if not st.session_state.get(detail_key):
            st.caption(label)
            if st.button("Load applicant details", key=f"load_applicant_details_{user.get('id')}_{application['id']}"):
                st.session_state[detail_key] = True
                st.rerun()
            continue
        if st.button("Refresh applicant details", key=f"refresh_applicant_details_{user.get('id')}_{application['id']}"):
            st.rerun()
        with st.expander(label):
            st.write(f"Email: {candidate.get('email', 'Unavailable')}")
            st.write(f"Status: {application['status']}")

            job_analysis_response = job_analysis_cache.get(application["job_id"])
            if job_analysis_response is None:
                job_analysis_response = api_request("GET", f"/jobs/{application['job_id']}/analysis", token=token)
                job_analysis_cache[application["job_id"]] = job_analysis_response
            job_freshness, job_detail = _analysis_status(job_analysis_response)

            candidate_id = application["candidate_id"]
            if candidate_id not in resume_analysis_cache:
                resume_analysis_cache[candidate_id] = api_request(
                    "GET", f"/resumes/{candidate_id}/analysis", token=token
                )
            resume_analysis_response = resume_analysis_cache[candidate_id]
            resume_freshness, resume_detail = _analysis_status(resume_analysis_response)

            match_status_response = api_request("GET", f"/applications/{application['id']}/match", token=token)
            match_freshness, match_detail = _analysis_status(match_status_response)
            unified_status_response = api_request("GET", f"/applications/{application['id']}/unified-score", token=token)
            unified_freshness, unified_detail = _analysis_status(unified_status_response)
            video_response = api_request("GET", f"/applications/{application['id']}/video", token=token)
            transcript_freshness = _video_transcript_status(video_response)
            video_analysis_response = None
            if transcript_freshness == "Transcript available":
                video_analysis_response = api_request(
                    "GET", f"/applications/{application['id']}/video-analysis", token=token
                )
                video_analysis_freshness, video_analysis_detail = _analysis_status(video_analysis_response)
            else:
                video_analysis_freshness, video_analysis_detail = "Analysis not available", None
            video_score_response = api_request(
                "GET", f"/applications/{application['id']}/video-score", token=token
            )
            video_score_freshness, video_score_detail = _analysis_status(video_score_response)

            st.markdown("#### Analysis status")
            status_columns = st.columns(3)
            for column, label_text, value, detail in (
                (status_columns[0], "Job analysis", job_freshness, job_detail),
                (status_columns[1], "Resume analysis", resume_freshness, resume_detail),
                (status_columns[2], "Match status", match_freshness, match_detail),
                (status_columns[0], "Combined evaluation", unified_freshness, unified_detail),
                (status_columns[1], "Video transcript", transcript_freshness, None),
                (status_columns[2], "Video intelligence", video_analysis_freshness, video_analysis_detail),
                (status_columns[0], "Video Evidence Score", video_score_freshness, video_score_detail),
            ):
                with column:
                    _display_analysis_status(label_text, value, detail)

            if unified_freshness == "Analysis current" and unified_status_response is not None:
                try:
                    _render_dashboard_evaluation(unified_status_response.json())
                except (ValueError, TypeError, AttributeError):
                    st.info("The current combined evaluation could not be displayed. Open the evaluation details to refresh it.")

            if job_freshness == "Analysis outdated":
                st.warning("Reanalyse this job description using Reanalyse Job Description above before refreshing dependent analysis. Match, score, and video intelligence results are not current until refreshed manually.")
            if resume_freshness == "Analysis outdated":
                st.warning("The candidate must reanalyse their resume from their candidate dashboard. Existing match, score, and video intelligence results are not current until the resume is reanalysed and those results are refreshed manually.")
            if match_freshness == "Analysis outdated":
                st.info("The saved match is outdated. Use Generate / refresh match after the job and resume analyses are current.")
            if unified_freshness == "Analysis outdated":
                st.warning("The combined evaluation is stale because its resume, matching, video score, or scoring version changed. Refresh the evaluation after updating its source analyses.")
            if video_analysis_freshness == "Analysis outdated":
                st.info("Saved video intelligence is outdated. Reanalyse the job or resume as needed, then generate video analysis manually.")
            if video_score_freshness == "Analysis outdated":
                st.warning("The saved Video Evidence Score is outdated. Its video, transcript intelligence, resume/JD analysis, scoring configuration, or scoring version changed. Refresh it manually after required source reanalysis.")

            ranking_row = next((row for row in ranking_cache.get(application["job_id"], []) if row.get("application_id") == application["id"]), None)
            if ranking_row and ranking_row.get("rank") is not None:
                rank_status = " · partial evidence" if ranking_row.get("analysis_status") == "partial" else ""
                st.caption(f"Current combined-score rank: #{ranking_row['rank']}{rank_status}")
            elif ranking_row and ranking_row.get("is_stale"):
                st.caption("Not currently ranked: saved combined evaluation is stale.")
            else:
                st.caption("Not currently ranked: generate a current combined evaluation first.")

            current_status = str(application.get("status") or "unknown")
            valid_next_statuses = ["reviewing", "shortlisted", "interview_scheduled", "rejected", "hired"]
            # Keep the saved status visible even when it is an initial or
            # legacy value that cannot be submitted as a transition.
            choices = list(dict.fromkeys([current_status, *valid_next_statuses]))
            selected = st.selectbox(
                "Update status",
                choices,
                index=0,
                key=f"status_{application['id']}",
            )
            status_col, resume_col, analysis_col, match_col, score_col = st.columns(5)
            if status_col.button("Save status", key=f"save_status_{application['id']}"):
                if selected == current_status:
                    st.info("Status unchanged; no update was sent.")
                else:
                    response = api_request(
                        "PATCH",
                        f"/applications/{application['id']}/status",
                        token=token,
                        json={"status": selected},
                    )
                    if response is None or response.status_code != 200:
                        handle_api_failure(response, "Could not update application status.")
                    else:
                        st.session_state["application_status_flash"] = (application["id"], selected)
                        st.rerun()

            download_key = f"resume_download_{application['id']}"
            if resume_col.button("Load resume", key=f"load_resume_{application['id']}"):
                resume_response = api_request(
                    "GET", f"/resumes/{candidate_id}/file", token=token, timeout=30
                )
                if resume_response is not None and resume_response.status_code == 200:
                    st.session_state[download_key] = resume_response.content
                    st.session_state[f"{download_key}_mime"] = resume_response.headers.get(
                        "content-type", "application/octet-stream"
                    )
                else:
                    handle_api_failure(resume_response, "Resume is unavailable.")
            if download_key in st.session_state:
                extension = ".docx" if "wordprocessingml" in st.session_state.get(
                    f"{download_key}_mime", ""
                ) else ".pdf"
                resume_col.download_button(
                    "Download resume",
                    data=st.session_state[download_key],
                    file_name=f"candidate_{candidate_id}_resume{extension}",
                    mime=st.session_state.get(download_key + "_mime", "application/octet-stream"),
                    key=f"download_{application['id']}",
                )

            if analysis_col.button("Detailed analysis", key=f"analysis_{application['id']}"):
                analysis = api_request(
                    "GET", f"/applications/{application['id']}/analysis", token=token, timeout=60
                )
                if analysis is None or analysis.status_code != 200:
                    handle_api_failure(analysis, "Could not load candidate analysis.")
                else:
                    st.json(analysis.json())

            if match_col.button("Generate / refresh match", key=f"match_{application['id']}"):
                with st.spinner("Generating resume–job matching analysis…"):
                    match_response = api_request(
                        "POST", f"/applications/{application['id']}/match", token=token,
                        params={"force": "true"}, timeout=120,
                    )
                if match_response is None or match_response.status_code != 200:
                    handle_api_failure(match_response, "Could not generate semantic matching analysis.")
                else:
                    _render_matching_result(match_response.json())

            if st.button("View saved match", key=f"view_match_{application['id']}"):
                match_response = api_request(
                    "GET", f"/applications/{application['id']}/match", token=token
                )
                if match_response is None or match_response.status_code != 200:
                    if match_response is not None and match_response.status_code == 404:
                        st.info("Matching analysis has not been generated yet.")
                    else:
                        handle_api_failure(match_response, "Could not load matching analysis.")
                else:
                    _render_matching_result(match_response.json())

            if st.button("Resume intelligence", key=f"resume_intel_{application['id']}"):
                resume_analysis = api_request(
                    "GET", f"/resumes/{candidate_id}/analysis", token=token
                )
                if resume_analysis is None or resume_analysis.status_code != 200:
                    handle_api_failure(resume_analysis, "Could not load structured resume information.")
                else:
                    _render_resume_intelligence(resume_analysis.json())

            with st.expander("Video introduction", expanded=False):
                st.info(VIDEO_ANALYSIS_NOTE)
                if video_response is not None and video_response.status_code == 200:
                    video_metadata = video_response.json()
                    _render_video_introduction_metadata(video_metadata)
                    if video_metadata.get("status") == "completed" and st.button("View video transcript", key=f"view_video_transcript_{application['id']}"):
                        transcript_response = api_request("GET", f"/applications/{application['id']}/video/transcript", token=token)
                        if transcript_response is None or transcript_response.status_code != 200:
                            handle_api_failure(transcript_response, "Could not load the video transcript.")
                        else:
                            _render_video_introduction_metadata(video_metadata, transcript=transcript_response.json())
                    if video_metadata.get("status") == "completed":
                        if st.button("Generate / refresh video analysis", key=f"generate_video_analysis_{application['id']}"):
                            with st.spinner("Analyzing job-relevant transcript evidence…"):
                                analysis_response = api_request("POST", f"/applications/{application['id']}/video-analysis", token=token, timeout=60)
                            if analysis_response is None or analysis_response.status_code != 200:
                                handle_api_failure(analysis_response, "Could not generate video transcript intelligence.")
                            else:
                                _render_video_intelligence(analysis_response.json())
                        if st.button("View saved video analysis", key=f"view_video_analysis_{application['id']}"):
                            analysis_response = api_request("GET", f"/applications/{application['id']}/video-analysis", token=token, timeout=30)
                            if analysis_response is None or analysis_response.status_code != 200:
                                handle_api_failure(analysis_response, "Could not load saved video transcript intelligence.")
                            else:
                                _render_video_intelligence(analysis_response.json())
                elif video_response is not None and video_response.status_code == 404:
                    st.info("No video introduction has been uploaded for this application.")
                else:
                    handle_api_failure(video_response, "Could not load video introduction metadata.")

            with st.expander("Video Evidence Score", expanded=False):
                st.info(
                    "This separate score measures job-relevant evidence communicated in the video transcript only. "
                    "It does not measure ability, personality, communication quality, or hiring suitability. "
                    "Recruiters must verify claims and make all hiring decisions."
                )
                _display_analysis_status("Saved score", video_score_freshness, video_score_detail)
                if transcript_freshness != "Transcript available":
                    st.caption("Process the candidate video and complete transcription before generating this score.")
                else:
                    if st.button("Generate / refresh Video Evidence Score", key=f"video_score_generate_{application['id']}"):
                        with st.spinner("Assessing transcript evidence against this job…"):
                            generated_video_score = api_request(
                                "POST", f"/applications/{application['id']}/video-score", token=token, timeout=60
                            )
                        if generated_video_score is None or generated_video_score.status_code != 200:
                            handle_api_failure(generated_video_score, "Could not generate the Video Evidence Score.")
                        else:
                            _render_video_evidence_score(generated_video_score.json())
                    if st.button("View saved Video Evidence Score", key=f"video_score_saved_{application['id']}"):
                        if video_score_response is None or video_score_response.status_code != 200:
                            if video_score_response is not None and video_score_response.status_code == 404:
                                st.info("No Video Evidence Score has been saved for this application yet.")
                            else:
                                handle_api_failure(video_score_response, "Could not load the saved Video Evidence Score.")
                        else:
                            _render_video_evidence_score(video_score_response.json())

            with st.expander("Combined candidate evaluation", expanded=False):
                st.info("Final evaluation has exactly two primary components: ATS + Semantic Resume Score (80%) and Video Analysis Score (20%). It is a decision-support metric, not a hiring probability or decision.")
                _display_analysis_status("Saved combined evaluation", unified_freshness, unified_detail)
                if st.button("Generate / refresh combined score", key=f"unified_score_{application['id']}"):
                    with st.spinner("Calculating the combined evaluation from current saved evidence…"):
                        unified_response = api_request("POST", f"/applications/{application['id']}/unified-score", token=token, timeout=120)
                    if unified_response is None or unified_response.status_code != 200:
                        handle_api_failure(unified_response, "Could not generate the combined evaluation.")
                    else:
                        st.session_state["unified_evaluation_flash"] = (
                            application["id"], unified_response.json()
                        )
                        # Ranking is loaded above this application card. Rerun so
                        # the saved evaluation is fetched and ranked immediately.
                        st.rerun()
                if st.button("View saved combined score", key=f"view_unified_score_{application['id']}"):
                    if unified_status_response is None or unified_status_response.status_code != 200:
                        if unified_status_response is not None and unified_status_response.status_code == 404:
                            st.info("No combined evaluation has been saved for this application yet.")
                        else:
                            handle_api_failure(unified_status_response, "Could not load the saved combined evaluation.")
                    else:
                        _render_unified_evaluation(unified_status_response.json())
                if st.button("View detailed resume scoring evidence", key=f"technical_score_{application['id']}"):
                    technical_response = api_request("GET", f"/applications/{application['id']}/score", token=token)
                    if technical_response is None or technical_response.status_code != 200:
                        handle_api_failure(technical_response, "Could not load detailed resume scoring evidence.")
                    else:
                        _render_candidate_score(technical_response.json())


def _format_score(value):
    return "—" if value is None else f"{value:.2f}%"


def _render_dashboard_evaluation(data: dict):
    if data.get("is_stale"):
        st.warning("Saved evaluation is stale; score visualization is withheld until refreshed.")
        return
    components = data.get("components") or {}
    resume_component = components.get("resume_score") or {}
    video_component = components.get("video_analysis_score") or {}
    score_items = [
        ("Resume Score", resume_component.get("score")),
        ("Video Evidence Score", video_component.get("score")),
        ("Overall Unified Score", data.get("overall_score")),
    ]
    with st.container(border=True):
        st.markdown("#### Current evaluation · decision support")
        columns = st.columns(len(score_items), gap="small")
        for column, (label, value) in zip(columns, score_items):
            with column:
                column.metric(label, _format_score(value))
                if value is not None:
                    column.progress(max(0.0, min(1.0, float(value) / 100)))
        st.caption(
            "When both components are available, Resume Score contributes 80% and Video Evidence Score contributes 20%. "
            "If evidence is unavailable, the saved evaluation excludes it and renormalizes the remaining weight."
        )
        if data.get("analysis_status") == "partial":
            st.info("Partial evaluation: unavailable evidence was excluded and remaining component weights were renormalized.")
        if not video_component.get("available", video_component.get("score") is not None):
            st.caption(video_component.get("unavailable_reason") or "Video evidence is unavailable; it is not scored as zero.")
        subcomponents = resume_component.get("subcomponents") or {}
        with st.expander("Resume Score subcomponents · supporting values"):
            subcolumns = st.columns(2)
            for column, key, label in (
                (subcolumns[0], "ats_score", "ATS Score"),
                (subcolumns[1], "semantic_similarity_score", "Semantic Matching"),
            ):
                item = subcomponents.get(key) or {}
                column.metric(label, _format_score(item.get("score")))
                column.caption("Subcomponent of Resume Score · configured 50% each")
                if not item.get("available", item.get("score") is not None):
                    column.caption(item.get("unavailable_reason") or "Unavailable; excluded from Resume Score.")
        st.caption("Scores are evidence-based decision support, not hiring probabilities or automatic decisions.")


def _render_matching_result(data: dict):
    st.markdown("#### Resume–job matching")
    st.caption("Semantic similarity is a text similarity measure, not an ATS score or probability of selection.")
    if data.get("is_stale"):
        st.warning("This saved matching result is stale. Its scores and coverage are hidden until the match is refreshed against current resume and job analyses.")
        return
    mandatory_total = data.get("mandatory_requirement_count", len(data.get("matched_mandatory_skills") or []) + len(data.get("missing_mandatory_skills") or []))
    mandatory_matched = data.get("mandatory_matched_count", len(data.get("matched_mandatory_skills") or []))
    preferred_total = data.get("preferred_requirement_count", len(data.get("matched_preferred_skills") or []) + len(data.get("missing_preferred_skills") or []))
    preferred_matched = data.get("preferred_matched_count", len(data.get("matched_preferred_skills") or []))
    mandatory_available = data.get("mandatory_coverage_available", mandatory_total > 0)
    preferred_available = data.get("preferred_coverage_available", preferred_total > 0)
    semantic, mandatory, preferred = st.columns(3)
    semantic.metric("Semantic similarity", _format_score(data.get("semantic_similarity_score")))
    mandatory.metric("Mandatory coverage", _format_score(data.get("mandatory_coverage", data.get("mandatory_skill_coverage")) if mandatory_available else None))
    preferred.metric("Preferred coverage", _format_score(data.get("preferred_coverage", data.get("preferred_skill_coverage")) if preferred_available else None))
    st.caption(f"Mandatory requirements: {mandatory_total} identified · Matched mandatory skills: {mandatory_matched}")
    st.caption(f"Preferred requirements: {preferred_total} identified · Matched preferred skills: {preferred_matched}")
    if mandatory_available:
        st.progress(max(0.0, min(1.0, float(data.get("mandatory_coverage", data.get("mandatory_skill_coverage")) or 0) / 100)))
        st.caption("Mandatory skill coverage")
    if preferred_available:
        st.progress(max(0.0, min(1.0, float(data.get("preferred_coverage", data.get("preferred_skill_coverage")) or 0) / 100)))
        st.caption("Preferred skill coverage")
    if not mandatory_available and not preferred_available:
        st.info("No mandatory or preferred skills were explicitly identified in this job description. Skill coverage is unavailable.")
        st.caption("The recruiter can update the job description with explicit required and preferred criteria, then reanalyze it.")
    sections = (
        ("Matched mandatory skills", "matched_mandatory_skills"),
        ("Missing mandatory skills", "missing_mandatory_skills"),
        ("Matched preferred skills", "matched_preferred_skills"),
        ("Missing preferred skills", "missing_preferred_skills"),
        ("Other matching skills", "other_matching_skills"),
        ("Unclassified skills", "unclassified_skills"),
    )
    for title, key in sections:
        values = data.get(key) or []
        with st.expander(f"{title} ({len(values)})"):
            if not values:
                st.caption("None identified.")
            for item in values:
                name = item.get("skill_name", "Skill")
                st.markdown(f"**{name}**")
                for evidence in item.get("resume_evidence", item.get("evidence", [])):
                    st.caption("Resume: " + evidence.get("text", ""))
                for evidence in item.get("job_evidence", []):
                    st.caption("Job: " + evidence.get("text", ""))
                if item.get("reason"):
                    st.caption(item["reason"])
    for warning in data.get("warnings") or []:
        st.warning(warning)


def _render_video_evidence_score(data: dict):
    st.markdown("#### Video Evidence Score")
    st.caption(data.get("disclaimer") or "Evidence communicated in the video transcript only; claims require independent verification.")
    if data.get("is_stale"):
        st.warning("This saved Video Evidence Score is stale. Regenerate it after refreshing any changed transcript or source analysis.")
        st.caption("Stored score values are not displayed as current. Refresh the score after its source analyses are current.")
        return
    score_col, coverage_col, status_col = st.columns(3)
    value = data.get("final_score")
    score_col.metric("Video Evidence Score", _format_score(value))
    coverage_col.metric("Assessment coverage", _format_score(data.get("assessment_coverage")))
    status_col.metric("Assessment status", str(data.get("analysis_status", "unknown")).title())
    st.caption(
        f"Scoring version {data.get('scoring_version', 'unknown')} · "
        f"{data.get('available_component_count', 0)} components available · "
        f"{data.get('unavailable_component_count', 0)} unavailable"
    )
    if value is not None:
        st.progress(max(0.0, min(1.0, float(value) / 100)))

    labels = {
        "required_skill_evidence": "Required and preferred skill evidence",
        "project_work_experience": "Relevant projects and experience",
        "responsibility_alignment": "Job responsibility alignment",
        "technical_domain_knowledge": "Technical and domain knowledge",
        "specific_examples": "Specific examples and supporting evidence",
    }
    component_rows = []
    for key, component in (data.get("components") or {}).items():
        component_rows.append({
            "Component": labels.get(key, key.replace("_", " ").title()),
            "Status": "Available" if component.get("available") else "Unavailable",
            "Score": _format_score(component.get("score")),
            "Configured weight": f"{float(component.get('configured_weight', 0)) * 100:.1f}%",
            "Effective weight": f"{float(component.get('effective_weight', 0)) * 100:.1f}%",
            "Contribution": _format_score(component.get("contribution")),
            "Explanation": component.get("unavailable_reason") or component.get("explanation", ""),
        })
    if component_rows:
        st.dataframe(component_rows, hide_index=True, use_container_width=True)
    for key, component in (data.get("components") or {}).items():
        with st.expander(f"{labels.get(key, key.replace('_', ' ').title())} evidence"):
            evidence_rows = []
            for item in component.get("evidence") or []:
                start, end = item.get("start_seconds"), item.get("end_seconds")
                timestamp = f"{float(start):.2f}–{float(end):.2f}s" if start is not None and end is not None else "Timestamp unavailable"
                evidence_rows.append({
                    "Evidence": item.get("information", ""),
                    "Requirement": item.get("related_requirement") or "—",
                    "Status": item.get("evidence_status", ""),
                    "Transcript excerpt": item.get("excerpt") or "No transcript evidence",
                    "Timestamp": timestamp,
                    "Confidence": item.get("confidence", "—"),
                    "Explanation": item.get("explanation", ""),
                })
            if evidence_rows:
                st.dataframe(evidence_rows, hide_index=True, use_container_width=True)
            else:
                st.caption(component.get("unavailable_reason") or "No evidence items were recorded.")

    unaddressed = data.get("unaddressed_requirements") or []
    with st.expander(f"Requirements not addressed ({len(unaddressed)})"):
        if unaddressed:
            st.dataframe(unaddressed, hide_index=True, use_container_width=True)
            st.caption("Not addressed in the introduction does not mean the candidate lacks the skill.")
        else:
            st.caption("No explicitly classified requirements were left unaddressed.")

    questions = data.get("verification_questions") or []
    with st.expander(f"Potential verification questions ({len(questions)})"):
        if questions:
            for question in questions:
                st.write("• " + question)
        else:
            st.caption("No automated follow-up questions were generated.")

    consistency = data.get("consistency_findings") or {}
    with st.expander("Resume and video consistency findings"):
        findings = [item for values in consistency.values() for item in values or []]
        if findings:
            st.dataframe([{
                "Finding": item.get("label", "Insufficient information"),
                "Type": item.get("item_type", ""),
                "Information": item.get("information", ""),
                "Transcript evidence": " · ".join(ref.get("excerpt", "") for ref in item.get("transcript_evidence") or []),
                "Resume evidence": " · ".join(item.get("resume_evidence") or []),
                "Explanation": item.get("explanation") or "",
            } for item in findings], hide_index=True, use_container_width=True)
            st.caption("These are neutral verification aids. They do not affect the score or imply dishonesty.")
        else:
            st.caption("No comparison findings were recorded.")
    for warning in data.get("warnings") or []:
        st.warning(warning)


def _render_unified_evaluation(data: dict):
    st.markdown("#### Unified Candidate Evaluation")
    st.caption("Decision-support only. This score is not a hiring probability or an automatic hiring recommendation.")
    if data.get("is_stale"):
        st.warning("This saved evaluation is stale. Refresh the changed resume, matching, or video analysis before using it.")
        st.caption("Stored evaluation values and contributions are hidden because they do not reflect current source evidence.")
        st.metric("Evaluation status", "Stale")
        calculated = data.get("calculated_at")
        st.caption(f"Last calculated: {calculated or 'Unavailable'}")
        return
    overall = data.get("overall_score")
    status_text = str(data.get("analysis_status", "unavailable")).title()
    overall_col, status_col, time_col = st.columns(3)
    overall_col.metric("Overall Unified Score", _format_score(overall))
    status_col.metric("Evaluation status", status_text)
    calculated = data.get("calculated_at")
    time_col.metric("Last calculated", str(calculated or "Unavailable"))
    if overall is not None:
        st.progress(max(0.0, min(1.0, float(overall) / 100)))

    components = data.get("components") or {}
    resume_component = components.get("resume_score") or {}
    video_component = components.get("video_analysis_score") or {}
    resume_col, video_col = st.columns(2)
    for col, component, label in (
        (resume_col, resume_component, "Resume Score"),
        (video_col, video_component, "Video Evidence Score"),
    ):
        contribution = component.get("contribution")
        contribution_label = "Unavailable" if contribution is None else f"{float(contribution):.2f} points"
        col.metric(label, _format_score(component.get("score")))
        col.caption(
            f"Configured {float(component.get('configured_weight', 0)) * 100:.0f}% · "
            f"Effective {float(component.get('effective_weight', 0)) * 100:.1f}% · "
            f"Contribution {contribution_label}"
        )
        col.caption(f"Status: {str(component.get('status', 'unavailable')).title()}")
        if not component.get("available"):
            col.warning(component.get("unavailable_reason") or "This component is unavailable and was excluded.")
    st.caption(
        "When both are available, Resume Score contributes 80% and Video Evidence Score contributes 20%. "
        "Only these two components form the final evaluation; missing components are excluded and available weights are renormalized."
    )

    with st.expander("Resume score technical breakdown"):
        subcomponents = resume_component.get("subcomponents") or {}
        subcolumns = st.columns(2)
        for col, key, label in (
            (subcolumns[0], "ats_score", "ATS Resume Score"),
            (subcolumns[1], "semantic_similarity_score", "Semantic Similarity Score"),
        ):
            item = subcomponents.get(key) or {}
            col.metric(label, _format_score(item.get("score")))
            col.caption(f"Configured {float(item.get('configured_weight', 0)) * 100:.0f}% · Effective {float(item.get('effective_weight', 0)) * 100:.1f}% of Resume Score")
            if not item.get("available"):
                col.caption(item.get("unavailable_reason") or "Unavailable; excluded from the Resume Score.")
        technical = resume_component.get("technical_breakdown") or {}
        ats_breakdown = technical.get("ats") or {}
        if ats_breakdown:
            st.markdown("**ATS evidence details**")
            for key, item in ats_breakdown.items():
                with st.expander(key.replace("_", " ").title()):
                    st.write(item.get("explanation", "ATS component evidence."))
                    if item.get("unavailable_reason"):
                        st.caption("Unavailable: " + item["unavailable_reason"])
                    for evidence in item.get("evidence") or []:
                        if isinstance(evidence, dict):
                            st.write(evidence.get("canonical_keyword") or evidence.get("skill_name") or evidence.get("requirement") or evidence.get("section") or "Evidence")
                            for side in ("resume_evidence", "job_description_evidence"):
                                for excerpt in evidence.get(side) or []:
                                    st.caption(excerpt.get("text", "") if isinstance(excerpt, dict) else str(excerpt))
        semantic_evidence = technical.get("semantic") or []
        if semantic_evidence:
            st.markdown("**Semantic matching evidence**")
            st.dataframe(semantic_evidence, hide_index=True, use_container_width=True)

    with st.expander("Video evidence and explanations"):
        for key, details in (video_component.get("technical_breakdown") or {}).items():
            st.markdown(f"**{key.replace('_', ' ').title()}**")
            if details.get("explanation"):
                st.caption(details["explanation"])
            evidence = details.get("evidence") or []
            if evidence:
                st.dataframe([{
                    "Evidence": item.get("information", ""),
                    "Requirement": item.get("related_requirement") or "—",
                    "Status": item.get("evidence_status", ""),
                    "Transcript excerpt": item.get("excerpt") or "—",
                    "Timestamp": (f"{item['start_seconds']:.2f}–{item['end_seconds']:.2f}s" if item.get("start_seconds") is not None and item.get("end_seconds") is not None else "Unavailable"),
                    "Explanation": item.get("explanation", ""),
                } for item in evidence], hide_index=True, use_container_width=True)
        for warning in (video_component.get("technical_breakdown") or {}).get("warnings") or []:
            st.warning(warning)
    for warning in data.get("warnings") or []:
        st.warning(warning)


def _render_candidate_score(data: dict):
    st.markdown("#### Technical scoring breakdown (supporting evidence only)")
    st.caption("These details support the two-component evaluation. Legacy mandatory/preferred coverage and experience values are not separate final scoring components.")
    if data.get("is_stale"):
        st.warning("This technical breakdown is stale and should not be treated as current.")
        st.caption("Stored ATS and semantic values are hidden until this analysis is recalculated.")
        return
    st.metric("ATS Resume Score", _format_score(data.get("ats_score")))
    st.metric("Semantic Similarity Score", _format_score(data.get("semantic_similarity_score")))
    with st.expander("ATS score breakdown"):
        ats_breakdown = data.get("ats_breakdown") or {}
        ats_rows = []
        for key, item in ats_breakdown.items():
            ats_rows.append({
                "ATS component": key.replace("_", " ").title(),
                "Score": "Unavailable" if item.get("score") is None else f"{item['score']:.2f}",
                "Configured weight": f"{item.get('configured_weight', 0) * 100:.1f}%",
                "Effective weight": f"{item.get('effective_weight', 0) * 100:.1f}%",
                "Contribution": f"{item.get('contribution', 0):.4f} points",
                "Status": item.get("availability_status", "unknown").title(),
            })
        if ats_rows:
            st.dataframe(ats_rows, hide_index=True, use_container_width=True)
        for key, item in ats_breakdown.items():
            with st.expander(key.replace("_", " ").title()):
                st.write(item.get("explanation", "Component details."))
                if item.get("unavailable_reason"):
                    st.caption("Unavailable: " + item["unavailable_reason"])
                for reference in item.get("evidence") or []:
                    if isinstance(reference, dict) and "canonical_keyword" in reference:
                        st.markdown(f"**{reference['canonical_keyword']}** · {reference.get('relevance_category', 'Technical evidence')} · {'Matched' if reference.get('matched') else 'Not evidenced'}")
                        for side, label in (("resume_evidence", "Resume"), ("job_description_evidence", "Job description")):
                            for excerpt in reference.get(side) or []:
                                st.caption(f"{label}: {excerpt.get('text', '')}")
                    elif isinstance(reference, dict):
                        for field in ("resume_evidence", "job_evidence", "matched_terms", "text"):
                            content = reference.get(field)
                            if isinstance(content, list):
                                for entry in content:
                                    st.caption(str(entry.get("text", entry)) if isinstance(entry, dict) else str(entry))
                            elif content:
                                st.caption(f"{field.replace('_', ' ').title()}: {content}")
    with st.expander("Relevant experience assessment"):
        experience = data.get("experience_analysis") or {}
        st.write(experience.get("summary", "No experience summary available."))
        for item in experience.get("evidence") or []:
            st.markdown(f"**{item.get('title') or item.get('source_type', 'Experience')}** · {item.get('source_type', 'record').title()} · {item.get('relevance_score', 0):.2f} relevance")
            for excerpt in item.get("resume_evidence") or []:
                st.caption(excerpt)
        for warning in experience.get("warnings") or []:
            st.warning(warning)
    with st.expander(f"Strengths ({len(data.get('strengths') or [])})"):
        for item in data.get("strengths") or []:
            st.markdown(f"**{item.get('label') or item.get('type')}**")
            for evidence in item.get("evidence") or []:
                text = evidence.get("text") if isinstance(evidence, dict) else str(evidence)
                if text:
                    st.caption(text)
    with st.expander(f"Skill gaps ({len(data.get('skill_gaps') or [])})"):
        for item in data.get("skill_gaps") or []:
            st.write(item.get("skill_name", "Unspecified skill"))
            for evidence in item.get("job_evidence") or []:
                st.caption("JD: " + evidence.get("text", ""))
    with st.expander(f"Areas to verify ({len(data.get('verification_items') or [])})"):
        for item in data.get("verification_items") or []:
            st.write(item.get("reason", "Review supporting evidence."))
            if item.get("skill_name"):
                st.caption("Skill: " + item["skill_name"])
            for evidence in item.get("evidence") or []:
                text = evidence.get("text") if isinstance(evidence, dict) else str(evidence)
                if text:
                    st.caption(text)
    with st.expander("Additional evidence references"):
        evidence = data.get("evidence") or {}
        for category in ("matching", "experience"):
            values = evidence.get(category) or []
            if values:
                st.markdown(f"**{category.replace('_', ' ').title()}**")
                for item in values:
                    if isinstance(item, dict):
                        st.write(item.get("skill_name") or item.get("title") or item.get("source_type") or "Evidence")
                        for excerpt in item.get("resume_evidence") or item.get("evidence") or []:
                            st.caption(excerpt.get("text", "") if isinstance(excerpt, dict) else str(excerpt))
    for warning in data.get("warnings") or []:
        st.warning(warning)


def _render_resume_intelligence(data: dict):
    st.markdown("#### Extracted resume information")
    if data.get("is_stale"):
        st.warning("This saved resume analysis predates the current analyzer or skill catalog. Reanalyze it before generating a current match.")
    if data.get("candidate_name"):
        st.write(f"**Name:** {data['candidate_name']}")
    contact = data.get("contact") or {}
    contact_values = [value for value in (contact.get("email"), contact.get("phone")) if value]
    if contact_values:
        st.caption(" · ".join(contact_values))
    summary = data.get("professional_summary")
    if summary:
        st.write(summary.get("text"))
    if data.get("education"):
        st.markdown("**Education**")
        for record in data["education"]:
            details = [record.get(key) for key in ("degree", "specialization", "institution", "graduation_year", "grade") if record.get(key)]
            st.write(" · ".join(map(str, details)) or "Education details found; fields are incomplete.")
            for evidence in record.get("evidence", []):
                st.caption(evidence.get("text", ""))
    if data.get("work_experience"):
        st.markdown("**Work experience**")
        for record in data["work_experience"]:
            title = " · ".join(value for value in (record.get("job_title"), record.get("company")) if value)
            dates = " – ".join(value for value in (record.get("start_date"), record.get("end_date")) if value)
            st.write(f"{title or 'Role details not fully identified'}{f' ({dates})' if dates else ''} · {record.get('experience_type', 'unknown')}")
            for item in record.get("responsibilities", []):
                st.caption(item.get("text", ""))
    if data.get("technical_skills"):
        st.markdown("**Technical skills**")
        for category, skills in data["technical_skills"].items():
            st.write(f"**{category}:** " + ", ".join(f"{skill['name']} ({skill['classification']})" for skill in skills))
    if data.get("projects"):
        st.markdown("**Projects**")
        for project in data["projects"]:
            st.write(f"**{project.get('title') or 'Project'}** — {project.get('description') or 'Description not identified.'}")
            if project.get("technologies"):
                st.caption("Technologies: " + ", ".join(item["name"] for item in project["technologies"]))
    for label, key in (("Certifications", "certifications"), ("Achievements", "achievements"), ("Publications", "publications")):
        if data.get(key):
            st.markdown(f"**{label}**")
            for item in data[key]:
                st.write(item.get("text", ""))
    if data.get("extraction_warnings"):
        for warning in data["extraction_warnings"]:
            st.warning(warning)


def _render_video_introduction_metadata(data: dict, *, transcript: dict | None = None):
    st.caption(
        f"{data.get('original_filename', 'Video')} · {data.get('container_format', '').upper()} · "
        f"{data.get('duration_seconds', 0):.1f}s · {data.get('file_size_bytes', 0) / (1024 * 1024):.1f} MiB"
    )
    st.write(f"Status: **{data.get('status', 'unknown').replace('_', ' ').title()}**")
    st.caption(
        f"Audio extraction: {data.get('audio_extraction_status', 'pending')} · "
        f"Transcription: {data.get('transcription_status', 'pending')}"
    )
    if data.get("processing_error"):
        st.error(data["processing_error"])
    if transcript and transcript.get("transcript_text"):
        st.markdown("**Transcript**")
        st.write(transcript["transcript_text"])
        st.caption(f"Language: {transcript.get('language') or 'not detected'} · Model: {transcript.get('transcription_model') or 'local Whisper'}")
        with st.expander("Timestamped transcript segments"):
            for segment in transcript.get("transcript_segments") or []:
                st.write(f"`{segment.get('start_seconds', 0):.2f}–{segment.get('end_seconds', 0):.2f}s`  {segment.get('text', '')}")


VIDEO_ANALYSIS_NOTE = (
    "Video transcript analysis identifies job-relevant information communicated by the candidate. "
    "It does not evaluate personality, appearance, confidence, or suitability as a person. "
    "Recruiters must independently verify claims and make all hiring decisions."
)


def _video_reference_time(reference: dict) -> str:
    start, end = reference.get("start_seconds"), reference.get("end_seconds")
    if start is None or end is None:
        return "Timestamp unavailable"
    return f"{float(start):.2f}–{float(end):.2f}s"


def _video_evidence_table(items: list[dict], *, label_key: str = "information"):
    rows = []
    for item in items or []:
        references = item.get("evidence") or item.get("transcript_evidence") or []
        excerpt = " · ".join(reference.get("excerpt", "") for reference in references if reference.get("excerpt"))
        timestamp = ", ".join(_video_reference_time(reference) for reference in references) or "Timestamp unavailable"
        rows.append({
            "Information": item.get(label_key) or item.get("requirement_name") or "Evidence",
            "Transcript excerpt": excerpt or "No transcript evidence found",
            "Timestamp": timestamp,
            "Certainty": item.get("extraction_certainty", "—"),
            "Explanation": item.get("explanation") or item.get("warning") or "",
        })
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.caption("No matching transcript evidence was extracted.")


def _render_video_intelligence(data: dict):
    st.info(VIDEO_ANALYSIS_NOTE)
    if data.get("is_stale"):
        st.warning("This saved video analysis is stale because its transcript, source analyses, or analyzer version has changed. Generate it again to refresh.")
    analysis = data.get("analysis") or {}
    st.caption(
        f"Analysis version {data.get('analyzer_version', 'unknown')} · "
        f"Skill catalog {data.get('skill_catalog_version', 'unknown')} · "
        f"Created {data.get('created_at', '')}"
    )

    st.markdown("#### Extracted transcript evidence")
    categories = (
        ("Skills explicitly mentioned", "skills_explicitly_mentioned"),
        ("Technologies and tools", "technologies_and_tools"),
        ("Work experience claims", "relevant_work_experience"),
        ("Internship claims", "internship_experience"),
        ("Projects discussed", "projects_discussed"),
        ("Responsibilities", "responsibilities"),
        ("Achievements and outcomes", "achievements_and_outcomes"),
        ("Education and certifications", "education_and_certifications"),
        ("Domain knowledge", "domain_knowledge"),
        ("Problem-solving examples", "problem_solving_examples"),
        ("Technical project details stated", "technical_project_details_communicated"),
    )
    for label, key in categories:
        items = analysis.get(key) or []
        with st.expander(f"{label} ({len(items)})"):
            _video_evidence_table(items)

    relevance = analysis.get("job_relevance") or {}
    st.markdown("#### Job-relevant transcript evidence")
    for label, key in (("Mandatory requirements", "mandatory_requirements"), ("Preferred requirements", "preferred_requirements")):
        coverage = relevance.get(key) or {}
        identified = coverage.get("requirements_identified", 0)
        supported = coverage.get("requirements_with_transcript_evidence", 0)
        if coverage.get("coverage_available"):
            st.write(f"**{label}:** {identified} identified · {supported} with transcript evidence")
        else:
            st.write(f"**{label}:** unavailable; no explicitly classified requirements were found.")
        with st.expander(f"View {label.lower()} ({identified})"):
            _video_evidence_table(coverage.get("items") or [], label_key="requirement_name")
    for label, key in (
        ("Additional relevant skills", "additional_relevant_skills"),
        ("Relevant experience", "relevant_experience"),
        ("Relevant projects", "relevant_projects"),
        ("Unaddressed requirements", "unaddressed_requirements"),
        ("Mentioned but unclassified JD skills", "mentioned_requirements"),
    ):
        items = relevance.get(key) or []
        with st.expander(f"{label} ({len(items)})"):
            _video_evidence_table(items, label_key="requirement_name" if key in {"unaddressed_requirements", "mentioned_requirements"} else "information")

    consistency = analysis.get("resume_video_consistency") or {}
    st.markdown("#### Resume and video comparison")
    for label, key in (
        ("Skills in both", "skills_in_both"),
        ("Projects in both", "projects_in_both"),
        ("Experience in both", "experience_in_both"),
        ("Video-only claims", "video_only_claims"),
        ("Resume-only information", "resume_only_information"),
        ("Potential discrepancies to verify", "potential_discrepancies"),
    ):
        findings = consistency.get(key) or []
        with st.expander(f"{label} ({len(findings)})"):
            rows = [{
                "Information": item.get("information", ""),
                "Transcript evidence": " · ".join(ref.get("excerpt", "") for ref in item.get("transcript_evidence") or []),
                "Timestamps": ", ".join(_video_reference_time(ref) for ref in item.get("transcript_evidence") or []) or "—",
                "Resume evidence": " · ".join(item.get("resume_evidence") or []),
                "Explanation": item.get("explanation") or "",
            } for item in findings]
            if rows:
                st.dataframe(rows, hide_index=True, use_container_width=True)
            else:
                st.caption("No items in this category.")
    for warning in analysis.get("warnings") or []:
        st.warning(warning)
    for verification in analysis.get("verification_items") or []:
        st.info("Review: " + verification)


def _render_job_intelligence(data: dict):
    st.markdown("#### Structured job requirements")
    if data.get("is_stale"):
        st.warning("This saved job analysis predates the current analyzer or skill catalog. Reanalyze it before generating a current match.")
    versions = data.get("analysis_versions") or {}
    if versions:
        st.caption("Analysis versions: " + " · ".join(f"{key.replace('_', ' ')} {value}" for key, value in versions.items()))
    if data.get("summary"):
        st.write(data["summary"])
    for label, key in (("Required skills", "required_skills"), ("Preferred skills", "preferred_skills"), ("Other mentions", "mentioned_skills")):
        skills = data.get(key) or []
        if skills:
            st.markdown(f"**{label}:** " + ", ".join(skill["name"] for skill in skills))
    for label, key in (("Minimum experience", "minimum_experience"), ("Preferred experience", "preferred_experience")):
        value = data.get(key)
        if value:
            years = value.get("minimum_years")
            st.write(f"**{label}:** {years:g}+ years" if years is not None else f"**{label}:** See cited requirement.")
            st.caption(value.get("evidence", {}).get("text", ""))
    for label, key in (("Education", "education_requirements"), ("Certifications", "certifications"), ("Responsibilities", "responsibilities"), ("Domain knowledge", "domain_knowledge")):
        values = data.get(key) or []
        if values:
            st.markdown(f"**{label}**")
            for item in values:
                st.write(item.get("text", ""))
    if data.get("extraction_warnings"):
        for warning in data["extraction_warnings"]:
            st.warning(warning)


INTERVIEW_QUESTION_CATEGORY_LABELS = {
    "technical": "Technical",
    "conceptual": "Conceptual",
    "practical_problem_solving": "Practical and problem-solving",
    "project_based": "Project-based",
    "resume_specific": "Resume-specific",
    "behavioral_professional": "Professional experience",
}


def _render_interview_preparation(result: dict):
    st.success(f"Practice questions for {result.get('job_title', 'your applied job')}")
    for warning in result.get("warnings") or []:
        st.warning(warning)
    questions = result.get("questions") or []
    for category, label in INTERVIEW_QUESTION_CATEGORY_LABELS.items():
        category_questions = [item for item in questions if item.get("category") == category]
        if not category_questions:
            continue
        with st.expander(f"{label} ({len(category_questions)})", expanded=False):
            for index, item in enumerate(category_questions, 1):
                st.markdown(f"**{index}. {item.get('question', '')}**")
                st.caption(f"Difficulty: {item.get('difficulty', 'not specified').title()}")
                st.write(item.get("why_relevant", ""))
                with st.expander("Suggested answer guidance", expanded=False):
                    st.caption("Preparation guidance only; it is not a factual answer about you.")
                    st.write(item.get("answer_guidance", ""))
                for evidence in item.get("evidence") or []:
                    st.caption(
                        f"Evidence · {str(evidence.get('source_type', 'source')).replace('_', ' ').title()}"
                        f" · {evidence.get('section', 'professional evidence')}"
                    )
                    st.write(evidence.get("excerpt", ""))


def _candidate_interview_preparation(applications: list[dict], jobs: list[dict], token: str):
    st.subheader("Interview preparation")
    if not applications:
        st.info("Apply to a job to prepare for its interview.")
        return
    job_titles = {item.get("id"): item.get("title", "Applied job") for item in jobs}
    application_labels = {}
    for application in applications:
        job_id = application.get("job_id")
        title = job_titles.get(job_id) or f"Job #{job_id}"
        application_labels[application["id"]] = f"{title} · Application #{application['id']}"
    selected_id = st.selectbox(
        "Choose an applied job",
        options=list(application_labels),
        format_func=lambda application_id: application_labels[application_id],
        key="interview_preparation_application",
    )
    result_key = f"interview_preparation_{selected_id}"
    existing = st.session_state.get(result_key)
    button_label = "Regenerate questions" if existing else "Generate interview questions"
    if st.button(button_label, key=f"generate_interview_preparation_{selected_id}"):
        with st.spinner("Preparing evidence-based practice questions…"):
            response = api_request(
                "POST",
                f"/applications/{selected_id}/interview-preparation",
                token=token,
                timeout=60,
            )
        if response is None or response.status_code != 200:
            handle_api_failure(response, "Could not generate interview preparation questions.")
        else:
            try:
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
                    raise ValueError("invalid response")
            except (ValueError, TypeError, AttributeError):
                st.error("The interview preparation response was invalid. Please try again.")
            else:
                st.session_state[result_key] = payload
                st.rerun()
    if existing:
        _render_interview_preparation(existing)
    st.caption(
        "Questions use your resume and this job’s requirements. Suggested answers are preparation guidance, not facts; "
        "use your own accurate experience. Your preparation is private to your account and is not shown to recruiters."
    )


def candidate_dashboard(user: dict):
    token = st.session_state["access_token"]
    _dashboard_welcome(
        user.get("name", ""),
        "Candidate portal",
        "Manage your professional profile, explore roles, and prepare for your next conversation.",
    )

    with st.expander("Upload or replace your resume", expanded=False):
        uploaded = st.file_uploader("Resume PDF or DOCX", type=["pdf", "docx"], key="resume_upload")
        if uploaded is not None and st.button("Upload resume", key="upload_resume_button"):
            with st.spinner("Uploading and extracting your resume…"):
                response = api_request(
                    "POST",
                    "/resumes/upload",
                    token=token,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
            if response is None or response.status_code != 200:
                handle_api_failure(response, "Resume upload failed.")
            else:
                for key in list(st.session_state):
                    if key.startswith("resume_download_"):
                        st.session_state.pop(key, None)
                st.session_state["resume_metadata"] = response.json()
                st.success("Resume uploaded and text extracted.")
                st.rerun()

    resume_analysis_response = None
    resume_status = "Analysis not available"
    resume_status_detail = None
    has_resume = False
    resume_usable = False
    resume_apply_message = "Resume status could not be verified. Reload your profile before applying."
    resume = api_request("GET", f"/resumes/{user['id']}", token=token)
    if resume is not None and resume.status_code == 200:
        has_resume = True
        metadata = resume.json()
        st.markdown("#### Resume profile")
        st.caption(f"Current resume: {metadata['filename']} · uploaded {metadata['uploaded_at']}")
        resume_analysis_response = api_request("GET", f"/resumes/{user['id']}/analysis", token=token)
        resume_status, resume_status_detail = _analysis_status(resume_analysis_response)
        if resume_analysis_response is not None and resume_analysis_response.status_code == 200:
            # A successful analysis response confirms the stored document has
            # readable extracted text. Stale analysis is still usable for an
            # application; freshness affects downstream scores, not eligibility.
            resume_usable = True
        elif resume_analysis_response is not None and resume_analysis_response.status_code in {404, 422}:
            resume_apply_message = "This resume has no usable extracted text. Upload a readable PDF or DOCX before applying."
        else:
            resume_apply_message = "Resume usability could not be verified. Retry loading your resume before applying."
        if st.button("Reanalyse Resume", key="reanalyze_my_resume"):
            with st.spinner("Reanalysing your resume…"):
                response = api_request("POST", f"/resumes/{user['id']}/analysis/reanalyze", token=token)
            if response is None or response.status_code != 200:
                handle_api_failure(response, "Could not reanalyze your resume.")
            else:
                st.success("Resume reanalysis completed. Existing match, score, and video intelligence results were preserved; refresh them manually to update them.")
                resume_analysis_response = api_request("GET", f"/resumes/{user['id']}/analysis", token=token)
                resume_status, resume_status_detail = _analysis_status(resume_analysis_response)
                if response.status_code == 200:
                    _render_resume_intelligence(response.json())
        _display_analysis_status("Resume analysis", resume_status, resume_status_detail)
        if resume_status == "Analysis current" and resume_analysis_response is not None:
            try:
                resume_analysis = resume_analysis_response.json()
                skill_total = sum(len(group) for group in (resume_analysis.get("technical_skills") or {}).values())
                section_total = sum(bool(resume_analysis.get(key)) for key in ("professional_summary", "education", "work_experience", "technical_skills", "projects", "certifications"))
                profile_col1, profile_col2 = st.columns(2)
                profile_col1.metric("Technical skills identified", skill_total)
                profile_col2.metric("Resume sections found", f"{section_total}/6")
            except (ValueError, TypeError, AttributeError):
                st.info("Structured resume details are currently unavailable.")
        download_key = "resume_download_me"
        if st.button("Load my resume", key="load_my_resume"):
            file_response = api_request("GET", f"/resumes/{user['id']}/file", token=token, timeout=30)
            if file_response is not None and file_response.status_code == 200:
                st.session_state[download_key] = file_response.content
                st.session_state[download_key + "_mime"] = file_response.headers.get(
                    "content-type", "application/octet-stream"
                )
            else:
                handle_api_failure(file_response, "Could not load your resume.")
        if download_key in st.session_state:
            extension = ".docx" if "wordprocessingml" in st.session_state.get(
                download_key + "_mime", ""
            ) else ".pdf"
            st.download_button(
                "Download my resume",
                data=st.session_state[download_key],
                file_name=f"my_resume{extension}",
                mime=st.session_state.get(download_key + "_mime", "application/octet-stream"),
                key="download_my_resume",
            )
        if st.button("Show extracted resume information", key="show_resume_intelligence"):
            response = resume_analysis_response
            if response is None or response.status_code != 200:
                handle_api_failure(response, "Could not load extracted resume information.")
            else:
                _render_resume_intelligence(response.json())
    elif resume is not None and resume.status_code == 404:
        resume_apply_message = "Upload a readable resume before applying to a job."
        st.info("Upload a resume before applying to a job.")
    elif resume is None or resume.status_code != 200:
        handle_api_failure(resume, "Could not load your resume profile.")

    profile_checks = [
        bool(user.get("name") and user.get("email")),
        has_resume,
        resume_status == "Analysis current",
    ]
    profile_completion = round(sum(profile_checks) / len(profile_checks) * 100)
    st.markdown("#### Profile setup")
    st.progress(profile_completion / 100)
    st.caption(
        f"{profile_completion}% complete · Account details {'✓' if profile_checks[0] else '○'} · "
        f"Resume {'✓' if profile_checks[1] else '○'} · Current resume analysis {'✓' if profile_checks[2] else '○'}"
    )

    jobs_response = api_request("GET", "/jobs", token=token)
    if jobs_response is None or jobs_response.status_code != 200:
        handle_api_failure(jobs_response, "Could not load available jobs.")
        return
    jobs = jobs_response.json()
    applications_response = api_request("GET", "/applications", token=token)
    if applications_response is None or applications_response.status_code != 200:
        handle_api_failure(applications_response, "Could not load your applications.")
        return
    applications = applications_response.json()
    applied_job_ids = {item.get("job_id") for item in applications}
    st.subheader("Explore roles")
    st.caption("Current recruiter-published openings. IntelliHire does not currently personalize or rank this job list for candidates.")
    if not jobs:
        st.info("No job openings are available right now.")
    for job in jobs:
        with st.container(border=True):
            st.markdown(f"### {job['title']}")
            st.caption(f"{job.get('location') or 'Location not specified'} · Job #{job['id']}")
            st.write(job["description"])
            if job["id"] in applied_job_ids:
                st.button("Already Applied", key=f"apply_{job['id']}", disabled=True)
            elif not resume_usable:
                st.button("Apply", key=f"apply_{job['id']}", disabled=True)
                st.caption(resume_apply_message)
            elif st.button("Apply", key=f"apply_{job['id']}"):
                with st.spinner("Submitting your application…"):
                    response = api_request(
                        "POST", "/applications", token=token, json={"job_id": job["id"]}
                    )
                if response is None or response.status_code != 200:
                    handle_api_failure(response, "Application submission failed.")
                else:
                    st.success("Application submitted.")
                    st.rerun()

    st.subheader("My applications")
    application_statuses = [str(item.get("status", "")).casefold() for item in applications]
    shortlisted_count = sum(status == "shortlisted" for status in application_statuses)
    interview_count = sum(status in {"interview", "interviewing", "interview_scheduled"} for status in application_statuses)
    pending_count = sum(status in {"applied", "reviewing", "pending", "submitted"} for status in application_statuses)
    _dashboard_metrics([
        ("Applications", len(applications), "Applications submitted to jobs"),
        ("Shortlisted", shortlisted_count, "Applications marked shortlisted"),
        ("Interviews", interview_count, "Interview-stage statuses recorded"),
        ("Pending", pending_count, "Applications awaiting a later status"),
    ])
    st.caption("Interview counts reflect application statuses recorded by the platform; separate interview scheduling is not available.")
    if not applications:
        st.info("You have not applied to any jobs yet.")
    _candidate_interview_preparation(applications, jobs, token)
    job_titles = {job.get("id"): job.get("title", "Applied job") for job in jobs}
    for application in applications:
        with st.container(border=True):
            job_title = job_titles.get(application.get("job_id"), f"Job #{application.get('job_id', '—')}")
            st.markdown(f"### {job_title}")
            _status_pill(application.get("status", "unknown"))
            st.caption(f"Applied: {application['applied_at']}")
            with st.expander("Resume score for this application", expanded=False):
                # Load from the API on demand instead of retaining a score that
                # may have become stale after a resume or JD reanalysis.
                candidate_score_data = None
                load_column, calculate_column = st.columns(2)
                if load_column.button("Load / refresh saved score", key=f"load_candidate_score_{application['id']}"):
                    with st.spinner("Loading saved resume score…"):
                        candidate_score_response = api_request("GET", f"/applications/{application['id']}/score", token=token)
                    if candidate_score_response is not None and candidate_score_response.status_code == 200:
                        try:
                            candidate_score_data = candidate_score_response.json()
                        except (ValueError, TypeError, AttributeError):
                            st.error("The saved score response was invalid.")
                    elif candidate_score_response is not None and candidate_score_response.status_code == 404:
                        st.info("No saved resume score is available for this application yet. Calculate one below.")
                    else:
                        handle_api_failure(candidate_score_response, "Could not load the saved resume score.")
                if calculate_column.button("Calculate / refresh score", key=f"calculate_candidate_score_{application['id']}"):
                    with st.spinner("Calculating an evidence-based resume score for this application…"):
                        candidate_score_response = api_request(
                            "POST", f"/applications/{application['id']}/score", token=token, timeout=60
                        )
                    if candidate_score_response is not None and candidate_score_response.status_code == 200:
                        try:
                            candidate_score_data = candidate_score_response.json()
                        except (ValueError, TypeError, AttributeError):
                            st.error("The score calculation response was invalid.")
                    else:
                        handle_api_failure(candidate_score_response, "Could not calculate the resume score.")
                if candidate_score_data:
                    if candidate_score_data.get("is_stale"):
                        st.warning("This saved resume score is outdated and is not shown as current. Reanalyse your resume if needed, then calculate again after the job analysis is current.")
                    else:
                        score_columns = st.columns(3)
                        for column, label, key in (
                            (score_columns[0], "ATS resume score", "ats_score"),
                            (score_columns[1], "Semantic similarity", "semantic_similarity_score"),
                            (score_columns[2], "Detailed resume–job score", "overall_score"),
                        ):
                            value = candidate_score_data.get(key)
                            column.metric(label, _format_score(value))
                            if value is not None:
                                column.progress(max(0.0, min(1.0, float(value) / 100)))
                        st.caption(
                            "This detailed score combines ATS, semantic similarity, skill coverage, and relevant experience. "
                            "Recruiter ranking uses a separate unified evaluation combining resume evidence with available video evidence. "
                            "Neither score is a hiring probability or decision."
                        )
            with st.expander("Video introduction", expanded=False):
                st.info(VIDEO_ANALYSIS_NOTE)
                st.caption("Upload MP4 or MOV · maximum duration 5 minutes · maximum file size 100 MiB by default.")
                current_video = api_request("GET", f"/applications/{application['id']}/video", token=token)
                if current_video is not None and current_video.status_code == 200:
                    video_metadata = current_video.json()
                    transcript_data = None
                    if video_metadata.get("status") == "completed":
                        transcript_response = api_request("GET", f"/applications/{application['id']}/video/transcript", token=token)
                        if transcript_response is not None and transcript_response.status_code == 200:
                            transcript_data = transcript_response.json()
                    _render_video_introduction_metadata(video_metadata, transcript=transcript_data)
                    replacement_label = "Replace video introduction"
                elif current_video is not None and current_video.status_code == 404:
                    st.info("No video introduction has been uploaded for this application.")
                    video_metadata = None
                    replacement_label = "Upload video introduction"
                else:
                    handle_api_failure(current_video, "Could not load your video introduction.")
                    video_metadata = None
                    replacement_label = "Upload video introduction"

                uploaded_video = st.file_uploader(
                    "Choose an MP4 or MOV video",
                    type=["mp4", "mov"],
                    key=f"video_upload_{application['id']}",
                )
                if uploaded_video is not None and st.button(replacement_label, key=f"video_upload_button_{application['id']}"):
                    uploaded_video.seek(0)
                    mime_type = uploaded_video.type or ("video/quicktime" if uploaded_video.name.lower().endswith(".mov") else "video/mp4")
                    with st.spinner("Uploading and validating your video…"):
                        upload_response = api_request(
                            "POST",
                            f"/applications/{application['id']}/video",
                            token=token,
                            files={"file": (uploaded_video.name, uploaded_video, mime_type)},
                            timeout=300,
                        )
                    if upload_response is None or upload_response.status_code not in {200, 201}:
                        handle_api_failure(upload_response, "Video upload failed.")
                    else:
                        st.success("Video uploaded and validated. Its previous version remains retained privately.")
                        st.rerun()

                if video_metadata is not None and video_metadata.get("status") != "completed":
                    if st.button("Process video and create transcript", key=f"video_process_{application['id']}"):
                        with st.spinner("Extracting audio and transcribing locally. This may take a few minutes…"):
                            process_response = api_request(
                                "POST",
                                f"/applications/{application['id']}/video/process",
                                token=token,
                                timeout=600,
                            )
                        if process_response is None or process_response.status_code != 200:
                            handle_api_failure(process_response, "Video transcription failed.")
                        else:
                            st.success("Transcript generated.")
                            _render_video_introduction_metadata(process_response.json(), transcript=process_response.json())
                if video_metadata is not None and st.button("Remove active video", key=f"video_delete_{application['id']}"):
                    delete_response = api_request("DELETE", f"/applications/{application['id']}/video", token=token)
                    if delete_response is None or delete_response.status_code != 204:
                        handle_api_failure(delete_response, "Could not remove the active video.")
                    else:
                        st.success("The active video was removed from your application. Retained records remain private.")
                        st.rerun()


def main():
    if st.session_state.pop("_clear_auth_form_inputs", False):
        for key in (
            "login_password",
            "register_password",
            "register_password_confirm",
            "setup_token",
            "setup_password",
            "setup_password_confirm",
        ):
            st.session_state.pop(key, None)
    token = st.session_state.get("access_token")
    if not token:
        if st.session_state.get("public_view") == "auth":
            login_screen()
        else:
            landing_page()
        return

    user = fetch_current_user()
    if user is None:
        return
    dashboard_sidebar(user)
    if user["role"] == "recruiter":
        recruiter_dashboard(user)
    elif user["role"] == "candidate":
        candidate_dashboard(user)
    else:
        clear_auth_state()
        st.error("This account does not have an enabled IntelliHire role.")
        st.rerun()


main()
