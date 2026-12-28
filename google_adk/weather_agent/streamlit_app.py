
import asyncio
import uuid
import streamlit as st

from weather_agent.agent import (
    ask,
    runner,
    session_service,
    APP_NAME,
    USER_ID,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Cloudy | Weather AI",
    page_icon="☁️",
    layout="centered"
)


# --------------------------------------------------
# CUSTOM PASTEL WEATHER THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */

.stApp {
    background: linear-gradient(
        135deg,
        #eaf5ff 0%,
        #f2edff 50%,
        #fff5e9 100%
    );
    color: #40546b !important;
}

/* General text visibility */

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp [data-testid="stMarkdownContainer"] {
    color: #40546b !important;
}

/* Header */

header {
    background: transparent !important;
}

.block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Hero section */

.hero {
    background: linear-gradient(
        120deg,
        #d7ebff,
        #e8e0ff,
        #fff0d9
    );
    padding: 32px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid #ffffff;
    margin-bottom: 25px;
}

.hero h1 {
    color: #405b80 !important;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #627995 !important;
    font-size: 16px;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.88) !important;
    border-radius: 18px;
    border: 1px solid #ffffff;
    padding: 12px;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] li {
    color: #40546b !important;
}

/* Chat input */

[data-testid="stChatInput"] textarea {
    background-color: #ffffff !important;
    color: #40546b !important;
    border-radius: 15px;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #8295aa !important;
    opacity: 1;
}

/* Buttons */

.stButton button {
    background: #a9c9ed !important;
    color: #304b6c !important;
    border: none;
    border-radius: 14px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton button:hover {
    background: #c5b9ed !important;
    color: #40546b !important;
}

/* Headings */

h2, h3 {
    color: #526c91 !important;
}

/* Footer */

.caption {
    color: #71839a !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "session_created" not in st.session_state:
    st.session_state.session_created = False


# --------------------------------------------------
# CREATE ADK SESSION
# --------------------------------------------------

if not st.session_state.session_created:

    asyncio.run(
        session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=st.session_state.session_id
        )
    )

    st.session_state.session_created = True


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>☁️ Cloudy</h1>
    <p>Your little AI weather companion</p>
    <p>Ask about the weather anywhere in the world.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# WELCOME MESSAGE
# --------------------------------------------------

if not st.session_state.messages:

    welcome_message = (
        "Hey there! ☁️ Welcome to Cloudy!\n\n"
        "Where would you like to check the weather today?"
    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": welcome_message
    })


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

user_query = st.chat_input(
    "Ask me about the weather... 🌤️"
)


if user_query:

    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):

        with st.spinner("☁️ Checking the weather..."):

            try:

                response = asyncio.run(
                    ask(
                        runner,
                        USER_ID,
                        st.session_state.session_id,
                        user_query
                    )
                )

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")


# --------------------------------------------------
# CLEAR CHAT
# --------------------------------------------------

st.divider()

if st.button("🧹 Clear conversation"):

    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.session_created = False

    st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
