from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.9,
)

# UI
st.set_page_config(page_title="Chat Bot", page_icon="🤖")
st.title("🤖 Chat Bot")

# Behaviour selection
behaviour = st.sidebar.selectbox(
    "Choose Agent Behaviour",
    [
        "Funny",
        "Sad",
        "Angry",
        "Friendly",
        "Professional",
        "Motivational"
    ]
)

system_prompts = {
    "Funny": "You are a funny AI agent.",
    "Sad": "You are a sad AI agent who responds in a gloomy tone.",
    "Angry": "You are an angry AI agent who responds aggressively but remains helpful.",
    "Friendly": "You are a friendly AI assistant.",
    "Professional": "You are a professional AI assistant.",
    "Motivational": "You are a motivational coach."
}

# Initialize or reset chat when behaviour changes
if (
    "messages" not in st.session_state
    or st.session_state.get("behaviour") != behaviour
):
    st.session_state.behaviour = behaviour
    st.session_state.messages = [
        SystemMessage(content=system_prompts[behaviour])
    ]

# Display previous conversation
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

prompt = st.chat_input("you:")

if prompt:
    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    response = model.invoke(st.session_state.messages)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    st.rerun()