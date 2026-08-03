from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# ------------------- Page Config -------------------
st.set_page_config(
    page_title="Info Extractor",
    page_icon="📄",
    layout="wide"
)

# ------------------- Custom CSS -------------------
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 3rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.subtitle {
    text-align: center;
    color: #9CA3AF;
    margin-bottom: 2rem;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #1E293B;
    border: 1px solid #334155;
}

.stButton > button {
    width: 100%;
    height: 3rem;
    border-radius: 12px;
    font-size: 18px;
    font-weight: 600;
}

textarea {
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------- Model -------------------
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.9,
)

# ------------------- Prompt -------------------
prompt = PromptTemplate(
    template="""
You are an expert information extraction assistant.

Analyze the paragraph carefully and extract all meaningful information.

Paragraph:
{paragraph}

Extract:
- Title
- Category
- Genre
- Release Year
- Director/Author
- Cast/Key People
- Plot
- Highlights
- Ratings
- Keywords
- Interesting Facts
- One-Line Summary
- Detailed Summary
""",
    input_variables=["paragraph"]
)

# ------------------- Header -------------------
st.markdown(
    "<div class='title'>📄 Information Extractor</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Extract key insights, entities, highlights and summaries from any paragraph.</div>",
    unsafe_allow_html=True
)

# ------------------- Input -------------------
paragraph = st.text_area(
    "Paste your paragraph below",
    height=250,
    placeholder="Enter or paste any paragraph here..."
)

# ------------------- Button -------------------
if st.button("🚀 Extract Information"):
    if paragraph.strip():

        with st.spinner("Analyzing content..."):

            formatted_prompt = prompt.format(
                paragraph=paragraph
            )

            response = model.invoke(
                formatted_prompt
            )

        st.markdown("### 📋 Extracted Information")

        st.markdown(
            f"""
            <div class="result-box">
                <span style="color:white;">
                    {response.content.replace(chr(10), '<br>')}
                </span>
            </div>
         """,
    unsafe_allow_html=True
        )

    else:
        st.warning("⚠️ Please enter a paragraph first.")