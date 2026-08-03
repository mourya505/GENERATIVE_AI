from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# ------------------ UI ------------------

st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.main-title{
    text-align:center;
    font-size:3rem;
    font-weight:bold;
    margin-bottom:0.5rem;
}

.sub-title{
    text-align:center;
    color:gray;
    margin-bottom:2rem;
}

.output-box{
    padding:20px;
    border-radius:12px;
    border:1px solid #444;
    background-color:#1e1e1e;
    color:white;
    white-space:pre-wrap;
    font-family:monospace;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🎬 Movie Information Extractor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Paste a movie paragraph and extract structured information</div>',
    unsafe_allow_html=True
)

# ------------------ Original Code ------------------

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.9,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Extract movie information from the paragraph.

        {format_instruction}
        """
    ),
    (
        "human",
        "{paragraph}"
    )
])

para = st.text_area(
    "Enter Movie Paragraph",
    height=250,
    placeholder="Paste your movie paragraph here..."
)

if st.button("Extract Information", use_container_width=True):

    if para.strip():

        final_prompt = prompt.invoke({
            "paragraph": para,
            "format_instruction": parser.get_format_instructions()
        })

        with st.spinner("Extracting information..."):
            response = model.invoke(final_prompt)

        st.markdown("### Output")

        st.markdown(
            f"""
            <div class="output-box">
            {response.content}
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning("Please enter a paragraph.")