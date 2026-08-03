import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import shutil
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="RAG Book Assistant")

st.title("📚 RAG Book Assistant")
st.write("Upload a PDF and ask questions from the document")

uploaded_file = st.file_uploader("Upload a PDF book", type="pdf")

PERSIST_DIR = "chroma_db"

if uploaded_file:

    # Use getvalue() instead of read() — safe across Streamlit reruns.
    file_bytes = uploaded_file.getvalue()

    # Hash the file so a new PDF gets a fresh collection instead of
    # mixing with whatever was embedded before.
    file_hash = hashlib.md5(file_bytes).hexdigest()[:10]
    collection_name = f"doc_{file_hash}"

    # Track which file is currently "active" in this session.
    if st.session_state.get("current_file_hash") != file_hash:
        st.session_state["current_file_hash"] = file_hash
        st.session_state["vectorstore_ready"] = False

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        file_path = tmp_file.name

    st.success("PDF uploaded successfully!")

    if st.button("Create Vector Database"):

        with st.spinner("Processing document..."):

            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()

                if not docs:
                    st.error("No text could be extracted from this PDF (it may be scanned/image-only).")
                else:
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )
                    chunks = splitter.split_documents(docs)

                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2"
                    )

                    # Fresh collection per document — old PDFs won't
                    # bleed into new answers.
                    vectorstore = Chroma(
                        persist_directory=PERSIST_DIR,
                        embedding_function=embeddings,
                        collection_name=collection_name,
                    )

                    # Embed in batches instead of all at once — for a
                    # 20-30MB PDF this can be 1000+ chunks, and doing
                    # it in one call is what makes this look "stuck"
                    # (and can OOM on low-memory hosting like
                    # Streamlit Community Cloud).
                    batch_size = 50
                    progress_bar = st.progress(0, text="Embedding chunks...")

                    for i in range(0, len(chunks), batch_size):
                        batch = chunks[i:i + batch_size]
                        vectorstore.add_documents(batch)
                        done = min(i + batch_size, len(chunks))
                        progress_bar.progress(
                            done / len(chunks),
                            text=f"Embedding chunks... {done}/{len(chunks)}"
                        )

                    progress_bar.empty()

                    st.session_state["vectorstore_ready"] = True
                    st.session_state["collection_name"] = collection_name

                    st.success(f"Vector database created! ({len(chunks)} chunks indexed)")

            except Exception as e:
                st.error(f"Failed to process PDF: {e}")
            finally:
                os.unlink(file_path)

if st.session_state.get("vectorstore_ready"):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=st.session_state["collection_name"],
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    llm = ChatGroq(model="openai/gpt-oss-120b")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
            ),
            (
                "human",
                """Context:
{context}

Question:
{question}
"""
            )
        ]
    )

    st.divider()
    st.subheader("Ask Questions From the Book")

    query = st.text_input("Enter your question")

    if query:
        docs = retriever.invoke(query)

        if not docs:
            st.write("### AI Answer")
            st.write("I could not find the answer in the document.")
        else:
            context = "\n\n".join([doc.page_content for doc in docs])

            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            response = llm.invoke(final_prompt)

            st.write("### AI Answer")
            st.write(response.content)

            with st.expander("Retrieved chunks (for debugging)"):
                for i, d in enumerate(docs):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.write(d.page_content[:500])