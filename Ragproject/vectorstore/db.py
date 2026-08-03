from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    Document(page_content="hello this genai"),
    Document(page_content="hello ur github"),
    Document(page_content="and u all are beautiful")
]

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="chroma-db"
)
result=vectorstore.similarity_search("who is beautiful")
for r in result :
    print(r.page_content)
retriver=vectorstore.as_retriever()
docs=retriver.invoke("whos this")
for r in docs:
    print(r.page_content)


