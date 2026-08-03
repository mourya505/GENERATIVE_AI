from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
data=PyPDFLoader("Ragproject/documentloader/deep-learning-material-dept-ece-ase-blr-1.pdf")
docs=data.load()
splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunk=splitter.split_documents(docs)
embedding_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store=Chroma.from_documents(
    documents=chunk,
    embedding=embedding_model,
    persist_directory="chroma_db"
)