from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
embedding_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_stores=Chroma(
    embedding_function=embedding_model,
    persist_directory="chroma_db"
    )
retriever=vector_stores.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)
llm=ChatGroq(
    model="openai/gpt-oss-120b"
)
prompt = ChatPromptTemplate.from_messages(
[
    (
        "system",
        """
        You are a helpful AI assistant.

        Use only the provided context to answer the question.

        If the answer is not present in the context,
        say:
        "I could not find the answer in the document."
        """
    ),

    (
        "human",
        """
        Context:
        {context}

        Question:
        {question}
        """
    )
]
)
print("Rag system created")
print("press 0 to exit")
while(True):
    query=input("you:")
    if query==0:
        break
    docs=retriever.invoke(query)
    context="".join([doc.page_content for doc in docs])
    final_prompt=prompt.invoke({
        "context":context,
        "question":query
    })
    response=llm.invoke(final_prompt)
    print(f"\n AI:{response.content}")