from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough
model=ChatGroq(model="openai/gpt-oss-120b")
parser=StrOutputParser()
code_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","your an code generator assistant"),
        ("human","generate code for this{code}")
    ]
)
explain_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","you are an help ful agent who explains code"),
        ("human","explain the code provided{code}")
    ]
)
cd=code_prompt | model | parser
seq2=RunnableParallel(
    {
        "code":RunnablePassthrough(),
        "explanation":explain_prompt | model | parser
    }
)
chain=cd | seq2
response=chain.invoke({"code":"palindrome"})
print(response["code"])
print(response["explanation"])
