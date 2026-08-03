from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, SystemMessage ,HumanMessage


model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.9,
)
messages=[
    SystemMessage("your a funny AI agent")
]
print("-------------------welcome type 0 to exit")
while(True):
   
    prompt=input("you: ")
    messages.append(HumanMessage(content=prompt))
    if prompt=="0":
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot:",response.content)
print(messages)