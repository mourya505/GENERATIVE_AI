from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.9,
)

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

print("Paste your paragraph. Type END on a new line when finished:")

lines = []
while True:
    line = input()
    if line == "END":
        break
    lines.append(line)

para = "\n".join(lines)

formatted_prompt = prompt.format(paragraph=para)

print("PROMPT BEING SENT:")
print(formatted_prompt)

response = model.invoke(formatted_prompt)

print(response.content)