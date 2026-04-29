from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-4o', temperature=0.5, max_completion_tokens=100)

result = model.invoke("What is The Capital of India?")

print(result.content)