import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

if __name__ == "__main__":
    response = llm.invoke("Say hello in 5 words or less!")
    print("Gemini says:", response.content)
