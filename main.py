import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from memory import retrieve_context, save_message

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

class GraphState(TypedDict):
    user_input: str
    context: str
    response: str

def retrieve_node(state: GraphState):
    context = retrieve_context(state["user_input"])
    return {"context": context}

def generate_node(state: GraphState):
    prompt = f"Relevant past conversation:\n{state['context']}\n\nUse this context if helpful to answer the user naturally."
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=state["user_input"])
    ]

    def save_node(state: GraphState):
    save_message("User", state["user_input"])
    save_message("Assistant", state["response"])
    return state

    res = llm.invoke(messages)
    return {"response": res.content}
