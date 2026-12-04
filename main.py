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

def _extract_text(content) -> str:
    """Return plain text from either a string or a LangChain content-block list."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type", "text") == "text"
        ]
        return "".join(parts).strip()
    return str(content).strip()

def generate_node(state: GraphState):
    prompt = (
        f"Relevant past conversation and uploaded documents:\n{state['context']}\n\n"
        "Use this context if helpful to answer the user naturally."
    )
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=state["user_input"])
    ]
    res = llm.invoke(messages)
    return {"response": _extract_text(res.content)}

def save_node(state: GraphState):
    save_message("User", state["user_input"])
    save_message("Assistant", state["response"])
    return state

builder = StateGraph(GraphState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)
builder.add_node("save", save_node)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "save")
builder.add_edge("save", END)

graph = builder.compile()

if __name__ == "__main__":
    print("Chat started! Type 'exit' to quit.\n")
    while True:
        user_msg = input("You: ")
        if user_msg.strip().lower() in ["exit", "quit"]:
            break
        result = graph.invoke({"user_input": user_msg})
        print(f"AI: {result['response']}\n")
