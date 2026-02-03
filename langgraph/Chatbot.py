from typing import TypedDict, List, Union, Optional, Annotated
from langchain_core.messages import BaseMessage,HumanMessage,SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
import csv

document_content = "" 

class AgentState(TypedDict):
    user_input: str
    route: Optional[str]
    response: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]

llm = ChatOpenAI(
base_url="http://localhost:1234/v1",
api_key="lm-studio", 
temperature=0
)

SYSTEM_PROMPT = "Bạn là trợ lý AI. Luôn trả lời bằng tiếng Việt, ngắn gọn và lịch sự."

def rag_node(state: AgentState) -> AgentState:
    user_input = state["user_input"]

    result = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state.get("messages", []),
        HumanMessage(content=user_input)
    ])

    return {
        **state,
        "response": result.content,
        "messages": [
            HumanMessage(content=user_input),
            AIMessage(content=result.content)
        ]
    }

def router_node(state: AgentState) -> AgentState:
    """This node will differentiate between simple greetings and small talk where more complex questions are related"""
    text = state["user_input"].lower().strip()

    greetings = {
        "chào", "chào bạn", "xin chào", "chào nhé",
        "chào buổi sáng", "chào buổi trưa", "chào buổi chiều", "chào buổi tối"
    }

    small_talk_keywords = {
        "bạn khỏe không", "bạn thế nào", "dạo này thế nào",
        "có gì mới", "sao rồi", "bạn là ai", "tên bạn là gì"
    }

    route = "rag"  # default

    if any(g in text for g in greetings):
        route = "greeting"
    elif any(s in text for s in small_talk_keywords):
        route = "small_talk"

    return {
        **state,
        "route": route
    }

def greeting_node(state: AgentState) -> AgentState:
    """Handles simple greeting messages."""
    response = "Chào bạn! Mình có thể giúp gì cho bạn?"
    return {
        **state,
        "response": response,
        "messages": [
            HumanMessage(content=state["user_input"]),
            AIMessage(content=response)
        ]
    }

def load_small_talk(csv_path="small_talk.csv"):
    qa = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)

        if not header:
            return qa

        # Handle cases where the header is quoted as a single field, e.g. "question,answer"
        if len(header) == 1 and "," in header[0]:
            header = [h.strip() for h in header[0].split(",")]

        header_lower = [h.strip().lower() for h in header]

        try:
            q_idx = header_lower.index("question")
            a_idx = header_lower.index("answer")
        except ValueError:
            return qa

        for row in reader:
            if not row:
                continue
            if len(row) == 1 and "," in row[0]:
                row = [c.strip() for c in row[0].split(",", 1)]
            if len(row) <= max(q_idx, a_idx):
                continue
            question = row[q_idx].strip().lower()
            answer = row[a_idx].strip()
            if question:
                qa[question] = answer
    return qa

SMALL_TALK_DB = load_small_talk()

def small_talk_node(state: AgentState) -> AgentState:
    text = state["user_input"].lower().strip()

    response = SMALL_TALK_DB.get(
        text,
        "Mình chưa có câu trả lời cho câu này."
    )

    return {
        **state,
        "response": response,
        "messages": [
            HumanMessage(content=state["user_input"]),
            AIMessage(content=response)
        ]
    }

def route_decision(state: AgentState) -> str:
    return state["route"]

graph = StateGraph(AgentState)

graph.add_node("router", router_node)
graph.add_node("greeting", greeting_node)
graph.add_node("small_talk", small_talk_node)
graph.add_node("rag", rag_node)  # your main agent

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    route_decision,
    {
        "greeting": "greeting",
        "small_talk": "small_talk",
        "rag": "rag"
    }
)

graph.add_edge("greeting", END)
graph.add_edge("small_talk", END)
graph.add_edge("rag", END)

app = graph.compile()

if __name__ == "__main__":
    print("Chatbot ready. Type 'exit' to quit.")
    state: AgentState = {"user_input": "", "route": None, "response": None, "messages": []}
    while True:
        user_input = input("> ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        state["user_input"] = user_input
        result = app.invoke(state)
        state = result
        print(result.get("response", ""))