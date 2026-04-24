import os
from typing import TypedDict, List, Any, Literal

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

load_dotenv()


class RAGState(TypedDict):
    question: str
    intent: str
    documents: List[Document]
    answer: str
    vector_store: Any


def get_llm():
    """
    Gemini LLM for routing and final answer generation.
    """

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found. Please add it in your .env file.")

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1
    )


def route_question(state: RAGState):
    """
    Decision node.
    It decides what type of question the user asked.
    """

    question = state["question"].lower().strip()

    summary_keywords = [
        "summarize",
        "summary",
        "whole video",
        "whole thing",
        "full video",
        "main idea",
        "main points",
        "overview",
        "brief",
        "explain the video",
        "what is this video about",
        "video about"
    ]

    detailed_keywords = [
        "explain",
        "details",
        "step by step",
        "how",
        "why",
        "describe",
        "deeply",
        "in detail"
    ]

    if any(keyword in question for keyword in summary_keywords):
        intent = "summary"
    elif any(keyword in question for keyword in detailed_keywords):
        intent = "detailed"
    else:
        intent = "specific"

    return {
        **state,
        "intent": intent
    }


def retrieve_for_qa(state: RAGState):
    """
    For specific questions, retrieve only the most relevant chunks.
    """

    question = state["question"]
    vector_store = state["vector_store"]

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    documents = retriever.invoke(question)

    return {
        **state,
        "documents": documents
    }


def retrieve_for_detailed(state: RAGState):
    """
    For detailed/explanation questions, retrieve more chunks.
    """

    question = state["question"]
    vector_store = state["vector_store"]

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,
            "fetch_k": 20,
            "lambda_mult": 0.6
        }
    )

    documents = retriever.invoke(question)

    return {
        **state,
        "documents": documents
    }


def retrieve_for_summary(state: RAGState):
    """
    For summary questions, retrieve broader video context.
    This avoids giving summary from only 3-4 chunks.
    """

    question = state["question"]
    vector_store = state["vector_store"]

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 12,
            "fetch_k": 30,
            "lambda_mult": 0.4
        }
    )

    documents = retriever.invoke(question)

    return {
        **state,
        "documents": documents
    }


def decide_next_node(state: RAGState) -> Literal["summary", "detailed", "specific"]:
    """
    Conditional edge function.
    """

    intent = state["intent"]

    if intent == "summary":
        return "summary"

    if intent == "detailed":
        return "detailed"

    return "specific"


def generate_answer(state: RAGState):
    """
    Generate final answer based on intent and retrieved documents.
    """

    llm = get_llm()

    question = state["question"]
    intent = state["intent"]
    documents = state["documents"]

    context = "\n\n".join(
        [
            f"Chunk {index + 1}:\n{doc.page_content}"
            for index, doc in enumerate(documents)
        ]
    )

    if intent == "summary":
        instruction = """
The user is asking for a summary or overview of the whole video.

Rules:
- Give a clear overall summary.
- Mention the main topic first.
- Then give 4-6 key points.
- Do not focus on only one small detail.
- If the transcript context is incomplete, say that this is based on the available transcript chunks.
"""
    elif intent == "detailed":
        instruction = """
The user is asking for a detailed explanation.

Rules:
- Explain step by step.
- Use only the transcript context.
- Organize the answer with clear headings or bullet points.
- Do not invent anything outside the transcript.
"""
    else:
        instruction = """
The user is asking a specific question.

Rules:
- Answer directly.
- Use only the relevant transcript context.
- Keep the answer focused.
- If the answer is not found in the context, say:
  "I could not find this information in the video transcript."
"""

    prompt = f"""
You are a YouTube video RAG assistant.

Your task:
Answer the user's question using only the provided YouTube transcript context.

Important:
- Do not make up information.
- Do not use outside knowledge.
- Do not return random fragments.
- Write naturally and clearly.
- If the transcript does not contain enough information, say that clearly.

User intent:
{intent}

Instruction:
{instruction}

YouTube transcript context:
{context}

User question:
{question}

Final answer:
"""

    response = llm.invoke(prompt)

    return {
        **state,
        "answer": response.content
    }


def build_rag_graph():
    """
    LangGraph RAG workflow with routing.
    """

    graph = StateGraph(RAGState)

    graph.add_node("route_question", route_question)
    graph.add_node("retrieve_for_qa", retrieve_for_qa)
    graph.add_node("retrieve_for_detailed", retrieve_for_detailed)
    graph.add_node("retrieve_for_summary", retrieve_for_summary)
    graph.add_node("generate_answer", generate_answer)

    graph.set_entry_point("route_question")

    graph.add_conditional_edges(
        "route_question",
        decide_next_node,
        {
            "summary": "retrieve_for_summary",
            "detailed": "retrieve_for_detailed",
            "specific": "retrieve_for_qa"
        }
    )

    graph.add_edge("retrieve_for_qa", "generate_answer")
    graph.add_edge("retrieve_for_detailed", "generate_answer")
    graph.add_edge("retrieve_for_summary", "generate_answer")

    graph.add_edge("generate_answer", END)

    return graph.compile()