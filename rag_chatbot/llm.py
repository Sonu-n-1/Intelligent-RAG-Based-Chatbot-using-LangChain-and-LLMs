"""LLM backends behind one factory: Ollama (local), Groq, OpenAI, Gemini, plus an offline fake."""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from .config import Settings
from .utils import import_attr, require_env


def _offline_demo_llm() -> Runnable:
    """Tiny extractive stand-in so the pipeline runs with zero setup (demo/tests only)."""

    def _respond(prompt_value) -> AIMessage:
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        # Query-rewriting prompt -> return the follow-up question unchanged.
        m = re.search(r"Follow-up question:\s*(.+?)\s*\n\s*Standalone question:", text, re.S)
        if m and "<context>" not in text:
            return AIMessage(content=m.group(1).strip())
        # Answer prompt -> quote the best retrieved passage.
        m = re.search(r"<context>\s*\[1\]\s*\(source: ([^)]*)\)\s*(.*?)(?:\n\n\[2\]|</context>)", text, re.S)
        if not m:
            return AIMessage(content="I don't have enough information in the knowledge base to answer that.")
        source, body = m.group(1), " ".join(m.group(2).split())
        sentences = re.split(r"(?<=[.!?])\s+", body)
        return AIMessage(
            content=f"(Offline demo mode - no LLM attached) Closest passage [1]: "
            f"{' '.join(sentences[:3])}"
        )

    return RunnableLambda(_respond)


def get_chat_model(settings: Settings) -> Runnable:
    provider = settings.llm_provider
    model = settings.resolved_llm_model
    temperature = settings.temperature

    if provider == "ollama":
        ChatOllama = import_attr("langchain_ollama", "ChatOllama", "langchain-ollama")
        return ChatOllama(model=model, temperature=temperature, base_url=settings.ollama_base_url)
    if provider == "groq":
        require_env("GROQ_API_KEY", "Create a free key at https://console.groq.com")
        ChatGroq = import_attr("langchain_groq", "ChatGroq", "langchain-groq")
        return ChatGroq(model=model, temperature=temperature)
    if provider == "openai":
        require_env("OPENAI_API_KEY", "Get a key at https://platform.openai.com")
        ChatOpenAI = import_attr("langchain_openai", "ChatOpenAI", "langchain-openai")
        return ChatOpenAI(model=model, temperature=temperature)
    if provider == "gemini":
        require_env("GOOGLE_API_KEY", "Get a free key at https://ai.google.dev")
        ChatGoogleGenerativeAI = import_attr(
            "langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai"
        )
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)
    if provider == "fake":
        return _offline_demo_llm()
    raise ValueError(f"Unknown LLM provider: {provider}")
