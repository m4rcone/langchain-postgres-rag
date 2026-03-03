"""Search module for querying documents using RAG with PostgreSQL."""

import sys
import threading
import time
from typing import Any, List, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

from config import get_env, validate_environment

validate_environment()

PROMPT_TEMPLATE = """
CONTEXTO:
{context}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{question}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

SEARCH_K = 10
DEFAULT_TEMPERATURE = 0.5


class ThinkingLoader:
    """Display a loading animation while processing."""

    def __init__(self):
        self.stop_event = threading.Event()

    def _animate(self):
        chars = ["|", "/", "-", "\\"]
        idx = 0

        while not self.stop_event.is_set():
            sys.stdout.write(f"\rPensando... {chars[idx % len(chars)]}")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.1)

    def start(self):
        self.stop_event.clear()
        thread = threading.Thread(target=self._animate, daemon=True)
        thread.start()

    def stop(self):
        self.stop_event.set()
        time.sleep(0.1)
        sys.stdout.write("\r" + " " * 20 + "\r")
        sys.stdout.flush()


def _get_relevant_documents(question: str, k: int = SEARCH_K) -> List[Document]:
    try:
        embeddings = OpenAIEmbeddings(model=get_env("OPENAI_EMBEDDING_MODEL"))

        store = PGVector(
            embeddings=embeddings,
            collection_name=get_env("PG_VECTOR_COLLECTION_NAME"),
            connection=get_env("DATABASE_URL"),
            use_jsonb=True,
        )

        results: List[Tuple[Document, float]] = store.similarity_search_with_score(
            query=question, k=k
        )

        if not results:
            return []

        documents = [doc for doc, _score in results]
        return documents

    except Exception as e:
        raise ValueError(f"Failed to retrieve relevant documents: {str(e)}")


def search_prompt(question: str) -> Any:
    try:
        thinking_loader = ThinkingLoader()
        thinking_loader.start()

        # Get relevant documents
        documents = _get_relevant_documents(question)

        # Prepare context
        context = "\n".join([doc.page_content for doc in documents])

        # Create prompt template
        prompt = PromptTemplate(
            input_variables=["question", "context"], template=PROMPT_TEMPLATE
        )

        # Generate response
        model = ChatOpenAI(
            model=get_env("OPENAI_LLM_MODEL"),
            temperature=DEFAULT_TEMPERATURE,
        )

        response = model.invoke(prompt.format(question=question, context=context))

        thinking_loader.stop()

        return response

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to generate response: {str(e)}")
