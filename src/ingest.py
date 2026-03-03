"""PDF ingestion module for loading documents into vector store."""

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_env, validate_environment

validate_environment()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def _load_pdf(pdf_path: str) -> List[Document]:
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        return documents

    except Exception as e:
        raise ValueError(f"Failed to load PDF: {str(e)}")


def _split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=False
    )

    chunks = splitter.split_documents(documents)

    return chunks


def _clean_metadata(chunk: Document) -> dict:
    return {
        key: value
        for key, value in chunk.metadata.items()
        if value is not None and value != ""
    }


def ingest_pdf() -> None:
    try:
        pdf_path = get_env("PDF_PATH")

        # Load and process PDF
        documents = _load_pdf(pdf_path)
        chunks = _split_documents(documents)

        # Create cleaned documents
        processed_docs = [
            Document(page_content=chunk.page_content, metadata=_clean_metadata(chunk))
            for chunk in chunks
        ]

        # Initialize embeddings and vector store
        embeddings = OpenAIEmbeddings(model=get_env("OPENAI_EMBEDDING_MODEL"))

        store = PGVector(
            embeddings=embeddings,
            collection_name=get_env("PG_VECTOR_COLLECTION_NAME"),
            connection=get_env("DATABASE_URL"),
            use_jsonb=True,
        )

        # Generate document IDs
        ids = [f"doc_{i}" for i in range(len(processed_docs))]

        # Add documents to store
        store.add_documents(documents=processed_docs, ids=ids)

        print(
            f"✅ Ingestão concluída: {len(processed_docs)} documentos adicionados ao PostgreSQL."
        )

    except (FileNotFoundError, ValueError) as e:
        print(f"❌ Erro: {e}")
        raise
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")
        raise ValueError(f"Failed to ingest PDF: {str(e)}")


if __name__ == "__main__":
    ingest_pdf()
