"""Configuration and environment validation."""

import os
from typing import List
from dotenv import load_dotenv

load_dotenv()

REQUIRED_ENV_VARS: List[str] = [
    "OPENAI_API_KEY",
    "OPENAI_EMBEDDING_MODEL",
    "OPENAI_LLM_MODEL",
    "DATABASE_URL",
    "PG_VECTOR_COLLECTION_NAME",
    "PDF_PATH",
]


def validate_environment() -> None:
    missing_vars = [var for var in REQUIRED_ENV_VARS if var not in os.environ]
    if missing_vars:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}"
        )


def get_env(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise KeyError(f"Environment variable '{key}' is not defined")
    return value
