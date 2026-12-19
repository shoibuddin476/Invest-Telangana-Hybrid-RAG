"""Central configuration. All secrets come from environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    pdf_path: Path = BASE_DIR / "data" / "Invest Telangana Global Summit 2026 Report.pdf"
    index_dir: Path = BASE_DIR / "index_store"

    # Fixed chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Hybrid retrieval
    top_k: int = 4
    bm25_weight: float = 0.4
    vector_weight: float = 0.6

    # Models
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0

    # Input safety
    max_question_length: int = 500


SETTINGS = Settings()


def get_api_key() -> str:
    """Read the API key from the environment."""
    key = os.getenv("GEMINI_API_KEY", "").strip()

    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Create a .env file."
        )

    return key
