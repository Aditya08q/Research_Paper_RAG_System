from pydantic_settings import BaseSettings
from pathlib import Path
class Settings(BaseSettings):
    

    
    base_dir: Path = Path(__file__).resolve().parent.parent.parent
    pdf_storage_dir: Path = base_dir / "data" / "pdfs"
    chroma_persist_dir: Path = base_dir / "data" / "chroma_db"

    chunk_size: int = 500
    chunk_overlap: int = 100

    
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"

    chroma_collection_name: str = "research_papers_cosine"
    retrieval_top_k: int = 5

  
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 4096

    
    upload_max_size_mb: int = 20

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"



settings = Settings()


settings.pdf_storage_dir.mkdir(parents=True, exist_ok=True)
settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
