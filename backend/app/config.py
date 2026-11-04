from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    DEBUG: bool = True
    FRONTEND_URL: str = "http://localhost:5173"

    MONGODB_URI: str = "mongodb://localhost:27017"
    DB_NAME: str = "lyribotix"

    JWT_SECRET: str = ""
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 10080

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-flash-latest"
    GEMINI_TIMEOUT: int = 15

    # Music Streaming Configuration (JioSaavn)
    SAAVN_API_BASE: str = "https://www.jiosaavn.com/api.php"
    SAAVN_TIMEOUT: int = 12

    RATE_LIMIT_CHAT: int = 30
    RATE_LIMIT_LOGIN: int = 10
    RATE_LIMIT_GLOBAL: int = 120

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()