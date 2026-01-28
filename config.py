from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # LLM
    DEFAULT_LLM_MODEL: str = "ministral-3:8B"
    DEFAULT_TEMPERATURE: float = 0.6
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"

    # App
    APP_NAME: str = "LLM Orchestrator"
    ENV: str = "dev"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

settings = Settings()
