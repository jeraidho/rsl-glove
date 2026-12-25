from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="config.env",
        env_file_encoding="utf-8",
    )

    database_url: str

    admin_username: str = "admin"
    admin_password: SecretStr | None = None

    jwt_secret_key: SecretStr
    jwt_access_token_expire_minutes: int = 30


settings = Settings()
