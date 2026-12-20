"""Configuration for the Wintermute Web-BFF service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class WebSettings(BaseSettings):
    """Settings loaded from environment variables or web/.env."""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    wintermute_api_url: str = "http://127.0.0.1:8082"
    wintermute_api_token: str = "CHANGE_ME_SAME_AS_LOCAL_API_BEARER_TOKEN"
    wintermute_api_ca_cert: str = ""

    web_auth_username: str = "marcel"
    web_auth_password_hash: str = ""
    web_session_secret: str = "CHANGE_ME_LONG_RANDOM_SECRET"
    web_session_max_age_seconds: int = 604800
    web_cookie_secure: bool = True
    web_allowed_origins: str = "https://wintermute.heavy.ch"
    web_users_db_path: str = str(Path(__file__).resolve().parent / "data" / "users.sqlite")
    web_geoip_db_path: str = "/var/lib/GeoIP/GeoLite2-City.mmdb"

    web_host: str = "0.0.0.0"
    web_port: int = 8091

    @property
    def api_base_url(self) -> str:
        return self.wintermute_api_url.rstrip("/")

    @property
    def httpx_verify(self) -> str | bool:
        cert = self.wintermute_api_ca_cert.strip()
        return cert if cert else True

    @property
    def allowed_origins_list(self) -> list[str]:
        return [
            o.strip().rstrip("/")
            for o in self.web_allowed_origins.split(",")
            if o.strip()
        ]


@lru_cache(maxsize=1)
def get_web_settings() -> WebSettings:
    """Return cached WebSettings instance."""
    return WebSettings()


def clear_web_settings_cache() -> None:
    """Clear cached WebSettings (useful in tests)."""
    get_web_settings.cache_clear()
