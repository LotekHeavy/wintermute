"""Configuration management for Wintermute using pydantic-settings and YAML."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    """LLM inference client settings."""

    model_alias: str = "gemma-4-12b"
    default_model: str = "gemma-4-12b-it-qat-q4_0.gguf"
    timeout_seconds: float = 120.0
    max_tokens: int = 4096
    thinking_injection_mode: Literal["chat_template_kwargs", "system_prefix", "both"] = (
        "chat_template_kwargs"
    )
    system_prompt: str = (
        "You are Wintermute, a local AI assistant. Be direct, technical, and concise "
        'without fluff. Match the user\'s language: German (CH spelling using "ss" '
        'instead of "ß") or English (US).'
    )
    system_prompt_file: str = "system_prompt.local.txt"


class RouterConfig(BaseModel):
    """Deterministic 0-ms heuristic router settings."""

    fast_temperature: float = 0.15
    think_temperature: float = 0.35
    think_min_chars: int = 250
    think_keywords: list[str] = Field(
        default_factory=lambda: [
            "architektur",
            "architecture",
            "debug",
            "refactor",
            "warum",
            "edge case",
            "optimier",
            "root cause",
            "trade-off",
            "sicherheit",
            "security",
            "vergleiche",
            "beweise",
            "berechne",
            "analyse",
            "konzept",
            "gesetz",
            "vertrag",
        ]
    )


class AgentConfig(BaseModel):
    """Autonomous tool-calling and context compaction settings."""

    enable_tools: bool = True
    max_tool_rounds: int = 4
    auto_compact_threshold: float = 0.75
    dynamic_tool_selection: bool = True
    max_tools_per_turn: int = 6
    semantic_tool_routing: bool = True
    tool_timeout_seconds: float = 30.0
    mcp_discovery_ttl_seconds: int = 300


class RAGConfig(BaseModel):
    """Local Hybrid RAG settings."""

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    rrf_k: int = 60
    vec_weight: float = 0.6
    fts_weight: float = 0.4
    min_rrf_score: float = 0.008
    rerank_enabled: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rerank_min_score: float = 0.15
    max_file_chars: int = 500000
    tag_rules: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "security": [
                "exploit", "vulnerability", "cve-", "shellcode",
                "buffer overflow", "privilege escalation", "malware",
                "phrack", "pentest", "xss", "sql injection",
            ],
            "programming": [
                "python", "def ", "class ", "import ", "function",
                "compiler", "algorithm", "git ", "docker", "kubernetes",
                "api", "pytest",
            ],
            "networking": [
                "tcp/ip", "http", "dns", "firewall", "vpn",
                "wireguard", "packet", "socket", "tls", "ssl", "bgp",
            ],
            "linux": [
                "linux", "kernel", "systemd", "bash", "ubuntu",
                "debian", "chmod", "iptables",
            ],
            "windows": [
                "windows", "powershell", "registry",
                "active directory", "win32", "ntfs",
            ],
            "ai": [
                "llm", "rag", "embedding", "transformer",
                "gguf", "llama", "prompt", "neural",
            ],
            "news": [
                "nachrichten", "schweiz", "bundesrat", "reuters",
                "bbc", "skynews", "srf", "politik", "wirtschaft",
            ],
            "documentation": [
                "readme", "manual", "guide", "tutorial",
                "specification", "rfc ",
            ],
        }
    )
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [
            ".pdf", ".docx", ".html", ".htm", ".xml", ".md", ".txt",
            ".py", ".sh", ".ps1", ".php", ".js", ".ts", ".css", ".sql",
            ".yaml", ".yml", ".json", ".gd", ".c", ".h", ".cpp", ".rs", ".go",
        ]
    )


class WebConfig(BaseModel):
    """Web search and page fetch settings."""

    timeout_seconds: float = 15.0
    max_results: int = 5
    max_page_chars: int = 25000
    user_agent: str = "Wintermute/1.0 (+https://localhost)"
    max_download_files: int = 100
    max_file_size_mb: int = 100
    max_total_extract_mb: int = 500


class MCPServerConfig(BaseModel):
    """External MCP server connection configuration."""

    name: str
    url: str
    enabled: bool = True
    timeout_seconds: float = 15.0
    headers: dict[str, str] = Field(default_factory=dict)


class RSSConfig(BaseModel):
    """Background RSS-to-RAG synchronization settings."""

    auto_sync_enabled: bool = True
    sync_interval_minutes: int = 60
    limit_per_feed: int = 30
    keep_days: int = 30


class MemoryConfig(BaseModel):
    """Automatic per-user chat memory settings."""

    enabled: bool = True
    auto_extract: bool = True
    top_k: int = 5
    max_context_chars: int = 1600
    min_score: float = 0.28
    similarity_weight: float = 0.65
    recency_weight: float = 0.20
    importance_weight: float = 0.15
    recency_half_life_days: float = 45.0
    dedup_similarity_threshold: float = 0.90
    min_user_chars: int = 20
    max_memories_per_user: int = 500
    ttl_days: int = 90
    prune_interval_hours: int = 24
    extraction_max_tokens: int = 300


class YAMLConfig(BaseModel):
    """Root structure of config.yaml."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    rss: RSSConfig = Field(default_factory=RSSConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)


class Settings(BaseSettings):
    """Application settings loaded from .env and config.yaml."""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    wintermute_root: Path = Path(r"D:\Wintermute")
    wintermute_config_path: Path = Path(r"D:\Wintermute\app\config.yaml")
    log_level: str = "INFO"

    llama_server_path: Path = Path(r"D:\Wintermute\llama.cpp\llama-server.exe")
    llama_model_path: str = ""
    llama_host: str = "127.0.0.1"
    llama_port: int = 8080
    llama_base_url: str = "http://127.0.0.1:8080/v1"
    llama_ctx_size: int = 16384
    llama_parallel: int = 2
    llama_ngl: int = 99

    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8081

    api_host: str = "127.0.0.1"
    api_port: int = 8082
    api_bearer_token: str = "CHANGE_ME_GENERATE_A_LONG_RANDOM_SECRET"
    api_ssl_certfile: str = ""
    api_ssl_keyfile: str = ""

    search_ch_api_key: str = ""
    zefix_api_username: str = ""
    zefix_api_password: str = ""

    yaml_config: YAMLConfig = Field(default_factory=YAMLConfig)

    @property
    def app_dir(self) -> Path:
        return self.wintermute_root / "app"

    @property
    def models_dir(self) -> Path:
        return self.wintermute_root / "models"

    @property
    def docs_dir(self) -> Path:
        return self.wintermute_root / "docs"

    @property
    def rag_dir(self) -> Path:
        return self.wintermute_root / "rag"

    @property
    def rag_db_path(self) -> Path:
        return self.rag_dir / "wintermute.sqlite"

    @property
    def memory_db_path(self) -> Path:
        return self.rag_dir / "memory.sqlite"

    @property
    def rag_cache_dir(self) -> Path:
        return self.rag_dir / "model_cache"

    @property
    def data_dir(self) -> Path:
        return self.wintermute_root / "data"

    @property
    def web_archive_dir(self) -> Path:
        return self.data_dir / "web"

    @property
    def chats_dir(self) -> Path:
        return self.data_dir / "chats"

    @property
    def browser_profile_dir(self) -> Path:
        return self.data_dir / "browser_profile"

    @property
    def playwright_browsers_dir(self) -> Path:
        return self.data_dir / "playwright_browsers"

    @property
    def archives_dir(self) -> Path:
        return self.data_dir / "archives"

    @property
    def web_imports_dir(self) -> Path:
        return self.docs_dir / "web_imports"

    @property
    def logs_dir(self) -> Path:
        return self.wintermute_root / "logs"

    @property
    def builtin_skills_dir(self) -> Path:
        return self.app_dir / "skills"

    @property
    def local_skills_dir(self) -> Path:
        return self.data_dir / "skills"

    @property
    def skills_state_path(self) -> Path:
        return self.data_dir / "skills_state.json"

    @property
    def active_model_state_path(self) -> Path:
        return self.data_dir / "active_model.json"

    @property
    def start_script_path(self) -> Path:
        return self.app_dir / "start_server.ps1"

    @property
    def effective_system_prompt(self) -> str:
        """Return personal system prompt from local file if present, else config.yaml default."""
        prompt_file = self.yaml_config.llm.system_prompt_file.strip()
        if prompt_file:
            candidate = resolve_safe_path(self.app_dir, prompt_file)
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return text
        return self.yaml_config.llm.system_prompt.strip()


def load_yaml_config(config_path: Path) -> YAMLConfig:
    """Load and validate config.yaml, returning defaults if the file is absent."""
    if not config_path.exists():
        return YAMLConfig()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return YAMLConfig.model_validate(raw)


def ensure_directories(settings: Settings) -> None:
    """Idempotently create all required Wintermute directories."""
    for directory in (
        settings.wintermute_root,
        settings.app_dir,
        settings.models_dir,
        settings.docs_dir,
        settings.web_imports_dir,
        settings.rag_dir,
        settings.rag_cache_dir,
        settings.data_dir,
        settings.web_archive_dir,
        settings.archives_dir,
        settings.chats_dir,
        settings.browser_profile_dir,
        settings.playwright_browsers_dir,
        settings.logs_dir,
        settings.local_skills_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_safe_path(base_dir: Path, target: str | Path) -> Path:
    """Resolve target path and verify it stays inside base_dir (blocks path traversal)."""
    base_resolved = base_dir.resolve()
    candidate = Path(target)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise ValueError(
            f"Path traversal blocked: '{target}' resolves outside '{base_resolved}'"
        )
    return resolved


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance with YAML config loaded."""
    settings = Settings()
    settings.yaml_config = load_yaml_config(settings.wintermute_config_path)
    ensure_directories(settings)
    return settings


def clear_settings_cache() -> None:
    """Clear the cached Settings (useful in tests)."""
    get_settings.cache_clear()
