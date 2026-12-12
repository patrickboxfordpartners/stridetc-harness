"""Settings, paths and secret redaction.

Everything the harness needs to talk to the outside world is read here and
nowhere else, so a fallback is a one-file change: the graph backend in
``src/graph/client.py``, the model gateway in ``src/llm/client.py`` and the
durable runtime in ``src/workflow/durable_runner.py``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Env vars whose values must never reach a log line, a JSON artifact or a trace.
SECRET_ENV_NAMES = (
    "NASIKO_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DIAGRID_API_KEY",
    "RELATE_PASSWORD",
    "NEO4J_PASSWORD",
)

_SECRET_VALUE_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]{8,}|api[_-]?key[\"'=:\s]+[A-Za-z0-9._\-]{8,})",
    re.IGNORECASE,
)


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader: KEY=VALUE lines, # comments, no expansion."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def redact(value):
    """Replace secret material in a string or in a nested JSON-able structure."""
    if isinstance(value, str):
        out = _SECRET_VALUE_RE.sub("[REDACTED]", value)
        for name in SECRET_ENV_NAMES:
            secret = os.environ.get(name, "")
            if secret and len(secret) >= 6:
                out = out.replace(secret, "[REDACTED]")
        return out
    if isinstance(value, dict):
        return {redact(str(k)): redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class RedactingFilter(logging.Filter):
    """Applied to the handler in ``configure_logging``."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact(record.args)
            else:
                record.args = tuple(redact(a) for a in record.args)
        return True


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


@dataclass
class Settings:
    llm_mode: str = "stub"          # stub | live
    provider: str = "openai"        # openai | anthropic
    base_url: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    graph_backend: str = "auto"     # auto | neo4j | relate | sqlite
    neo4j_uri: str = ""             # set, and ``auto`` uses Neo4j
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = ""        # empty = the server's default database
    dapr_host: str = ""
    dapr_port: str = "3500"
    state_dir: Path = field(default_factory=lambda: ROOT / ".state")
    runs_dir: Path = field(default_factory=lambda: ROOT / "runs")
    fixtures_dir: Path = field(default_factory=lambda: ROOT / "fixtures")
    approval_min_severity: str = "high"

    def ensure_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict:
        """What the harness will actually use, for the run artifact header."""
        return {
            "llm_mode": self.llm_mode,
            "llm_provider": self.provider if self.llm_mode == "live" else "stub",
            "llm_gateway": self.base_url if self.llm_mode == "live" else "deterministic-stub",
            "model": self.model if self.llm_mode == "live" else "stub-v1",
            "graph_backend_requested": self.graph_backend,
            "graph_backend_configured": "neo4j" if self.neo4j_uri else "auto",
            "durable_runtime": "diagrid" if self.dapr_host else "local-checkpoint",
            "approval_min_severity": self.approval_min_severity,
        }


ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
# Pinned from GET /v1/models on this account: the fastest model it serves.
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"


def load_settings(root: Path | None = None) -> Settings:
    root = Path(root) if root else ROOT
    _load_dotenv(root / ".env")
    state_dir = Path(os.environ.get("STATE_DIR") or (root / ".state"))
    runs_dir = Path(os.environ.get("RUNS_DIR") or (root / "runs"))
    if not state_dir.is_absolute():
        state_dir = root / state_dir
    if not runs_dir.is_absolute():
        runs_dir = root / runs_dir

    # The provider is explicit, never guessed from which key happens to be set:
    # a missing ANTHROPIC_API_KEY must stay a missing-key error, not a silent
    # fall-through to another vendor.
    provider = (os.environ.get("LLM_PROVIDER") or "openai").strip().lower()
    if provider == "anthropic":
        base_url = (os.environ.get("ANTHROPIC_BASE_URL") or ANTHROPIC_DEFAULT_BASE_URL).rstrip("/")
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        model = os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_DEFAULT_MODEL
    elif provider == "nasiko":
        # The router token is minted per run (src/nasiko_auth.py); the cluster's
        # OpenAI-compatible base is derived from the cluster URL when unset.
        base_url = (os.environ.get("NASIKO_BASE_URL") or "").rstrip("/")
        api_key = ""
        model = os.environ.get("NASIKO_MODEL") or "router"
    else:
        base_url = os.environ.get("NASIKO_BASE_URL", "").rstrip("/")
        api_key = os.environ.get("NASIKO_API_KEY", "")
        model = os.environ.get("NASIKO_MODEL", "gpt-4o-mini")

    return Settings(
        llm_mode=os.environ.get("LLM_MODE", "stub").strip().lower(),
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        graph_backend=os.environ.get("GRAPH_BACKEND", "auto").strip().lower(),
        neo4j_uri=(os.environ.get("NEO4J_URI") or "").strip(),
        neo4j_user=(os.environ.get("NEO4J_USER") or "neo4j").strip(),
        neo4j_password=os.environ.get("NEO4J_PASSWORD") or "",
        neo4j_database=(os.environ.get("NEO4J_DATABASE") or "").strip(),
        dapr_host=os.environ.get("DAPR_HOST", ""),
        dapr_port=os.environ.get("DAPR_HTTP_PORT", "3500"),
        state_dir=state_dir,
        runs_dir=runs_dir,
        fixtures_dir=root / "fixtures",
    )


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(redact(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
