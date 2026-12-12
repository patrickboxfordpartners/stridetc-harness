"""Nasiko router credentials.

Nasiko does not hand out a long-lived API key for coding agents: the router
accepts a token minted for one agent identity and, for a coding integration,
that token expires after ten minutes. A pasted ``NASIKO_API_KEY`` therefore
dies part way through a run, so the harness mints its own:

    POST {cluster}/api/agents/coding-integrations   -> the agent this run acts as
    POST {cluster}/api/agents/{id}/llm-token        -> a bearer for the router
    POST {cluster}/v1/chat/completions              -> the model call

The cluster credential those two calls need is the one the Nasiko CLI already
stores when you run ``nasiko login``: ``~/.nasiko/config.json``. Nothing here
reads a provider key; the cluster decides which provider key pays for the call.

Tokens are cached until shortly before they expire, so a six-step run makes one
minting call rather than one per step.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

CLI_CONFIG = Path("~/.nasiko/config.json")
# Leave a margin so a call never starts on a token that dies mid-flight.
REFRESH_MARGIN_SECONDS = 60.0
# What the cluster is told this harness is. The API only accepts its own
# integration ids; "eval" is the non-interactive runner identity.
INTEGRATION_ID = "eval"


class NasikoAuthError(RuntimeError):
    """The cluster credential is missing, rejected, or answered with no token."""


@dataclass(frozen=True)
class ClusterCredentials:
    url: str
    token: str
    cluster: str = ""

    def describe(self) -> str:
        return f"{self.cluster or 'cluster'} at {self.url}"


def cluster_credentials(
    environ: dict | None = None,
    config_path: Path | None = None,
) -> ClusterCredentials:
    """The cluster URL and session token, from the environment or the CLI's config.

    Environment wins so CI can supply them without a config file:
    ``NASIKO_CLUSTER_URL`` and ``NASIKO_CLUSTER_TOKEN``.
    """
    environ = os.environ if environ is None else environ
    url = (environ.get("NASIKO_CLUSTER_URL") or "").strip().rstrip("/")
    token = (environ.get("NASIKO_CLUSTER_TOKEN") or "").strip()
    if url and token:
        return ClusterCredentials(url=url, token=token)

    path = Path(config_path) if config_path else CLI_CONFIG.expanduser()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NasikoAuthError(
            "no Nasiko cluster credential: set NASIKO_CLUSTER_URL and "
            f"NASIKO_CLUSTER_TOKEN, or run `nasiko login` to write {path}"
        ) from None
    except (OSError, json.JSONDecodeError) as exc:
        raise NasikoAuthError(f"cannot read {path}: {type(exc).__name__}") from exc

    clusters = config.get("clusters") or {}
    name = config.get("active") or next(iter(clusters), "")
    entry = clusters.get(name) or {}
    url = url or str(entry.get("url") or "").strip().rstrip("/")
    token = token or str(entry.get("token") or "").strip()
    if not url or not token:
        raise NasikoAuthError(
            f"{path} has no cluster '{name}' with a url and token; run `nasiko login`"
        )
    return ClusterCredentials(url=url, token=token, cluster=name)


def _parse_expiry(raw: str, now: float) -> float:
    """``expires_at`` as a unix timestamp; unknown shapes fall back to nine minutes."""
    text = str(raw or "").strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "." in text:
        # Python's parser wants 3 or 6 fractional digits; the cluster sends 9.
        head, _, rest = text.partition(".")
        digits = "".join(ch for ch in rest if ch.isdigit())
        tz = rest[len(digits):]
        text = f"{head}.{digits[:6]}{tz}"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return now + 540.0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


class NasikoTokenSource:
    """Mints router tokens for one agent identity and caches them until expiry."""

    def __init__(
        self,
        credentials: ClusterCredentials,
        agent_id: str = "",
        integration_id: str = INTEGRATION_ID,
        timeout: float = 20.0,
        refresh_margin: float = REFRESH_MARGIN_SECONDS,
        opener=None,
        now=time.time,
    ) -> None:
        self.credentials = credentials
        self.integration_id = integration_id
        self.timeout = timeout
        self.refresh_margin = refresh_margin
        self._opener = opener or urllib.request.urlopen
        self._now = now
        self._agent_id = agent_id
        self._token = ""
        self._expires_at = 0.0
        self.mints = 0

    @classmethod
    def discover(cls, environ: dict | None = None, config_path: Path | None = None, **kwargs):
        """Build a source from the environment or the Nasiko CLI's config."""
        return cls(cluster_credentials(environ, config_path), **kwargs)

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible base: the cluster's ``/v1``."""
        return f"{self.credentials.url}/v1"

    @property
    def agent_id(self) -> str:
        if not self._agent_id:
            self._agent_id = self._register_agent()
        return self._agent_id

    def token(self) -> str:
        """A bearer the router accepts right now, minting one only when needed."""
        if self._token and self._now() < self._expires_at - self.refresh_margin:
            return self._token
        return self._mint()

    def invalidate(self) -> None:
        """Drop the cached token, so the next call mints a fresh one."""
        self._token = ""
        self._expires_at = 0.0

    def _post(self, path: str, body: dict) -> dict:
        url = f"{self.credentials.url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.credentials.token}",
            },
            method="POST",
        )
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode()[:200]
            except Exception:  # noqa: BLE001 - best effort, the status is the answer
                detail = ""
            if exc.code in (401, 403):
                raise NasikoAuthError(
                    f"the Nasiko cluster rejected the session token (HTTP {exc.code}): "
                    "run `nasiko login` and try again"
                ) from exc
            raise NasikoAuthError(
                f"{path} failed: HTTP {exc.code}" + (f" {detail}" if detail else "")
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise NasikoAuthError(f"{path} failed: {type(exc).__name__}") from exc

    def _register_agent(self) -> str:
        payload = self._post(
            "/api/agents/coding-integrations", {"integration_id": self.integration_id}
        )
        agent_id = str(payload.get("id") or "")
        if not agent_id:
            raise NasikoAuthError("agent registration returned no id")
        log.info("nasiko agent %s registered as integration=%s",
                 agent_id, self.integration_id)
        return agent_id

    def _mint(self) -> str:
        payload = self._post(f"/api/agents/{self.agent_id}/llm-token", {})
        data = payload.get("data") or {}
        token = str(data.get("token") or "")
        if not token:
            raise NasikoAuthError("the cluster returned no router token")
        self._token = token
        self._expires_at = _parse_expiry(data.get("expires_at", ""), self._now())
        self.mints += 1
        log.info("nasiko router token minted for agent %s", self._agent_id)
        return token
