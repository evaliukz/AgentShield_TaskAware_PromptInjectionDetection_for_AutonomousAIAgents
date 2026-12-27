from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass

from milestones.milestone6.src.models import AuthenticatedPrincipal


class AuthenticationError(ValueError):
    pass


@dataclass(frozen=True)
class TokenRecord:
    tenant_id: str
    subject: str
    roles: frozenset[str]


class BearerTokenAuthenticator:
    """Resolve opaque bearer tokens to server-controlled tenant and role claims."""

    def __init__(self, tokens: dict[str, TokenRecord]) -> None:
        if not tokens:
            raise ValueError("At least one bearer token must be configured.")
        self._tokens = dict(tokens)

    @classmethod
    def from_environment(cls) -> "BearerTokenAuthenticator":
        encoded = os.environ.get("AGENTSHIELD_API_TOKENS")
        if not encoded:
            raise RuntimeError(
                "AGENTSHIELD_API_TOKENS must be configured before serving requests."
            )
        try:
            payload = json.loads(encoded)
            tokens = {
                token: TokenRecord(
                    tenant_id=value["tenant_id"],
                    subject=value["subject"],
                    roles=frozenset(value["roles"]),
                )
                for token, value in payload.items()
            }
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "AGENTSHIELD_API_TOKENS must be a token-to-identity JSON object."
            ) from exc
        if any(len(token) < 32 for token in tokens):
            raise RuntimeError("Configured API bearer tokens must be at least 32 chars.")
        return cls(tokens)

    def authenticate(self, bearer_token: str) -> AuthenticatedPrincipal:
        record = None
        for configured_token, identity in self._tokens.items():
            if hmac.compare_digest(configured_token, bearer_token):
                record = identity
        if record is None:
            raise AuthenticationError("Invalid bearer token.")
        return AuthenticatedPrincipal(
            tenant_id=record.tenant_id,
            subject=record.subject,
            roles=record.roles,
        )
