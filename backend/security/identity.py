
import hashlib
import hmac
import json
import re
import secrets
import time

from dataclasses import dataclass
from threading import RLock
from typing import Callable

from backend.core.config import validate_unique_node_secrets
from backend.models.identity import NodeIdentity
from backend.security.execution_body import canonical_execution_body, execution_body_digest


EXECUTION_SIGNING_PURPOSES = frozenset({"worker_poll", "worker_start", "worker_result"})
_PAYLOAD_PURPOSES = frozenset({"register", "heartbeat"}) | EXECUTION_SIGNING_PURPOSES
_SIGNING_PURPOSES = _PAYLOAD_PURPOSES | {"identity"}
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


# ======================================
# 1. Secret Generation
# ======================================

def generate_node_secret() -> str:
    """Generate a random 256-bit node secret."""

    return secrets.token_hex(32)


# ======================================
# 2. Registration Data Digest
# ======================================

def registration_digest(identity: NodeIdentity) -> str:
    """Calculate a deterministic hash of registration data."""

    data = identity.model_dump(
        mode="json",
        exclude={"created_at"}
    )

    canonical_data = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True
    )

    return hashlib.sha256(
        canonical_data.encode("utf-8")
    ).hexdigest()


# ======================================
# 3. HMAC Signature Generation
# ======================================

def create_signature(
    node_id: str,
    nonce: str,
    secret: str,
    *,
    purpose: str = "identity",
    payload_digest: str = ""
) -> str:
    """Generate an HMAC-SHA256 authentication code."""

    if not isinstance(purpose, str):
        raise ValueError("Unknown authentication purpose")

    if purpose in _PAYLOAD_PURPOSES:

        if not payload_digest:
            raise ValueError(
                "Payload digest required"
            )
        if purpose in EXECUTION_SIGNING_PURPOSES and (
            not isinstance(payload_digest, str) or not _HEX_DIGEST.fullmatch(payload_digest)
        ):
            raise ValueError("Invalid execution payload digest")

        message = (
            f"trustroute-{purpose}-v1:"
            f"{node_id}:{nonce}:{payload_digest}"
        )

    elif purpose == "identity":

        message = (
            f"trustroute-auth-v1:"
            f"{node_id}:{nonce}"
        )

    else:

        raise ValueError(
            "Unknown authentication purpose"
        )

    return hmac.new(
        key=secret.encode("utf-8"),
        msg=message.encode("utf-8"),
        digestmod=hashlib.sha256
    ).hexdigest()


# ======================================
# 4. Authentication Challenge
# ======================================

@dataclass(frozen=True)
class AuthenticationChallenge:

    node_id: str
    nonce: str
    expires_at: float
    purpose: str = "identity"


# ======================================
# 5. Identity Authenticator
# ======================================

class ChallengeCapacityExceeded(ValueError):
    """Raised when pending authentication challenge capacity is exhausted."""


class IdentityAuthenticator:
    """
    Challenge-response authentication for identity, registration, heartbeat and execution.

    Credentials are copied at startup. Change the effective secret configuration
    and restart the Controller to revoke or rotate a key.
    """

    def __init__(
        self,
        node_secrets: dict[str, str],
        challenge_ttl: int = 30,
        clock: Callable[[], float] = time.monotonic,
        *,
        max_pending_challenges: int = 1024,
        max_pending_per_node: int = 16,
    ):

        if challenge_ttl <= 0:
            raise ValueError(
                "Invalid challenge TTL"
            )

        if any(
            type(limit) is not int or limit <= 0
            for limit in (max_pending_challenges, max_pending_per_node)
        ):
            raise ValueError("Invalid pending challenge limit")

        self._node_secrets = dict(node_secrets)
        validate_unique_node_secrets(self._node_secrets)

        self._challenges: dict[
            str, AuthenticationChallenge
        ] = {}

        self._challenge_ttl = challenge_ttl
        self._max_pending_challenges = max_pending_challenges
        self._max_pending_per_node = max_pending_per_node

        self._clock = clock
        self._active = True

        self._lock = RLock()

    @property
    def active(self) -> bool:
        """Whether this authentication service belongs to an active lifecycle."""
        with self._lock:
            return self._active

    def activate(self) -> None:
        """Start a fresh Controller lifecycle and discard old challenges."""
        with self._lock:
            self._challenges.clear()
            self._active = True

    def invalidate(self) -> None:
        """Invalidate this lifecycle and all outstanding challenges."""
        with self._lock:
            self._challenges.clear()
            self._active = False

    def reset_challenges(self) -> None:
        """Discard outstanding challenges without changing lifecycle state."""
        with self._lock:
            self._challenges.clear()

    # ==================================
    # 5.1 Issue Challenge
    # ==================================

    def issue_challenge(
        self,
        node_id: str,
        *,
        purpose: str = "identity"
    ) -> AuthenticationChallenge:

        with self._lock:

            if not self._active:
                raise ValueError(
                    "Authentication lifecycle is not active"
                )

            if not isinstance(node_id, str) or node_id not in self._node_secrets:
                raise ValueError(
                    "Unknown node"
                )

            if not isinstance(purpose, str) or purpose not in _SIGNING_PURPOSES:
                raise ValueError(
                    "Invalid challenge purpose"
                )

            now = self._clock()

            # Remove expired challenges

            self._challenges = {
                nonce: challenge
                for nonce, challenge
                in self._challenges.items()
                if challenge.expires_at > now
            }

            if (
                len(self._challenges) >= self._max_pending_challenges
                or sum(challenge.node_id == node_id for challenge in self._challenges.values())
                >= self._max_pending_per_node
            ):
                raise ChallengeCapacityExceeded("Too many pending authentication challenges")

            # Generate a random one-time nonce

            nonce = secrets.token_hex(32)

            challenge = AuthenticationChallenge(
                node_id=node_id,
                nonce=nonce,
                expires_at=now + self._challenge_ttl,
                purpose=purpose
            )

            self._challenges[nonce] = challenge

            return challenge

    # ==================================
    # 5.2 Verify Authentication
    # ==================================

    def verify(
        self,
        node_id: str,
        nonce: str,
        signature: str,
        *,
        purpose: str = "identity",
        payload_digest: str = ""
    ) -> bool:
        """Verify a proof against a digest recomputed by the caller."""
        return self._verify_node_id(
            node_id, nonce, signature, purpose=purpose, payload_digest=payload_digest,
        ) is not None

    def verify_execution(
        self,
        node_id: str,
        nonce: str,
        signature: str,
        *,
        purpose: str,
        body: dict[str, object] | bytes,
        body_contains_signature: bool = False,
    ) -> str | None:
        """Verify the complete operation body and return the authenticated node ID.

        The caller must choose the purpose for the operation being handled.
        Treat node_id as a credential selector and use the return value as identity.
        For an inline proof, pass the original body. Only its signature is
        excluded from the digest.
        """
        if not isinstance(purpose, str) or purpose not in EXECUTION_SIGNING_PURPOSES:
            return None
        try:
            if body_contains_signature:
                body = json.loads(canonical_execution_body(body))
                if (
                    body.pop("signature", None) != signature
                    or body.get("node_id") != node_id
                    or body.get("nonce") != nonce
                ):
                    raise ValueError("Execution proof does not match the request")
            digest = execution_body_digest(body)
        except ValueError:
            # A malformed body fails verification and still consumes a matching nonce.
            digest = ""
        return self._verify_node_id(node_id, nonce, signature, purpose=purpose, payload_digest=digest)

    def _verify_node_id(
        self,
        node_id: str,
        nonce: str,
        signature: str,
        *,
        purpose: str,
        payload_digest: str,
    ) -> str | None:
        if not isinstance(nonce, str):
            return None
        with self._lock:

            if not self._active:
                return None

            challenge = self._challenges.get(nonce)

            # Challenge must exist

            if challenge is None:
                return None

            # Challenge must belong to this node

            if not isinstance(node_id, str) or challenge.node_id != node_id:
                return None

            # Authentication purpose must match

            if not isinstance(purpose, str) or challenge.purpose != purpose:
                return None

            # Consume challenge to prevent replay

            self._challenges.pop(nonce)

            # Reject expired challenges

            if self._clock() >= challenge.expires_at:
                return None

            # Retrieve node credential

            secret = self._node_secrets.get(challenge.node_id)

            if secret is None:
                return None

            if purpose in _PAYLOAD_PURPOSES and not payload_digest:
                return None
            if purpose in EXECUTION_SIGNING_PURPOSES and (
                not isinstance(payload_digest, str) or not _HEX_DIGEST.fullmatch(payload_digest)
            ):
                return None
            if not isinstance(signature, str) or not _HEX_DIGEST.fullmatch(signature):
                return None

            # Calculate expected signature

            expected_signature = create_signature(
                node_id=challenge.node_id,
                nonce=nonce,
                secret=secret,
                purpose=purpose,
                payload_digest=payload_digest
            )

            # Constant-time comparison

            if hmac.compare_digest(expected_signature, signature):
                return challenge.node_id
            return None
