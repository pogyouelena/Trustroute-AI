
import hashlib
import hmac
import json
import secrets
import time

from dataclasses import dataclass
from threading import RLock
from typing import Callable

from backend.models.identity import NodeIdentity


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

    if purpose in {"register", "heartbeat"}:

        if not payload_digest:
            raise ValueError(
                "Payload digest required"
            )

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

class IdentityAuthenticator:
    """
    Challenge-response authentication.

    Supported purposes:
    - identity
    - register
    - heartbeat
    """

    def __init__(
        self,
        node_secrets: dict[str, str],
        challenge_ttl: int = 30,
        clock: Callable[[], float] = time.monotonic
    ):

        if challenge_ttl <= 0:
            raise ValueError(
                "Invalid challenge TTL"
            )

        self._node_secrets = dict(node_secrets)

        self._challenges: dict[
            str, AuthenticationChallenge
        ] = {}

        self._challenge_ttl = challenge_ttl

        self._clock = clock

        self._lock = RLock()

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

            if node_id not in self._node_secrets:
                raise ValueError(
                    "Unknown node"
                )

            if purpose not in {
                "identity",
                "register",
                "heartbeat"
            }:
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

        with self._lock:

            challenge = self._challenges.get(nonce)

            # Challenge must exist

            if challenge is None:
                return False

            # Challenge must belong to this node

            if challenge.node_id != node_id:
                return False

            # Authentication purpose must match

            if challenge.purpose != purpose:
                return False

            # Consume challenge to prevent replay

            self._challenges.pop(nonce)

            # Reject expired challenges

            if self._clock() >= challenge.expires_at:
                return False

            # Retrieve node credential

            secret = self._node_secrets.get(node_id)

            if secret is None:
                return False

            # Registration and heartbeat require
            # a signed payload digest

            if (
                purpose in {"register", "heartbeat"}
                and not payload_digest
            ):
                return False

            # Validate signature format

            if len(signature) != 64:
                return False

            if not signature.isascii():
                return False

            # Calculate expected signature

            expected_signature = create_signature(
                node_id=node_id,
                nonce=nonce,
                secret=secret,
                purpose=purpose,
                payload_digest=payload_digest
            )

            # Constant-time comparison

            return hmac.compare_digest(
                expected_signature,
                signature
            )
