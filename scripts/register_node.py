
import json

from http.client import HTTPConnection

from backend.core.config import load_node_secrets

from backend.models.identity import (
    NodeIdentity,
    NodeType
)

from backend.security.identity import (
    create_signature,
    registration_digest
)


# ======================================
# Controller Configuration
# ======================================

CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 8000

NODE_ID = "LOCAL-GPU-01"


class RegistrationError(RuntimeError):
    pass


# ======================================
# HTTP Communication
# ======================================

def post_json(path, payload):

    connection = HTTPConnection(
        CONTROLLER_HOST,
        CONTROLLER_PORT,
        timeout=10
    )

    try:

        connection.request(
            method="POST",
            url=path,
            body=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            }
        )

        response = connection.getresponse()

        body = response.read()

        if response.status not in (200, 201):
            return response.status, {}

        data = json.loads(body)

        return response.status, data

    finally:

        connection.close()


# ======================================
# Node Identity
# ======================================

def create_local_identity():

    return NodeIdentity(
        node_id=NODE_ID,
        name="Local NVIDIA GPU",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:8001",
        capabilities=[
            "gpu_compute",
            "embedding",
            "local_processing"
        ]
    )


# ======================================
# Secure Registration
# ======================================

def register_node(identity, secret, post=post_json):

    # Step 1: Request registration challenge

    status, challenge = post(
        "/api/v1/nodes/challenge",
        {
            "node_id": identity.node_id
        }
    )

    if status != 200:
        raise RegistrationError(
            f"Challenge request failed: HTTP {status}"
        )

    nonce = challenge.get("nonce")

    if (
        challenge.get("node_id") != identity.node_id
        or challenge.get("purpose") != "register"
        or not isinstance(nonce, str)
        or len(nonce) != 64
        or any(c not in "0123456789abcdef" for c in nonce)
    ):
        raise RegistrationError(
            "Invalid registration challenge"
        )

    # Step 2: Generate registration digest

    digest = registration_digest(identity)

    # Step 3: Generate HMAC signature

    signature = create_signature(
        node_id=identity.node_id,
        nonce=nonce,
        secret=secret,
        purpose="register",
        payload_digest=digest
    )

    # Step 4: Submit authenticated registration

    payload = {
        "identity": identity.model_dump(
            mode="json",
            exclude={"created_at"}
        ),
        "nonce": nonce,
        "signature": signature
    }

    status, result = post(
        "/api/v1/nodes",
        payload
    )

    if status != 201:

        raise RegistrationError(
            f"Registration failed: HTTP {status}"
        )

    return result


# ======================================
# Program Entry
# ======================================

def main():

    print("=" * 50)
    print("TrustRoute AI - Node Registration Client")
    print("=" * 50)

    try:

        # Load local node credential

        secrets = load_node_secrets()

        secret = secrets.get(NODE_ID)

        if secret is None:

            raise RegistrationError(
                "Node secret is not configured"
            )

        identity = create_local_identity()

        print(f"Node ID: {identity.node_id}")
        print(f"Node Type: {identity.node_type.value}")

        print(
            f"Controller: "
            f"http://{CONTROLLER_HOST}:{CONTROLLER_PORT}"
        )

        print("Requesting authentication challenge...")

        result = register_node(
            identity,
            secret
        )

        print("-" * 50)
        print("Registration successful")
        print("-" * 50)

        print(
            "Node ID:",
            result["identity"]["node_id"]
        )

        print(
            "Trust Status:",
            result["trust"]["status"].upper()
        )

        print(
            "Runtime Status:",
            result["runtime"]["status"].upper()
        )

        print("Authentication: VERIFIED")
        print("=" * 50)

        return 0

    except RegistrationError as exc:

        print(f"ERROR: {exc}")
        return 1

    except (OSError, TimeoutError):

        print(
            "ERROR: Cannot communicate with Controller."
        )

        print(
            "Please check whether FastAPI is running."
        )

        return 1

    except (ValueError, KeyError):

        print(
            "ERROR: Invalid configuration or response."
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
