
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from backend.security.execution_body import (
    MAX_EXECUTION_BODY_BYTES,
    MAX_EXECUTION_JSON_DEPTH,
    canonical_execution_body,
    execution_body_digest,
)
from backend.security.identity import (
    IdentityAuthenticator,
    create_signature,
    generate_node_secret
)


NODE_ID = "LOCAL-GPU-01"


@pytest.fixture
def credentials():

    secret = generate_node_secret()

    authenticator = IdentityAuthenticator(
        node_secrets={
            NODE_ID: secret
        }
    )

    return authenticator, secret


def test_valid_identity(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is True


def test_invalid_secret(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        "incorrect-secret"
    )

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False


def test_unknown_node(credentials):

    authenticator, secret = credentials

    with pytest.raises(ValueError):

        authenticator.issue_challenge(
            "UNKNOWN-NODE"
        )


def test_replay_attack(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is True

    # Reuse the same authentication message
    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False


def test_node_impersonation(credentials):

    authenticator, secret = credentials

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    assert authenticator.verify(
        "FAKE-NODE-01",
        challenge.nonce,
        signature
    ) is False


def test_expired_challenge():

    current_time = [100.0]

    secret = generate_node_secret()

    authenticator = IdentityAuthenticator(
        node_secrets={NODE_ID: secret},
        challenge_ttl=30,
        clock=lambda: current_time[0]
    )

    challenge = authenticator.issue_challenge(NODE_ID)

    signature = create_signature(
        NODE_ID,
        challenge.nonce,
        secret
    )

    current_time[0] += 31

    assert authenticator.verify(
        NODE_ID,
        challenge.nonce,
        signature
    ) is False


EXECUTION_PURPOSES = ("worker_poll", "worker_start", "worker_result")
SECOND_NODE_ID = "EDGE-CPU-02"


def issue_execution_proof(authenticator, secret, body, *, purpose="worker_start", node_id=NODE_ID):
    challenge = authenticator.issue_challenge(node_id, purpose=purpose)
    signature = create_signature(
        node_id, challenge.nonce, secret,
        purpose=purpose, payload_digest=execution_body_digest(body),
    )
    return challenge.nonce, signature


@pytest.mark.parametrize(
    ("body", "canonical", "digest"),
    [
        (b"{ }", b"{}", "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
        (
            {"z": [1, True, None, {"b": 2, "a": 1}], "a": "\u00e9"},
            b'{"a":"\xc3\xa9","z":[1,true,null,{"a":1,"b":2}]}',
            "ac5501bc94362574249649d22f23c33f329b7435b6b12da7af09239a0192cec8",
        ),
    ],
    ids=["empty-object", "nested-unicode"],
)
def test_execution_body_canonicalization_vectors(body, canonical, digest):
    assert canonical_execution_body(body) == canonical
    assert execution_body_digest(body) == digest


def test_execution_body_key_order_and_escape_style_do_not_change_digest():
    body = {"data": ["\u00e9", 3], "attempt_id": "test-attempt"}
    equivalent = b'{"attempt_id": "test-attempt", "data": ["\\u00e9", 3]}'
    changed = {"attempt_id": "test-attempt", "data": [3, "\u00e9"]}

    assert execution_body_digest(body) == execution_body_digest(equivalent)
    assert execution_body_digest(body) != execution_body_digest(changed)


@pytest.mark.parametrize(
    "body",
    [
        b'{"value":',
        b'{"value":"\xff"}',
        b'{"nested":{"a":1,"\\u0061":2}}',
        b'{"value":"\\ud800"}',
        b'{"value":NaN}',
        b'{"value":1e999}',
        b"[]",
        {"value": float("inf")},
        {"value": b"invalid"},
        {"value": (1, 2)},
        {"nested": {1: "invalid key"}},
        {"value": "\ud800"},
    ],
)
def test_invalid_execution_body_is_rejected(body):
    with pytest.raises(ValueError):
        execution_body_digest(body)


def test_oversized_execution_body_is_rejected():
    raw = b"{}" + b" " * MAX_EXECUTION_BODY_BYTES
    encoded_too_large = {"value": "\u00e9" * (MAX_EXECUTION_BODY_BYTES // 2)}

    for body in (raw, encoded_too_large):
        with pytest.raises(ValueError):
            execution_body_digest(body)


def test_excessive_nesting_and_cycles_are_rejected():
    nested = {}
    for _ in range(MAX_EXECUTION_JSON_DEPTH + 1):
        nested = {"nested": nested}

    cyclic = {}
    cyclic["cycle"] = cyclic

    for body in (nested, cyclic):
        with pytest.raises(ValueError):
            execution_body_digest(body)


@pytest.mark.parametrize(
    ("purpose", "expected_signature"),
    [
        ("identity", "7eb1a219279017dfaac9d6edce83df7bb7dfcbdd1f2b6fea26a9a549a7da61ac"),
        ("register", "e0622beb6451567cc24e3dbe08a9b772c938f819d18d691794ca106dcee51ff2"),
        ("heartbeat", "6321eb11acac4f3da97b3732ae29a3a186fb54e710657780db37846d23bc74df"),
        ("worker_poll", "35cb2eb83bf3d7f061fea6569d462b7d6d2a7d5e01e66f0e409c407282a2c246"),
        ("worker_start", "18156e24c21adb3e534f3cd53c58e1f7c557394f7f5ce5d83781781ed3df3b72"),
        ("worker_result", "c2dca0095aa2b554061e0a74cecb9225722394c320ae41e7eeb3a00242989cd1"),
    ],
    ids=["identity", "register", "heartbeat", *EXECUTION_PURPOSES],
)
def test_signing_reference_vectors(purpose, expected_signature):
    payload_digest = "" if purpose == "identity" else execution_body_digest({})

    signature = create_signature(
        NODE_ID, "0" * 64, "synthetic-signing-key",
        purpose=purpose, payload_digest=payload_digest,
    )

    assert signature == expected_signature


@pytest.mark.parametrize("purpose", EXECUTION_PURPOSES)
def test_correct_execution_proof_is_bound_to_purpose_and_body(credentials, purpose):
    authenticator, secret = credentials
    body = {"attempt_id": "test-attempt"}
    nonce, signature = issue_execution_proof(authenticator, secret, body, purpose=purpose)

    assert authenticator.verify_execution(NODE_ID, nonce, signature, purpose=purpose, body=body) == NODE_ID


@pytest.mark.parametrize("digest", ["", "0" * 63, "A" * 64, "g" * 64])
def test_execution_signing_rejects_invalid_payload_digests(digest):
    with pytest.raises(ValueError):
        create_signature(
            NODE_ID, "test-nonce", "synthetic-signing-key",
            purpose="worker_poll", payload_digest=digest,
        )


def test_generic_identity_proof_cannot_authorize_an_execution_operation(credentials):
    authenticator, secret = credentials
    nonce = authenticator.issue_challenge(NODE_ID).nonce
    identity_signature = create_signature(NODE_ID, nonce, secret)

    assert authenticator.verify_execution(NODE_ID, nonce, identity_signature, purpose="identity", body={}) is None
    assert authenticator.verify_execution(NODE_ID, nonce, identity_signature, purpose="worker_poll", body={}) is None
    assert authenticator.verify(NODE_ID, nonce, identity_signature) is True


def test_execution_proof_for_different_purpose_is_rejected(credentials):
    authenticator, secret = credentials
    body = {"attempt_id": "test-attempt"}
    proof = issue_execution_proof(authenticator, secret, body, purpose="worker_start")

    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_result", body=body) is None
    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_start", body=body) == NODE_ID


@pytest.mark.parametrize("invalid_body", [{"attempt_id": "other"}, b'{"attempt_id":'])
def test_changed_or_malformed_execution_body_fails_and_consumes_nonce(credentials, invalid_body):
    authenticator, secret = credentials
    body = {"attempt_id": "test-attempt"}
    proof = issue_execution_proof(authenticator, secret, body)

    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_start", body=invalid_body) is None
    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_start", body=body) is None


def test_wrong_execution_signature_fails_and_consumes_nonce(credentials):
    authenticator, secret = credentials
    nonce, signature = issue_execution_proof(authenticator, secret, {}, purpose="worker_poll")
    wrong_signature = ("a" if signature[0] != "a" else "b") + signature[1:]

    assert authenticator.verify_execution(NODE_ID, nonce, wrong_signature, purpose="worker_poll", body={}) is None
    assert authenticator.verify_execution(NODE_ID, nonce, signature, purpose="worker_poll", body={}) is None


def test_execution_proof_authenticates_nonce_owner_instead_of_identity_in_body():
    first_secret = generate_node_secret()
    second_secret = generate_node_secret()
    authenticator = IdentityAuthenticator({NODE_ID: first_secret, SECOND_NODE_ID: second_secret})
    body = {"claimed_node_id": SECOND_NODE_ID, "attempt_id": "test-attempt"}
    first_proof = issue_execution_proof(authenticator, first_secret, body)
    second_proof = issue_execution_proof(authenticator, second_secret, body, node_id=SECOND_NODE_ID)

    assert authenticator.verify_execution(SECOND_NODE_ID, *first_proof, purpose="worker_start", body=body) is None
    assert authenticator.verify_execution(NODE_ID, *first_proof, purpose="worker_start", body=body) == NODE_ID
    assert authenticator.verify_execution(SECOND_NODE_ID, *second_proof, purpose="worker_start", body=body) == SECOND_NODE_ID


def test_execution_proof_expires_at_deadline():
    now = [100.0]
    secret = generate_node_secret()
    authenticator = IdentityAuthenticator({NODE_ID: secret}, challenge_ttl=30, clock=lambda: now[0])
    proof = issue_execution_proof(authenticator, secret, {}, purpose="worker_poll")
    now[0] = 130.0

    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_poll", body={}) is None


def test_execution_proof_is_single_use_across_concurrent_verifiers(credentials):
    authenticator, secret = credentials
    body = {"attempt_id": "test-attempt", "success": True}
    proof = issue_execution_proof(authenticator, secret, body, purpose="worker_result")
    start = Barrier(2, timeout=5)

    def verify_same_proof():
        start.wait()
        return authenticator.verify_execution(NODE_ID, *proof, purpose="worker_result", body=body)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            futures = [pool.submit(verify_same_proof) for _ in range(2)]
            results = [future.result(timeout=5) for future in futures]
        finally:
            start.abort()

    assert results.count(NODE_ID) == 1
    assert results.count(None) == 1
    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_result", body=body) is None


def test_per_node_challenge_limit_applies_across_purposes_and_releases_consumed_slot():
    first_secret = generate_node_secret()
    second_secret = generate_node_secret()
    authenticator = IdentityAuthenticator(
        {NODE_ID: first_secret, SECOND_NODE_ID: second_secret},
        max_pending_challenges=4, max_pending_per_node=1,
    )
    proof = issue_execution_proof(authenticator, first_secret, {}, purpose="worker_poll")

    with pytest.raises(ValueError) as error:
        authenticator.issue_challenge(NODE_ID, purpose="worker_result")
    assert first_secret not in str(error.value)
    assert proof[1] not in str(error.value)

    assert authenticator.issue_challenge(SECOND_NODE_ID, purpose="worker_start").node_id == SECOND_NODE_ID
    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_poll", body={}) == NODE_ID
    assert authenticator.issue_challenge(NODE_ID, purpose="worker_result").node_id == NODE_ID


def test_global_challenge_limit_preserves_existing_nonces_and_reclaims_expired_slots():
    now = [100.0]
    first_secret = generate_node_secret()
    second_secret = generate_node_secret()
    authenticator = IdentityAuthenticator(
        {NODE_ID: first_secret, SECOND_NODE_ID: second_secret},
        challenge_ttl=30, clock=lambda: now[0], max_pending_challenges=1, max_pending_per_node=2,
    )
    proof = issue_execution_proof(authenticator, first_secret, {}, purpose="worker_poll")

    with pytest.raises(ValueError):
        authenticator.issue_challenge(SECOND_NODE_ID, purpose="worker_start")
    assert authenticator.verify_execution(NODE_ID, *proof, purpose="worker_poll", body={}) == NODE_ID

    expired_proof = issue_execution_proof(authenticator, first_secret, {}, purpose="worker_poll")
    now[0] = 130.0
    assert authenticator.issue_challenge(SECOND_NODE_ID, purpose="worker_result").node_id == SECOND_NODE_ID
    assert authenticator.verify_execution(NODE_ID, *expired_proof, purpose="worker_poll", body={}) is None


def _issue_inline_poll_proof(authenticator, secret):
    purpose = "worker_poll"
    nonce = authenticator.issue_challenge(NODE_ID, purpose=purpose).nonce
    body = {
        "node_id": NODE_ID,
        "nonce": nonce,
        "nested": {"signature": "signed operation data", "version": 1},
    }
    signature = create_signature(
        NODE_ID, nonce, secret, purpose=purpose, payload_digest=execution_body_digest(body),
    )
    return {**body, "signature": signature}


def test_inline_execution_digest_keeps_nested_signature(credentials):
    authenticator, secret = credentials
    proof = _issue_inline_poll_proof(authenticator, secret)

    assert authenticator.verify_execution(
        NODE_ID, proof["nonce"], proof["signature"], purpose="worker_poll",
        body=canonical_execution_body(proof), body_contains_signature=True,
    ) == NODE_ID


def test_non_inline_execution_still_signs_fields_named_signature(credentials):
    authenticator, secret = credentials
    purpose = "worker_result"
    body = {"signature": "operation data", "nested": {"signature": "nested operation data"}}
    nonce, signature = issue_execution_proof(authenticator, secret, body, purpose=purpose)

    assert authenticator.verify_execution(
        NODE_ID, nonce, signature, purpose=purpose, body=canonical_execution_body(body),
    ) == NODE_ID


@pytest.mark.parametrize(
    "tampering",
    ["nested-signature", "inline-signature", "node-selector", "nonce", "duplicate-key", "malformed"],
)
def test_invalid_inline_proofs_consume_a_matching_challenge(credentials, tampering):
    authenticator, secret = credentials
    proof = _issue_inline_poll_proof(authenticator, secret)
    correct_body = canonical_execution_body(proof)
    if tampering == "nested-signature":
        replacement = {**proof["nested"], "signature": "changed"}
        invalid_body = canonical_execution_body({**proof, "nested": replacement})
    elif tampering == "inline-signature":
        signature = proof["signature"]
        changed_signature = ("0" if signature[0] != "0" else "1") + signature[1:]
        invalid_body = canonical_execution_body({**proof, "signature": changed_signature})
    elif tampering == "node-selector":
        invalid_body = canonical_execution_body({**proof, "node_id": SECOND_NODE_ID})
    elif tampering == "nonce":
        nonce = proof["nonce"]
        changed_nonce = ("0" if nonce[0] != "0" else "1") + nonce[1:]
        invalid_body = canonical_execution_body({**proof, "nonce": changed_nonce})
    elif tampering == "duplicate-key":
        invalid_body = correct_body.replace(b'"version":1', b'"version":1,"version":2')
        assert invalid_body != correct_body
    else:
        invalid_body = correct_body[:-1]

    assert authenticator.verify_execution(
        NODE_ID, proof["nonce"], proof["signature"], purpose="worker_poll",
        body=invalid_body, body_contains_signature=True,
    ) is None
    assert authenticator.verify_execution(
        NODE_ID, proof["nonce"], proof["signature"], purpose="worker_poll",
        body=correct_body, body_contains_signature=True,
    ) is None
