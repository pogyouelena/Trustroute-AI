"""Unit tests for isolated, startup-evidence-based capability validation."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import MappingProxyType

import pytest

from backend.models.task import TaskType
from worker.capability_validation import (
    CapabilityIssueCode,
    CapabilityKind,
    CapabilityPolicy,
    CapabilityValidationStatus,
    CapabilityValidator,
)
from worker.executor import ExecutionOutcome
from worker.handler_registry import HandlerRegistry, HandlerSpec


CLASSIFICATION = TaskType.CLASSIFICATION
EMBEDDING = TaskType.EMBEDDING
WAIT_SECONDS = 10
PRIVATE_MARKER = "private test payload and credential"


def _handler(grant):
    return ExecutionOutcome(success=True)


def _spec(task_type=CLASSIFICATION, capabilities=("classification",), **fields):
    return HandlerSpec(task_type, capabilities, fields.pop("handler", _handler), **fields)


def _policy():
    return CapabilityPolicy(
        {CLASSIFICATION: ("classification",), EMBEDDING: ("embedding",)},
        {CLASSIFICATION: ("cpu_compute",), EMBEDDING: ("cpu_compute",)},
    )


def _issues(result, task_type):
    return [issue.code for issue in result.issues if issue.task_type is task_type]


class _SnapshotView:
    """Expose intentionally inconsistent evidence without mutating a real registry."""

    def __init__(self, registered, startup):
        self._registered = MappingProxyType(dict(registered))
        self._startup = startup

    def registered_snapshot(self):
        return self._registered

    @property
    def snapshot(self):
        return self._startup

    def register(self, spec):
        pytest.fail("Validation must not register a handler")

    def ready(self):
        pytest.fail("Validation must not run a live readiness check")


def test_valid_handler_contributes_only_declared_capability_with_registered_source():
    registry = HandlerRegistry((_spec(),))

    result = CapabilityValidator.validate(registry, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.VERIFIED
    assert result.by_task_type[CLASSIFICATION] == ("classification",)
    assert result.capabilities == ("classification",)
    assert len(result.sources["classification"]) == 1
    source = result.sources["classification"][0]
    assert source.task_type is CLASSIFICATION
    assert source.kind is CapabilityKind.TASK
    assert _issues(result, CLASSIFICATION) == []


def test_unregistered_task_types_report_no_capabilities():
    result = CapabilityValidator.validate(HandlerRegistry(), _policy())

    assert set(result.statuses) == set(TaskType)
    assert set(result.by_task_type) == set(TaskType)
    for task_type in TaskType:
        assert result.statuses[task_type] is CapabilityValidationStatus.NOT_REGISTERED
        assert result.by_task_type[task_type] == ()
        assert _issues(result, task_type) == [CapabilityIssueCode.HANDLER_NOT_REGISTERED]
    assert result.capabilities == ()
    assert result.sources == {}


@pytest.mark.parametrize("registration", ["failed-health", "after-startup"])
def test_registered_handler_without_startup_evidence_stays_unverified(registration):
    if registration == "failed-health":
        registry = HandlerRegistry((_spec(health_check=lambda: False),))
    else:
        registry = HandlerRegistry()
        registry.register(_spec())
    assert registry.is_registered(CLASSIFICATION)

    result = CapabilityValidator.validate(registry, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.NOT_READY
    assert result.capabilities == ()
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.HANDLER_NOT_READY]


@pytest.mark.parametrize("key", ["classification", "unknown", 1])
def test_invalid_registered_task_keys_are_rejected_without_echoing_input(key):
    spec = _spec()
    registry = HandlerRegistry((spec,))
    view = _SnapshotView({key: spec}, registry.snapshot)

    result = CapabilityValidator.validate(view, _policy())

    assert CapabilityIssueCode.UNKNOWN_TASK_TYPE in _issues(result, None)
    assert result.by_task_type[CLASSIFICATION] == ()
    assert result.capabilities == ()


def test_registry_key_mismatch_rejects_the_entire_task_type():
    classification = _spec()
    embedding = _spec(EMBEDDING, ("embedding",))
    registry = HandlerRegistry((classification, embedding))
    view = _SnapshotView({CLASSIFICATION: embedding, EMBEDDING: embedding}, registry.snapshot)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.HANDLER_BINDING_MISMATCH]
    assert result.by_task_type[CLASSIFICATION] == ()
    assert result.by_task_type[EMBEDDING] == ("embedding",)
    assert result.capabilities == ("embedding",)


def test_startup_binding_matches_only_the_identical_callable():
    class AlwaysEqualHandler:
        def __call__(self, grant):
            pytest.fail("Validation invoked a handler")

        def __eq__(self, other):
            return True

    registered = AlwaysEqualHandler()
    startup = AlwaysEqualHandler()
    spec = _spec(handler=registered)
    registry = HandlerRegistry((spec,))
    invalid_startup = replace(registry.snapshot, handlers=MappingProxyType({CLASSIFICATION: startup}))
    view = _SnapshotView(registry.registered_snapshot(), invalid_startup)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.HANDLER_BINDING_MISMATCH]
    assert result.capabilities == ()


def test_plain_string_startup_key_cannot_prove_enum_handler_readiness():
    spec = _spec()
    registry = HandlerRegistry((spec,))
    invalid_startup = replace(registry.snapshot, handlers=MappingProxyType({"classification": spec.handler}))
    view = _SnapshotView(registry.registered_snapshot(), invalid_startup)

    result = CapabilityValidator.validate(view, _policy())

    assert CapabilityIssueCode.UNKNOWN_TASK_TYPE in _issues(result, None)
    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.NOT_READY
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.HANDLER_NOT_READY]
    assert result.capabilities == ()


def test_contradictory_startup_status_cannot_prove_readiness():
    spec = _spec()
    registry = HandlerRegistry((spec,))
    previous_status, = registry.snapshot.statuses
    invalid_startup = replace(registry.snapshot, statuses=(replace(previous_status, ready=False),))
    view = _SnapshotView(registry.registered_snapshot(), invalid_startup)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is not CapabilityValidationStatus.VERIFIED
    assert result.capabilities == ()


def test_duplicate_startup_status_cannot_prove_readiness():
    spec = _spec()
    registry = HandlerRegistry((spec,))
    startup_status, = registry.snapshot.statuses
    invalid_startup = replace(registry.snapshot, statuses=(startup_status, startup_status))
    view = _SnapshotView(registry.registered_snapshot(), invalid_startup)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is not CapabilityValidationStatus.VERIFIED
    assert result.capabilities == ()


def test_startup_evidence_cannot_be_reused_for_changed_declared_labels():
    spec = _spec()
    registry = HandlerRegistry((spec,))
    modified_spec = replace(spec, capabilities=("classification", "cpu_compute"))
    view = _SnapshotView({CLASSIFICATION: modified_spec}, registry.snapshot)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.HANDLER_BINDING_MISMATCH]
    assert result.capabilities == ()


def test_invalid_handler_spec_is_rejected_without_exposing_its_representation():
    class UnvalidatedSpec(HandlerSpec):
        def __post_init__(self):
            pass

    real = _spec()
    registry = HandlerRegistry((real,))
    forged = UnvalidatedSpec(CLASSIFICATION, [PRIVATE_MARKER], real.handler)
    view = _SnapshotView({CLASSIFICATION: forged}, registry.snapshot)

    result = CapabilityValidator.validate(view, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.INVALID_HANDLER_SPEC]
    assert result.capabilities == ()
    assert PRIVATE_MARKER not in repr(result)


@pytest.mark.parametrize("tag", [PRIVATE_MARKER, "gpu__compute", "gpu/cpu", "x" * 65])
def test_malformed_capability_label_rejects_all_labels_for_that_task_type(tag):
    registry = HandlerRegistry((_spec(capabilities=("classification", tag)),))

    result = CapabilityValidator.validate(registry, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.INVALID_CAPABILITY]
    assert result.by_task_type[CLASSIFICATION] == ()
    assert result.capabilities == ()
    assert tag not in repr(result)


def test_undeclared_policy_entry_fails_closed_even_for_ready_handler():
    result = CapabilityValidator.validate(HandlerRegistry((_spec(),)), CapabilityPolicy({}))

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.CAPABILITY_NOT_ALLOWED]
    assert result.capabilities == ()


@pytest.mark.parametrize("defined", [False, True])
def test_empty_declaration_does_not_create_capabilities_or_implicitly_define_policy(defined):
    registry = HandlerRegistry((_spec(capabilities=()),))
    policy = CapabilityPolicy({CLASSIFICATION: ()} if defined else {})

    result = CapabilityValidator.validate(registry, policy)

    if defined:
        assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.VERIFIED
        assert _issues(result, CLASSIFICATION) == []
    else:
        assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
        assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.CAPABILITY_NOT_ALLOWED]
    assert result.capabilities == ()
    assert result.sources == {}


def test_task_type_cannot_inherit_exclusive_label_of_another_task():
    registry = HandlerRegistry((
        _spec(capabilities=("classification", "embedding")),
        _spec(EMBEDDING, ("embedding",)),
    ))

    result = CapabilityValidator.validate(registry, _policy())

    assert result.statuses[CLASSIFICATION] is CapabilityValidationStatus.REJECTED
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.CAPABILITY_NOT_ALLOWED]
    assert result.by_task_type[CLASSIFICATION] == ()
    assert result.by_task_type[EMBEDDING] == ("embedding",)
    assert tuple(source.task_type for source in result.sources["embedding"]) == (EMBEDDING,)


def test_shared_resource_tag_requires_explicit_grant_for_each_task():
    registry = HandlerRegistry((
        _spec(capabilities=("classification", "cpu_compute")),
        _spec(EMBEDDING, ("embedding", "cpu_compute")),
    ))
    policy = CapabilityPolicy(
        {CLASSIFICATION: ("classification",), EMBEDDING: ("embedding",)},
        {EMBEDDING: ("cpu_compute",)},
    )

    result = CapabilityValidator.validate(registry, policy)

    assert result.by_task_type[CLASSIFICATION] == ()
    assert _issues(result, CLASSIFICATION) == [CapabilityIssueCode.CAPABILITY_NOT_ALLOWED]
    assert result.by_task_type[EMBEDDING] == ("cpu_compute", "embedding")


def test_capability_order_is_deterministic_and_shared_sources_are_not_lost():
    policy = CapabilityPolicy(
        {CLASSIFICATION: ("classification",), EMBEDDING: ("embedding",)},
        {CLASSIFICATION: ("local_processing", "cpu_compute"), EMBEDDING: ("cpu_compute",)},
    )
    specs = (
        _spec(EMBEDDING, ("embedding", "cpu_compute")),
        _spec(capabilities=("local_processing", "cpu_compute", "classification", "cpu_compute")),
    )

    first = CapabilityValidator.validate(HandlerRegistry(specs), policy)
    second = CapabilityValidator.validate(HandlerRegistry(reversed(specs)), policy)

    assert first.by_task_type[CLASSIFICATION] == ("classification", "cpu_compute", "local_processing")
    assert first.capabilities == ("classification", "cpu_compute", "embedding", "local_processing")
    assert {source.task_type for source in first.sources["cpu_compute"]} == {CLASSIFICATION, EMBEDDING}
    assert all(source.kind is CapabilityKind.RESOURCE for source in first.sources["cpu_compute"])
    assert first.capabilities == second.capabilities
    assert first.by_task_type == second.by_task_type
    assert first.sources == second.sources
    assert first.issues == second.issues


def test_policy_is_immutable_and_detached_from_caller_mappings_and_collections():
    task_labels = ["classification"]
    resource_labels = ["cpu_compute"]
    inputs = {CLASSIFICATION: task_labels}
    resources = {CLASSIFICATION: resource_labels}
    policy = CapabilityPolicy(inputs, resources)
    task_labels.append("embedding")
    resource_labels.append("local_processing")
    inputs.clear()
    resources.clear()

    with pytest.raises(TypeError):
        policy.task_capabilities[CLASSIFICATION] = frozenset()
    with pytest.raises(TypeError):
        policy.resource_capabilities[CLASSIFICATION] = frozenset()
    with pytest.raises(AttributeError):
        policy.task_capabilities = {}
    assert set(policy.task_capabilities[CLASSIFICATION]) == {"classification"}
    assert set(policy.resource_capabilities[CLASSIFICATION]) == {"cpu_compute"}


@pytest.mark.parametrize(
    ("tasks", "resources"),
    [
        pytest.param({"classification": ("classification",)}, None, id="plain-string-task-key"),
        pytest.param({CLASSIFICATION: ("gpu/cpu",)}, None, id="invalid-tag"),
        pytest.param({CLASSIFICATION: ("classification",), EMBEDDING: ("classification",)}, None, id="exclusive-tag-has-two-owners"),
        pytest.param({CLASSIFICATION: ("classification",)}, {EMBEDDING: ("classification",)}, id="exclusive-tag-cannot-be-resource"),
    ],
)
def test_invalid_or_ambiguous_policy_is_rejected(tasks, resources):
    with pytest.raises(ValueError):
        CapabilityPolicy(tasks, resources)


def test_verified_capabilities_and_nested_metadata_are_immutable():
    result = CapabilityValidator.validate(HandlerRegistry((_spec(),)), _policy())

    with pytest.raises(TypeError):
        result.by_task_type[CLASSIFICATION] = ()
    with pytest.raises(TypeError):
        result.statuses[CLASSIFICATION] = CapabilityValidationStatus.REJECTED
    with pytest.raises(TypeError):
        result.sources["classification"] = ()
    with pytest.raises(AttributeError):
        result.sources["classification"][0].task_type = EMBEDDING
    with pytest.raises(AttributeError):
        result.capabilities += ("embedding",)
    with pytest.raises(AttributeError):
        result.issues[0].task_type = EMBEDDING


def test_validation_reads_each_snapshot_once_without_invoking_or_mutating_registry(monkeypatch):
    callbacks = []

    def initialize():
        callbacks.append("initialize")

    def health_check():
        callbacks.append("health")
        return True

    def handler(grant):
        callbacks.append("handler")
        return ExecutionOutcome(success=True)

    class CountingRegistry(HandlerRegistry):
        registered_reads = 0
        startup_reads = 0

        def registered_snapshot(self):
            self.registered_reads += 1
            return super().registered_snapshot()

        @property
        def snapshot(self):
            self.startup_reads += 1
            return super().snapshot

    spec = _spec(initialize=initialize, health_check=health_check, handler=handler)
    registry = CountingRegistry((spec,))
    registered_before = HandlerRegistry.registered_snapshot(registry)
    startup_before = HandlerRegistry.snapshot.fget(registry)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Capability validation attempted to change the registry or refresh readiness")

    monkeypatch.setattr(registry, "register", unexpected_call)
    monkeypatch.setattr(registry, "ready", unexpected_call)
    assert callbacks == ["initialize", "health"]

    result = CapabilityValidator.validate(registry, _policy())

    assert result.capabilities == ("classification",)
    assert (registry.registered_reads, registry.startup_reads) == (1, 1)
    assert callbacks == ["initialize", "health"]
    assert HandlerRegistry.registered_snapshot(registry) == registered_before
    assert HandlerRegistry.snapshot.fget(registry) is startup_before
    assert registry.get(CLASSIFICATION) is spec


def test_concurrent_registration_does_not_enter_an_in_progress_validation():
    captured = Event()
    continue_validation = Event()

    class PausingRegistry(HandlerRegistry):
        def registered_snapshot(self):
            snapshot = super().registered_snapshot()
            captured.set()
            assert continue_validation.wait(WAIT_SECONDS), "Timed out waiting for concurrent registration"
            return snapshot

    registry = PausingRegistry((_spec(),))
    startup_before = registry.snapshot
    policy = _policy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(CapabilityValidator.validate, registry, policy)
        try:
            assert captured.wait(WAIT_SECONDS), "Validation did not capture the registered inventory"
            registry.register(_spec(EMBEDDING, ("embedding",)))
        finally:
            continue_validation.set()
        captured_result = future.result(timeout=WAIT_SECONDS)

    assert captured_result.statuses[EMBEDDING] is CapabilityValidationStatus.NOT_REGISTERED
    assert captured_result.capabilities == ("classification",)
    assert registry.is_registered(EMBEDDING)
    assert registry.snapshot is startup_before
    current_result = CapabilityValidator.validate(registry, policy)
    assert current_result.statuses[EMBEDDING] is CapabilityValidationStatus.NOT_READY
    assert current_result.capabilities == captured_result.capabilities
