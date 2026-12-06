
import pytest

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import NodeTrust, TrustStatus

from backend.scheduler.engine import SchedulerCandidate
from backend.scheduler.scorer import (
    ScorerConfig,
    SchedulerScorer,
)


def make_candidate(
    node_id="worker-001",
    version=3,
    cpu_usage=20.0,
    memory_usage=40.0,
    gpu_available=True,
    gpu_usage=30.0,
    gpu_total=16384.0,
    gpu_used=4096.0,
    latency=20.0,
    queue_depth=1,
):
    identity = NodeIdentity(
        node_id=node_id,
        name="Test Worker",
        node_type=NodeType.LOCAL_GPU,
        endpoint="http://127.0.0.1:9001",
        capabilities=["GPU", "LLM"],
    )

    runtime = NodeRuntime(
        status=RuntimeStatus.ONLINE,
        cpu_usage=cpu_usage,
        memory_usage=memory_usage,
        gpu_metrics_available=gpu_available,
        gpu_usage=gpu_usage,
        gpu_memory_total_mib=gpu_total,
        gpu_memory_used_mib=gpu_used,
        latency_ms=latency,
        queue_depth=queue_depth,
    )

    node = ComputeNode(
        identity=identity,
        trust=NodeTrust(
            status=TrustStatus.TRUSTED,
            version=version,
        ),
        runtime=runtime,
    )

    return SchedulerCandidate(
        node=node,
        trust_version=version,
        runtime_status=RuntimeStatus.ONLINE,
    )


def make_task(**kwargs):
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
        **kwargs,
    )


@pytest.fixture
def scorer():
    return SchedulerScorer()


def test_gpu_profile_is_selected(scorer):
    candidate = make_candidate()

    result = scorer.score(
        candidate,
        make_task(
            requires_gpu=True,
            min_gpu_memory_gb=4.0,
        ),
    )

    assert result.profile == "gpu"
    assert result.score is not None
    assert 0 <= result.score <= 100


def test_gpu_score_contains_expected_components(scorer):
    result = scorer.score(
        make_candidate(),
        make_task(
            requires_gpu=True,
            min_gpu_memory_gb=4.0,
        ),
    )

    names = {
        component.name
        for component in result.components
    }

    assert names == {
        "gpu_memory",
        "gpu_utilization",
        "latency",
        "queue_depth",
    }


def test_gpu_memory_score_is_calculated_correctly(scorer):
    candidate = make_candidate(
        gpu_total=16384,
        gpu_used=8192,
    )

    result = scorer.score(
        candidate,
        make_task(
            requires_gpu=True,
            min_gpu_memory_gb=4.0,
        ),
    )

    component = next(
        item for item in result.components
        if item.name == "gpu_memory"
    )

    # 8 GiB available / (2 * 4 GiB required) = 100%.
    assert component.raw_score == 100.0


def test_gpu_utilization_score_is_inverse(scorer):
    candidate = make_candidate(gpu_usage=35.0)

    result = scorer.score(
        candidate,
        make_task(requires_gpu=True),
    )

    component = next(
        item for item in result.components
        if item.name == "gpu_utilization"
    )

    assert component.raw_score == 65.0


def test_cpu_profile_is_selected(scorer):
    result = scorer.score(
        make_candidate(),
        make_task(requires_gpu=False),
    )

    assert result.profile == "cpu"
    assert result.score is not None
    assert 0 <= result.score <= 100


def test_cpu_score_contains_expected_components(scorer):
    result = scorer.score(
        make_candidate(),
        make_task(),
    )

    names = {
        component.name
        for component in result.components
    }

    assert names == {
        "cpu_headroom",
        "memory_headroom",
        "latency",
        "queue_depth",
    }


def test_cpu_headroom_score_is_inverse(scorer):
    candidate = make_candidate(cpu_usage=25.0)

    result = scorer.score(candidate, make_task())

    component = next(
        item for item in result.components
        if item.name == "cpu_headroom"
    )

    assert component.raw_score == 75.0


def test_missing_metrics_are_renormalized(scorer):
    candidate = make_candidate(
        cpu_usage=25.0,
        memory_usage=None,
        latency=None,
        queue_depth=None,
    )

    result = scorer.score(candidate, make_task())

    assert result.score == 75.0
    assert len(result.components) == 1
    assert result.components[0].weight == 1.0


def test_no_available_metrics_returns_unscored(scorer):
    candidate = make_candidate(
        cpu_usage=None,
        memory_usage=None,
        gpu_available=False,
        gpu_usage=None,
        gpu_total=None,
        gpu_used=None,
        latency=None,
        queue_depth=None,
    )

    result = scorer.score(candidate, make_task())

    assert result.score is None
    assert result.reason_code == "insufficient_metrics"
    assert result.components == ()


def test_task_latency_limit_changes_normalization(scorer):
    candidate = make_candidate(
        cpu_usage=None,
        memory_usage=None,
        latency=50.0,
        queue_depth=None,
    )

    strict = scorer.score(
        candidate,
        make_task(max_latency_ms=50.0),
    )

    relaxed = scorer.score(
        candidate,
        make_task(max_latency_ms=100.0),
    )

    assert strict.score == 50.0
    assert relaxed.score > strict.score


def test_component_weights_sum_to_one(scorer):
    result = scorer.score(
        make_candidate(),
        make_task(),
    )

    assert sum(
        item.weight for item in result.components
    ) == pytest.approx(1.0)


def test_gpu_minimum_memory_implies_gpu_profile(scorer):
    result = scorer.score(
        make_candidate(),
        make_task(
            requires_gpu=False,
            min_gpu_memory_gb=2.0,
        ),
    )

    assert result.profile == "gpu"


def test_trust_version_is_preserved(scorer):
    candidate = make_candidate(version=9)

    result = scorer.score(candidate, make_task())

    assert result.trust_version == 9
    assert result.candidate.trust_version == 9


def test_scoring_does_not_modify_candidate(scorer):
    candidate = make_candidate()

    original = candidate.node.model_dump(mode="python")

    scorer.score(
        candidate,
        make_task(),
    )

    assert candidate.node.model_dump(mode="python") == original


def test_score_all_preserves_candidate_order(scorer):
    candidates = [
        make_candidate("worker-001"),
        make_candidate("worker-002"),
        make_candidate("worker-003"),
    ]

    results = scorer.score_all(candidates, make_task())

    assert [
        result.node_id for result in results
    ] == [
        "worker-001",
        "worker-002",
        "worker-003",
    ]


def test_invalid_latency_reference_is_rejected():
    with pytest.raises(ValueError):
        ScorerConfig(latency_reference_ms=0)


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError):
        ScorerConfig(gpu_memory_weight=-0.1)


def test_zero_total_profile_weight_is_rejected():
    with pytest.raises(ValueError):
        ScorerConfig(
            gpu_memory_weight=0,
            gpu_utilization_weight=0,
            gpu_latency_weight=0,
            gpu_queue_weight=0,
        )
