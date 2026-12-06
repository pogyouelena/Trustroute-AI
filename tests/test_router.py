
import pytest

from backend.models.identity import NodeIdentity, NodeType
from backend.models.node import ComputeNode
from backend.models.runtime_state import NodeRuntime, RuntimeStatus
from backend.models.task import TaskRequest, TaskType
from backend.models.trust_state import NodeTrust, TrustStatus

from backend.scheduler.engine import SchedulerCandidate
from backend.scheduler.scorer import ScoredCandidate
from backend.scheduler.router import SchedulerRouter


def make_scored(
    node_id,
    score,
    latency=20.0,
    queue_depth=1,
    version=3,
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

    candidate = SchedulerCandidate(
        node=node,
        trust_version=version,
        runtime_status=RuntimeStatus.ONLINE,
    )

    return ScoredCandidate(
        candidate=candidate,
        score=score,
        profile="cpu",
        components=(),
        reason_code=(
            "scored"
            if score is not None
            else "insufficient_metrics"
        ),
    )


def make_task():
    return TaskRequest(
        task_type=TaskType.LLM_INFERENCE,
    )


@pytest.fixture
def router():
    return SchedulerRouter()


def test_router_selects_highest_score(router):
    candidates = [
        make_scored("worker-001", 75.0),
        make_scored("worker-002", 92.0),
        make_scored("worker-003", 83.0),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_node_id == "worker-002"
    assert result.reason_code == "selected"


def test_router_ranks_candidates_descending(router):
    candidates = [
        make_scored("worker-001", 75.0),
        make_scored("worker-002", 92.0),
        make_scored("worker-003", 83.0),
    ]

    result = router.route(make_task(), candidates)

    assert [
        candidate.node_id
        for candidate in result.ranked_candidates
    ] == [
        "worker-002",
        "worker-003",
        "worker-001",
    ]


def test_router_uses_latency_as_first_tiebreaker(router):
    candidates = [
        make_scored("worker-001", 90.0, latency=30.0),
        make_scored("worker-002", 90.0, latency=10.0),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_node_id == "worker-002"


def test_router_uses_queue_as_second_tiebreaker(router):
    candidates = [
        make_scored(
            "worker-001",
            90.0,
            latency=10.0,
            queue_depth=3,
        ),
        make_scored(
            "worker-002",
            90.0,
            latency=10.0,
            queue_depth=1,
        ),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_node_id == "worker-002"


def test_router_uses_node_id_as_final_tiebreaker(router):
    candidates = [
        make_scored("worker-002", 90.0, latency=10.0, queue_depth=1),
        make_scored("worker-001", 90.0, latency=10.0, queue_depth=1),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_node_id == "worker-001"


def test_unscored_candidate_is_not_selected(router):
    candidates = [
        make_scored("worker-001", None),
        make_scored("worker-002", 80.0),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_node_id == "worker-002"
    assert len(result.unscored_candidates) == 1
    assert result.unscored_candidates[0].node_id == "worker-001"


def test_all_unscored_candidates_return_no_selection(router):
    candidates = [
        make_scored("worker-001", None),
        make_scored("worker-002", None),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected is None
    assert result.reason_code == "no_scoreable_candidates"


def test_empty_candidates_return_no_selection(router):
    result = router.route(make_task(), [])

    assert result.selected is None
    assert result.reason_code == "no_candidates"


def test_selected_trust_version_is_preserved(router):
    candidates = [
        make_scored("worker-001", 90.0, version=12),
    ]

    result = router.route(make_task(), candidates)

    assert result.selected_trust_version == 12


def test_task_id_is_preserved(router):
    task = make_task()

    result = router.route(
        task,
        [make_scored("worker-001", 90.0)],
    )

    assert result.task_id == task.task_id


def test_duplicate_node_ids_are_rejected(router):
    candidates = [
        make_scored("worker-001", 90.0),
        make_scored("worker-001", 80.0),
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate node ID",
    ):
        router.route(make_task(), candidates)


@pytest.mark.parametrize(
    "invalid_score",
    [-1.0, 100.1, float("inf"), float("nan")],
)
def test_invalid_scores_are_rejected(router, invalid_score):
    candidates = [
        make_scored("worker-001", invalid_score),
    ]

    with pytest.raises(ValueError, match="Invalid score"):
        router.route(make_task(), candidates)


def test_ranking_does_not_modify_candidates(router):
    candidates = [
        make_scored("worker-001", 75.0),
        make_scored("worker-002", 90.0),
    ]

    original_ids = [
        candidate.node_id for candidate in candidates
    ]

    router.route(make_task(), candidates)

    assert [
        candidate.node_id for candidate in candidates
    ] == original_ids
