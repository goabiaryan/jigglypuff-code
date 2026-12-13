from __future__ import annotations

import cluster.autoheal as autoheal
from cluster.autoheal import (
    CRASH_DELETE_APPS,
    LEAVE_APPS,
    REPLACE_COMMAND,
    Policy,
    PodView,
    apply_local_gpu,
    decide,
    for_runner,
    host_view,
    next_status,
    nodes_from_api,
    ordered_apply,
    pods_from_api,
    snapshot_stale,
)

NOW = 1_000_000


def _node(**overrides):
    base = dict(
        name="gpu",
        ready=True,
        not_ready_for_s=0,
        gpu_ok=True,
        cordoned=False,
        gpu_sick_taint=False,
    )
    base.update(overrides)
    return host_view("unused", k3s_active=True, gpu_ok=True).__class__(**base)


def test_laptop_does_not_heal(monkeypatch) -> None:
    monkeypatch.setattr(autoheal.sys, "platform", "darwin")
    assert autoheal.main(["--once", "--dry-run"]) == 2


def test_reboot_defaults_off() -> None:
    assert Policy().reboot is False
    assert Policy.from_env().reboot is False


def test_ready_node_is_a_no_op() -> None:
    actions = decide([_node()], [], policy=Policy(), last_restart_unix=0, now=NOW)
    assert actions == []


def test_not_ready_cordons_and_restarts_once() -> None:
    node = _node(ready=False, not_ready_for_s=300)
    actions = decide([node], [], policy=Policy(), last_restart_unix=0, now=NOW)
    kinds = [a["action"] for a in actions]
    assert kinds == ["cordon", "restart-k3s"]
    assert for_runner("cluster", actions)[0]["action"] == "cordon"
    assert for_runner("host", actions)[0]["action"] == "restart-k3s"
    assert ordered_apply(actions)[-1]["action"] == "restart-k3s"


def test_not_ready_inside_the_cooldown_does_not_restart() -> None:
    node = _node(ready=False, not_ready_for_s=300, cordoned=True)
    actions = decide([node], [], policy=Policy(), last_restart_unix=NOW - 10, now=NOW)
    assert actions == []


def test_restart_cap_names_the_replace() -> None:
    node = _node(ready=False, not_ready_for_s=300, cordoned=True)
    actions = decide(
        [node],
        [],
        policy=Policy(),
        last_restart_unix=0,
        now=NOW,
        restarts_done=3,
    )
    assert actions == [
        {"action": "leave", "node": "gpu", "reason": "restart-cap", "command": REPLACE_COMMAND}
    ]
    assert for_runner("host", actions) == []


def test_dead_gpu_on_a_not_ready_node_does_not_restart_k3s() -> None:
    node = _node(ready=False, not_ready_for_s=600, gpu_ok=False)
    actions = decide([node], [], policy=Policy(), last_restart_unix=0, now=NOW)
    assert not any(a["action"] == "restart-k3s" for a in actions)
    assert any(a["reason"] == "replace-instance" for a in actions)


def test_dead_gpu_cordons_and_does_not_reboot_or_restart_k3s() -> None:
    node = _node(gpu_ok=False)
    actions = decide([node], [], policy=Policy(), last_restart_unix=0, now=NOW)
    kinds = [a["action"] for a in actions]
    assert "reboot" not in kinds
    assert "restart-k3s" not in kinds
    assert {"action": "cordon", "node": "gpu", "reason": "gpu-down"} in actions
    assert any(a["action"] == "taint" and a["taint"] == "gpu=sick:NoSchedule" for a in actions)
    assert any(a["reason"] == "replace-instance" and a["command"] == REPLACE_COMMAND for a in actions)


def test_reboot_is_once() -> None:
    policy = Policy(reboot=True)
    node = _node(gpu_ok=False)
    first = decide([node], [], policy=policy, last_restart_unix=0, now=NOW, reboots_done=0)
    assert any(a["action"] == "reboot" for a in first)
    assert not any(a["reason"] == "replace-instance" for a in first)
    second = decide([node], [], policy=policy, last_restart_unix=0, now=NOW, reboots_done=1)
    assert not any(a["action"] == "reboot" for a in second)
    assert any(a["reason"] == "replace-instance" for a in second)


def test_vllm_crashloop_is_left_alone() -> None:
    pod = PodView("vllm-prefill-0", "vllm-prefill", "CrashLoopBackOff", 20)
    actions = decide([_node()], [pod], policy=Policy(), last_restart_unix=0, now=NOW)
    assert actions == [
        {"action": "leave", "pod": "vllm-prefill-0", "app": "vllm-prefill", "reason": "weight-load"}
    ]
    assert for_runner("cluster", actions) == []


def test_gateway_crashloop_is_deleted_after_the_threshold() -> None:
    below = PodView("orch-serve-0", "orch-serve", "CrashLoopBackOff", 4)
    above = PodView("orch-serve-0", "orch-serve", "CrashLoopBackOff", 5)
    assert decide([_node()], [below], policy=Policy(), last_restart_unix=0, now=NOW) == []
    actions = decide([_node()], [above], policy=Policy(), last_restart_unix=0, now=NOW)
    assert actions[0]["action"] == "delete-pod"
    assert actions[0]["app"] in CRASH_DELETE_APPS
    assert "vllm-prefill" in LEAVE_APPS


def test_unknown_crashloop_is_not_deleted() -> None:
    pod = PodView("surprise-0", "surprise", "CrashLoopBackOff", 9)
    actions = decide([_node()], [pod], policy=Policy(), last_restart_unix=0, now=NOW)
    assert actions[0]["reason"] == "unknown-app"
    assert for_runner("cluster", actions) == []


def test_nodes_from_api_and_local_gpu() -> None:
    doc = {
        "items": [
            {
                "metadata": {"name": "box"},
                "spec": {"unschedulable": False, "taints": []},
                "status": {
                    "conditions": [
                        {
                            "type": "Ready",
                            "status": "False",
                            "lastTransitionTime": "2026-12-13T00:00:00Z",
                        }
                    ]
                },
            }
        ]
    }
    now = int(__import__("datetime").datetime.fromisoformat("2026-12-13T00:10:00+00:00").timestamp())
    nodes = apply_local_gpu(nodes_from_api(doc, now), "box", False)
    assert nodes[0].ready is False
    assert nodes[0].not_ready_for_s == 600
    assert nodes[0].gpu_ok is False


def test_pods_from_api_ignores_other_namespaces() -> None:
    doc = {
        "items": [
            {
                "metadata": {"name": "a", "namespace": "kube-system", "labels": {"app": "redis"}},
                "status": {"containerStatuses": [{"restartCount": 9, "state": {"waiting": {"reason": "CrashLoopBackOff"}}}]},
            },
            {
                "metadata": {"name": "b", "namespace": "default", "labels": {"app": "redis"}},
                "status": {"containerStatuses": [{"restartCount": 2, "state": {"running": {}}}]},
            },
        ]
    }
    pods = pods_from_api(doc)
    assert [p.name for p in pods] == ["b"]


def test_status_resets_when_the_node_recovers() -> None:
    doc = next_status(
        {"restart_count": 2, "reboot_count": 1, "last_restart_unix": 10},
        [],
        NOW,
        gpu_ok=True,
        k3s_active=True,
        etcd_snapshot_stale=False,
        nodes_healthy=True,
        commit=True,
    )
    assert doc["restart_count"] == 0
    assert doc["reboot_count"] == 0


def test_dry_run_does_not_move_the_cooldown() -> None:
    actions = [{"action": "restart-k3s", "node": "gpu", "reason": "not-ready"}]
    doc = next_status(
        {"last_restart_unix": 0, "restart_count": 0, "reboot_count": 0},
        actions,
        NOW,
        gpu_ok=True,
        k3s_active=False,
        etcd_snapshot_stale=True,
        nodes_healthy=False,
        commit=False,
    )
    assert doc["last_restart_unix"] == 0
    assert doc["restart_count"] == 0
    committed = next_status(
        {"last_restart_unix": 0, "restart_count": 0, "reboot_count": 0},
        actions,
        NOW,
        gpu_ok=True,
        k3s_active=False,
        etcd_snapshot_stale=True,
        nodes_healthy=False,
        commit=True,
    )
    assert committed["last_restart_unix"] == NOW
    assert committed["restart_count"] == 1


def test_missing_etcd_snapshot_is_stale() -> None:
    assert snapshot_stale(None, NOW) is True
    assert snapshot_stale(NOW - 60, NOW) is False
    assert snapshot_stale(NOW - 8 * 3600, NOW) is True
