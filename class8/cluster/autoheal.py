from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

HOST_ACTIONS = frozenset({"restart-k3s", "reboot"})
CLUSTER_ACTIONS = frozenset({"cordon", "taint", "delete-pod"})
CRASH_DELETE_APPS = frozenset({"orch-serve", "redis", "mooncake-store", "open-webui"})
LEAVE_APPS = frozenset({"vllm-prefill", "vllm-decode"})
REPLACE_COMMAND = "terraform apply -replace=lambdalabs_instance.gpu"
STATE_PATH = "/var/lib/jigglypuff/autoheal-status.json"
SNAPSHOT_DIR = "/var/lib/rancher/k3s/server/db/snapshots"


@dataclass
class Policy:
    not_ready_after_s: int = 300
    crash_restarts: int = 5
    restart_k3s: bool = True
    reboot: bool = False
    cooldown_s: int = 3600
    max_restarts: int = 3
    max_reboots: int = 1

    @classmethod
    def from_env(cls) -> Policy:
        def flag(name: str, default: bool) -> bool:
            raw = os.environ.get(name)
            if raw is None or raw.strip() == "":
                return default
            return raw.strip().lower() in {"1", "true", "yes", "on"}

        def integer(name: str, default: int) -> int:
            raw = os.environ.get(name)
            if raw is None or raw.strip() == "":
                return default
            return int(raw)

        return cls(
            not_ready_after_s=integer("AUTOHEAL_NOT_READY_S", 300),
            crash_restarts=integer("AUTOHEAL_CRASH_RESTARTS", 5),
            restart_k3s=flag("AUTOHEAL_RESTART_K3S", True),
            reboot=flag("AUTOHEAL_REBOOT", False),
            cooldown_s=integer("AUTOHEAL_COOLDOWN_S", 3600),
            max_restarts=integer("AUTOHEAL_MAX_RESTARTS", 3),
            max_reboots=integer("AUTOHEAL_MAX_REBOOTS", 1),
        )


@dataclass
class NodeView:
    name: str
    ready: bool
    not_ready_for_s: int
    gpu_ok: bool
    cordoned: bool
    gpu_sick_taint: bool


@dataclass
class PodView:
    name: str
    app: str
    waiting_reason: str
    restarts: int


def _unix(ts: str) -> int:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return int(datetime.fromisoformat(ts).timestamp())


def nodes_from_api(doc: dict, now: int) -> list[NodeView]:
    views: list[NodeView] = []
    for item in doc.get("items", []):
        meta = item.get("metadata") or {}
        spec = item.get("spec") or {}
        status = item.get("status") or {}
        conds = {c.get("type"): c for c in status.get("conditions") or []}
        ready_c = conds.get("Ready") or {}
        ready = ready_c.get("status") == "True"
        if ready:
            not_ready_for = 0
        else:
            ts = ready_c.get("lastTransitionTime")
            not_ready_for = max(0, now - _unix(ts)) if ts else 10**9
        taints = spec.get("taints") or []
        sick = any(t.get("key") == "gpu" and t.get("value") == "sick" for t in taints)
        views.append(
            NodeView(
                name=meta["name"],
                ready=ready,
                not_ready_for_s=not_ready_for,
                gpu_ok=True,
                cordoned=bool(spec.get("unschedulable")),
                gpu_sick_taint=sick,
            )
        )
    return views


def pods_from_api(doc: dict, namespace: str = "default") -> list[PodView]:
    views: list[PodView] = []
    for item in doc.get("items", []):
        meta = item.get("metadata") or {}
        ns = meta.get("namespace")
        if namespace and ns and ns != namespace:
            continue
        reason = ""
        restarts = 0
        for st in (item.get("status") or {}).get("containerStatuses") or []:
            restarts = max(restarts, int(st.get("restartCount") or 0))
            waiting = (st.get("state") or {}).get("waiting") or {}
            if waiting.get("reason") == "CrashLoopBackOff":
                reason = "CrashLoopBackOff"
        labels = meta.get("labels") or {}
        views.append(
            PodView(
                name=meta["name"],
                app=str(labels.get("app") or ""),
                waiting_reason=reason,
                restarts=restarts,
            )
        )
    return views


def host_view(name: str, *, k3s_active: bool, gpu_ok: bool) -> NodeView:
    return NodeView(
        name=name,
        ready=k3s_active,
        not_ready_for_s=0 if k3s_active else 10**9,
        gpu_ok=gpu_ok,
        cordoned=False,
        gpu_sick_taint=False,
    )


def apply_local_gpu(nodes: list[NodeView], hostname: str, gpu_ok: bool) -> list[NodeView]:
    """nvidia-smi ran on this box. Only this node inherits that result."""
    if not nodes:
        return nodes
    targets = {nodes[0].name} if len(nodes) == 1 else {hostname}
    return [replace(node, gpu_ok=gpu_ok) if node.name in targets else node for node in nodes]


def decide(
    nodes: list[NodeView],
    pods: list[PodView],
    *,
    policy: Policy,
    last_restart_unix: int,
    now: int,
    restarts_done: int = 0,
    reboots_done: int = 0,
) -> list[dict]:
    actions: list[dict] = []
    cooled = now - last_restart_unix >= policy.cooldown_s

    for node in nodes:
        sick_long = (not node.ready) and node.not_ready_for_s >= policy.not_ready_after_s
        cordon_queued = False
        if sick_long and not node.cordoned:
            actions.append({"action": "cordon", "node": node.name, "reason": "not-ready"})
            cordon_queued = True
        if not node.gpu_ok and not node.cordoned and not cordon_queued:
            actions.append({"action": "cordon", "node": node.name, "reason": "gpu-down"})
        if not node.gpu_ok and not node.gpu_sick_taint:
            actions.append(
                {
                    "action": "taint",
                    "node": node.name,
                    "taint": "gpu=sick:NoSchedule",
                    "reason": "gpu-down",
                }
            )
        if sick_long and node.gpu_ok and policy.restart_k3s and cooled and restarts_done < policy.max_restarts:
            actions.append({"action": "restart-k3s", "node": node.name, "reason": "not-ready"})
            cooled = False
        elif sick_long and node.gpu_ok and policy.restart_k3s and restarts_done >= policy.max_restarts:
            actions.append(
                {
                    "action": "leave",
                    "node": node.name,
                    "reason": "restart-cap",
                    "command": REPLACE_COMMAND,
                }
            )

        if not node.gpu_ok:
            can_reboot = policy.reboot and cooled and reboots_done < policy.max_reboots
            if can_reboot:
                actions.append({"action": "reboot", "node": node.name, "reason": "gpu-down"})
                cooled = False
            elif not policy.reboot or reboots_done >= policy.max_reboots:
                actions.append(
                    {
                        "action": "leave",
                        "node": node.name,
                        "reason": "replace-instance",
                        "command": REPLACE_COMMAND,
                    }
                )

    for pod in pods:
        if pod.waiting_reason != "CrashLoopBackOff":
            continue
        if pod.restarts < policy.crash_restarts:
            continue
        if pod.app in LEAVE_APPS:
            actions.append(
                {"action": "leave", "pod": pod.name, "app": pod.app, "reason": "weight-load"}
            )
        elif pod.app in CRASH_DELETE_APPS:
            actions.append(
                {
                    "action": "delete-pod",
                    "pod": pod.name,
                    "app": pod.app,
                    "reason": "crash-loop",
                }
            )
        else:
            actions.append(
                {"action": "leave", "pod": pod.name, "app": pod.app, "reason": "unknown-app"}
            )
    return actions


def for_runner(runner: str, actions: list[dict]) -> list[dict]:
    if runner == "host":
        allowed = HOST_ACTIONS
    elif runner == "cluster":
        allowed = CLUSTER_ACTIONS
    else:
        raise ValueError(f"runner must be host or cluster, got {runner}")
    return [a for a in actions if a["action"] in allowed]


def ordered_apply(actions: list[dict]) -> list[dict]:
    """Cordon and delete while the API is up. Restart k3s after that."""
    return for_runner("cluster", actions) + for_runner("host", actions)


def snapshot_stale(newest_unix: int | None, now: int, max_age_s: int = 7 * 3600) -> bool:
    if newest_unix is None:
        return True
    return now - newest_unix > max_age_s


def next_status(
    previous: dict,
    actions: list[dict],
    now: int,
    *,
    gpu_ok: bool,
    k3s_active: bool,
    etcd_snapshot_stale: bool,
    nodes_healthy: bool,
    commit: bool,
) -> dict:
    last = int(previous.get("last_restart_unix") or 0)
    restarts = int(previous.get("restart_count") or 0)
    reboots = int(previous.get("reboot_count") or 0)
    if nodes_healthy:
        restarts = 0
        reboots = 0
    elif commit:
        if any(a["action"] == "restart-k3s" for a in actions):
            restarts += 1
            last = now
        if any(a["action"] == "reboot" for a in actions):
            reboots += 1
            last = now
    return {
        "ts": now,
        "gpu_ok": gpu_ok,
        "k3s_active": k3s_active,
        "etcd_snapshot_stale": etcd_snapshot_stale,
        "last_restart_unix": last,
        "restart_count": restarts,
        "reboot_count": reboots,
        "planned": actions,
        "apply": ordered_apply(actions),
    }


def kubectl_bin() -> list[str]:
    if shutil.which("kubectl"):
        return ["kubectl"]
    k3s = "/usr/local/bin/k3s"
    if os.path.exists(k3s):
        return [k3s, "kubectl"]
    return ["kubectl"]


def _read_json(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json(path: str, doc: dict) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _run(argv: list[str]) -> None:
    subprocess.run(argv, check=False)


def _nvidia_ok() -> bool:
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], check=False, capture_output=True)
    except OSError:
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _systemctl_active(unit: str) -> bool:
    proc = subprocess.run(["systemctl", "is-active", "--quiet", unit], check=False)
    return proc.returncode == 0


def _newest_snapshot_unix(directory: str = SNAPSHOT_DIR) -> int | None:
    try:
        files = [p for p in Path(directory).iterdir() if p.is_file()]
    except OSError:
        return None
    if not files:
        return None
    return int(max(p.stat().st_mtime for p in files))


def _from_api(gpu_ok: bool, now: int) -> tuple[list[NodeView] | None, list[PodView]]:
    env = os.environ.copy()
    env.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")
    base = kubectl_bin()
    nodes = subprocess.run(base + ["get", "nodes", "-o", "json"], check=False, capture_output=True, text=True, env=env)
    if nodes.returncode != 0:
        return None, []
    pods = subprocess.run(
        base + ["get", "pods", "-n", "default", "-o", "json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if pods.returncode != 0:
        return None, []
    try:
        node_doc = json.loads(nodes.stdout)
        pod_doc = json.loads(pods.stdout)
    except json.JSONDecodeError:
        return None, []
    hostname = os.uname().nodename
    return apply_local_gpu(nodes_from_api(node_doc, now), hostname, gpu_ok), pods_from_api(pod_doc)


def _apply(actions: list[dict]) -> None:
    env = os.environ.copy()
    env.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")
    kube = kubectl_bin()
    for action in actions:
        kind = action["action"]
        if kind == "cordon":
            _run(kube + ["cordon", action["node"]])
        elif kind == "taint":
            _run(kube + ["taint", "node", action["node"], action["taint"], "--overwrite"])
        elif kind == "delete-pod":
            _run(kube + ["delete", "pod", "-n", "default", action["pod"], "--wait=false"])
        elif kind == "restart-k3s":
            _run(["systemctl", "restart", "k3s"])
        elif kind == "reboot":
            _run(["systemctl", "reboot"])


def run_once(*, dry_run: bool = False, state_path: str = STATE_PATH) -> dict:
    policy = Policy.from_env()
    now = int(time.time())
    previous = _read_json(state_path)
    gpu_ok = _nvidia_ok()
    k3s_active = _systemctl_active("k3s")
    nodes, pods = _from_api(gpu_ok, now)
    if nodes is None:
        nodes = [host_view(os.uname().nodename, k3s_active=k3s_active, gpu_ok=gpu_ok)]
        pods = []
    actions = decide(
        nodes,
        pods,
        policy=policy,
        last_restart_unix=int(previous.get("last_restart_unix") or 0),
        now=now,
        restarts_done=int(previous.get("restart_count") or 0),
        reboots_done=int(previous.get("reboot_count") or 0),
    )
    if not dry_run:
        _apply(ordered_apply(actions))
    healthy = bool(nodes) and all(node.ready and node.gpu_ok for node in nodes)
    doc = next_status(
        previous,
        actions,
        now,
        gpu_ok=gpu_ok,
        k3s_active=k3s_active,
        etcd_snapshot_stale=snapshot_stale(_newest_snapshot_unix(), now),
        nodes_healthy=healthy,
        commit=not dry_run,
    )
    if not dry_run:
        _write_json(state_path, doc)
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Heal the gateway node.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.once:
        parser.error("pass --once")
    if sys.platform == "darwin":
        print("Autoheal runs on the GPU node. On the laptop, run pytest.", file=sys.stderr)
        return 2
    doc = run_once(dry_run=args.dry_run)
    print(json.dumps(doc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
