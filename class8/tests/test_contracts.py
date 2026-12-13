from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_terraform_launches_one_lambda_gpu_and_keeps_keys_out_of_state() -> None:
    versions = _read("terraform/versions.tf")
    variables = _read("terraform/variables.tf")
    main = _read("terraform/main.tf")
    outputs = _read("terraform/outputs.tf")
    assert 'source  = "elct9620/lambdalabs"' in versions
    assert "api_key" not in versions
    assert "node_count == 1" in variables
    assert "hostPort" in variables
    assert "private key" in variables.lower() or "private_key" in variables
    assert 'public_key = var.ssh_public_key' in main
    assert "length(var.ssh_public_key) > 0" in main
    assert "lambdalabs_instance" in main
    assert "lambdalabs_instance.gpu.id" in outputs
    assert ".private_key" not in outputs
    assert "lambdalabs_ssh_key" not in outputs
    assert "terraform apply -replace=lambdalabs_instance.gpu" in outputs
    tree = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "terraform").glob("*.tf"))
    assert "LAMBDALABS_API_KEY" not in tree
    assert 'api_key = "' not in tree


def test_ansible_converges_class7_and_leaves_day2_and_netpol_off() -> None:
    site = _read("ansible/playbooks/site.yml")
    platform = _read("ansible/roles/platform/tasks/main.yml")
    charts = _read("ansible/roles/charts/files/install_charts.sh")
    k3s = _read("ansible/roles/k3s/templates/config.yaml.j2")
    group = _read("ansible/playbooks/group_vars/all.yml")
    sync = _read("setup/sync_trees.sh")
    unit = _read("ansible/roles/autoheal/templates/jigglypuff-autoheal.service.j2")
    assert "baseline" in site and "k3s" in site and "platform" in site and "autoheal" in site
    assert "day2" in site and "never" in site
    assert "sync_trees.sh" in platform
    assert "class7" in sync and ".env" in sync and "tfstate" in sync
    assert "hami-lambda.yaml" in platform
    assert "networkpolicy.yaml" not in platform
    assert "keda-prefill.yaml" in platform and "keda-decode.yaml" in platform
    assert "orch-serve.yaml" in platform
    assert 'hami_chart_version: "2.9.0"' in group
    assert "HAMI_VERSION" in charts
    assert "deviceSplitCount=4" in charts
    assert "default-runtime: nvidia" in k3s
    assert "etcd-snapshot-schedule-cron" in k3s
    assert "etcd-snapshot-retention: 8" in k3s
    assert "autoheal_reboot: false" in group
    assert "AUTOHEAL_REBOOT" in unit
    assert "systemctl" not in _read("k8s-config/cluster/pdb.yaml")
    assert "kind: CronJob" not in "\n".join(
        p.read_text(encoding="utf-8") for p in (ROOT / "k8s-config").rglob("*.yaml")
    )


def test_cluster_policy_matches_the_one_node_gateway() -> None:
    pdb = _read("k8s-config/cluster/pdb.yaml")
    priority = _read("k8s-config/cluster/priority.yaml")
    redis = _read("k8s-config/cluster/patches/redis.yaml")
    alerts = _read("k8s-config/cluster/prometheus-alerts.yaml")
    netpol = _read("k8s-config/cluster/networkpolicy.yaml")
    assert pdb.count("unhealthyPodEvictionPolicy: AlwaysAllow") == 6
    assert "maxUnavailable: 1" in pdb
    assert "minAvailable:" not in pdb
    assert "preemptionPolicy: Never" in priority
    assert "value: 1000000" in priority
    assert "value: 100000" in priority
    assert "value: 10000" in priority
    assert "globalDefault: false" in priority
    assert "--appendonly" in redis
    assert "/var/lib/jigglypuff/redis" in redis
    assert "platform-critical" in _read("k8s-config/cluster/patches/orch-serve.yaml")
    assert "priorityClassName: inference" in _read("k8s-config/cluster/patches/vllm-prefill.yaml")
    assert "priorityClassName: interactive" in _read("k8s-config/cluster/patches/open-webui.yaml")
    assert "NodeNotReady" in alerts and "PodCrashLooping" in alerts and "GpuXid" in alerts
    assert "{{" not in alerts
    assert "policyTypes" in netpol
    assert "platform-default-deny" in netpol
    assert "platform-allow" in netpol
    assert "pod-security.kubernetes.io/enforce: baseline" in _read("k8s-config/cluster/namespace.yaml")
