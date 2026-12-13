# Class 8

Class 7 is the gateway. This class ships that gateway as a platform: Terraform launches the GPU instance, Ansible converges k3s, HAMi, KEDA, and the class 7 manifests, and a host timer covers a NotReady node, a GPU that fell off the bus, and a crash loop that is not vLLM compiling.

The gateway code stays in `class7`. Ansible copies that tree to `/home/ubuntu/class7`. `orch-serve` and Mooncake still mount it. This class adds the owner, the heal loop, and the cluster policy the lab scripts left out.

`terraform apply` launches a Lambda instance and the account is billed until `terraform destroy`. The default type is `gpu_1x_a10`, which is one GPU. The class 7 prefill/decode split wants two. Set `instance_type_name` to a 2× type your account can launch. Lambda's firewall still allows SSH only. On the Mac, open `127.0.0.1`, the same URLs as class 7.

---

## Laptop — the contracts

Mac terminal. No cloud account.

```
cd jigglypuff-code/class8
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
pytest tests/
```

Expect green. The tests lock the slice math, the heal decisions, and the Terraform and Ansible contracts. They do not talk to Lambda.

---

## Ship

### Step 1

Lambda API key in the shell. An SSH public key already on the account, named in `ssh_key_name`.

```
cp .env.example .env
cp terraform/terraform.tfvars.example terraform/terraform.tfvars
```

Edit `terraform.tfvars`: region, instance type, key name, path to the private key on this laptop. Edit `.env` so `LAMBDA_SSH_KEY` is that same private key.

```
export LAMBDALABS_API_KEY=...
```

Leave the key out of `terraform.tfvars`. The provider reads the environment. `create_ssh_key = true` uploads `ssh_public_key`. An empty public key would make Lambda generate a private key into Terraform state. The precondition rejects that.

### Step 2

```
cd terraform
terraform init
terraform plan
terraform apply
```

`plan` shows one instance. `node_count` is fixed at 1: the manifests bind `hostPort` and the class 7 tree to a single node. State is local. It holds the instance id you will `-replace`. Copy it somewhere that survives this laptop. Do not commit it.

### Step 3

From `class8`:

```
make inventory
```

That writes `ansible/inventory/hosts.yml` from `terraform output`. The file is gitignored.

### Step 4

```
make converge
```

On the instance, in order:

1. `nvidia-smi` must already work. The role does not install a driver over the Lambda image.
2. k3s, nvidia as the default runtime, kubeconfig mode `644`, etcd snapshots every 6 hours, 8 kept.
3. HAMi `2.9.0` and KEDA, same charts as class 7.
4. `setup/sync_trees.sh` copies `class7` and `class8` to the node. `.env`, `.venv`, and `terraform.tfstate` stay on the laptop.
5. GPU slice math from `cluster/slice.py` fills `hami-lambda.yaml`. Two GPUs: each pod asks for half the card plus 2 GiB, so prefill and decode cannot share a card. One large card: the 22528 / 27648 split. One smaller card: the manifest's 16384 MiB stays.
6. Redis, orch-serve, both ScaledObjects, Open WebUI.
7. Baseline pod security on `default`, PriorityClasses, PodDisruptionBudgets.
8. Patches: Redis AOF on `/var/lib/jigglypuff/redis`, and a priority class on each deployment. The vLLM strategy is `Recreate`, so the priority patch restarts the engines once. The rollout wait covers that restart.
9. systemd timer `jigglypuff-autoheal.timer`, every minute.

The first converge waits on vLLM. Budget is 30 minutes per engine.

`HF_TOKEN` in the environment becomes `secret/hf-token` before the engines start. Omit it for a public model.

### Step 5

New Mac terminal. Leave it open.

```
bash setup/ssh.sh
```

Same forwards as class 7. `LAMBDA` can stay empty: the script reads `terraform output -raw public_ip`.

- Open WebUI — http://127.0.0.1:30030
- orch-serve — http://127.0.0.1:8080
- Mooncake — http://127.0.0.1:50051
- Grafana — http://127.0.0.1:31495 after Day 2

### Step 6

On the box, the timer already ran. Read what it decided:

```
python3 -m cluster.autoheal --once --dry-run
cat /var/lib/jigglypuff/autoheal-status.json
systemctl status jigglypuff-autoheal.timer
```

`--dry-run` prints the plan and does not cordon, delete, or restart. A healthy node is an empty `planned` list.

From the laptop, the same pass with apply:

```
make heal
```

---

## Day 2

```
make day2
```

Prometheus, Grafana, DCGM, the class 7 dashboards, and three alert rules: `NodeNotReady`, `PodCrashLooping` (15 minutes, past the vLLM startup probe), `GpuXid`. Alertmanager stays off. The rules show in the Prometheus UI. The timer is what acts. Shed traffic is the gateway doing its job. There is no alert on `orch_shed_total`.

Grafana admin password is printed at the end of the role. User `admin`.

---

## When a GPU falls off

`nvidia-smi -L` fails. The next timer pass cordons the node and sets taint `gpu=sick:NoSchedule`, so HAMi cannot place an engine on a dead card. `AUTOHEAL_REBOOT` is false. The status file's `leave` entry carries:

```
terraform apply -replace=lambdalabs_instance.gpu
```

Run that from `class8/terraform`, then `make inventory` and `make converge`. The healer does not run Terraform. Replacing the instance deletes the local disk, including the Redis AOF and the etcd snapshots, unless you attached a Lambda filesystem in `file_system_names`.

Turn reboot on only in `ansible/playbooks/group_vars/all.yml` (`autoheal_reboot: true`) and converge again. The cap is one reboot. The pass after that is the replace command, not another reboot.

A NotReady node whose GPU is fine is a kubelet problem. The timer cordons it and runs `systemctl restart k3s`, at most once per hour, at most three times. The fourth pass names the replace command. Counts reset after the node is Ready and `nvidia-smi` works.

vLLM in `CrashLoopBackOff` is left alone (`reason: weight-load`). Deleting it spends the compile again. `orch-serve`, `redis`, `mooncake-store`, and `open-webui` are deleted after 5 restarts so the kubelet starts a fresh pod. Any other app is left alone.

---

## Cluster practice

The timer is on the host, as root. It uses `/etc/rancher/k3s/k3s.yaml`, and from the host `127.0.0.1:6443` is the API. API actions run first (cordon, taint, delete the pod). `systemctl restart k3s` runs last. There is no CronJob: a Pod's `127.0.0.1` is not the host, and the restart would kill the Pod that requested it.

etcd snapshots are scheduled in `/etc/rancher/k3s/config.yaml`. The status file sets `etcd_snapshot_stale` when the newest snapshot is missing or older than 7 hours. The timer does not restore. A restore is `k3s server --cluster-reset` during a window you chose, from a snapshot you named. Automatic restore on a live node is how a cluster deletes itself.

PodDisruptionBudgets use `maxUnavailable: 1` and `unhealthyPodEvictionPolicy: AlwaysAllow`. On one replica, a drain is an outage and the drain is allowed to finish. `minAvailable: 1` on one replica would block the drain. Two gateway replicas is the point where that budget becomes `minAvailable: 1`. This class does not pretend the single replica is highly available.

Priority classes are `platform-critical` (Redis, orch-serve, Mooncake), `inference` (the engines), `interactive` (Open WebUI). `preemptionPolicy: Never` on all three. Scheduler preemption of vLLM throws away the compile. Under node pressure the kubelet still sheds the lower class first, so the UI goes before the engines, and the engines go before Redis.

Redis runs with AOF on `/var/lib/jigglypuff/redis`, fsync every second, plus a ping probe. Admission, the queue, and the error log survive a pod restart. They live on this node's disk.

`default` is labeled `pod-security.kubernetes.io/enforce: baseline`. Baseline allows the `hostPath` and `hostPort` this gateway uses and rejects privileged pods. The device plugin stays in `kube-system`.

GPU counts stay in the HAMi manifest. There is no LimitRange and no ResourceQuota on `default`. A quota on `nvidia.com/gpu` fights the slice math the moment the card size changes, and a LimitRange would inject CPU limits the engines do not set.

`k8s-config/cluster/networkpolicy.yaml` is the allow list: inside the namespace, DNS to `kube-system`, scrape from `monitoring` and `keda`, egress 443 for weights, and the service ports the SSH tunnel hits. Ansible does not apply it. k3s with flannel does not enforce NetworkPolicy. Applying the file today would read as a lock that is not there. Install Cilium or Calico, apply the file, and watch a pod pull weights before you trust it.

---

## Tear down

```
cd terraform
terraform destroy
```
