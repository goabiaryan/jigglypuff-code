# Class 7

- `kernels/engineering.py` — attention kernel HBM / tile / paged gather
- `router/kv_eviction.py` — which prefixes die when a worker is over KV budget
- `router/kv_spill.py` — prefill on GPU 0, decode on GPU 1; every eviction goes to CPU
- `router/warmup.py` — faster replica warmup (fewer graphs, compile cache, prefix seed)
- `router/fabric.py` — NVLink/NVSwitch inside a node, IB/RoCE between nodes
- `router/nccl.py` — ring all-reduce / all-gather / reduce-scatter on that fabric
- `router/nixl.py` — KV transfer (shm on NVLink, GDR/UCX on RDMA, CPU if RDMA is down)
- `router/mooncake.py` — disaggregated prefill → decode. The hop itself is NIXL. The store page is http://127.0.0.1:50051.

Spin up a Lambda instance and add it to your `.env` file.

Lambda's cloud firewall only allows SSH. Leave the Step 2 SSH session open — it tunnels the lab ports. On the Mac, open only `127.0.0.1` URLs, never the public Lambda IP.

- Open WebUI — http://127.0.0.1:30030 — after Step 4. No login.
- orch-serve — http://127.0.0.1:8080 — gateway. Locust `--host` and the REPL use this.
- Error log — http://127.0.0.1:8080/logs — after Step 22. Refusals from admission and the router.
- Grafana — http://127.0.0.1:31495 — after Step 30. User `admin`. Password from Step 29.
- Locust UI — http://127.0.0.1:8089 — after Step 33. Locust's own UI, not the gateway.

---

## Laptop — kernels + eviction + warmup

Mac terminal.

```
cd jigglypuff-code/class7
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
pytest tests/
python -m kernels.engineering --q 128 --kv 2048
python -m router.kv_eviction --policy prefix_protect --need 1024
python -m router.warmup --budget 1500 --prefix 256
python -m router.fabric
python -m router.nccl
python -m router.nixl --tokens 4096
python -m router.kv_spill
```

Expect green tests. Kernel print: `naive/flash` is large on long prefill, small on decode (`--q 1`). Eviction print: `prefix_protect` drops `old-unique` and keeps `shared`. Warmup print: `speedup` vs capturing every CUDA-graph bucket. Fabric print: NVLink 900 GB/s vs one IB HDR port at 25 GB/s, a 36× gap. NCCL print: an 8-GPU all-reduce stays on NVSwitch for one node and moves to IB for two; `NCCL_IB_DISABLE=1` drops that second run to `NET/Socket`. NIXL print: a 4K-token Llama-3 70B KV block on NVLink, on GDR, and on the CPU path. Spill print: all twenty rows are `gpu-0 → cpu` with `xfer=cpu`. That command writes `traces/mooncake.json`. pytest uses the in-memory store. It does not need Redis. The cluster gateway does.

Do not start `python -m router.mooncake` here. Step 2 forwards port 50051, and a Mooncake process on the Mac makes that SSH session print `channel … connect failed` until the cluster is listening. The page comes after Step 6.

---

## Lambda cluster

### Step 1

Mac terminal, already in `jigglypuff-code/class7`.

```
bash setup/sync_to_lambda.sh
```

### Step 2

Same Mac terminal. This is the only SSH. Leave it open for the rest of the lab.

```
bash setup/ssh.sh
```

### Step 3

Same terminal — prompt is now `ubuntu@…:~/class7$`. Do not open another terminal.

```
bash setup/lambda_setup.sh
```

### Step 4

Same SSH terminal.

```
bash setup/lambda_cluster.sh
```

### Step 5

Same SSH terminal.

```
kubectl get deploy,svc,scaledobject
```

`deploy/redis` and `svc/redis` should be in that list. orch-serve reads `redis://redis:6379/0`. Admission, the queue, the router, and the error log all use that Redis.

Two GPUs are one node, not TP=2. Prefill is the pod on GPU 0. Decode is the pod on GPU 1. Tensor parallel size stays 1 on both engines. HAMi spreads them, and each slice is larger than half the card so they cannot share a GPU. Evicted KV goes to CPU over PCIe. `text-0` is `0:0`. `vision-0` is `0:1`.

### Step 6

Same SSH terminal.

```
bash setup/smoke_sliced.sh
```

Expect `SLICED SMOKE PASS`.

### Mooncake page

Steps 1–6 are done. Step 2 is still open. Do not run `python -m router.mooncake` on the Mac. The pod is already the store, and the tunnel forwards it.

New Mac terminal. Do not SSH.

```
open http://127.0.0.1:50051
```

GPU 0 is the prefill pod. GPU 1 is the decode pod. Every eviction lane goes to CPU. `GET /hops` is the same blocks as JSON.

On a laptop with no Step 2 session, the page is local. New terminal, from `class7`:

```
python -m router.mooncake
```

That process reads `traces/mooncake.json` from the spill command above. Open the same URL only when nothing else is forwarding port 50051.

---

## Fabric checks

Step 2 SSH terminal, already in `~/class7`. These are the slide commands. They ask the machine what fabric it has. Two A100s on one Lambda node usually have one NVLink between GPU 0 and GPU 1, and no InfiniBand HCA. `command not found` or an empty table is the result. The laptop `python -m router.nccl` print is the H100 budget, not this box.

### GPU

```
nvidia-smi --query-gpu=index,name,memory.used,memory.free,temperature.gpu --format=csv
```

Expect two rows. After the pods are up, the prefill process is on GPU 0 and the decode process is on GPU 1.

### NVLink and NVSwitch

```
nvidia-smi nvlink -i 0 -s
nvidia-smi nvlink -i 0 -gt d
nvidia-smi nvlink -i 1 -s
nvidia-smi nvlink -i 1 -gt d
nvidia-smi nvlink -e
nvidia-smi topo -m
```

`-i` is the GPU index. On this driver `-g` is the old counter switch and does not take a GPU number, so `-g 0` prints `Option "0" is not recognized`. `-s` is the link state. `-gt d` is the throughput counters, tx and rx payload in KiB. `-e` is the error counters. A healthy link is `Active`, with error counters at zero. `all links are inActive` means there is no NVLink bridge. In `topo -m`, `NV1` or `NV2` between GPU 0 and GPU 1 is that NVLink. `NV#` through a switch is NVSwitch, which this 2-GPU box does not have. `SYS` or `PHB` means the GPUs only meet over PCIe.

### InfiniBand port health

```
ibstat
ibstat | grep -E 'State|Physical state|Rate'
ibstatus
```

A healthy port is `State: Active`, `Physical state: LinkUp`, and a rate such as `200 Gb/sec (4X HDR)`. `State: Down` or `Polling` is a port with no cable. No HCA, or `ibstat` missing, means this node has no IB. The prefill → decode hop stays on this node: NVLink when `topo -m` shows `NV#` between the GPUs, and PCIe when it shows `SYS` or `PHB`. Eviction to CPU is always PCIe. Neither path uses InfiniBand.

### RoCE drops

```
ethtool -S eth0 | grep -iE 'discard|drop|pause' || true
```

On a RoCE fabric you want PFC pause frames and no discards. A plain Ethernet NIC often has neither.

### GPU monitor

New SSH tab. Leave the Step 2 terminal on the fabric checks. This tab stays open while you chat so you can see both cards move.

```
bash setup/ssh.sh
watch -n 1 nvidia-smi
```

Once the pods are Ready, GPU 0 memory climbs for prefill and GPU 1 memory climbs for decode. `Ctrl-C` stops the watch. Leave the tab open.

### NCCL all-reduce

The slide target is algbw above 150 GB/s on NVLink and above 20 GB/s on IB, with 8 GPUs. `nvcr.io/nvidia/nccl-tests` is not a published image, so NGC answers `repository does not exist or may require 'docker login'`. The test binary ships in the public PyTorch image. `sudo` is required because `ubuntu` cannot open `/var/run/docker.sock`. The first run downloads the image before any bandwidth line.

```
nvidia-smi -L | wc -l
sudo docker run --gpus all --rm --entrypoint mpirun nvcr.io/nvidia/pytorch:26.01-py3 \
  -np 2 --allow-run-as-root \
  /usr/local/bin/all_reduce_perf_mpi -b 512M -e 8G -f 2 -g 1
```

Set `-np` to that count, one process per GPU. Leave `-g 1`, which is one GPU per process. On this machine the two A100s meet over PCIe, so algbw stays under the 150 GB/s NVLink target. In the log, `NCCL_DEBUG=INFO` names the transport: `NVLink` inside a node, `NET/IB` across nodes, `NET/Socket` when IB was not found. The Mooncake pod already sets `NCCL_P2P_LEVEL=NVL`, `NCCL_IB_DISABLE=0`, and `NCCL_IB_HCA=mlx5_0,mlx5_1`.

Two-node IB bandwidth, only if you have a second host:

```
ib_send_bw --ib-dev=mlx5_0
ib_send_bw --ib-dev=mlx5_0 RECEIVER_IP
```

The first command is the receiver. The second is the sender.

---

## Chat in the browser

### Step 7

New Mac terminal (local). Do not SSH. Leave the Step 2 SSH terminal open.

```
open http://127.0.0.1:30030
```

Open WebUI — no username or password. If the page does not load, Step 2 is not up.

### Step 8

Same browser tab. In the model picker choose **text** (or **vision**). Send one message and wait for a reply. The UI talks to orch-serve on the cluster (`OPENAI_API_BASE_URL=http://orch-serve:8080/v1`), not to the public Lambda IP.

---

## Send traffic from the REPL

### Step 9

Same Mac terminal as Step 7.

```
cd jigglypuff-code/class7
```

### Step 10

Same Mac terminal as Step 7.

```
source .venv/bin/activate
```

### Step 11

Same Mac terminal as Step 7.

```
set -a && source .env && set +a
```

### Step 12

Same Mac terminal as Step 7. This starts the REPL — stay here through Step 20.

```
python -m gateway.repl
```

Wait for the prompt. Type **one line**, then wait for `ROUTE` and `TEXT`.

### Step 13

Same REPL. Do not open another terminal.

```
text Write one sentence about a GPU.
```

### Step 14

Same REPL.

```
vision What color is this?
```

### Step 15

Same REPL.

```
audio Transcribe: hello from class 7.
```

### Step 16

Same REPL. This is a prefill → decode KV hop. Prefill is GPU 0 and decode is GPU 1. Wait for `HANDOFF` — `kv_hop` must not be `None`. That hop also spills the block to CPU. Grafana Mooncake hops / blocks and `orch_kv_evict_cpu_total` should increment.

```
hop Write one sentence about a GPU.
```

### Step 17

Same REPL. Drops the hopped prefix so the router cannot stick to a ghost cache.

```
evict
```

Same REPL. Twenty spills, each `gpu-0 → cpu`. Open http://127.0.0.1:50051. With the Step 2 tunnel up, that is the Mooncake pod. Without the tunnel, start `python -m router.mooncake` in another terminal and the page reads `traces/mooncake.json`.

```
spill
```

Same REPL. Kernel cost model, then eviction under pressure.

```
kernel 128 2048
pressure 1024 prefix_protect
warmup 1500
warmup seed
```

### Step 18

Same REPL.

```
metrics
```

### Step 19

Same REPL.

```
profile
```

### Step 20

Same REPL. After this you are back at the shell.

```
quit
```

### Step 21

Same Mac terminal as Step 7, now a normal shell again.

```
tail -n 5 traces/requests.jsonl
```

That file is one JSON line per request. It is not the vLLM scrape. The scrape and the refusals are in Redis. The next section reads them.

---

## Store — admission, queue, router, error log

The cluster gateway scrapes each replica's `GET /metrics` about once a second and writes the sample to Redis key `class7:fleet`. Admission and the router read that cache. They do not call `/metrics` on every token.

The eight lines in each sample:

- `vllm:num_requests_running` — in the batch now
- `vllm:num_requests_waiting` — the engine's own queue
- `vllm:num_requests_waiting_by_reason` — capacity versus deferred
- `vllm:kv_cache_usage_perc` — 1.0 means full
- `vllm:prefix_cache_queries_total` — tokens asked for
- `vllm:prefix_cache_hits_total` — tokens served warm
- `vllm:request_queue_time_seconds` — how long they waited in the engine
- `vllm:time_to_first_token_seconds` — the number you promise

Admission refuses before anything is queued:

| Reason | Status | Retry-After | When |
| --- | --- | --- | --- |
| `tenant_tokens` | 429 | 2 | Token bucket is empty |
| `no_signal` | 503 | 1 | Scrape is older than 5 seconds |
| `kv_pressure` | 503 | 5 | KV usage is above 90% |
| `queue_depth` | 503 | 5 | Engine waiting is past 8 per replica, or the gateway queue is past its bound |
| `no_headroom` | 503 | 5 | Free tokens are below prompt + max_tokens |
| `deadline_unmeetable` | 429 | — | Estimated time is past the deadline. Body includes `estimate_s` |

The gateway queue is `class7:queue`. Order is earliest deadline first. A request's deadline moves earlier the longer it waits. The bound is arrival rate × 1 second, and at least 32. A request that finishes is removed, so a quiet REPL often leaves this key empty.

The router samples two eligible pods and keeps the one with more prefix overlap and less load. Load is `(waiting + running) / 8 + KV usage`. Prefix history is `class7:prefix:<pod>`: which prefix was sent where.

Refusals are appended to `class7:logs:errors`.

The Mac REPL in Steps 12–20 does not write the cluster Redis. Sourcing `.env` points `REDIS_URL` at `127.0.0.1:6379`. If nothing is listening there, the REPL keeps its own memory store. The curls below hit orch-serve, which uses the cluster Redis.

### Step 22

New Mac terminal (local). Do not SSH. Leave the Step 2 SSH terminal open.

```
curl -s http://127.0.0.1:8080/logs
```

JSON list under `errors`. Each object has `status`, `reason`, `tenant`, and `request_id`. `"errors": []` means nothing has been refused yet.

### Step 23

Same Mac terminal as Step 22.

```
curl -s http://127.0.0.1:8080/metrics | grep -E 'orch_shed_total|orch_replica_waiting|orch_replica_running|orch_kv_free_ratio'
```

`orch_replica_*` is the gateway's copy of the fleet cache. `orch_shed_total` counts refusals by reason.

### Step 24

Step 2 SSH terminal. Already on the GPU box. Do not SSH again.

```
kubectl exec deploy/redis -- redis-cli HKEYS class7:fleet
```

One field per pod. The value is the last scrape of the eight lines above.

### Step 25

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli LRANGE class7:logs:errors 0 5
```

Same refusals as Step 22, read from Redis.

### Step 26

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli HGETALL class7:queue
```

Requests still waiting. Empty is normal after a short REPL request. It fills when arrivals pass the queue bound.

### Step 27

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli KEYS 'class7:prefix:*'
```

One key per pod that has been sent a prefix. `HGETALL` on one of those keys shows prefix hash to token count. That is the history the router sticks to.

Same SSH terminal. The hop record is a second key, one field per request:

```
kubectl exec deploy/redis -- redis-cli HGETALL class7:kv
```

That value matches the Mooncake block: source, destination, token count, byte size, transfer backend, fabric, latency, and `moved_at`. It is hop metadata, not the GPU blocks.

Same SSH terminal. The spill records are a third key, one field per eviction. `src` is `gpu-0`. `dst` is `cpu` on every row.

```
kubectl exec deploy/redis -- redis-cli HGETALL class7:spill
```

On the Mac, with the Step 2 tunnel still open, the Mooncake store is already forwarded:

```
open http://127.0.0.1:50051
```

That page is the store. The KV move section draws each hop as prefill on GPU 0 → decode on GPU 1. The KV eviction section is the spill: every block moves to CPU (`xfer=cpu`, amber). The newest lane keeps moving. `GET /hops` is the same blocks as JSON. `GET /metrics` is the counters Grafana plots.

Redis still keeps a copy on `class7:kv` and `class7:spill`. The Redis page at http://127.0.0.1:6390 does not draw them.

```
python -m store.page
```

---

## Day 2 — Grafana

### Step 28

Step 2 SSH terminal (already on the GPU box). Do not SSH again. Cluster from Step 4 must be up.

```
bash setup/day2_observability.sh
```

Wait until it finishes. The last lines print the Grafana NodePort and the admin password. Copy the password now.

### Step 29

Same SSH terminal as Step 28. Run this if you missed the password.

```
kubectl -n monitoring get secret grafana -o jsonpath='{.data.admin-password}' | base64 -d; echo
```

Username is always `admin`. Password is the string that just printed — it is different every install. Do not commit it.

kv547u56860709707007666

### Step 30

New Mac terminal (local), or the Step 7 Mac terminal. Do not SSH.

```
open http://127.0.0.1:31495
```

Log in as `admin` with the password from Step 29. Dashboards are under **Dashboards** — names start with `Class 7 /`. They stay mostly flat until Locust is running.

---

## Locust

### Step 31

Same Mac terminal as Step 30. Do not SSH.

```
pip install -r requirements-load.txt
```

### Step 32

Same Mac terminal as Step 31. Locust holds this terminal until you stop it with Ctrl-C.

```
locust -f app/locustfile.py --host http://127.0.0.1:8080
```

Wait until the terminal says the web UI is on port 8089.

### Step 33

New Mac terminal (local). Do not SSH. Leave Locust running.

```
open http://127.0.0.1:8089
```

### Step 34

Same Locust browser tab. Do not change the host — it must stay `http://127.0.0.1:8080`.

Set **Number of users** to `4` and **Ramp up** (spawn rate) to `2`. Click **Start**. Let it run at least one minute so Grafana `rate()` panels have samples. Then click **Stop**. A burst of `429` / `tenant_tokens` is admission doing its job.

---

## Crew flood + Grafana walk

### Step 35

Same Mac terminal as Step 33 (the one that is not blocked by Locust). Do not SSH.

```
ORCH_URL=http://127.0.0.1:8080/v1 python -m app.crew_flood --rounds 48 --workers 8
```

### Step 36

Mac browser, Grafana already open at http://127.0.0.1:31495. Open the Class 7 dashboards in this order:

1. Class 7 / Cluster
2. Class 7 / Success and failures
3. Class 7 / Overview (metrics.py)
4. Class 7 / Gateway + admission
5. Class 7 / Router
6. Class 7 / KEDA
7. Class 7 / HAMi slices
8. Class 7 / Mooncake KV
9. Class 7 / Pods and replicas
10. Class 7 / vLLM — the eight scraped lines, including waiting-by-reason and engine queue time

Mooncake hops stay `0` until Step 16 `hop`. That same hop spills once to CPU, so `orch_kv_evict_cpu_total` leaves `0` there too. `spill` in Step 17 fills twenty CPU spills. `orch_kv_evict_gpu_total` stays `0`. Overflow / sticky stay `0` unless those paths fire. Shed reasons show up on Class 7 / Gateway + admission and Class 7 / Success and failures after Step 22.

### Step 37

Step 2 SSH terminal. Already on the box — do not SSH again.

```
curl -sf http://127.0.0.1:8080/metrics | head
```

### Step 38

Same SSH terminal as Step 37.

```
curl -sf http://127.0.0.1:50051/metrics
```

### Step 39

Terminate your Lambda instance hahaha!!!
