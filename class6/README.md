# Class 6

Class 9b stack plus three new files:

- `kernels/engineering.py` — attention kernel HBM / tile / paged gather
- `router/kv_eviction.py` — which prefixes die when a worker is over KV budget
- `router/warmup.py` — faster replica warmup (fewer graphs, compile cache, prefix seed)
- `router/nccl.py` / `router/nixl.py` — empty KV hop backends (`KV_BACKEND=nccl|nixl`). Lab default is mooncake.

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
cd jigglypuff-code/class6
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
pytest tests/
python -m kernels.engineering --q 128 --kv 2048
python -m router.kv_eviction --policy prefix_protect --need 1024
python -m router.warmup --budget 1500 --prefix 256
```

Expect green tests. Kernel print: `naive/flash` is large on long prefill, small on decode (`--q 1`). Eviction print: `prefix_protect` drops `old-unique` and keeps `shared`. Warmup print: `speedup` vs capturing every CUDA-graph bucket. pytest uses the in-memory store. It does not need Redis. The cluster gateway does.

---

## Lambda cluster

### Step 1

Mac terminal, already in `jigglypuff-code/class6`.

```
bash setup/sync_to_lambda.sh
```

### Step 2

Same Mac terminal. This is the only SSH. Leave it open for the rest of the lab.

```
bash setup/ssh.sh
```

### Step 3

Same terminal — prompt is now `ubuntu@…:~/class6$`. Do not open another terminal.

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

### Step 6

Same SSH terminal.

```
bash setup/smoke_sliced.sh
```

Expect `SLICED SMOKE PASS`.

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
cd jigglypuff-code/class6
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
audio Transcribe: hello from class 6.
```

### Step 16

Same REPL. This is a prefill → decode KV hop. Wait for `HANDOFF` — `kv_hop` must not be `None`. Grafana Mooncake hops / blocks should increment.

```
hop Write one sentence about a GPU.
```

### Step 17

Same REPL. Drops the hopped prefix so the router cannot stick to a ghost cache.

```
evict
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

The cluster gateway scrapes each replica's `GET /metrics` about once a second and writes the sample to Redis key `class6:fleet`. Admission and the router read that cache. They do not call `/metrics` on every token.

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

The gateway queue is `class6:queue`. Order is earliest deadline first. A request's deadline moves earlier the longer it waits. The bound is arrival rate × 1 second, and at least 32. A request that finishes is removed, so a quiet REPL often leaves this key empty.

The router samples two eligible pods and keeps the one with more prefix overlap and less load. Load is `(waiting + running) / 8 + KV usage`. Prefix history is `class6:prefix:<pod>`: which prefix was sent where.

Refusals are appended to `class6:logs:errors`.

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
kubectl exec deploy/redis -- redis-cli HKEYS class6:fleet
```

One field per pod. The value is the last scrape of the eight lines above.

### Step 25

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli LRANGE class6:logs:errors 0 5
```

Same refusals as Step 22, read from Redis.

### Step 26

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli HGETALL class6:queue
```

Requests still waiting. Empty is normal after a short REPL request. It fills when arrivals pass the queue bound.

### Step 27

Same SSH terminal as Step 24.

```
kubectl exec deploy/redis -- redis-cli KEYS 'class6:prefix:*'
```

One key per pod that has been sent a prefix. `HGETALL` on one of those keys shows prefix hash to token count. That is the history the router sticks to.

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

### Step 30

New Mac terminal (local), or the Step 7 Mac terminal. Do not SSH.

```
open http://127.0.0.1:31495
```

Log in as `admin` with the password from Step 29. Dashboards are under **Dashboards** — names start with `Class 6 /`. They stay mostly flat until Locust is running.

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

Mac browser, Grafana already open at http://127.0.0.1:31495. Open the Class 6 dashboards in this order:

1. Class 6 / Cluster
2. Class 6 / Success and failures
3. Class 6 / Overview (metrics.py)
4. Class 6 / Gateway + admission
5. Class 6 / Router
6. Class 6 / KEDA
7. Class 6 / HAMi slices
8. Class 6 / Mooncake KV
9. Class 6 / Pods and replicas
10. Class 6 / vLLM — the eight scraped lines, including waiting-by-reason and engine queue time

Mooncake hops stay `0` until Step 16 `hop`. Evicts stay `0` until Step 17 `evict`. Overflow / sticky stay `0` unless those paths fire. Shed reasons show up on Class 6 / Gateway + admission and Class 6 / Success and failures after Step 22.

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
