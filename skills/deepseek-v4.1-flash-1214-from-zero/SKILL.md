---
name: deepseek-v4.1-flash-1214-from-zero
description: >-
  Deploy DeepSeek-V4.1-Flash-1214 from scratch on 4× DGX Spark (GB10) in a switchless ConnectX-7
  ring, TP4, with the pico-dgx-ds4 engine and dsfront frontend: prerequisites, build, fleet file,
  download the checkpoint, convert per-rank weights, pack the Engram shards, start the service
  with the 1214 chat encoding, and validate. Use when the user has no working
  DeepSeek-V4.1-Flash ring yet and wants to install 1214 (not upgrade an existing 1017 install).
---

# DeepSeek-V4.1-Flash-1214 from zero (4× DGX Spark ring, pico-dgx-ds4)

Audience: a fresh 4-box cluster with **nothing installed yet**. For a cluster already serving
DeepSeek-V4.1-Flash-1017, use the companion skill `deepseek-v4.1-flash-1214-upgrade` instead
(only three things change there).

Reference walkthrough with measured data:
<https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark>

## 1. Prerequisites (check before doing anything else)

**Hardware / wiring**

- 4× NVIDIA DGX Spark (GB10, 128 GiB unified memory), named rank 0..3 here, rank 0 can ssh the
  other three without a password.
- A **directed ring** of ConnectX-7 links: rank r's port f0 (RDMA devices `NEXT_DEV0`,
  `NEXT_DEV1`, PCI domains 0 and 2) to rank r+1's port f1 (`PREV_DEV0`, `PREV_DEV1`);
  rank 3's f0 to rank 0's f1. Each link end has its own IPv4 address in its own /24, RoCE v2 GID
  at one index everywhere (upstream `micro/ring_links.sh` shows what worked).
- Every box: Ubuntu 24.04, kernel 7.0.0-1019-nvidia, driver 580.178.04, rdma-core 50, and
  **booted with `kho=off`** (otherwise `ibv_reg_mr` fails; `grep -o kho=off /proc/cmdline`).
- Disk: per box ~77.7 GB (its weight file) + ~50.7 GB (its Engram shards) + 64 GiB spill;
  on rank 0 also the 475.3 GiB checkpoint plus room for one rank's output files.
  Each rank needs ~90 GiB of memory when serving.

**Software on rank 0**

- CUDA 13.0 (`/usr/local/cuda-13.0`), `libibverbs-dev`, CMake ≥ 3.28, g++ 13.3 (C++20),
  Rust toolchain (cargo 1.97), Python 3.12.

**Checkpoint**

- `deepseek-ai/DeepSeek-V4.1-Flash-1214` — 48 safetensors, 475.3 GiB.
  `https://hf-mirror.com` mirrors it when huggingface.co is unreachable.

## 2. Get the stack and build (on rank 0)

```bash
git clone https://github.com/Picom-code/pico-dgx-ds4.git
cd pico-dgx-ds4/ds41f-4xgx10-switchless
cmake -S engine -B engine/build && cmake --build engine/build -j4     # ~1 min
(cd frontend && cargo build --release -j4)                            # ~15 s after crates fetched
```

Binaries: `engine/build/server/dsgb10_rank`, `engine/build/weights/dsw_convert`,
`engine/build/weights/dsw_verify`, `engine/build/engram/engram_pack`,
`frontend/target/release/dsfront`.

> If you also want the vision encoder sidecar (image chat), the checkpoint's `inference/` code and
> `tools/vision/vision_encoder.py` in this repo are what served `:18950` here.

## 3. Write the fleet file

Copy `fleet/homelab.conf` to e.g. `fleet/cluster.conf` and fill in your boxes:
`RANK<r>_SSH`, `RANK<r>_HOSTNAME`, ring addresses `RANK<r>_NEXT_IP0/1`, `RANK<r>_PREV_IP0/1`,
`RANK<r>_WEIGHTS`, `RANK<r>_ENGRAM`, `RANK<r>_HASHMAP`, `RANK<r>_SPILL`, `NEXT_DEV*`/`PREV_DEV*`
and `GID_INDEX`. `export FLEET=$PWD/fleet/cluster.conf` for the scripts (`service.sh` installs it
beside the engine on every box as `fleet.conf`).

Before the ring starts, check the GID at `GID_INDEX` on all 4 devices of each box against the
addresses in the file (the engine checks this at start and stops naming a mismatch).

## 4. Download the checkpoint (475.3 GiB)

```bash
./scripts/dl-1214.sh                      # from this tutorial repo
```

- manifest from the HF API (size + sha256), aria2c 8 conns × 4 shards, resume;
- **do not** use huggingface_hub / hf_transfer (stalls on large shards; refuses http >50 GB);
- drop page cache every 5 min (`posix_fadvise`, no root) — 475 GiB of cache will blow the
  116 GiB unified-memory budget of the box;
- expect ~50 MB/s, ~2.5 h, 48/48 sha256 OK, 476 GiB on disk.

Keep this checkpoint on rank 0: the vision encoder reads 266 `vision.*` / `aligner.*` /
`image_*` tensors from `model.safetensors.index.json` + 34 shards.

## 5. Convert the four weight files + verify byte-for-byte

```bash
B=engine/build/weights CKPT=~/dsv41-model-1214 OUT=~/dsgb10-1214/weights
$B/dsw_convert --ckpt $CKPT --rank 0 --plan        # sanity: 1,609 tensors, 72.38 GiB/rank
for r in 0 1 2 3; do
  $B/dsw_convert --ckpt $CKPT --rank $r --out $OUT/rank$r.dsw --world 4 --threads 8 --mem-gib 6
  $B/dsw_verify  --ckpt $CKPT --file $OUT/rank$r.dsw --threads 4
done
```

- conversion needs the GPU (~1.2 GB VRAM + 6 GiB RAM): do NOT run it while something else is
  serving; `dsw_convert` takes ~0.6 GB/s (2 ranks in parallel: 6–8 min for all four);
- every rank's file must be exactly **77,719,715,840 bytes** (72.38 GiB);
- `dsw_verify` must report 0 differences (it un-tiles and compares every byte).

## 6. Pack the Engram shards + build the hash map

```bash
E=engine/build/engram
for r in 0 1 2 3; do $E/engram_pack $CKPT ~/dsgb10-1214/engram-1214 $r; done   # ~2 min/rank
python3 engine/engram/py/make_hashmap_stdlib.py $CKPT ~/dsgb10-1214/engram_hashmap.bin
```

- `engram-l1-r{r}of4.bin` = 25,344,411,184 B; `engram-l14-r{r}of4.bin` =
  25,345,104,976 B (r0/r2) or 25,345,105,240 B (r1/r3);
- `engram_hashmap.bin` = 518,048 B (the script fails unless it is the exact map the engine was
  validated with);
- Engram layers are 1 and 14 (from `config.json` `engram_layer_ids`).

## 7. Distribute to the other boxes

For each worker r: `rsync` `rank$r.dsw` and the two Engram shards + hashmap (200G fabric:
500–700 MB/s; ~4 min per box for 126 GiB). Then:

- **`stat` all 12 files** (4 ranks × 3 files: `.dsw`, `l1`, `l14`) and compare byte sizes — a
  silent truncation (ENOSPC) will not fail rsync but will crash the engine on the first request
  with `engram: read returned 0, needed …`;
- set `RANK<r>_WEIGHTS=~/dsgb10/weights/rank{rank}-1214.dsw` and
  `RANK<r>_ENGRAM=~/dsgb10/engram-1214`, `RANK<r>_HASHMAP=~/dsgb10/engram-1214/engram_hashmap.bin`
  in the fleet file (or wherever you put them).

## 8. Start serving (do not forget `--encoding 1214`)

```bash
(umask 077; openssl rand -hex 24 > ~/dsgb10-data/api-key)
export DSGB10_KEY_FILE=~/dsgb10-data/api-key
export DSGB10_FRONT_ARGS="--tokenizer ~/dsv41-model-1214/tokenizer.json \
  --model-name deepseek-v4.1-flash --encoding 1214"
export FLEET=$PWD/fleet/cluster.conf
engine/server/service.sh start          # returns once it serves (~47 s)
engine/server/service.sh status        # exit 0: serving
```

- **`--encoding 1214` is required**: the dsfront default is `v4.1`, which disagrees with the 1214
  reference on 3,338 / 6,305 encoding cases (effort numbers, tool namespaces, reasoning across
  tool calls, safe tokenisation). The `1214` variant (added for this release) differs on 2 / 6,305
  (float-content leniency); 5,606 token-id cases and 84 injection cases match exactly.
- 1214's tokenisation is the "safe tokenisation" (anti control-token injection): template control
  tokens stay atomic via spans; the same spellings inside user/tool text stay ordinary text.
  If you front the model with your own gateway: never cast the `encode_messages()` result to
  `str`, never serialise it, never call `tokenizer.encode(prompt)` again — use
  `tokenize_prompt()` or an equivalent.
- Suggested service flags for this cluster (4 slots, 1M ctx, vision sidecar):
  `DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots 4 --big-slots 4 --session-gib 4 --engram-cache-mib 1024"`
  plus `--vision-addr 127.0.0.1:18950` in `DSGB10_FRONT_ARGS` when the vision encoder runs.
- Vision sidecar: `projects/qwen38-env/bin/python tools/vision/vision_encoder.py --model <ckpt>
  --host 127.0.0.1 --port 18950 --max-rows 40000` (keep the checkpoint on rank 0; see pitfall 2).

## 9. Acceptance

```bash
KEY=$(cat ~/dsgb10-data/api-key)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain TP4 in one sentence."}],"max_tokens":64}'
```

Gate:

- [ ] 4 `dsgb10_rank` processes (head + 3 workers); `service.sh status` reports serving
- [ ] `/v1/models` lists `deepseek-v4.1-flash`
- [ ] text chat works (and image chat if the vision sidecar is configured)
- [ ] `python3 bench/bench.py --url http://127.0.0.1:18893/v1 --key-file <key> --model deepseek-v4.1-flash --modes decode,prefill,agentic`
      gives roughly: decode ~80–160 tok/s by prompt type, prefill ~3.2k (1k) → ~9.2k (64k) tok/s,
      agentic TTFT ~2.0 s cold / ~0.36 s with prefix cache (4× DGX Spark, 4 slots)
- [ ] memory: ~22–25 GiB free per box after start (engine resident ~88 GiB)

## 10. Survival / operations

- `systemctl --user` service on rank 0 (`dsgb10-pico.service` here) with
  `Restart=on-failure`, `RestartSec=60`, `StartLimitIntervalSec=0`; a pre-start wait script should
  check RDMA links active + ping peers + **`nvidia-smi` on all 4 boxes** (a box whose GSP firmware
  failed — Xid 169 → 119 → `RmInitAdapter failed` — aborts in CUDA init and the 4-rank ring never
  completes; keep waiting until a deadline instead of exiting immediately, then let systemd retry).
- If neighbours are unreachable, give up that round after 60 s and retry (do not wait 600 s).
- A cgroup memory cap on the engine (e.g. `MemoryMax=112G`) keeps a memory-hungry neighbour from
  hanging sshd; never run a second model on the same box.
- Nightly shutdown, cron jobs and other box-specific operational settings belong to the operator,
  not to this skill.

## Size / time cheat-sheet

| Item | Value |
|---|---|
| checkpoint | 475.3 GiB / 48 safetensors |
| per-rank weights | 77,719,715,840 B (72.38 GiB) |
| Engram l1 / l14 | 25,344,411,184 B / 25,345,104,976 or 25,345,105,240 B |
| hashmap | 518,048 B |
| download | ~2.5 h at ~50 MB/s |
| convert + verify (4 ranks) | ~30–45 min |
| engram pack (4 ranks) | ~8 min |
| engine ready | ~20 s after `service.sh start` hands over |

## Pitfalls

1. **ENOSPC truncates an Engram shard** (silent): `stat` all 12 files after distribution.
2. **Vision sidecar points at a deleted/old checkpoint**: image requests fail with
   `No such file: .../model.safetensors.index.json`. Keep the checkpoint and
   `inference/` dir; point `--model` at it.
3. **Another big model auto-starting on the same box** (leftover systemd unit/container) grabs
   ~107 GiB of the same 128 GiB unified memory → direct reclaim, sshd hangs, power cycle.
4. **GPU health at boot**: check `nvidia-smi` on all 4 boxes before starting the engine.
5. **Wrong encoding variant (default v4.1)**: always pass `--encoding 1214`.
6. **Torch / CUDA mismatch** when building the vision sidecar: use the env the cluster validated
   (`qwen38-env` here) or skip vision.
