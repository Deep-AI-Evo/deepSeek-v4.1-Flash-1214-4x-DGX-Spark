---
name: deepseek-v4.1-flash-1214-upgrade
description: >-
  Upgrade a 4× DGX Spark (GB10) TP4 ring running pico-dgx-ds4 from DeepSeek-V4.1-Flash-1017 to
  DeepSeek-V4.1-Flash-1214 in place: verify same-architecture, download and convert the weights,
  repack the Engram shards, distribute, switch the frontend chat encoding to 1214 (with safe
  tokenisation), validate, or roll back. Use when the user asks to upgrade / deploy
  DeepSeek-V4.1-Flash-1214 or migrate between DeepSeek-V4.1-Flash checkpoint releases.
---

# DeepSeek-V4.1-Flash-1214 upgrade (pico-dgx-ds4 ring)

Reference walkthrough with measured data:
<https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark>

The upgrade is **three changes**: re-convert the weights, repack the Engram shards, and switch the
frontend chat encoding to `--encoding 1214`. The engine binary is NOT rebuilt: 1214 and 1017 have
the same architecture, tensor list (96,085), quantisation and tokenizer.

## Inputs / assumptions

- 4× DGX Spark (GB10, 128 GiB unified memory) in a switchless ConnectX-7 ring, TP4, serving
  `pico-dgx-ds4` (`dsgb10_rank` ×4 + `dsfront` + optional vision sidecar at `:18950`).
- Repo checkout with `engine/build/weights/{dsw_convert,dsw_verify}` and
  `engine/build/engram/engram_pack` built (`cmake -S engine -B engine/build && cmake --build engine/build -j4`).
- A fleet file (`fleet/cluster.conf`) with `RANK<r>_WEIGHTS`, `RANK<r>_ENGRAM`,
  `RANK<r>_HASHMAP`, worker SSH addresses; the service unit is `dsgb10-pico.service` (user).
- Scripts in `scripts/` (`dl-1214.sh`, `conv-1214.sh`, `cutover-1214.sh`, `validate-1214.sh`) are
  the ones actually used; edit `ROOT`, `CKPT`, `PEER[]` and the SSH key path to your cluster.

## Gate 0 — verify same architecture (do this before downloading anything)

1. Fetch `config.json` and `model.safetensors.index.json` for 1017 and 1214
   (`https://hf-mirror.com/...` if huggingface.co is unreachable) and compare:
   - `config.json` md5 equal;
   - tensor names identical, count 96,085, no additions/removals;
   - `metadata.total_size` equal (510,286,023,000 B).
2. Run `dsw_convert --ckpt <1214 ckpt> --rank 0 --plan` and compare the last line with 1017
   (`L1 1.679 GiB (353)  L2 0.361 GiB (45)  L3 68.917 GiB (258)  natural 1.422 GiB (953)`,
   i.e. 72.38 GiB/rank).
3. **If any of them differs: stop.** The engine needs code changes; do not continue this skill.

## Step 1 — download 475.3 GiB (48 shards) (can run while serving)

`scripts/dl-1214.sh` does: manifest from the HF API (size + sha256), aria2c 8 conns × 4 shards,
per-shard sha256, and drops page cache every 5 min (`posix_fadvise`, no root) so 475 GiB of cache
does not blow the 116 GiB unified-memory budget. Expect ~50 MB/s, ~2.5 h; 48/48 sha256 OK; 476 GiB.

Do not use huggingface_hub / hf_transfer (stalls on large shards; refuses http >50 GB).

Keep the checkpoint on the head node: the vision encoder (`dsgb10-vision.service --model`) reads
266 `vision.*` / `aligner.*` / `image_*` tensors from `model.safetensors.index.json` + 34 shards.

## Step 2 — convert + byte-for-byte verify (needs the GPU; stop the engine)

Stop: `systemctl --user stop dsgb10-pico.service` (this starts the downtime window, ~40–90 min).

Per rank r in 0..3:

```bash
dsw_convert --ckpt <1214 ckpt> --rank r --out <out>/weights/rank$r-1214.dsw \
            --world 4 --threads 8 --mem-gib 6      # ~1.2 GB VRAM + 6 GiB RAM, 0.6 GB/s
dsw_verify  --ckpt <1214 ckpt> --file <out>/weights/rank$r-1214.dsw --threads 4
```

- Output size must be **77,719,715,840 bytes** (72.38 GiB) — assert with `stat -c%s`.
- 2 ranks in parallel: 6–8 min total; `dsw_verify` 1–2 min/rank, must report 0 differences.

## Step 3 — repack Engram (layers 1/14), reuse the hashmap

```bash
engram_pack <1214 ckpt> <out>/engram-1214 r    # ~2 min/rank
```

- `engram-l1-r{r}of4.bin` = 25,344,411,184 B;
- `engram-l14-r{r}of4.bin` = 25,345,104,976 B (r0/r2) / 25,345,105,240 B (r1/r3);
- `engram_hashmap.bin` (518,048 B) is unchanged — reuse it.

## Step 4 — distribute and switch the fleet file

- Install `rank0-1214.dsw` + rank 0's Engram on head; `rsync` each worker's `.dsw` + 2 Engram
  shards (200G fabric: 500–700 MB/s, ~4 min per box).
- Edit `fleet/cluster.conf` for all 4 ranks:

```ini
RANK<r>_WEIGHTS=~/dsgb10/weights/rank{rank}-1214.dsw
RANK<r>_ENGRAM=~/dsgb10/engram-1214
# RANK<r>_HASHMAP stays ~/dsgb10/engram/engram_hashmap.bin
```

- **Gate**: `stat` all 12 files (4 ranks × 3 files) and compare their byte sizes against the
  expected numbers. A truncated shard does NOT error at rsync time — it fails later.

## Step 5 — switch the frontend encoding to 1214

The frontend's default variant is `v4.1`, which disagrees with the 1214 reference on 3,338/6,305
cases. 1017 and 1214 variants each differ only 2/6,305 (float-content leniency).
Add `--encoding 1214` to the frontend args (`start-pico.sh` `DSGB10_FRONT_ARGS` in this cluster).

1214's change here is the "safe tokenisation" (anti control-token injection): template control
tokens are kept atomic via `special_spans`, and the same spellings inside user/tool text are
encoded as ordinary text. If you run the Rust `dsfront`, the `V41_1214` variant implements it.

Verify (if the reference encoding.py + the `dsv41-4x-spark:canary-roce` image are available):

```bash
ENC=ref/encoding-1214 OUT=/tmp/enc1214 python3 frontend/tools/gen_encoding_cases.py
dsfront enccheck /tmp/enc1214/enc_cases.jsonl --encoding 1214   # expect 2 mismatches / 6305+4009
```

If you use a custom gateway, never cast `encode_messages()` to `str`, never serialise the prompt,
never call `tokenizer.encode(prompt)`; use `tokenize_prompt()` or equivalent.

## Step 6 — start + acceptance

```bash
systemctl --user start dsgb10-pico.service     # wait for "state: serving" (~20 s)
KEY=$(cat ~/dsgb10-data/api-key)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain TP4 in one sentence."}],"max_tokens":64}'
```

Gate: 4 `dsgb10_rank` processes (head + 3 workers), `/v1/models` lists `deepseek-v4.1-flash`,
text chat works, image chat works (if the vision sidecar is used), monitoring shows
`up=True engine_ok=True`. Compare a bench run against the pre-upgrade baseline.

## Paths / sizes cheat-sheet

| Item | Value |
|---|---|
| 1214 checkpoint | 48 safetensors, 475.3 GiB |
| per-rank weights | 77,719,715,840 B (72.38 GiB) |
| Engram l1 / l14 | 25,344,411,184 B / 25,345,104,976 or 25,345,105,240 B |
| hashmap | 518,048 B (unchanged) |
| engine ready | ~20 s after start |
| free memory after start | ~22–25 GiB/box (engine resident ~88 GiB) |

## Rollback (1 minute)

Old weights (`rank{r}.dsw`) and old Engram (`engram-l*-r{r}of4.bin`) stay in place:

```bash
cp fleet/cluster.conf.bak-1017 fleet/cluster.conf   # restore 1017 paths
# remove --encoding 1214 from the frontend args
systemctl --user restart dsgb10-pico
```

## Pitfalls seen in the real upgrade

1. **ENOSPC truncates an Engram shard** (silent): head disk full while copying, shard only
   11.9/25.3 GiB → engine aborts on the first request with
   `engram: read returned 0, needed 352` (rc 134). Always `stat` all 12 files after distribution.
   `Restart=on-failure` (60 s) covers a failed start.
2. **Vision service still pointing at the old directory** (after deleting old safetensors):
   image requests fail with `No such file: .../model.safetensors.index.json`. Point it at the new
   checkpoint; keep the new checkpoint + old `tokenizer.json` on head.
3. **Another model auto-starting on the same box** (leftover systemd unit enabled) grabs
   ~107 GiB of the same 128 GiB unified memory → direct reclaim, sshd hangs, power cycle needed.
   Disable such units, or guard their start script, or have a watchdog stop their containers
   while the ring engine runs.
4. **GPU health check at boot**: if a GPU is unhealthy (e.g. GSP Xid 169 → 119 →
   `RmInitAdapter failed`), the engine aborts in CUDA init and the ring never completes; have the
   pre-start wait script check `nvidia-smi` on all 4 boxes and keep waiting until a deadline
   instead of bailing immediately.
5. **Neighbours unreachable** → give up the round after 60 s and let `Restart=on-failure` retry.
6. **Default encoding is v4.1** → always pass `--encoding 1214`.
