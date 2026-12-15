<div align="center">

# DeepSeek-V4.1-Flash-1214 Upgrade & Deployment Guide<br/>DeepSeek-V4.1-Flash-1214 升级与部署教程

**Upgrade from 1017 in place, or deploy from scratch — 4× DGX Spark TP4 ring · pico-dgx-ds4**
**从 1017 平滑升级，或全新集群从零部署 —— 4× DGX Spark TP4 环网 · pico-dgx-ds4**
**Weights untouched · engine not rebuilt · 1-minute rollback / 权重零改 · 引擎不重编译 · 1 分钟回滚**

[![Model](https://img.shields.io/badge/🤗%20Model-DeepSeek--V4.1--Flash--1214-blue)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Previous](https://img.shields.io/badge/Previous-DeepSeek--V4.1--Flash--1017-lightgrey)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
[![Platform](https://img.shields.io/badge/Platform-4%C3%97%20DGX%20Spark%20GB10-76b900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Stack](https://img.shields.io/badge/Stack-pico--dgx--ds4-8a2be2)](https://github.com/Picom-code/pico-dgx-ds4)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

### 🌐 **[中文版](README.md)** · [English](README.en.md)

</div>

---

## 📑 Contents

- [What this guide solves](#what)
- [Measured data at a glance](#data)
- [TL;DR: what an upgrade actually needs](#tldr)
- [Step 1: verify the architecture is the same](#step1)
- [Step 2: download 475 GiB of weights](#step2)
- [Step 3: convert + byte-for-byte verify](#step3)
- [Step 4: repack the Engram shards](#step4)
- [Step 5: distribute + switch the fleet file](#step5)
- [Step 6: switch the frontend encoding to 1214](#step6)
- [Step 7: start + acceptance](#step7)
- [From-zero deployment (fresh cluster)](#fromzero)
- [Agent install skills (two: upgrade / from-zero)](#agent)
- [Rollback](#rollback)
- [Pitfalls](#pitfalls)
- [Upgrade checklist](#checklist)

---

<a name=what></a>
## What this guide solves

On 2026-12-14 DeepSeek published **DeepSeek-V4.1-Flash-1214** (MIT, 48 safetensors, 475.3 GiB),
a minor update over 1017 with big gains on coding-agent and computer-use benchmarks:

| Benchmark | 1017 | 1214 |
|---|---|---|
| Terminal-Bench 4.1 | 39.2 | **61.1** |
| Terminal-Bench Science 0.1 | 11.3 | **46.5** |
| SWE-sweep | 4.9 | **13.1** |
| OSWorld V2.1 | 74.9 | **83.3** |
| THU-ResearchMath | 42.7 | **65.7** |

This guide covers **two paths** to the same target cluster
(**4× DGX Spark (GB10), switchless ConnectX-7 ring, TP4, pico-dgx-ds4 engine + dsfront**):

| Your starting point | Which path | Agent Skill |
|---|---|---|
| **A 1017 deployment is already serving** (in-place upgrade) | three things only: weights / Engram / `--encoding 1214`, 1-minute rollback | `deepseek-v4.1-flash-1214-upgrade` |
| **Fresh cluster, nothing installed** (from zero) | prerequisites → build → fleet file → download → convert/verify → Engram+hashmap → distribute → start → acceptance | `deepseek-v4.1-flash-1214-from-zero` |

What both paths share (download/convert/verify the weights, Engram packing, `--encoding 1214`,
the pitfalls) is in Steps 1–7 below; the extra steps a fresh cluster needs (prerequisites, build,
hashmap) are in [from-zero](#fromzero) and the
[from-zero skill](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md).

> If you run vLLM / SGLang / the MiaAI-Lab kit instead, the same "weights + Engram + encoding"
> procedure applies; only the engine-side launch flags are up to your stack.

---

<a name=data></a>
## Measured data at a glance (real runs, 2026-12-14)

### Same box, same bench: 1017 vs 1214

decode (tok/s, two repetitions):

| Prompt | 1017 | 1214 |
|---|---|---|
| prose | 76.9 / 78.2 | **81.2 / 81.1** |
| code | 117.4 / 117.1 | **122.6 / 123.0** |
| agentic | 117.7 / 118.0 | 105.9 / 105.8 |
| json | 158.3 / 159.8 | 157.6 / 157.6 |

prefill (cold, tok/s):

| Length | 1017 | 1214 |
|---|---|---|
| ~1k | 3,220 (0.304 s) | 3,217 (0.304 s) |
| ~4k | 7,204 (0.683 s) | **7,346** (0.670 s) |
| ~16k | 8,445 (1.648 s) | 8,063 (1.726 s) |
| ~32k | 8,951 (3.906 s) | 8,909 (3.925 s) |
| ~64k | 9,237 (6.025 s) | 9,189 (6.056 s) |

agentic, 6 turns (prefix cache on) TTFT:

| Turn | 1017 | 1214 |
|---|---|---|
| 0 (cold) | 1,993 ms | 1,976 ms |
| 1 | 383 ms | 382 ms |
| 2 | 381 ms | 365 ms |
| 3 | 384 ms | 385 ms |
| 4 | 364 ms | 362 ms |
| 5 | 354 ms | 360 ms |

Throughput is flat (same architecture, same quantisation); the gain of 1214 is on capability.

### Encoding conformance (official reference vs this front-end)

| Suite | Cases | v4.1 (default) | 1017 | **1214** |
|---|---|---|---|---|
| 1214 official `gen_encoding_cases.py` full set | 6,305 encode + 4,009 parse | 3,338 mismatches | 2 mismatches | **2 mismatches** (float-content edge case, same as 1017) |
| Same cases with **token ids** (HF fast tokenizer + `tokenize_prompt`) | 5,606 | — | — | **0 mismatches** |
| Injection cases (user/tool text containing `<｜Assistant｜>`, `<｜User｜>`, `</think>`, `｜DSML｜`, grounding markers) | 84 (10 injection + 4 control × chat/thinking × effort None/high/max) | — | — | **0 mismatches** |
| Old V4.1 suite | 6,201 encode + 4,009 parse | 0 | 0 | 0 |
| Old 1017 suite | 6,305 encode + 4,009 parse | — | 0 | 0 |
| Rust unit tests `cargo test` | 46 + 2 | — | — | **all pass** |

> On the "2 mismatches": the reference raises a `TypeError` for a malformed message whose
> `content` is a float; this port encodes it anyway, and the 1017 variant behaves the same
> (not introduced by 1214). Everything else matches at text level, and 5,606 cases match at
> token-id level.

### Conversion / runtime numbers

| Item | Value |
|---|---|
| Weight download | 475.3 GiB / 48 shards, ~50 MB/s, ~2.5 h, 48/48 sha256 verified |
| Weight conversion | 77,719,715,840 B / rank (72.38 GiB), ~0.6 GB/s, 2 ranks in parallel: 6–8 min |
| Byte-for-byte verify (`dsw_verify`) | 1–2 min / rank, 0 differences |
| Engram shards | `l1` 25,344,411,184 B; `l14` 25,345,104,976 B (r0/r2) / 25,345,105,240 B (r1/r3); ~2 min/rank |
| Distribution (`rsync`) | 500–700 MB/s, 126 GiB per box in ~4 min |
| Engine start | `state: serving`, engine ready after 20 s |
| Free memory after start | ~22–25 GiB per box (engine resident ~88 GiB) |

---

<a name=tldr></a>
## TL;DR: what an upgrade actually needs

**Untouched** (verified byte for byte): model architecture, quantisation format, tensor list,
tokenizer, `inference/config.json` — identical to 1017 → **the engine binary needs no rebuild,
conversion flags don't change, memory budget and TP layout stay the same.**

**Three things to actually do:**

| # | Action | Why |
|---|---|---|
| ① | Re-convert weights with `dsw_convert` → 4 × `rank{r}-1214.dsw` (77.7 GB/rank) | the weights changed |
| ② | Repack Engram shards with `engram_pack` (layers 1/14, 25.3 GB × 2 / rank) | the Engram tables live in `layers 1/14`; the hashmap derives from tokenizer+config, so **reuse it** |
| ③ | Switch the frontend chat encoding to `--encoding 1214` | the default `v4.1` variant disagrees with 1214 on **3338/6305** cases; 1214 also rewrote tokenisation (anti control-token injection), which needs the new `1214` variant |

**Downtime** ≈ 40–90 min (conversion needs the GPU, so the engine must stop first; the download
can run while serving).

---

<a name=step1></a>
## Step 1: verify the architecture is the same (decides whether the engine needs a rebuild)

Always compare the two checkpoints first, before downloading 475 GiB:

```bash
# huggingface.co is usually unreachable from CN racks; hf-mirror.com works
for m in 1017 1214; do
  curl -sL "https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-$m/resolve/main/config.json" -o /tmp/cfg-$m.json
  curl -sL "https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-$m/resolve/main/model.safetensors.index.json" -o /tmp/idx-$m.json
done

md5sum /tmp/cfg-1017.json /tmp/cfg-1214.json      # config.json md5
python3 - <<'EOF'
import json
a=json.load(open('/tmp/idx-1017.json')); b=json.load(open('/tmp/idx-1214.json'))
print("tensors:", len(a['weight_map']), len(b['weight_map']))
print("only 1017:", len(set(a['weight_map'])-set(b['weight_map'])),
      " only 1214:", len(set(b['weight_map'])-set(a['weight_map'])))
print("total_size:", a['metadata']['total_size'], b['metadata']['total_size'])
EOF
```

Measured result:

| Item | 1017 | 1214 | Conclusion |
|---|---|---|---|
| `config.json` | md5 `e1e4964c…` | same | architecture/quant config identical |
| tensor list | 96,085 | 96,085, **no additions/removals** | conversion plan unchanged |
| `total_size` | 510,286,023,000 B | same | exactly 475.3 GiB both |
| `tokenizer.json` / `tokenizer_config.json` | etag `6a1581…` / `f3dad3…` | same | tokenizer unchanged |
| `inference/config.json` | etag `7a915c…` | same | Engram hashmap reusable |
| safetensors shards | 48 | 48 (only 256 `vision.*` moved shards) | per-rank conversion unaffected |

Then confirm the engine's own conversion plan (`engine/build/weights/dsw_convert`):

```bash
dsw_convert --ckpt ~/dsv41-model-1214 --rank 0 --plan | tail -3
# layouts:  L1 1.679 GiB (353)  L2 0.361 GiB (45)  L3 68.917 GiB (258)  natural 1.422 GiB (953)
# → 72.38 GiB / rank, identical to 1017
```

> ⚠️ If config md5 differs or tensors were added/removed → stop; the engine needs code changes.

<a name=step2></a>
## Step 2: download 475 GiB of weights

- Use **hf-mirror.com** (huggingface.co is unreachable here).
- Use `aria2c` (8 connections per shard, 4 shards at a time, resume). **Do not use
  huggingface_hub / hf_transfer**: hf_transfer stalls on huge shards and huggingface_hub
  refuses plain http for >50 GB files.
- Fetch the manifest from the HF API (name / size / **sha256**) and verify every shard.
- **Drop page cache while downloading**: 475 GiB of page cache will blow the 128 GiB unified
  memory budget (engine cgroup cap 112 GiB). Call `posix_fadvise(POSIX_FADV_DONTNEED)` every
  5 minutes on finished files (no root, content untouched) — built into `dl-1214.sh`.

```bash
./dl-1214.sh                          # download + per-shard sha256 (see scripts/)
grep -c 'OK model' dl-1214.log        # expect 48/48
du -sh ~/dsv41-model-1214             # 476G
```

Measured: ~50 MB/s, ~2.5 h total. Shards 47/48 are the two 94.56 GiB monsters.

> Keep this checkpoint on the **head node**: the vision encoder (`dsgb10-vision.service`) reads
> 266 `vision.*`/`aligner.*`/`image_*` tensors from `model.safetensors.index.json` + 34 shards.
> If head disk is tight, at least don't delete it (pitfall #2).

<a name=step3></a>
## Step 3: convert + byte-for-byte verify

Conversion needs the GPU (~1.2 GB VRAM + 6 GiB RAM); **stop the inference service first**
(`systemctl --user stop dsgb10-pico`).

```bash
# once per rank; 2 ranks in parallel ≈ 6–8 min (0.6 GB/s)
./engine/build/weights/dsw_convert --ckpt ~/dsv41-model-1214 --rank r \
    --out ~/dsgb10-1214/weights/rank$r-1214.dsw --world 4 --threads 8 --mem-gib 6

# byte-for-byte un-tile compare (1–2 min per rank); must be 0 differences
./engine/build/weights/dsw_verify --ckpt ~/dsv41-model-1214 \
    --file ~/dsgb10-1214/weights/rank$r-1214.dsw --threads 4
```

- Output is exactly **77,719,715,840 bytes (72.38 GiB)** per rank;
- all 4 ranks must pass `dsw_verify`.

<a name=step4></a>
## Step 4: repack the Engram shards

The two Engram tables live in `layers 1` and `layers 14`; they change with the weights.
**The hashmap does not need repacking** (`engram_hashmap.bin` derives from tokenizer+config).

```bash
./engine/build/engram/engram_pack ~/dsv41-model-1214 ~/dsgb10-1214/engram-1214 r
```

Per rank, two files (~2 min):

| File | Size |
|---|---|
| `engram-l1-r{r}of4.bin` | 25,344,411,184 B |
| `engram-l14-r{r}of4.bin` | rank0/2: 25,345,104,976 B; rank1/3: 25,345,105,240 B |

<a name=step5></a>
## Step 5: distribute + switch the fleet file

- `rsync` over the 200G fabric: 500–700 MB/s, 126 GiB per box in ~4 min;
- **new files use a `-1214` suffix / `engram-1214` directory, old files stay in place → rollback
  is a fleet-file edit + restart (1 minute)**;
- edit `fleet/cluster.conf` (same for all 4 ranks):

```ini
RANK<r>_WEIGHTS=~/dsgb10/weights/rank{rank}-1214.dsw
RANK<r>_ENGRAM=~/dsgb10/engram-1214
# HASHMAP unchanged: ~/dsgb10/engram/engram_hashmap.bin
```

> ⚠️ **After distribution, `stat` every one of the 12 files** (4 ranks × 3 files).
> This is where we hit ENOSPC (pitfall #1): `rsync` reported no error but the disk filled up
> and a shard was truncated to 11.9 / 25.3 GiB; the engine aborted on the first request.

Helper scripts in `scripts/` (`conv-1214.sh` / `cutover-1214.sh`) cover stop → convert →
verify → pack → distribute → fleet switch → frontend flag → start → validate.

<a name=step6></a>
## Step 6: switch the frontend encoding to 1214 (including safe tokenisation)

Easiest thing to miss. The frontend (dsfront) ships three chat-encoding variants and **the
default is `v4.1`** (the original), not 1017 and certainly not 1214. Comparing against 6,305
cases generated from the official 1214 `encoding.py` (`dsfront enccheck`):

| Frontend variant | Mismatches vs the 1214 reference |
|---|---|
| `--encoding v4.1` (default) | **3,338 / 6,305** (265 of them just effort 50 vs 75) |
| `--encoding 1017` | 2 / 6,305 |
| `--encoding 1214` (added by this upgrade) | 2 / 6,305 (float-content edge case, same as 1017) |

1017/1214 differ from v4.1 by: effort names→numbers (low 50 / high 75 / max 100), tool
namespaces `ns::name`, reasoning kept across a turn's tool calls, `tool_result`'s own content
blocks, merge-before-images, and **the safe tokenisation added in 1214**.

### What 1214 changed: safe tokenisation (anti control-token injection)

1214's `encoding/encoding.py` rewrote the tokenisation path (the publisher's "big pitfall #1"):

- `encode_messages()` returns a `str` subclass `_Prompt` carrying `special_spans` — the byte
  ranges of control tokens written by the template (`<｜User｜>`, `<｜Assistant｜>`, `</think>`,
  `｜DSML｜`, the 8 grounding markers `<｜point｜>`/`<｜box｜>`/…);
- `tokenize_prompt(prompt, tokenizer)`: legitimate template control tokens get their ids
  directly from the table via spans; **the same spellings inside user input / tool results go
  through a tokenizer with `added_tokens` removed, so they stay ordinary text** (1017 and
  earlier `tokenizer.encode(prompt)` would turn them into control tokens);
- grounding markers are control tokens only in assistant content / tool arguments, never in
  user messages.

Our Rust frontend (`frontend/src/`) implements it the same way:

- `encoding.rs`: new `Prompt { text, spans }` (`push_str` plain text, `push_special` control
  token, `push_text` detects grounding markers, `push_prompt` concatenates); new `V41_1214`
  variant (= 1017 behaviour + safe tokenisation);
- `tokenizer/mod.rs`: `encode_plain` (doesn't split added tokens), `encode_with_spans`,
  `encode_parallel_with_spans` (parallel chunks never split a span), `added_token_id`;
- `session.rs`: `plan_spans()` — prefix reuse unchanged, cut points still only at added-token
  boundaries;
- `server.rs`: both the text and image paths tokenise with spans.

**Conformance (official reference vs this port, per token)**

| Suite | Result |
|---|---|
| 1214 official cases: 6,305 encode + 4,009 parse | 2 mismatches (float content leniency, same as 1017) |
| Same cases with token ids: 5,606 | **0 mismatches** |
| Injection cases: 84 (user/tool text with `<｜Assistant｜>`, `<｜User｜>`, `</think>`, `｜DSML｜`, grounding markers) | **0 mismatches** |
| Old suites V4.1 6,201 / 1017 6,305 | 0 mismatches each (old variants unbroken) |
| `cargo test` | 46 + 2 all pass |

Deployed with `--encoding 1214` in `start-pico.sh`'s `DSGB10_FRONT_ARGS`; after restart,
`/v1/models`, normal chat and an injection request all verified.

> If you front the model with your own gateway (not this Rust frontend): follow the red lines in
> the official `encoding/README.md` — **never cast the `encode_messages()` result to a plain
> `str`, never serialise it across a boundary, never call `tokenizer.encode(prompt)` again**;
> use `tokenize_prompt()` or an equivalent implementation.

<a name=step7></a>
## Step 7: start + acceptance

```bash
systemctl --user start dsgb10-pico.service
# wait for "state: serving" in the log (normally 20 s)

KEY=$(cat ~/dsgb10-data/api-key)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain TP4 in one sentence."}],"max_tokens":80}'
```

Acceptance checklist:

- [ ] `systemctl --user is-active dsgb10-pico.service` → `active`
- [ ] `/v1/models` returns `deepseek-v4.1-flash`
- [ ] text chat works
- [ ] image chat works (if you use the vision-encoder sidecar, check `dsgb10-vision.service` and its `--model` path)
- [ ] all 4 ranks have a `dsgb10_rank` process (head + 3 workers)
- [ ] the dashboard shows `up=True engine_ok=True`

---

<a name=agent></a>
<a name=fromzero></a>
## From-zero deployment (fresh cluster, no 1017)

This repo is centred on the 1017 → 1214 upgrade, but **a fresh cluster deploying 1214 from
scratch follows the same path** with a few extra steps in front. Full instructions live in the
skill
[`skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md`](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md);
the shape:

| Stage | What to do |
|---|---|
| 0 prerequisites | 4× DGX Spark; ConnectX-7 directed ring (f0 → next box's f1); per-link /24s + RoCE v2 GID; kernel `kho=off`; driver 580.178.04; CUDA 13.0 / CMake / Rust |
| 1 build | `cmake -S engine -B engine/build && cmake --build engine/build -j4`; `cd frontend && cargo build --release` |
| 2 fleet | copy `fleet/homelab.conf` → `fleet/cluster.conf`, fill in 4 boxes' SSH / ring IPs / weight & Engram paths |
| 3 download | 475.3 GiB checkpoint (`scripts/dl-1214.sh`, same as Step 2) |
| 4 convert | 4 ranks' `.dsw` (77,719,715,840 B) + `dsw_verify` byte-for-byte 0 diff (same as Step 3) |
| 5 Engram | `engram_pack` × 4 + `make_hashmap_stdlib.py` to build the 518,048 B hashmap (fresh install builds it; upgrade reuses it) |
| 6 distribute | rsync to the 3 workers, `stat` all 12 files |
| 7 start | `service.sh start`, frontend args **`--encoding 1214`** (the default v4.1 gets 3338/6305 cases wrong) |
| 8 acceptance | `/v1/models`, text/image chat, benchmark (decode ~80–160 tok/s, prefill 3.2k→9.2k tok/s), ~22–25 GiB free per box |

The only substantive difference from an upgrade: **you build the hashmap yourself** (plus the
fleet file, the binaries and the API key). Everything else — weight conversion, Engram packing,
`--encoding 1214`, pitfalls — is identical.

---

<a name=agent></a>
## 🤖 Agent install skills (two of them)

This repo ships two **Agent Skills** (Agent Skills spec: a directory with `SKILL.md` +
`name` / `description` front matter):

| Skill | Use for |
|---|---|
| [`skills/deepseek-v4.1-flash-1214-upgrade/SKILL.md`](skills/deepseek-v4.1-flash-1214-upgrade/SKILL.md) | **In-place upgrade**: a 1017 deployment is already serving; only three things change (weights / Engram / `--encoding 1214`), with rollback |
| [`skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md`](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md) | **From-zero install**: fresh 4× DGX Spark ring — prerequisites, build, fleet file, download, convert, Engram+hashmap, start and acceptance |

Once installed, an agent asked to "upgrade the ring to 1214" or "deploy 1214 from scratch"
follows the steps, gates and rollback points in the matching skill.

### Install

```bash
# pick the skills directory of your agent
# pi
mkdir -p ~/.pi/agent/skills && cp -r skills/deepseek-v4.1-flash-1214-* ~/.pi/agent/skills/
# Claude Code
mkdir -p ~/.claude/skills   && cp -r skills/deepseek-v4.1-flash-1214-* ~/.claude/skills/
# Codex
mkdir -p ~/.codex/skills    && cp -r skills/deepseek-v4.1-flash-1214-* ~/.codex/skills/
# generic Agent Skills location
mkdir -p ~/.agents/skills   && cp -r skills/deepseek-v4.1-flash-1214-* ~/.agents/skills/
```

Or clone and copy:

```bash
git clone https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark.git
cp -r deepSeek-v4.1-Flash-1214-4x-DGX-Spark/skills/deepseek-v4.1-flash-1214-* ~/.pi/agent/skills/
```

### Or just paste a prompt to an agent (no skill install needed)

Upgrade (already on 1017):

```text
My machine is 4× NVIDIA DGX Spark (GB10, 128 GiB unified memory) in a switchless ConnectX-7 ring,
TP4, running pico-dgx-ds4 (dsgb10_rank ×4 + dsfront) serving DeepSeek-V4.1-Flash-1017.
Follow https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark (or the loaded skill
`deepseek-v4.1-flash-1214-upgrade`) to upgrade to 1214: verify the architecture first, then
download/convert/verify/repack Engram/distribute, finally switch to --encoding 1214 and validate.
Respect every gate and rollback point in the skill; do not skip verification between steps.
```

From zero (fresh cluster):

```text
My machine is 4× NVIDIA DGX Spark (GB10, 128 GiB unified memory), ConnectX-7 directed ring, TP4,
with no model service installed yet. Follow
https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark (or the loaded skill
`deepseek-v4.1-flash-1214-from-zero`) to deploy DeepSeek-V4.1-Flash-1214 from scratch
(pico-dgx-ds4 engine + dsfront): prerequisites → build → fleet file → download → convert/verify
→ Engram+hashmap → distribute → start with `--encoding 1214` → acceptance. Follow the gates in
the skill; do not skip any step.
```

---

<a name=rollback></a>
## Rollback (1 minute)

Old weights (`rank{r}.dsw`) and old Engram (`engram-l*-r{r}of4.bin`) remain in place; rollback is:

```bash
cp fleet/cluster.conf.bak-1017 fleet/cluster.conf
# drop --encoding 1214 from start-pico.sh (or set 1017)
systemctl --user restart dsgb10-pico
```

<a name=pitfalls></a>
## Pitfalls

1. **ENOSPC truncated an Engram shard**
   While copying on head, the disk filled (two 1017 safetensors sets still there):
   `engram-l14-r0of4.bin` was only 11.9 / 25.3 GiB, and the engine aborted on the first request
   with `engram: read returned 0, needed 352` (rc 134). In the same window `cp dsgb10_rank` failed
   with `No space left on device`, so the first start failed too.
   **Fix**: free space and recopy; **`stat` all 12 files after distribution**; a
   `Restart=on-failure` (60 s) policy covered the failed start.
2. **The vision service still pointed at the old directory**
   Deleting the old `~/dsv41-model` safetensors + `model.safetensors.index.json` broke
   `dsgb10-vision.service --model` (image requests failed with
   `No such file: .../model.safetensors.index.json`).
   **Fix**: point it at `~/dsv41-model-1214`; **keep `~/dsv41-model-1214` (476 GiB) and
   `~/dsv41-model/tokenizer.json` (6.3 MB) on head**.
3. **Other models auto-starting via systemd on the same box**
   Check for leftover model units (e.g. GLM / TensorFold) still enabled. Starting another big
   model at boot (gpu-util 0.84 ≈ 107 GiB) competes for the same 128 GiB unified memory →
   direct reclaim, sshd hangs, power cycle needed.
   **Fix**: `sudo systemctl disable --now <old-unit>`; or add a static guard to its start script
   (refuse when pico is deployed); `cluster-guard.sh` stops memory-hungry containers when the
   ring engine is running.
4. **GPU health check at boot**
   `wait-ring.sh` should check `nvidia-smi` on all 4 boxes (over ssh) and keep waiting until the
   deadline if a GPU isn't healthy (driver/sshd may not be up yet at boot). We've seen a box's
   GSP fail to start (Xid 169 → 119 → `RmInitAdapter failed`): the engine aborts in CUDA init,
   the 4-rank ring never completes, and the log only says `Aborted`.
5. **Give up the round after 60 s of unreachable neighbours** and let `Restart=on-failure`
   (60 s) retry instead of waiting 600 s.
6. **The default frontend variant is `v4.1`**: without an explicit `--encoding 1214`, effort
   numbers and tool namespaces are wrong.

<a name=checklist></a>
## Upgrade checklist

- [ ] `config.json` md5, tensor list, `total_size` match 1017 (same architecture)
- [ ] `dsw_convert --plan` matches 1017 output (72.38 GiB / rank)
- [ ] all 48 shards downloaded, per-shard sha256 OK (475.3 GiB)
- [ ] 4 ranks converted + `dsw_verify` byte-for-byte 0 differences (77,719,715,840 B)
- [ ] 4 ranks' Engram shards repacked; `engram_hashmap.bin` reused
- [ ] `stat` all 12 files after distribution (pitfall 1)
- [ ] `fleet/cluster.conf` `RANK<r>_WEIGHTS` / `RANK<r>_ENGRAM` point to -1214
- [ ] frontend runs with `--encoding 1214`
- [ ] head keeps `~/dsv41-model-1214` (for vision) + `~/dsv41-model/tokenizer.json`
- [ ] vision service uses `--model ~/dsv41-model-1214`
- [ ] no other model auto-starting on any of the 4 boxes (pitfall 3)
- [ ] `wait-ring.sh` has the GPU health check (pitfall 4)
- [ ] after start: `/v1/models`, text chat, image chat all work; benchmark vs the 1017 baseline
- [ ] old 1017 weights / Engram kept (rollback path)
