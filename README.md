<div align="center">

# DeepSeek-V4.1-Flash-1214 升级与部署教程<br/>Upgrade & Deployment Guide

**从 1017 平滑升级，或全新集群从零部署 —— 4× DGX Spark TP4 环网 · pico-dgx-ds4**
**Upgrade from 1017 in place, or deploy from scratch — 4× DGX Spark TP4 ring · pico-dgx-ds4**
**权重零改 · 引擎不重编译 · 1 分钟回滚 / Weights untouched · engine not rebuilt · 1-minute rollback**

[![Model](https://img.shields.io/badge/🤗%20Model-DeepSeek--V4.1--Flash--1214-blue)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Previous](https://img.shields.io/badge/Previous-DeepSeek--V4.1--Flash--1017-lightgrey)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
[![Platform](https://img.shields.io/badge/Platform-4%C3%97%20DGX%20Spark%20GB10-76b900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Stack](https://img.shields.io/badge/Stack-pico--dgx--ds4-8a2be2)](https://github.com/Picom-code/pico-dgx-ds4)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

### 🌐 **[English Version](README.en.md)** · [中文版](README.md)

</div>

---

## 📑 目录

- [这个教程解决什么问题](#what)
- [实测数据速览](#data)
- [先说结论：升级要做什么](#tldr)
- [第 1 步：核验同架构（决定要不要重编译引擎）](#step1)
- [第 2 步：下载 475 GiB 权重](#step2)
- [第 3 步：转换 + 逐字节校验](#step3)
- [第 4 步：重打 Engram 分片](#step4)
- [第 5 步：分发 + 切 fleet](#step5)
- [第 6 步：前端编码切到 1214（含安全分词）](#step6)
- [第 7 步：启动 + 验收](#step7)
- [从零部署（全新集群）](#fromzero)
- [给 Agent 用的安装 Skill（升级 / 从零 两个）](#agent)
- [回滚](#rollback)
- [踩坑清单](#pitfalls)
- [升级检查清单](#checklist)

---

<a name=what></a>
## 这个教程解决什么问题

2026-12-14，DeepSeek 发布 **DeepSeek-V4.1-Flash-1214**（MIT，48 个 safetensors，475.3 GiB）。
官方定位是 1017 的升级版，提升集中在 coding agent 与计算机操作：

| 基准 | 1017 | 1214 |
|---|---|---|
| Terminal-Bench 4.1 | 39.2 | **61.1** |
| Terminal-Bench Science 0.1 | 11.3 | **46.5** |
| SWE-sweep | 4.9 | **13.1** |
| OSWorld V2.1 | 74.9 | **83.3** |
| THU-ResearchMath | 42.7 | **65.7** |

本文覆盖**两种落地路径**（都以 **4× DGX Spark（GB10）无交换机 ConnectX-7 环网、TP4、
pico-dgx-ds4 引擎 + dsfront 前端** 为目标集群）：

| 你的起点 | 走哪条路 | Agent Skill |
|---|---|---|
| **已有 1017 在跑**（平滑升级） | 只需做三件事：换权重 / 重打 Engram / `--encoding 1214`，可 1 分钟回滚 | `deepseek-v4.1-flash-1214-upgrade` |
| **全新集群、什么都没有**（从零部署） | 前置检查 → 构建 → 写 fleet → 下权重 → 转换校验 → Engram+hashmap → 分发 → 起服务 → 验收 | `deepseek-v4.1-flash-1214-from-zero` |

两条路共用的部分（权重下载/转换/校验、Engram 打包、`--encoding 1214`、踩坑）在下面第 1–7 步；
从零部署额外需要的前置步骤、构建和 hashmap 生成见 [从零部署](#fromzero) 与
[from-zero skill](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md)。

> 如果你用的是 vLLM / SGLang / MiaAI-Lab kit，这套「权重 + Engram + 编码」的流程同样适用，
> 只是引擎侧的启动参数由各自的栈负责。

---

<a name=data></a>
## 实测数据速览（全部真机实测，2026-12-14）

### 同机同 bench：1017 vs 1214

decode（tok/s，两次重复）：

| 提示词 | 1017 | 1214 |
|---|---|---|
| prose | 76.9 / 78.2 | **81.2 / 81.1** |
| code | 117.4 / 117.1 | **122.6 / 123.0** |
| agentic | 117.7 / 118.0 | 105.9 / 105.8 |
| json | 158.3 / 159.8 | 157.6 / 157.6 |

prefill（冷启动，tok/s）：

| 长度 | 1017 | 1214 |
|---|---|---|
| ~1k | 3,220 (0.304 s) | 3,217 (0.304 s) |
| ~4k | 7,204 (0.683 s) | **7,346** (0.670 s) |
| ~16k | 8,445 (1.648 s) | 8,063 (1.726 s) |
| ~32k | 8,951 (3.906 s) | 8,909 (3.925 s) |
| ~64k | 9,237 (6.025 s) | 9,189 (6.056 s) |

agentic 6 轮（前缀缓存开）TTFT：

| 轮次 | 1017 | 1214 |
|---|---|---|
| 0（冷） | 1,993 ms | 1,976 ms |
| 1 | 383 ms | 382 ms |
| 2 | 381 ms | 365 ms |
| 3 | 384 ms | 385 ms |
| 4 | 364 ms | 362 ms |
| 5 | 354 ms | 360 ms |

吞吐基本持平（同架构、同量化）；1214 的提升在能力面（见上表）。

### 编码一致性对拍（官方参考实现 vs 本前端）

| 测试套件 | 用例数 | v4.1（默认） | 1017 | **1214** |
|---|---|---|---|---|
| 1214 官方 `gen_encoding_cases.py` 全量 | 6,305 encode + 4,009 parse | 3,338 不一致 | 2 不一致 | **2 不一致**（float content 边角，与 1017 相同） |
| 同一套用例附 **token ids**（HF fast tokenizer + `tokenize_prompt`） | 5,606 | — | — | **0 不一致** |
| 注入用例（用户/工具文本里塞 `<｜Assistant｜>`、`<｜User｜>`、`</think>`、`｜DSML｜`、grounding 标记） | 84（10 注入 + 4 常规对照 × chat/thinking × effort None/high/max） | — | — | **0 不一致** |
| 旧套件 V4.1 | 6,201 encode + 4,009 parse | 0 | 0 | 0 |
| 旧套件 1017 | 6,305 encode + 4,009 parse | — | 0 | 0 |
| Rust 单测 `cargo test` | 46 + 2 | — | — | **全过** |

> 关于「2 处不一致」：参考实现对 `content` 是 float 的畸形消息抛 TypeError，本端口照常编码；
> 1017 变体同样如此（不是 1214 引入的）。其余 6,303 条文本级一致，5,606 条 token 级全一致。

### 转换 / 运行态数据

| 项 | 数值 |
|---|---|
| 权重下载 | 475.3 GiB / 48 片，~50 MB/s，~2.5 h，48/48 sha256 通过 |
| 权重转换 | 77,719,715,840 B / rank（72.38 GiB），~0.6 GB/s，2 rank 并行 6~8 分钟 |
| 逐字节校验 `dsw_verify` | 1~2 分钟 / rank，0 差异 |
| Engram 分片 | `l1` 25,344,411,184 B；`l14` 25,345,104,976 B（r0/r2）/ 25,345,105,240 B（r1/r3）；~2 分钟/rank |
| 分发 `rsync` | 500~700 MB/s，126 GiB / 台 ~4 分钟 |
| 引擎启动 | `state: serving`，engine ready after 20 s |
| 服务可用内存 | 4 台各自 ~22~25 GiB（引擎常驻 ~88 GiB） |

---

<a name=tldr></a>
## 先说结论：升级要做什么

**零改动区**（已逐字节核验）：模型架构、量化格式、tensor 清单、tokenizer、`inference/config.json`
全部与 1017 一致 → **引擎二进制不用重编译，权重转换参数不用改，显存预算与 TP 策略不变。**

**真正要做的三件事：**

| # | 要做的事 | 为什么 |
|---|---|---|
| ① | 重新转换权重 `dsw_convert` → 4 个 `rank{r}-1214.dsw`（77.7 GB/rank） | 权重变了 |
| ② | 重打 Engram 分片 `engram_pack`（layers 1/14，25.3 GB × 2 / rank） | Engram 表在 `layers 1/14` 里，跟权重走；hashmap 由 tokenizer+config 算出，**不用重打** |
| ③ | 前端编码变体切到 `--encoding 1214` | 默认的 `v4.1` 变体对 1214 有 **3338/6305** 用例不一致；而且 1214 重写了分词管线（防控制符注入），需要新的 `1214` 变体 |

**停机窗口** ≈ 40~90 分钟（转换需要 GPU，必须先停引擎；下载可以在线做）。

---

<a name=step1></a>
## 第 1 步：核验同架构（决定要不要重编译引擎）

第一件事永远是**先确认两个 checkpoint 是同一个架构**，而不是直接开下。只要三个东西对上，
引擎就不用动：

```bash
# huggingface.co 在国内机房通常直连不通，用 hf-mirror.com
for m in 1017 1214; do
  curl -sL "https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-$m/resolve/main/config.json" -o /tmp/cfg-$m.json
  curl -sL "https://hf-mirror.com/deepseek-ai/DeepSeek-V4.1-Flash-$m/resolve/main/model.safetensors.index.json" -o /tmp/idx-$m.json
done

md5sum /tmp/cfg-1017.json /tmp/cfg-1214.json      # config.json 的 md5
python3 - <<'EOF'
import json
a=json.load(open('/tmp/idx-1017.json')); b=json.load(open('/tmp/idx-1214.json'))
print("tensors:", len(a['weight_map']), len(b['weight_map']))
print("only 1017:", len(set(a['weight_map'])-set(b['weight_map'])),
      " only 1214:", len(set(b['weight_map'])-set(a['weight_map'])))
print("total_size:", a['metadata']['total_size'], b['metadata']['total_size'])
EOF
```

本次实测结果：

| 项 | 1017 | 1214 | 结论 |
|---|---|---|---|
| `config.json` | md5 `e1e4964c…` | 同 | 架构 / 量化配置一字不差 |
| tensor 名单 | 96,085 个 | 96,085 个，**零增删** | 转换计划不变 |
| `total_size` | 510,286,023,000 B | 同 | 475.3 GiB 一模一样 |
| `tokenizer.json` / `tokenizer_config.json` | etag `6a1581…` / `f3dad3…` | 同 | tokenizer 不用换 |
| `inference/config.json` | etag `7a915c…` | 同 | Engram hashmap 可直接复用 |
| safetensors 分片 | 48 片 | 48 片（仅 256 个 `vision.*` 换片） | 不影响按 rank 转换 |

再确认一遍引擎自带的转换计划（需要 `engine/build/weights/dsw_convert`）：

```bash
dsw_convert --ckpt ~/dsv41-model-1214 --rank 0 --plan | tail -3
# layouts:  L1 1.679 GiB (353)  L2 0.361 GiB (45)  L3 68.917 GiB (258)  natural 1.422 GiB (953)
# → 72.38 GiB / rank，和 1017 输出完全一致
```

> ⚠️ 如果这一步 config md5 不同 / tensor 增删了 → 停下，引擎需要改代码重新适配，别按本教程继续。

<a name=step2></a>
## 第 2 步：下载 475 GiB 权重

- 走 **hf-mirror.com**（huggingface.co 在本集群 http=000）。
- 用 `aria2c`（每片 8 连接、4 片并行、断点续传），**不要用 huggingface_hub / hf_transfer**
  —— 大分片会卡死，且 huggingface_hub 拒绝对 >50GB 的文件走纯 http。
- 从 HF API 拿清单（文件名 / 字节数 / **sha256**），下完**逐片校验**。
- **边下边丢页缓存**：475 GiB 的页缓存会把 128 GiB 统一内存挤爆（引擎 cgroup 上限 112 GiB）。
  每 5 分钟调一次 `posix_fadvise(POSIX_FADV_DONTNEED)` 把已下文件的干净页丢掉（不需要 root，
  不影响文件内容）——`dl-1214.sh` 里内置。

```bash
./dl-1214.sh                            # 下载 + 逐片 sha256 校验（脚本见本仓库 scripts/）
grep -c 'OK model' dl-1214.log          # 期望 48/48
du -sh ~/dsv41-model-1214               # 476G
```

实测：约 50 MB/s，全程 ~2.5 小时。两个 94.56 GiB 的大分片是 47/48 号。

> 建议在 **head 节点**保留一份这个 checkpoint：视觉编码器（`dsgb10-vision.service`）要从
> `model.safetensors.index.json` + 34 个分片里读 `vision.*`/`aligner.*`/`image_*` 共 266 个张量。
> 如果 head 空间紧张，至少别删它（详见踩坑 #2）。

<a name=step3></a>
## 第 3 步：转换 + 逐字节校验

转换需要 GPU（约 1.2 GB 显存 + 6 GiB 内存），**必须先把推理服务停掉**
（`systemctl --user stop dsgb10-pico`）。

```bash
# 每个 rank 一次；2 个 rank 并行大约 6~8 分钟（0.6 GB/s）
./engine/build/weights/dsw_convert --ckpt ~/dsv41-model-1214 --rank r \
    --out ~/dsgb10-1214/weights/rank$r-1214.dsw --world 4 --threads 8 --mem-gib 6

# 逐字节 un-tile 比对（每 rank 1~2 分钟），必须 0 差异再往下
./engine/build/weights/dsw_verify --ckpt ~/dsv41-model-1214 \
    --file ~/dsgb10-1214/weights/rank$r-1214.dsw --threads 4
```

- 每 rank 输出固定 **77,719,715,840 字节（72.38 GiB）**；
- 4 个 rank 都要过 `dsw_verify`。

<a name=step4></a>
## 第 4 步：重打 Engram 分片

Engram 的两张表在 `layers 1` 和 `layers 14`，权重变了就要重打；**hashmap 不用**
（`engram_hashmap.bin` 是由 tokenizer+config 算出的，两者没变）。

```bash
./engine/build/engram/engram_pack ~/dsv41-model-1214 ~/dsgb10-1214/engram-1214 r
```

每个 rank 产出两个文件（约 2 分钟/rank）：

| 文件 | 大小 |
|---|---|
| `engram-l1-r{r}of4.bin` | 25,344,411,184 B |
| `engram-l14-r{r}of4.bin` | rank0/2: 25,345,104,976 B；rank1/3: 25,345,105,240 B |

<a name=step5></a>
## 第 5 步：分发 + 切 fleet

- `rsync` 走 200G fabric 约 500~700 MB/s，每台 126 GiB 约 4 分钟；
- **新文件用 `-1214` 后缀 / `engram-1214` 目录，旧文件原地留着 → 回滚只要改回 fleet（1 分钟）**；
- fleet 文件（`fleet/cluster.conf`）4 个 rank 都一样地改：

```ini
RANK<r>_WEIGHTS=~/dsgb10/weights/rank{rank}-1214.dsw
RANK<r>_ENGRAM=~/dsgb10/engram-1214
# HASHMAP 不动：~/dsgb10/engram/engram_hashmap.bin
```

> ⚠️ **分发完必须逐文件 `stat` 核对 12 个文件的字节数**（4 rank × 3 个文件）。
> 我们就是在这里踩了 ENOSPC（见踩坑 #1）：`rsync` 没报错但磁盘满，分片被截断成
> 11.9 / 25.3 GiB，引擎第一个请求直接 abort。

一键脚本 `scripts/conv-1214.sh` / `scripts/cutover-1214.sh`（停服务 → 转换 → 校验 → 打包 →
分发 → 换 fleet → 换前端参数 → 起服务 → 验证）。

<a name=step6></a>
## 第 6 步：前端编码切到 1214（含安全分词）

这一步最容易被漏掉。前端（dsfront）有三套 chat 编码变体，**默认的是 `v4.1`**（最早那版），
不是 1017，更不是 1214。拿官方 1214 的 `encoding.py` 生成 6,305 条用例做 `dsfront enccheck` 对拍：

| 前端变体 | 对 1214 官方用例的不一致 |
|---|---|
| `--encoding v4.1`（默认） | **3,338 / 6,305**（其中 265 条只是 effort 数值 50 vs 75） |
| `--encoding 1017` | 2 / 6,305 |
| `--encoding 1214`（升级新增） | 2 / 6,305（float content 边角，与 1017 变体一致） |

1017/1214 相对 v4.1 的差异：effort 名称→数值（low 50 / high 75 / max 100）、工具命名空间
`ns::name`、一轮内思维链跨工具调用保留、`tool_result` 自带内容块、merge before images，
以及 **1214 新增的安全分词**。

### 1214 的变更：安全分词（防 Control-Token Injection）

1214 的 `encoding/encoding.py` 重写了分词管线（官方强调的「大坑一」）：

- `encode_messages()` 返回 `str` 子类 `_Prompt`，上面挂 `special_spans` —— 模板写入的
  控制符（`<｜User｜>`、`<｜Assistant｜>`、`</think>`、`｜DSML｜`、8 个 grounding 标记
  `<｜point｜>`/`<｜box｜>`/…）的字节区间；
- `tokenize_prompt(prompt, tokenizer)`：合法模板控制符按 span 直接查表给 id；
  **用户输入 / 工具结果里的同名串交给「清掉 added_tokens 的词表」按普通文本编码**，
  不再被当成控制符（1017 及之前的 `tokenizer.encode(prompt)` 会中招）；
- grounding 标记只在 assistant 内容 / 工具参数里算控制符，用户消息里不算。

我们的 Rust 前端（`frontend/src/`）按此实现：

- `encoding.rs`：新增 `Prompt { text, spans }`（`push_str` 普通文本、`push_special` 控制符、
  `push_text` 识别 grounding 标记、`push_prompt` 合并），新增变体 `V41_1214`
  （= 1017 的行为 + 安全分词）；
- `tokenizer/mod.rs`：`encode_plain`（不切 added token）、`encode_with_spans`、
  `encode_parallel_with_spans`（并行分块不拆 span）、`added_token_id`；
- `session.rs`：`plan_spans()` —— 前缀复用逻辑不变，切点仍只在 added-token 边界；
- `server.rs`：文本 / 图片两条路径都改为带 spans 的分词。

**对拍结果（官方参考 vs 本移植，逐 token）**

| 套件 | 结果 |
|---|---|
| 1214 官方用例 6,305 encode + 4,009 parse | 2 处不一致（float content 宽松，与 1017 变体相同） |
| 上述用例附 token ids：5,606 条 | **0 不一致** |
| 注入用例 84 条（用户/工具文本里塞 `<｜Assistant｜>`、`<｜User｜>`、`</think>`、`｜DSML｜`、grounding 标记） | **0 不一致** |
| 旧套件 V4.1 6,201 / 1017 6,305 | 各 0 不一致（未破坏旧变体） |
| `cargo test` | 46 + 2 全过 |

落地上线：`start-pico.sh` 的 `DSGB10_FRONT_ARGS` 加 `--encoding 1214`，重启后
`/v1/models`、普通问答、注入请求全部验证通过。

> 如果你的模型 API 网关是自建的（不是本仓库的 Rust 前端）：照官方 `encoding/README.md`
> 的红线来——**不要把 `encode_messages()` 的返回值转成普通 `str`、不要序列化传输、
> 不要再直接 `tokenizer.encode(prompt)`**，必须用 `tokenize_prompt()` 或等价实现。

<a name=step7></a>
## 第 7 步：启动 + 验收

```bash
systemctl --user start dsgb10-pico.service
# 等日志出现 state: serving（正常 20 秒）

KEY=$(cat ~/dsgb10-data/api-key)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"用一句话说明什么是 TP4。"}],"max_tokens":80}'
```

验收项：

- [ ] `systemctl --user is-active dsgb10-pico.service` → `active`
- [ ] `/v1/models` 返回 `deepseek-v4.1-flash`
- [ ] 文本问答正常
- [ ] 图片问答正常（若使用视觉编码器 sidecar，检查 `dsgb10-vision.service` 与 `--model` 路径）
- [ ] 4 个 rank 的 `dsgb10_rank` 都在（head + 3 worker）
- [ ] 监控面板显示 `up=True engine_ok=True`

---

<a name=agent></a>
<a name=fromzero></a>
## 从零部署（全新集群，没有 1017）

本仓库的核心是 1017 → 1214 的升级教程，但**全新集群从零部 1214 也是同一条路**，只是多了
前面几节。完整步骤见 skill
[`skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md`](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md)，
要点：

| 阶段 | 做什么 |
|---|---|
| 0 前置 | 4× DGX Spark；ConnectX-7 有向环（f0→下一台 f1）；每箱各自的 /24 + RoCE v2 GID；`kho=off`；驱动 580.178.04；CUDA 13.0 / CMake / Rust |
| 1 构建 | `cmake -S engine -B engine/build && cmake --build engine/build -j4`；`cd frontend && cargo build --release` |
| 2 fleet | 复制 `fleet/homelab.conf` → `fleet/cluster.conf`，填 4 台的 SSH / 环地址 / 权重与 Engram 路径 |
| 3 下载 | 475.3 GiB checkpoint（`scripts/dl-1214.sh`，同第 2 步） |
| 4 转换 | 4 个 rank 的 `.dsw`（77,719,715,840 B）+ `dsw_verify` 逐字节 0 差异（同第 3 步） |
| 5 Engram | `engram_pack` × 4 + `make_hashmap_stdlib.py` 生成 518,048 B 的 hashmap（从零部署要自己算；升级可复用） |
| 6 分发 | rsync 到 3 台 worker，`stat` 核对 12 个文件 |
| 7 起服务 | `service.sh start`，前端参数 **`--encoding 1214`**（默认 v4.1 会错 3338/6305 用例） |
| 8 验收 | `/v1/models`、文本/图片问答、benchmark（decode ~80–160 tok/s、prefill 3.2k→9.2k tok/s）、内存 ~22–25 GiB 余量 |

从零部署与升级的唯一实质区别：**hashmap 要自己生成**（`make_hashmap_stdlib.py`），以及
要自己建 fleet 文件、构建二进制、初始化 API key。其余（权重转换、Engram 打包、`--encoding 1214`、
踩坑）完全一样。

---

<a name=agent></a>
## 🤖 给 Agent 用的安装 Skill（两个）

本仓库带两个 **Agent Skill**（Agent Skills 规范：目录 + `SKILL.md`，带 `name` / `description` 前置元数据）：

| Skill | 用于 |
|---|---|
| [`skills/deepseek-v4.1-flash-1214-upgrade/SKILL.md`](skills/deepseek-v4.1-flash-1214-upgrade/SKILL.md) | **平滑升级**：已有 1017 在跑，原地升到 1214（三件事：换权重 / 重打 Engram / `--encoding 1214`，带回滚） |
| [`skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md`](skills/deepseek-v4.1-flash-1214-from-zero/SKILL.md) | **从零部署**：全新 4× DGX Spark 环网，从装依赖、构建引擎、写 fleet、下权重到起服务与验收 |

Agent 装上对应 skill 后，遇到「把 4× DGX Spark 环网升到 1214」或「从零部署 1214」会自动按里面的步骤、门槛和回滚点执行。

### 安装

```bash
# 任选其一的 skills 目录（按你的 Agent 而定）
# pi
mkdir -p ~/.pi/agent/skills && cp -r skills/deepseek-v4.1-flash-1214-* ~/.pi/agent/skills/
# Claude Code
mkdir -p ~/.claude/skills   && cp -r skills/deepseek-v4.1-flash-1214-* ~/.claude/skills/
# Codex
mkdir -p ~/.codex/skills    && cp -r skills/deepseek-v4.1-flash-1214-* ~/.codex/skills/
# 通用 Agent Skills 位置
mkdir -p ~/.agents/skills   && cp -r skills/deepseek-v4.1-flash-1214-* ~/.agents/skills/
```

或克隆仓库后：

```bash
git clone https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark.git
cp -r deepSeek-v4.1-Flash-1214-4x-DGX-Spark/skills/deepseek-v4.1-flash-1214-* ~/.pi/agent/skills/
```

### 直接用对话触发（无需装 skill 也可以）

升级（已有 1017）：

```text
我的机器是 4× NVIDIA DGX Spark（GB10，128GiB 统一内存），一条 ConnectX-7 无交换机有向环网，
TP4，跑 pico-dgx-ds4（dsgb10_rank ×4 + dsfront），现在跑 DeepSeek-V4.1-Flash-1017。
请按 https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark 的教程
（或已加载的 skill `deepseek-v4.1-flash-1214-upgrade`）把服务升级到 1214：
先做同架构核验，再下载/转换/校验/重打 Engram/分发，最后切 --encoding 1214 并验收。
每一步的失败条件与回滚点按 skill 来；不要在 steps 之间跳过校验。
```

从零部署（全新集群）：

```text
我的机器是 4× NVIDIA DGX Spark（GB10，128GiB 统一内存），ConnectX-7 有向环、TP4，还没有任何模型服务。
请按 https://github.com/Deep-AI-Evo/deepSeek-v4.1-Flash-1214-4x-DGX-Spark 的教程
（或已加载的 skill `deepseek-v4.1-flash-1214-from-zero`）从零部署 DeepSeek-V4.1-Flash-1214
（pico-dgx-ds4 引擎 + dsfront）：前置检查 → 构建 → 写 fleet → 下权重 → 转换/校验 → 打 Engram+hashmap
→ 分发 → `--encoding 1214` 起服务 → 验收。按 skill 里的门槛逐步做，不要跳。
```

---

<a name=rollback></a>
## 回滚（1 分钟）

旧权重 `rank{r}.dsw` 与旧 Engram `engram-l*-r{r}of4.bin` 一直原样保留，回滚只需：

```bash
cp fleet/cluster.conf.bak-1017 fleet/cluster.conf
# start-pico.sh 去掉 --encoding 1214（或改回 1017）
systemctl --user restart dsgb10-pico
```

<a name=pitfalls></a>
## 踩坑清单

1. **ENOSPC 把 Engram 分片截断**
   head 上拷贝时磁盘满（两份 1017 的 safetensors 还在），`engram-l14-r0of4.bin` 只拷到
   11.9 / 25.3 GiB；引擎第一个请求就报 `engram: read returned 0, needed 352` 直接 abort（rc 134）。
   同一时段 `cp dsgb10_rank` 也因 `No space left on device` 失败，第一次启动失败。
   **对策**：清盘重拷；**分发后逐文件 stat 核对 12 个文件**；`Restart=on-failure`（60 s 重试）
   兜住了那次启动失败。
2. **vision 服务还指着旧目录**
   清理磁盘时删了 `~/dsv41-model` 的 safetensors 和 `model.safetensors.index.json`，
   而 `dsgb10-vision.service --model` 还指它 → 重启后图片请求报
   `No such file: .../model.safetensors.index.json`。
   **对策**：改指 `~/dsv41-model-1214`；**head 必须保留 `~/dsv41-model-1214`（476 GiB）
   和 `~/dsv41-model/tokenizer.json`（6.3 MB）**。
3. **同机其它模型的 systemd 自启**
   检查是否有旧模型（如 GLM/TensorFold）的 systemd 单元仍 enabled。它们若在开机时
   拉起另一个大模型（gpu-util 0.84 ≈ 107 GiB），会和环网引擎抢同一块 128 GiB 统一内存
   → direct reclaim、sshd 卡死，只能断电。
   **对策**：`sudo systemctl disable --now <旧模型单元>`；或给它的启动脚本加静态守卫
   （检测到 pico 已部署就拒绝）；`cluster-guard.sh` 在引擎运行时自动停掉抢内存的容器并告警。
4. **开机 GPU 健康检查**
   `wait-ring.sh` 加 `nvidia-smi` 检查（4 台，经 ssh），GPU 不健康时等到 deadline 再退出
   （开机瞬间驱动/sshd 未就绪不误判）。此前遇到某台机器 GSP 启动失败
   （Xid 169 → 119 → `RmInitAdapter failed`）时会直接 CUDA abort、环网永远凑不齐 4 个 rank，
   日志里只有一句 `Aborted`。
5. **邻居不可达 60 s 就放弃本轮**，交 `Restart=on-failure`（60 s）重试，不再傻等 600 s。
6. **前端默认变体是 `v4.1`**：不显式给 `--encoding 1214`，effort 数值 / 工具命名空间全错。

<a name=checklist></a>
## 升级检查清单

- [ ] `config.json` md5、tensor 名单、`total_size` 与 1017 一致（同架构）
- [ ] `dsw_convert --plan` 与 1017 输出一致（72.38 GiB / rank）
- [ ] 48 片权重下载齐、逐片 sha256 通过（475.3 GiB）
- [ ] 4 个 rank 的 `.dsw` 转换完 + `dsw_verify` 逐字节 0 差异（77,719,715,840 B）
- [ ] 4 个 rank 的 Engram 分片重打完；`engram_hashmap.bin` 复用
- [ ] 12 个文件分发后 `stat` 字节数全部核对（踩坑 1）
- [ ] `fleet/cluster.conf` 的 `RANK<r>_WEIGHTS` / `RANK<r>_ENGRAM` 指 -1214
- [ ] 前端 `--encoding 1214`
- [ ] head 保留 `~/dsv41-model-1214`（vision 用）+ `~/dsv41-model/tokenizer.json`
- [ ] vision 服务 `--model ~/dsv41-model-1214`
- [ ] 4 台都没有别的模型自启（踩坑 3）
- [ ] `wait-ring.sh` 有 GPU 健康检查（踩坑 4）
- [ ] 启动后 `/v1/models`、文本问答、图片问答都通；benchmark 与 1017 基线对比
- [ ] 旧 1017 权重 / Engram 保留（回滚路径）
