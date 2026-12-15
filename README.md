<div align="center">

# DeepSeek-V4.1-Flash-1214 升级教程

**从 1017 平滑升级到 1214 —— 4× DGX Spark TP4 环网 · pico-dgx-ds4**
**权重零改 · 引擎不重编译 · 可 1 分钟回滚**

[![Model](https://img.shields.io/badge/🤗%20Model-DeepSeek--V4.1--Flash--1214-blue)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Previous](https://img.shields.io/badge/Previous-DeepSeek--V4.1--Flash--1017-lightgrey)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
[![Platform](https://img.shields.io/badge/Platform-4%C3%97%20DGX%20Spark%20GB10-76b900)](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
[![Stack](https://img.shields.io/badge/Stack-pico--dgx--ds4-8a2be2)](https://github.com/Picom-code/pico-dgx-ds4)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

---

## 📑 目录

- [这个教程解决什么问题](#what)
- [先说结论：升级要做什么](#tldr)
- [第 1 步：核验同架构（决定要不要重编译引擎）](#step1)
- [第 2 步：下载 475 GiB 权重](#step2)
- [第 3 步：转换 + 逐字节校验](#step3)
- [第 4 步：重打 Engram 分片](#step4)
- [第 5 步：分发 + 切 fleet](#step5)
- [第 6 步：前端编码切到 1214（含安全分词）](#step6)
- [第 7 步：启动 + 验收 + 性能对比](#step7)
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

本教程记录在一套已经在跑 1017 的 **4× DGX Spark（GB10）无交换机 ConnectX-7 环网、TP4、
pico-dgx-ds4 引擎 + dsfront 前端** 上，把它原地升到 1214 的完整过程：
要改什么、哪些不用改、实测数据、以及我们踩过的全部坑。

> 如果你的集群是 vLLM / SGLang / MiaAI-Lab kit，这套"权重 + Engram + 编码"的流程同样适用，
> 只是引擎侧的启动参数由各自的栈负责。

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
  不影响文件内容）——脚本 `dl-1214.sh` 里内置。

```bash
~/dsv41-net/dl-1214.sh                 # 下载 + 逐片 sha256 校验
grep -c 'OK model' ~/dsv41-net/dl-1214.log   # 期望 48/48
du -sh ~/dsv41-model-1214              # 476G
```

实测：约 50 MB/s，全程 ~2.5 小时。两个 94.56 GiB 的大分片是 47/48 号。

> 建议保留一份这个 checkpoint 在 **head 节点**：视觉编码器（`dsgb10-vision.service`）要从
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

一键脚本：`~/dsv41-net/cutover-1214.sh run`（停服务 → 转换 → 校验 → 打包 → 分发 →
换 fleet → 换前端参数 → 起服务 → 验证），`rollback` 回 1017。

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

1214 的 `encoding/encoding.py` 重写了分词管线（官方强调的"大坑一"）：

- `encode_messages()` 返回 `str` 子类 `_Prompt`，上面挂 `special_spans` —— 模板写入的
  控制符（`<｜User｜>`、`<｜Assistant｜>`、`</think>`、`｜DSML｜`、8 个 grounding 标记
  `<｜point｜>`/`<｜box｜>`/…）的字节区间；
- `tokenize_prompt(prompt, tokenizer)`：合法模板控制符按 span 直接查表给 id；
  **用户输入 / 工具结果里的同名串交给"清掉 added_tokens 的词表"按普通文本编码**，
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
| 注入用例 81 条（用户/工具文本里塞 `<｜Assistant｜>`、`<｜User｜>`、`</think>`、`｜DSML｜`、grounding 标记） | **0 不一致** |
| 旧套件 V4.1 6,201 / 1017 6,305 | 各 0 不一致（未破坏旧变体） |
| `cargo test` | 46 + 2 全过 |

落地上线：`start-pico.sh` 的 `DSGB10_FRONT_ARGS` 加 `--encoding 1214`，重启后
`/v1/models`、普通问答、注入请求全部验证通过。

> 如果你的模型 API 网关是自建的（不是本仓库的 Rust 前端）：照官方 `encoding/README.md`
> 的红线来——**不要把 `encode_messages()` 的返回值转成普通 `str`、不要序列化传输、
> 不要再直接 `tokenizer.encode(prompt)`**，必须用 `tokenize_prompt()` 或等价实现。

<a name=step7></a>
## 第 7 步：启动 + 验收 + 性能对比

```bash
systemctl --user start dsgb10-pico.service
# 等日志出现 state: serving（正常 20 秒）

KEY=$(cat ~/dsgb10-data/api-key)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models
curl -s -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"用一句话说明什么是 TP4。"}],"max_tokens":80}'
```

**同机同 bench 对比（1017 → 1214）**

| 项 | 1017 | 1214 |
|---|---|---|
| decode prose | 77.5 tok/s | 81.2 |
| decode code | 117.2 | 122.8 |
| decode agentic | 117.8 | 105.8 |
| decode json | 159.1 | 157.6 |
| prefill ~1k / 4k / 16k / 32k / 64k | 3220 / 7204 / 8445 / 8951 / 9237 | 3217 / 7346 / 8063 / 8909 / 9189 |
| agentic TTFT 首轮 | 1.993 s | 1.976 s |
| agentic TTFT 后续（前缀缓存） | ~0.38 s | ~0.36 s |

吞吐基本持平（同架构同量化），提升在能力面。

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
3. **rank3 的系统级 GLM 自启**
   `glm53-dflash2.service` 仍 enabled：每 10 分钟重试一次拉起 GLM-5.3 vLLM（gpu-util 0.84
   ≈ 107 GiB），和环网引擎抢同一块 128 GiB 统一内存 → 两套栈同驻会把机器拖进 direct reclaim
   （sshd 卡死，只能断电，12-02 事故同款）。
   **对策**：`run-dflash2.sh` 加静态守卫（pico 已部署就拒绝）+ `cluster-guard.sh`
   在引擎运行时自动停 `glm53-flash-head/worker` 容器并告警；建议 `sudo systemctl disable`。
4. **开机 GPU 健康检查**
   `wait-ring.sh` 加 `nvidia-smi` 检查（4 台，经 ssh），GPU 不健康时等到 deadline 再退出
   （开机瞬间驱动/sshd 未就绪不误判）。此前 12-14 早上 rank3 的 GSP 启动失败
   （Xid 169 → 119 → `RmInitAdapter failed`）会让引擎直接 CUDA abort、环网永远凑不齐 4 个
   rank，日志里只有一句 `Aborted`。
5. **邻居不可达 60 s 就放弃本轮**，交 `Restart=on-failure`（60 s）重试，不再傻等 600 s。
6. **前端默认变体是 `v4.1`**：不显式给 `--encoding 1214`，effort 数值 / 工具命名空间全错。
7. **夜间 03:00 自动关机仍生效**（head cron `cluster-shutdown.sh`、rank2/3 的
   `nightly-poweroff.timer`、worker 03:02 `worker-shutdown.sh`）：重启后到点仍会关机。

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
