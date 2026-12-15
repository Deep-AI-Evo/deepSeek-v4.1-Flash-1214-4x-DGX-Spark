# scripts/

这是本次 4× DGX Spark 环网升级里实际跑过的脚本，**路径、worker 地址和 SSH key 都是我们集群的值**，
用之前按自己的集群改：

| 脚本 | 用途 |
|---|---|
| `dl-1214.sh` | 下载 1214 checkpoint（hf-mirror + aria2c 4 并发 + 逐片 sha256 + 定时丢页缓存） |
| `conv-1214.sh` | `plan` / `convert`（`dsw_convert` + `dsw_verify` + `engram_pack`）/ `distribute`（rsync 到 3 台 worker） |
| `cutover-1214.sh` | 一键切换：`preflight` / `run`（停服务 → 转换校验 → 分发 → 换 fleet → 换前端 `--encoding 1214` → 起服务 → 验证）/ `rollback` |
| `validate-1214.sh` | 升级后的验收：服务状态 / 4 个 rank / `/v1/models` / 真实推理 / bench / 面板 |

需要改的地方（脚本顶部）：

- `dl-1214.sh`：`MODEL_DIR`、`LOG`
- `conv-1214.sh`：`ROOT`（pico-dgx-ds4 目录）、`CKPT`、`OUT`、`PEER=(...)`（3 台 worker 地址）、`SSH`（key 路径）
- `cutover-1214.sh`：`ROOT`、`FLEET`、`LOG`，以及 `start-pico.sh` 的路径
- `validate-1214.sh`：`ROOT`、`KEY`
