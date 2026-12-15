#!/bin/bash
# 把 DeepSeek-V4.1-Flash-1214 的 checkpoint 转成 4 个 rank 的权重文件和 Engram 分片，并分发到 4 台机器。
#
#   ./conv-1214.sh plan        # 只打印 4 个 rank 的转换计划（读文件头，不用 GPU）
#   ./conv-1214.sh convert     # 4 个 rank 依次转换 + 逐字节校验 + 打 Engram 分片（要用 GPU！引擎必须停）
#   ./conv-1214.sh distribute  # 把每个 rank 的 .dsw 和 Engram 分片发到对应那台机器
#   ./conv-1214.sh all         # plan + convert + distribute
#
# 为什么不能直接用 safetensors：引擎吃的是 .dsw（自己的分块格式，TP4 切分好的），
# 由 engine/build/weights/dsw_convert 从 checkpoint 切出来；Engram 的两张表在 layers 1/14 里，
# 权重变了就得用 engine/build/engram/engram_pack 重新打（hashmap 不用，tokenizer/config 没变）。
#
# 新文件用 -1214 后缀 / engram-1214 目录，老文件原地保留 → 回滚只要改回 fleet 文件再重启。
set -u
ROOT=/home/dgx/pico-dgx-ds4/ds41f-4xgx10-switchless
CKPT=${CKPT:-/home/dgx/dsv41-model-1214}
OUT=${OUT:-/home/dgx/dsgb10-1214}
LOG=${LOG:-/home/dgx/dsv41-net/conv-1214.log}
B=$ROOT/engine/build
# 三台 worker 的 fabric 地址（rank1/2/3），rank0 是本机
PEER=(10.10.0.11 10.10.1.11 10.10.2.11)
SSH="ssh -i /home/dgx/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/home/dgx/.ssh/known_hosts"
mkdir -p "$OUT/weights" "$OUT/engram-1214"
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

do_plan() {
  log "=== 转换计划（$CKPT）==="
  for r in 0 1 2 3; do
    log "--- rank $r"
    "$B/weights/dsw_convert" --ckpt "$CKPT" --rank "$r" --plan 2>&1 | tail -3 | tee -a "$LOG"
  done
}

do_convert() {
  for r in 0 1 2 3; do
    local f="$OUT/weights/rank$r-1214.dsw"
    if [ -f "$f" ] && [ "$(stat -c%s "$f")" = 77719715840 ]; then
      log "rank $r: $f 已存在，跳过转换"
    else
      log "rank $r: 转换（要用 GPU，引擎必须已经停）"
      "$B/weights/dsw_convert" --ckpt "$CKPT" --rank "$r" --out "$f" --world 4 --threads 8 --mem-gib 6 2>&1 | tail -4 | tee -a "$LOG"
      log "rank $r: 转换完成，size=$(stat -c%s "$f" 2>/dev/null)"
    fi
    log "rank $r: 逐字节校验（dsw_verify）"
    "$B/weights/dsw_verify" --ckpt "$CKPT" --file "$f" --threads 4 2>&1 | tail -4 | tee -a "$LOG"
    log "rank $r: 打 Engram 分片"
    "$B/engram/engram_pack" "$CKPT" "$OUT/engram-1214" "$r" 2>&1 | tail -3 | tee -a "$LOG"
  done
  log "=== 转换完成 ==="
  ls -la "$OUT/weights" "$OUT/engram-1214" | tee -a "$LOG"
}

do_distribute() {
  for r in 0 1 2 3; do
    f="$OUT/weights/rank$r-1214.dsw"
    [ -f "$f" ] || { log "rank $r: 没有 $f，跳过"; continue; }
    if [ "$r" = 0 ]; then
      install -m 644 "$f" "$HOME/dsgb10/weights/rank0-1214.dsw" && log "rank0: 已放到本机"
    else
      p=${PEER[$((r - 1))]}
      log "rank $r: 发到 $p"
      $SSH "$p" "mkdir -p ~/dsgb10/weights ~/dsgb10/engram-1214" || continue
      rsync -a --info=progress2 "$f" "$p:~/dsgb10/weights/rank$r-1214.dsw" 2>&1 | tail -2 | tee -a "$LOG"
      for L in 1 14; do
        rsync -a --info=progress2 "$OUT/engram-1214/engram-l${L}-r${r}of4.bin" "$p:~/dsgb10/engram-1214/" 2>&1 | tail -2 | tee -a "$LOG"
      done
      log "rank $r: 分发完成"
    fi
  done
  # rank0 的 Engram 分片放本机
  mkdir -p "$HOME/dsgb10/engram-1214"
  for L in 1 14; do
    install -m 644 "$OUT/engram-1214/engram-l${L}-r0of4.bin" "$HOME/dsgb10/engram-1214/" || true
  done
  log "=== 分发完成 ==="
  for r in 0 1 2 3; do
    if [ "$r" = 0 ]; then
      log "rank0 本机: $(ls -la ~/dsgb10/weights/rank0-1214.dsw ~/dsgb10/engram-1214/ 2>/dev/null | tr '\n' ' ')"
    else
      p=${PEER[$((r - 1))]}
      $SSH "$p" "ls -la ~/dsgb10/weights/rank$r-1214.dsw ~/dsgb10/engram-1214/ 2>/dev/null" | tee -a "$LOG"
    fi
  done
}

case "${1:-all}" in
  plan) do_plan ;;
  convert) do_convert ;;
  distribute) do_distribute ;;
  all) do_plan; do_convert; do_distribute ;;
  *) echo "用法: $0 plan|convert|distribute|all" >&2; exit 1 ;;
esac
