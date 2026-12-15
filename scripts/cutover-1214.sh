#!/bin/bash
# 把生产环网从 DeepSeek-V4.1-Flash-1017 切到 -1214。
#
#   ./cutover-1214.sh preflight   # 只做检查，不动现网
#   ./cutover-1214.sh run         # 停服务 → 转换+校验+打包 → 分发 → 换 fleet → 起服务 → 验证
#   ./cutover-1214.sh rollback    # 换回 1017 的 fleet 文件并重启
#
# 老文件原地保留（rank<r>.dsw / engram-l*-r<r>of4.bin），新文件用 -1214 后缀 / engram-1214 目录，
# 所以回滚只是换回 fleet 文件再重启，不用重新下载或转换。
#
# 停机窗口 = 4 个 rank 的转换 + 逐字节校验 + Engram 打包 + 分发（估 40~90 分钟，取决于 NVMe）。
# 服务名不变（还是 deepseek-v4.1-flash，客户端配置不用改）；1214 这版记在 ring.owner 里。
set -u
ROOT=/home/dgx/pico-dgx-ds4/ds41f-4xgx10-switchless
CKPT=${CKPT:-/home/dgx/dsv41-model-1214}
OUT=${OUT:-/home/dgx/dsgb10-1214}
FLEET=$ROOT/fleet/cluster.conf
FLEET_BAK=$FLEET.bak-1017
LOG=${LOG:-/home/dgx/dsv41-net/cutover-1214.log}
CONV_PAR=${CONV_PAR:-2}     # 同时转几个 rank（每个要 6 GiB 内存 + 1.2 GB 显存）
mkdir -p "$(dirname "$LOG")"
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

preflight() {
  log "=== 预检 ==="
  local n=0
  for f in "$CKPT"/model-*.safetensors; do
    [ -f "$f" ] || continue
    n=$((n + 1))
  done
  log "checkpoint 分片: $n / 48"
  [ "$n" -eq 48 ] || { log "checkpoint 不完整，先把下载跑完"; return 1; }
  # 每个分片都要有 .metadata（= 已通过 sha256 校验）
  local m=$(ls "$CKPT"/.cache/huggingface/download/*.metadata 2>/dev/null | wc -l)
  log "已校验的分片元数据: $m"
  [ "$m" -ge 48 ] || { log "有分片没校验过"; return 1; }
  log "工具: $(ls $ROOT/engine/build/weights/dsw_convert $ROOT/engine/build/engram/engram_pack 2>/dev/null | wc -l) / 2"
  log "磁盘: $(df -h --output=avail /home | tail -1) 可用（需要 ~120 GiB：72 GiB 权重 + 47 GiB Engram）"
  log "现网服务: $(systemctl --user is-active dsgb10-pico.service)"
  log "=== 预检通过 ==="
}

do_run() {
  preflight || return 1
  log "=== 停服务（停机窗口开始）==="
  systemctl --user stop dsgb10-pico.service
  sleep 3
  log "内存: $(awk '/MemAvailable/{printf "%.0f GiB", $2/1048576}' /proc/meminfo)"
  log "=== 转换 + 校验 + 打包（并行 $CONV_PAR）==="
  mkdir -p "$OUT/weights" "$OUT/engram-1214"
  local pids=()
  for r in 0 1 2 3; do
    (
      local f="$OUT/weights/rank$r-1214.dsw"
      if [ ! -f "$f" ] || [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" != 77719715840 ]; then
        log "rank $r: dsw_convert"
        "$ROOT/engine/build/weights/dsw_convert" --ckpt "$CKPT" --rank "$r" --out "$f" --world 4 --threads 8 --mem-gib 6 >> "$LOG" 2>&1
        log "rank $r: 转换完成 size=$(stat -c%s "$f" 2>/dev/null)"
      else
        log "rank $r: $f 已存在，跳过转换"
      fi
      log "rank $r: dsw_verify（逐字节）"
      "$ROOT/engine/build/weights/dsw_verify" --ckpt "$CKPT" --file "$f" --threads 4 >> "$LOG" 2>&1
      log "rank $r: verify 结束 rc=$?"
      log "rank $r: engram_pack"
      "$ROOT/engine/build/engram/engram_pack" "$CKPT" "$OUT/engram-1214" "$r" >> "$LOG" 2>&1
      log "rank $r: engram_pack 结束 rc=$?"
    ) &
    pids+=($!)
    if [ ${#pids[@]} -ge "$CONV_PAR" ]; then wait "${pids[@]}"; pids=(); fi
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  log "=== 转换结果 ==="
  ls -la "$OUT/weights" "$OUT/engram-1214" | tee -a "$LOG"
  # 四个 rank 的文件必须都在且大小对
  for r in 0 1 2 3; do
    f="$OUT/weights/rank$r-1214.dsw"
    [ -f "$f" ] || { log "缺 $f，放弃切换（回滚）"; return 1; }
    [ "$(stat -c%s "$f")" = 77719715840 ] || { log "$f 大小不对，放弃切换"; return 1; }
    for L in 1 14; do
      g="$OUT/engram-1214/engram-l${L}-r${r}of4.bin"
      [ -f "$g" ] || { log "缺 $g，放弃切换"; return 1; }
    done
  done
  log "=== 分发到各 rank ==="
  /home/dgx/dsv41-net/conv-1214.sh distribute >> "$LOG" 2>&1 || { log "分发失败"; return 1; }
  log "=== 换 fleet 文件 ==="
  [ -f "$FLEET_BAK" ] || cp -a "$FLEET" "$FLEET_BAK"
  sed -i 's#^RANK\([0-3]\)_WEIGHTS=.*#RANK\1_WEIGHTS=~/dsgb10/weights/rank{rank}-1214.dsw#' "$FLEET"
  sed -i 's#^RANK\([0-3]\)_ENGRAM=.*#RANK\1_ENGRAM=~/dsgb10/engram-1214#' "$FLEET"
  grep -E "WEIGHTS|ENGRAM" "$FLEET" | tee -a "$LOG"
  log "=== 前端切到 --encoding 1017 ==="
  # 1214 沿用 1017 的编码格式（effort low 50 / high 75 / max 100、工具命名空间、思维链跨工具调用、
  # tool_result 内容块）。前端原本跑的是默认的 V41 变体：enccheck 对 1214 参考有 3338/6305 处不一致
  # （其中 265 处只是 effort 数值 50 vs 75），而 --encoding 1017 只有 2 处（float content 边界）。
  SP=/home/dgx/dsgb10-data/start-pico.sh
  [ -f "$SP.bak-v41" ] || cp -a "$SP" "$SP.bak-v41"
  if ! grep -q -- "--encoding 1017" "$SP"; then
    sed -i 's#--model-name deepseek-v4.1-flash#--model-name deepseek-v4.1-flash --encoding 1017#' "$SP"
  fi
  grep -n "model-name" "$SP" | tee -a "$LOG"
  log "=== 起服务 ==="
  systemctl --user start dsgb10-pico.service
  for i in $(seq 1 40); do
    sleep 15
    if grep -q "state: serving" /home/dgx/dsgb10/service/logs/service.log && \
       tail -3 /home/dgx/dsgb10/service/logs/service.log | grep -q "serving"; then
      log "=== 起来了（第 $((i * 15)) 秒）==="
      break
    fi
  done
  tail -6 /home/dgx/dsgb10/service/logs/service.log | cut -c1-160 | tee -a "$LOG"
  KEY=$(cat /home/dgx/dsgb10-data/api-key)
  log "=== 验证 /v1/models ==="
  curl -s -m 20 -H "Authorization: Bearer $KEY" http://127.0.0.1:18893/v1/models | tee -a "$LOG"; echo
  log "=== 验证一次推理 ==="
  curl -s -m 120 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    http://127.0.0.1:18893/v1/chat/completions \
    -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"用一句话说明什么是 TP4。"}],"max_tokens":80,"temperature":0}' \
    | head -c 1200 | tee -a "$LOG"; echo
  # 版本记到 ring.owner，看板/日志里能看出跑的是哪一版
  printf '2026-12-14 %s deepseek-v4.1-flash-1214 (cutover from 1017)\n' "$(hostname)" > /home/dgx/dsgb10/ring.owner
  log "=== 切换完成 ==="
}

do_rollback() {
  log "=== 回滚到 1017 ==="
  [ -f "$FLEET_BAK" ] || { log "没有 $FLEET_BAK，没法回滚"; return 1; }
  systemctl --user stop dsgb10-pico.service
  cp -a "$FLEET_BAK" "$FLEET"
  grep -E "WEIGHTS|ENGRAM" "$FLEET" | tee -a "$LOG"
  SP=/home/dgx/dsgb10-data/start-pico.sh
  if [ -f "$SP.bak-v41" ]; then
    cp -a "$SP.bak-v41" "$SP"
    log "前端参数已回滚（--encoding 1017 去掉）"
  fi
  systemctl --user start dsgb10-pico.service
  sleep 90
  tail -4 /home/dgx/dsgb10/service/logs/service.log | cut -c1-160 | tee -a "$LOG"
  log "=== 回滚完成 ==="
}

case "${1:-run}" in
  preflight) preflight ;;
  run) do_run ;;
  rollback) do_rollback ;;
  *) echo "用法: $0 preflight|run|rollback" >&2; exit 1 ;;
esac
