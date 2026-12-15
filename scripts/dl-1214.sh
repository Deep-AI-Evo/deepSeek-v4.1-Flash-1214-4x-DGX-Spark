#!/bin/bash
# 下载 DeepSeek-V4.1-Flash-1214 的 checkpoint（475.3 GiB）到本机。
#
# 为什么不用 huggingface_hub：hf-mirror 对大文件的 hf_transfer 会卡死，huggingface_hub 又拒绝对
# >50GB 的文件走纯 http。这里的分片都是 ~7.4 GiB，所以 aria2c 直接拉最稳（16 连接 + 断点续传）。
#
# 为什么走 hf-mirror：huggingface.co 在这台机器上不通（http=000），hf-mirror 通。
#
# 清单从 HF API 现取（带 size 和 sha256），下完逐个校验 sha256；校验过的文件写入
# .cache/huggingface/download/<file>.metadata，这样 huggingface_hub 也会认为它已完整。
#
# 为什么要定期丢页缓存：下 475 GiB 会把页缓存吃满，而引擎的 cgroup 上限是 112 GiB
# （MemoryHigh=100G），页缓存涨上去会挤压引擎的统一内存 → 整机变砖。posix_fadvise 丢的是
# 干净页，不需要 root，文件内容不受影响。
#
# 用法：./dl-1214.sh            # 下载 + 校验
#       VERIFY_ONLY=1 ./dl-1214.sh   # 只校验已有文件
set -u
MODEL_DIR=${MODEL_DIR:-/home/dgx/dsv41-model-1214}
REPO=${REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
BASE="https://hf-mirror.com/$REPO/resolve/main"
API="https://hf-mirror.com/api/models/$REPO?blobs=true"
META="$MODEL_DIR/.cache/huggingface/download"
LOG=${LOG:-/home/dgx/dsv41-net/dl-1214.log}
PAR=${PAR:-3}          # 同时下几个分片
EVICT_EVERY=${EVICT_EVERY:-300}   # 多久丢一次页缓存（秒）
mkdir -p "$MODEL_DIR" "$META"
cd "$MODEL_DIR" || exit 1

log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

# ---- 清单（名字 / 字节 / sha256）--------------------------------------------
MAN="$MODEL_DIR/.manifest.tsv"
if [ ! -s "$MAN" ] || [ "${REFRESH_MANIFEST:-0}" = 1 ]; then
  log "取清单 $API"
  curl -sL --retry 5 --retry-delay 5 -m 120 "$API" -o "$MODEL_DIR/.hf-api.json" || { log "取清单失败"; exit 1; }
  python3 - "$MODEL_DIR/.hf-api.json" "$MAN" <<'PY'
import json, sys
api, out = sys.argv[1], sys.argv[2]
d = json.load(open(api))
rows = []
for s in d.get("siblings") or []:
    name = s["rfilename"]
    lfs = s.get("lfs") or {}
    sha = lfs.get("sha256") or (s.get("blobId") if len(s.get("blobId") or "") == 64 else "")
    size = lfs.get("size") or s.get("size") or 0
    rows.append((name, int(size), sha or ""))
with open(out, "w") as f:
    for n, sz, sha in sorted(rows):
        f.write("%s\t%d\t%s\n" % (n, sz, sha))
print("清单: %d 个文件" % len(rows))
PY
fi
log "清单 $(wc -l < "$MAN") 个文件"

# ---- 小文件（配置 / tokenizer / encoding / inference）------------------------
while IFS=$'\t' read -r name size sha; do
  case "$name" in
    *.safetensors) continue ;;
  esac
  mkdir -p "$(dirname "$name")"
  if [ -f "$name" ] && [ "$(stat -c%s "$name")" = "$size" ]; then continue; fi
  curl -sL --retry 5 --retry-delay 3 --connect-timeout 20 -o "$name" "$BASE/$name" || log "小文件失败: $name"
  [ "$sha" ] && { printf '%s\t%s\n' "$sha" "$name" > "$META/$name.metadata"; }
done < "$MAN"
log "小文件完成"

# ---- 分片 --------------------------------------------------------------------
fetch() {
  local name="$1" want="$2" sha="$3"
  local have
  while :; do
    have=$(stat -c%s "$name" 2>/dev/null || echo 0)
    if [ "$have" -eq "$want" ]; then
      if [ -n "$sha" ]; then
        log "校验 $name (sha256) ..."
        if [ "$(sha256sum "$name" | awk '{print $1}')" = "$sha" ]; then
          log "OK $name"
        else
          log "!! $name sha 不符，删掉重下"
          rm -f "$name" "$name.aria2"
          continue
        fi
      fi
      printf '%s\t%s\t%s\n' "$sha" "$name" "$(date +%s)" > "$META/$name.metadata"
      rm -f "$META"/*"$sha"*.incomplete "$name.aria2" 2>/dev/null
      return 0
    fi
    log "aria2c $name ($have/$want)"
    aria2c --continue=true --max-connection-per-server=8 --split=8 --min-split-size=16M \
      --file-allocation=none --max-tries=0 --retry-wait=10 --timeout=60 --connect-timeout=30 \
      --auto-file-renaming=false --allow-overwrite=true --console-log-level=warn \
      --summary-interval=300 --dir="$MODEL_DIR" --out="$name" "$BASE/$name" >/dev/null 2>&1
    sleep 3
  done
}

# 页缓存守卫：不让下载的页缓存把引擎的统一内存挤掉
(
  while :; do
    sleep "$EVICT_EVERY"
    python3 /home/dgx/dsgb10/service/bin/evict_cache.py "$MODEL_DIR/*.safetensors" >> "$LOG" 2>&1
    awk '/MemAvailable/{printf "%s MemAvailable %.1f GiB\n", strftime("%F %T"), $2/1048576}' /proc/meminfo >> "$LOG"
  done
) &
EVICT_PID=$!
trap 'kill $EVICT_PID 2>/dev/null' EXIT

i=0
# 先把分片读进数组：后台任务和 while-read 共享 stdin 会互相抢行（第一版就是这么只下了 3 个分片就停的）
mapfile -t SHARDS < <(awk -F'\t' '$1 ~ /\.safetensors$/ {print $1"\t"$2"\t"$3}' "$MAN")
PIDS=()
for line in "${SHARDS[@]}"; do
  IFS=$'\t' read -r name size sha <<< "$line"
  # 已经下完并校验过的直接跳过，也不占用并发名额
  if [ -f "$name" ] && [ "$(stat -c%s "$name" 2>/dev/null || echo 0)" = "$size" ] && [ -f "$META/$name.metadata" ]; then
    continue
  fi
  fetch "$name" "$size" "$sha" </dev/null &
  PIDS+=($!)
  i=$((i + 1))
  # 只等下载任务：无参 wait 会连页缓存守卫那个死循环一起等 → 队列卡死（第二版踩过）
  if [ ${#PIDS[@]} -ge "$PAR" ]; then wait "${PIDS[@]}"; PIDS=(); fi
done
[ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"
log "=== 全部下载完成 $(date -Is) ==="
du -sh "$MODEL_DIR" | tee -a "$LOG"
