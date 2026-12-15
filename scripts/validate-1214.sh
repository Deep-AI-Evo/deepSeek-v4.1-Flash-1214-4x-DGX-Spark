#!/bin/bash
# 1214 切换后的验收：服务状态、API、bench 对比（和 1017 基线）、监控面板。
set -u
ROOT=/home/dgx/pico-dgx-ds4/ds41f-4xgx10-switchless
KEY=/home/dgx/dsgb10-data/api-key
OUT=/home/dgx/dsv41-net
LOG=$OUT/validate-1214.log
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

log "=== 1) 服务状态 ==="
systemctl --user status dsgb10-pico.service --no-pager -l 2>&1 | head -8 | tee -a "$LOG"
log "=== 2) 引擎日志 ==="
tail -6 /home/dgx/dsgb10/service/logs/service.log | cut -c1-170 | tee -a "$LOG"
log "=== 3) 4 个 rank 都在？ ==="
for ip in 10.10.0.11 10.10.1.11 10.10.2.11; do
  printf "%-12s " "$ip" | tee -a "$LOG"
  timeout 12 ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$ip" \
    'pgrep -ax dsgb10_rank | head -1 | grep -o "\-\-rank [0-9]"; awk "/MemAvailable/{printf \"mem %.0f GiB\n\", \$2/1048576}"' 2>&1 | tr '\n' ' ' | tee -a "$LOG"
  echo | tee -a "$LOG"
done
pgrep -ax dsgb10_rank | head -1 | grep -o -- "--rank [0-9]" | tee -a "$LOG"
log "=== 4) /v1/models ==="
curl -s -m 20 -H "Authorization: Bearer $(cat $KEY)" http://127.0.0.1:18893/v1/models | tee -a "$LOG"; echo
log "=== 5) 一次真实推理 ==="
curl -s -m 180 -H "Authorization: Bearer $(cat $KEY)" -H "Content-Type: application/json" \
  http://127.0.0.1:18893/v1/chat/completions \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"用两句话说明 TP4 张量并行。"}],"max_tokens":120,"temperature":0}' \
  | tee -a "$LOG" | head -c 1200; echo
log "=== 6) bench（和 1017 基线同一套）==="
cd "$ROOT" && timeout 1200 python3 bench/bench.py --url http://127.0.0.1:18893/v1 --key-file "$KEY" \
  --model deepseek-v4.1-flash --modes decode,prefill,agentic --out "$OUT/bench-1214.json" 2>&1 | tee -a "$LOG"
log "=== 7) bench 对比（1017 vs 1214）==="
python3 - "$OUT/bench-1017.json" "$OUT/bench-1214.json" <<'PY' | tee -a "$LOG"
import json, sys
def load(p):
    try: return json.load(open(p))
    except Exception: return None
a, b = load(sys.argv[1]), load(sys.argv[2])
if not a or not b:
    print("  基线或新数据缺失:", sys.argv[1], sys.argv[2]); raise SystemExit
for mode in a:
    ra, rb = a[mode], b.get(mode)
    if rb is None: continue
    def rows(r):
        if isinstance(r, list): return r
        if isinstance(r, dict):
            out=[]
            for k,v in r.items():
                if isinstance(v, list): out += v
            return out
        return []
    A, B = rows(ra), rows(rb)
    print("  %s: 1017 %d 条 / 1214 %d 条" % (mode, len(A), len(B)))
    for i,(x,y) in enumerate(zip(A,B)):
        for k in ("decode_tps","e2e_tps","ttft","prefill_tps","total_s","prompt_tokens","cached","completion"):
            if isinstance(x,dict) and isinstance(y,dict) and k in x and k in y:
                try:
                    xv, yv = float(x[k]), float(y[k])
                    d = (yv-xv)/xv*100 if xv else 0
                    print("    %-10s %-14s 1017=%9.2f  1214=%9.2f  %+6.1f%%" % (mode, k, xv, yv, d))
                except Exception: pass
PY
log "=== 8) 监控面板上的这个服务 ==="
curl -s -m 12 http://127.0.0.1:9090/api/state | python3 -c "
import json,sys
d=json.load(sys.stdin)
v=d['services'].get('pico V4.1-Flash 4×Spark 环网 :18893',{})
print('  up=%s engine_ok=%s model=%s running=%s waiting=%s decode=%.1f prefill=%.0f spec_acc=%s' % (
  v.get('up'), v.get('engine_ok'), v.get('model'), v.get('running'), v.get('waiting'),
  v.get('decode_tps') or 0, v.get('prefill_tps') or 0, v.get('spec_acc')))
" | tee -a "$LOG"
log "=== 验收结束 ==="
