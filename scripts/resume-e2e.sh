#!/usr/bin/env bash
# No-spend proof that an interrupted `vera index` resumes without re-embedding.
# Usage: scripts/resume-e2e.sh [path/to/vera]   (a local mock embedder; no network, no key)
set -euo pipefail
V=${1:-"$(cd "$(dirname "$0")/.." && pwd)/target/debug/vera"}
W=$(mktemp -d); SP=""
trap '[ -n "$SP" ] && kill $SP 2>/dev/null; command rm -rf -- "$W"' EXIT
mkdir -p "$W/repo" "$W/home"; cd "$W/repo"; git init -q .
for i in $(seq 1 60); do printf 'fn f%d() {\n  let x = %d;\n  println!("value {}", x);\n}\n' $i $i > f$i.rs; done
python3 -I - "$W" <<'E'
import json,sys
w=sys.argv[1]
c={"local_mode":False,"backend":"api","install_method":"source-build",
 "embedding_api":{"base_url":"http://127.0.0.1:39211/v1","model_id":"mock/model"},
 "core_config":{"indexing":{"max_chunk_lines":256,"default_excludes":[".git",".vera"],"max_file_size_bytes":1000000,"extra_excludes":[],"no_ignore":False,"no_default_excludes":False,"max_chunk_bytes":24576},
 "retrieval":{"default_limit":5,"rrf_k":60.0,"rerank_candidates":50,"reranking_enabled":False,"max_rerank_batch":20,"max_output_chars":12000},
 "embedding":{"batch_size":8,"max_concurrent_requests":1,"max_in_flight_inputs":8,"timeout_secs":5,"max_retries":0,"max_stored_dim":8,"gpu_mem_limit_mb":0,"low_vram":False,"query_prefix":None,"document_prefix":None,"model_aliases":[]}}}
json.dump(c,open(w+"/home/config.json","w"))
E
cat > "$W/mock.py" <<'E'
import sys,json,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
fail_after=int(sys.argv[2]); n=[0]; tot=[0]; lk=threading.Lock()
class H(BaseHTTPRequestHandler):
    def do_POST(s):
        b=json.loads(s.rfile.read(int(s.headers["Content-Length"])))
        with lk:
            n[0]+=1; ok = fail_after==-1 or (fail_after>=0 and n[0]<=fail_after)
            if ok: tot[0]+=len(b["input"])
            open(sys.argv[3],"w").write(f"{n[0]} {tot[0]}")
        if fail_after==-2: s.send_response(400); s.send_header("Content-Length","3"); s.end_headers(); s.wfile.write(b"bad"); return
        if not ok: s.send_response(500); s.send_header("Content-Length","0"); s.end_headers(); return
        d=[{"index":i,"embedding":[float(len(t)%7)+j*0.01 for j in range(8)]} for i,t in enumerate(b["input"])]
        r=json.dumps({"data":d,"usage":{"prompt_tokens":1,"total_tokens":1}}).encode()
        s.send_response(200); s.send_header("Content-Type","application/json"); s.send_header("Content-Length",str(len(r))); s.end_headers(); s.wfile.write(r)
    def log_message(s,*a):pass
ThreadingHTTPServer(("127.0.0.1",int(sys.argv[1])),H).serve_forever()
E
export VERA_EMBED_MAX_OUTAGE_SECS=3 VERA_HOME=$W/home EMBEDDING_MODEL_BASE_URL=http://127.0.0.1:39211/v1 EMBEDDING_MODEL_ID=mock/model EMBEDDING_MODEL_API_KEY=x
rows(){ f=$(ls "$W"/home/embed-cache/mock_model-*.db 2>/dev/null | head -1); [ -n "$f" ] && sqlite3 "$f" 'select count(*) from vec' 2>/dev/null || echo 0; }
run(){ rm -f "$W/count.txt"; python3 -I "$W/mock.py" 39211 "$1" "$W/count.txt" & SP=$!; sleep 0.7
  (cd "$W/repo"; "$V" index . --no-progress > "$W/out.txt" 2>&1; echo $? > "$W/rc.txt"; tail -1 "$W/out.txt" | cut -c1-160) || true
  echo "   mock: calls/vectors-served = $(cat "$W/count.txt" 2>/dev/null || echo '0 0')"; kill $SP; wait $SP 2>/dev/null || true; SP=""; }
fail=0; check(){ [ "$2" = "$3" ] && echo "   ok: $1 = $3" || { echo "   FAIL: $1 = $2, expected $3"; fail=1; }; }
served(){ awk '{print $2+0}' "$W/count.txt" 2>/dev/null || echo 0; }
echo "run1 (upstream dies after 3 calls):"; run 3; check "vectors paid (1 width probe + 2 batches of 8)" "$(served)" 17; check "cache rows after abort" "$(rows)" 16; check "live index exists" "$([ -d "$W/repo/.vera" ] && echo yes || echo no)" no
echo "run2 (healthy upstream, resume):";     run -1; check "vectors paid (60 - 16 cached; width already pinned)" "$(served)" 44; check "cache rows" "$(rows)" 60; check "run2 exit code" "$(cat "$W/rc.txt")" 0; check "live index exists" "$([ -d "$W/repo/.vera" ] && echo yes || echo no)" yes
echo "run3 (healthy, full rerun; expect 0 calls):"; run -1; check "vectors paid" "$(served)" 0; check "run3 exit code" "$(cat "$W/rc.txt")" 0
echo "run4 (I1 publish gate: every input rejected with 400, cache off; the published index must survive):"
H1=$(shasum "$W/repo/.vera/metadata.db" | cut -d' ' -f1)
VERA_EMBED_CACHE=0 run -2
check "run4 exit code (must be nonzero)" "$([ "$(cat "$W/rc.txt")" != 0 ] && echo nonzero || echo zero)" nonzero
check "published index unchanged" "$([ "$(shasum "$W/repo/.vera/metadata.db" | cut -d' ' -f1)" = "$H1" ] && echo same || echo changed)" same
exit $fail
