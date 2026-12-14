#!/bin/bash
# ray_cluster.sh [--hostfile FILE] -- <command...>
#   Build a Ray cluster over the hosts of a hostfile, run <command> (a Ray driver) on it, and tear the cluster down.
#
# Run it on the head node: a host of the hostfile, usually the first one. It
#   1. reads the hostfile (--hostfile or $HOSTFILE): one host per line, the first column is a host name or IP, lines
#      starting with # are ignored (an MPI-style "host slots=N" file works as is). One host or none = single node:
#      <command> runs as is, without a Ray cluster (pt_tokenize_ray.py then starts a local Ray instance itself),
#   2. starts the Ray head here and one Ray worker per other host over ssh (passwordless ssh needed), each with
#      --node-ip-address = the address its hostfile name resolves to, its GPU count, the CPU count of its cgroup
#      (Ray would read the host's) and a custom resource node_rank_<k> so actors can be pinned to a node,
#   3. gives every node the same environment: the variables below are written to <log dir>/ray-env.sh (mode 0600) and
#      sourced by each worker before `ray start`, because actors inherit the raylet's environment, not the driver's,
#   4. waits until all nodes and all GPUs are in the cluster (RAY_JOIN_TIMEOUT s, default 600), else fails and shows
#      the last log lines of the missing nodes,
#   5. runs <command> with RAY_ADDRESS, NNODES, NODE_RANK=0, N_GPUS_PER_NODE exported,
#   6. watches the cluster while <command> runs: if a node leaves, <command> is stopped (exit 75) instead of hanging,
#   7. on exit stops only the Ray processes it started (by pid; never `ray stop`, never a pattern kill), so it is safe
#      on a machine where someone else also runs Ray.
#
# Schedulers: this script only needs a hostfile and ssh between the hosts. With another launcher, write the hostfile
# and pass it, e.g.
#   Slurm:  scontrol show hostnames "$SLURM_JOB_NODELIST" > hosts.txt
#   MPI / PBS / LSF: use the generated machine file ($PBS_NODEFILE, an mpirun hostfile, ...), first column only.
#
# Settings (env): HOSTFILE, RAY_PORT (6379), RAY_JOIN_TIMEOUT (600), RAY_LOG_DIR (default ./ray-logs),
#   RAY_PY (python with ray installed; default python3 on PATH), RAY_WATCH_S (30), RAY_TMPDIR (Ray session dir),
#   RAY_SSH_OPTS (extra ssh options), RAY_ENV_PREFIXES (extra variable names to pass to workers; a name ending in _
#   is a prefix). Secrets are never written to ray-env.sh: names containing KEY/TOKEN/SECRET/PASSWORD/PASSWD/CREDENTIAL
#   and AWS_* are skipped (pass them another way if a worker really needs one).
set -uo pipefail
HF=${HOSTFILE:-}
while (( $# )); do
    case $1 in
        --hostfile) HF=${2:?--hostfile needs a file}; shift 2 ;;
        --hostfile=*) HF=${1#*=}; shift ;;
        --) shift; break ;;
        *) break ;;
    esac
done
(( $# )) || { echo "usage: ray_cluster.sh [--hostfile FILE] -- <command...>" >&2; exit 64; }

PORT=${RAY_PORT:-6379}
PY=${RAY_PY:-python3}
LOGD=${RAY_LOG_DIR:-$PWD/ray-logs}; mkdir -p "$LOGD"
TMPR=${RAY_TMPDIR:-/tmp/ray-$(id -un)-$$}          # per launch: our Ray session files only
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 ${RAY_SSH_OPTS:-})
log() { echo "[ray_cluster $(date +%T)] $*" | tee -a "$LOGD/ray-cluster.log" >&2; }
ray_cli() { "$PY" -m ray.scripts.scripts "$@"; }
ngpu_here() { local g; g=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); echo "${g:-0}"; }
ncpu_here() { local c; c=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); echo "${c:-$(nproc)}"; }

# ---- nodes
hosts=()
if [[ -n $HF ]]; then
    [[ -f $HF ]] || { log "hostfile $HF not found"; exit 66; }
    mapfile -t hosts < <(awk 'NF && $1 !~ /^#/ {print $1}' "$HF")
fi
mine=" $(hostname -I 2>/dev/null) $(hostname -i 2>/dev/null) $(hostname) $(hostname -f 2>/dev/null) "
# a hostfile name can be a short DNS name while hostname -f adds a domain, so also compare the address it resolves to
is_me() { local ip; [[ $mine == *" $1 "* ]] && return 0; ip=$(getent hosts "$1" | awk '{print $1; exit}'); [[ -n $ip && $mine == *" $ip "* ]]; }
if (( ${#hosts[@]} <= 1 )); then
    log "single node (${HF:-no hostfile}): no Ray cluster to build, running the command as is"
    export NNODES=1 NODE_RANK=0 N_GPUS_PER_NODE=$(ngpu_here)
    exec "$@"
fi
head=""; for h in "${hosts[@]}"; do is_me "$h" && { head=$h; break; }; done
[[ -n $head ]] || { log "this machine ($mine) is not in $HF: run ray_cluster.sh on a host of the hostfile"; exit 1; }
# the head's address as the other nodes reach it
head_ip=$(getent hosts "$head" | awk '{print $1; exit}'); head_ip=${head_ip:-$head}
workers=(); for h in "${hosts[@]}"; do [[ $h != "$head" ]] && workers+=("$h"); done
N=${#hosts[@]}; G=$(ngpu_here)
export NNODES=$N NODE_RANK=0 N_GPUS_PER_NODE=$G RAY_ADDRESS=$head_ip:$PORT
log "head $head ($head_ip) + ${#workers[@]} workers, $G GPUs per node, logs $LOGD"

# ---- environment for the workers (no secrets)
ENVF=$LOGD/ray-env.sh
pfx="PATH LD_LIBRARY_PATH PYTHONPATH VIRTUAL_ENV CONDA_PREFIX HOME LANG TZ PT_TOK_ ${RAY_ENV_PREFIXES:-}"
pfx+=" NCCL_ CUDA_ CUDNN_ TORCH_ PYTORCH_ HF_ TRANSFORMERS_ TOKENIZERS_ OMP_ MKL_ RAYON_ UCX_ GLOO_"
pfx+=" RAY_DEDUP_LOGS RAY_BACKEND_LOG_LEVEL"
( umask 077
  : > "$ENVF"
  while IFS= read -r -d '' kv; do
      k=${kv%%=*}
      [[ $k =~ (KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL) || $k == AWS_* ]] && continue
      [[ $k == RAY_ADDRESS || $k == NODE_RANK || $k == RAY_TMPDIR ]] && continue
      for p in $pfx; do
          if [[ $k == "$p" || ( $p == *_ && $k == "$p"* ) ]]; then printf 'export %s=%q\n' "$k" "${kv#*=}" >> "$ENVF"; break; fi
      done
  done < <(env -0) )
log "env for workers: $(grep -c . "$ENVF") variables -> $ENVF"

# ---- cleanup: only what we started
pids=(); started=()
cleanup() {
    local rc=$?; trap - EXIT INT TERM
    [[ -n ${watch_pid:-} ]] && kill "$watch_pid" 2>/dev/null
    # the stop file stays until the worker's retry loop has seen it (the loop removes it): `ray start --block` can take
    # longer than any fixed delay to exit on TERM, and a loop that missed the file would re-join a dead head
    cpids=()
    for w in "${started[@]}"; do
        ssh "${SSH_OPTS[@]}" -o ConnectTimeout=10 "$w" "touch $TMPR.stop; p=\$(cat $TMPR.pid 2>/dev/null) || exit 0
            kill -TERM \$p 2>/dev/null; for i in \$(seq 30); do kill -0 \$p 2>/dev/null || exit 0; sleep 1; done; kill -KILL \$p 2>/dev/null" >/dev/null 2>&1 &
        cpids+=($!)
    done
    if [[ -n ${head_pid:-} ]]; then
        kill -TERM "$head_pid" 2>/dev/null
        for i in $(seq 20); do kill -0 "$head_pid" 2>/dev/null || break; sleep 1; done
        kill -0 "$head_pid" 2>/dev/null && { log "head ray did not stop on TERM; KILL"; kill -KILL "$head_pid"; }
    fi
    # bounded: never hang here on a worker ssh that does not end
    local busy=0
    for i in $(seq 60); do
        busy=0; for p in "${pids[@]}" "${cpids[@]}"; do kill -0 "$p" 2>/dev/null && busy=1; done
        (( busy )) || break; sleep 1
    done
    (( busy )) && log "worker ssh still running after 60 s; killing the local ssh (check the node for a leftover ray start)"
    kill "${pids[@]}" "${cpids[@]}" 2>/dev/null
    log "stopped (exit $rc)"
    exit $rc
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM

# ---- head
# python directly (not the ray_cli function) so that $! is the `ray start --block` process itself
"$PY" -m ray.scripts.scripts start --head --block --node-ip-address="$head_ip" --port="$PORT" --num-gpus="$G" --num-cpus="$(ncpu_here)" \
    --resources='{"node_rank_0": 1}' --temp-dir="$TMPR" --include-dashboard=false --disable-usage-stats \
    > "$LOGD/ray-node0.log" 2>&1 &
head_pid=$!
for i in $(seq 60); do ray_cli status --address="$RAY_ADDRESS" >/dev/null 2>&1 && break; sleep 2
    kill -0 "$head_pid" 2>/dev/null || { log "head failed to start, see $LOGD/ray-node0.log"; tail -5 "$LOGD/ray-node0.log" >&2; exit 1; }; done

# ---- workers (k = hostfile order without the head)
k=0
for w in "${workers[@]}"; do
    k=$((k + 1))
    remote="
      . $ENVF; export RAY_ADDRESS=$RAY_ADDRESS NODE_RANK=$k
      ip=\$(getent hosts $w | awk '{print \$1; exit}'); ip=\${ip:-$w}
      g=\$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); g=\${g:-0}
      c=\$(awk '\$1 != \"max\" {print int(\$1 / \$2); exit}' /sys/fs/cgroup/cpu.max 2>/dev/null); c=\${c:-\$(nproc)}
      rm -f $TMPR.stop
      for i in \$(seq 30); do
        $PY -m ray.scripts.scripts start --block --address=$RAY_ADDRESS --node-ip-address=\$ip --num-gpus=\$g --num-cpus=\$c \
            --resources='{\"node_rank_$k\": 1}' --temp-dir=$TMPR --disable-usage-stats &
        p=\$!; echo \$p > $TMPR.pid; wait \$p && exit 0
        [ -f $TMPR.stop ] && { rm -f $TMPR.stop $TMPR.pid; exit 0; }
        echo \"join failed, retry \$i\" >&2; sleep 10
      done; exit 1"
    ssh "${SSH_OPTS[@]}" "$w" "bash -c $(printf %q "$remote")" > "$LOGD/ray-node$k.log" 2>&1 &
    pids+=($!); started+=("$w"); log "node $k ($w): ray worker starting (ssh pid $!)"
done

# ---- wait for every node and GPU
want_gpus=$((N * G)); t0=$(date +%s)
alive() { "$PY" - "$RAY_ADDRESS" <<'EOF' 2>/dev/null
import sys, ray
ray.init(address=sys.argv[1], logging_level="ERROR", log_to_driver=False)
ns = [n for n in ray.nodes() if n["Alive"]]
ranks = sorted(int(k.split("_")[-1]) for n in ns for k in n["Resources"] if k.startswith("node_rank_"))
print(len(ns), int(sum(n["Resources"].get("GPU", 0) for n in ns)), ",".join(map(str, ranks)))
EOF
}
while :; do
    read -r n g ranks <<< "$(alive)"
    [[ ${n:-0} -ge $N && ${g:-0} -ge $want_gpus ]] && { log "cluster ready: $n nodes, $g GPUs (ranks $ranks) in $(( $(date +%s) - t0 ))s"; break; }
    if (( $(date +%s) - t0 > ${RAY_JOIN_TIMEOUT:-600} )); then
        log "timeout: ${n:-0}/$N nodes, ${g:-0}/$want_gpus GPUs joined (ranks ${ranks:-none}); last lines of the missing nodes:"
        for i in $(seq 1 $((N - 1))); do [[ ,${ranks:-}, == *,$i,* ]] || { echo "--- node $i (${workers[$((i-1))]})" >&2; tail -5 "$LOGD/ray-node$i.log" >&2; }; done
        exit 1
    fi
    sleep 5
done

# ---- run the driver, stop it if a node leaves
"$@" &
main=$!
( while sleep "${RAY_WATCH_S:-30}"; do
      read -r n g ranks <<< "$(alive)"
      if [[ -n ${n:-} && $n -lt $N ]]; then
          log "node lost: $n/$N alive (ranks $ranks); stopping the command"
          touch "$LOGD/ray-node-lost.$$"
          kill -TERM "$main" 2>/dev/null; sleep 30; kill -KILL "$main" 2>/dev/null; exit
      fi
  done ) &
watch_pid=$!
wait "$main"; rc=$?
[[ -f $LOGD/ray-node-lost.$$ ]] && { rm -f "$LOGD/ray-node-lost.$$"; rc=75; }
exit $rc
