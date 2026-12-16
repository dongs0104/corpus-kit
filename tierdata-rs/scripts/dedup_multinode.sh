#!/bin/bash
# dedup_multinode.sh: run `tierdata-rs dedup` workers on many hosts that share one run directory (shared filesystem).
#
#   dedup_multinode.sh check|start  --run RUN (--hostfile FILE | --hosts h1,h2,...) [--stage all|STAGE] [--threads N]
#                             [--cpu-frac 0.5] [--slots S] [--bin PATH] [--single-host HOST] [--dry-run]
#                             [--background [--cores-per-gpu 8]] [-- extra dedup args]
#   dedup_multinode.sh status --run RUN [--bin PATH] [--hostfile FILE | --hosts ...]
#   dedup_multinode.sh stop   --run RUN (--hostfile FILE | --hosts ...) [--dry-run]
#
# - The run must be planned first (`tierdata-rs dedup plan --run RUN --sources ...`, once, on any host).
# - Hosts: a hostfile with one host per line (MPI style `host slots=N` lines are fine, only the first field is used;
#   blank lines and # comments are skipped), or --hosts a,b,c. A host listed k times gets k worker processes.
#   This host is recognised by IP address (`getent hosts NAME` against `hostname -I`, plus localhost/127.*), never by
#   name, and is started without ssh. Other hosts are reached with `ssh -o BatchMode=yes`.
# - Every worker runs `nice -n 10 tierdata-rs dedup <stage> --run RUN --threads T` (T = --threads, or --cpu-frac of
#   the host's `nproc`, default 0.5 so that co-located GPU jobs keep half of the cores). All workers claim tasks from the
#   same claim queue under RUN/claims, so they can be started at different times and a dead worker's tasks are retaken
#   after --stale-sec (600 s).
# - --background (next to GPU jobs): workers run with `--background` (SCHED_IDLE, nice 19, idle I/O; pause while the
#   pod's CPU or memory pressure is high or its CPU quota is hit; clean stop, claims released, when available memory
#   gets low or on SIGTERM; events in the worker log). Default threads: the host's cores (cgroup cpu.max quota if lower
#   than nproc) minus --cores-per-gpu (8) per GPU (nvidia-smi -L), split over the workers of that host.
# - Single-task stages (cluster, simmerge) run on one host only: --single-host, else the host with the most RAM
#   (MemTotal), ties -> the first listed. All other workers get --skip-single and wait for them.
# - Logs: the worker's own log is RUN/logs/<kernel hostname>.log (written by tierdata-rs); stdout/stderr of each launched
#   process go to RUN/logs/<host>[-k].out, and its pid to RUN/logs/<host>[-k].pid.
# - status: tasks done / claimed / stale per stage (`tierdata-rs dedup status`), and, with hosts, which launched
#   workers are still alive.
set -euo pipefail

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 1 ]] || usage
CMD=$1; shift
RUN= HOSTFILE= HOSTS= STAGE=all THREADS= CPU_FRAC=0.5 SLOTS= BIN= SINGLE= DRY=0 BG=0 CPG=8
EXTRA=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --run) RUN=$2; shift 2 ;;
        --hostfile) HOSTFILE=$2; shift 2 ;;
        --hosts) HOSTS=$2; shift 2 ;;
        --stage) STAGE=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --cpu-frac) CPU_FRAC=$2; shift 2 ;;
        --slots) SLOTS=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --single-host) SINGLE=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --background) BG=1; shift ;;
        --cores-per-gpu) CPG=$2; shift 2 ;;
        --) shift; EXTRA=("$@"); break ;;
        -h|--help) usage ;;
        *) echo "unknown argument $1" >&2; usage ;;
    esac
done
[[ -n $RUN ]] || { echo "--run is required" >&2; exit 2; }
RUN=$(cd "$RUN" 2>/dev/null && pwd || echo "$RUN")
HERE=$(cd "$(dirname "$0")/.." && pwd)
if [[ -z $BIN ]]; then
    for b in "${TIERDATA_RS:-}" "$HERE/target/release/tierdata-rs" "$(command -v tierdata-rs || true)"; do
        [[ -n $b && -x $b ]] && { BIN=$b; break; }
    done
fi
[[ -n $BIN || $CMD == stop ]] || { echo "no tierdata-rs binary: pass --bin (it must be at the same path on every host)" >&2; exit 2; }
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)

worker_args() {
    args=(dedup "$STAGE" --run "$RUN")
    [[ $BG == 1 ]] && args+=(--background)
    [[ -n $SLOTS ]] && args+=(--slots "$SLOTS")
    if [[ $1 == follower ]]; then args+=(--skip-single); fi
    args+=("${EXTRA[@]}")
}

# A pipeline supervisor on each host owns the process lifetime and logs.
if [[ $CMD == worker ]]; then
    [[ -n $THREADS && -f $RUN/plan.json ]] || usage
    worker_args leader  # supervisor passes --skip-single in EXTRA for followers
    exec nice -n 10 "$BIN" "${args[@]}" --threads "$THREADS"
fi

# ---- host list
read_hosts() {
    if [[ -n $HOSTFILE ]]; then
        awk '{sub(/#.*/, "")} NF {print $1}' "$HOSTFILE"
    elif [[ -n $HOSTS ]]; then
        tr ',' '\n' <<< "$HOSTS" | awk 'NF {print $1}'
    fi
}
if [[ -n $HOSTFILE && ! -r $HOSTFILE ]]; then echo "unreadable hostfile" >&2; exit 2; fi
mapfile -t HOSTLIST < <(read_hosts)
for h in "${HOSTLIST[@]}"; do
    [[ $h =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.:@-]*$ ]] || { echo "invalid host: $h" >&2; exit 2; }
done
if [[ -n $SINGLE ]] && ! printf '%s\n' "${HOSTLIST[@]}" | grep -Fxq -- "$SINGLE"; then
    echo "--single-host must be in the launch list" >&2
    exit 2
fi

MY_IPS=" $(hostname -I 2>/dev/null || true) 127.0.0.1 ::1 "
is_self() {  # by IP address, never by name
    local h=$1 ip
    for ip in $(getent hosts "$h" | awk '{print $1}') $( [[ $h =~ ^[0-9.:]+$ ]] && echo "$h"); do
        [[ $MY_IPS == *" $ip "* || $ip == 127.* ]] && return 0
    done
    return 1
}
on_host() {  # on_host HOST CMD...: run a shell command there (locally if it is this host)
    local h=$1; shift
    if is_self "$h"; then bash -c "$*"; else "${SSH[@]}" "$h" "$*"; fi
}
q() { printf '%q ' "$@"; }

case $CMD in
check|start)
    [[ ${#HOSTLIST[@]} -gt 0 ]] || { echo "no hosts (--hostfile or --hosts)" >&2; exit 2; }
    [[ -f $RUN/plan.json ]] || { echo "$RUN/plan.json missing: run '$BIN dedup plan --run $RUN --sources ...' first" >&2; exit 2; }
    mkdir -p "$RUN/logs"
    # distinct hosts, their cores and memory
    mapfile -t UHOSTS < <(printf '%s\n' "${HOSTLIST[@]}" | awk '!seen[$0]++')
    if [[ $DRY == 0 ]]; then
        BIN=$(realpath "$BIN")
        digest=$(sha256sum < "$BIN")
        probe=$(mktemp -d "$RUN/.preflight.XXXXXXXX")
        trap 'rm -rf -- "$probe"' EXIT
        echo "$digest" > "$probe/expected"
        for h in "${UHOSTS[@]}"; do
            # Require read and write visibility in both directions before starting any worker.
            cmd="set -e; cd $(q "$probe"); test -x $(q "$BIN"); sha256sum < $(q "$BIN") > $(q "$h.tmp"); cmp expected $(q "$h.tmp"); mv $(q "$h.tmp") $(q "$h.ok")"
            if ! on_host "$h" "$cmd" || ! cmp -s "$probe/expected" "$probe/$h.ok"; then
                echo "preflight failed on $h: check the shared run directory and binary" >&2
                exit 1
            fi
            echo "preflight passed on $h"
        done
        rm -rf -- "$probe"
        trap - EXIT
    fi
    [[ $CMD == check ]] && exit 0
    declare -A NPROC MEMKB
    for h in "${UHOSTS[@]}"; do
        if [[ $DRY == 1 ]] && ! is_self "$h"; then
            NPROC[$h]=?; MEMKB[$h]=0
        else
            read -r n m < <(on_host "$h" "echo \$(nproc) \$(awk '/MemTotal/ {print \$2}' /proc/meminfo)")
            NPROC[$h]=$n; MEMKB[$h]=$m
        fi
        echo "host $h: self=$(is_self "$h" && echo yes || echo no) nproc=${NPROC[$h]} mem=$(( ${MEMKB[$h]} / 1048576 )) GiB"
    done
    if [[ -z $SINGLE ]]; then
        SINGLE=${UHOSTS[0]}
        for h in "${UHOSTS[@]}"; do (( ${MEMKB[$h]} > ${MEMKB[$SINGLE]} )) && SINGLE=$h; done
    fi
    echo "single-task stages (cluster, simmerge) on: $SINGLE"
    declare -A K
    single_done=0
    for h in "${HOSTLIST[@]}"; do
        K[$h]=$(( ${K[$h]:-0} + 1 ))
        cnt=$(printf '%s\n' "${HOSTLIST[@]}" | grep -cxF "$h")
        tag=$h; (( cnt > 1 )) && tag="$h-${K[$h]}"
        if [[ -n $THREADS ]]; then t=$THREADS
        elif [[ $BG == 1 ]]; then
            # cores = min(nproc, cgroup cpu.max quota); minus CPG per GPU
            t="\$(q=\$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo max); g=\$(nvidia-smi -L 2>/dev/null | grep -c ^GPU || true); awk -v n=\$(nproc) -v q=\"\$q\" -v g=\$g -v r=$CPG -v c=$cnt 'BEGIN {split(q, a, \" \"); if (a[1] != \"max\" && a[2] > 0 && a[1] / a[2] < n) n = int(a[1] / a[2]); x = int((n - g * r) / c); print (x < 1 ? 1 : x)}')"
        else t="\$(awk -v n=\$(nproc) -v f=$CPU_FRAC -v c=$cnt 'BEGIN {x = int(n * f / c); print (x < 1 ? 1 : x)}')"; fi
        if [[ $h == "$SINGLE" && $single_done == 0 ]]; then
            worker_args leader
            single_done=1
        else
            worker_args follower
        fi
        nv=10; [[ $BG == 1 ]] && nv=19
        # braces: only the worker goes to the background (a backgrounded `cd && ...` list would keep ssh's output open).
        # A worker with the same tag that is still alive is left alone (its pid file is not overwritten).
        pidf=$(q "$RUN/logs/$tag.pid")
        cmd="p=\$(cat $pidf 2>/dev/null); if [ -n \"\$p\" ] && case \"\$(cat /proc/\$p/comm 2>/dev/null)\" in tierdata-rs*) true;; *) false;; esac; then echo \"$tag: worker pid \$p still running, not started\"; else cd $(q "$RUN") && { nohup setsid nice -n $nv $(q "$BIN") $(q "${args[@]}") --threads $t > $(q "$RUN/logs/$tag.out") 2>&1 < /dev/null & echo \$! > $(q "$RUN/logs/$tag.pid"); echo started $tag pid \$!; }; fi"
        if [[ $DRY == 1 ]]; then
            echo "[dry-run] $(is_self "$h" && echo local || echo "ssh $h"): $cmd"
        else
            on_host "$h" "$cmd"
        fi
    done
    ;;
status)
    "$BIN" dedup status --run "$RUN"
    if [[ ${#HOSTLIST[@]} -gt 0 ]]; then
        declare -A K
        for h in "${HOSTLIST[@]}"; do
            K[$h]=$(( ${K[$h]:-0} + 1 ))
            cnt=$(printf '%s\n' "${HOSTLIST[@]}" | grep -cxF "$h"); tag=$h; (( cnt > 1 )) && tag="$h-${K[$h]}"
            pidf=$RUN/logs/$tag.pid
            [[ -f $pidf ]] || { echo "worker $tag: not started"; continue; }
            pid=$(cat "$pidf")
            [[ $pid =~ ^[1-9][0-9]*$ ]] || { echo "invalid worker PID" >&2; exit 2; }
            st=$(on_host "$h" "kill -0 $pid 2>/dev/null && echo running || echo exited" 2>/dev/null || echo unreachable)
            echo "worker $tag: pid $pid $st; last: $(tail -n 1 "$RUN/logs/$tag.out" 2>/dev/null | cut -c1-150)"
        done
    fi
    ;;
stop)
    declare -A K
    for h in "${HOSTLIST[@]}"; do
        K[$h]=$(( ${K[$h]:-0} + 1 ))
        cnt=$(printf '%s\n' "${HOSTLIST[@]}" | grep -cxF "$h"); tag=$h; (( cnt > 1 )) && tag="$h-${K[$h]}"
        pidf=$RUN/logs/$tag.pid
        [[ -f $pidf ]] || continue
        pid=$(cat "$pidf")
        [[ $pid =~ ^[1-9][0-9]*$ ]] || { echo "invalid worker PID" >&2; exit 2; }
        # only the process this script started, and only if it is still tierdata-rs
        cmd="case \"\$(cat /proc/$pid/comm 2>/dev/null)\" in tierdata-rs*) kill $pid && echo stopped $tag pid $pid ;; *) echo $tag pid $pid not running ;; esac"
        if [[ $DRY == 1 ]]; then echo "[dry-run] $h: $cmd"; else on_host "$h" "$cmd"; fi
    done
    ;;
*) usage ;;
esac
