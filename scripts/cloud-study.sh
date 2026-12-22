#!/bin/bash
# Run from the operator machine. CONNECT accepts a node number (0 for the
# coordinator, 1..8 for workers) followed by a single SSH command.
set -euo pipefail
connect=${CONNECT:?Set CONNECT to the cluster SSH wrapper}
if [[ -z ${TUNNEL:-} && -x "$(dirname "$connect")/tunnel" ]]; then export TUNNEL="$(dirname "$connect")/tunnel"; fi
out=${OUT:-results/full-cloud}
mkdir -p "$out" logs
bin=target/release/distrag
prefix='set -e; cd /srv/ivf'
root=artifacts/frozen
workers=0
unit=''
stop_all() {
  if ((workers>0)); then
    for ((w=1;w<=workers;w++)); do
      "$connect" "$w" "sudo systemctl stop $unit.service" >>"logs/stop-$unit" 2>&1 &
    done
    wait
    workers=0
  fi
}
trap stop_all EXIT
run_path() {
 local label=$1 layout=$2 count=$3
 # LPT1-LPT9 are reserved file names on Windows, so lpt8 is stored as lpt-8.csv.
 local target="$out/${label/#lpt/lpt-}.csv" host=0 w addr args='' pid
 local jobs=()
 [[ -s "$target" ]] && return 0
 date
 echo "Opening $label"
 if ((count==0)); then host=1
 else
   workers=$count
   unit="ivf-search-$label"
   for ((w=1;w<=count;w++)); do
     addr="10.83.0.$((10+w)):19141"
     args+=" $addr"
     "$connect" "$w" "$prefix; sudo systemd-run --quiet --collect --unit=$unit --uid=lab --working-directory=/srv/ivf --property=RuntimeMaxSec=1800 --property=StandardOutput=file:/tmp/$unit.log /srv/ivf/$bin serve $root/$layout $((w-1)) $addr; for i in {1..900}; do if grep -q '^READY ' /tmp/$unit.log 2>/dev/null; then cat /tmp/$unit.log; exit 0; fi; sudo systemctl is-active --quiet $unit || { sudo journalctl -n 10 -u $unit; exit 1; }; sleep 1; done; exit 2" >"logs/$label-$w" 2>&1 &
     jobs+=("$!")
   done
   for pid in "${jobs[@]}"; do wait "$pid"; done
 fi
 date
 echo "Timing $label"
 "$connect" "$host" "$prefix; $bin cloud-bench $root/$layout data $args" >"$target.part"
 [[ $(wc -l <"$target.part") == 7 ]]
 awk -F, 'NR>1 && ($2!=8841823 || $6!=64 || $18=="") {exit 1}' "$target.part"
 if [[ -e "$out/lpt-8.csv" ]]; then
   diff -u <(cut -d, -f2,4-7,11,13-15,18 "$out/lpt-8.csv") <(cut -d, -f2,4-7,11,13-15,18 "$target.part")
 fi
 mv "$target.part" "$target"
 if [[ $label == lpt8* && -n ${TUNNEL:-} && ! -s "$out/demo.json" ]]; then
   if bash scripts/full-demo.sh >"$out/demo.tmp" 2>logs/full-demo.log && jq -e '(.passages|length)==3 and (.scans|length)==8 and (.answer|length)>0' "$out/demo.tmp"; then mv "$out/demo.tmp" "$out/demo.json"; else echo "Check logs/full-demo.log"; fi
 fi
 stop_all
 echo "Finished $label"
}
# Reverse the order on the second eight-worker pass. Keep both runs.
run_path lpt8 lpt8 8
run_path roundrobin8 roundrobin8 8
run_path contiguous8 contiguous8 8
run_path lpt4 lpt4 4
run_path lpt2 lpt2 2
run_path lpt1 lpt1 1
run_path direct lpt1 0
run_path contiguous8b contiguous8 8
run_path roundrobin8b roundrobin8 8
run_path lpt8b lpt8 8
