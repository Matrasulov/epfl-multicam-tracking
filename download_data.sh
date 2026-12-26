#!/usr/bin/env bash
# Download EPFL "Laboratory" sequences into data/.
#   ./download_data.sh        4-person sequence
#   ./download_data.sh 6p     6-person sequence, with EPFL's ground truth
# (c) CVLab - EPFL, available for research purposes.
# The server can be slow; re-running resumes partial files.
set -euo pipefail
SEQ="${1:-4p}"
case "$SEQ" in 4p|6p) ;; *) echo "usage: $0 [4p|6p]" >&2; exit 2 ;; esac
cd "$(dirname "$0")"
mkdir -p data
cd data
VIDEOS="https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www"
FILES="https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08"

fetch() {  # url, destination
  if [ -s "$2" ]; then echo "$2 already present"; return; fi
  local try
  for try in 1 2 3 4 5; do     # the server sometimes drops connections
    if curl -fL -sS -C - -o "$2.part" "$1"; then break; fi
    if [ "$try" = 5 ]; then return 1; fi
    sleep 2
  done
  mv "$2.part" "$2"
  echo "$2 downloaded"
}

pids=()
for i in 0 1 2 3; do fetch "$VIDEOS/$SEQ-c$i.avi" "$SEQ-c$i.avi" & pids+=("$!"); done
fetch "$FILES/calibration-$SEQ.txt" "calibration_$SEQ.txt" & pids+=("$!")
if [ "$SEQ" = 6p ]; then
  fetch "$FILES/gt_lab_6p.txt" "gt_6p.txt" & pids+=("$!")
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
[ "$status" -eq 0 ] || echo "One or more downloads failed; run again." >&2
exit "$status"
