#!/bin/zsh
# Usage: next_packs.sh <run_code>   e.g. next_packs.sh n1
# Waits up to 150 s for open packs of that run; prints their folders, or DONE when the run has finished.
root=${CLAUDE_PACK_ROOT:-/private/tmp/claude-501/s/071748676948/scratchpad/claude_packs}/$1
for i in {1..50}; do
  [[ -f $root/RUN_DONE ]] && { echo DONE; exit 0; }
  open=()
  for d in $root/q*(N/); do
    [[ -f $d/PENDING && ! -f $d/answer.json ]] && open+=$d
  done
  if (( ${#open} )); then printf '%s\n' $open; exit 0; fi
  sleep 3
done
echo "NONE YET (run again)"
