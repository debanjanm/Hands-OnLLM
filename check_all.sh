#!/usr/bin/env bash
# Runs every unit in smoke mode (tiny offline model). Each unit asserts its own result.
# Exit code 77 means the unit cannot run on this machine (e.g. needs a CUDA GPU): SKIP, not FAIL.
# Usage: ./check_all.sh            all units
#        ./check_all.sh 02-hf-basics   one stage
#        ./check_all.sh --real      every unit with the real Hub model (slow, needs network)
cd "$(dirname "$0")" || exit 1
export HF_DATASETS_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
py=${PYTHON:-python3}
extra=(); stages=()
for a in "$@"; do [ "$a" = --real ] && extra+=(--real) || stages+=("${a%/}"); done
[ ${#stages[@]} -eq 0 ] && stages=([0-9][0-9]-*)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
pass=0; skip=0; fail=0
for f in $(for s in "${stages[@]}"; do ls "$s"/[0-9][0-9]_*.py; done); do
  start=$(date +%s)
  "$py" "$f" "${extra[@]}" >"$tmp/log" 2>&1; rc=$?
  secs=$(( $(date +%s) - start ))
  if [ $rc -eq 0 ]; then printf "PASS  %-48s %ss\n" "$f" "$secs"; pass=$((pass+1))
  elif [ $rc -eq 77 ]; then printf "SKIP  %-48s %s\n" "$f" "$(grep -m1 '^SKIP' "$tmp/log" | cut -c7-)"; skip=$((skip+1))
  else printf "FAIL  %-48s\n" "$f"; tail -5 "$tmp/log" | sed 's/^/        /'; fail=$((fail+1)); fi
done
echo "$pass passed, $skip skipped, $fail failed"
[ $fail -eq 0 ]
