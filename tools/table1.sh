#!/usr/bin/env bash
set -euo pipefail
for task in ns rd acoustic; do
  for seed in 42 43 44; do
    for model in unet pair; do
      out="runs/$task/$model/$seed"
      if [[ -f "$out/test.json" ]]; then continue; fi
      args=("$task" --model "$model" --seed "$seed" --workers 4)
      if [[ -f "$out/last.pt" ]]; then args+=(--resume); fi
      if [[ "$task" == acoustic ]]; then
        torchrun --standalone --nproc-per-node=2 -m pair.run "${args[@]}"
      else
        python -m pair.run "${args[@]}"
      fi
    done
  done
done
python tools/report.py --runs runs
