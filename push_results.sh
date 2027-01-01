#!/usr/bin/env bash
# Save code and results to GitHub.   bash push_results.sh = once,   bash push_results.sh loop [seconds] = repeat (default 60) until Ctrl+C
SRC="/home/tempadmin2/Desktop/CV/Advanced Topics in Computer Vision"
DST="/home/tempadmin2/Desktop/CV/Reproducible-Deepfake-impact-Benchmark"     # small copy: code and results only
export GIT_TERMINAL_PROMPT=0
once() (
  flock -n 9 || exit 0                                   # another push is already running
  # -u: never replace a newer file in the copy by an older one
  # nothing is ever deleted from the copy, so a result removed here by mistake stays saved
  rsync -au --prune-empty-dirs --max-size=95m \
    --exclude='.git' --exclude='/DeepfakeImpact_Stage/datasets/' --exclude='faces/' --exclude='faces32/' --exclude='pretrained/' \
    --exclude='*.pth' --exclude='*.pt' --exclude='*.bin' --exclude='*.safetensors' --exclude='*.mp4' --exclude='*.zip' \
    --exclude='__pycache__/' --exclude='.ipynb_checkpoints/' --exclude='*.tmp' --exclude='wandb*/' "$SRC/" "$DST/" || echo "warning: some files were not copied"
  cd "$DST" || exit 1
  git add -A; git diff --cached --quiet || git commit -q -m "Results update $(date '+%Y-%m-%d %H:%M')"
  if git push -q origin HEAD:main; then echo "$(date +%H:%M) saved on GitHub"; else echo "$(date +%H:%M) PUSH FAILED - results are saved in the local copy, next run tries again"; exit 1; fi
) 9> /tmp/push_results_$UID.lock
if [ "$1" = loop ]; then while true; do once; sleep "${2:-60}"; done; else once; fi
