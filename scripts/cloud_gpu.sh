#!/usr/bin/env bash
# Run sweeps on a rented GPU machine (docs/OPERATIONS.md, "Rented GPUs"). No GitHub access is needed there.
#
# On the Mac, from the repository root: pack the committed code and eight finished lab runs
#   bash scripts/cloud_gpu.sh pack                      -> outputs_export/rfl_cloud.tgz
# On the rented machine, in /workspace, after uploading that file:
#   tar xzf rfl_cloud.tgz
#   nohup bash RFL_Lab/scripts/cloud_gpu.sh run configs/sweeps/gpu_c19_private_head.yaml > cloud.log 2>&1 &
#   tail -f cloud.log
# "run" installs the lab's PyTorch, fetches CIFAR-100, repeats the eight lab runs (scripts/compare_lab_runs.py), tries
# one round of a sample of the sweep, runs the sweeps and packs the results in /workspace. Repeat the same command after an interruption: finished runs are
# skipped. Two machines with the same number of GPUs share a sweep with PART=1/2 and PART=2/2 before "bash".
set -euo pipefail
cd "$(dirname "$0")/.."

LAB_RUNS="gg15_a05__backdoor3__flame_s7 gg15_a05__stealth3__bulyan_s42 gg15_a05__clean__plus_w_s123
          gg20_a02__stealth4__guard_g6h20_s7 gg20_a02__backdoor4__flame_s123 gg20_a02__alie4__l0_s42
          gg30_a05__sign6__r3wc_g6h20_s7 gg30_a05__backdoor6__guard_g6h20_s42"

if [ "${1:-}" = pack ]; then
  tmp=$(mktemp -d)
  mkdir -p "$tmp/RFL_Lab/.git" outputs_export
  # shellcheck disable=SC2046,SC2086
  git archive HEAD src scripts configs tests pyproject.toml requirements.txt $(printf 'outputs/%s ' $LAB_RUNS) |
    tar x -C "$tmp/RFL_Lab"
  mv "$tmp/RFL_Lab/outputs" "$tmp/RFL_Lab/outputs_lab"
  git rev-parse HEAD > "$tmp/RFL_Lab/.git/HEAD"          # recorded with the results (scripts/gpu_sweep.py)
  tar czf outputs_export/rfl_cloud.tgz -C "$tmp" RFL_Lab
  rm -rf "$tmp"
  echo "outputs_export/rfl_cloud.tgz: commit $(git log -1 --format='%h %s')"
  exit
fi
[ "${1:-}" = run ] && [ $# -ge 2 ] || { sed -n '2,14p' "$0"; exit 1; }
shift
part=${PART:-1/1}

echo "== 1. Environment: PyTorch 2.7.1 + CUDA 12.8 on Python 3.11, as on the lab server"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -f .venv/ready ]; then
  rm -rf .venv && uv venv -q --python 3.11 .venv
  uv pip install -q --python .venv/bin/python torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q --python .venv/bin/python -r requirements.txt
  mkdir -p outputs_env && uv pip freeze --python .venv/bin/python > outputs_env/cloud_packages.txt
  touch .venv/ready
fi
. .venv/bin/activate
gpus=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export SLURM_CPUS_PER_TASK=$((4 * gpus))                 # 4 threads per run; the host's CPU count is not ours

echo "== 2. CIFAR-100"
mkdir -p data
if [ ! -d data/cifar-100-python ]; then
  file=data/cifar-100-python.tar.gz
  good() { echo "eb9058c3a382ffc7106e4002c42a8d85  $file" | md5sum -c --status 2> /dev/null; }
  for _ in $(seq 20); do                                  # resumes after each cut, as on the lab server
    good && break
    curl -L -C - --connect-timeout 30 -o "$file" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz || sleep 5
  done
  good || { echo "download failed: upload cifar-100-python.tar.gz into $PWD/data and repeat the command"; exit 1; }
  tar xzf "$file" -C data
fi

echo "== 3. Do these GPUs reproduce the lab's? (about 5 minutes)"
[ -f outputs_env/lab_match.json ] || python scripts/compare_lab_runs.py

echo "== 4. Trial: one round of about 50 runs spread over the sweeps, so that a crash costs minutes and not hours"
if [ ! -f outputs_smoke/ok ]; then
  python scripts/gpu_sweep.py "$@" --part 1/6 --set data.root=data run.rounds=1 run.eval_every=1 \
    run.output_dir=outputs_smoke || { tail -n 25 logs/gpu_sweep_*.log; exit 1; }
  touch outputs_smoke/ok
fi

echo "== 5. Sweeps: $* (part $part); progress: ls $PWD/outputs/*/metrics.json | wc -l"
code=0
python scripts/gpu_sweep.py "$@" --part "$part" --set data.root=data || code=$?

results="$(dirname "$PWD")/rfl_results_part${part/\//of}.tgz"
tar czf "$results" outputs outputs_env logs
echo "== 6. $(ls outputs/*/metrics.json | wc -l) runs finished, sweep exit code $code. Download $results, then delete the machine."
