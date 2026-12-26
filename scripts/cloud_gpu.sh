#!/usr/bin/env bash
# Run sweeps on a rented GPU machine (docs/OPERATIONS.md, "Rented GPUs"). No GitHub access is needed there.
#
# On the Mac, from the repository root: pack the committed code and the lab runs that serve as the baseline
#   bash scripts/cloud_gpu.sh pack                      -> outputs_export/rfl_cloud.tgz
# On the rented machine, in /workspace, after uploading that file:
#   tar xzf rfl_cloud.tgz
#   S=configs/sweeps
#   nohup bash RFL_Lab/scripts/cloud_gpu.sh run $S/gpu_c19b_twins.yaml $S/gpu_c19_private_head.yaml > cloud.log 2>&1 &
#   tail -f cloud.log
# "run" installs the lab's PyTorch, fetches CIFAR-100, repeats eight lab runs, tries one round of a sample of the sweep,
# repeats the other lab runs unless the eight came out identical (scripts/compare_lab_runs.py: is this card's error
# considerable?), runs the sweeps and packs the results in /workspace. Any NVIDIA card will do; everything lands in
# outputs_cards/<card>/. Repeat the same command after an interruption: finished runs are skipped. Two machines with
# the same number of the same card share a sweep with PART=1/2 and PART=2/2 before "bash". PROCS=4 before "bash" puts
# four runs on each card: use it where nvidia-smi shows the cards mostly idle, because one CPU core cannot feed them.
# BASELINE=0 before "bash" leaves out the other lab runs. On Google Colab: scripts/colab_gpu.ipynb.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = pack ]; then
  tmp=$(mktemp -d)
  mkdir -p "$tmp/RFL_Lab/.git" outputs_export
  # finished lab runs of gpu_c19's six models with the private head: no attack, backdoor, stealth backdoor
  conditions='gg15_a05__(clean|backdoor3|stealth3)|gg20_a02__(clean|backdoor4|stealth4)|gg30_a05__(clean|backdoor6|stealth6)'
  models='l0|bulyan|flame|plus_w|r3wc_g6h20|guard_g6h20'
  git ls-files outputs | grep -E "^outputs/($conditions)__($models)_s(42|123|7)/" > "$tmp/lab"
  # shellcheck disable=SC2046
  git archive HEAD src scripts configs tests pyproject.toml requirements.txt $(cat "$tmp/lab") |
    tar x -C "$tmp/RFL_Lab"
  mv "$tmp/RFL_Lab/outputs" "$tmp/RFL_Lab/outputs_lab"
  git rev-parse HEAD > "$tmp/RFL_Lab/.git/HEAD"          # recorded with the results (scripts/gpu_sweep.py)
  tar czf outputs_export/rfl_cloud.tgz -C "$tmp" RFL_Lab
  rm -rf "$tmp"
  echo "outputs_export/rfl_cloud.tgz: $(tar tzf outputs_export/rfl_cloud.tgz | grep -c metrics.json) lab runs, commit" \
    "$(git log -1 --format='%h %s')"
  exit
fi
[ "${1:-}" = run ] && [ $# -ge 2 ] || { sed -n '2,17p' "$0"; exit 1; }
shift
part=${PART:-1/1}
procs=${PROCS:-1}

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
card=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/NVIDIA //; s/GeForce //' | tr 'A-Z ' 'a-z_')
out=outputs_cards/$card
export SLURM_CPUS_PER_TASK=$((4 * gpus * procs))         # 4 threads per run; the host's CPU count is not ours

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
  tar xzf "$file" -C data --no-same-owner                 # a network disk refuses to change owners
fi

each=$(for _ in $(seq "$procs"); do seq -s, 0 $((gpus - 1)); done | paste -sd,)     # every card, procs times
export PYTHONUNBUFFERED=1

echo "== 3. Eight lab runs again on $card (about 5 minutes on 8 cards)"
CUDA_VISIBLE_DEVICES=$each python scripts/compare_lab_runs.py "$out" --quick | tee outputs_env/quick_check.txt

echo "== 4. Trial: one round of about 50 runs spread over the sweeps, so that a crash costs minutes and not hours"
if [ ! -f outputs_smoke/ok ]; then
  python scripts/gpu_sweep.py "$@" --procs "$procs" --part 1/12 --set data.root=data run.rounds=1 run.eval_every=1 \
    run.output_dir=outputs_smoke || { tail -n 25 logs/gpu_sweep_*.log; exit 1; }
  touch outputs_smoke/ok
fi

if grep -qx "all identical" outputs_env/quick_check.txt; then
  echo "== 5. Skipped: this card reproduces the lab exactly, so the lab's own runs are the baseline"
elif [ "${part%/*}" = 1 ] && [ "${BASELINE:-1}" = 1 ]; then
  echo "== 5. Baseline: the other lab runs again on $card"
  CUDA_VISIBLE_DEVICES=$each python scripts/compare_lab_runs.py "$out"
fi

echo "== 6. Sweeps: $* (part $part); progress: ls $PWD/$out/*/metrics.json | wc -l"
code=0
python scripts/gpu_sweep.py "$@" --procs "$procs" --part "$part" --set data.root=data run.output_dir="$out" || code=$?

results="$(dirname "$PWD")/rfl_results_part${part/\//of}.tgz"
tar czhf "$results" outputs_cards outputs_env logs             # h: outputs_cards may be a link (Colab)
echo "== 7. $(ls "$out"/*/metrics.json | wc -l) runs finished, sweep exit code $code. Download $results, then delete the machine."
