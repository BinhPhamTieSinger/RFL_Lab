# Operations guide

How to set up a machine, run experiments, move results between the Mac, the Acer and the lab GPU server, and publish. Commands are meant to be pasted as they are. Paths assume the repository is at `~/Documents/AI_researching/Robust_Federated_Learning/RFL_Lab` on the Mac and `~/Documents/RFL_Lab` on the Acer.

## 1. The machines

| | Mac | Acer | Lab GPU server |
|---|---|---|---|
| Hardware | MacBook Pro, Apple M5, 32 GB | Acer Swift, Core Ultra 5 226V, Intel Arc 130V, 16 GB | 4 x NVIDIA RTX PRO 4500 (32 GB each), Slurm |
| PyTorch device | `mps` | `xpu` | `cuda` |
| Speed | about 25 s per round | about 25 s per round | measured by the pilot |
| Role | analysis, hypotheses and sweep design (no sweeps since 2026-11-19); the only writer of `main` | runner; pushes results to branch `acer` | main runner; pushes results to branch `pc` |
| Reach | local | `ssh tiesinger@100.117.221.19` (Tailscale) | your SSH session only; code and results through GitHub |

**Rule:** a comparison is only valid within one machine. The same seed gives slightly different numbers on Apple, Intel and NVIDIA GPUs, so every sweep file states which machine it belongs to (the machine whose earlier runs it is compared against). Each run records its device in `metrics.json`.

## 2. One-time setup

### Mac
```bash
cd ~/Documents/AI_researching/Robust_Federated_Learning
git clone https://github.com/BinhPhamTieSinger/RFL_Lab.git   # already done
cd RFL_Lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/check.sh                                          # all gates must pass
```
CIFAR-100 is read from `../Paper_Reproduction/data` (sibling of `RFL_Lab`).

### Acer
```bash
sudo apt install -y git rsync tmux python3-venv
mkdir -p ~/Documents && cd ~/Documents
git clone https://github.com/BinhPhamTieSinger/RFL_Lab.git
python3 -m venv ~/venvs/rfl && source ~/venvs/rfl/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
cd RFL_Lab && pip install -e ".[dev]"
python -c "import torch; print(torch.xpu.is_available())"     # must print True
```
Copy the data from the Mac (178 MB, once):
```bash
# on the Mac
scp -r ~/Documents/AI_researching/Robust_Federated_Learning/Paper_Reproduction/data \
    tiesinger@100.117.221.19:~/Documents/Paper_Reproduction/
```
Benchmark: `time python scripts/run.py configs/cifar100_fedhep_defended.yaml --set run.rounds=2 run.eval_every=2 name=bench run.output_dir=outputs_bench` should take about one minute.

Make `(rfl)` activate automatically on the Acer: `echo 'source ~/venvs/rfl/bin/activate' >> ~/.bashrc`.

### Lab GPU server (4 x NVIDIA RTX PRO 4500)
Slurm schedules the GPUs; code runs inside the lab's PyTorch container (Apptainer) with a small virtual environment on top (`qsetup`, `qshell`, `qbatch`; the lab's guide explains them). Only you can reach the server; code arrives and results leave through GitHub (`git pull`, `git push`).

**One-time setup.** In your SSH session (replace `<project>` with the project directory you were given):
```bash
cd /scratch/projects/<project>
ls -A                                   # should be empty, or hold only what qsetup made
# empty directory:
git clone https://github.com/BinhPhamTieSinger/RFL_Lab.git .
# not empty (qsetup already ran): the repository's files win, qsetup's folders stay
#   git init -b main && git remote add origin https://github.com/BinhPhamTieSinger/RFL_Lab.git
#   git fetch origin && git checkout -f -B main origin/main
git config user.name "BinhPhamTieSinger" && git config user.email "<the address you use on GitHub>"
PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 qsetup   # wait for "Python environment prepared."; the long timeout survives slow package downloads
git status --short                      # if qsetup replaced requirements.txt: git checkout requirements.txt && qsetup
```
`requirements.txt` lists only small packages: PyTorch comes from the container and must not be installed with pip.

**CIFAR-100.** On the server prompt (not inside a job; compute nodes may have no internet):
```bash
mkdir -p data && cd data
until curl -L -C - --retry 10 --retry-delay 5 --connect-timeout 30 -o cifar-100-python.tar.gz \
      https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz; do sleep 5; done   # resumes after each cut
md5sum cifar-100-python.tar.gz          # eb9058c3a382ffc7106e4002c42a8d85
tar xzf cifar-100-python.tar.gz && ls cifar-100-python && cd ..   # meta  test  train
```
If the download never completes, copy the archive from a computer that reaches the server: `scp cifar-100-python.tar.gz <user>@<server>:/scratch/projects/<project>/data/`, then run the `md5sum` and `tar` lines.

Every command below passes `--set data.root=data`.

**Check the environment** (about 5 minutes):
```bash
qshell --gpus 1 --cpus 4 --mem 16G --time 00:30:00
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
python -m pytest -q tests/test_benchmark_harness.py      # must pass
exit
```

**Pilot: how many runs fit on one GPU** (three 1-GPU jobs at once, about 15 minutes):
```bash
for p in 1 2 4; do
  qbatch --gpus 1 --cpus 8 --mem 32G --time 01:00:00 scripts/gpu_sweep.py configs/sweeps/gpu_pilot.yaml \
      --procs $p --set data.root=data run.output_dir=outputs_pilot/p$p
done
squeue -u "$USER"                       # PD = waiting, R = running
tail -n 3 logs/qbatch-*.out             # each job ends with "finished in X min"
```
Then push the pilot (below). Choose `--procs` from it: the most runs per hour while peak GPU memory stays under about 28 GB of the 32 GB.

**The large grid.** The pilot showed that one run already fills a GPU (`--procs 1`; about 4.5 min per 30-round run, about 50 runs per hour on four GPUs). One job, in this order: the large grid first (1,872 runs, about 40 hours, longer if the 50-client runs are slower), then the mechanism studies:
```bash
qbatch --gpus 4 --cpus 16 --mem 96G --time 3-00:00:00 scripts/gpu_sweep.py \
    configs/sweeps/gpu_grid_n15.yaml configs/sweeps/gpu_grid_n30.yaml configs/sweeps/gpu_grid_n50.yaml \
    configs/sweeps/gpu_c4_d2.yaml configs/sweeps/gpu_c2_alie.yaml configs/sweeps/gpu_c5_recovery.yaml \
    configs/sweeps/gpu_c6_durability.yaml --procs 1 --set data.root=data
```
If the lab refuses the time limit, use the longest it allows and resubmit the same command when the job ends: finished runs are skipped. Progress: `ls outputs | grep -c '^gg'` (of 1,872). The grid files are written by `scripts/make_gpu_grid.py` (client counts, attacker counts, ALIE z per n and m); edit that script, not the YAML.

**The benchmark** (report 6.1): 54 models × 8 conditions × 9 settings × 3 seeds = 11,502 runs (11,070 before the two models of 2026-11-26), of which about 600 already exist in the large grid and are skipped. At about 50 runs per hour on four GPUs that is about 9 days, so it is split into one sweep file per setting, in priority order: `bench_0` FedAvg and Multi-Krum in every setting (270 runs), `bench_1` D1 and `bench_2` D2 (1,200 runs each, about a day each), then the grid's settings, then the follow-up and paper settings. After the job above has ended:
```bash
bash scripts/runner_sync.sh pc --update
qbatch --gpus 4 --cpus 16 --mem 96G --time 3-00:00:00 scripts/gpu_sweep.py \
    configs/sweeps/bench_0_fedavg_family.yaml configs/sweeps/bench_1_gg15_a05.yaml configs/sweeps/bench_2_gg20_a02.yaml \
    configs/sweeps/bench_3_gg30_a05.yaml configs/sweeps/bench_4_gg15_a01.yaml configs/sweeps/bench_5_gg30_a01.yaml \
    configs/sweeps/bench_6_gg50_a01.yaml configs/sweeps/bench_7_gg50_a05.yaml configs/sweeps/bench_8_gg20_a05.yaml \
    configs/sweeps/bench_9_gg15_a005.yaml --procs 1 --set data.root=data
```
**From 2026-12-26 (evening): one block, after the Acer has decided the final model.** The server is used on site, so everything that settles a design question runs on the Acer first (`acer_c34`: 100 rounds, `acer_c35`: weak backdoor, `acer_c36`: starting round), and the server then gets one block that needs no reading in between. **Since 2026-12-27 the block is ready to start:** the 100-round question is answered (log of that day), the leading model is `h9_np`, and `gpu_c30a` and `gpu_c30b` have been rewritten for it. `gpu_c30c_start_round` and `acer_c36` are dropped. Times are estimates for all four GPUs from the 1,400 client-runs an hour measured in November.

| Order | Sweep | Runs | Hours | Why |
|---|---|---|---|---|
| 1 | `gpu_c30a_head_tests_round3` | 297 | 6 | the leading model in all nine settings, eleven conditions |
| 2 | `gpu_c28a_fltrust_rest` | 72 | 1 | FLTrust, the strongest rival in accuracy, against backdoors, sign flip and ALIE |
| 3 | `gpu_c30b_head_tests_round3_new_seeds` | 243 | 5 | the leading model on seeds 1 / 2 / 3, which had no part in choosing its limits |
| 4 | `gpu_c27c_rivals_new_seeds`, `gpu_c28b_classic_rest` | 162, 216 | 6 | the other rivals |

990 runs, about 18 hours. A block that reaches its time limit continues where it stopped when the same command is given again. After `git push` on the Mac and `bash scripts/runner_sync.sh pc --update` on the server:
```bash
qbatch --gpus 4 --cpus 16 --mem 96G --time 24:00:00 scripts/gpu_sweep.py configs/sweeps/gpu_c30a_head_tests_round3.yaml \
  configs/sweeps/gpu_c28a_fltrust_rest.yaml configs/sweeps/gpu_c30b_head_tests_round3_new_seeds.yaml \
  configs/sweeps/gpu_c27c_rivals_new_seeds.yaml configs/sweeps/gpu_c28b_classic_rest.yaml --procs 1 --set data.root=data
```

**From 2026-12-17:** put `configs/sweeps/gpu_c15_shadow.yaml` first, before the order below (72 runs, about 1.5 hours on four GPUs; P102–P105; needs `--update`).

**From 2026-12-21 (evening):** after `bash scripts/runner_sync.sh pc --update`, put `configs/sweeps/gpu_c16_tiered.yaml configs/sweeps/gpu_c15_shadow.yaml configs/sweeps/gpu_c17_data_per_client.yaml` first, in that order, then the order below. `gpu_c16` is 430 new runs (the tiered screen, P116-P121); `gpu_c17` 54 runs at about five times the cost of a 50-client run (P122).

**From 2026-12-24 (evening):** after `bash scripts/runner_sync.sh pc --update`, put `configs/sweeps/gpu_c19_private_head.yaml` first (from 2026-12-25; 315 runs, about 6 hours; the defenses without the clients' private heads, P158–P163), then `configs/sweeps/gpu_c18_shared_target.yaml` (882 runs, about 18 hours at 50 runs per hour, more for the 50-client settings; the shared-target test, P141–P146, and private-view prediction, P152–P157), then `gpu_c15`, `gpu_c17` as above. **From 2026-12-25 (midday):** `gpu_c16_tiered` goes to the very end, after the benchmark (the tiered screen lost on the Acer), and needs the code fix of that date (`--update`).

**Status on 2026-12-21:** `gpu_c9`–`gpu_c14` are complete (`gpu_c11` included). `gpu_c15_shadow` has still not run: run `bash scripts/runner_sync.sh pc --update` first, then put it first. Left after it: `gpu_c8_gates` (12 runs), the benchmark (D1 266, 15 clients α 0.1 532, 30 clients α 0.1 532, 50 clients α 0.1 556, 50 clients α 0.5 364, 20 clients α 0.5 759, α 0.05 1,248: 4,257 runs, about 4 days at 50 runs per hour, more for the 50-client settings) and `gpu_c7_stealth` (168).

**Google Colab (2026-12-26).** `scripts/colab_gpu.ipynb` runs the same script on Colab. Its G4 is an RTX PRO 6000 Blackwell (96 GB, 48 CPU cores), the same generation as the lab's RTX PRO 4500. Steps: pack on the Mac (`bash scripts/cloud_gpu.sh pack`), upload `outputs_export/rfl_cloud.tgz` to a Drive folder `rfl`, open the notebook in Colab, choose GPU G4, run the cells in order. Finished runs go straight to `rfl/outputs_cards` in Drive, so after a disconnect the same cells carry on. Google AI Pro gives 200 compute units a month; users measured 9 to 11 units an hour for the G4 and 1.5 to 1.9 for an L4 (Google publishes no table; read the rate under Runtime, View resources). The plan has no background execution: keep the tab open. The notebook first repeats eight lab runs. If they are not identical, run `gpu_c27a_head_tests` on Colab too, so that `h4_np` and its rivals are compared on one card. Four runs at once on the G4: a run with 50 clients peaks at 15 GB of GPU memory. Do not take the A100: 40 GB, 12 CPU cores; there the eight check runs (8 at once) had not finished after 47 minutes on 2026-12-26 (24 minutes one after another on the lab card). Not run on the G4 yet.

**On rented cards on 2026-12-27 (about $10): 100 rounds.** Four RTX PRO 4500 in two machines, 4 runs per card at once, about 11 runs of 100 rounds or 26 of 30 rounds per card and hour. The sweeps `gpu_c31`, `c31c`, `c32`, `c33`, `c34_general`, `c35`, `c36` and parts of `c37` to `c42` (which runs finished: log of 2026-12-27); `c31b` was dropped. `scripts/record_undo.py` runs a sweep unchanged and also stores four cosines per round and client, which the design of a test against late attackers needs.
```bash
python scripts/record_undo.py configs/sweeps/gpu_c35_own_jump.yaml 0 12 /workspace/raw       # worker 0 of 12
```
The two numbers are this worker's share and the number of workers (start one process per share).

**Rented GPUs (2026-12-25), when the lab server is occupied.** `scripts/cloud_gpu.sh` runs sweeps on a rented machine with the lab's software (PyTorch 2.7.1 + CUDA 12.8, Python 3.11) and without GitHub access there. It needs a machine with a terminal (a GPU "pod" or virtual machine, not a serverless endpoint) and works on any NVIDIA card PyTorch 2.7.1 supports, such as the lab's RTX PRO 4500 Blackwell or an RTX 5090 or 4090. All cards of one machine must be the same model.
```bash
bash scripts/cloud_gpu.sh pack          # on the Mac: committed code and 152 finished lab runs -> outputs_export/rfl_cloud.tgz
# on the rented machine, in /workspace, after uploading the file:
tar xzf rfl_cloud.tgz
S=configs/sweeps
nohup bash RFL_Lab/scripts/cloud_gpu.sh run $S/gpu_c19a_private_head_backdoors.yaml $S/gpu_c20a_repaired_guard.yaml \
    $S/gpu_c20b_repaired_hard.yaml $S/gpu_c19_private_head.yaml > cloud.log 2>&1 &
# on a card that does not reproduce the lab, put $S/gpu_c19b_twins.yaml first (the lab runs those ten itself)
tail -f cloud.log                       # Ctrl-C stops the display, not the work
```
What it does, in order:

| Step | Runs | What for | GPU-hours at the lab card's speed (with 25% margin) |
|---|---|---|---|
| 3. Quick check | 8 old lab runs | does the setup work, how fast is the card, are the results bit-identical | 0.5 |
| 4. Trial | one round of about 50 new runs | a crash shows after minutes, not hours | under 0.5 |
| 5. Baseline | the other 144 old lab runs | how large this card's error is (P165–P167), and the comparison models for the new runs on the same card. Skipped if the eight are identical | 8.6 |
| 6. Sweeps | 315 runs of `gpu_c19` and 153 of `gpu_c20a` and `gpu_c20b` | the private-head question (P158–P163) and the repair (P168–P172) | 18.1 + 9.8 |

The old runs are the six benchmark models of `gpu_c19` with the private head (`l0`, `bulyan`, `flame`, `plus_w`, `r3wc_g6h20`, `guard_g6h20`), no attack, backdoor and stealth backdoor, D1, D2 and 30 clients. `scripts/compare_lab_runs.py` prints the comparison with the lab's results and one line `Error of this card: not considerable` or `considerable`, by the rule fixed in `docs/PREDICTIONS.md`. Everything is written to `outputs_cards/<card>/`, never to `outputs/`, so a run never replaces the lab's run of the same name; `card_check.json` there holds the comparison. At the end the script writes `/workspace/rfl_results_part1of1.tgz`; unpack it in the Mac's repository root. Repeating the command after an interruption skips finished runs. Two machines with the same number of the same card share the sweeps with `PART=1/2` and `PART=2/2` in front of `bash`; the first also makes the baseline.

**Budget (RunPod, prices of 2026-12-25).** All steps need about 29 GPU-hours at the lab card's speed if the card reproduces the lab, and about 38 if it does not (the baseline is added), plus the setup, during which every card is billed (allow 15 minutes). `gpu_c19` without sign flip and ALIE and `gpu_c20` run first (342 runs), so if the money ends early only sign flip and ALIE (126 runs, about 7 GPU-hours, P163) stay open. $25, keeping $2 in reserve:

| Card | Price per GPU-hour | GPU-hours for $23 | Speed against the lab card (RunPod's image benchmarks, not our runs) | In stock on 2026-12-25, 22:00 |
|---|---|---|---|---|
| RTX PRO 4500 | $0.72 | 32 | 1 | 3 to 4 per machine |
| A40 | $0.59 | 39 | 0.7 to 0.85 | 8 per machine |
| RTX PRO 4000 | $0.57 | 40 | 0.67 to 0.85 | 5 per machine |
| RTX 4090 | $0.89 | 26 | not measured there | 3 to 4 per machine |

**What the first pod taught (RunPod, 3 x RTX PRO 4500, 2026-12-25).** With one run per card the cards were 75% idle, because one core of that machine's processor (AMD EPYC 7663) could not feed them, and a run took over 230 seconds instead of 136 to 159. With four runs per card (`PROCS=4` in front of `bash`) they were 100% busy and the pod did the work of about 4.5 lab cards. Look at `nvidia-smi` in the first minute and choose `PROCS` accordingly; the number of runs per card does not change any result. RunPod keeps uv's download cache on the slow network disk: `export UV_CACHE_DIR=/root/uvcache` first (PyTorch then installed in 40 seconds). `gpu_c21_*` are `gpu_c19a`, `gpu_c20a` and `gpu_c20b` with seeds 1 and 2 (228 runs), added to fill the paid hours.

Fewer cards cost the same and take longer: time limit = 23 / (cards × price). Set that limit when the pod starts (Edit Pod, Lifecycle, "Stop automatically"), because a pod is billed until it is stopped, also after the runs have finished. A stopped pod keeps `/workspace`; a pod without a network volume is deleted with its files when the balance reaches $0, so download the results first and leave Auto-Pay off if the credit is the cap. If the pod stops before step 7, start it again and pack what exists: `cd /workspace/RFL_Lab && tar czf ../rfl_results_partial.tgz outputs_cards outputs_env logs`.

New runs are compared with the runs of the same card, whatever the verdict; the verdict only decides whether lab and card numbers may stand in one table. Name the card beside every number.

Resubmit the same command each time the 3-day limit ends; finished runs are skipped. **From 2026-11-28** (replaces the 2026-11-26 order below) put, first and in this order: `configs/sweeps/gpu_c8_gates.yaml configs/sweeps/gpu_c12_fixed_f.yaml configs/sweeps/gpu_c13_fixes.yaml configs/sweeps/gpu_c13b_schedules.yaml configs/sweeps/gpu_c14_mixed.yaml configs/sweeps/gpu_c10_assumed_f.yaml configs/sweeps/gpu_c9_attack_strength.yaml configs/sweeps/gpu_c11_attack_suite.yaml`, then the benchmark files. `gpu_c12` now has 72 runs (the f floor added); `gpu_c13` (180 runs) and `gpu_c13b` (144) test the fixes of report 8.2 (P70–P72); `gpu_c14` (144) the mixed attacks (P73–P74). On 2026-12-03 `guard_w5g6h20`, on 2026-12-04 `guard_sw5g6h20` and on 2026-12-07 `guard_w5g6h20_b15` were added to `gpu_c13` (now 360 runs) and `gpu_c13b` (216): a job started before that runs them only after its next resubmission with updated code. These need the code of 2026-11-28 (`--update` first). The four new or changed files add 504 runs (36 + 180 + 144 + 144), about 12–17 hours on three GPUs.

The order of 2026-11-26, kept for the record: put `configs/sweeps/gpu_c8_gates.yaml configs/sweeps/gpu_c10_assumed_f.yaml configs/sweeps/gpu_c9_attack_strength.yaml configs/sweeps/gpu_c11_attack_suite.yaml configs/sweeps/gpu_c12_fixed_f.yaml` first in that command, in this order (after `runner_sync.sh pc --update`, between jobs). `gpu_c8` runs the two newest models (gate 6, high side 20; report 8.2) in D1 and D2, 96 runs, under the benchmark's own run names, so the bench files skip them afterwards. `gpu_c10` (81 runs) and `gpu_c9` (384 runs) are the literature review's experiments 2 and 3 (P44–P50); `gpu_c11` (384 runs) is the rest of the attack suite and the attack schedules (P57–P61). `gpu_c12` (36 runs at 50 clients) holds the global step's assumed attacker count fixed (P62–P63). `gpu_c9` and `gpu_c11` need the attacks added on 2026-11-26 (IPM, Min-Max directions, Min-Sum, Fang, PoisonedFL, XFED, schedules).

**How long the GPU queue takes** (estimate of 2026-11-26): the GPU finished 1,515 runs in the 24 hours to 2026-11-26 08:39, mostly 20- and 30-client runs, about 33,000 client-runs a day (a 50-client run costs about 2.5 times a 20-client run). Left in the running job then: 361 runs of `gpu_grid_n50` and 7,793 benchmark runs, about 248,000 client-runs, so about 7.5 days, finishing around 2026-12-03 or 2026-12-04 (two more 3-day resubmissions). After `--update` the benchmark has 432 more runs (the two models of 2026-11-26; 96 of them come from `gpu_c8`), and `gpu_c10`, `gpu_c9` and `gpu_c11` add 849 runs at 15–30 clients, about half a day. Never run it in a second job at the same time as a job holding `bench_1` or `bench_2`. The sweep files are written by `scripts/make_benchmark.py` (models, settings, conditions); edit that script, not the YAML. On the Mac, `python scripts/plot_benchmark.py outputs` redraws every benchmark chart and the chart index of report 6.1, from whatever GPU runs exist. After the benchmark: `configs/sweeps/gpu_c7_stealth.yaml`.

**A sweep on all four GPUs:**
```bash
qbatch --gpus 4 --cpus 16 --mem 96G --time 12:00:00 scripts/gpu_sweep.py \
    configs/sweeps/gpu_d1_signals.yaml --procs 1 --set data.root=data
```
Several sweep files can follow each other in one job (list them in order). Resubmitting the same command after a time limit or a crash resumes: finished runs are skipped. Do not run two jobs on the same sweep file at once. For the one-week option on two GPUs: `--gpus 2 --time 7-00:00:00` (check the longest time the lab allows).

**Watch and stop:** `squeue -u "$USER"`, `tail -f logs/qbatch-<job>.out`, worker logs in `logs/gpu_sweep_<job>_w*.log`, `ls outputs | grep -c '^gg'` for finished grid runs, `scancel <job>` to stop.

**Push results** (any time, also while a job runs; only finished runs have `metrics.json`): `bash scripts/runner_sync.sh pc` (section 4). `outputs_env/` holds one file per job: commit, container image, PyTorch, CUDA and GPU names, for the paper's reproducibility section.

**Take new code and sweep files** when no job is running: `bash scripts/runner_sync.sh pc --update`. A job reloads the code at the start of each sweep file, so updating mid-job can mix two code versions in one batch.

**Device parity** (does the device change the numbers, and by how much?). Run `configs/sweeps/device_parity.yaml` (12 runs of 30 rounds) on every machine, each into its own folder, then compare:
```bash
# GPU server: twice, so its own run-to-run noise is measured too (about 30 minutes on 4 GPUs)
qbatch --gpus 4 --cpus 16 --mem 64G --time 03:00:00 scripts/gpu_sweep.py configs/sweeps/device_parity.yaml \
    --procs 1 --set data.root=data run.output_dir=outputs_parity/cuda
qbatch --gpus 4 --cpus 16 --mem 64G --time 03:00:00 scripts/gpu_sweep.py configs/sweeps/device_parity.yaml \
    --procs 1 --set data.root=data run.output_dir=outputs_parity/cuda_b
# Mac (about 3 hours) and Acer (about 3 hours), after their current queues
python scripts/sweep.py configs/sweeps/device_parity.yaml --set run.output_dir=outputs_parity/mps
python scripts/sweep.py configs/sweeps/device_parity.yaml --set run.output_dir=outputs_parity/xpu
# anywhere, once the folders are pulled together
python scripts/compare_devices.py outputs_parity
```

The GPU server is a third machine: its results are compared only with each other, so every sweep run there carries its own baselines (`gpu_*.yaml`).

## 3. Running experiments

### One configuration
```bash
python scripts/run.py configs/cifar100_fedhep.yaml --seeds 42 123 7 --set data.alpha=0.2 name=my_test
```
Writes `outputs/my_test_s42/`, `_s123/`, `_s7/`, each with `config.yaml` and `metrics.json`.

### A sweep (a grid of methods, attacks and seeds)
```bash
python scripts/sweep.py configs/sweeps/phase6_ladder_d1.yaml --dry-run   # list the runs, run nothing
python scripts/sweep.py configs/sweeps/phase6_ladder_d1.yaml             # run them
```
A run that already has `metrics.json` is skipped, so an interrupted sweep resumes where it stopped: press Ctrl-C whenever you like and start the same command again. At most one run (about 12 minutes) is lost.

### A queue of sweeps
The Mac no longer runs sweeps (2026-11-19); it analyses, writes code and pushes. Its earlier runs stay valid for Mac-only comparisons.

Acer (inside tmux, so it survives closing the SSH window). The current files are Phase 8: `acer_c11_shared.yaml` (21 runs), `acer_c11_control.yaml` (3) and `acer_c12_shared_durability.yaml` (6 runs of 100 rounds), about 14 hours in all:
```bash
tmux new -s rfl11        # or: tmux attach -t rfl11
cd ~/Documents/RFL_Lab && source ~/venvs/rfl/bin/activate
bash scripts/runner_sync.sh acer --update
python -m pytest -q tests/test_shared_signal.py
python scripts/sweep.py configs/sweeps/acer_c11_shared.yaml && \
python scripts/sweep.py configs/sweeps/acer_c11_control.yaml && \
python scripts/sweep.py configs/sweeps/acer_c12_shared_durability.yaml
```
When those have finished, the next Acer file is Phase 8 at scale, `acer_c13_shared_scale.yaml` (18 runs, about 7 hours; predictions P30–P32). It needs no new code:
```bash
tmux new -s rfl13        # or: tmux attach -t rfl13
cd ~/Documents/RFL_Lab && source ~/venvs/rfl/bin/activate
bash scripts/runner_sync.sh acer --update
python scripts/sweep.py configs/sweeps/acer_c13_shared_scale.yaml
```

After Phase 8, the high-side gate (`acer_c14_high_gate.yaml`, 21 runs, then `acer_c14_control.yaml`, 6 runs; about 14 hours; predictions P33–P36). It needs the code with `plus.high_gate`:
```bash
tmux new -s rfl14        # or: tmux attach -t rfl14
cd ~/Documents/RFL_Lab && source ~/venvs/rfl/bin/activate
bash scripts/runner_sync.sh acer --update
python scripts/sweep.py configs/sweeps/acer_c14_high_gate.yaml && python scripts/sweep.py configs/sweeps/acer_c14_control.yaml
```

After c14, the low-side gate (`acer_c15_low_gate.yaml`, 18 runs, about 8 hours; predictions P41–P43; report 8.2). No new code: it lowers `plus.gap_gate` to 6.
```bash
tmux new -s rfl15        # or: tmux attach -t rfl15
cd ~/Documents/RFL_Lab && source ~/venvs/rfl/bin/activate
bash scripts/runner_sync.sh acer --update   # only once c14 and its control have finished
python scripts/sweep.py configs/sweeps/acer_c14_control.yaml && python scripts/sweep.py configs/sweeps/acer_c15_low_gate.yaml
```

After c15, readmission (`acer_c16_readmission.yaml`, 60 runs, about 20 hours, then `acer_c16b_readmission_n50.yaml`, 6 runs, about 5 hours; predictions P51–P56; new code since 2026-11-26, so update first). Done 2026-11-28 (66 runs, report 8.2).
```bash
bash scripts/runner_sync.sh acer --update   # only once c15 has finished
python scripts/sweep.py configs/sweeps/acer_c16_readmission.yaml && python scripts/sweep.py configs/sweeps/acer_c16b_readmission_n50.yaml
```

Next (from 2026-11-28): the fixes (`acer_c17_fixes.yaml`, 72 runs, about 24 hours, then `acer_c17b_fixes_n50.yaml`, 9 runs, about 8 hours; predictions P64–P69). New code (`plus.isolation_window`, `plus.sentence_single`), so update first.
```bash
bash scripts/runner_sync.sh acer --update
python scripts/sweep.py configs/sweeps/acer_c17_fixes.yaml && python scripts/sweep.py configs/sweeps/acer_c17b_fixes_n50.yaml
```

2026-11-29: the sweep stopped after 45 runs with `RuntimeError: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)` inside the global step (`arc_nnm_trimmed_mean_rule`, an `argsort` on the XPU). This is the Intel GPU driver losing the device, not a code error; the run in progress (`x17_a05__backdoor3__r3wc_ss_s42`) has no `metrics.json` and is rerun. Restart the same command; finished runs are skipped. If the error comes back at once, reboot the Acer first. Then the follow-ups (P76–P77, about 5 hours):
```bash
python scripts/sweep.py configs/sweeps/acer_c17_fixes.yaml && python scripts/sweep.py configs/sweeps/acer_c17b_fixes_n50.yaml && \
python scripts/sweep.py configs/sweeps/acer_c17c_rewind_persistence.yaml && python scripts/sweep.py configs/sweeps/acer_c17d_stop15.yaml
```

2026-11-30: a second stop with the same error, in a 50-client run. The kernel log (`sudo dmesg`) showed `xe ... VM worker error: -12` (out of memory in the GPU driver) before each, at 16 and 37 hours of uptime: the Intel GPU shares the 14 GB of system memory and its driver ran out. Since then: reboot about once a day between sweeps, close other programs while sweeps run, keep Acer sweeps at 15 clients and under about 12 hours, and run them in a retry loop (a crash then costs one run). `acer_c17b_fixes_n50.yaml` was dropped after 1 run.

Next (from 2026-12-02), after a reboot; P76–P79, about 9 hours:
```bash
cd ~/Documents/RFL_Lab && bash scripts/runner_sync.sh acer --update
for f in acer_c17c_rewind_persistence acer_c17d_stop15 acer_c18a_determinism acer_c18_repeats; do
  for i in 1 2 3 4 5; do
    python scripts/sweep.py configs/sweeps/$f.yaml && break
    echo "$f stopped (try $i), retrying in 60 s"; sleep 60
  done
done
```
After `acer_c18a_determinism`, its header has the one-line check that compares the two pairs of runs.

Done 2026-12-03 (35 runs, report 8.2). From now on Acer sweeps set `run.deterministic: true` (reproducible runs, about 8% slower). Next, in two blocks of under 12 hours with a reboot before each (P80–P84): first `acer_c19a_guard_fixes` (about 9 hours), then `acer_c19b_guard_timed` and `acer_c20_amplification` (about 11 hours).
```bash
cd ~/Documents/RFL_Lab && bash scripts/runner_sync.sh acer --update
run() { for i in 1 2 3 4 5; do python scripts/sweep.py configs/sweeps/$1.yaml && return; echo "$1 stopped (try $i), retrying in 60 s"; sleep 60; done; }
run acer_c19a_guard_fixes
# reboot, then:
run acer_c19b_guard_timed && run acer_c20_amplification
```

**2026-12-04: why `runner_sync.sh --update` kept stopping with "there is already a rebase-merge directory".** The update replays the Acer's result commits on top of `main`. The Mac also commits the Acer's run folders into `main`, from copies synced while some runs were still going, so `main` and the Acer branch held the same file (a `metrics.json`) with different contents. Git stopped on that conflict and left the update half done; every later update then refused to start. Since 2026-12-04 the script resolves such conflicts in favour of the runner's newest copy (`git rebase -X theirs`, committed just before), undoes any update that still fails instead of leaving it half done, and refuses to run while an old half-done update is present. Clean up an old one once by hand, with no sweep running, after `main` is pushed from the Mac:
```bash
cd ~/Documents/RFL_Lab
tar czf ../outputs_backup_$(date +%m%d).tgz outputs      # safety copy of every result first
git rebase --abort
git fetch origin && git rebase --autostash -X theirs origin/main
grep -rl '^<<<<<<<' outputs | head                        # must print nothing
bash scripts/runner_sync.sh acer
```

`acer_c19a` done 2026-12-04; `acer_c21` started first (16 of 30 by 2026-12-07). Order from 2026-12-07, one block of under 12 hours per reboot, each after `bash scripts/runner_sync.sh acer --update` (new code: `plus.isolation_budget`):
```bash
run() { for i in 1 2 3 4 5; do python scripts/sweep.py configs/sweeps/$1.yaml && return; echo "$1 stopped (try $i), retrying in 60 s"; sleep 60; done; }
run acer_c21_shared_guard && run acer_c19b_guard_timed      # about 11 hours: the rest of c21, then c19b
# reboot, update, then:
run acer_c22_budget && run acer_c20_amplification           # about 10 hours
```

By 2026-12-14 `acer_c21`, `acer_c19b` and 14 of 15 `acer_c22` runs were done. Next, after a reboot and `--update` (about 16 hours, two blocks):
```bash
run acer_c22_budget && run acer_c20_amplification           # the last c22 run, then c20: about 6.5 hours
# reboot, update, then:
run acer_c23_more_seeds                                     # about 10 hours (P92-P93)
```

`acer_c22` and `acer_c20` done 2026-12-15. Next, one block per reboot, after `bash scripts/runner_sync.sh acer --update` (new sweep file: `acer_c24_amplification_epochs`):
```bash
run acer_c23_more_seeds                                     # about 10 hours (P92-P93)
# reboot, update, then:
run acer_c24_amplification_epochs                           # about 4 hours (P94-P95)
```

Then, after `bash scripts/runner_sync.sh acer --update` (new sweep file, 2026-12-17):
```bash
run acer_c25_handover                                       # about 10 hours (P96-P101), done 2026-12-19
```

Then, after `bash scripts/runner_sync.sh acer --update` (new sweep files, 2026-12-19):
```bash
run acer_c26a_candidate_handover                            # about 2 hours (P108-P109), done 2026-12-20
run acer_c26b_candidate_handover_seeds                      # about 8 hours, done 2026-12-21
```

Then, after `bash scripts/runner_sync.sh acer --update` (new sweep files, 2026-12-21):
```bash
run acer_c27a_handover_keep_union                           # about 9 hours (P110-P115), done 2026-12-22
run acer_c27b_handover_keep_union_seeds                     # about 11.5 hours, done 2026-12-23
```

Then (same `--update`, the files are in the same push as the tiered screen, 2026-12-21 evening):
```bash
run acer_c28a_tiered                                        # about 6 hours (P116-P124), done 2026-12-24
run acer_c28b_tiered_seeds                                  # about 6 hours, done 2026-12-25
```

Then, after `bash scripts/runner_sync.sh acer --update` (new sweep files, 2026-12-22). The cycle can go before `acer_c28` if it is wanted first; the two do not depend on each other:
```bash
run acer_c29a_cycle                                         # about 6 hours (P125-P131)
run acer_c29b_cycle_seeds                                   # about 6 hours
run acer_c29c_cycle_off                                     # about 6 hours
```

**From 2026-12-26, run only this**, after `bash scripts/runner_sync.sh acer --update` (it needs the new option `plus.zero_sum`): L0 with the shared-target test and the zero-sum check on five new seeds, so that every condition of `c32` has eight. The files below it wait, because `c32` and the rented cards already answer most of what they ask (log of 2026-12-26).
```bash
run acer_c33_two_checks_seeds                               # about 9 hours, 25 runs (P180-P182), done 2026-12-26
```

**Next (from 2026-12-26, 17:30)**, after `bash scripts/runner_sync.sh acer --update` (it needs `plus.tests_from` and `plus.undo_cut`): the leading model over 100 rounds. The first nine runs have no attacker, so every isolated client is an honest one.
```bash
run acer_c34_long_training                                  # about 10 hours, 12 runs of 100 rounds (P233-P237)
```
**First in line from 2027-01-02.** LFighter, the closest published relative, against `h9` on the same seeds. It decides whether `h9` is a method paper, so it runs before the `c40` queue. After `git push` on the Mac and `bash scripts/runner_sync.sh acer --update` on the Acer:
```bash
run acer_c44a_lfighter && run acer_c44b_lfighter_30   # about 24 hours (70 runs; the first 30, about 10 hours, decide most of it), then 18 runs with 30 clients
```

**Next (from 2027-01-01).** `acer_c39` is dropped (the exact row sum replaces the zero-sum test it was about), and `acer_c38` and the rest of `acer_c37` wait. After `git push` on the Mac and `bash scripts/runner_sync.sh acer --update` on the Acer:
```bash
run acer_c40a_h13_general && run acer_c41a_clean_head && run acer_c42_owned_class && run acer_c40b_h9_pairs && run acer_c41b_edited_uploads && run acer_c43_h13_long   # about 12 + 3 + 4 + 5 + 5 + 17 hours; every file is resumable, so stopping between them loses nothing
```
**Changed on 2026-12-27 (evening):** stop `acer_c34` after 6 of its 12 runs (Ctrl+C); it tests `h6_np`, and its question has been answered. Then `git push` on the Mac, `bash scripts/runner_sync.sh acer --update` on the Acer, and:
```bash
run acer_c38_weak_backdoor_seeds && run acer_c39_no_zero_sum && run acer_c37_own_past_seeds   # about 6 + 4 + 20 hours, 20 + 12 + 25 runs: weak backdoors on new seeds (P281, P282), is the zero-sum test needed (P285), 100 rounds on new seeds (P270-P272)
```

**Waiting since 2026-12-26 (first in line from 2026-12-25)**, after `bash scripts/runner_sync.sh acer --update` (new code and sweep files): the defenses without the clients' private heads, then the shared-target test and private-view prediction. `c30a` and `c31` together decide whether both are worth more runs; every run is scored with both predictions. **Stop after `c32`** and look at its results first: if the defenses fail without the private head, `fedhep.private_head_sent: false` goes into the other files before they run (`acer_c29`, `acer_c30`, `acer_c31`, `gpu_c18`).
```bash
run acer_c32_private_head                                   # about 12 hours, 30 runs: the defenses without the private head (P162), done 2026-12-25
run acer_c30a_shared_target                                 # about 12 hours, 30 runs (P132-P136, P147, P148)
run acer_c31_private_view_limits                            # about 6 hours, 15 runs: where the test is blind (P149-P151, P157)
run acer_c30b_shared_target_seeds                           # about 6 hours, 15 runs (P133, P134)
run acer_c30c_shared_target_limits                          # about 25 hours, 63 runs: where the test should fail (P137-P140)
```

Detach with Ctrl-b then d; `tmux attach -t rfl11` brings it back. Check progress from anywhere: `ls ~/Documents/RFL_Lab/outputs | wc -l`. If `tmux ls` says "no server running", the Acer restarted (`uptime`); start the same sweep command again. Push results any time with `bash scripts/runner_sync.sh acer`.

GPU server: see "Lab GPU server" above; the next file after the large grid is `configs/sweeps/gpu_c7_stealth.yaml`.

### Which sweep runs where
The current assignment is always in the latest "Run plan" entry of [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md); the header comment of every sweep file names its machine.

## 4. Moving results and code between machines

Since 2026-11-19 the Mac designs experiments and analyses results, and the Acer and the GPU server run them. Each machine has its own branch on GitHub:

| Branch | Written by | Holds |
|---|---|---|
| `main` | the Mac only | code, sweep files, docs, every merged result; Netlify deploys it |
| `acer` | the Acer only | `main` plus the Acer's result commits |
| `pc` | the GPU server only | `main` plus the GPU server's result commits |

```
Mac (main) ──push──> GitHub main ──(runner_sync.sh --update)──> acer, pc     new code and sweep files
Acer (acer), GPU server (pc) ──(runner_sync.sh)──> GitHub acer, pc ──(hub_collect.sh)──> Mac (main)   results
```

A runner never pulls code in the middle of a sweep; pushing results does not touch code, so it is safe at any time. Runners rebase their branch onto `main`, so the Mac's merges never conflict, and result commits the Mac has already merged drop out of the runner's branch on its next rebase.

### On a runner: push results, take new sweeps
```bash
bash scripts/runner_sync.sh acer            # the Acer; the GPU server uses "pc". Any time, also during a sweep
bash scripts/runner_sync.sh acer --update   # between sweeps: also rebase onto main for new code and sweep files
```
The script commits `outputs/`, `outputs_parity/`, `outputs_env/` and `outputs_pilot/`, never code; uncommitted code edits (a colleague's) are set aside during the rebase and put back. It refuses to run on a checkout whose branch is `main`: on 2026-11-26 it was run on the Mac by mistake, renamed the Mac's `main` to `pc` and force-pushed the Mac's history over the GPU server's results on GitHub. Those results were recovered from the Mac's copy of the old `origin/pc` (commit `b167386d`) and merged; the GPU server's next `runner_sync.sh pc` restores its branch on GitHub.

**First time on a runner** (the script arrives with the first rebase):
```bash
git branch -M acer                          # "pc" on the GPU server
git add outputs/ outputs_parity/ outputs_env/ 2>/dev/null; git commit -m "acer results"
git fetch origin && git rebase --autostash origin/main
git push -u origin acer
```
The Acer needs a GitHub token to push (`git config --global credential.helper store`, then enter the user name and a fine-grained token with write access to this repository at the first push).

### On the Mac: collect, analyse, publish
```bash
bash scripts/hub_collect.sh        # fetch, merge origin/acer and origin/pc, list new runs in the visualizer
# ... analyse, write docs and figures, add new sweep files ...
git add <the files you changed> && git commit -m "..."
git push origin main               # Netlify deploys; the runners pick it up with --update
```
Add files by path, not with `git add -A`: the Mac's working copy may hold a colleague's uncommitted edits. `scripts/update_history_manifest.py` (called by `hub_collect.sh`) lists finished runs in the visualizer's Experiment history.

`scripts/sync_acer.sh` (rsync from the Acer over Tailscale) still works as a fallback when the Acer cannot push.

## 5. Reading results

```bash
python scripts/summarize.py outputs --filter a02__        # mean ± sd over seeds for matching runs
python scripts/plot_results.py outputs                    # Phase 1-5 charts into docs/figures/
python scripts/plot_followup.py outputs
python scripts/plot_adaptive.py outputs outputs_followup_full outputs_followup_holdout
python scripts/plot_phase6.py outputs
```
`metrics.json` holds, per run: `history` (accuracy, bottom-10% accuracy and backdoor success at each evaluation, per head for the FedHEP family), `detection` (flagged clients per round, precision, recall, F1), `diagnostics` (FedHEP+ only: scores, z, scale, isolations per round), `resources` (seconds per round, peak process and device memory) and `device`.

## 6. Before any result is recorded

```bash
bash scripts/check.sh
```
Runs ruff, mypy, import-linter, the test suite and the code-graph check. All must pass. New code comes with a test; a new result comes with a log entry that names its runs.

## 7. Writing a new sweep file

```yaml
# What it tests, why, which machine, how many runs, about how long.   <- always
seeds: [42, 123, 7]
common:                      # applied to every run
  data.alpha: 0.5
  run.rounds: 30
axes:                        # the grid: one run per combination, named <axis1>__<axis2>
  - my__method_a: {config: configs/cifar100_fedhep_defended.yaml, method: fedhep_plus, plus.reference: median}
    my__method_b: {config: configs/cifar100_fedhep_defended.yaml, method: fedhep_robust, robust.rule: arc_nnm_tm}
  - clean: {}
    sign3: {attack.kind: sign_flip, attack.count: 3}
```
Check it with `--dry-run` before starting. Keep each file self-contained or name the baselines it relies on, and keep it on the machine those baselines ran on.

## 8. Common problems

| Symptom | Cause and fix |
|---|---|
| `git` on the Mac says `index.lock` exists | A previous git command was interrupted. `rm .git/index.lock` once you are sure no git process is running. |
| `ssh: connect to host 100.117.221.19: Network is unreachable` | Tailscale is off on one side, or the Acer is asleep. |
| Sweep much slower than 12 min per run on the Acer | Heat throttling. Check `sensors`; raise the laptop or lower the ambient temperature. |
| `torch.xpu.is_available()` is `False` after a reboot | Intel GPU driver not loaded; `sudo apt install intel-opencl-icd intel-level-zero-gpu level-zero` and reboot. |
| Two different numbers for the same run name | The two machines both ran it. Keep the one on the machine its sweep file names; delete the other. |
| Resumed sweep reruns a finished run | Its `metrics.json` is missing (the run was interrupted during the final write). Delete that run's folder and resume. |
