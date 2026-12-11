# Using the ISMLL Cluster for SRP-Augmentation

This document explains how to execute the experiments in this repository on
the University of Hildesheim ISMLL cluster. It is intended both as an
operational guide and as a reproducibility record for the thesis.

Last reviewed: 2026-12-10.

## 1. Cluster Model

The cluster uses Slurm, a workload manager that assigns shared computing
resources to jobs. Work takes place on two kinds of node:

- **Login node:** used for connecting, editing or synchronizing code,
  installing packages, downloading data, inspecting files, and submitting or
  monitoring jobs.
- **Compute node:** used for CPU- or GPU-intensive work. Slurm starts the job
  on this node after the requested resources become available.

Training must not be run directly on the login node. The GPU scripts in
`scripts/` request one GPU from the `STUD` partition, two CPU cores, 16 GB of
RAM, and a maximum wall time. A submitted job continues to run if the VPN,
SSH session, or laptop disconnects.

The repository follows this reproducibility model:

1. GitHub stores source code, Slurm scripts, committed data splits, compact
   results, and documentation.
2. The cluster stores raw datasets, model caches, environments, logs,
   generated neighbor payloads, and checkpoints.
3. Each experiment is submitted from a known Git commit.
4. Configuration selection uses validation data; the test set is evaluated
   only after the configuration is frozen.

## 2. Prerequisites

Before connecting, the user needs:

- an active ISMLL cluster account;
- the University of Hildesheim WireGuard configuration;
- SSH access to `master.ismll.de`;
- access to the project repository on GitHub; and
- either a terminal with `ssh` or VS Code with the **Remote - SSH** extension.

Credentials, SSH private keys, VPN configurations, and GitHub tokens must
never be stored in this repository.

## 3. Connect to the Cluster

1. Activate the University WireGuard tunnel.
2. Connect through a terminal:

   ```bash
   ssh UNIVERSITY_USERNAME@master.ismll.de
   ```

   Alternatively, connect to the same host with VS Code Remote - SSH.

3. Open the repository and inspect its state:

   ```bash
   cd "$HOME/SRP-Augmentation"
   conda activate srp-augmentation
   git status --short --branch
   git pull --ff-only
   mkdir -p logs
   squeue -u "$USER"
   ```

`git pull --ff-only` prevents an accidental merge on the cluster. If the
working tree is not clean, inspect it before pulling rather than discarding
files.

## 4. One-Time Installation

### 4.1 Clone and create the environment

Run the following on the login node. Replace the repository URL with the
project's actual GitHub URL.

```bash
cd "$HOME"
git clone GITHUB_REPOSITORY_URL SRP-Augmentation
cd SRP-Augmentation

conda create --name srp-augmentation python=3.11 -y
conda activate srp-augmentation
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency file selects PyTorch 2.7.0 and TorchVision 0.22.0 with CUDA
12.8 support. Package installation belongs on the login node because compute
nodes may not have Internet access.

If Conda is installed in a non-default location, submit jobs with the location
of its initialization script:

```bash
sbatch --export=ALL,CONDA_SH=/path/to/conda.sh \
  scripts/run_resnet_comparison.slurm pretrained 20 none smoke 0 0
```

### 4.2 Cache external data and model weights

CIFAR-100 and pretrained ResNet50 weights must be available before an offline
compute job starts:

```bash
python -c "from torchvision.datasets import CIFAR100; CIFAR100(root='data/raw', train=True, download=True); CIFAR100(root='data/raw', train=False, download=True)"
python -c "from torchvision.models import ResNet50_Weights, resnet50; resnet50(weights=ResNet50_Weights.DEFAULT)"
```

Tiny ImageNet requires its own preparation procedure; see
[`tiny_imagenet_protocol.md`](tiny_imagenet_protocol.md). Raw datasets are
ignored by Git. The JSON files below `data/splits/` are the authoritative,
committed sample selections and must not be regenerated during routine setup.

### 4.3 Verify the installation

Check that PyTorch can see CUDA from an allocated GPU, not from the login
node. The recommended first verification is the one-epoch smoke job described
in Section 7. Before that, submit the CPU test suite:

```bash
sbatch \
  --partition=CPU \
  --time=00:15:00 \
  --cpus-per-task=2 \
  --mem=4G \
  --job-name=srp-tests \
  --chdir="$PWD" \
  --output=logs/srp-tests-%j.log \
  --wrap="$CONDA_PREFIX/bin/python -m unittest discover -s tests -v"
```

The `%j` placeholder is replaced by the Slurm job ID.

## 5. Keep Code Synchronized

Use the local checkout for normal development and the cluster checkout for
execution:

1. Create a focused branch locally.
2. Edit and test the code.
3. Commit and push the branch to GitHub.
4. Check out and pull the same branch on the cluster.
5. Record the commit before submission:

   ```bash
   git status --short --branch
   git rev-parse HEAD
   ```

6. Submit jobs only from that repository root.

Do not edit the same branch independently on the laptop and cluster. If an
emergency cluster-side edit is necessary, commit it on a separate branch and
push it before continuing locally.

## 6. Understand the Slurm Scripts

The main job scripts are:

| Script | Purpose | Positional arguments |
|---|---|---|
| `run_resnet_comparison.slurm` | CIFAR-100 ResNet50 experiments | initialization, k, method, mode, subset seed, training seed |
| `build_guided_support.slurm` | Embeddings and K40 neighbor payloads | dataset, k, subset seed, neighbor mode |
| `run_tiny_imagenet.slurm` | Tiny ImageNet ResNet50 experiments | initialization, k, method, mode, subset seed, training seed |
| `run_pair_ablation.slurm` | CutMix partner-selection ablation | initialization, k, strategy, mode, subset seed, training seed |
| `run_vit_completion.slurm` | CIFAR-100 ViT experiments | k, method, mode, subset seed, training seed |

The common ResNet50 command has this form:

```text
sbatch scripts/run_resnet_comparison.slurm INITIALIZATION K METHOD MODE SUBSET_SEED TRAIN_SEED
```

Accepted values are:

- `INITIALIZATION`: `scratch` or `pretrained`;
- `K`: `20`, `50`, `100`, `200`, `300`, or `450`;
- `METHOD`: `raw`, `none`, `mixup`, `cutmix`, `augmix`, `simmixup`, or
  `simcutmix`;
- `MODE`: `smoke`, `screen`, `final`, or `evaluate`;
- `SUBSET_SEED`: `0`, `1`, or `2`; k=450 uses subset seed 0 only; and
- `TRAIN_SEED`: any non-negative integer.

The modes enforce the scientific workflow:

| Mode | Training | Test evaluation | Intended use |
|---|---:|---:|---|
| `smoke` | 1 epoch | No | Verify code, data, environment, GPU, and output writing |
| `screen` | Full recipe | No | Select configurations from validation evidence |
| `final` | Full recipe | Yes | Train and test a previously frozen configuration |
| `evaluate` | No retraining | Yes | Evaluate the exact checkpoint produced by a compatible screening run |

The scripts validate their arguments and required inputs before training.
They also print the Git commit, host, Python version, GPU information, and
effective training command into the Slurm log.

## 7. Recommended Submission Workflow

### 7.1 Run a smoke test

Always start a new code or environment revision with a smoke job:

```bash
sbatch scripts/run_resnet_comparison.slurm pretrained 20 none smoke 0 0
```

`sbatch` prints a job ID such as `Submitted batch job 12345`. Retain that ID;
it links the scheduler record, logs, and experiment output.

After completion, require:

- Slurm state `COMPLETED` and exit code `0:0`;
- no error in `logs/srp-resnet-JOB_ID.err`;
- a run directory below `results/smoke/`; and
- `metrics.csv`, `summary.json`, and `checkpoint_best.pt` in that directory.

Smoke outputs are engineering checks, not thesis evidence.

### 7.2 Run validation-only screening

For example:

```bash
sbatch scripts/run_resnet_comparison.slurm pretrained 20 cutmix screen 0 0
```

Screening uses `--skip-test`. Compare configurations using the validation
metrics only. Do not repeatedly inspect the test set while selecting a method
or hyperparameters.

### 7.3 Run a frozen final configuration

After documenting the selection rule and freezing the configuration:

```bash
sbatch scripts/run_resnet_comparison.slurm pretrained 20 cutmix final 1 1
```

For k below 450, the confirmation study uses matched
`(subset_seed, train_seed)` pairs `(0,0)`, `(1,1)`, and `(2,2)`. At k=450,
only subset seed 0 exists because the complete post-validation pool is used;
training seeds can still vary.

### 7.4 Evaluate an existing screening checkpoint

When a compatible screening run already contains `checkpoint_best.pt`, avoid
retraining it:

```bash
sbatch scripts/run_resnet_comparison.slurm pretrained 20 cutmix evaluate 0 0
```

The initialization, k, method, subset seed, training seed, and all recipe
settings must match the screening run. Use `evaluate` only after the
configuration has been frozen.

## 8. Similarity-Guided Experiments

SimMixUp and SimCutMix require an offline neighbor payload for the same
dataset, k value, and subset seed. Build it first:

```bash
sbatch scripts/build_guided_support.slurm cifar100 20 0 class_agnostic
```

The support job:

1. computes frozen ImageNet-ResNet50 embeddings if they are absent;
2. constructs a 40-neighbor payload;
3. audits split metadata and leakage;
4. inspects the neighbor set; and
5. writes SHA-256 checksums.

It refuses to overwrite an existing neighbor payload. Inspect its exit code
and logs before submitting guided training:

```bash
sbatch scripts/run_resnet_comparison.slurm scratch 20 simcutmix smoke 0 0
```

The expected support path is:

```text
results/experiments/shared/neighbors/cifar100/k20_seed0/
```

Change `20` and `0` to match the selected k value and subset seed. Pairing
ablation experiments may additionally require `class_aware` or
`different_label` neighbor modes.

## 9. Monitor and Control Jobs

Show all of the current user's queued and running jobs:

```bash
squeue -u "$USER"
```

Show only this project's GPU partition with useful columns:

```bash
squeue -u "$USER" -p STUD -o "%.18i %.24j %.10T %.12M %.12l %R"
```

Inspect accounting information for a finished job:

```bash
sacct -j JOB_ID -X --format=JobID,JobName,State,Elapsed,ExitCode,NodeList
```

Follow standard output while a job runs, or inspect both logs afterward:

```bash
tail -f logs/srp-resnet-JOB_ID.out
cat logs/srp-resnet-JOB_ID.err
```

Stop a job only when necessary:

```bash
scancel JOB_ID
```

Common Slurm states include:

| State | Meaning | Response |
|---|---|---|
| `PD` | Pending | Read the reason in the final `squeue` column; normally wait |
| `R` | Running | Follow the output log |
| `COMPLETED` | Finished successfully | Confirm exit code `0:0` and inspect artifacts |
| `FAILED` | Program or job failure | Inspect `.err`, `.out`, and the exit code |
| `OUT_OF_MEMORY` | Exceeded allocated memory | Confirm the workload, then request justified memory |
| `TIMEOUT` | Exceeded wall time | Check progress and request a justified longer limit |
| `CANCELLED` | Cancelled by a user or administrator | Determine why before resubmitting |

`PD (Resources)` is not an error: the job is waiting for a suitable node.
Do not repeatedly resubmit a pending job, because that creates duplicate work.

## 10. Run Several Jobs Safely

Submit small batches so the shared `STUD` partition remains usable. To retain
job IDs automatically:

```bash
JOB_FILE="logs/example-jobs.txt"
: > "$JOB_FILE"

for method in none mixup cutmix simcutmix; do
  job_id=$(sbatch --parsable \
    scripts/run_resnet_comparison.slurm pretrained 20 "$method" screen 0 0)
  printf '%s=%s\n' "$method" "$job_id" | tee -a "$JOB_FILE"
done
```

Monitor exactly those jobs:

```bash
JOB_IDS=$(cut -d= -f2 logs/example-jobs.txt | paste -sd, -)
squeue -j "$JOB_IDS" -o "%.18i %.24j %.10T %.12M %.12l %R"
sacct -j "$JOB_IDS" -X --format=JobID,JobName,State,Elapsed,ExitCode
```

Before submitting a matrix, check whether a compatible result is already
complete or a matching job is already queued. Duplicate jobs waste shared GPU
time and complicate provenance.

## 11. Outputs and Artifact Policy

Each scientific configuration receives a collision-safe directory:

```text
<output-root>/<dataset>/<model>/k<k>/<method>/
  [<guided-mode>_k<saved-neighbors>_r<rank-window>/]
  e<epochs>_s<subset-seed>_t<train-seed>_c<config-id>/
    metrics.csv
    summary.json
    checkpoint_best.pt
```

Keep these artifacts on the cluster:

- `data/raw/` and download caches;
- Conda environments;
- Slurm `.out` and `.err` logs;
- generated embedding and neighbor `.pt` payloads;
- checkpoints (`*.pt` and `*.pth`); and
- incomplete or exploratory outputs.

Candidates for GitHub after review are:

- source code, job scripts, and configuration;
- final `metrics.csv` and `summary.json` records;
- compact generated tables and figures; and
- documentation required to reproduce the experiment.

Before committing evidence, inspect the files and add them explicitly:

```bash
git status --short
git add path/to/metrics.csv path/to/summary.json
git diff --cached --stat
git diff --cached
git commit -m "Add results for documented experiment"
git push
```

Do not use `git add .` in a checkout containing experiment outputs. The
repository ignores raw data, logs, and checkpoints, but explicit selection is
still the safest way to prevent accidental commits.

## 12. Troubleshooting

### Job fails immediately

Read the `.err` file first. The scripts intentionally stop when an argument,
split, dataset, Conda initialization file, or neighbor payload is missing.
Submit from the repository root so `SLURM_SUBMIT_DIR` points to the correct
checkout.

### Conda environment is not found

List available environments on the login node:

```bash
conda env list
```

The scripts default to `srp-augmentation`. To use another environment without
editing a tracked script:

```bash
sbatch --export=ALL,CONDA_ENV=another-env \
  scripts/run_resnet_comparison.slurm pretrained 20 none smoke 0 0
```

### Data or pretrained weights try to download on a compute node

Cancel the job, cache the missing input on the login node, and submit again.
Do not modify a job so that it depends on compute-node Internet access.

### Guided run reports a missing neighbor payload

Build the payload with `build_guided_support.slurm` using exactly the same
dataset, k, and subset seed. Confirm that the support job completed before
resubmitting training.

### A job is pending for a long time

Inspect the reason column from `squeue`. A resources reason normally reflects
cluster demand. Do not increase requested resources unless the experiment
actually needs them; larger requests may wait longer.

### A run failed after writing partial output

Preserve the logs for diagnosis. Check whether the output directory contains
an incomplete `metrics.csv`, `summary.json`, or checkpoint before retrying.
Do not interpret a partial run as evidence.

## 13. Reproducibility Checklist

For every thesis experiment, record or verify:

- Git commit hash;
- Slurm job ID and final exit code;
- job script and all arguments;
- dataset split file and subset seed;
- training seed;
- initialization and augmentation method;
- neighbor payload and checksum for guided methods;
- Python, PyTorch, TorchVision, CUDA driver, and GPU information;
- validation-selection rule;
- whether the test set was evaluated;
- output path containing `metrics.csv` and `summary.json`; and
- any deviation from the frozen protocol.

The Slurm scripts log most environment and configuration fields automatically.
See [`reproducibility.md`](reproducibility.md) for the full scientific protocol
and [`architecture.md`](architecture.md) for the training and artifact flow.

## 14. End a Session

Before disconnecting:

```bash
git status --short --branch
squeue -u "$USER"
```

Close the SSH or VS Code Remote-SSH connection, then deactivate WireGuard.
Queued and running jobs are unaffected. Reconnect later and use `squeue`,
`sacct`, and the saved job ID to resume monitoring.
