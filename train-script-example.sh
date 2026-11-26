#!/bin/bash -l

# REPLACE < > PLACEHOLDERS

#SBATCH --cluster=ub-hpc
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --job-name=glucoagent
#SBATCH --output=<PROJECT_DIR>/logs/%x_%j.out
#SBATCH --error=<PROJECT_DIR>/logs/%x_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|H100"
#SBATCH --mail-user=<UBIT>@buffalo.edu
#SBATCH --mail-type=END,FAIL

NOTEBOOK="${1:?usage: sbatch train-script.sh <notebook>}"
PROJ="<PROJECT_DIR>"                          # e.g. /projects/academic/courses/<course>/<ubit>
SIF="$PROJ/containers/<CONTAINER>.sif"        # Apptainer image with Python 3.12
VENV="$PROJ/envs/<VENV_NAME>"                 # venv created inside that container

cd "$SLURM_SUBMIT_DIR"

export APPTAINER_CACHEDIR="$PROJ/cache"

NV=""
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    NV="--nv"
fi

RUN="apptainer exec $NV -B $PROJ $SIF"

mkdir -p results

echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $(hostname)"
echo "Workdir:   $(pwd)"
echo "Started:   $(date)"
echo "GPU flag:  ${NV:-none}"
$RUN "$VENV/bin/python" --version
$RUN "$VENV/bin/python" -c "import torch; print('Torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())" \
    2>/dev/null || echo "torch not installed"
$RUN "$VENV/bin/python" -c "import torch; print('GPU:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), '| Arch list:', torch.cuda.get_arch_list())" \
    2>/dev/null || echo "no GPU visible to torch"

$RUN "$VENV/bin/jupyter" nbconvert --to notebook --execute "$NOTEBOOK" \
    --output-dir results \
    --output "${NOTEBOOK%.ipynb}_executed_${SLURM_JOB_ID}" \
    --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3

echo "Finished:  $(date)"
