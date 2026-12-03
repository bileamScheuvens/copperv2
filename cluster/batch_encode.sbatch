#!/bin/bash

#SBATCH -J batch_encode # Job name
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16          # Number of CPU cores per task
#SBATCH --nodes=1                  # Ensure that all cores are on the same machine with nodes=1
#SBATCH --partition=2080-galvani   # Which partition will run your job
#SBATCH --time=1-00:00             # Allowed runtime in D-HH:MM
#SBATCH --gres=gpu:1               # (optional) Requesting type and number of GPUs
#SBATCH --mem=25G                  # Total memory pool for all cores (see also --mem-per-cpu); exceeding this number will cause your job to fail.
#SBATCH --output=logs/batch_encode-%j.out       # File to which STDOUT will be written - make sure this is not on $HOME
#SBATCH --error=logs/batch_encode-%j.err        # File to which STDERR will be written - make sure this is not on $HOME
#SBATCH --mail-type=FAIL            # Type of email notification- BEGIN,END,FAIL,ALL
#SBATCH --mail-user=bileam.scheuvens@student.uni-tuebingen.de   # Email to which notifications will be sent

# Diagnostic and Analysis Phase - please leave these in.
scontrol show job $SLURM_JOB_ID
pwd

# Setup Phase
# add possibly other setup code here, e.g.
# - copy singularity images or datasets to local on-compute-node storage like /scratch_local
# - loads virtual envs, like with anaconda
# - set environment variables
# - determine commandline arguments for `srun` calls

# Compute Phase

cd "$SLURM_SUBMIT_DIR"

set -a
source .env
set +a
source .venv/bin/activate

TARGETS=(abstracts population intervention comparator outcome)
TARGET=${TARGETS[$SLURM_ARRAY_TASK_ID]}

srun python -m pre_encode --model=E5 --target="$TARGET"
