#!/bin/bash
#SBATCH -J mini-ds-2n
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH -t 00:30:00
module purge
module load gcc/12.2.0 cuda/12.1 openmpi/4.1.5 anaconda/2024.02
conda activate mini-ds
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR
export MASTER_PORT=29500
srun --mpi=pmix_v3 bash -c '
torchrun --nnodes=${SLURM_JOB_NUM_NODES}                  --nproc_per_node=${SLURM_GPUS_PER_NODE}                  --rdzv_backend=c10d                  --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}                  train_ddp.py'
