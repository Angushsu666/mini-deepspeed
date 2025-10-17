#!/bin/bash
#SBATCH -J mini-ds-1n
#SBATCH -A <account>
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH -t 00:20:00
module purge
module load gcc/12.2.0 cuda/12.1 openmpi/4.1.5 anaconda/2024.02
conda activate mini-ds
torchrun --standalone --nproc_per_node=${SLURM_GPUS_PER_NODE} train_ddp.py
