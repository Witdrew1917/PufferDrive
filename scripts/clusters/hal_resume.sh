#!/bin/bash
#
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 32
#SBATCH --gres=gpu:1
#SBATCH --mem 100G
#SBATCH --time 3-00:00:00
#SBATCH --output /workspaces/%u/logs/pufferdrive/%j.out
#SBATCH --partition zprodlow
#SBATCH --job-name=zpufferdrive-resume
#SBATCH --reservation=ctps2
#
# Usage: scripts/clusters/hal_resume.sh <entity/project/run_id | wandb run URL> [--train.total-timesteps=... ...]
# Resumes weights, optimizer, step/epoch, LR schedule and config from the run's latest checkpoint
# (local experiments dir first, then the wandb checkpoint artifact) and continues logging to the same wandb run.
#

source scripts/clusters/_git_state.sh || exit 1
zpuffer_submit_with_snapshot "$0" "$@"
zpuffer_snapshot || exit 1

NUM_GPUS=${NUM_GPUS:-1}

scripts/clusters/_hal.sh resume "$@"

#
#EOF
