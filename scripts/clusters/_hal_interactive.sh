#!/bin/bash

CONTAINER="/staging/agp/containers/spicy_cuda12.2_261206.sif"
SPICY_DATASET_ROOT="/open_datasets/waymo/data/gpudrive/spicy_bins"
ZBIN_DATASET_ROOT="/open_datasets/waymo/data/gpudrive/bin"
OUTPUT_DIR="/staging/agp/projects/pufferdrive/experiments"

NUPLAN_DATA_ROOT="/open_datasets/nuplan/data/dataset"
NUPLAN_MAPS_ROOT="/open_datasets/nuplan/data/dataset/maps"
NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
NUPLAN_EXP_ROOT="/staging/agp/projects/pufferdrive/nuplan"
NUPLAN_DEVKIT_ROOT="/nuplan"
TUPLAN_GARAGE_ROOT="/tuplan"
INTERPLAN_ROOT="/interPlan"

output_dir=$OUTPUT_DIR
mkdir -p "$output_dir"
mkdir -p "$NUPLAN_EXP_ROOT"

singularity exec --nv \
  --bind "$PWD":/workspace \
  --bind "$ZBIN_DATASET_ROOT":/zbin \
  --bind "$SPICY_DATASET_ROOT":/spicy \
  --bind "$output_dir":/workspace/experiments \
  --bind "$NUPLAN_DATA_ROOT":"$NUPLAN_DATA_ROOT" \
  --bind /staging:/staging \
  --bind /workspaces:/workspaces \
  --bind /open_datasets:/open_datasets \
  --env NUPLAN_DATA_ROOT="$NUPLAN_DATA_ROOT" \
  --env NUPLAN_MAPS_ROOT="$NUPLAN_MAPS_ROOT" \
  --env NUPLAN_MAP_VERSION="$NUPLAN_MAP_VERSION" \
  --env NUPLAN_EXP_ROOT="$NUPLAN_EXP_ROOT" \
  --env NUPLAN_DEVKIT_ROOT="$NUPLAN_DEVKIT_ROOT" \
  --env TUPLAN_GARAGE_ROOT="$TUPLAN_GARAGE_ROOT" \
  --env INTERPLAN_ROOT="$INTERPLAN_ROOT" \
  --pwd /workspace \
  "$CONTAINER" \
  bash -c "exec bash"
