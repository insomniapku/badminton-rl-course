#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ${2:-} != "" && ${2:-} != "--smoke" ]]; then
    echo "Usage: bash training/train_selfplay.sh TRAIN_CHECKOUT [--smoke]" >&2
    exit 2
fi

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
train=$(cd -- "$1" && pwd)
device=${DEVICE:-cuda:0}
kit_args=()
if [[ -n ${ISAACSIM_ASSET_ROOT:-} ]]; then
    asset_root=$(cd -- "$ISAACSIM_ASSET_ROOT" && pwd)
    if [[ $asset_root =~ [[:space:]] || ! -f $asset_root/Isaac/Environments/Grid/default_environment.usd ]]; then
        echo "ISAACSIM_ASSET_ROOT must be a path without spaces containing Isaac/Environments/Grid/default_environment.usd" >&2
        exit 2
    fi
    kit_args=(--kit_args "--/persistent/isaac/asset_root/cloud=$asset_root --/persistent/isaac/asset_root/default=$asset_root")
fi
mode=full
courts=(1024 1024 1024 1024 512)
iterations=(500 240 180 260 56)
selected=(499 738 917 1000 1055)
if [[ ${2:-} == "--smoke" ]]; then
    mode=smoke
    courts=(4 4 4 4 4)
    iterations=(2 2 2 2 2)
    selected=(1 2 3 4 5)
fi

experiment="selfplay_${mode}_$(date -u +%Y%m%dT%H%M%S)_$$"
cd -- "$train"
mkdir -p "$project/local"
checkpoint=

run_stage() {
    local recipe=$1 index=$2 interval=$3 seed=$4
    shift 4
    local -a resume=()
    if [[ -n $checkpoint ]]; then
        resume=(--resume --checkpoint "$checkpoint")
    fi
    python scripts/rsl_rl/train.py --headless --plain-floor --device "$device" \
        --recipe "$recipe" --num_envs "${courts[index]}" --max_iterations "${iterations[index]}" \
        --save_interval "$interval" --seed "$seed" --experiment_name "$experiment" --run_name "$recipe" \
        "${kit_args[@]}" "${resume[@]}" "$@"
    local -a runs=("$train/logs/rsl_rl/$experiment/"*"_$recipe/model_${selected[index]}.pt")
    if (( ${#runs[@]} != 1 )) || [[ ! -s ${runs[0]} ]]; then
        echo "Expected exactly one $recipe checkpoint model_${selected[index]}.pt under logs/rsl_rl/$experiment" >&2
        return 1
    fi
    checkpoint=${runs[0]}
    printf 'Selected checkpoint: %s\n' "$checkpoint"
}

run_stage baseline 0 100 42
run_stage shaped 1 60 42
run_stage stroke 2 45 42
run_stage serve_recovery 3 40 121
run_stage serve_recovery_match 4 20 431 \
    --stance-profile "$project/configs/stance_1055.json" --resume-noise-scale 0.68

output="$project/local/stance_1055.pt"
if [[ $mode == smoke ]]; then
    output="$project/local/stance_smoke.pt"
fi
python "$project/scripts/export_course_policy.py" export "$checkpoint" "$output"
