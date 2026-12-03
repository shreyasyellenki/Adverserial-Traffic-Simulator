#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Run the Flow Matching guidance comparison from the CTG runtime root.

Usage:
  bash scripts/run_fm_guidance_ablation.sh CONFIG CHECKPOINT_DIR OUTPUT_DIR [CASE ...]

Cases: baseline, exclude-guided, time-aligned, both, guided-weight-30.
With no cases specified, runs all five.
PYTHON_BIN defaults to .venv/bin/python. POLICY_CKPT_KEY defaults to end.ckpt.
EGO_PATH_COST_WEIGHT defaults to 2.0. Each case uses rollout seed 0.
EOF
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# < 3 )); then
    usage >&2
    exit 2
fi

config=$1
checkpoint_dir=$2
output_dir=$3
shift 3
if (( $# == 0 )); then
    set -- baseline exclude-guided time-aligned both guided-weight-30
fi

python_bin=${PYTHON_BIN:-.venv/bin/python}
checkpoint_key=${POLICY_CKPT_KEY:-end.ckpt}
if [[ ! -r "$config" || ! -r "$checkpoint_dir/config.json" ]]; then
    printf 'Need a readable rollout config and checkpoint-directory config.json.\n' >&2
    exit 2
fi
if [[ ! -f third_party/CTG/scripts/scene_editor.py ]]; then
    printf 'Run this from the CTG runtime root with third_party/CTG installed.\n' >&2
    exit 2
fi

for variant in "$@"; do
    case "$variant" in
        baseline|exclude-guided|time-aligned|both|guided-weight-30) ;;
        *) printf 'Unknown case %s\n' "$variant" >&2; exit 2 ;;
    esac
    if [[ -e "$output_dir/$variant" ]]; then
        printf 'Case output already exists at %s\n' "$output_dir/$variant" >&2
        exit 2
    fi
done

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export EGO_PATH_COST_WEIGHT="${EGO_PATH_COST_WEIGHT:-2.0}"
mkdir -p "$output_dir"
for variant in "$@"; do
    flags=(--flow)
    case "$variant" in
        exclude-guided) flags+=(--exclude-guided-from-collision) ;;
        time-aligned) flags+=(--time-aligned-ego-path) ;;
        both) flags+=(--exclude-guided-from-collision --time-aligned-ego-path) ;;
        guided-weight-30) flags+=(--guided-collision-weight 30) ;;
    esac
    case_dir="$output_dir/$variant"
    mkdir "$case_dir"
    printf 'Running %s (weight %s)\n' "$variant" "$EGO_PATH_COST_WEIGHT"
    "$python_bin" -u scripts/run_ctg_guidance.py "${flags[@]}" \
        --config_file "$config" --results_root_dir "$case_dir" \
        --policy_ckpt_dir "$checkpoint_dir" --policy_ckpt_key "$checkpoint_key" \
        --num_scenes_per_batch 1 --env trajdata --registered_name trajdata_nusc_diff \
        --seed 0 > "$case_dir/rollout.log" 2>&1
    stats_files=("$case_dir"/*/stats.json)
    if [[ ${#stats_files[@]} != 1 || ! -s "${stats_files[0]}" ||
          ! -s "${stats_files[0]%/*}/data.hdf5" ]]; then
        printf 'Missing rollout output for %s. See %s/rollout.log.\n' "$variant" "$case_dir" >&2
        exit 1
    fi
    touch "$case_dir/completed"
done
