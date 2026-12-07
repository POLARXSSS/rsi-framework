#!/usr/bin/env bash
set -euo pipefail

phase="$1"
campaign="$2"

if [[ "$phase" == submit ]]; then
    archive="$3"
    project=$(cd "$(dirname "$0")" && pwd)
    if [[ "$#" -eq 4 ]]; then
        serve="$project/serve_qwen35_9b_5090.sh"
        checkpoint="$4"
    else
        serve="$4"
        checkpoint="$5"
    fi
    mkdir -- "$campaign"
    campaign=$(cd "$campaign" && pwd)
    cp -a -- "$project/rsi_framework" "$project/formal_polyglot.py" "$campaign/"
    cp -- "$project/formal_polyglot_slurm.sh" "$campaign/job.sh"
    cp -- "$serve" "$campaign/serve.sh"
    cd "$campaign"
    find rsi_framework -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > framework.sha
    sha256sum formal_polyglot.py job.sh serve.sh >> framework.sha
    python3 -B formal_polyglot.py prepare --directory "$campaign/results" --archive "$archive" \
        --model Qwen3.5-9B --model-revision "$checkpoint" > "$campaign/prepare.log"

    seeds=(17 29 53)
    search_jobs=()
    evaluation_jobs=()
    gpu_options=(--partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=46G)
    submit() {
        sbatch --parsable "$@" | cut -d ';' -f1
    }
    for seed in "${seeds[@]}"; do
        id=$(submit "${gpu_options[@]}" --time=1-02:00:00 --job-name="rsi-search-$seed" \
            --output="$campaign/search-$seed.slurm.log" --error="$campaign/search-$seed.slurm.log" \
            "$campaign/job.sh" search "$campaign" "$seed")
        printf 'search\t%s\t%s\n' "$seed" "$id" >> "$campaign/jobs.tsv"
        search_jobs+=("$id")
    done
    search_dependency=$(IFS=:; printf '%s' "${search_jobs[*]}")
    id=$(submit --partition=gpu --cpus-per-task=1 --mem=2G --time=00:30:00 --job-name=rsi-freeze \
        --dependency="afterok:$search_dependency" --output="$campaign/freeze.slurm.log" \
        --error="$campaign/freeze.slurm.log" "$campaign/job.sh" freeze "$campaign")
    printf 'freeze\t-\t%s\n' "$id" >> "$campaign/jobs.tsv"
    for seed in "${seeds[@]}"; do
        evaluation=$(submit "${gpu_options[@]}" --time=20:00:00 --job-name="rsi-holdout-$seed" \
            --dependency="afterok:$id" --output="$campaign/holdout-$seed.slurm.log" \
            --error="$campaign/holdout-$seed.slurm.log" "$campaign/job.sh" holdout "$campaign" "$seed")
        printf 'holdout\t%s\t%s\n' "$seed" "$evaluation" >> "$campaign/jobs.tsv"
        evaluation_jobs+=("$evaluation")
    done
    evaluation_dependency=$(IFS=:; printf '%s' "${evaluation_jobs[*]}")
    id=$(submit --partition=gpu --cpus-per-task=1 --mem=2G --time=00:30:00 --job-name=rsi-report \
        --dependency="afterok:$evaluation_dependency" --output="$campaign/report.slurm.log" \
        --error="$campaign/report.slurm.log" "$campaign/job.sh" report "$campaign")
    printf 'report\t-\t%s\n' "$id" >> "$campaign/jobs.tsv"
    cat "$campaign/jobs.tsv"
    exit
fi

cd "$campaign"
results="$campaign/results"
seed="${3:-}"
label="$phase${seed:+-$seed}"
server_pid=""
finish() {
    result=$?
    trap - EXIT
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf '%s\t%s\t%s\n' "$(date -Is)" "$result" "${SLURM_JOB_ID:-local}" >> "$campaign/$label.exit.tsv"
    exit "$result"
}
trap finish EXIT

case "$phase" in
    freeze|report)
        python3 -B formal_polyglot.py "$phase" --directory "$results" > "$campaign/$label.log"
        exit
        ;;
    search|holdout) ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac

readarray -t service < <(python3 -B - "$results/experiment.json" "$seed" <<'PY'
import json
import sys
from urllib.parse import urlsplit

data = json.load(open(sys.argv[1]))
endpoint = data["lineages"][sys.argv[2]]["endpoint"]
print(endpoint)
print(urlsplit(endpoint).port)
print(data["context_window"])
PY
)
endpoint="${service[0]}"
port="${service[1]}"
printf '%s\n' "${CUDA_VISIBLE_DEVICES:?Slurm did not assign a GPU}" > "$campaign/$label.gpu"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$campaign/$label.devices.csv"
started=$(date -Is)
RSI_CONTEXT_WINDOW="${service[2]}" bash "$campaign/serve.sh" "$port" >> "$campaign/$label.vllm.log" 2>&1 &
server_pid=$!
ready=""
for attempt in $(seq 1 150); do
    kill -0 "$server_pid" 2>/dev/null || break
    if curl -fsS --noproxy '*' --max-time 2 "$endpoint/models" -o "$campaign/$label.models.json" 2>/dev/null; then
        ready=yes
        break
    fi
    sleep 2
done
test "$ready" = yes
python3 -B - "$results/experiment.json" "$campaign/$label.models.json" <<'PY'
import json
import sys

experiment = json.load(open(sys.argv[1]))
models = json.load(open(sys.argv[2]))["data"]
if not any(item["id"] == experiment["model"] and item.get("max_model_len") == experiment["context_window"]
           for item in models):
    raise SystemExit("The served model or context window differs from the frozen experiment.")
PY
printf '%s\t%s\t%s\n' "$started" "$(date -Is)" "${SLURM_JOB_ID:-local}" >> "$campaign/$label.ready.tsv"
if [[ "$phase" == holdout ]]; then
    PYTHONUNBUFFERED=1 python3 -B formal_polyglot.py host-probes --directory "$results" --lineage "$seed" \
        >> "$campaign/host-probes-$seed.log" 2>&1
fi
PYTHONUNBUFFERED=1 python3 -B formal_polyglot.py "$phase" --directory "$results" --lineage "$seed" \
    >> "$campaign/$label.log" 2>&1
