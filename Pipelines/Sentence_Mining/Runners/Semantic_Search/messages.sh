#!/usr/bin/env bash

cd '/work/MatiasKokholmAppel#3073/RP_ACT' || exit 1
set -euo pipefail

echo "In the beginning there were darkness!"
dataset='/work/RP_act/ACT/Data/Clean_Combine/message_data_without_advisors.parquet'
log_dir='Pipelines/Sentence_Mining/Logs'
mkdir -p "$log_dir"

timestamp=$(TZ=Europe/Copenhagen date '+%y-%m-%d-%H:%M')
log_base="$log_dir/sematic_search_msg_$timestamp"
log_file="$log_base.log"

if ! (set -o noclobber; : > "$log_file") 2>/dev/null; then
    log_file=$(mktemp --suffix=.log "$log_base.XXXXXX")
fi

exec uv run --no-sync python3 Pipelines/Sentence_Mining/Functions/semantic_search.py \
    --dataset "$dataset" \
    --mode symmetric \
    --log-file "$log_file"