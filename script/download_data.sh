#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-$PROJECT_DIR/data/SWaT}"
SOURCE_URL="https://raw.githubusercontent.com/yuesuoqingqiu/SensitiveHUE/master/data/SWaT"
mkdir -p "$DATA_DIR"

download() {
    local name="$1" expected="$2" actual temp_dir
    if [[ -f "$DATA_DIR/$name" ]]; then
        actual="$(sha256sum "$DATA_DIR/$name")"
        [[ "${actual%% *}" == "$expected" ]] || {
            echo "Checksum mismatch: $DATA_DIR/$name (existing file kept)" >&2
            return 1
        }
        echo "Verified cached $name"
        return
    fi
    temp_dir="$(mktemp -d "$DATA_DIR/download.XXXXXX")"
    curl --fail --location --retry 3 --connect-timeout 20 --max-time 300 \
        "$SOURCE_URL/$name" --output "$temp_dir/$name"
    actual="$(sha256sum "$temp_dir/$name")"
    [[ "${actual%% *}" == "$expected" ]] || {
        echo "Source checksum changed; inspect $temp_dir/$name before using it." >&2
        return 1
    }
    mv -- "$temp_dir/$name" "$DATA_DIR/$name"
    rmdir -- "$temp_dir"
    echo "Downloaded and verified $name"
}

download train.npy 318ecf7f94e406af8ef1f19f0a01d379419a71ad19f42f37c9dc9cb4fd525da8
download test.npz c82a35df295c620b514d8376f7bf73e9b2364ba1ec56b750ae3c13964c15c457
