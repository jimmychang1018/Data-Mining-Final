#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p data/WADI
if [[ ! -f data/CCM_TAD.zip ]]; then
    curl --fail --location --retry 3 --connect-timeout 20 --max-time 600 \
        https://usf.box.com/shared/static/rov7qj1234o6yxzgnj41mpj0560bvtqe.zip \
        --output data/CCM_TAD.zip
fi
checksum="$(sha256sum data/CCM_TAD.zip)"
[[ "${checksum%% *}" == 0ae09c00131baea4173532dc0afc50d1dd779ce7835337afded2930c193c4111 ]] || {
    echo 'CCM_TAD.zip checksum mismatch; existing archive preserved.' >&2; exit 1;
}
# Extract only data, never executable code or pickle objects from the archive.
unzip -n data/CCM_TAD.zip 'WADI/WADI_14days.csv' 'WADI/WADI_attackdata.csv' \
    'WADI/Attack_label.csv' 'WADI/WADI_attacklabels.csv' -d data
