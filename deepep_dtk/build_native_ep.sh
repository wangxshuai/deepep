#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
hipcc -std=c++17 -O3 -shared -fPIC -x hip native_ep.hip -o libdeepep_dtk_native.so
