#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
LOG_FILE="${BUILD_DIR}/combined_router_neuron.log"
KEEP_RUNNING="${KEEP_RUNNING:-0}"
BENCHMARK="${BENCHMARK:-0}"
STATS_INTERVAL_MS="${STATS_INTERVAL_MS:-1000}"
PING_FLOOD="${PING_FLOOD:-0}"

if [[ ! -x "${BUILD_DIR}/bin/main" ]]; then
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}"
  cmake --build "${BUILD_DIR}" -j
fi

python3 "${REPO_ROOT}/scripts/build_combined_router_neuron.py"

sudo bash "${SCRIPT_DIR}/router.sh"

sudo ip netns exec R1 sysctl -qw net.ipv6.conf.all.disable_ipv6=1 || true
sudo ip netns exec R2 sysctl -qw net.ipv6.conf.all.disable_ipv6=1 || true
sudo ip netns exec R3 sysctl -qw net.ipv6.conf.all.disable_ipv6=1 || true

sudo rm -f "${LOG_FILE}"
touch "${LOG_FILE}"
MAIN_ARGS=(
  -ifconf "${REPO_ROOT}/sw-src/conf/router.yml"
)

if [[ "${BENCHMARK}" == "1" ]]; then
  MAIN_ARGS+=(
    -benchmark=true
    -packet_dump=false
    -stats_interval_ms="${STATS_INTERVAL_MS}"
    -minloglevel=2
    -logtostderr=0
  )
else
  MAIN_ARGS+=(
    -logtostderr=1
  )
fi

sudo ip netns exec R2 "${BUILD_DIR}/bin/main" "${MAIN_ARGS[@]}" > "${LOG_FILE}" 2>&1 &
MAIN_PID=$!

cleanup() {
  if [[ "${KEEP_RUNNING}" != "1" ]]; then
    sudo kill "${MAIN_PID}" >/dev/null 2>&1 || true
    wait "${MAIN_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

for _ in $(seq 1 50); do
  if sudo ip netns exec R2 ss -ltnp | grep -q 50051; then
    break
  fi
  sleep 0.1
done

sudo ip netns exec R2 ss -ltnp | grep 50051

sudo ip netns exec R2 "${BUILD_DIR}/bin/ctrl_init_dataplane" \
  "${BUILD_DIR}/combined_router_neuron.json"

sudo ip netns exec R2 "${BUILD_DIR}/bin/ctrl_mod_table" \
  "${REPO_ROOT}/sw-src/controller/router_r1_to_r3.json"

sudo ip netns exec R2 "${BUILD_DIR}/bin/ctrl_mod_table" \
  "${REPO_ROOT}/sw-src/controller/router_r3_to_r1.json"

if [[ "${PING_FLOOD}" == "1" ]]; then
  sudo ip netns exec R1 ping 10.0.2.50 -f -c "${PING_COUNT:-10000}"
  sudo ip netns exec R3 ping 10.0.1.50 -f -c "${PING_COUNT:-10000}"
else
  sudo ip netns exec R1 ping 10.0.2.50 -c "${PING_COUNT:-4}"
  sudo ip netns exec R3 ping 10.0.1.50 -c "${PING_COUNT:-4}"
fi

echo "Dataplane log: ${LOG_FILE}"
if [[ "${BENCHMARK}" == "1" ]]; then
  grep -a "BENCH" "${LOG_FILE}" || true
fi
if [[ "${KEEP_RUNNING}" == "1" ]]; then
  echo "main is still running with pid ${MAIN_PID}"
fi
