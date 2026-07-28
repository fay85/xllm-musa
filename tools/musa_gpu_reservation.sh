#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESERVATION_PROGRAM="${SCRIPT_DIR}/musa_gpu_reservation.py"
STATE_DIR="/tmp/xllm_musa_gpu_reservation_${UID}"
PID_FILE="${STATE_DIR}/reservation.pid"
LOG_FILE="${STATE_DIR}/reservation.log"

usage() {
  echo "Usage: $0 {start|foreground|stop|restart|status} [physical-devices] [reserve-gib]"
  echo "Example: $0 start 4,5,6,7 70"
}

reservation_pid() {
  if [[ -f "${PID_FILE}" ]]; then
    tr -d '[:space:]' < "${PID_FILE}"
  fi
}

is_running() {
  local pid
  pid="$(reservation_pid)"
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1

  # A foreground reservation launched through an exec/PTY namespace can have
  # a small PID (for example 2).  Once that session exits, the same PID may
  # refer to the container init process, so kill -0 alone produces a stale
  # RUNNING result while no GPU memory is held.  Verify the live process is
  # actually this reservation program before trusting the pid file.
  local cmdline
  cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
  [[ "${cmdline}" == *"musa_gpu_reservation.py"* ]]
}

show_status() {
  local pid
  pid="$(reservation_pid)"
  if is_running; then
    echo "RUNNING pid=${pid} log=${LOG_FILE}"
  else
    echo "STOPPED log=${LOG_FILE}"
  fi
  if [[ -f "${LOG_FILE}" ]]; then
    tail -n 12 "${LOG_FILE}"
  fi
}

start_reservation() {
  local physical_devices="${1:-4,5,6,7}"
  local reserve_gib="${2:-70}"
  if is_running; then
    echo "Reservation is already running."
    show_status
    return 0
  fi

  mkdir -p "${STATE_DIR}"
  : > "${LOG_FILE}"
  nohup python3 "${RESERVATION_PROGRAM}" \
    --physical-devices "${physical_devices}" \
    --reserve-gib "${reserve_gib}" \
    > "${LOG_FILE}" 2>&1 < /dev/null &
  local pid=$!
  echo "${pid}" > "${PID_FILE}"

  local attempt
  for attempt in $(seq 1 120); do
    if grep -q '^READY ' "${LOG_FILE}"; then
      show_status
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "Reservation process exited during startup."
      show_status
      return 1
    fi
    sleep 1
  done

  echo "Reservation did not become ready within 120 seconds."
  show_status
  return 1
}

run_foreground() {
  local physical_devices="${1:-4,5,6,7}"
  local reserve_gib="${2:-70}"
  if is_running; then
    echo "Reservation is already running."
    show_status
    return 0
  fi

  mkdir -p "${STATE_DIR}"
  : > "${LOG_FILE}"
  echo "${BASHPID}" > "${PID_FILE}"
  exec python3 "${RESERVATION_PROGRAM}" \
    --physical-devices "${physical_devices}" \
    --reserve-gib "${reserve_gib}" \
    >> "${LOG_FILE}" 2>&1
}

stop_reservation() {
  local pid
  pid="$(reservation_pid)"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    echo "Reservation is not running."
    return 0
  fi

  kill "${pid}"
  local attempt
  for attempt in $(seq 1 30); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "Reservation stopped and GPU memory released."
      return 0
    fi
    sleep 1
  done

  echo "Reservation did not exit after 30 seconds; sending SIGKILL."
  kill -KILL "${pid}"
}

main() {
  local action="${1:-}"
  case "${action}" in
    start)
      start_reservation "${2:-4,5,6,7}" "${3:-70}"
      ;;
    foreground)
      run_foreground "${2:-4,5,6,7}" "${3:-70}"
      ;;
    stop)
      stop_reservation
      ;;
    restart)
      stop_reservation
      start_reservation "${2:-4,5,6,7}" "${3:-70}"
      ;;
    status)
      show_status
      ;;
    *)
      usage
      return 2
      ;;
  esac
}

main "$@"
