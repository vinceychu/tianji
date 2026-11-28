#!/usr/bin/env bash
# Keeps self-play datagen running on this host. Driven by ~/chess/datagen.conf:
#   NET=<path to .tjnn>  GEN=<name, e.g. gen4>  THREADS=<n>  NODES=<soft nodes>  ENABLED=1
# Run from cron: @reboot and */10 * * * *. Idempotent: does nothing if datagen is already running.
set -u
CONF=$HOME/chess/datagen.conf
[ -f "$CONF" ] || exit 0
# shellcheck disable=SC1090
. "$CONF"
[ "${ENABLED:-0}" = 1 ] || exit 0
BIN=$HOME/chess/bin/tianji-dg
if pgrep -x tianji-dg >/dev/null; then exit 0; fi
# Don't start while a training run or SPSA is using this host.
if pgrep -x tj-train >/dev/null; then exit 0; fi
mkdir -p "$HOME/chess/data/$GEN"
SEED=$(( $(date +%s%N) % 4000000000 ^ $(hostname | cksum | cut -d' ' -f1) ))
TIANJI_EVALFILE=$NET nohup setsid nice -n 5 "$BIN" datagen "$HOME/chess/data/$GEN" "$THREADS" 1000000 "${NODES:-5000}" "$SEED" \
  >> "$HOME/chess/data/$GEN-$(hostname).log" 2>&1 < /dev/null &
echo "$(date -Is) started datagen $GEN net=$NET threads=$THREADS" >> "$HOME/chess/watchdog.log"
