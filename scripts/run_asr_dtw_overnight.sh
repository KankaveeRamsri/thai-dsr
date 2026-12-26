#!/bin/bash
# Whisper CER for the six DTW layers and the signal-processing baselines (docs/ablation_plan.md,
# Amendments 4, 5 and 8), in this order:
#   1. validation, severe        -> Stage 2 layer by the registered rule
#   2. test, severe              (primary)
#   3. test, mild and moderate   (secondary)
#   4. test, severe, baselines SP1, SP2, SP3 and SP2-voc (Amendment 7)
# Offline, CPU float32, resumable: run the same command again and finished clips are skipped.
# Keeps the Mac awake while running and puts it to sleep at the end (NO_SLEEP=1 to stay awake).
# --check only verifies that everything is in place. macOS / Bash 3.2.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
ROOT=$("$PY" -c "from src.utils.config import cv_data_root; print(cv_data_root())")
SYSTEMS=""
for nn in 03 06 09 12 18 24; do SYSTEMS="$SYSTEMS mapper_dtw_norm_layer$nn"; done
BASELINES="SP1 SP2 SP3 SP2-voc"
VAL="$ROOT/eval/val_severe" TEST="$ROOT/eval/test_full" SP_TEST="$ROOT/eval/sp_baseline_test"
LOG="$ROOT/logs/asr_dtw.log" LOCK="$ROOT/logs/asr_dtw.lock"
die() { echo "ERROR: $*" >&2; exit 1; }

for system in $SYSTEMS; do
  for want in "$VAL:305" "$TEST:924"; do
    dir="${want%:*}/$system/audio"
    have=$(find "$dir" -name '*.wav' 2>/dev/null | wc -l | tr -d ' ')
    [ "$have" = "${want##*:}" ] || die "$dir has $have wav files, expected ${want##*:}"
  done
done
for system in $BASELINES; do
  have=$(find "$SP_TEST/$system/audio" -name '*_severe.wav' 2>/dev/null | wc -l | tr -d ' ')
  [ "$have" = 308 ] || die "$SP_TEST/$system/audio has $have severe wav files, expected 308"
done
"$PY" -c "
from huggingface_hub import snapshot_download
from src.evaluation.asr import ASR_MODEL_ID, ASR_REVISION
snapshot_download(ASR_MODEL_ID, revision=ASR_REVISION, local_files_only=True, allow_patterns=['*.json'])" ||
  die "Whisper is not in the local cache"
if pmset -g batt | grep -q "Battery Power"; then
  [ "${1:-}" = "--check" ] && echo "note: on battery; the run itself needs the charger" ||
    die "on battery: plug the charger in first"
fi
[ "${1:-}" = "--check" ] && { echo "ready: 6 layers, val 305 severe, test 924 clips each; 4 baselines, test 308 severe each"; exit 0; }

if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then die "already running (pid $(cat "$LOCK"))"; fi
echo $$ > "$LOCK"
finish() {
  code=$?
  rm -f "$LOCK"
  echo "===== $(date '+%F %T') finished, exit code $code" | tee -a "$LOG"
  sync
  [ "$code" -eq 130 ] || [ -n "${NO_SLEEP:-}" ] || pmset sleepnow
}
trap finish EXIT
trap 'exit 130' INT TERM
caffeinate -i -m -w $$ &

block() {
  echo "===== $(date '+%F %T') $1" | tee -a "$LOG"; shift
  "$PY" scripts/evaluate_asr.py "$@" 2>&1 | tee -a "$LOG"
}
block "1/4 validation severe" --systems $SYSTEMS --split val --severities severe --audio-dir "$VAL" --eval-dir "$VAL"
"$PY" scripts/select_stage2_layer.py 2>&1 | tee -a "$LOG"
block "2/4 test severe" --systems $SYSTEMS --split test --severities severe
block "3/4 test mild and moderate" --systems $SYSTEMS --split test --severities mild moderate
block "4/4 test severe, signal-processing baselines" --systems $BASELINES --split test --severities severe --audio-dir "$SP_TEST" --eval-dir "$SP_TEST"
