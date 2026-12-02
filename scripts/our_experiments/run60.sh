#!/bin/bash
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-$REPO_DIR/logs/console60}"
COMMON="user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=60"

cd "$REPO_DIR"
mkdir -p "$LOG_DIR"

run() {
  name=$1; shift
  echo "START $name $(date)" >> "$LOG_DIR/status.txt"
  "$PYTHON" -m emg2qwerty.train $COMMON "$@" > "$LOG_DIR/$name.log" 2>&1
  echo "END $name exit=$? $(date)" >> "$LOG_DIR/status.txt"
}

run bigru_h360_60  model=gru_ctc module.hidden_size=360 module.bidirectional=true
run tds_60         model=tds_conv_ctc
run convgru_60     model=conv_gru_ctc
run gru_h616_60    model=gru_ctc module.hidden_size=616
run lstm_h520_60   model=gru_ctc module.hidden_size=520 module.rnn_type=lstm
run transformer_60 model=transformer_ctc
