# Part A: encoder comparison (60 epochs)

All six models are trained on subject 89335547 with the provided splits in `config/user/single_user.yaml`, seed 1501, Adam (lr 1e-3), batch size 32 and 60 epochs. Models are selected on validation CER, and the test session is scored once at the best-validation checkpoint.

## Our code

| File | Contents |
|---|---|
| `emg2qwerty/modules.py` | `RecurrentEncoder`, `ConvRecurrentEncoder`, `ChunkedTransformerEncoder` |
| `emg2qwerty/lightning.py` | `RecurrentCTCModule`, `EncoderCTCModule` |
| `config/model/gru_ctc.yaml`, `conv_gru_ctc.yaml`, `transformer_ctc.yaml` | Model configs |
| `scripts/our_experiments/run60.sh` | Trains the six models |
| `scripts/our_experiments/summarize_run60.py` | Builds the results table and training curves from the logs |

## Setup

Follow the environment and dataset setup in the repository README, with the subject 89335547 data in `data/`.

## Train

```shell
bash scripts/our_experiments/run60.sh
```

| Model | Overrides added to `user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=60` |
|---|---|
| bi-GRU | `model=gru_ctc module.hidden_size=360 module.bidirectional=true` |
| TDS baseline | `model=tds_conv_ctc` |
| CNN+GRU | `model=conv_gru_ctc` |
| GRU | `model=gru_ctc module.hidden_size=616` |
| LSTM | `model=gru_ctc module.hidden_size=520 module.rnn_type=lstm` |
| Transformer | `model=transformer_ctc` |

Training output goes to `logs/<date>/<time>/` and the console logs to `logs/console60/`.

## Summarize

```shell
python scripts/our_experiments/summarize_run60.py
```

This writes `results/results60.csv` (validation and test CER, SER, IER and DER at the best checkpoint), `results/curves60.csv` and `results/curves60.png` (per-epoch validation CER and loss). Use `--runs`, `--console` and `--out` to point at other folders.

## Results (CER %, best-validation checkpoint)

| Model | Val | Test |
|---|---|---|
| bi-GRU | 18.23 | 20.06 |
| CNN+GRU | 18.83 | 21.40 |
| TDS baseline | 19.54 | 22.09 |
| LSTM | 23.11 | 23.04 |
| GRU | 24.21 | 30.30 |
| Transformer | 25.28 | 27.75 |

Each model was trained once, so rerunning can change the numbers slightly.
