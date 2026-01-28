# Slight (paper code)

## Contents
- `run_slight.py`: main training/evaluation entry point.
- `models/`: Slight agent + minimal embedding and Q-network code.
- `utils/`: pipeline, generator, updater, and environment glue.
- `data/`: traffic datasets (Hangzhou, Jinan, NY, etc.).
- `env.yml`: conda environment spec used during development.

## Requirements
- Python 3.8+ (matches `env.yml`)
- PyTorch
- CityFlow runtime (needed by `utils/cityflow_env.py`)

## Quick start
From this folder:

```bash
python run_slight.py --dataset ny
```

Other datasets:

```bash
python run_slight.py --dataset hangzhou
python run_slight.py --dataset jinan
python run_slight.py --dataset custom
```

## Key options
- `--num-skills`: number of skills (default: 4)
- `--meta-freq`: meta-controller frequency (default: 10)
- `--cvae-latent`: CVAE latent dim (default: 16)
- `--lstm-hidden`, `--lstm-layers`, `--lstm-dropout`: LSTM settings
- `--cvae-hidden`, `--cvae-lr`, `--cvae-kl`: CVAE settings
- `--multi-process` / `--single-process`: multiprocessing behavior

Example:

```bash
python run_slight.py --dataset ny --num-skills 4 --meta-freq 10 \
  --cvae-latent 16 --lstm-hidden 128 --cvae-hidden 128
```

## Output
Runs write to:
- `model/<memo>/...` (checkpoints)
- `records/<memo>/...` (logs and configs)
- `errors/<memo>/...` (if any)

The `--memo` flag controls the experiment subfolder name.

