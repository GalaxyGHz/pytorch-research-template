# PyTorch research template

A native PyTorch training loop for research projects. Define your model, data and metrics in `src/`, then select them in a Hydra config. The trainer handles distributed training, gradient accumulation, mixed precision, validation and checkpointing.

## Set up the environment

Open a Conda-enabled terminal in the repository root. Create the environment once.

```bash
conda create -n research python=3.12 pip -y
conda activate research
```

Install PyTorch for your hardware first. This example uses the CUDA 13.0 build for NVIDIA GPUs on Windows or Linux. For CPU, macOS or a different CUDA version, replace the first command with the one from the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Check which device PyTorch can use. If you expect a GPU, confirm that the command prints its name before training.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

In a new terminal, run `conda activate research` to reuse the environment.

## Start a research project

1. Copy [config/mnist.yaml](config/mnist.yaml) to `config/baseline.yaml`. Set `name: baseline` and update the paths at the top.
2. Add your components under `src/`. Use [src/mnist.py](src/mnist.py) as a small example and point each `_target_` at your class or function, such as `src.tracking.Tracker`.
3. Set `train.checkpoint.monitor` to a validation metric and choose `mode: max` or `mode: min`. If `eval.metrics` is null, use `loss` and `min`.

The training loop expects these interfaces.

```python
inputs, targets = batch
outputs = model(inputs)
loss = criterion(outputs, targets)
metrics = evaluate(outputs, targets)  # Optional
```

The criterion can also return a dictionary of scalars with a required `loss` key. Return batch means for evaluation metrics. Distributed loaders need equal training batch counts per rank and non-overlapping validation samples.

## Run and resume

Use one process for a single GPU or CPU. Omit `--config-name=baseline` to run the included example.

```bash
torchrun --standalone --nproc-per-node=1 train.py --config-name=baseline
```

- **Resume** by repeating the command. The trainer restores `last.pt`, including optimizer and scheduler state. TensorBoard continues from the saved step.
- **Start fresh** by appending a new run name and any overrides, e.g. `name=small_lr train.optimizer.lr=0.0001`.
- **Restore a specific checkpoint** by appending `paths.resume=path/to/checkpoint.pt` to the original command.

Checkpoints live in `outputs/<name>/checkpoints/`. The trainer keeps two periodic snapshots and updates `best.pt` whenever the validation metric improves. Run `tensorboard --logdir outputs` in another terminal to compare runs.

## Start another training stage

Set `name: stage2` in `config/stage2.yaml`. The first run loads the baseline's raw weights with a fresh optimizer and schedule. Repeat the command to resume stage two.

```bash
torchrun --standalone --nproc-per-node=1 train.py --config-name=stage2 paths.pretrained=outputs/baseline/checkpoints/best.pt
```

## Distributed training

For multiple GPUs on one Linux machine, change `--nproc-per-node=1` to `--nproc-per-node=4` for four GPUs or `--nproc-per-node=gpu` for all visible GPUs. GPU DDP uses NCCL.

For two nodes, run the same command on each. Use a reachable hostname for `node0`, a unique rendezvous ID per job, and shared data and output directories.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --rdzv-backend=c10d --rdzv-endpoint=node0:29500 --rdzv-id=run01 --max-restarts=0 train.py --config-name=baseline name=run01
```

One iteration is one successful optimizer update. Effective batch size equals the per-process batch size multiplied by the number of processes and `train.accumulation_steps`.
