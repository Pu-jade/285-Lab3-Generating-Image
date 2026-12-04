# Histopathology Diffusion

A small DDPM for generating 64 x 64 histopathology images. Tested with Python 3.13.

Install with `python -m pip install -r requirements.txt`. Download the
[dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final) and put the
5,179 PNGs directly in `data/Histopathology/`.

```bash
python run.py train
python run.py sample results/epoch30.pt --out results_30
python run.py sample results/model.pt --out results_60
python run.py eval --out results_30
python run.py eval --out results_60
```

Training saves the epoch-30 and final checkpoints and the training loss as CSV and PNG. Use
`python run.py train --resume` to continue an interrupted run. Sampling makes
2,500 PNGs and a preview grid per checkpoint.

Evaluation follows the [PyTorch-Ignite example](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/)
and saves `metrics.json`. It downloads the Inception weights the first time.
To score the two real-image groups in the report, run
`python run.py eval --real-baseline --out results`.
