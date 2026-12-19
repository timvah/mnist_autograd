# MNIST Autograd

A from-scratch scalar autograd engine (based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd)) used to train a multi-layer perceptron on downsampled MNIST handwritten digits using only pure Python.

## Features

- **Scalar Autograd Engine (`micrograd/engine.py`)**: Reverse-mode automatic differentiation over `Value` nodes, extended with `exp()` and `log()` for softmax and cross-entropy loss.
- **Neural Network Primitives (`micrograd/nn.py`)**: `Module`, `Neuron`, `Layer`, and `MLP` classes.
- **Pure-Python MNIST Loader (`inspect_mnist.py`)**: Parses raw IDX (`idx3-ubyte` / `idx1-ubyte`) files, downsamples 28×28 images to 14×14 or 7×7, prints ASCII previews, and exports sample JPGs.
- **Training Pipeline (`model.py`)**: Trains a `196 → 14 → 10` MLP (2,908 parameters) on 14×14 downsampled MNIST digits using mini-batch SGD, weight decay, learning rate decay, softmax, and cross-entropy loss (reaching ~84% test accuracy on a 800/200 train/test split over 10 epochs).

## Project Structure

```text
.
├── micrograd/
│   ├── __init__.py
│   ├── engine.py        # Scalar Value class with reverse-mode autograd (+ exp, log)
│   └── nn.py            # Neuron, Layer, MLP modules
├── inspect_mnist.py     # MNIST IDX parser, downsampler, ASCII & JPG previewer
├── model.py             # Training & evaluation script
├── samples/             # Sample MNIST digit previews (28x28, 14x14, 7x7)
├── logs.txt             # Saved training logs from experiments
├── requirements.txt
└── README.md
```

## Setup

1. Install dependencies (only `Pillow` is required, used for saving sample JPGs in `inspect_mnist.py`; `micrograd` and `model.py` use only the Python standard library):

   ```bash
   pip install -r requirements.txt
   ```

2. Download the MNIST dataset in IDX format (e.g. from Kaggle or Yann LeCun's MNIST archive) and place the uncompressed files inside an `archive/` directory in the project root:

   ```text
   archive/
   ├── train-images.idx3-ubyte
   ├── train-labels.idx1-ubyte
   ├── t10k-images.idx3-ubyte
   └── t10k-labels.idx1-ubyte
   ```

## Usage

Inspect dataset statistics and generate ASCII + JPG previews in `samples/`:

```bash
python3 inspect_mnist.py
```

Train the MLP on 14×14 downsampled MNIST digits:

```bash
python3 model.py
```
