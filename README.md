# 99.51% on MNIST in 781 bytes

One raw MNIST image takes 784 bytes. This classifier fits in **781 bytes**, including the inference code and all 1,394 integer weights. It classified **9,951 of 10,000** official test images correctly.

[Download the 781-byte file](https://raw.githubusercontent.com/mikey1201/mnist-781/main/model.py.gz) · [Inspect the source](model.py) · [Verify the result](verify.py) · [See all 49 mistakes](#all-49-mistakes)

![One MNIST seven and the classifier on matching 28 by 28 grids. The final three pixels on the right are orange.](mnist-781.png)

The right-hand grid shows the actual bytes of [model.py.gz](model.py.gz) in file order, one byte per grayscale pixel. The three orange pixels are unused.

## Reproduce the score

With Python and PyTorch installed, inspect [model.py](model.py) and [verify.py](verify.py), then run

```sh
git clone https://github.com/mikey1201/mnist-781.git
cd mnist-781
python verify.py
```

Expected first line

```text
781 bytes | 9951/10000 correct | 99.51%
```

The verifier downloads the two MNIST test files into memory and checks their hashes. It also checks the classifier's hash and confirms that its decompressed bytes match the source file. Use `--data /path/to/data` for local copies of `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`. Use `--device cuda` to run on an NVIDIA GPU.

[CPU output and error indices](cpu.txt) include a digest over the 10,000 predictions in test order, one byte per digit. CPU and CUDA predictions agreed on all 10,000 images in the original evaluation. Numerical results may vary across PyTorch versions or devices.

## What counts toward 781 bytes?

The entire classifier is one standard gzip file. It includes the Python imports, inference function, and learned weights. Python, PyTorch, the gzip decoder, test data, and evaluation harness are external. The uncompressed source is included separately for inspection. Recompressing it with default gzip settings can produce a larger file.

| Component | Bytes |
|---|---:|
| DEFLATE stream containing code and weights | 763 |
| Gzip header and trailer | 18 |
| **Total** | **781** |

SHA-256 of `model.py.gz`

```text
a82f46263ceefb50529d9fc5e9fca6c7f1593d7c1c0f75222ab2261a6cbeba9b
```

## How it works

A single convolution kernel does three jobs. It reads the input through its first input channel, updates the hidden state six times, and works at three different resolutions. Four learned 3×3 spatial filters and a matrix of channel coefficients generate the full 14×14×3×3 kernel.

Each step adds a convolution of the activated state back to itself, then normalizes the result. Dilation alternates between 1 and 2. After each of the first two pairs of steps, max pooling halves the resolution, going from 28×28 to 14×14 to 7×7.

The classifier combines 15 shifted views of the same digit, covering five vertical and three horizontal positions. It pools the summed states into four regions per channel and maps the resulting 56 features to ten scores. This trades inference time for a small file.

To classify your own images, pass an N×1×28×28 float32 PyTorch tensor with white ink on black and values in [0, 1].

```python
import torch
from model import predict

with torch.inference_mode():
    digits = predict(images)
```

## Evaluation and selection

Weights were fitted on images from the MNIST training split. We froze 26 candidate programs before this test sweep and report the smallest we found that reached 99.50%. The official test set had also informed earlier development. Subsequent compression and summation-order changes preserved all 10,000 predictions. This is an observed benchmark result. We make no claim of global minimality or blind evaluation.

## All 49 mistakes

Each pair shows the dataset label in black and the prediction in orange. The examples follow the official test order. [Exact indices](cpu.txt)

![Seven rows of seven handwritten test digits, each with its label and the classifier's prediction.](mnist-49.png)
