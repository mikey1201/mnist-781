"""Verify the file and score it on the official MNIST test set with PyTorch."""

from pathlib import Path
import argparse
import gzip
import hashlib
import urllib.request

import torch

HERE = Path(__file__).resolve().parent
MODEL = "a82f46263ceefb50529d9fc5e9fca6c7f1593d7c1c0f75222ab2261a6cbeba9b"
TEST = {
    "images-idx3-ubyte": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "labels-idx1-ubyte": "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
}


def load(folder, name, skip):
    path = folder / ("t10k-" + name + ".gz")
    if path.is_file():
        blob = path.read_bytes()
    else:
        url = "https://storage.googleapis.com/cvdf-datasets/mnist/" + path.name
        with urllib.request.urlopen(url, timeout=45) as response:
            blob = response.read()
    raw = gzip.decompress(blob)
    if hashlib.sha256(raw).hexdigest() != TEST[name]:
        raise ValueError(f"Unexpected MNIST file {name}")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8, offset=skip)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=HERE / "data",
        help="Folder of test .gz files. Missing files are downloaded in memory.",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    blob = (HERE / "model.py.gz").read_bytes()
    if len(blob) != 781 or hashlib.sha256(blob).hexdigest() != MODEL:
        raise ValueError("Expected the original 781-byte file")
    source = gzip.decompress(blob)
    if source != (HERE / "model.py").read_bytes():
        raise ValueError("Uncompressed source differs")
    scope = {}
    exec(source, scope)
    x = load(args.data, "images-idx3-ubyte", 16).view(10000, 1, 28, 28)
    y = load(args.data, "labels-idx1-ubyte", 8)
    p = torch.cat(
        [scope["predict"](z.to(args.device).float() / 255).cpu() for z in x.split(193)]
    )
    if p.shape != y.shape or p.dtype != torch.long:
        raise ValueError("Unexpected prediction format")
    errors = (p != y).nonzero().flatten().tolist()
    print(
        f"{len(blob)} bytes | {len(y) - len(errors)}/{len(y)} correct | {100 * (1 - len(errors) / len(y)):.2f}%"
    )
    print("Prediction SHA-256", hashlib.sha256(bytes(p.tolist())).hexdigest())
    print("Errors (zero-based index, label, prediction)")
    for j in errors:
        print(j, int(y[j]), int(p[j]))


if __name__ == "__main__":
    main()
