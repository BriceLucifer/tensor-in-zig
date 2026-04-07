#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "requests"]
# ///
"""Download MNIST and write CSVs for zensor MLP training.
Usage:  uv run download_mnist.py
"""
import gzip, os, struct, sys
import numpy as np
import requests

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist"
RAW    = os.path.join("data", "raw")

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

def download(fname: str) -> str:
    dest = os.path.join(RAW, fname)
    if os.path.exists(dest):
        print(f"  {fname}: cached")
        return dest
    url = f"{MIRROR}/{fname}"
    print(f"  {fname}: downloading ...", end=" ", flush=True)
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    done  = 0
    with open(dest, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {fname}: {done/total*100:.0f}%  ", end="", flush=True)
    print(f"\r  {fname}: {done/1e6:.1f} MB           ")
    return dest

def read_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">4i", f.read(16))
        assert magic == 2051, f"bad magic {magic}"
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    imgs = raw.reshape(n, rows * cols).astype(np.float32)
    return imgs / 127.5 - 1.0          # normalize to [-1, 1]

def read_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">2i", f.read(8))
        assert magic == 2049, f"bad magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8)

def save_csv(images: np.ndarray, labels: np.ndarray, out: str) -> None:
    n = len(labels)
    # negated one-hot: correct class = -1, others = 0  (NLL loss convention)
    one_hot = np.zeros((n, 10), dtype=np.float32)
    one_hot[np.arange(n), labels] = -1.0
    data = np.concatenate([images, one_hot], axis=1)
    print(f"  writing {out}  ({n} rows × {data.shape[1]} cols) ...", flush=True)
    np.savetxt(out, data, delimiter=",", fmt="%.6f")
    print(f"  done  {os.path.getsize(out)/1e6:.0f} MB")

# ── main ───────────────────────────────────────────────────────────────────
os.makedirs(RAW, exist_ok=True)

print("=== downloading ===")
paths = {f: download(f) for f in FILES}

print("\n=== building CSVs ===")
train_images = read_images(paths["train-images-idx3-ubyte.gz"])
train_labels = read_labels(paths["train-labels-idx1-ubyte.gz"])
save_csv(train_images, train_labels, os.path.join("data", "mnist_train.csv"))

test_images = read_images(paths["t10k-images-idx3-ubyte.gz"])
test_labels = read_labels(paths["t10k-labels-idx1-ubyte.gz"])
save_csv(test_images, test_labels, os.path.join("data", "mnist_test.csv"))

print("\nDone!  Run:  zig build run -Doptimize=ReleaseFast")
