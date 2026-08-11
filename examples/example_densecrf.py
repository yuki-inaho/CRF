"""DenseCRF example: run CRF inference on the sample image and annotations.

Usage:
    pixi run test
or:
    python examples/example_densecrf.py [--gpu] [--cpu]

Reads examples/im1.ppm (image) and examples/anno1.ppm (annotations),
runs DenseCRF mean-field inference, and writes:
    examples/res1_cpu.ppm
    examples/res1_gpu.ppm
"""
import sys
import os
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = HERE

M_LABELS = 21
GT_PROB = 0.5


def read_ppm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6", f"Not a binary PPM (P6): {path} got {magic}"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        maxval = int(f.readline().strip())
        data = f.read(w * h * 3)
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3).copy()


def write_ppm(path, img):
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(img.astype(np.uint8).tobytes())


_n_colors = 0
_colors = {}


def classify(anno, M):
    global _n_colors, _colors
    _n_colors = 0
    _colors = {}
    h, w = anno.shape[:2]
    labels = np.full((h, w), -1, dtype=np.int16)
    for y in range(h):
        for x in range(w):
            c = (int(anno[y, x, 0]) << 16) | (int(anno[y, x, 1]) << 8) | int(anno[y, x, 2])
            if c == 0:
                labels[y, x] = -1
                continue
            if c not in _colors:
                if _n_colors < M:
                    _colors[c] = _n_colors
                    _n_colors += 1
                else:
                    labels[y, x] = -1
                    continue
            labels[y, x] = _colors[c]
    return labels


def labels_to_unary(labels, M, gt_prob=GT_PROB):
    h, w = labels.shape
    unary = np.zeros((M, h, w), dtype=np.float32)
    u_energy = -np.log(1.0 / M)
    n_energy = -np.log((1.0 - gt_prob) / (M - 1))
    p_energy = -np.log(gt_prob)
    for y in range(h):
        for x in range(w):
            l = labels[y, x]
            if l == -1:
                unary[:, y, x] = u_energy
            else:
                unary[:, y, x] = n_energy
                unary[l, y, x] = p_energy
    return unary


def colorize(lbl_map):
    h, w = lbl_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    inv = {v: k for k, v in _colors.items()}
    for y in range(h):
        for x in range(w):
            c = inv.get(int(lbl_map[y, x]), 0)
            out[y, x, 0] = (c >> 16) & 0xFF
            out[y, x, 1] = (c >> 8) & 0xFF
            out[y, x, 2] = c & 0xFF
    return out


def run(image_path, anno_path, out_path, use_gpu):
    from densecrf import inference

    im = read_ppm(image_path)
    anno = read_ppm(anno_path)
    h, w = im.shape[:2]
    assert anno.shape[:2] == (h, w), "Annotation size doesn't match image!"

    labels = classify(anno, M_LABELS)
    unary = labels_to_unary(labels, M_LABELS, GT_PROB)

    device = "GPU" if use_gpu else "CPU"
    print(f"Running DenseCRF inference ({device}) ...")
    t0 = time.time()
    probs, lbl_map = inference(
        unary, im,
        iterations=10,
        posdev_xy=3.0,
        posdev_rgb=20.0,
        weight_xy=3.0,
        weight_rgb=10.0,
        use_gpu=use_gpu,
    )
    dt = (time.time() - t0) * 1000
    print(f"  {device} inference time: {dt:.1f} ms")

    res = colorize(lbl_map)
    write_ppm(out_path, res)
    print(f"  Result written to {out_path}")
    return lbl_map


def main():
    args = sys.argv[1:]
    force_gpu = "--gpu" in args
    force_cpu = "--cpu" in args

    im_path = os.path.join(EXAMPLES, "im1.ppm")
    anno_path = os.path.join(EXAMPLES, "anno1.ppm")

    cpu_map = None
    gpu_map = None

    if not force_gpu:
        try:
            cpu_map = run(im_path, anno_path,
                           os.path.join(EXAMPLES, "res1_cpu.ppm"), use_gpu=False)
        except Exception as e:
            print(f"CPU run failed: {e}")

    if not force_cpu:
        try:
            gpu_map = run(im_path, anno_path,
                           os.path.join(EXAMPLES, "res1_gpu.ppm"), use_gpu=True)
        except Exception as e:
            print(f"GPU run failed: {e}")

    if cpu_map is not None and gpu_map is not None:
        agree = np.mean(cpu_map == gpu_map)
        print(f"\nCPU vs GPU agreement: {agree*100:.2f}%")


if __name__ == "__main__":
    main()
