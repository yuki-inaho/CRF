"""DenseCRF: dense conditional random fields for image segmentation.

Provides a clean Python wrapper around compiled CPU and GPU backends.
"""
import numpy as np

_CPU_BACKEND = None
_GPU_BACKEND = None

try:
    from . import _densecrf_cpu
    _CPU_BACKEND = _densecrf_cpu
except ImportError:
    pass

try:
    from . import _densecrf_gpu
    _GPU_BACKEND = _densecrf_gpu
except ImportError:
    pass


def _gpu_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        pass
    return _GPU_BACKEND is not None


def _to_numpy(tensor):
    try:
        import torch
        if isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(tensor)


def _prepare_image(image):
    image = np.asarray(image)
    if image.dtype == np.float32 or image.dtype == np.float64:
        if image.max() <= 1.0:
            image = (image * 255).round()
        image = image.clip(0, 255)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    return np.ascontiguousarray(image)


def inference(unary, image, iterations=10,
              posdev_xy=3.0, posdev_rgb=20.0,
              weight_xy=3.0, weight_rgb=10.0,
              use_gpu=None):
    unary = _to_numpy(unary).astype(np.float32, copy=False)
    image = _prepare_image(image)

    if unary.ndim != 3:
        raise ValueError(f"unary must have shape (M, H, W), got {unary.shape}")
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")

    M, H, W = unary.shape
    if image.shape[0] != H or image.shape[1] != W:
        raise ValueError(
            f"unary shape {unary.shape} and image shape {image.shape} mismatch: "
            f"expected H={H}, W={W} in image"
        )

    backend = _CPU_BACKEND
    if use_gpu is None:
        use_gpu = _gpu_available()
    if use_gpu:
        if _GPU_BACKEND is None:
            raise RuntimeError(
                "GPU backend requested but _densecrf_gpu is not available"
            )
        backend = _GPU_BACKEND

    unary = np.ascontiguousarray(unary)
    image = np.ascontiguousarray(image)

    probs, lbl_map = backend.inference(
        unary, image, W, H, M,
        iterations,
        posdev_xy, posdev_rgb,
        weight_xy, weight_rgb,
    )
    return probs, lbl_map


class DenseCRF:
    def __init__(self, posdev_xy=3.0, posdev_rgb=20.0,
                 weight_xy=3.0, weight_rgb=10.0, use_gpu=None):
        self.posdev_xy = posdev_xy
        self.posdev_rgb = posdev_rgb
        self.weight_xy = weight_xy
        self.weight_rgb = weight_rgb
        self.use_gpu = use_gpu

    def inference(self, unary, image, iterations=10):
        return inference(
            unary, image, iterations=iterations,
            posdev_xy=self.posdev_xy, posdev_rgb=self.posdev_rgb,
            weight_xy=self.weight_xy, weight_rgb=self.weight_rgb,
            use_gpu=self.use_gpu,
        )