import os
import numpy as np
import pytest

import densecrf

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")

GPU_AVAILABLE = densecrf._gpu_available()
CPU_BACKEND = densecrf._CPU_BACKEND
GPU_BACKEND = densecrf._GPU_BACKEND


def _make_unary(M, H, W, seed=42):
    rng = np.random.RandomState(seed)
    return rng.randn(M, H, W).astype(np.float32)


def _make_image(H, W, seed=99):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, (H, W, 3), dtype=np.uint8)


class TestImport:
    def test_module_importable(self):
        import densecrf as d
        assert hasattr(d, "inference")
        assert hasattr(d, "DenseCRF")

    def test_cpu_backend_loaded(self):
        assert CPU_BACKEND is not None, "CPU backend (_densecrf_cpu) not loaded"

    def test_gpu_backend_loaded(self):
        if not GPU_AVAILABLE:
            pytest.skip("GPU backend not available")
        assert GPU_BACKEND is not None, "GPU backend (_densecrf_gpu) not loaded"


class TestInferenceShape:
    @pytest.mark.parametrize("M", [2, 5, 10, 21])
    def test_cpu_output_shapes(self, M):
        H, W = 16, 20
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)
        probs, lbl_map = densecrf.inference(unary, image, iterations=5, use_gpu=False)

        assert probs.shape == (M, H, W)
        assert probs.dtype == np.float32
        assert lbl_map.shape == (H, W)
        assert lbl_map.dtype == np.int16

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    @pytest.mark.parametrize("M", [2, 5, 10, 21])
    def test_gpu_output_shapes(self, M):
        H, W = 16, 20
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)
        probs, lbl_map = densecrf.inference(unary, image, iterations=5, use_gpu=True)

        assert probs.shape == (M, H, W)
        assert probs.dtype == np.float32
        assert lbl_map.shape == (H, W)
        assert lbl_map.dtype == np.int16


class TestInferenceValidity:
    def test_cpu_probabilities_sum_to_one(self):
        M, H, W = 5, 12, 15
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)
        probs, _ = densecrf.inference(unary, image, iterations=10, use_gpu=False)
        col_sums = probs.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-4)

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_gpu_probabilities_sum_to_one(self):
        M, H, W = 5, 12, 15
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)
        probs, _ = densecrf.inference(unary, image, iterations=10, use_gpu=True)
        col_sums = probs.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-4)

    def test_cpu_map_values_in_range(self):
        M, H, W = 10, 8, 8
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)
        _, lbl_map = densecrf.inference(unary, image, iterations=5, use_gpu=False)
        assert lbl_map.min() >= 0
        assert lbl_map.max() < M


class TestCpuGpuAgreement:
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_cpu_gpu_results_agree(self):
        M, H, W = 5, 32, 32
        unary = _make_unary(M, H, W, seed=7)
        image = _make_image(H, W, seed=7)

        cpu_probs, cpu_map = densecrf.inference(unary, image, iterations=10, use_gpu=False)
        gpu_probs, gpu_map = densecrf.inference(unary, image, iterations=10, use_gpu=True)

        assert np.mean(cpu_map == gpu_map) > 0.95

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_cpu_gpu_probs_close(self):
        M, H, W = 5, 32, 32
        unary = _make_unary(M, H, W, seed=7)
        image = _make_image(H, W, seed=7)

        cpu_probs, _ = densecrf.inference(unary, image, iterations=10, use_gpu=False)
        gpu_probs, _ = densecrf.inference(unary, image, iterations=10, use_gpu=True)

        assert np.mean(np.abs(cpu_probs - gpu_probs)) < 0.05


class TestDenseCRFClass:
    def test_class_cpu_inference(self):
        M, H, W = 5, 16, 16
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)

        crf = densecrf.DenseCRF(use_gpu=False)
        probs, lbl_map = crf.inference(unary, image, iterations=5)

        assert probs.shape == (M, H, W)
        assert lbl_map.shape == (H, W)

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_class_gpu_inference(self):
        M, H, W = 5, 16, 16
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)

        crf = densecrf.DenseCRF(use_gpu=True)
        probs, lbl_map = crf.inference(unary, image, iterations=5)

        assert probs.shape == (M, H, W)
        assert lbl_map.shape == (H, W)

    def test_class_auto_detect(self):
        M, H, W = 5, 8, 8
        unary = _make_unary(M, H, W)
        image = _make_image(H, W)

        crf = densecrf.DenseCRF(use_gpu=None)
        probs, lbl_map = crf.inference(unary, image, iterations=3)

        assert probs.shape == (M, H, W)
        assert lbl_map.shape == (H, W)


class TestInputValidation:
    def test_wrong_unary_ndim_raises(self):
        unary = np.zeros((5, 10), dtype=np.float32)
        image = _make_image(10, 10)
        with pytest.raises(ValueError):
            densecrf.inference(unary, image, use_gpu=False)

    def test_mismatched_image_size_raises(self):
        unary = _make_unary(5, 10, 10)
        image = _make_image(20, 20)
        with pytest.raises(ValueError):
            densecrf.inference(unary, image, use_gpu=False)

    def test_force_gpu_unavailable_raises(self):
        if GPU_AVAILABLE:
            pytest.skip("GPU is available, cannot test this path")
        unary = _make_unary(5, 8, 8)
        image = _make_image(8, 8)
        with pytest.raises(RuntimeError):
            densecrf.inference(unary, image, use_gpu=True)

    def test_float_image_normalized(self):
        M, H, W = 5, 8, 8
        unary = _make_unary(M, H, W)
        image = np.random.rand(H, W, 3).astype(np.float32)
        probs, lbl_map = densecrf.inference(unary, image, iterations=3, use_gpu=False)
        assert probs.shape == (M, H, W)


class TestExampleImages:
    @pytest.fixture
    def example_data(self):
        im_path = os.path.join(EXAMPLES, "im1.ppm")
        anno_path = os.path.join(EXAMPLES, "anno1.ppm")
        if not os.path.exists(im_path) or not os.path.exists(anno_path):
            pytest.skip("Example PPM images not found")

        def read_ppm(path):
            with open(path, "rb") as f:
                magic = f.readline().strip()
                assert magic == b"P6"
                line = f.readline()
                while line.startswith(b"#"):
                    line = f.readline()
                w, h = map(int, line.split())
                f.readline()
                data = f.read(w * h * 3)
            return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3).copy()

        return read_ppm(im_path), read_ppm(anno_path)

    def test_cpu_e2e_example(self, example_data):
        im, anno = example_data
        H, W = im.shape[:2]

        n_colors = {}
        n_idx = 0
        labels = np.full((H, W), -1, dtype=np.int16)
        for y in range(H):
            for x in range(W):
                c = (int(anno[y, x, 0]) << 16) | (int(anno[y, x, 1]) << 8) | int(anno[y, x, 2])
                if c == 0:
                    continue
                if c not in n_colors:
                    if n_idx < 21:
                        n_colors[c] = n_idx
                        n_idx += 1
                    else:
                        continue
                labels[y, x] = n_colors[c]

        M = 21
        gt_prob = 0.5
        unary = np.zeros((M, H, W), dtype=np.float32)
        u_energy = -np.log(1.0 / M)
        n_energy = -np.log((1.0 - gt_prob) / (M - 1))
        p_energy = -np.log(gt_prob)
        for y in range(H):
            for x in range(W):
                l = labels[y, x]
                if l == -1:
                    unary[:, y, x] = u_energy
                else:
                    unary[:, y, x] = n_energy
                    unary[l, y, x] = p_energy

        probs, lbl_map = densecrf.inference(
            unary, im, iterations=5, use_gpu=False,
            posdev_xy=3.0, posdev_rgb=20.0, weight_xy=3.0, weight_rgb=10.0,
        )
        assert probs.shape == (M, H, W)
        assert lbl_map.shape == (H, W)
        assert lbl_map.min() >= 0
        assert lbl_map.max() < M

    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_cpu_gpu_example_agreement(self, example_data):
        im, anno = example_data
        H, W = im.shape[:2]

        n_colors = {}
        n_idx = 0
        labels = np.full((H, W), -1, dtype=np.int16)
        for y in range(H):
            for x in range(W):
                c = (int(anno[y, x, 0]) << 16) | (int(anno[y, x, 1]) << 8) | int(anno[y, x, 2])
                if c == 0:
                    continue
                if c not in n_colors:
                    if n_idx < 21:
                        n_colors[c] = n_idx
                        n_idx += 1
                    else:
                        continue
                labels[y, x] = n_colors[c]

        M = 21
        gt_prob = 0.5
        unary = np.zeros((M, H, W), dtype=np.float32)
        u_energy = -np.log(1.0 / M)
        n_energy = -np.log((1.0 - gt_prob) / (M - 1))
        p_energy = -np.log(gt_prob)
        for y in range(H):
            for x in range(W):
                l = labels[y, x]
                if l == -1:
                    unary[:, y, x] = u_energy
                else:
                    unary[:, y, x] = n_energy
                    unary[l, y, x] = p_energy

        _, cpu_map = densecrf.inference(
            unary, im, iterations=10, use_gpu=False,
            posdev_xy=3.0, posdev_rgb=20.0, weight_xy=3.0, weight_rgb=10.0,
        )
        _, gpu_map = densecrf.inference(
            unary, im, iterations=10, use_gpu=True,
            posdev_xy=3.0, posdev_rgb=20.0, weight_xy=3.0, weight_rgb=10.0,
        )
        assert np.mean(cpu_map == gpu_map) > 0.95
