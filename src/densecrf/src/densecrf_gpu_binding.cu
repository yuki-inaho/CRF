#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <stdexcept>

#include "densecrf_gpu.cuh"
#include "pairwise_gpu.cuh"

namespace py = pybind11;
using namespace dcrf_cuda;

template<int M>
static py::tuple densecrf_gpu_inference_impl(
        py::array_t<float> unary_np,
        py::array_t<unsigned char> image_np,
        int W, int H,
        int iterations,
        float posdev_xy,
        float posdev_rgb,
        float weight_xy,
        float weight_rgb)
{
    auto un = unary_np.template unchecked<3>();
    auto im = image_np.template unchecked<3>();

    int N = W * H;

    float* unary_host = new float[N * M];
    for (int i = 0; i < N; ++i) {
        int x = i % W;
        int y = i / W;
        for (int m = 0; m < M; ++m) {
            unary_host[i * M + m] = static_cast<float>(un(m, y, x));
        }
    }

    float* unary_dev = nullptr;
    cudaMalloc((void**)&unary_dev, sizeof(float) * N * M);
    cudaMemcpy(unary_dev, unary_host, sizeof(float) * N * M, cudaMemcpyHostToDevice);
    delete[] unary_host;

    DenseCRFGPU<M> crf(N);
    crf.setUnaryEnergy(unary_dev);

    auto* smoothness = PottsPotentialGPU<M, 2>::template FromImage<>(W, H, weight_xy, posdev_xy);
    crf.addPairwiseEnergy(smoothness);

    float* features_host = new float[N * 3];
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            features_host[idx * 3 + 0] = static_cast<float>(im(y, x, 0));
            features_host[idx * 3 + 1] = static_cast<float>(im(y, x, 1));
            features_host[idx * 3 + 2] = static_cast<float>(im(y, x, 2));
        }
    }

    float* features_dev = nullptr;
    cudaMalloc((void**)&features_dev, sizeof(float) * N * 3);
    cudaMemcpy(features_dev, features_host, sizeof(float) * N * 3, cudaMemcpyHostToDevice);
    delete[] features_host;

    auto* appearance = PottsPotentialGPU<M, 5>::template FromImage<float>(W, H, weight_rgb, posdev_xy, features_dev, posdev_rgb);
    crf.addPairwiseEnergy(appearance);

    crf.inference(iterations, true);
    short* map_dev = crf.getMap();
    float* prob_dev = crf.getProbability();

    short* map_host = new short[N];
    cudaMemcpy(map_host, map_dev, sizeof(short) * N, cudaMemcpyDeviceToHost);

    float* prob_host = new float[N * M];
    cudaMemcpy(prob_host, prob_dev, sizeof(float) * N * M, cudaMemcpyDeviceToHost);

    py::array_t<short> map_np({H, W});
    auto map_m = map_np.template mutable_unchecked<2>();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            map_m(y, x) = map_host[y * W + x];

    py::array_t<float> prob_np({M, H, W});
    auto prob_m = prob_np.template mutable_unchecked<3>();
    for (int m = 0; m < M; ++m)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                prob_m(m, y, x) = prob_host[(y * W + x) * M + m];

    delete[] map_host;
    delete[] prob_host;

    cudaFree(unary_dev);
    cudaFree(features_dev);

    return py::make_tuple(prob_np, map_np);
}

static py::tuple densecrf_gpu_inference(
        py::array_t<float> unary_np,
        py::array_t<unsigned char> image_np,
        int W, int H,
        int M,
        int iterations,
        float posdev_xy, float posdev_rgb,
        float weight_xy, float weight_rgb)
{
    if (M == 2)   return densecrf_gpu_inference_impl<2>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 3)   return densecrf_gpu_inference_impl<3>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 5)   return densecrf_gpu_inference_impl<5>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 10)  return densecrf_gpu_inference_impl<10>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 21)  return densecrf_gpu_inference_impl<21>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 40)  return densecrf_gpu_inference_impl<40>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    throw std::runtime_error("Unsupported number of labels M=" + std::to_string(M) +
                             " on GPU. Supported: 2, 3, 5, 10, 21, 40. "
                             "Larger M (80, 256) exceeds GPU shared memory on sm_61; use CPU backend instead.");
}

PYBIND11_MODULE(_densecrf_gpu, m) {
    m.doc() = "DenseCRF GPU inference (header-only CUDA, no gradients)";
    m.def("inference", &densecrf_gpu_inference,
          py::arg("unary"), py::arg("image"), py::arg("width"), py::arg("height"),
          py::arg("M"), py::arg("iterations") = 10,
          py::arg("posdev_xy") = 3.0f, py::arg("posdev_rgb") = 20.0f,
          py::arg("weight_xy") = 3.0f, py::arg("weight_rgb") = 10.0f,
          R"(Run DenseCRF inference on GPU.
 
 Args:
     unary:    np.ndarray[float32] shape (M, H, W) - unary energies (logits).
     image:    np.ndarray[uint8]   shape (H, W, 3) - RGB image.
     width:    int W.
     height:   int H.
     M:        int number of labels (must match unary dim 0).
     iterations: int number of mean-field iterations.
     posdev_xy: spatial stddev for both x and y (gaussian + bilateral position).
     posdev_rgb: color stddev for bilateral (r,g,b).
     weight_xy:  weight of the spatial (smoothness) pairwise term.
     weight_rgb: weight of the bilateral (appearance) pairwise term.
 
 Returns:
     (probabilities, map):
         probabilities: np.ndarray[float32] shape (M, H, W)
         map:           np.ndarray[int16]   shape (H, W)
 )");
}
