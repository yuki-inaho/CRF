#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <stdexcept>

#include "densecrf_cpu.h"
#include "pairwise_cpu.h"

namespace py = pybind11;
using namespace dcrf_cuda;

// Helper to create a DenseCRFCPU<M> and run inference for a 2D image.
// M is the number of labels (compile-time).
template<int M>
static py::tuple densecrf_cpu_inference_impl(
        py::array_t<float> unary_np,
        py::array_t<unsigned char> image_np,
        int W, int H,
        int iterations,
        float posdev_xy,      // gaussian spatial stddev
        float posdev_rgb,      // bilateral color stddev
        float weight_xy,       // spatial pairwise weight
        float weight_rgb)      // bilateral pairwise weight
{
    auto un = unary_np.template unchecked<3>();        // (M, H, W) -> but layout: (classes, H, W)
    auto im = image_np.template unchecked<3>();          // (H, W, 3)
    auto im_info = image_np.request();

    int N = W * H;

    // Build the CRF
    DenseCRFCPU<M> crf(N);

    // Set unary energy: memory order [x0l0 x0l1 ... x1l0 ...] = (N, M) row-major
    // Our input is (M, H, W) = (classes, H, W). Convert to (N, M).
    auto unary_buf = new float[N * M];
    for (int i = 0; i < N; ++i) {
        int x = i % W;
        int y = i / W;
        for (int m = 0; m < M; ++m) {
            unary_buf[i * M + m] = static_cast<float>(un(m, y, x));
        }
    }
    crf.setUnaryEnergy(unary_buf);
    delete[] unary_buf;

    // Smoothness pairwise (spatial only): feature = (x, y)
    auto* smoothness = PottsPotentialCPU<M, 2>::template FromImage<>(W, H, weight_xy, posdev_xy);
    crf.addPairwiseEnergy(smoothness);

    // Appearance pairwise (bilateral): feature = (x, y, r, g, b)
    auto* appearance = PottsPotentialCPU<M, 5>::template FromImage<unsigned char>(W, H, weight_rgb, posdev_xy, static_cast<unsigned char*>(im_info.ptr), posdev_rgb);
    crf.addPairwiseEnergy(appearance);

    // Inference
    crf.inference(iterations, true);
    short* map = crf.getMap();
    float* prob = crf.getProbability();

    // Build output arrays
    py::array_t<short> map_np({H, W});
    auto map_m = map_np.template mutable_unchecked<2>();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            map_m(y, x) = map[y * W + x];

    py::array_t<float> prob_np({M, H, W});
    auto prob_m = prob_np.template mutable_unchecked<3>();
    for (int m = 0; m < M; ++m)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                prob_m(m, y, x) = prob[(y * W + x) * M + m];

    return py::make_tuple(prob_np, map_np);
}

// Dispatch by M at runtime -> call the right template instantiation.
static py::tuple densecrf_cpu_inference(
        py::array_t<float> unary_np,
        py::array_t<unsigned char> image_np,
        int W, int H,
        int M,
        int iterations,
        float posdev_xy, float posdev_rgb,
        float weight_xy, float weight_rgb)
{
    if (M == 2)   return densecrf_cpu_inference_impl<2>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 3)   return densecrf_cpu_inference_impl<3>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 5)   return densecrf_cpu_inference_impl<5>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 10)  return densecrf_cpu_inference_impl<10>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 21)  return densecrf_cpu_inference_impl<21>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 40)  return densecrf_cpu_inference_impl<40>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 80)  return densecrf_cpu_inference_impl<80>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    if (M == 256) return densecrf_cpu_inference_impl<256>(unary_np, image_np, W, H, iterations, posdev_xy, posdev_rgb, weight_xy, weight_rgb);
    throw std::runtime_error("Unsupported number of labels M=" + std::to_string(M) +
                             ". Supported: 2, 3, 5, 10, 21, 40, 80, 256. Rebuild with additional template instantiations if needed.");
}

PYBIND11_MODULE(_densecrf_cpu, m) {
    m.doc() = "DenseCRF CPU inference (header-only, no gradients)";
    m.def("inference", &densecrf_cpu_inference,
          py::arg("unary"), py::arg("image"), py::arg("width"), py::arg("height"),
          py::arg("M"), py::arg("iterations") = 10,
          py::arg("posdev_xy") = 3.0f, py::arg("posdev_rgb") = 20.0f,
          py::arg("weight_xy") = 3.0f, py::arg("weight_rgb") = 10.0f,
          R"(Run DenseCRF inference on CPU.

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
