import os
import subprocess
import sys
import sysconfig

from setuptools import Extension, find_packages, setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11

INCLUDE_DIRS = [
    "src/densecrf/include",
    pybind11.get_include(),
    sysconfig.get_path("include"),
]

cpu_ext = Pybind11Extension(
    "densecrf._densecrf_cpu",
    sources=["src/densecrf/src/densecrf_cpu_binding.cpp"],
    include_dirs=INCLUDE_DIRS,
    cxx_std=17,
)

gpu_ext = Extension(
    "densecrf._densecrf_gpu",
    sources=["src/densecrf/src/densecrf_gpu_binding.cu"],
    include_dirs=INCLUDE_DIRS,
)


class HybridBuildExt(build_ext):
    def build_extension(self, ext):
        if any(src.endswith(".cu") for src in ext.sources):
            self._build_cuda_extension(ext)
        else:
            super().build_extension(ext)

    def _build_cuda_extension(self, ext):
        output_so = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(output_so), exist_ok=True)

        include_flags = " ".join(f"-I{d}" for d in ext.include_dirs)

        for src in ext.sources:
            cmd = (
                f"nvcc -shared -O3 -arch=sm_61 --use_fast_math "
                f"-Xcompiler -fPIC "
                f"-Xcompiler -O3 "
                f"-Xcompiler -std=c++17 "
                f"-std=c++17 "
                f"{include_flags} "
                f"-o {output_so} {src}"
            )
            try:
                subprocess.check_call(cmd, shell=True)
            except subprocess.CalledProcessError as e:
                print(f"CUDA build failed for {ext.name}", file=sys.stderr)
                raise


setup(
    name="CRF",
    version="0.0.1",
    author="Đ.Khuê Lê-Huu",
    author_email="khue.le@inria.fr",
    description="Conditional Random Fields for Computer Vision",
    long_description_content_type="text/markdown",
    url="https://github.com/netw0rkf10w/CRF.git",
    project_urls={
        "Bug Tracker": "https://github.com/netw0rkf10w/CRF/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    ext_modules=[cpu_ext, gpu_ext],
    cmdclass={"build_ext": HybridBuildExt},
)
