# Builds the `fastjson` extension in place:  python3 setup.py build_ext --inplace
#
# setuptools cannot apply -march=native to a single object, so the whole
# extension is compiled with it.  The controlled scalar-vs-SIMD comparison is
# therefore the C++ harness (bench_ndjson), where the scalar kernel is built
# without -march; the Python module's simd=False still runs the scalar
# *algorithm*, just compiled with AVX2 available to the compiler.
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

sources = [
    'src/py_fastjson.cpp', 'src/common.cpp', 'src/number.cpp', 'src/strings.cpp',
    'src/stage1_scalar.cpp', 'src/stage1_avx2.cpp', 'src/stage2.cpp', 'src/ndjson.cpp',
]
ext = Pybind11Extension(
    'fastjson', sources, include_dirs=['include'], cxx_std=17,
    extra_compile_args=['-O3', '-fopenmp', '-march=native', '-DNDEBUG', '-g'],
    extra_link_args=['-fopenmp'],
)
setup(name='fastjson', version='0.1.0', ext_modules=[ext], cmdclass={'build_ext': build_ext}, zip_safe=False,
      packages=[], py_modules=[])  # disable setuptools auto-discovery (it would mistake src/ for a src-layout package)
