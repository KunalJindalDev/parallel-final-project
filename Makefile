# fastjson - Accelerating JSON Parsing: From Scalar Execution to SIMD and Multicore
#
# Build conventions follow the course framework: plain GNU make, -O3, OpenMP
# only where allowed, and -march=native ONLY on the SIMD kernel object so the
# scalar baseline cannot be auto-vectorized into an AVX2 build.
#
#   make              all C++ binaries (bench_ndjson, test_parser, stream)
#   make tests        build + run the C++ unit tests        (SAN=1 for ASan/UBSan)
#   make data SIZE_MB=64   generate datasets into data/
#   make python       build the fastjson Python extension in place
#   make python-test  run pytest on the extension
#   make bench        run the local benchmark campaign (scripts/benchmark.py)
#   make report       analyze results and render plots
CXX      = g++
CC       = gcc
FLAG     = -O3 -std=c++17 -g -Wall -Wextra -I./include -I./third_party
LDFLAG   = -O3 -g
OMPFLAG  = -fopenmp
SIMDFLAG = -march=native
LIBS     = -lm

ifdef SAN
FLAG   += -fsanitize=address,undefined -fno-omit-frame-pointer
LDFLAG += -fsanitize=address,undefined
endif
ifdef PROFILE
FLAG   += -pg
LDFLAG += -pg
endif

SRC = src
HEADERS = $(wildcard include/fastjson/*.h)

CORE_SERIAL = $(SRC)/common.serial.o $(SRC)/number.serial.o $(SRC)/strings.serial.o \
              $(SRC)/stage1_scalar.serial.o $(SRC)/stage2.serial.o
CORE_SIMD   = $(SRC)/stage1_avx2.simd.o
CORE_OMP    = $(SRC)/ndjson.omp.o
CORE        = $(CORE_SERIAL) $(CORE_SIMD) $(CORE_OMP)
SIMDJSON_O  = third_party/simdjson.o

all: bench_ndjson test_parser stream

bench_ndjson: $(SRC)/main_bench.omp.o $(SRC)/simdjson_ref.omp.o $(CORE) $(SIMDJSON_O)
	$(CXX) $(LDFLAG) $(OMPFLAG) -o $@ $^ $(LIBS)

test_parser: tests/test_parser.omp.o $(SRC)/simdjson_ref.omp.o $(CORE) $(SIMDJSON_O)
	$(CXX) $(LDFLAG) $(OMPFLAG) -o $@ $^ $(LIBS)

stream: tools/stream.c
	$(CC) -O3 -fopenmp -march=native -o $@ $< $(LIBS)

# simdjson is the reference parser; it dispatches at runtime, so no -march.
$(SIMDJSON_O): third_party/simdjson.cpp third_party/simdjson.h
	$(CXX) -O3 -std=c++17 -DNDEBUG -c $< -o $@

%.serial.o: %.cpp $(HEADERS)
	$(CXX) -o $@ -c $(FLAG) $<

%.omp.o: %.cpp $(HEADERS)
	$(CXX) -o $@ -c $(FLAG) $(OMPFLAG) $<

%.simd.o: %.cpp $(HEADERS)
	$(CXX) -o $@ -c $(FLAG) $(OMPFLAG) $(SIMDFLAG) $<

tests: test_parser
	./test_parser

SIZE_MB ?= 64
data:
	python3 tools/gen_ndjson.py --all --size-mb $(SIZE_MB) --out data

python:
	python3 setup.py build_ext --inplace

python-test: python
	python3 -m pytest -q tests/test_python.py

bench: all
	python3 scripts/benchmark.py full

report:
	python3 scripts/analyze.py && python3 scripts/build_report.py

clean:
	rm -f $(SRC)/*.o tests/*.o bench_ndjson test_parser stream *.so
	rm -rf build

distclean: clean
	rm -f $(SIMDJSON_O)

.PHONY: all tests data python python-test bench report clean distclean
