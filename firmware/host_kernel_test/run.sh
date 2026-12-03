#!/bin/sh
# Builds and runs the kernel equivalence test on a computer (no board). From this folder: sh run.sh
set -e
cd "$(dirname "$0")"
M=../managed_components/espressif__esp-tflite-micro
c++ -std=c++17 -O2 -ffp-contract=off -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON \
  -I$M -I$M/third_party/flatbuffers/include -I$M/third_party/gemmlowp -I$M/third_party/ruy -I$M/third_party/kissfft \
  equivalence_test.cc $M/tensorflow/lite/kernels/internal/common.cc -o equivalence_test_bin -Wl,-undefined,dynamic_lookup
./equivalence_test_bin
