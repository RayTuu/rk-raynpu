#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ( $1 != text && $1 != vision ) ]]; then
    printf 'Usage: %s text|vision OUTPUT_ELF\n' "$0" >&2
    exit 2
fi
mode=$1
output=$2
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
compiler=${CXX:-aarch64-linux-gnu-g++}
compiler=$(realpath -- "$(command -v -- "$compiler")")
if [[ ! $("$compiler" -dumpmachine) =~ ^aarch64(-|$) ]]; then
    printf 'CXX must target AArch64 Linux\n' >&2
    exit 2
fi
strip_tool=${STRIP:-$("$compiler" -print-prog-name=strip)}
strip_tool=$(realpath -- "$(command -v -- "$strip_tool")")

: "${RKNN_RT_DIR:?Set RKNN_RT_DIR to the separately acquired Rockchip RKNN Runtime 2.3.2 SDK directory}"
rk_root=$(realpath -- "$RKNN_RT_DIR")
rk_include=$(realpath -- "${RKNN_INCLUDE_DIR:-$rk_root/include}")
rk_library=$(realpath -- "${RKNN_LIBRARY:-$rk_root/aarch64/librknnrt.so}")
for header in rknn_api.h rknn_matmul_api.h; do
    test -f "$rk_include/$header" || { printf 'Missing SDK header %s\n' "$header" >&2; exit 2; }
done
printf '%s  %s\n' d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8 "$rk_library" | sha256sum -c -

flags=(-std=c++14 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread)
includes=(-Isrc/models/qwen35_v02/reused -Isrc/models/qwen35_v02/reused/backend
          -Isrc/models/qwen35_v02/reused/common -Isrc/models/qwen35_v02/reused/guard -I"$rk_include")
libs=()
platform_libs=(-ldl -lm -lpthread -pthread)
if [[ $mode == vision ]]; then
    : "${OPENCV_AARCH64_DIR:?Set OPENCV_AARCH64_DIR to the Rockchip demo AArch64 Linux OpenCV 3.4.5 static SDK root}"
    cv=$(realpath -- "$OPENCV_AARCH64_DIR")
    includes+=(-isystem "$cv/include")
    codecs=$cv/share/OpenCV/3rdparty/lib
    archives=("$cv/lib/libopencv_imgcodecs.a" "$cv/lib/libopencv_imgproc.a" "$cv/lib/libopencv_core.a"
              "$codecs/liblibjpeg-turbo.a" "$codecs/liblibwebp.a" "$codecs/liblibpng.a"
              "$codecs/liblibtiff.a" "$codecs/liblibjasper.a" "$codecs/libIlmImf.a"
              "$codecs/libzlib.a" "$codecs/libtegra_hal.a")
    for archive in "${archives[@]}"; do
        test -f "$archive" || { printf 'Missing OpenCV archive %s\n' "$archive" >&2; exit 2; }
    done
    libs+=(-Wl,--start-group "${archives[@]}" -Wl,--end-group)
    platform_libs+=(-lrt)
fi

units=(
    src/apps/qwen35_bq4_11_runner.cpp
    src/models/qwen35_v04/qwen35_block.cpp
    src/models/qwen35_v04/qwen35_linear_op.cpp
    src/models/qwen35_v04/qwen35_matmul_adapter.cpp
    src/models/qwen35_v02/reused/backend/b4_linear.cpp
    src/models/qwen35_v02/reused/backend/rknn_matmul_backend.cpp
    src/runtime/qwen35_v04/request_state.cpp
    src/runtime/qwen35_v04/language_output.cpp
    src/models/qwen35/model_spec.cpp
    src/models/qwen35_v04/bq5116_cold_options.cpp
    src/models/qwen35_v04/bq5117_graph_runtime.cpp
    src/models/qwen35_v04/bq5117_capture_cold.cpp
    src/models/qwen35_v04/bq622_options.cpp
    src/models/qwen35_v04/bq622_gdn_decode.cpp
    src/models/qwen35_v04/bq622_head_overlap.cpp
    src/models/qwen35_v04/bq63_options.cpp
    src/models/qwen35_v04/bq642_gdn_prefill.cpp
)
output_dir=$(realpath -m -- "$(dirname -- "$output")")
output="$output_dir/$(basename -- "$output")"
mkdir -p -- "$output_dir"
if [[ -e $output || -L $output ]]; then
    printf 'Build output already exists: %s\n' "$output" >&2
    exit 2
fi
work=$(mktemp -d -- "$output_dir/.rk-raynpu-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -- "$work/src"
cp -R -- "$root/src/apps" "$root/src/models" "$root/src/runtime" "$work/src/"
if [[ $mode == vision ]]; then
    cp -R -- "$root/src/vision/." "$work/src/"
fi
cd -- "$work"

objects=()
for source in "${units[@]}"; do
    object=${#objects[@]}.o
    printf 'Compiling %s\n' "$source"
    "$compiler" "${flags[@]}" "${includes[@]}" -c "$source" -o "$object"
    objects+=("$object")
done
"$compiler" "${flags[@]}" "${objects[@]}" "${libs[@]}" "$rk_library" \
    "${platform_libs[@]}" -o runner
"$strip_tool" --strip-debug -o runner-release runner
if ! ln -T -- runner-release "$output"; then
    printf 'Could not create build output: %s\n' "$output" >&2
    exit 2
fi
sha256sum -- "$output"
