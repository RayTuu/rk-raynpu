# Build on a Linux host

Build both runners for 64-bit Linux on RK3588. The reference toolchain is AArch64 GCC 7.3.0 (`HC&C V1R3C00SPC200B042_20221123`). Use a compiler and sysroot compatible with the system libraries on the board.

1. Obtain `rknn_api.h`, `rknn_matmul_api.h` and `aarch64/librknnrt.so` from the Linux `librknn_api` directory of the official SDK. These files are supplied separately by Rockchip. The build checks the exact Runtime library SHA256. See [RKNN Toolkit2 v2.3.2](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknpu2/runtime/Linux/librknn_api).
2. For the vision build, obtain the Linux AArch64 static OpenCV 3.4.5 SDK used by the Rockchip multimodal demo. Pass the directory containing `include/`, `lib/` and `share/OpenCV/`. All 43 OpenCV files read by the reference build match [this pinned official SDK tree](https://github.com/airockchip/rknn-llm/tree/f7390530443bf84f0394255a449d7cbe81e69d1c/examples/multimodal_model_demo/deploy/3rdparty/opencv/opencv-linux-aarch64).

The OpenCV directory can be retrieved on its own with a sparse checkout.

```bash
opencv_subdir=examples/multimodal_model_demo/deploy/3rdparty/opencv/opencv-linux-aarch64
sdk_checkout=/path/to/deps/rknn-llm
git clone --filter=blob:none --no-checkout https://github.com/airockchip/rknn-llm.git "$sdk_checkout"
git -C "$sdk_checkout" sparse-checkout set "$opencv_subdir"
git -C "$sdk_checkout" checkout --detach f7390530443bf84f0394255a449d7cbe81e69d1c
export OPENCV_AARCH64_DIR="$sdk_checkout/$opencv_subdir"
```

Run these commands from the repository root after filling in the dependency paths.

```bash
export CXX=aarch64-linux-gnu-g++
export RKNN_RT_DIR=/path/to/librknn_api
export OPENCV_AARCH64_DIR=/path/to/opencv-linux-aarch64

build_scripts="$PWD/scripts/build"
(cd "$RKNN_RT_DIR/include" && sha256sum -c "$build_scripts/rknn-headers.sha256")
(cd "$OPENCV_AARCH64_DIR" && sha256sum -c "$build_scripts/opencv-sdk.sha256")
scripts/build/build_text.sh ./build/qwen35-text-rk3588-aarch64
scripts/build/build_vision.sh ./build/qwen35-vision-rk3588-aarch64
```

Use `RKNN_INCLUDE_DIR` and `RKNN_LIBRARY` to override the default SDK layout. If your cross-toolchain needs host-side support libraries to launch, configure its host library path according to the toolchain instructions. The build scripts use temporary files beside the requested output, so the output directory needs to be writable. They reject existing output files. Use `STRIP` to override the AArch64 strip tool chosen by the compiler.

The common source tree supplies the text build. For stages with differing implementations, the vision build overlays the corresponding files from `src/vision/` on a temporary copy. Each build compiles the same list of 17 translation units. With the reference toolchain and locked dependencies, both fresh builds reproduced the `v0.1.0` attachment SHA256s exactly. Compare your own output with the release checksums before using a source build with the release installation configuration.
