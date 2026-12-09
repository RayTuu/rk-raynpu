# Changelog

## v0.2.0

- Reduced warm-state text TTFT by ~20–24 ms across 21–49 token prompts by reusing the request state buffer across requests (`254.42 / 272.35 / 535.35 ms`, and `265.85 / 265.90 ms` on the two 25-token benchmarks).
- Raised the public text CLI default output cap to `--max-new-tokens 64` (up to 193 templated input IDs; configurable `1–255` within the combined 256-slot limit `input_length + max_new_tokens - 1 <= 256`). Pass `--max-new-tokens 16` to preserve the `v0.1.0` contract (241 input IDs / 16 published IDs).
- Added board-local serial text and visual resident services (`start` / `status` / `stop`, `--resident`, explicit `--auto-start`, configurable `--idle-timeout`, and `SIGTERM` drain) over `AF_UNIX`, eliminating the ~90 s per-request cold start (board-side warm text `0.59–2.41 s`, visual `7.24–7.30 s` p50).
- Added a shared board device lock across cold and resident text/visual entry points, explicit JPEG size/dimension bounds (`8 MiB`, `8192` max edge, `16,777,216` max pixels), and retained cold-start entry points while reusing the `v0.1.0` ModelScope model bundle unchanged.

## v0.1.0

- Variable-length floating-point text generation on Rockchip RK3588.
- Fixed JPEG kitchen-question example with staged device resource ownership, early rejection of invalid JPEGs, and opt-in diagnostic tensor dumps.
- Manifest-verified deployment with independently obtained RKNN Runtime and a deduplicated board model bundle.
