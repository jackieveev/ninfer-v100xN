#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp8_cutlass_sm70_workspace_bytes(std::int32_t n, std::int32_t k,
                                                            std::int32_t cols);

// Row-scaled E4M3 Weight x BF16 activations -> contiguous BF16 [n, cols]. Intended for wide-T
// Volta routes; narrow-T paths should keep the packed QPN/GEMV implementations.
void fp8_cutlass_sm70_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                             cudaStream_t stream);

// The same BF16 projection, contracted as consecutive token slices ending at `slice_end` from
// one FP16 weight/input image; `after_slice(i)` runs once slice i is enqueued on `stream`.
// The epilogue follows the whole call's token count, so every element equals the unsliced launch.
void fp8_cutlass_sm70_sliced_launch(const Tensor& x, const Weight& w, Tensor& out,
                                    WorkspaceArena& ws, cudaStream_t stream,
                                    std::span<const std::int32_t> slice_end,
                                    const std::function<void(int)>& after_slice);

// Private SwiGLU stage: FP32 unscaled dot products. The consumer applies the stored
// BF16 row scales before its nonlinearity. Uses the same workspace capacity query.
void fp8_cutlass_sm70_unscaled_fp32_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
