#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t nvfp4_cutlass_sm70_workspace_bytes(std::int32_t n, std::int32_t k,
                                                              std::int32_t cols);
void nvfp4_cutlass_sm70_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                               cudaStream_t stream);

// The same BF16 projection, contracted as consecutive token slices ending at `slice_end` from
// one FP16 weight/input image; `after_slice(i)` runs once slice i is enqueued on `stream`.
// Tiles follow the whole call's token count, so every element equals the unsliced launch.
void nvfp4_cutlass_sm70_sliced_launch(const Tensor& x, const Weight& w, Tensor& out,
                                      WorkspaceArena& ws, cudaStream_t stream,
                                      std::span<const std::int32_t> slice_end,
                                      const std::function<void(int)>& after_slice);

// Private fused-Op projection stage; the FP32 output has no BF16 rounding boundary.
// Uses the same transient weight/input workspace query as the BF16 form.
void nvfp4_cutlass_sm70_fp32_launch(const Tensor& x, const Weight& w, Tensor& out,
                                    WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
