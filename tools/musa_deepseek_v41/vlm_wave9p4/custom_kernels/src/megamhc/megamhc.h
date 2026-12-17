#pragma once
#ifdef __cplusplus
extern "C" {
#endif
/* All device arrays are contiguous. Inputs: x BF16[M,5120], residual
 * BF16[M,4,5120], shifted_pre/post FP32[M,4], comb FP32[M,4,4], fn
 * FP32[24,20480], scale FP32[3], base FP32[24], norm_weight BF16[5120].
 * args[0..8] = those inputs, in order.
 * args[9..13] = new_residual BF16[M,4,5120], y BF16[M,5120],
 *              new_pre/new_post FP32[M,4], new_comb FP32[M,4,4].
 * args[14..16] = scratch BF16[M,5120], FP32[M,20,2], FP32[20,M,24].
 * Outputs/scratch must be mutually disjoint and disjoint from inputs.
 * 1<=M<=65535, HC=4, H=5120, Sinkhorn eps=1e-6, iterations=20.
 * stream belongs to the caller's current device. No allocation or synchronization.
 * Workspace cannot be shared by concurrent streams. Return is a MUSA error code.
 */
int megamhc_forward(void* const* args, int rows, float rms_eps,
                    float norm_eps, void* stream);
/* Four-kernel FP32 GEMV decode, 1<=M<=64. Same args/workspace/stream contract
 * as megamhc_forward. No prepared weights, arrival counters or warmup state.
 * Explicit mode: the general prefill dispatch remains unchanged. */
int megamhc_forward_decode_multi(void* const* args, int rows, float rms_eps,
                                float norm_eps, void* stream);
/* FP32[24,20480] -> BF16[3,24,20480]. Caller owns storage and orders consumers.
 * No allocation/synchronization. Rerun preparation after a weight change. */
int megamhc_prepare_weights(const void* weight, void* packed, void* stream);
/* Same args and workspace; packed weights are immutable during graph replay.
 * Large-M uses three steady-state kernels; small-M keeps raw FP32 GEMV. */
int megamhc_forward_prepacked(void* const* args, int rows, float rms_eps,
                             float norm_eps, void* stream, const void* packed);
/* Experimental single-kernel decode, 1<=M<=32. Same allocation sizes, except
 * args[16] is laid out as FP32[M,24,20] (the byte count is unchanged).
 * arrivals is caller-owned uint32[M], initially zero before the first call.
 * It resets itself inside the kernel. Ordered calls may reuse the workspace;
 * concurrent calls must use independent counters, outputs and scratch.
 * Finish initialization before graph capture or use on another stream.
 * No cooperative launch, polling, allocation or host synchronization.
 * Explicit opt-in API; the existing megamhc_forward ABI remains four kernels.
 */
int megamhc_forward_decode(void* const* args, int rows, float rms_eps,
                          float norm_eps, void* stream, void* arrivals);
#ifdef __cplusplus
}
#endif
