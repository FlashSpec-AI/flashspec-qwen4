// Standalone ATen port of vLLM PR #59366, head 1867da122d6e.
/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 */

#include <cstdint>
#include <string>
#include <type_traits>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#define STD_TORCH_CHECK TORCH_CHECK
#define get_current_cuda_stream(dev) at::cuda::getCurrentCUDAStream(dev).stream()

constexpr int kMaxMtpTokens = 9;

constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct GdnDecodeStrides {
  int64_t mixed_row;
  int64_t a_row;
  int64_t b_row;
  int64_t gate_row;
  int64_t state_slot;
};



namespace {

namespace cg = cooperative_groups;

template <typename StateT>
__device__ __forceinline__ void cp_async_16b(StateT* smem_ptr,
                                             const StateT* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <typename StateT, int ChunkV, int DimK, int Stages>
__device__ __forceinline__ void copy_state_chunk(StateT* shared_state,
                                                 const StateT* state, int chunk,
                                                 int thread, int threads) {
  constexpr int kElementsPerCopy = 16 / sizeof(StateT);
  constexpr int kCopiesPerChunk = ChunkV * DimK / kElementsPerCopy;
  const int stage = chunk % Stages;
  for (int copy = thread; copy < kCopiesPerChunk; copy += threads) {
    const int element = copy * kElementsPerCopy;
    cp_async_16b(shared_state + stage * ChunkV * DimK + element,
                 state + chunk * ChunkV * DimK + element);
  }
  cp_async_commit();
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* state);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* state) {
  return *reinterpret_cast<const float4*>(state);
}

template <>
__device__ __forceinline__ float4
load_state4<__nv_bfloat16>(const __nv_bfloat16* state) {
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(state);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(state + 2);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                     __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <>
__device__ __forceinline__ float4 load_state4<__half>(const __half* state) {
  const __half2 lo = *reinterpret_cast<const __half2*>(state);
  const __half2 hi = *reinterpret_cast<const __half2*>(state + 2);
  return make_float4(__half2float(lo.x), __half2float(lo.y), __half2float(hi.x),
                     __half2float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* state, float4 value);

template <>
__device__ __forceinline__ void store_state4<float>(float* state,
                                                    float4 value) {
  *reinterpret_cast<float4*>(state) = value;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(
    __nv_bfloat16* state, float4 value) {
  *reinterpret_cast<__nv_bfloat162*>(state) =
      __floats2bfloat162_rn(value.x, value.y);
  *reinterpret_cast<__nv_bfloat162*>(state + 2) =
      __floats2bfloat162_rn(value.z, value.w);
}

template <>
__device__ __forceinline__ void store_state4<__half>(__half* state,
                                                     float4 value) {
  *reinterpret_cast<__half2*>(state) = __floats2half2_rn(value.x, value.y);
  *reinterpret_cast<__half2*>(state + 2) = __floats2half2_rn(value.z, value.w);
}

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kTokenPasses = (kMaxMtpTokens + kWarps - 1) / kWarps;
// RecoverSSM replay record: per slot, value head and window position,
// [correction (V), normalized key (K), decay exp(g) (1)] in fp32.
struct GdnReplayRecord {
  float* data;
  int64_t slot;
  int64_t head;
  int64_t position;
  int positions;
  float* alternate = nullptr;
  int64_t alternate_slot = 0;
  const int* pending = nullptr;
  const int* bank = nullptr;
  const int* slot_to_alt = nullptr;
  int alt_rows = 0;
};

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fast(float x) {
  return x * sigmoid_fast(x);
}

__device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head,
                                              int dt_bias_type) {
  if (dt_bias_type == kDtBiasBFloat16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[head]);
  }
  if (dt_bias_type == kDtBiasFloat16) {
    return __half2float(static_cast<const __half*>(dt_bias)[head]);
  }
  return static_cast<const float*>(dt_bias)[head];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

// SplitV > 1 splits the V rows of one (request, value head) over a cluster of
// SplitV CTAs along blockIdx.z, so small batches fill more SMs. The gated
// RMSNorm over V then needs the partial sums of the other CTAs (via DSMEM).
// WriteReplay (RecoverSSM verify): the window starts from the checkpoint in
// state_indices[request, 0], which is only read. Instead of a state per token,
// each token's replay record is written into the checkpoint's replay slot; the
// commit after sampling folds the accepted prefix into the checkpoint.
template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate,
          int SplitV, bool WriteReplay>
__global__ __launch_bounds__(kThreads, 2) void gdn_decode_post_conv_mtp_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ a_log, const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices, const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens, StateT* __restrict__ state,
    const __nv_bfloat16* __restrict__ output_gate,
    const void* __restrict__ norm_weight, __nv_bfloat16* __restrict__ out,
    int H, int HV, int state_indices_width, int64_t state_indices_row,
    int dt_bias_type, bool norm_weight_is_bf16, float scale, float norm_eps,
    GdnDecodeStrides strides, GdnReplayRecord replay) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  // Reduce binary size on architectures without cluster support.
  if constexpr (SplitV > 1) {
    __trap();
    return;
  }
#endif
  constexpr int kChunksPerCta = kNumChunks / SplitV;
  constexpr int kSliceV = kDimV / SplitV;
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int split_rank = SplitV == 1 ? 0 : static_cast<int>(blockIdx.z);
  const int first_chunk = split_rank * kChunksPerCta;
  const int slice_begin = split_rank * kSliceV;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0) {
    return;
  }

  const int accepted = WriteReplay ? 1 : num_accepted_tokens[request];
  const int source_slot =
      accepted > 0 && accepted <= state_indices_width
          ? state_indices[request * state_indices_row + accepted - 1]
          : 0;
  const int max_tokens = WriteReplay ? replay.positions : kMaxMtpTokens;
  if (source_slot <= 0 || num_tokens > max_tokens) {
    for (int linear = tid; linear < num_tokens * kSliceV; linear += kThreads) {
      const int token = bos + linear / kSliceV;
      const int value = slice_begin + linear % kSliceV;
      const int64_t out_offset =
          (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(0.0f);
    }
    return;
  }

  const int key_head = value_head / ValueHeadsPerKeyHead;
  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxMtpTokens][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxMtpTokens][kDimV];
  __shared__ __nv_bfloat16 shared_out[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxMtpTokens];
  __shared__ float shared_beta[kMaxMtpTokens];
  __shared__ float shared_sum_square[kMaxMtpTokens];

  StateT* source_state =
      state + static_cast<int64_t>(source_slot) * strides.state_slot +
      value_head * kDimV * kDimK;
  copy_state_chunk<StateT, kChunkV, kDimK, 2>(
      &shared_state[0][0][0], source_state, first_chunk, tid, kThreads);
  const int previous_bank = replay.bank ? replay.bank[source_slot] : 0;
  const int pending_count = replay.pending ? replay.pending[source_slot] : 0;
  const int current_bank = replay.bank ? previous_bank ^ 1 : 0;
  const int alt_row = replay.slot_to_alt ? replay.slot_to_alt[source_slot] : source_slot;
  if (replay.slot_to_alt && (alt_row<=0 || alt_row>=replay.alt_rows)) { __trap(); return; }
  const int64_t head_offset = static_cast<int64_t>(value_head) * replay.head;
  const float* previous_record = (previous_bank ? replay.alternate : replay.data) +
      static_cast<int64_t>(previous_bank ? alt_row : source_slot) * (previous_bank ? replay.alternate_slot : replay.slot) + head_offset;
  float* replay_record = (current_bank ? replay.alternate : replay.data) +
      static_cast<int64_t>(current_bank ? alt_row : source_slot) * (current_bank ? replay.alternate_slot : replay.slot) + head_offset;
  const bool write_replay_key = WriteReplay && split_rank == 0;

  // One warp per token. kMaxMtpTokens exceeds kWarps, so warps stride.
  // kTokenPasses bounds the trip count, so the compiler unrolls the passes.
#pragma unroll
  for (int pass = 0, t = warp; pass < kTokenPasses && t < num_tokens;
       ++pass, t += kWarps) {
    const int token = bos + t;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] =
          __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] = __bfloat162float(
          mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      shared_v[t][dim] =
          mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + dim];
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(
        0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale = __shfl_sync(
        0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      shared_q[t][dim] = q_values[i] * q_scale;
      shared_k[t][dim] = k_values[i] * k_scale;
      if constexpr (WriteReplay) {
        if (write_replay_key) {
          replay_record[t * replay.position + kDimV + dim] = shared_k[t][dim];
        }
      }
    }
    if (lane == 0) {
      const float a_value = __bfloat162float(
          a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value = __bfloat162float(
          b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g = -__expf(a_log[value_head]) *
                      softplus_fast(a_value + load_dt_bias(dt_bias, value_head,
                                                           dt_bias_type));
      shared_decay[t] = __expf(g);
      shared_beta[t] = sigmoid_fast(b_value);
      if constexpr (WriteReplay) {
        // The decay as multiplied below, so the commit replays this exact
        // float.
        if (write_replay_key) {
          replay_record[t * replay.position + kDimV + kDimK] = shared_decay[t];
        }
      }
    }
  }
  __syncthreads();

  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }

#pragma unroll
  for (int cta_chunk = 0; cta_chunk < kChunksPerCta; ++cta_chunk) {
    const int chunk = first_chunk + cta_chunk;
    cp_async_wait_all();
    __syncthreads();
    if (cta_chunk + 1 < kChunksPerCta) {
      copy_state_chunk<StateT, kChunkV, kDimK, 2>(
          &shared_state[0][0][0], source_state, chunk + 1, tid, kThreads);
    }

    float h[kRowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float4 state_value =
          load_state4(&shared_state[chunk & 1][rows[row]][k_base]);
      h[row][0] = state_value.x;
      h[row][1] = state_value.y;
      h[row][2] = state_value.z;
      h[row][3] = state_value.w;
    }

    // Every CTA reads the old bank/count. No CTA resets shared metadata:
    // publication happens after ALL layers, ordered on the same CUDA stream.
    for (int t = 0; t < pending_count; ++t) {
      const float* rec = previous_record + t * replay.position;
      const float4 kk = make_float4(rec[kDimV+k_base], rec[kDimV+k_base+1], rec[kDimV+k_base+2], rec[kDimV+k_base+3]);
      const float keys[4] = {kk.x, kk.y, kk.z, kk.w};
      const float decay = rec[kDimV + kDimK];
      #pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
        const float corr = rec[chunk * kChunkV + rows[row]];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          h[row][i] = fmaf(corr, keys[i], __fmul_rn(h[row][i], decay));
      }
    }
    if (pending_count) {
      #pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row)
        store_state4(source_state + (chunk * kChunkV + rows[row]) * kDimK + k_base,
                     make_float4(h[row][0],h[row][1],h[row][2],h[row][3]));
    }

    for (int t = 0; t < num_tokens; ++t) {
      const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
      const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
      const float q_values[4] = {q4.x, q4.y, q4.z, q4.w};
      const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};

      float dot_hk[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] *= shared_decay[t];
          dot_hk[row] += h[row][i] * k_values[i];
        }
      }
      const Sum2 dot_hk_01 = warp_reduce_sum_pair(dot_hk[0], dot_hk[1]);
      const Sum2 dot_hk_23 = warp_reduce_sum_pair(dot_hk[2], dot_hk[3]);
      const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y,
                                              dot_hk_23.x, dot_hk_23.y};

      float dot_hq[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
        const int value = chunk * kChunkV + rows[row];
        const float delta =
            (__bfloat162float(shared_v[t][value]) - reduced_hk[row]) *
            shared_beta[t];
        if constexpr (WriteReplay) {
          // The reduced dot product, hence delta, is uniform across the warp.
          if (lane == 0) {
            replay_record[t * replay.position + value] = delta;
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] += k_values[i] * delta;
          dot_hq[row] += h[row][i] * q_values[i];
        }
      }
      const Sum2 dot_hq_01 = warp_reduce_sum_pair(dot_hq[0], dot_hq[1]);
      const Sum2 dot_hq_23 = warp_reduce_sum_pair(dot_hq[2], dot_hq[3]);
      if (lane == 0) {
        shared_out[t][chunk * kChunkV + rows[0]] =
            __float2bfloat16(dot_hq_01.x);
        shared_out[t][chunk * kChunkV + rows[1]] =
            __float2bfloat16(dot_hq_01.y);
        shared_out[t][chunk * kChunkV + rows[2]] =
            __float2bfloat16(dot_hq_23.x);
        shared_out[t][chunk * kChunkV + rows[3]] =
            __float2bfloat16(dot_hq_23.y);
      }

      const int destination_slot =
          WriteReplay ? 0 : state_indices[request * state_indices_row + t];
      if (destination_slot > 0) {
        StateT* destination_state =
            state +
            static_cast<int64_t>(destination_slot) * strides.state_slot +
            value_head * kDimV * kDimK;
#pragma unroll
        for (int row = 0; row < kRowsPerWarp; ++row) {
          const int value = chunk * kChunkV + rows[row];
          store_state4(destination_state + value * kDimK + k_base,
                       make_float4(h[row][0], h[row][1], h[row][2], h[row][3]));
        }
      }
    }
  }
  __syncthreads();

  constexpr int kValuesPerLane = kSliceV / 32;
  const auto write_token = [&](int t, float sum_square) {
    const float rstd =
        rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
    const int token = bos + t;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const int value = slice_begin + lane + i * 32;
      const float output_value = __bfloat162float(shared_out[t][value]);
      const float gate_input = __bfloat162float(
          output_gate[static_cast<int64_t>(token) * strides.gate_row +
                      value_head * kDimV + value]);
      const float gate =
          SigmoidGate ? sigmoid_fast(gate_input) : silu_fast(gate_input);
      const float weight =
          norm_weight_is_bf16
              ? __bfloat162float(
                    static_cast<const __nv_bfloat16*>(norm_weight)[value])
              : static_cast<const float*>(norm_weight)[value];
      const int64_t out_offset =
          (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(output_value * rstd * weight * gate);
    }
  };

#pragma unroll
  for (int pass = 0, t = warp; pass < kTokenPasses && t < num_tokens;
       ++pass, t += kWarps) {
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const float value =
          __bfloat162float(shared_out[t][slice_begin + lane + i * 32]);
      sum_square += value * value;
    }
    sum_square = warp_reduce_sum(sum_square);
    if constexpr (SplitV == 1) {
      write_token(t, sum_square);
    } else if (lane == 0) {
      shared_sum_square[t] = sum_square;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Sum the partial sums of squares of all CTAs in the cluster via DSMEM.
  if constexpr (SplitV > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    for (int t = warp; t < num_tokens; t += kWarps) {
      float sum_square = 0.0f;
  #pragma unroll
      for (int rank = 0; rank < SplitV; ++rank) {
        sum_square += cluster.map_shared_rank(shared_sum_square, rank)[t];
      }
      write_token(t, sum_square);
    }
    cluster.sync();  // keep shared_sum_square alive for remote readers
  }
#endif
}

// Split V over a cluster while the split grid still fits in one wave (2 CTAs
// per SM). On B300 this picks 4 up to 2 requests and 2 at 4 requests (value
// heads HV=32).
int choose_split_v(int num_blocks, int device) {
  int major = 0, num_sms = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
  if (major < 9) {
    return 1;
  }
  for (const int split : {4, 2}) {
    if (num_blocks * split <= 2 * num_sms) {
      return split;
    }
  }
  return 1;
}

template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate,
          int SplitV, bool WriteReplay, typename... Args>
cudaError_t launch_split(dim3 grid, cudaStream_t stream, Args... args) {
  const auto kernel =
      gdn_decode_post_conv_mtp_kernel<StateT, ValueHeadsPerKeyHead, SigmoidGate,
                                      SplitV, WriteReplay>;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim = {1, 1, SplitV};
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  config.attrs = SplitV > 1 ? &attribute : nullptr;
  config.numAttrs = SplitV > 1 ? 1 : 0;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate,
          bool WriteReplay>
void launch_gdn_decode_post_conv_mtp(
    torch::Tensor const& mixed_qkv, torch::Tensor const& a_log,
    torch::Tensor const& dt_bias,
    torch::Tensor const& state_indices,
    torch::Tensor const& cu_seqlens, const int* num_accepted_tokens,
    torch::Tensor& state, torch::Tensor const& norm_weight,
    torch::Tensor& out, const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* output_gate, int num_key_heads, int num_value_heads,
    double scale, double norm_eps, GdnDecodeStrides strides,
    GdnReplayRecord replay) {
  using at::ScalarType;

  const auto dt_bias_scalar_type = dt_bias.scalar_type();
  const int dt_bias_type =
      dt_bias_scalar_type == ScalarType::Float
          ? kDtBiasFloat32
          : (dt_bias_scalar_type == ScalarType::BFloat16 ? kDtBiasBFloat16
                                                         : kDtBiasFloat16);
  c10::cuda::CUDAGuard const device_guard(
      mixed_qkv.get_device());
  const cudaStream_t stream =
      get_current_cuda_stream(mixed_qkv.get_device());
  const int num_requests = static_cast<int>(state_indices.size(0));
  const int split_v = choose_split_v(num_requests * num_value_heads,
                                     mixed_qkv.get_device());
  const auto launch = [&]<int SplitV>() {
    return launch_split<StateT, ValueHeadsPerKeyHead, SigmoidGate, SplitV,
                        WriteReplay>(
        dim3(num_requests, num_value_heads, SplitV), stream,
        static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()), a, b,
        static_cast<const float*>(a_log.data_ptr()), dt_bias.data_ptr(),
        static_cast<const int*>(state_indices.data_ptr()),
        static_cast<const int*>(cu_seqlens.data_ptr()), num_accepted_tokens,
        static_cast<StateT*>(state.data_ptr()), output_gate,
        norm_weight.data_ptr(), static_cast<__nv_bfloat16*>(out.data_ptr()),
        num_key_heads, num_value_heads, static_cast<int>(state_indices.size(1)),
        state_indices.stride(0), dt_bias_type,
        norm_weight.scalar_type() == ScalarType::BFloat16,
        static_cast<float>(scale), static_cast<float>(norm_eps), strides,
        replay);
  };
  const cudaError_t error = split_v == 4   ? launch.template operator()<4>()
                            : split_v == 2 ? launch.template operator()<2>()
                                           : launch.template operator()<1>();
  STD_TORCH_CHECK(error == cudaSuccess,
                  "GDN decode MTP post-conv kernel launch failed: ",
                  cudaGetErrorString(error));
}

// num_accepted_tokens is null in replay mode (replay non-null), where every
// window starts from the checkpoint in state_indices[:, 0].
void run_gdn_decode_post_conv_mtp(
    torch::Tensor const& mixed_qkv, torch::Tensor const& a,
    torch::Tensor const& b, torch::Tensor const& a_log,
    torch::Tensor const& dt_bias,
    torch::Tensor const& state_indices,
    torch::Tensor const& cu_seqlens,
    torch::Tensor const* num_accepted_tokens,
    torch::Tensor& state, torch::Tensor* replay,
    torch::Tensor const& output_gate,
    torch::Tensor const& norm_weight, torch::Tensor& out,
    double scale, double norm_eps, const std::string& output_gate_activation,
    torch::Tensor* alternate = nullptr, torch::Tensor* pending = nullptr,
    torch::Tensor* bank = nullptr, torch::Tensor* slot_to_alt = nullptr) {
  using at::ScalarType;

  STD_TORCH_CHECK(
      mixed_qkv.is_cuda() && mixed_qkv.scalar_type() == ScalarType::BFloat16,
      "mixed_qkv must be a CUDA bfloat16 tensor");
  STD_TORCH_CHECK(a.is_cuda() && a.scalar_type() == ScalarType::BFloat16,
                  "a must be a CUDA bfloat16 tensor");
  STD_TORCH_CHECK(b.is_cuda() && b.scalar_type() == ScalarType::BFloat16,
                  "b must be a CUDA bfloat16 tensor");
  STD_TORCH_CHECK(a_log.is_cuda() && a_log.scalar_type() == ScalarType::Float,
                  "A_log must be a CUDA float32 tensor");
  const auto dt_bias_scalar_type = dt_bias.scalar_type();
  STD_TORCH_CHECK(
      dt_bias.is_cuda() && (dt_bias_scalar_type == ScalarType::Float ||
                            dt_bias_scalar_type == ScalarType::BFloat16 ||
                            dt_bias_scalar_type == ScalarType::Half),
      "dt_bias must be a CUDA float32, bfloat16, or float16 tensor");
  STD_TORCH_CHECK(
      state_indices.is_cuda() && state_indices.scalar_type() == ScalarType::Int,
      "state_indices must be a CUDA int32 tensor");
  STD_TORCH_CHECK(
      cu_seqlens.is_cuda() && cu_seqlens.scalar_type() == ScalarType::Int,
      "cu_seqlens must be a CUDA int32 tensor");
  const auto state_scalar_type = state.scalar_type();
  TORCH_CHECK(state_scalar_type == at::kFloat, "Round7B requires FP32 checkpoint");
  for (const auto& t : {a, b, a_log, dt_bias, state_indices, cu_seqlens, state, output_gate, norm_weight, out})
    TORCH_CHECK(t.device() == mixed_qkv.device(), "all tensors must share device");
  if (replay) TORCH_CHECK(replay->device() == mixed_qkv.device(), "replay device mismatch");
  STD_TORCH_CHECK(
      state.is_cuda() && (state_scalar_type == ScalarType::Float ||
                          state_scalar_type == ScalarType::BFloat16 ||
                          state_scalar_type == ScalarType::Half),
      "state must be a CUDA float32, bfloat16, or float16 tensor");
  STD_TORCH_CHECK(output_gate.is_cuda() &&
                      output_gate.scalar_type() == ScalarType::BFloat16,
                  "output_gate must be a CUDA bfloat16 tensor");
  STD_TORCH_CHECK(norm_weight.is_cuda() &&
                      (norm_weight.scalar_type() == ScalarType::Float ||
                       norm_weight.scalar_type() == ScalarType::BFloat16),
                  "norm_weight must be a CUDA float32 or bfloat16 tensor");
  STD_TORCH_CHECK(out.is_cuda() && out.scalar_type() == ScalarType::BFloat16,
                  "out must be a CUDA bfloat16 tensor");
  STD_TORCH_CHECK(
      output_gate_activation == "silu" || output_gate_activation == "sigmoid",
      "output_gate_activation must be 'silu' or 'sigmoid'");

  STD_TORCH_CHECK(mixed_qkv.dim() == 2,
                  "mixed_qkv must have shape [L, 2 * H * 128 + HV * 128]");
  const int num_tokens = static_cast<int>(mixed_qkv.size(0));
  STD_TORCH_CHECK(num_tokens > 0,
                  "GDN decode MTP fusion requires at least one token");
  STD_TORCH_CHECK(
      state.dim() == 4 && state.size(2) == kDimV && state.size(3) == kDimK,
      "state must have shape [slots, HV, 128, 128]");
  const int num_value_heads = static_cast<int>(state.size(1));
  const int64_t key_width =
      mixed_qkv.size(1) - static_cast<int64_t>(num_value_heads) * kDimV;
  STD_TORCH_CHECK(key_width > 0 && key_width % (2 * kDimK) == 0,
                  "mixed_qkv width is inconsistent with state");
  const int num_key_heads = static_cast<int>(key_width / (2 * kDimK));
  const int value_heads_per_key_head = num_value_heads / num_key_heads;
  STD_TORCH_CHECK(
      num_value_heads % num_key_heads == 0 &&
          ((value_heads_per_key_head >= 1 && value_heads_per_key_head <= 4) ||
           value_heads_per_key_head == 8),
      "GDN decode MTP fusion requires HV/H in {1, 2, 3, 4, 8}");

  STD_TORCH_CHECK(state_indices.dim() == 2 && state_indices.size(0) > 0 &&
                      state_indices.size(1) > 0 &&
                      state_indices.size(1) <= kMaxMtpTokens,
                  "state_indices must have shape [N, S] with 1 <= S <= 9");
  const int num_requests = static_cast<int>(state_indices.size(0));
  STD_TORCH_CHECK(
      cu_seqlens.dim() == 1 && cu_seqlens.numel() == num_requests + 1,
      "cu_seqlens must have N + 1 elements");
  if (num_accepted_tokens != nullptr) {
    STD_TORCH_CHECK(num_accepted_tokens->is_cuda() &&
                        num_accepted_tokens->scalar_type() == ScalarType::Int,
                    "num_accepted_tokens must be a CUDA int32 tensor");
    STD_TORCH_CHECK(num_accepted_tokens->dim() == 1 &&
                        num_accepted_tokens->numel() == num_requests &&
                        num_accepted_tokens->is_contiguous(),
                    "num_accepted_tokens must be contiguous with N elements");
  }
  STD_TORCH_CHECK(
      a.dim() == 2 && a.size(0) == num_tokens && a.size(1) == num_value_heads,
      "a must have shape [L, HV]");
  STD_TORCH_CHECK(
      b.dim() == 2 && b.size(0) == num_tokens && b.size(1) == num_value_heads,
      "b must have shape [L, HV]");
  STD_TORCH_CHECK(a_log.is_contiguous() && a_log.numel() == num_value_heads,
                  "A_log must be contiguous with HV elements");
  STD_TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.numel() == num_value_heads,
                  "dt_bias must be contiguous with HV elements");
  // Rows may be strided (RecoverSSM passes the checkpoint column of the
  // [N, 1 + num_spec] spec state indices).
  STD_TORCH_CHECK(state_indices.stride(1) == 1 &&
                      state_indices.stride(0) >= state_indices.size(1),
                  "state_indices must have contiguous rows");
  STD_TORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");
  STD_TORCH_CHECK(output_gate.dim() == 3 && output_gate.size(0) == num_tokens &&
                      output_gate.size(1) == num_value_heads &&
                      output_gate.size(2) == kDimV,
                  "output_gate must have shape [L, HV, 128]");
  STD_TORCH_CHECK(norm_weight.is_contiguous() && norm_weight.numel() == kDimV,
                  "norm_weight must be contiguous with 128 elements");
  STD_TORCH_CHECK(out.dim() == 3 && out.size(0) == num_tokens &&
                      out.size(1) == num_value_heads && out.size(2) == kDimV,
                  "out must have shape [L, HV, 128]");
  STD_TORCH_CHECK(mixed_qkv.stride(1) == 1,
                  "mixed_qkv channels must be contiguous");
  STD_TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1,
                  "a and b heads must be contiguous");
  STD_TORCH_CHECK(state.stride(0) >= num_value_heads * kDimV * kDimK &&
                      state.stride(1) == kDimV * kDimK &&
                      state.stride(2) == kDimK && state.stride(3) == 1,
                  "state must have contiguous [HV, 128, 128] slot contents");
  const int state_elements_per_copy =
      state_scalar_type == ScalarType::Float ? 4 : 8;
  STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
                      state.stride(0) % state_elements_per_copy == 0,
                  "state slots must preserve 16-byte alignment");
  STD_TORCH_CHECK(output_gate.stride(2) == 1 && output_gate.stride(1) == kDimV,
                  "output_gate head rows must be contiguous");
  STD_TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  STD_TORCH_CHECK(norm_eps >= 0.0, "norm_eps must be non-negative");

  const GdnDecodeStrides strides{mixed_qkv.stride(0), a.stride(0), b.stride(0),
                                 output_gate.stride(0), state.stride(0)};
  STD_TORCH_CHECK((num_accepted_tokens == nullptr) == (replay != nullptr),
                  "exactly one of num_accepted_tokens and replay is required");
  GdnReplayRecord replay_record{nullptr, 0, 0, 0, 0};
  if (replay != nullptr) {
    STD_TORCH_CHECK(
        replay->is_cuda() && replay->scalar_type() == ScalarType::Float,
        "replay must be a CUDA float32 tensor");
    STD_TORCH_CHECK(
        replay->dim() == 4 && replay->size(0) == state.size(0) &&
            replay->size(1) == num_value_heads && replay->size(2) >= 1 &&
            replay->size(2) <= kMaxMtpTokens &&
            replay->size(3) == kDimV + kDimK + 1 && replay->stride(3) == 1,
        "replay must have shape [slots, HV, P <= 9, 257] with contiguous "
        "records");
    STD_TORCH_CHECK(state_indices.size(1) == 1,
                    "replay mode takes one checkpoint column per request");
    replay_record = {static_cast<float*>(replay->data_ptr()), replay->stride(0),
                     replay->stride(1), replay->stride(2),
                     static_cast<int>(replay->size(2))};
  }
  if (alternate) {
    TORCH_CHECK(pending && bank && replay, "lazy metadata required");
    TORCH_CHECK(alternate->dim()==4 && alternate->size(0)>1 && alternate->size(1)==replay->size(1) && alternate->size(2)==replay->size(2) && alternate->size(3)==replay->size(3) && alternate->scalar_type()==at::kFloat && alternate->device()==state.device(), "alternate layout");
    TORCH_CHECK(alternate->stride(1)==replay->stride(1) && alternate->stride(2)==replay->stride(2) && alternate->stride(3)==1, "alternate inner strides");
    for (auto* t : {pending, bank, slot_to_alt}) TORCH_CHECK(t->device()==state.device() && t->scalar_type()==at::kInt && t->is_contiguous() && t->numel()==state.size(0), "pending/bank contract");
    replay_record.alternate = alternate->data_ptr<float>();
    replay_record.alternate_slot = alternate->stride(0);
    replay_record.pending = pending->data_ptr<int>();
    replay_record.bank = bank->data_ptr<int>();
    replay_record.slot_to_alt = slot_to_alt->data_ptr<int>();
    replay_record.alt_rows = alternate->size(0);
  }
  const int* num_accepted_ptr =
      num_accepted_tokens == nullptr
          ? nullptr
          : static_cast<const int*>(num_accepted_tokens->data_ptr());
  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* b_ptr = static_cast<const __nv_bfloat16*>(b.data_ptr());
  const auto* output_gate_ptr =
      static_cast<const __nv_bfloat16*>(output_gate.data_ptr());
  const auto launch =
      [&]<typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate>() {
        if (replay != nullptr) {
          launch_gdn_decode_post_conv_mtp<StateT, ValueHeadsPerKeyHead,
                                          SigmoidGate, true>(
              mixed_qkv, a_log, dt_bias, state_indices, cu_seqlens, nullptr,
              state, norm_weight, out, a_ptr, b_ptr, output_gate_ptr,
              num_key_heads, num_value_heads, scale, norm_eps, strides,
              replay_record);
        } else {
          launch_gdn_decode_post_conv_mtp<StateT, ValueHeadsPerKeyHead,
                                          SigmoidGate, false>(
              mixed_qkv, a_log, dt_bias, state_indices, cu_seqlens,
              num_accepted_ptr, state, norm_weight, out, a_ptr, b_ptr,
              output_gate_ptr, num_key_heads, num_value_heads, scale, norm_eps,
              strides, replay_record);
        }
      };
  const auto dispatch_state_type = [&]<int ValueHeadsPerKeyHead>() {
    if (output_gate_activation == "sigmoid")
      launch.template operator()<float, ValueHeadsPerKeyHead, true>();
    else
      launch.template operator()<float, ValueHeadsPerKeyHead, false>();
  };
  switch (value_heads_per_key_head) {
    case 1:
      dispatch_state_type.template operator()<1>();
      break;
    case 2:
      dispatch_state_type.template operator()<2>();
      break;
    case 3:
      dispatch_state_type.template operator()<3>();
      break;
    case 4:
      dispatch_state_type.template operator()<4>();
      break;
    default:
      dispatch_state_type.template operator()<8>();
      break;
  }
}

}  // namespace

void fused_gdn_decode_post_conv_mtp(
    torch::Tensor const& mixed_qkv, torch::Tensor const& a,
    torch::Tensor const& b, torch::Tensor const& a_log,
    torch::Tensor const& dt_bias,
    torch::Tensor const& state_indices,
    torch::Tensor const& cu_seqlens,
    torch::Tensor const& num_accepted_tokens,
    torch::Tensor& state, torch::Tensor const& output_gate,
    torch::Tensor const& norm_weight, torch::Tensor& out,
    double scale, double norm_eps, const std::string& output_gate_activation) {
  run_gdn_decode_post_conv_mtp(mixed_qkv, a, b, a_log, dt_bias, state_indices,
                               cu_seqlens, &num_accepted_tokens, state, nullptr,
                               output_gate, norm_weight, out, scale, norm_eps,
                               output_gate_activation);
}

void fused_gdn_decode_post_conv_mtp_replay(
    torch::Tensor const& mixed_qkv, torch::Tensor const& a,
    torch::Tensor const& b, torch::Tensor const& a_log,
    torch::Tensor const& dt_bias,
    torch::Tensor const& state_indices,
    torch::Tensor const& cu_seqlens, torch::Tensor& state,
    torch::Tensor& replay, torch::Tensor const& output_gate,
    torch::Tensor const& norm_weight, torch::Tensor& out,
    double scale, double norm_eps, const std::string& output_gate_activation) {
  run_gdn_decode_post_conv_mtp(mixed_qkv, a, b, a_log, dt_bias, state_indices,
                               cu_seqlens, nullptr, state, &replay, output_gate,
                               norm_weight, out, scale, norm_eps,
                               output_gate_activation);
}


void fused_gdn_decode_post_conv_mtp_lazy_verify(
 torch::Tensor x, torch::Tensor a, torch::Tensor b, torch::Tensor alog, torch::Tensor bias,
 torch::Tensor ids, torch::Tensor cu, torch::Tensor state, torch::Tensor r0,
 torch::Tensor r1, torch::Tensor pending, torch::Tensor bank, torch::Tensor slot_to_alt,
 torch::Tensor gate, torch::Tensor weight, torch::Tensor out, double scale, double eps,
 const std::string& activation) {
 run_gdn_decode_post_conv_mtp(x,a,b,alog,bias,ids,cu,nullptr,state,&r0,gate,weight,out,
                             scale,eps,activation,&r1,&pending,&bank,&slot_to_alt);
}

__device__ __forceinline__ float4 ld_cs_f4(const float* p) {
 float4 v;
 asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
              : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
              : "l"(p));
 return v;
}
__device__ __forceinline__ void st_cs_f4(float* p, float4 v) {
 asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
              :
              : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}
__device__ __forceinline__ void commit_tile(const int64_t* states, const int64_t* sstride,
 const int64_t* r0s, const int64_t* r1s, const int64_t* rstride,
 const int64_t* r1stride, const int* banks, const int* slot_to_alt, int alt_rows, int64_t rh, int64_t rp,
 int slot, int n, int layer, int head) {
 float* state=reinterpret_cast<float*>(states[layer])+slot*sstride[layer]+head*128*128;
 const bool bank=banks && banks[slot];
 const int alt_row=bank?slot_to_alt[slot]:slot;
 if(bank && (alt_row<=0 || alt_row>=alt_rows)){__trap();return;}
 const float* records=reinterpret_cast<const float*>(bank?r1s[layer]:r0s[layer])+
     (bank?alt_row:slot)*(bank?r1stride[layer]:rstride[layer])+head*rh;
 const int offset=(blockIdx.x*blockDim.x+threadIdx.x)*4;
 if(offset>=128*128) return;
 float4 h=ld_cs_f4(state+offset);
 const int v=offset>>7, k=offset&127;
 for(int t=0;t<n;++t){
   const float* r=records+t*rp;
   const float c=r[v], d=r[256];
   h.x=fmaf(c,r[128+k],__fmul_rn(h.x,d));
   h.y=fmaf(c,r[129+k],__fmul_rn(h.y,d));
   h.z=fmaf(c,r[130+k],__fmul_rn(h.z,d));
   h.w=fmaf(c,r[131+k],__fmul_rn(h.w,d));
 }
 st_cs_f4(state+offset,h);
}
__global__ void grouped_commit(const int64_t* states, const int64_t* sstride,
 const int64_t* r0s, const int64_t* r1s, const int64_t* rstride,
 const int64_t* r1stride, const int* ids, const int* counts,
 int64_t rh, int64_t rp) {
 const int slot=ids[blockIdx.y];
 if(slot<=0)return;
 const int n=counts[blockIdx.y];
 if(!n)return;
 commit_tile(states,sstride,r0s,r1s,rstride,r1stride,nullptr,nullptr,0,rh,rp,
             slot,n,blockIdx.z/48,blockIdx.z%48);
}
__global__ void compact_dirty_slots(const int* __restrict__ pending, int nb,
 int* __restrict__ out_slots, int* __restrict__ out_counts, int* __restrict__ out_nd) {
 const int tid=threadIdx.x;
 const int warp=tid>>5, lane=tid&31;
 __shared__ int s_warp_cnt[32];
 __shared__ int s_warp_off[32];
 __shared__ int s_chunk_total;
 int total=0;
 for(int base=0;base<nb;base+=1024){
   const int slot=base+tid;
   const int n=(slot>0 && slot<nb)?pending[slot]:0;
   const unsigned mask=__ballot_sync(0xffffffffu,n!=0);
   if(lane==0)s_warp_cnt[warp]=__popc(mask);
   __syncthreads();
   if(warp==0){
     const int val=s_warp_cnt[lane];
     int sum=val;
     #pragma unroll
     for(int d=1;d<32;d<<=1){
       const int prev=__shfl_up_sync(0xffffffffu,sum,d);
       if(lane>=d)sum+=prev;
     }
     s_warp_off[lane]=sum-val;
     if(lane==31)s_chunk_total=sum;
   }
   __syncthreads();
   if(n!=0){
     const int idx=total+s_warp_off[warp]+__popc(mask&((1u<<lane)-1u));
     out_slots[idx]=slot;
     out_counts[idx]=n;
   }
   total+=s_chunk_total;
   __syncthreads();
 }
 if(tid==0)*out_nd=total;
}
__global__ void flush_slots(const int64_t* __restrict__ states, const int64_t* __restrict__ sstride,
 const int64_t* __restrict__ r0s, const int64_t* __restrict__ r1s,
 const int64_t* __restrict__ rstride, const int64_t* __restrict__ r1stride,
 const int* __restrict__ dirty_slots, const int* __restrict__ dirty_counts,
 const int* __restrict__ dirty_nd, const int* __restrict__ banks,
 const int* __restrict__ slot_to_alt, int alt_rows,
 int64_t rh, int64_t rp) {
 const int nd=*dirty_nd;
 if(static_cast<int>(blockIdx.y)>=nd)return;  // Empty flush exits immediately before layer/head expansion.
 const int layer=blockIdx.z/48;
 const int head=blockIdx.z%48;
 const int offset=(blockIdx.x*blockDim.x+threadIdx.x)*4;
 const int v=offset>>7, k=offset&127;
 float* const state_base=reinterpret_cast<float*>(states[layer])+head*128*128+offset;
 const int64_t ss=sstride[layer];
 const float* const r0_base=reinterpret_cast<const float*>(r0s[layer])+head*rh;
 const float* const r1_base=reinterpret_cast<const float*>(r1s[layer])+head*rh;
 const int64_t rs0=rstride[layer];
 const int64_t rs1=r1stride[layer];
 for(int si=blockIdx.y;si<nd;si+=gridDim.y){
   const int sl=dirty_slots[si];
   const int cnt=dirty_counts[si];
   const bool bank=banks && banks[sl];
   float* const st=state_base+sl*ss;
   const int alt_row=bank?slot_to_alt[sl]:sl;
   if(bank && (alt_row<=0 || alt_row>=alt_rows)){__trap();return;}
   const float* const records=(bank?r1_base:r0_base)+(bank?alt_row:sl)*(bank?rs1:rs0);
   float4 h=ld_cs_f4(st);
   for(int t=0;t<cnt;++t){
     const float* r=records+t*rp;
     const float c=r[v], d=r[256];
     h.x=fmaf(c,r[128+k],__fmul_rn(h.x,d));
     h.y=fmaf(c,r[129+k],__fmul_rn(h.y,d));
     h.z=fmaf(c,r[130+k],__fmul_rn(h.z,d));
     h.w=fmaf(c,r[131+k],__fmul_rn(h.w,d));
   }
   st_cs_f4(st,h);
 }
}
struct FlushScratch {
  int* buf = nullptr;
  int cap = 0;
  int device = -1;
};
FlushScratch& get_flush_scratch(int device, int nb) {
  static FlushScratch s;
  if (s.buf == nullptr || s.device != device || s.cap < nb) {
    if (s.buf != nullptr) cudaFree(s.buf);
    int cap = nb < 4096 ? 4096 : nb;
    TORCH_CHECK(cudaMalloc(&s.buf, static_cast<size_t>(cap * 2 + 1) * sizeof(int)) == cudaSuccess,
                "flush scratch allocation failed");
    s.cap = cap;
    s.device = device;
  }
  return s;
}
void fused_gdn_commit_cuda(torch::Tensor states, torch::Tensor sstride,
 torch::Tensor r0s, torch::Tensor r1s, torch::Tensor rstride, torch::Tensor r1stride,
 torch::Tensor ids, torch::Tensor counts, torch::Tensor banks, torch::Tensor slot_to_alt,
 int64_t alt_rows,int64_t rh,int64_t rp,bool slot_counts) {
 c10::cuda::CUDAGuard guard(states.device());
 for(auto t:{states,sstride,r0s,r1s,rstride,r1stride})
   TORCH_CHECK(t.is_cuda() && t.device()==states.device() && t.scalar_type()==at::kLong && t.is_contiguous() && t.numel()==states.numel(), "pointer table contract");
 for(auto t:{ids,counts,banks,slot_to_alt})
   TORCH_CHECK(t.device()==states.device() && t.scalar_type()==at::kInt && t.is_contiguous(), "commit metadata contract");
 TORCH_CHECK(ids.dim()==1 && counts.dim()==1 && banks.dim()==1 && (slot_counts || counts.numel()>=ids.numel()), "commit dimensions");
 if(!ids.numel())return;
 auto stream=at::cuda::getCurrentCUDAStream().stream();
 if(slot_counts){
   TORCH_CHECK(counts.numel()==ids.numel() && banks.numel()==ids.numel(), "flush covers physical slots");
   const int nb=static_cast<int>(counts.numel());
   FlushScratch& sc=get_flush_scratch(states.get_device(), nb);
   int* d_slots=sc.buf;
   int* d_counts=sc.buf+sc.cap;
   int* d_nd=sc.buf+sc.cap*2;
   compact_dirty_slots<<<1,1024,0,stream>>>(counts.data_ptr<int>(),nb,d_slots,d_counts,d_nd);
   flush_slots<<<dim3(8,32,states.numel()*48),512,0,stream>>>(
     states.data_ptr<int64_t>(),sstride.data_ptr<int64_t>(),r0s.data_ptr<int64_t>(),r1s.data_ptr<int64_t>(),rstride.data_ptr<int64_t>(),r1stride.data_ptr<int64_t>(),d_slots,d_counts,d_nd,banks.data_ptr<int>(),slot_to_alt.data_ptr<int>(),alt_rows,rh,rp);
 }else{
   grouped_commit<<<dim3(8,ids.numel(),states.numel()*48),512,0,stream>>>(
     states.data_ptr<int64_t>(),sstride.data_ptr<int64_t>(),r0s.data_ptr<int64_t>(),r1s.data_ptr<int64_t>(),rstride.data_ptr<int64_t>(),r1stride.data_ptr<int64_t>(),ids.data_ptr<int>(),counts.data_ptr<int>(),rh,rp);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void single_flush_kernel(const int64_t* states,const int64_t* ss,
 const int64_t* r0,const int64_t* r1,const int64_t* rs0,const int64_t* rs1,
 const int* pending,const int* bank,const int* mapping,int alt_rows,int slot,int64_t rh,int64_t rp){
 const int n=pending[slot];if(slot<=0 || !n)return;
 commit_tile(states,ss,r0,r1,rs0,rs1,bank,mapping,alt_rows,rh,rp,slot,n,blockIdx.z/48,blockIdx.z%48);
}
__global__ void clear_single(int* pending,int slot){pending[slot]=0;}
void flush_one(torch::Tensor states,torch::Tensor ss,torch::Tensor r0,torch::Tensor r1,
 torch::Tensor rs0,torch::Tensor rs1,torch::Tensor pending,torch::Tensor bank,
 torch::Tensor mapping,int64_t alt_rows,int64_t rh,int64_t rp,int64_t slot){
 TORCH_CHECK(slot>0 && slot<pending.numel(),"single flush slot out of range");
 c10::cuda::CUDAGuard guard(pending.device());auto stream=at::cuda::getCurrentCUDAStream().stream();
 single_flush_kernel<<<dim3(8,1,states.numel()*48),512,0,stream>>>(states.data_ptr<int64_t>(),ss.data_ptr<int64_t>(),r0.data_ptr<int64_t>(),r1.data_ptr<int64_t>(),rs0.data_ptr<int64_t>(),rs1.data_ptr<int64_t>(),pending.data_ptr<int>(),bank.data_ptr<int>(),mapping.data_ptr<int>(),alt_rows,slot,rh,rp);
 clear_single<<<1,1,0,stream>>>(pending.data_ptr<int>(),slot);
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void publish_kernel(const int* ids,const int* lens,int* pending,int* bank,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n && ids[i]>0){pending[ids[i]]=lens[i];bank[ids[i]]^=1;}
}
void publish(torch::Tensor ids,torch::Tensor lens,torch::Tensor pending,torch::Tensor bank){
 c10::cuda::CUDAGuard guard(pending.device());
 for(auto t:{ids,lens,pending,bank})TORCH_CHECK(t.device()==pending.device() && t.scalar_type()==at::kInt && t.is_contiguous(),"publish contract");
 TORCH_CHECK(ids.numel()<=lens.numel() && pending.numel()==bank.numel(),"publish dimensions");
 if(!ids.numel())return;
 publish_kernel<<<(ids.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(ids.data_ptr<int>(),lens.data_ptr<int>(),pending.data_ptr<int>(),bank.data_ptr<int>(),ids.numel());
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
 m.def("verify",&fused_gdn_decode_post_conv_mtp_lazy_verify);
 m.def("commit",&fused_gdn_commit_cuda);
 m.def("publish",&publish);
 m.def("flush_one",&flush_one);
}
