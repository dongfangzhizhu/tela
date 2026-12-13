#pragma once

#include "core/arena.h"
#include "models/realita/streaming_plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <deque>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace tela::models::realita {

enum class KvDtype : std::uint8_t {
  bf16,
  fp8_e4m3,
};

struct JoinedKvView {
  const __nv_bfloat16* key = nullptr;
  const __nv_bfloat16* value = nullptr;
  int start_row = 0;
  int end_row = 0;
  int total_rows() const noexcept { return end_row; }
};

class KVCache {
 public:
  KVCache(const StreamingPlan& plan, int num_blocks = k_num_blocks, int heads = k_num_heads,
          int head_dim = k_head_dim, int device = -1, KvDtype dtype = KvDtype::bf16);

  int num_blocks() const noexcept { return num_blocks_; }
  int heads() const noexcept { return heads_; }
  int head_dim() const noexcept { return head_dim_; }
  KvDtype dtype() const noexcept { return dtype_; }
  const StreamingPlan& plan() const noexcept { return *plan_; }

  void prepare(CacheKey entry_key, std::span<const CacheKey> prefix_keys, bool persist);
  void begin_condition() const;
  void begin_chunk(int chunk_index) const;

  std::vector<Pos3> prefix_position_ids(int current_chunk_index) const;
  std::vector<Pos3> condition_prefix_position_ids() const;

  JoinedKvView get_and_update(int block_idx, const __nv_bfloat16* key, const __nv_bfloat16* value, int rows,
                              cudaStream_t stream);

  void commit_metadata_only(int rows);

  void finalize_condition();
  void finish_chunk(int chunk_index, cudaStream_t stream = nullptr);

  bool contains(CacheKey key, int block_idx = 0) const noexcept;
  int slot_rows(CacheKey key, int block_idx = 0) const;
  std::vector<CacheKey> keys(int block_idx = 0) const;
  std::size_t allocated_bytes() const noexcept;

 private:
  struct SlotBuffer {
    int rows = 0;
    Arena storage;

    std::size_t key_data_bytes(int heads, int head_dim, KvDtype dt) const noexcept {
      const std::size_t elem = (dt == KvDtype::fp8_e4m3) ? 1 : sizeof(__nv_bfloat16);
      return std::size_t(rows) * std::size_t(heads) * std::size_t(head_dim) * elem;
    }
    std::size_t scale_bytes(int heads, KvDtype dt) const noexcept {
      return (dt == KvDtype::fp8_e4m3) ? (std::size_t(rows) * std::size_t(heads) * sizeof(float)) : 0;
    }
    __nv_bfloat16* key_bf16() const noexcept { return reinterpret_cast<__nv_bfloat16*>(storage.at(0)); }
    __nv_bfloat16* val_bf16(std::size_t half_bytes) const noexcept {
      return reinterpret_cast<__nv_bfloat16*>(storage.at(half_bytes));
    }
    std::uint8_t* key_fp8() const noexcept { return reinterpret_cast<std::uint8_t*>(storage.at(0)); }
    std::uint8_t* val_fp8(std::size_t data_bytes) const noexcept {
      return reinterpret_cast<std::uint8_t*>(storage.at(data_bytes));
    }
    float* key_scales(std::size_t data_bytes) const noexcept {
      return reinterpret_cast<float*>(storage.at(data_bytes * 2));
    }
    float* val_scales(std::size_t data_bytes, std::size_t sc_bytes) const noexcept {
      return reinterpret_cast<float*>(storage.at(data_bytes * 2 + sc_bytes));
    }
  };

  std::size_t row_bytes() const noexcept {
    return std::size_t(heads_) * std::size_t(head_dim_) * sizeof(__nv_bfloat16);
  }
  void ensure_workspace(int total_rows);
  void reset_operation() noexcept;

  const StreamingPlan* plan_ = nullptr;
  int num_blocks_ = 0;
  int heads_ = 0;
  int head_dim_ = 0;
  int device_ = -1;
  KvDtype dtype_ = KvDtype::bf16;
  using BlockMap = std::unordered_map<CacheKey, SlotBuffer, CacheKeyHash>;
  std::deque<BlockMap> buffers_;
  std::vector<CacheKey> prefix_keys_;
  std::optional<CacheKey> entry_key_;
  bool persist_ = false;
  Arena key_workspace_;
  Arena val_workspace_;
  int workspace_rows_ = 0;
};

}
