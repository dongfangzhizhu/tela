#include "models/realita/kv_cache.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/realita/kernels/rope_kv.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

namespace tela::models::realita {

KVCache::KVCache(const StreamingPlan& plan, int num_blocks, int heads, int head_dim, int device, KvDtype dtype)
    : plan_(&plan), num_blocks_(num_blocks), heads_(heads), head_dim_(head_dim), device_(device), dtype_(dtype) {
  if (num_blocks_ < 1 || heads_ < 1 || head_dim_ < 1) {
    throw std::runtime_error("realita: KVCache dimensions must be positive");
  }
  for (int i = 0; i < num_blocks_; ++i) buffers_.emplace_back();
}

void KVCache::prepare(CacheKey entry_key, std::span<const CacheKey> prefix_keys, bool persist) {
  std::set<CacheKey> seen;
  for (const CacheKey& k : prefix_keys) {
    if (!seen.insert(k).second) {
      throw std::runtime_error("realita: cache prefix contains duplicate entries");
    }
    if (k == entry_key) {
      throw std::runtime_error("realita: cache entry cannot appear in its own prefix");
    }
  }
  const bool is_prompt = (entry_key.kind == CacheKeyKind::prompt);
  if (is_prompt) {
    for (const CacheKey& k : prefix_keys) {
      if (k.kind == CacheKeyKind::prompt) {
        throw std::runtime_error("realita: motion prompts cannot attend another motion prompt");
      }
    }
  }
  for (const CacheKey& k : prefix_keys) {
    if (buffers_[0].find(k) == buffers_[0].end()) {
      throw std::runtime_error("realita: cache prefix is missing required entry");
    }
  }
  if (persist) {
    if (is_prompt) {
      for (auto& block : buffers_) {
        for (auto it = block.begin(); it != block.end();) {
          if (it->first.kind == CacheKeyKind::prompt) {
            it = block.erase(it);
          } else {
            ++it;
          }
        }
      }
    } else if (buffers_[0].find(entry_key) != buffers_[0].end()) {
      throw std::runtime_error("realita: cache entry already exists");
    }
  }
  prefix_keys_.assign(prefix_keys.begin(), prefix_keys.end());
  entry_key_ = entry_key;
  persist_ = persist;
}

void KVCache::begin_condition() const {
  if (!entry_key_.has_value()) {
    throw std::runtime_error("realita: cache was not prepared for condition input");
  }
}

void KVCache::begin_chunk(int chunk_index) const {
  if (!entry_key_.has_value()) {
    throw std::runtime_error("realita: cache was not prepared for chunk input");
  }
  if (chunk_index < 0 || chunk_index >= plan_->num_chunks()) {
    throw std::runtime_error("realita: invalid chunk index in begin_chunk");
  }
}

std::vector<Pos3> KVCache::prefix_position_ids(int current_chunk_index) const {
  return plan_->prefix_position_ids(prefix_keys_, current_chunk_index);
}

std::vector<Pos3> KVCache::condition_prefix_position_ids() const {
  return plan_->condition_prefix_position_ids(prefix_keys_);
}

void KVCache::ensure_workspace(int total_rows) {
  if (total_rows <= workspace_rows_) return;
  const int new_cap = (workspace_rows_ > 0) ? std::max(total_rows, workspace_rows_ * 2) : total_rows;
  const std::size_t bytes = std::size_t(new_cap) * row_bytes();
  key_workspace_.resize(bytes);
  val_workspace_.resize(bytes);
  workspace_rows_ = new_cap;
}

JoinedKvView KVCache::get_and_update(int block_idx, const __nv_bfloat16* key, const __nv_bfloat16* value, int rows,
                                     cudaStream_t stream) {
  if (block_idx < 0 || block_idx >= num_blocks_) {
    throw std::runtime_error("realita: invalid transformer block " + std::to_string(block_idx));
  }
  if (!entry_key_.has_value()) {
    throw std::runtime_error("realita: cache was not prepared");
  }
  if (key == nullptr || value == nullptr || rows < 1) {
    throw std::runtime_error("realita: invalid KV input pointers or row count");
  }

  gpu::DeviceGuard guard(device_);
  auto& block = buffers_[static_cast<std::size_t>(block_idx)];
  const std::size_t rb = row_bytes();

  int prefix_rows = 0;
  for (const CacheKey& pk : prefix_keys_) {
    prefix_rows += block.at(pk).rows;
  }

  if (persist_) {
    SlotBuffer slot;
    slot.rows = rows;
    if (dtype_ == KvDtype::fp8_e4m3) {
      const std::size_t data_b = slot.key_data_bytes(heads_, head_dim_, dtype_);
      const std::size_t sc_b = slot.scale_bytes(heads_, dtype_);
      slot.storage.resize((data_b + sc_b) * 2);
      kernels::quantize_kv_fp8(key, rows, heads_, slot.key_fp8(), slot.key_scales(data_b), stream);
      kernels::quantize_kv_fp8(value, rows, heads_, slot.val_fp8(data_b), slot.val_scales(data_b, sc_b), stream);
    } else {
      const std::size_t half = std::size_t(rows) * rb;
      slot.storage.resize(half * 2);
      gpu::copy_d2d(slot.key_bf16(), key, half, stream);
      gpu::copy_d2d(slot.val_bf16(half), value, half, stream);
    }
    block.insert_or_assign(*entry_key_, std::move(slot));
  }

  const int end_row = prefix_rows + rows;
  if (prefix_keys_.empty()) {
    return {key, value, 0, rows};
  }

  ensure_workspace(end_row);
  __nv_bfloat16* dst_k = reinterpret_cast<__nv_bfloat16*>(key_workspace_.at(0));
  __nv_bfloat16* dst_v = reinterpret_cast<__nv_bfloat16*>(val_workspace_.at(0));

  std::size_t row_off = 0;
  for (const CacheKey& pk : prefix_keys_) {
    const SlotBuffer& slot = block.at(pk);
    __nv_bfloat16* dk = dst_k + row_off * std::size_t(heads_) * head_dim_;
    __nv_bfloat16* dv = dst_v + row_off * std::size_t(heads_) * head_dim_;
    if (dtype_ == KvDtype::fp8_e4m3) {
      const std::size_t data_b = slot.key_data_bytes(heads_, head_dim_, dtype_);
      const std::size_t sc_b = slot.scale_bytes(heads_, dtype_);
      kernels::dequantize_kv_fp8(slot.key_fp8(), slot.key_scales(data_b), slot.rows, heads_, dk, stream);
      kernels::dequantize_kv_fp8(slot.val_fp8(data_b), slot.val_scales(data_b, sc_b), slot.rows, heads_, dv, stream);
    } else {
      const std::size_t half = std::size_t(slot.rows) * rb;
      gpu::copy_d2d(dk, slot.key_bf16(), half, stream);
      gpu::copy_d2d(dv, slot.val_bf16(half), half, stream);
    }
    row_off += static_cast<std::size_t>(slot.rows);
  }
  const std::size_t cur_bytes = std::size_t(rows) * rb;
  gpu::copy_d2d(dst_k + row_off * std::size_t(heads_) * head_dim_, key, cur_bytes, stream);
  gpu::copy_d2d(dst_v + row_off * std::size_t(heads_) * head_dim_, value, cur_bytes, stream);

  return {dst_k, dst_v, prefix_rows, end_row};
}

void KVCache::commit_metadata_only(int rows) {
  if (!entry_key_.has_value()) {
    throw std::runtime_error("realita: cache was not prepared");
  }
  if (rows < 1) {
    throw std::runtime_error("realita: rows must be positive");
  }
  if (!persist_) return;
  for (auto& block : buffers_) {
    SlotBuffer slot;
    slot.rows = rows;
    block.insert_or_assign(*entry_key_, std::move(slot));
  }
}

void KVCache::finalize_condition() {
  const std::vector<CacheKey> fixed = plan_->fixed_keys();
  const std::set<CacheKey> keep(fixed.begin(), fixed.end());
  for (auto& block : buffers_) {
    for (auto it = block.begin(); it != block.end();) {
      const CacheKeyKind kind = it->first.kind;
      if ((kind == CacheKeyKind::global || kind == CacheKeyKind::reference) && !keep.count(it->first)) {
        it = block.erase(it);
      } else {
        ++it;
      }
    }
  }
  reset_operation();
}

void KVCache::finish_chunk(int chunk_index, cudaStream_t stream) {
  const int next_chunk = chunk_index + 1;
  std::set<int> keep_full;
  std::set<int> keep_audio;
  if (next_chunk < plan_->num_chunks()) {
    const std::vector<int> full_vec = plan_->cached_history_indices(next_chunk);
    keep_full.insert(full_vec.begin(), full_vec.end());
    for (int idx : plan_->recent_audio_indices(next_chunk)) {
      if (!keep_full.count(idx)) keep_audio.insert(idx);
    }
  }

  std::vector<CacheKey> current_keys;
  current_keys.reserve(buffers_[0].size());
  for (const auto& [k, _] : buffers_[0]) current_keys.push_back(k);

  const std::size_t rb = row_bytes();
  gpu::DeviceGuard guard(device_);

  for (const CacheKey& entry : current_keys) {
    if (entry.kind == CacheKeyKind::chunk && !keep_full.count(entry.index)) {
      if (keep_audio.count(entry.index)) {
        const RowSpan arows = plan_->chunk_audio_row_slice(entry.index);
        const CacheKey audio_key = audio_chunk_key(entry.index);
        for (auto& block : buffers_) {
          auto node = block.extract(entry);
          SlotBuffer& old_slot = node.mapped();
          SlotBuffer compact;
          compact.rows = arows.count();
          if (old_slot.storage.capacity() > 0 && compact.rows > 0) {
            if (dtype_ == KvDtype::fp8_e4m3) {
              const std::size_t old_data = old_slot.key_data_bytes(heads_, head_dim_, dtype_);
              const std::size_t old_sc = old_slot.scale_bytes(heads_, dtype_);
              const std::size_t new_data = compact.key_data_bytes(heads_, head_dim_, dtype_);
              const std::size_t new_sc = compact.scale_bytes(heads_, dtype_);
              const std::size_t data_off = std::size_t(arows.start) * heads_ * head_dim_;
              const std::size_t sc_off = std::size_t(arows.start) * heads_ * sizeof(float);
              compact.storage.resize((new_data + new_sc) * 2);
              gpu::copy_d2d(compact.key_fp8(), old_slot.key_fp8() + data_off, new_data, stream);
              gpu::copy_d2d(compact.val_fp8(new_data), old_slot.val_fp8(old_data) + data_off, new_data, stream);
              gpu::copy_d2d(compact.key_scales(new_data),
                            reinterpret_cast<const std::byte*>(old_slot.key_scales(old_data)) + sc_off, new_sc, stream);
              gpu::copy_d2d(compact.val_scales(new_data, new_sc),
                            reinterpret_cast<const std::byte*>(old_slot.val_scales(old_data, old_sc)) + sc_off, new_sc,
                            stream);
            } else {
              const std::size_t old_half = std::size_t(old_slot.rows) * rb;
              const std::size_t new_half = std::size_t(compact.rows) * rb;
              const std::size_t byte_off = std::size_t(arows.start) * rb;
              compact.storage.resize(new_half * 2);
              gpu::copy_d2d(compact.key_bf16(), reinterpret_cast<const std::byte*>(old_slot.key_bf16()) + byte_off,
                            new_half, stream);
              gpu::copy_d2d(compact.val_bf16(new_half),
                            reinterpret_cast<const std::byte*>(old_slot.val_bf16(old_half)) + byte_off, new_half,
                            stream);
            }
          }
          block.insert_or_assign(audio_key, std::move(compact));
        }
      } else {
        for (auto& block : buffers_) block.erase(entry);
      }
    } else if (entry.kind == CacheKeyKind::audio_chunk && !keep_audio.count(entry.index)) {
      for (auto& block : buffers_) block.erase(entry);
    }
  }
  reset_operation();
}

bool KVCache::contains(CacheKey key, int block_idx) const noexcept {
  if (block_idx < 0 || block_idx >= num_blocks_) return false;
  return buffers_[static_cast<std::size_t>(block_idx)].find(key) !=
         buffers_[static_cast<std::size_t>(block_idx)].end();
}

int KVCache::slot_rows(CacheKey key, int block_idx) const {
  if (block_idx < 0 || block_idx >= num_blocks_) {
    throw std::runtime_error("realita: invalid block_idx");
  }
  return buffers_[static_cast<std::size_t>(block_idx)].at(key).rows;
}

std::vector<CacheKey> KVCache::keys(int block_idx) const {
  if (block_idx < 0 || block_idx >= num_blocks_) {
    throw std::runtime_error("realita: invalid block_idx");
  }
  std::vector<CacheKey> out;
  const auto& block = buffers_[static_cast<std::size_t>(block_idx)];
  out.reserve(block.size());
  for (const auto& [k, _] : block) out.push_back(k);
  std::sort(out.begin(), out.end());
  return out;
}

std::size_t KVCache::allocated_bytes() const noexcept {
  std::size_t total = key_workspace_.capacity() + val_workspace_.capacity();
  for (const auto& block : buffers_) {
    for (const auto& [_, slot] : block) total += slot.storage.capacity();
  }
  return total;
}

void KVCache::reset_operation() noexcept {
  prefix_keys_.clear();
  entry_key_.reset();
  persist_ = false;
}

}
