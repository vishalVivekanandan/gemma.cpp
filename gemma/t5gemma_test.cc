// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// End-to-end T5Gemma generation with a tiny random model.

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/kv_cache.h"
#include "gemma/weights.h"
#include "gtest/gtest.h"
#include "hwy/base.h"
#include "ops/matmul.h"
#include "util/mat.h"
#include "util/threading_context.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/t5gemma_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

// Defined in gemma.cc.
void GenerateSingleT(const PromptTokens& prompt, size_t pos, size_t prefix_end,
                     const ModelConfig& config,
                     const RuntimeConfig& runtime_config,
                     const AesCtrEngine& engine, uint64_t rng_stream_base,
                     const WeightsPtrs& weights, KVCache& kv_cache,
                     MatMulEnv& env, TimingInfo& timing_info);

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gcpp {
namespace {

HWY_EXPORT(GenerateSingleT);

ModelConfig TinyT5GemmaConfig() {
  ModelConfig config(Model::T5GEMMA_S_S, Type::kBF16, PromptWrapping::GEMMA_PT);
  config.model_dim = 128;
  config.vocab_size = 512;
  // Not reachable via argmax, so that generation only stops at a limit.
  config.eos_id = static_cast<int>(config.vocab_size);
  config.secondary_eos_id = config.eos_id;
  config.num_layers = 2;
  config.encoder_num_layers = 2;
  config.decoder_num_layers = 2;
  for (std::vector<LayerConfig>* layer_configs :
       {&config.layer_configs, &config.encoder_layer_configs,
        &config.decoder_layer_configs}) {
    layer_configs->resize(2);
    for (LayerConfig& lc : *layer_configs) {
      lc.model_dim = config.model_dim;
      lc.ff_hidden_dim = 256;
      lc.heads = 2;
      lc.kv_heads = 2;
    }
  }
  config.attention_window_sizes.resize(2);
  config.encoder_attention_window_sizes.resize(2);
  config.decoder_attention_window_sizes.resize(2);
  return config;
}

class T5GemmaTest : public ::testing::Test {
 protected:
  T5GemmaTest()
      : ctx_(ThreadingArgs()),
        env_(ctx_),
        config_(TinyT5GemmaConfig()),
        weights_(config_) {
    std::mt19937 rng(/*seed=*/42);
    weights_.ForEachTensor(nullptr, nullptr, [&](const TensorArgs& t) {
      // Derived from the other tensors by `Fixup`.
      if (t.flags & TensorArgs::kMaybeRead) return;
      t.mat.SetType(Type::kBF16);
      owners_.emplace_back();
      owners_.back().AllocateFor(t.mat, ctx_.allocator, MatPadding::kPacked);
      MatPtrT<BF16> mat(t.mat);
      for (size_t r = 0; r < mat.Rows(); ++r) {
        for (size_t c = 0; c < mat.Cols(); ++c) {
          const float uniform =
              static_cast<float>(rng()) / static_cast<float>(rng.max());
          mat.Row(r)[c] = hwy::BF16FromF32(0.4f * uniform - 0.2f);
        }
      }
    });
    for (T5GemmaEncoderLayerWeightsPtrs& layer :
         weights_.t5gemma_encoder_layers) {
      layer.Fixup(owners_, ctx_);
    }
    for (T5GemmaDecoderLayerWeightsPtrs& layer :
         weights_.t5gemma_decoder_layers) {
      layer.Fixup(owners_, ctx_);
    }
  }

  // Returns the greedily generated tokens. If `attention_impl` has no value,
  // uses the `KVCache` constructor without `RuntimeConfig`.
  std::vector<int> Generate(std::optional<AttentionImpl> attention_impl,
                            size_t seq_len, size_t max_generated_tokens) {
    InferenceArgs inference;
    inference.seq_len = seq_len;

    std::vector<int> generated;
    RuntimeConfig runtime_config;
    runtime_config.max_generated_tokens = max_generated_tokens;
    runtime_config.temperature = 0.0f;
    runtime_config.verbosity = 0;
    if (attention_impl) runtime_config.attention_impl = *attention_impl;
    runtime_config.stream_token = [&generated](int token, float) {
      generated.push_back(token);
      return true;
    };

    KVCache kv_cache =
        attention_impl
            ? KVCache(config_, inference, runtime_config, ctx_.allocator)
            : KVCache(config_, inference, ctx_.allocator);
    flat_rows_ = kv_cache.kv_cache.Rows();
    const std::vector<int> prompt = {BOS_ID, 10, 20, 30, 1};
    const AesCtrEngine engine(/*deterministic=*/true);
    TimingInfo timing_info = {.verbosity = 0};
    HWY_DYNAMIC_DISPATCH(GenerateSingleT)(
        PromptTokens(prompt), /*pos=*/0, /*prefix_end=*/0, config_,
        runtime_config, engine, /*rng_stream_base=*/0, weights_, kv_cache, env_,
        timing_info);
    return generated;
  }

  ThreadingContext ctx_;
  MatMulEnv env_;
  ModelConfig config_;
  WeightsPtrs weights_;
  std::vector<MatOwner> owners_;
  size_t flat_rows_ = 0;  // of the most recent `KVCache`.
};

// The decoder only uses the flat `kv_cache`, which every constructor allocates
// for encoder-decoder models.
TEST_F(T5GemmaTest, GeneratesWithEveryKVCacheKind) {
  EXPECT_EQ(
      Generate(std::nullopt, /*seq_len=*/64, /*max_generated_tokens=*/8).size(),
      8u);
  for (AttentionImpl impl :
       {AttentionImpl::kFlash, AttentionImpl::kFlashTransposedQs,
        AttentionImpl::kFlashTransposedQsBF16}) {
    EXPECT_EQ(Generate(impl, /*seq_len=*/64, /*max_generated_tokens=*/8).size(),
              8u)
        << "attention_impl " << static_cast<int>(impl);
  }
}

// Each decoder step writes one row of `kv_cache`, which can have fewer rows
// than `KVCache::SeqLen` because only the latter is rounded up to whole tiles.
TEST_F(T5GemmaTest, StopsAtEndOfKVCache) {
  const std::vector<int> generated = Generate(
      AttentionImpl::kFlash, /*seq_len=*/20, /*max_generated_tokens=*/100);
  EXPECT_GE(flat_rows_, 20u);
  EXPECT_EQ(generated.size(), flat_rows_);
}

}  // namespace
}  // namespace gcpp
#endif  // HWY_ONCE
