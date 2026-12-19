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

#include "evals/benchmark_helper.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <random>
#include <string>
#include <vector>

#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma_args.h"
#include "gemma/model_store.h"
#include "gemma/tokenizer.h"
#include "gemma/weights.h"
#include "gtest/gtest.h"
#include "hwy/base.h"
#include "io/blob_store.h"
#include "io/io.h"
#include "util/mat.h"
#include "util/threading_context.h"
// copybara:import_next_line:sentencepiece
#include "sentencepiece_model.pb.h"

namespace gcpp {
namespace {

constexpr size_t kVocabSize = 512;

// Returns a serialized SentencePiece model with `kVocabSize` pieces: the
// markers used by the chat template, single characters, and fillers.
std::string TinyTokenizerProto() {
  using SentencePiece = sentencepiece::ModelProto::SentencePiece;
  sentencepiece::ModelProto proto;
  const auto add = [&proto](const std::string& piece,
                            SentencePiece::Type type) {
    SentencePiece* sp = proto.add_pieces();
    sp->set_piece(piece);
    sp->set_score(-0.01f * static_cast<float>(proto.pieces_size()));
    sp->set_type(type);
  };
  add("<pad>", SentencePiece::CONTROL);
  add("<eos>", SentencePiece::CONTROL);
  add("<bos>", SentencePiece::CONTROL);
  add("<unk>", SentencePiece::UNKNOWN);
  add("<start_of_turn>", SentencePiece::USER_DEFINED);
  add("<end_of_turn>", SentencePiece::USER_DEFINED);
  add("\n", SentencePiece::USER_DEFINED);
  for (char c = '!'; c <= '~'; ++c) {
    add(std::string(1, c), SentencePiece::NORMAL);
  }
  while (static_cast<size_t>(proto.pieces_size()) < kVocabSize) {
    add("[" + std::to_string(proto.pieces_size()) + "]", SentencePiece::NORMAL);
  }
  sentencepiece::TrainerSpec* trainer = proto.mutable_trainer_spec();
  trainer->set_model_type(sentencepiece::TrainerSpec::UNIGRAM);
  trainer->set_pad_id(0);
  trainer->set_eos_id(1);
  trainer->set_bos_id(2);
  trainer->set_unk_id(3);
  proto.mutable_normalizer_spec()->set_add_dummy_prefix(false);
  return proto.SerializeAsString();
}

// Writes a two-layer Gemma 3 model with random weights.
void WriteTinyModel(const Path& path) {
  ThreadingContext ctx{ThreadingArgs()};
  ModelConfig config(Model::GEMMA3_270M, Type::kBF16, PromptWrapping::GEMMA_IT);
  config.num_layers = 2;
  config.model_dim = 128;
  config.vocab_size = kVocabSize;
  config.layer_configs.resize(config.num_layers);
  config.attention_window_sizes.resize(config.num_layers);
  for (LayerConfig& lc : config.layer_configs) {
    lc.model_dim = config.model_dim;
    lc.ff_hidden_dim = 256;
    lc.heads = 2;
    lc.kv_heads = 1;
    lc.qkv_dim = 64;
  }

  WeightsPtrs weights(config);
  std::vector<MatOwner> owners;
  std::mt19937 rng(/*seed=*/42);
  weights.ForEachTensor(nullptr, nullptr, [&](const TensorArgs& t) {
    // Skip tensors that are alternatives to the ones we set.
    for (const char* prefix : {"att_ein", "qkv_ein", "gating_ein"}) {
      if (strncmp(t.mat.Name(), prefix, strlen(prefix)) == 0) return;
    }
    if (t.mat.IsEmpty()) return;
    t.mat.SetType(Type::kBF16);
    owners.emplace_back();
    owners.back().AllocateFor(t.mat, ctx.allocator, MatPadding::kPacked);
    MatPtrT<BF16> mat(t.mat);
    for (size_t r = 0; r < mat.Rows(); ++r) {
      for (size_t c = 0; c < mat.Cols(); ++c) {
        const float uniform =
            static_cast<float>(rng()) / static_cast<float>(rng.max());
        mat.Row(r)[c] = hwy::BF16FromF32(0.4f * uniform - 0.2f);
      }
    }
  });

  BlobWriter writer(path, ctx);
  const std::vector<uint32_t> toc = weights.AddTensorDataToWriter(writer);
  WriteSingleFile(config, GemmaTokenizer(TinyTokenizerProto()), toc, writer);
}

// Returns the path of a new file, unique because tests may run in parallel.
std::string UniqueTempPath() {
  std::string path = ::testing::TempDir() + "/gemma_env_test_XXXXXX";
  const int fd = mkstemp(path.data());
  HWY_ASSERT(fd != -1);
  close(fd);
  return path;
}

class GemmaEnvTest : public ::testing::Test {
 protected:
  static constexpr size_t kMaxGeneratedTokens = 4;

  static GemmaArgs MakeArgs(const std::string& path) {
    WriteTinyModel(Path(path));
    InferenceArgs inference;
    inference.seq_len = 64;
    inference.max_generated_tokens = kMaxGeneratedTokens;
    inference.verbosity = 0;
    return GemmaArgs(LoaderArgs(/*tokenizer_path=*/"", path), ThreadingArgs(),
                     inference);
  }

  GemmaEnvTest() : path_(UniqueTempPath()), env_(MakeArgs(path_)) {
    remove(path_.c_str());
  }

  // Checks that the callback sees all of the prompt and the generated tokens.
  void CheckStreaming() {
    const std::vector<int> prompt = env_.WrapAndTokenize("hi");
    std::vector<int> streamed;
    env_.QueryModel(prompt, [&streamed](int token, float) {
      streamed.push_back(token);
      return true;
    });
    ASSERT_GT(streamed.size(), prompt.size());
    EXPECT_LE(streamed.size(), prompt.size() + kMaxGeneratedTokens);
    for (size_t i = 0; i < prompt.size(); ++i) {
      EXPECT_EQ(streamed[i], prompt[i]) << i;
    }
  }

  std::string path_;
  GemmaEnv env_;
};

// `runtime_config_` outlives the calls, whereas the callbacks installed by the
// non-streaming functions refer to their local variables. They must not be
// called by a subsequent query.
TEST_F(GemmaEnvTest, StreamAfterBatchQuery) {
  const std::vector<std::string> inputs = {"hello", "abc"};
  EXPECT_EQ(env_.BatchQueryModel(inputs).size(), inputs.size());
  EXPECT_FALSE(env_.MutableConfig().batch_stream_token);
  CheckStreaming();
}

TEST_F(GemmaEnvTest, StreamAfterSingleQuery) {
  EXPECT_GT(env_.QueryModel("hello").tokens_generated, 0u);
  EXPECT_FALSE(env_.MutableConfig().batch_stream_token);
  CheckStreaming();
}

}  // namespace
}  // namespace gcpp
