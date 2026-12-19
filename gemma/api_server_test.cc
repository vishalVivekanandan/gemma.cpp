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

// Tests the request handlers of `api_server.cc` without opening a socket.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <memory>
#include <random>
#include <string>
#include <vector>

#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/model_store.h"
#include "gemma/tokenizer.h"
#include "gemma/weights.h"
#include "gtest/gtest.h"
#include "hwy/base.h"
#include "io/blob_store.h"
#include "io/io.h"
#include "ops/matmul.h"
#include "util/mat.h"
#include "util/threading_context.h"
// copybara:import_next_line:sentencepiece
#include "sentencepiece_model.pb.h"

// The handlers are not in a library, so include them, without their `main`.
#define main ApiServerMain
#include "gemma/api_server.cc"  // NOLINT
#undef main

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

constexpr size_t kMaxGeneratedTokens = 4;

struct Reply {
  std::string text;
  size_t prompt_tokens = 0;
  size_t generated_tokens = 0;
  size_t total_tokens = 0;
};

void ReadUsage(const json& response, Reply& reply) {
  const json& usage = response["usageMetadata"];
  reply.prompt_tokens = usage["promptTokenCount"];
  reply.generated_tokens = usage["candidatesTokenCount"];
  reply.total_tokens = usage["totalTokenCount"];
}

// Returns the path of a new file, unique because tests may run in parallel.
std::string UniqueTempPath() {
  std::string path = ::testing::TempDir() + "/api_server_test_XXXXXX";
  const int fd = mkstemp(path.data());
  HWY_ASSERT(fd != -1);
  close(fd);
  return path;
}

class ApiServerTest : public ::testing::TestWithParam<bool> {
 protected:
  ApiServerTest() : ctx_(ThreadingArgs()), env_(ctx_) {
    const std::string path = UniqueTempPath();
    WriteTinyModel(Path(path));
    const GemmaArgs args(LoaderArgs(/*tokenizer_path=*/"", path));
    state_.gemma = std::make_unique<Gemma>(args, ctx_);
    remove(path.c_str());
    state_.env = &env_;
    state_.ctx = &ctx_;
  }

  // Sends one user turn of session "s" to the handler selected by `GetParam`.
  Reply Send(const std::string& text) {
    httplib::Request request;
    request.body =
        json{{"sessionId", "s"},
             {"contents", {{{"role", "user"}, {"parts", {{{"text", text}}}}}}},
             {"generationConfig", {{"maxOutputTokens", kMaxGeneratedTokens}}}}
            .dump();
    httplib::Response response;
    Reply reply;
    if (!GetParam()) {
      HandleGenerateContentNonStreaming(state_, request, response);
      const json parsed = json::parse(response.body);
      reply.text = parsed["candidates"][0]["content"]["parts"][0]["text"];
      ReadUsage(parsed, reply);
      return reply;
    }

    HandleGenerateContentStreaming(state_, request, response);
    std::string events;
    httplib::DataSink sink;
    sink.write = [&events](const char* data, size_t size) {
      events.append(data, size);
      return true;
    };
    sink.done = []() {};
    response.content_provider_(/*offset=*/0, /*length=*/0, sink);

    // Each event is "data: <json>\n\n"; the last one is "data: [DONE]\n\n".
    const std::string prefix = "data: ";
    size_t pos = 0;
    for (size_t end; (end = events.find("\n\n", pos)) != std::string::npos;
         pos = end + 2) {
      const std::string data =
          events.substr(pos + prefix.size(), end - pos - prefix.size());
      if (data == "[DONE]") break;
      const json event = json::parse(data);
      reply.text +=
          std::string(event["candidates"][0]["content"]["parts"][0]["text"]);
      if (event.contains("usageMetadata")) ReadUsage(event, reply);
    }
    return reply;
  }

  ThreadingContext ctx_;
  MatMulEnv env_;
  ServerState state_;
};

// Later turns of a session must not return the prompt as part of the response.
TEST_P(ApiServerTest, MultiTurnReturnsOnlyGeneratedTokens) {
  size_t prev_total = 0;
  for (size_t turn = 0; turn < 3; ++turn) {
    const Reply reply = Send("hello");
    EXPECT_EQ(reply.text.find("hello"), std::string::npos)
        << "turn " << turn << ": " << reply.text;
    EXPECT_GT(reply.generated_tokens, 0u) << "turn " << turn;
    EXPECT_LE(reply.generated_tokens, kMaxGeneratedTokens) << "turn " << turn;

    // The last token of each turn is sampled but never fed to the model, so it
    // has no KV cache entry and the next turn starts at its position.
    const size_t start = turn == 0 ? 0 : prev_total - 1;
    EXPECT_EQ(reply.total_tokens,
              start + reply.prompt_tokens + reply.generated_tokens)
        << "turn " << turn;
    prev_total = reply.total_tokens;
  }
}

INSTANTIATE_TEST_SUITE_P(Handlers, ApiServerTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Streaming" : "NonStreaming";
                         });

}  // namespace
}  // namespace gcpp
