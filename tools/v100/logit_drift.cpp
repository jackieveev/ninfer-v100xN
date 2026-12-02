// Teacher-forced logit capture for comparing builds or numerical profiles of one artifact.
// Inference enters only through the public Engine and its debug logit capture, which records
// prefill finalization: probes cover the prefill route (GEMMs, prefill attention, GDN, norms,
// LM head), with prefix reuse leaving a short suffix step per probe. Decode-only profiles such as
// volta_long_attention, volta_fast_decode and MTP verification are not exercised.
//
//   corpus WEIGHTS PROFILE.json CASES.json CORPUS.json
//       Greedily extends each case's chat prompt with this engine and saves the exact token IDs.
//   probe  WEIGHTS PROFILE.json CORPUS.json OUTPUT_PREFIX
//       Replays every saved sequence and records the full-vocabulary BF16 logits that predict
//       token p from tokens [0, p) at the corpus probe positions. Writes OUTPUT_PREFIX.json
//       (positions and targets) and OUTPUT_PREFIX.bin (rows of vocabulary-size BF16 values).
//
// Compare two probe outputs with tools/v100/logit_drift.py.
#include "ninfer/engine.h"
#include "product/prompt_input/prompt_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;

Json read_json(const std::string& path) {
    std::ifstream input(path);
    if (!input) { throw std::runtime_error("cannot read " + path); }
    return Json::parse(input);
}

void write_json(const std::string& path, const Json& value) {
    std::ofstream output(path);
    output << value.dump(1) << '\n';
    if (!output) { throw std::runtime_error("cannot write " + path); }
}

ninfer::EngineOptions engine_options(const std::string& weights, const Json& profile) {
    ninfer::EngineOptions options;
    options.artifact_path = weights;
    options.tp            = profile.at("tp").get<int>();
    options.devices       = profile.at("devices").get<std::vector<int>>();
    options.max_context   = profile.at("max_context").get<std::uint32_t>();
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
    options.prefill_chunk = profile.at("prefill_chunk").get<std::uint32_t>();
    const auto kv = profile.at("kv").get<std::string>();
    if (kv != "int8" && kv != "bf16") { throw std::invalid_argument("profile kv must be int8 or bf16"); }
    options.kv_cache = kv == "int8" ? ninfer::KvCacheStorage::Int8Group64
                                    : ninfer::KvCacheStorage::BFloat16;
    options.use_cuda_graph       = profile.at("cuda_graph").get<bool>();
    options.volta_long_attention = profile.at("volta_long_attention").get<bool>();
    options.volta_fast_decode    = profile.at("volta_fast_decode").get<bool>();
    // Logit capture is defined for one lane; target logits do not depend on a draft backend.
    options.max_concurrency      = 1;
    options.speculative.backend  = ninfer::SpeculativeBackend::None;
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t output_tokens, bool model_stops) {
    ninfer::RequestOptions request;
    request.execution.sampling.temperature       = 0;
    request.execution.sampling.presence_penalty  = 0;
    request.execution.sampling.frequency_penalty = 0;
    request.execution.requested_output_tokens    = output_tokens;
    request.stop.include_model_defaults          = model_stops;
    return request;
}

int corpus(const std::string& weights, const Json& profile, const Json& cases,
           const std::string& output) {
    ninfer::Engine engine(engine_options(weights, profile));
    Json saved{{"profile", profile}, {"weights", weights}, {"cases", Json::array()}};
    for (const auto& item : cases.at("cases")) {
        const auto input = ninfer::product::prompt_from_messages(
            item.at("messages").get<std::string>(), item.value("thinking", false), false);
        auto ids = engine.prepare(input).debug_token_ids();
        const std::size_t prompt_tokens = ids.size();
        const auto result = engine.generate(engine.prepare_tokens(ids, false),
                                            greedy(item.at("continue_tokens").get<std::uint32_t>(), true));
        ids.insert(ids.end(), result.generated_token_ids.begin(), result.generated_token_ids.end());
        saved["cases"].push_back({{"name", item.at("name")}, {"token_ids", ids},
                                  {"probe_from", prompt_tokens},
                                  {"probe_stride", item.at("probe_stride")},
                                  {"probe_count", item.at("probe_count")}});
        std::cerr << item.at("name").get<std::string>() << ": " << prompt_tokens << " prompt + "
                  << result.generated_token_ids.size() << " generated tokens\n";
    }
    write_json(output, saved);
    return 0;
}

int probe(const std::string& weights, const Json& profile, const Json& saved,
          const std::string& prefix) {
    ninfer::Engine engine(engine_options(weights, profile));
    engine.debug_enable_logit_capture(true);
    std::ofstream rows(prefix + ".bin", std::ios::binary);
    if (!rows) { throw std::runtime_error("cannot write " + prefix + ".bin"); }
    Json report{{"profile", profile}, {"weights", weights}, {"vocabulary", 0},
                {"positions", Json::array()}};
    std::size_t vocabulary = 0;
    for (const auto& item : saved.at("cases")) {
        const auto ids    = item.at("token_ids").get<std::vector<ninfer::TokenId>>();
        const auto first  = item.at("probe_from").get<std::size_t>();
        const auto stride = item.at("probe_stride").get<std::size_t>();
        const auto count  = item.at("probe_count").get<std::size_t>();
        if (first == 0 || stride == 0) { throw std::invalid_argument("probe_from and probe_stride must be positive"); }
        const std::size_t before = report["positions"].size();
        for (std::size_t index = 0; index < count; ++index) {
            const std::size_t position = first + index * stride;
            if (position >= ids.size()) { break; }
            // Each probe extends the previous context; prefix reuse only skips recomputation
            // of the shared tokens, so the final position always runs a fresh prefill step.
            const std::vector<ninfer::TokenId> context(ids.begin(), ids.begin() + position);
            const auto result = engine.generate(engine.prepare_tokens(context), greedy(1, false));
            const auto logits = engine.debug_last_round_logits_bf16();
            if (logits.empty() || (vocabulary != 0 && logits.size() != vocabulary)) {
                throw std::runtime_error("logit capture returned an unexpected vocabulary size");
            }
            vocabulary = logits.size();
            rows.write(reinterpret_cast<const char*>(logits.data()),
                       static_cast<std::streamsize>(logits.size() * sizeof(std::uint16_t)));
            report["positions"].push_back({{"case", item.at("name")}, {"position", position},
                {"target", ids[position]}, {"sampled", result.generated_token_ids.at(0)},
                {"reused_prompt_tokens", result.reused_prompt_tokens}});
        }
        std::cerr << item.at("name").get<std::string>() << ": "
                  << report["positions"].size() - before << " positions captured\n";
    }
    rows.close();
    if (!rows) { throw std::runtime_error("cannot finish " + prefix + ".bin"); }
    report["vocabulary"] = vocabulary;
    write_json(prefix + ".json", report);
    return 0;
}

int run(int argc, char** argv) {
    if (argc != 6) {
        throw std::invalid_argument(
            "usage: ninfer_v100_logit_drift corpus WEIGHTS PROFILE.json CASES.json CORPUS.json\n"
            "       ninfer_v100_logit_drift probe  WEIGHTS PROFILE.json CORPUS.json OUTPUT_PREFIX");
    }
    const std::string mode = argv[1];
    const Json profile = read_json(argv[3]);
    if (mode == "corpus") { return corpus(argv[2], profile, read_json(argv[4]), argv[5]); }
    if (mode == "probe") { return probe(argv[2], profile, read_json(argv[4]), argv[5]); }
    throw std::invalid_argument("mode must be corpus or probe");
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
