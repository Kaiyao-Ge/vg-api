#pragma once
// One assignment history per live steady variable. Keys never retain storage, wait for the GPU or read a length.
#include "frames.hpp"
#include "rows.hpp"
#include <map>

namespace vg {
struct SteadyStats {
  size_t requests = 0, hits = 0;
  std::map<std::string_view, size_t> misses{}, rejected{};

  bool count(std::string_view reason) {
    ++requests;
    if (reason.empty()) ++hits;
    else ++misses[reason];
    return reason.empty();
  }
};

struct SteadyHistory {
  Frames& frames;
  SteadyStats& stats;
  struct Key {
    std::string_view producer{};
    std::optional<uint64_t> mode{};
    std::vector<uint64_t> words{};
    size_t split = 0;

    std::span<const uint64_t> inputs() const { return std::span(words).first(split); }
  } last{}, next{};

  void begin(std::string_view producer) {
    next.producer = producer;
    next.mode = RowTeam::controls();
    next.words.clear();
    next.split = SIZE_MAX;
  }
  // On a miss, replace the old destination with the delivered result. The inputs still describe the pre-call state.
  void outputs() {
    if (next.split == SIZE_MAX) next.split = next.words.size();
    else next.words.resize(next.split);
  }
  void array(const ArrayView* a) {
    auto& words = next.words;
    if (!a) return words.push_back(0);  // A local result may not yet hold a value.
    words.push_back(frames.valueId(*a));
    for (int n : {a->count, a->shape.rank, a->shape.at[0], a->shape.at[1], a->shape.at[2],
                  a->base, a->layer, a->level, a->levels})
      words.push_back(uint32_t(n));
    words.push_back(bool(a->length));
    words.push_back(bool(a->indices));
    if (a->indices) array(a->indices.get());
  }
  std::string_view reason() const {
    if (!next.mode) return "mode";
    if (last.producer.empty()) return "first";
    if (last.producer != next.producer) return "producer";
    if (last.mode != next.mode) return "mode";
    if (!std::ranges::equal(last.inputs(), next.inputs())) return "inputs";
    if (last.words != next.words) return "output";
    return {};
  }
  bool reuse() {
    const auto why = reason();
    if (!why.empty()) last.producer = {};  // Invalid until a successful commit.
    return stats.count(why);
  }
};

// Counters survive repeated local declarations and session recovery. Only global histories survive a normal call.
struct SteadyResults {
  std::map<std::string_view, SteadyStats> counts;
  std::map<std::string_view, SteadyHistory> globals;

  ~SteadyResults() {
    if (!tracing() && !std::getenv("VG_PROFILE")) return;
    for (auto& [name, s] : counts) {
      std::fprintf(stderr, "vg_steady name=%s requests=%zu hits=%zu misses=%zu",
                   name.data(), s.requests, s.hits, s.requests - s.hits);
      for (auto [reason, n] : s.misses) std::fprintf(stderr, " %s=%zu", reason.data(), n);
      for (auto [reason, n] : s.rejected) std::fprintf(stderr, " reason=\"%s\" count=%zu", reason.data(), n);
      std::fputc('\n', stderr);
    }
  }
};
}  // namespace vg
