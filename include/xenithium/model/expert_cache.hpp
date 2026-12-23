// Xenithium · the decode expert cache's policy, host side: `slots` VRAM slots that hold copies of cold experts. A cold
// expert keeps its pinned host copy while it is cached, so leaving the cache costs no copy (its table entry points back
// at the host copy); entering costs one host-to-card copy on the copy engine. Scores per (layer, expert): + the reads
// since the last round (the cards' histogram, once per decode step an expert is read in), x decay once a round. A round
// first fills empty slots with the best-scoring eligible experts, then moves the best eligible ones in place of the
// weakest residents while the newcomer's score > the resident's x hysteresis + margin: at most `budget` moves a round,
// the largest score gaps first. Host only: the engine (qwen38::Model, ModelOptions::expert_cache) feeds the counts, says
// which experts may enter (cold, in no other VRAM place, no copy of them in flight) and carries the moves out.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace xenithium::model {

// The policy's values are the cache's first ones, not swept on this engine yet. The decay sets the window the scores
// remember (0.9 a round: ~10 rounds of 2 decode steps); the hysteresis and margin keep a resident from leaving for a
// newcomer that is only a little hotter (the exchange's Placement uses 1.25), which bounds the copies a round.
struct ExpertCacheOptions {
  int budget = 32;          // moves per round (each one expert's host-to-card copy)
  double decay = 0.90;      // score decay per round
  double hysteresis = 1.5;  // a newcomer replaces a resident when its score > resident x hysteresis + margin
  double margin = 1.0;      // in reads: the lead a newcomer needs on top, so near-zero scores do not swap
};

class ExpertCache {
 public:
  struct Move {
    int slot{};              // the slot the move fills
    std::optional<int> out;  // the index (layer x experts + expert) that leaves the slot; none: the slot was empty
    int in{};                // the index that enters it
    double gain{};
  };
  ExpertCache(int layers, int experts, int slots, const ExpertCacheOptions &o);

  // Reads since the last round, [layer][expert] (uint32 wrap-safe deltas from the caller).
  void add_counts(const std::vector<double> &delta);
  // Scores as they are (a fresh cache seeded from the counts so far or a ranking): [layer][expert].
  void set_scores(const std::vector<double> &scores);
  // A round: the moves (resident() already shows them), then the decay. eligible [layer][expert] != 0: may enter.
  // max_moves replaces the budget for this round (the first fill takes every slot at once).
  std::vector<Move> round(const std::vector<uint8_t> &eligible, std::optional<int> max_moves = std::nullopt);
  // The slot of index k (none: not cached) and the index a slot holds (none: empty).
  [[nodiscard]] std::optional<int> slot_of(int k) const { return slot_of_[static_cast<size_t>(k)]; }
  [[nodiscard]] std::optional<int> resident(int slot) const { return held_[static_cast<size_t>(slot)]; }
  // Empties a slot (the caller could not keep the expert there, or another VRAM place took it); its index is no longer
  // cached.
  void drop(int slot);

  [[nodiscard]] int slots() const { return static_cast<int>(held_.size()); }
  [[nodiscard]] int used() const;
  [[nodiscard]] double score(int k) const { return score_[static_cast<size_t>(k)]; }
  [[nodiscard]] int64_t rounds() const { return rounds_; }
  [[nodiscard]] int64_t moves() const { return moves_; }
  [[nodiscard]] const ExpertCacheOptions &options() const { return o_; }

 private:
  ExpertCacheOptions o_;
  std::vector<double> score_;                // [layer][expert]
  std::vector<std::optional<int>> slot_of_;  // [layer][expert] -> its slot
  std::vector<std::optional<int>> held_;     // [slot] -> the index it holds
  int64_t rounds_ = 0, moves_ = 0;
};

}  // namespace xenithium::model
