// Changed by khr0za.
// blueshift-bench: the loop of the scenarios that ask questions with one checkable answer (quality, finance). Each
// question is sent greedily with the answer instruction, graded by its answer kind (quality.hpp), counted in a row per
// category, and a wrong answer is kept as a miss for the report.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "quality.hpp"
#include "scenario.hpp"

namespace xenithium::bench {

struct Grader {
  Session &session;
  int reply_tokens;
  ScenarioResult result;
  std::vector<Row> rows;  // one per category, in first-asked order

  // `question` as the report shows it; `prompt` as sent (with its passage or document)
  void ask(std::string_view id, std::string_view category, std::string_view question, const std::string &prompt, AnswerKind kind,
           std::string_view expected);
  // The result: the category rows, then the score over all of them (absent when nothing was graded).
  ScenarioResult finish();

  Row &row_of(std::string_view category);
};

}  // namespace xenithium::bench
