// Changed by khr0za.
// blueshift-bench: a scenario's parameters.
// Every scenario declares its parameters with a default and a line of help (ParamSpec); a suite row and `--set
// scenario.key=value` override them. A scenario reads the merged set through typed getters, so a new parameter is one
// ParamSpec line and one getter call.
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xenithium::bench {

// What a parameter's value looks like, as its default is written: a number ("2", "1.5"), numbers separated by commas
// ("1,4,8"), or text ("code", "auto", "" for a list of names).
enum class ParamForm { number, numbers, text };

// Whether a number (or a list of numbers) may have a fractional part: a rate, a duration or a percentage says so; every
// other one counts things (tokens, streams, passes) and takes whole numbers.
enum class ParamKind { whole, fractional };

struct ParamSpec {
  std::string_view key;
  std::string_view fallback;  // the default, as text ("2000,8000,32000")
  std::string_view about;
  ParamKind kind = ParamKind::whole;  // of a number form only
};

[[nodiscard]] ParamForm form_of(const ParamSpec &spec);

// Throws std::invalid_argument naming the key when `value` is not of the spec's form: a number or a list of numbers,
// whole where the spec's kind is whole. Text values are not checked.
void check_value(const ParamSpec &spec, std::string_view value);

class Params {
 public:
  Params() = default;
  Params(std::initializer_list<std::pair<std::string, std::string>> values);

  void set(std::string key, std::string value) { values_[std::move(key)] = std::move(value); }
  bool has(std::string_view key) const { return values_.find(key) != values_.end(); }
  const std::map<std::string, std::string, std::less<>> &all() const { return values_; }

  // The getters throw std:invalid_argument naming the key when it is missing or not of the asked form.
  std::string text(std::string_view key) const;
  int64_t integer(std::string_view key) const;
  double real(std::string_view key) const;
  std::vector<std::string> list(std::string_view key) const;  // "a,b,c"; an empty value is an empty list
  std::vector<int64_t> integers(std::string_view key) const;  // "2000,8000"
  std::vector<double> reals(std::string_view key) const;  // "0.5,1,2"

  // `specs` defaults, overridden by `over`. Throws std::invalid_argument for a key of `over` that no spec declares or a
  // value that check_value refuses.
  static Params merged(std::span<const ParamSpec> specs, const Params &over);

 private:
  std::map<std::string, std::string, std::less<>> values_;
};

}  // namespace xenithium:bench
