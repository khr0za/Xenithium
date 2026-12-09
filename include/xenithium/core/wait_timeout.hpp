// Xenithium · a bounded GPU-side wait gave up during a model call (comm/wait_bound.hpp).
//
// The call's outputs and the state it wrote (KV rows, GDN states, drafter state of every sequence in it) are not
// valid. Before it throws, the model has drained the cards, ended a pending split prompt call (prefill_abort) and put
// its mailboxes back to their load contents, so the next call runs clean. The caller recomputes the sequences of the
// call (BatchEngine: preempts every running request) or gives up.
#pragma once

#include <stdexcept>
#include <string>

namespace xenithium::core {

struct WaitTimeout : std::runtime_error {
  explicit WaitTimeout(const std::string &what) : std::runtime_error(what) {}
};

}  // namespace xenithium::core
