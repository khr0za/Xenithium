// Changed by khr0za.
// blueshift-bench's fake endpoint: a loopback OpenAI-style server with fixed replies. The gate runs the tool end to end
// against it, and `blueshift-bench mock` runs a full suite against it so a report has every section filled.
#pragma once

#include <atomic>
#include <string>
#include <string_view>
#include <thread>

namespace xenithium::bench {

// Answers GET /v1/models and streams POST /v1/chat/completions: a role chunk, then kUpdates updates of two tokens
// each, then the usage. Refuses a request that carries "top_k" (an endpoint without that extension) and an unknown
// model. A request with tools gets a streamed call of get_weather (its name, then its arguments in two pieces); a
// request that carries a tool's result is answered with "14 " per update.
class FakeEndpoint {
 public:
  static constexpr int kUpdates = 5, kTokensPerUpdate = 2;
  static constexpr std::string_view kCallArguments = R"({"city":"Munich","unit":"celsius"})";

  FakeEndpoint();  // binds a free loopback port and starts accepting
  ~FakeEndpoint();
  FakeEndpoint(const FakeEndpoint &) = delete;
  FakeEndpoint &operator=(const FakeEndpoint &) = delete;

  [[nodiscard]] std::string url() const;
  [[nodiscard]] int chats() const { return chats_; }
  [[nodiscard]] int image_chats() const { return image_chats_; }

  std::atomic<bool> refuse_images{false};  // answer a request that carries a picture with a 400, as a text-only endpoint does
  std::atomic<int> update_delay_ms{2};  // before every update: a slower stream for a client that abandons it
  std::atomic<int> fail_every{0};  // answer every Nth chat request with a 500 (0: never): the run's error paths
  std::atomic<int> max_model_len{8192}, kv_pool_tokens{40000};  // what GET /v1/models reports for fake-model
  std::atomic<int> prefill_tps{0};  // a request waits prompt_tokens / prefill_tps before its first byte (0: no wait)

 private:
  void accept_loop();
  void serve(int fd);
  bool injected_failure();
  void stream_call(int fd) const;
  static std::string read_request(int fd);
  static void send_all(int fd, const std::string &bytes);
  static void send_chunk(int fd, const std::string &event);
  static void send_plain(int fd, int status, const std::string &body);

  int listen_fd_ = -1;
  int port_ = 0;
  std::atomic<bool> stopping_{false};
  std::atomic<int> chats_{0}, image_chats_{0}, requests_{0};
  std::jthread acceptor_;
};

}  // namespace xenithium::bench
