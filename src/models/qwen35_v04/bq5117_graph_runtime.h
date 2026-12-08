#pragma once
#include <cstddef>
#include <memory>
#include <string>
namespace bq5113 { class FfnGraphSession; }
namespace bq5117 {
struct GraphServices {
  void (*require)(bool, const std::string&);
  std::size_t (*memory_available_kib)();
  void (*record_resource)(const std::string&, const std::string&);
  void (*append_owned)(const std::string&, const std::string&);
  std::string (*quote)(const std::string&);
  void* (*manifest_load)(const std::string&, const std::string&);
  void (*manifest_verify)(void*, const std::string&, const std::string&);
  void (*manifest_destroy)(void*) noexcept;
};
class GraphRuntime {
 public:
  GraphRuntime(const GraphServices&, const std::string&, bool graph_first, bool vocab3);
  ~GraphRuntime();
  GraphRuntime(const GraphRuntime&) = delete;
  GraphRuntime& operator=(const GraphRuntime&) = delete;
  bq5113::FfnGraphSession* Get(std::size_t layer) const noexcept;
  bq5113::FfnGraphSession* GetWidth(std::size_t layer, std::size_t width) const noexcept;
  std::size_t count() const noexcept;
  void CloseAndRecord();
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace bq5117
