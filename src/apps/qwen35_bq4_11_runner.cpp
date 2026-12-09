#include "../models/qwen35_v04/bq642_gdn_prefill.h"
#include "../models/qwen35_v04/bq622_gdn_decode.h"
#include "../models/qwen35_v04/bq622_overlap.h"
#include "../models/qwen35_v04/bq63_options.h"
#include "../models/qwen35_v04/bq5117_graph_runtime.h"
#include "../models/qwen35_v04/bq5113_ffn_graph.h"
#include "../models/qwen35_v04/bq510_derived.h"
#include "../models/qwen35_v04/bq510_options.h"
#include "../models/qwen35_v04/bq510_capture.h"
namespace bq511 { std::string capture_root, capture_case; }
namespace bq510 { Options options; bool local_timing=false; std::uint64_t cpu_lane_intervals[4][2]{}; std::string capture_root,capture_case; int fault_layer=-1,fault_position=-1; bool cpu_fault_armed=false,split_fault_armed=false,fault_fired=false; }
#include <new>
#include <type_traits>
#include "../models/qwen35_v04/bq58_options.h"
#include "../models/qwen35_v04/bq58_pack.h"
#include "rknn_api.h"
#include "common/fp16.h"
#include "../runtime/qwen35_v04/request_state.h"
#include "../runtime/qwen35_v04/language_output.h"
#include "../runtime/qwen35_v04/bq512_bounded_id_receiver.h"
#include "../models/qwen35_v04/qwen35_matmul_adapter.h"
#include "../models/qwen35_v04/qwen35_block.h"
#include "../models/qwen35_v04/bq58_head_shards.h"
#include "../models/qwen35_v04/qwen35_linear_op.h"
#include "../models/qwen35_v04/bq57_profile.h"
#include "../models/qwen35/model_spec.h"
#include "bq54_cpu_fault_publication_guard.h"

#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <limits.h>
#include <sys/resource.h>
#include <unistd.h>
#include <dirent.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bq57profile {
int mode=0; Record coordinator[kCapacity]{}; Record lanes[3][kCapacity]{};
std::size_t coordinator_count=0, lane_count[3]{}; bool overflow[4]{}; std::uint64_t generation=0;
}
namespace {
using Clock = std::chrono::steady_clock;
std::uint64_t MonotonicNs(Clock::time_point value) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count());
}
namespace state = runtime::qwen35_v04;
namespace q512 = qwen35_v04::bq512;
namespace language_output = runtime::qwen35_v04;
namespace q4 = models::qwen35_v04;
namespace adapter = qwen35_v04;
namespace model_spec = models::qwen35;
constexpr std::size_t kHidden = 1024;
struct Bq54HeadFixtureSpec {
  const char* id;
  const char* normalized_path;
  const char* normalized_sha256;
};
#include "bq54_head_fixture_table.generated.h"
const std::vector<std::size_t> kLayers{0, 1, 2, 3};
std::vector<std::size_t> g_active_layers = kLayers;
std::size_t g_prefill_tokens = 25;
std::size_t g_decode_steps = 4;
std::string g_fault_point;
std::string g_fault_graph_contains;
int g_last_output_lease_unwind_rc = -1;
bool g_capture_artifacts = true;
bool g_collect_profile = false;
bool g_collect_sdk_profile = false;
bool g_profile_lite = false;
bool g_timing_fastpath = false;
bool g_state_probe_enabled = false;
std::string g_resource_policy = "resident";
std::string g_bq51_check_policy = "C0_REFERENCE";
std::string g_bq51_stop_policy = "NATURAL";
bool g_bq51_mode_active = false;
bool g_bq51_audit_mode = false;
std::string g_bq54_mode = "OFF";
std::string g_bq55_qkv_migration_mode = "OFF";
std::string g_bq55_ffn_linear_policy = "OFF";
std::map<std::string, std::pair<std::string, std::string>> g_bq55_ffn_routes;
std::string g_bq54_gdn_cpu = "ORIGINAL";
std::string g_bq54_qkv_scope = "OFF";
std::string g_bq54_qkv_phase = "NONE";
std::string g_bq54_head_mask = "LEGACY";
std::string g_bq54_head_detail_root;
std::string g_bq54_active_head_graph;
std::string g_bq54_head_fixture_root;
std::string g_bq54_head_compare_root;
std::string g_bq54_head_compare_fixture;
std::string g_bq54_event_id;
std::string g_bq54_event_output_root;
std::size_t g_bq55_head_failure_sequence = 0;
bool g_bq55_capture_head_fixtures = false;
bool g_bq55_capture_ffn_fixtures = false;
bool g_bq55_capture_replay_io = false;
std::string g_bq55_ffn_fixture_root;
std::string g_bq55_head_fixture_key;
std::string g_bq54_request_phase;
std::string g_bq57_head_diag_policy = "CLEAN";
std::uint64_t g_bq57_head_request_sha_calls = 0;
const std::vector<std::int64_t>* g_bq57_replay_feedback = nullptr;
std::ofstream* g_bq57_quality_logits = nullptr;
std::ofstream* g_bq57_repeat_states = nullptr;
std::string g_bq54_request_prompt_case;
std::size_t g_bq54_request_index = static_cast<std::size_t>(-1);
std::size_t g_bq54_head_call_attempt_count = 0;
int g_bq54_head_mask_rc = -999;
std::size_t g_bq54_head_mask_calls = 0;
std::size_t g_bq54_head_profile_call = 0;
bool g_bq54_head_detail_query_enabled = false;
bool g_bq54_head_detail_final_target_request = false;
bool g_bq54_identity_capture = false;
int g_bq54_head_detail_query_rc = -1;
std::size_t g_bq54_head_detail_bytes = 0;
std::string g_bq54_head_detail_path;
std::unique_ptr<q4::FixedThreeWorkerExecutor> g_bq54_workers;
q4::GdnExecutionContext g_bq54_gdn_execution_context;
std::vector<q4::GdnHeadAuditRow> g_bq54_cpu_audit_rows;
bool g_bq54_fault_injected = false;
std::size_t g_bq54_fault_position = 0;
bool g_bq54_preserve_request_state_on_call = false;
std::vector<std::string> g_bq54_cpu_fault_attempt_rows;
bool g_bq54_cpu_fault_attempts_pass = true;
std::string g_bq54_cpu_fault_progress_path;
std::string g_bq54_qkv_local_phase = "NOT_STARTED";
struct QkvAuditRow {
  std::size_t layer = 0, position = 0, m = 0;
  bool active_a16_equal = false, pre_bias_c_equal = false, full_output_equal = false;
  bool outputs_finite = false, guards_ok = false;
  std::size_t first_a16_difference = static_cast<std::size_t>(-1);
  std::size_t first_c_difference = static_cast<std::size_t>(-1);
  double original_wall_us = 0.0, shards_wall_us = 0.0;
};
std::vector<QkvAuditRow> g_bq54_qkv_audit_rows;
struct FfnAuditRow {
  std::size_t layer = 0, position = 0, m = 0;
  std::string projection;
  bool active_a16_equal = false, pre_bias_c_equal = false, full_output_equal = false;
  bool outputs_finite = false, guards_ok = false;
  std::size_t first_a16_difference = static_cast<std::size_t>(-1);
  std::size_t first_c_difference = static_cast<std::size_t>(-1);
  double original_wall_us = 0.0, candidate_wall_us = 0.0;
};
std::vector<FfnAuditRow> g_bq55_ffn_audit_rows;
std::string g_bq413_head_backend = "CPU";
std::string g_bq58_head_policy = "LEGACY";
bool g_bq58_head_pack_audit = false;
int g_bq58_head_audit_position = -1;
std::string g_bq58_head_pack_audit_path;
bool g_bq58_head_sharded = false;
int g_bq62_fault = 0;
bool g_bq62_fault_fired = false;
std::string g_bq413_head_graph_path;
std::string g_bq413_head_matmul_weight_path;
std::string g_bq413_head_matmul_layout = "FULL";
bool g_bq413_capture_head_fixtures = false;
bool g_bq413_head_init_fault_enabled = false;
bool g_capture_graph_init_unwind_rc = false;
int g_last_graph_init_unwind_rc = -1;
std::string g_bq413_head_init_fault_model_path;
language_output::HeadBackend* g_active_language_head_backend = nullptr;
std::string g_sample_role = "known H04_CHAT_FULL fixed-input replay; not autonomous generation";
std::string g_runtime_sha;
std::string g_binary_sha;
std::size_t g_app_fd_baseline = 0;
int g_fault_matmul_context_after = 0;
int g_fault_matmul_map_after = 0;
std::vector<float> g_embedding_table;
std::vector<float> g_final_norm_weight;
// B-Q4-8 decode packing experiments. The default path is bit-for-bit the
// Q4-7 conversion path; C1 reuses queried-shape staging buffers; C2 fuses
// NHWC permutation with FP16 conversion into the queried-shape buffer.
std::string g_gdn_pack_mode = "LEGACY";
std::string g_h24_matmul_context_policy = "resident-per-projection";
bool g_init_only_mode = false;
std::size_t g_init_context_count = 0;
bool g_q56_init_fault_fired = false;
int g_bq413_initfix_block_domain = 0;
bool g_bq413_initfix_graph_first = false;
std::vector<std::string> g_initfix_block_owners;
std::vector<std::string> g_bq54_qkv_owners;
std::vector<std::string> g_bq55_ffn_owners;
std::size_t g_initfix_a_bytes = 0, g_initfix_b_bytes = 0, g_initfix_c_bytes = 0;
const std::size_t kInitOnlyMemAvailableFloorKiB = 6u * 1024u * 1024u;
std::vector<std::string> g_init_resource_samples;
std::string g_init_resource_log_path;
struct GdnGraphInputWorkspace {
  std::vector<std::vector<uint8_t>> native_bytes;
  std::vector<std::vector<float>> transposed_float;
};
std::map<std::string, GdnGraphInputWorkspace> g_gdn_graph_input_workspaces;
GdnGraphInputWorkspace* g_bq58_head_workspace = nullptr;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

class Bq58ConditionalOstream {
 public:
  explicit Bq58ConditionalOstream(bool enabled) : value_(enabled ? new (&storage_) Stream() : nullptr) {
    if (enabled && bq58::diagnostic_counters && !g_bq54_request_phase.empty()) ++bq58::diag_head_streams;
  }
  ~Bq58ConditionalOstream() { if (value_) value_->~Stream(); }
  Bq58ConditionalOstream(const Bq58ConditionalOstream&) = delete;
  Bq58ConditionalOstream& operator=(const Bq58ConditionalOstream&) = delete;
  template <typename T> Bq58ConditionalOstream& operator<<(const T& value) { if (value_) *value_ << value; return *this; }
  std::string str() const { return value_ ? value_->str() : std::string(); }
 private:
  using Stream = std::ostringstream;
  typename std::aligned_storage<sizeof(Stream), alignof(Stream)>::type storage_;
  Stream* value_;
};
#define BQ58_LAZY_REQUIRE(condition, message) do { \
  if (!bq58::hotpath_lean) Require((condition), (message)); \
  else if (!(condition)) throw std::runtime_error(message); \
} while (false)

void MakeDir(const std::string& path);

struct ActiveLanguageHeadBackendScope {
  language_output::HeadBackend* previous = g_active_language_head_backend;
  ~ActiveLanguageHeadBackendScope() { g_active_language_head_backend = previous; }
};

bool IsGdnLayer(std::size_t layer) {
  static const model_spec::ModelSpec spec = model_spec::BuildModelSpec();
  Require(layer < spec.layers.size(), "layer index outside frozen Qwen ModelSpec");
  return spec.layers[layer].layer_type == model_spec::LayerType::kGdn;
}

bool IsFaLayer(std::size_t layer) { return !IsGdnLayer(layer); }

std::string HiddenOutputName(std::size_t layer) {
  std::ostringstream out;
  out << "hidden_after_layer_" << std::setw(2) << std::setfill('0') << layer;
  return out.str();
}

std::string EngineWeightInputRoot(const std::string& sample_root) {
  const char* configured = std::getenv("BQ48_WEIGHT_INPUT_ROOT");
  if (configured == nullptr || configured[0] == '\0') return sample_root;
  struct stat info{};
  Require(::stat(configured, &info) == 0 && S_ISDIR(info.st_mode),
          "BQ48_WEIGHT_INPUT_ROOT is not a readable directory");
  return configured;
}

std::string Quote(const std::string& value) {
  std::ostringstream out; out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') { out << '\\' << static_cast<char>(c); }
    else if (c == '\n') out << "\\n";
    else if (c == '\r') out << "\\r";
    else if (c == '\t') out << "\\t";
    else out << static_cast<char>(c);
  }
  out << '"'; return out.str();
}

std::vector<std::string> SplitExact(const std::string& value, char delimiter) {
  std::vector<std::string> fields;
  std::size_t begin = 0;
  while (true) {
    const std::size_t end = value.find(delimiter, begin);
    fields.push_back(value.substr(begin, end == std::string::npos ? end : end - begin));
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return fields;
}

void ParseQ55FfnLinearPolicy(const char* value) {
  g_bq55_ffn_linear_policy = (value != nullptr && value[0] != '\0') ? value : "OFF";
  g_bq55_ffn_routes.clear();
  if (g_bq55_ffn_linear_policy == "OFF") return;
  for (const std::string& clause : SplitExact(g_bq55_ffn_linear_policy, ';')) {
    const std::size_t equals = clause.find('=');
    Require(equals != std::string::npos && equals > 0 && equals + 1 < clause.size(),
            "BQ55_FFN_LINEAR_POLICY clause must be ID=P25_ROUTE,D1_ROUTE");
    const std::string identity = clause.substr(0, equals);
    const std::vector<std::string> routes = SplitExact(clause.substr(equals + 1), ',');
    Require(routes.size() == 2 && !routes[0].empty() && !routes[1].empty(),
            "BQ55_FFN_LINEAR_POLICY requires exactly P25 and D1 route values");
    const std::size_t marker = identity.find("_FFN_");
    Require(identity.size() >= 8 && identity[0] == 'L' && marker != std::string::npos,
            "BQ55_FFN_LINEAR_POLICY identity must be L<layer>_FFN_GATE/UP/DOWN");
    const std::string layer_text = identity.substr(1, marker - 1);
    Require(!layer_text.empty() && std::all_of(layer_text.begin(), layer_text.end(),
            [](unsigned char c) { return c >= '0' && c <= '9'; }),
            "BQ55_FFN_LINEAR_POLICY layer index is malformed");
    const int layer = std::stoi(layer_text);
    const std::string projection = identity.substr(marker + 5);
    Require(layer >= 0 && layer < 24 &&
                (projection == "GATE" || projection == "UP" || projection == "DOWN"),
            "BQ55_FFN_LINEAR_POLICY identity is outside the 24-layer FFN projection set");
    const auto valid_route = [](const std::string& route) {
      return route == "SINGLE" || route == "N_SPLIT";
    };
    const bool k_prefill = projection == "DOWN" && routes[0] == "SPLIT_K" &&
        (routes[1] == "N_SPLIT" || routes[1] == "SINGLE");
    Require((valid_route(routes[0]) && valid_route(routes[1])) || k_prefill,
            "BQ57 only down P25 may use SPLIT_K with N_SPLIT or SINGLE decode");
    Require(g_bq55_ffn_routes.emplace(identity, std::make_pair(routes[0], routes[1])).second,
            "BQ55_FFN_LINEAR_POLICY repeats an exact projection identity");
  }
  Require(!g_bq55_ffn_routes.empty(), "BQ55_FFN_LINEAR_POLICY is empty after parsing");
}

bool Q56ReplaceFfnParent(const std::string& identity) {
  const char* flag = std::getenv("BQ56_FFN_REPLACE_PARENTS");
  if (flag == nullptr || std::string(flag) == "0") return false;
  Require(std::string(flag) == "1", "BQ56_FFN_REPLACE_PARENTS must be 0 or 1");
  const auto it = g_bq55_ffn_routes.find(identity);
  return it != g_bq55_ffn_routes.end() &&
         (it->second.first == "N_SPLIT" || it->second.first == "SPLIT_K") &&
         it->second.second == "N_SPLIT";
}

bool Q510SkipParent(const std::string& id) {
  if(id.find("_GDN_QKV")!=std::string::npos && bq510::options.z==2)return true;
  if(id.find("_GDN_Z")!=std::string::npos && bq510::options.z!=0)return true;
  if(id.find("_GDN_OUT")!=std::string::npos && bq510::options.out_p && bq510::options.out_d)return true;
  return Q56ReplaceFfnParent(id);
}

std::size_t ReadMemAvailableKiB() {
  std::ifstream input("/proc/meminfo");
  Require(static_cast<bool>(input), "cannot read /proc/meminfo for init-only memory guard");
  std::string key, unit;
  std::size_t value = 0;
  while (input >> key >> value >> unit) {
    if (key == "MemAvailable:") return value;
  }
  throw std::runtime_error("MemAvailable is missing from /proc/meminfo");
}

std::size_t CountFds();
void RecordInitResourceSample(const std::string& stage, const std::string& owner) {
  if (!g_init_only_mode && g_bq413_initfix_block_domain != 1) return;
  const std::size_t available_kib = ReadMemAvailableKiB();
  struct rusage usage{};
  const int usage_rc = getrusage(RUSAGE_SELF, &usage);
  std::ostringstream row;
  row << "{\"sample\":" << g_init_resource_samples.size() + 1
      << ",\"stage\":" << Quote(stage) << ",\"owner\":" << Quote(owner)
      << ",\"created_matmul_contexts\":" << g_init_context_count
      << ",\"fd_count\":" << CountFds()
      << ",\"mem_available_kib\":" << available_kib
      << ",\"process_max_rss_kib\":" << (usage_rc == 0 ? usage.ru_maxrss : -1)
      << ",\"getrusage_rc\":" << usage_rc << '}';
  g_init_resource_samples.push_back(row.str());
  if (!g_init_resource_log_path.empty()) {
    std::ofstream log(g_init_resource_log_path.c_str(), std::ios::out | std::ios::app);
    Require(static_cast<bool>(log), "cannot append init-only resource sample log");
    log << row.str() << '\n';
    log.flush();
    Require(static_cast<bool>(log), "cannot flush init-only resource sample log");
  }
  if (available_kib < bq510::init_memory_floor_kib)
    throw std::runtime_error("BQ412_INIT_ONLY_MEMORY_FLOOR_REACHED MemAvailable_kib=" +
                             std::to_string(available_kib) + " floor_kib=" +
                             std::to_string(bq510::init_memory_floor_kib) + " stage=" + stage +
                             " owner=" + owner);
}

std::string ShapeJson(const std::vector<uint32_t>& shape) {
  std::ostringstream out; out << '[';
  for (std::size_t i = 0; i < shape.size(); ++i) out << (i ? "," : "") << shape[i];
  out << ']'; return out.str();
}

std::vector<uint8_t> ReadBytes(const std::string& path) {
  std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
  Require(bool(input), "cannot open " + path);
  const std::streamoff size = input.tellg(); Require(size >= 0, "cannot size " + path);
  std::vector<uint8_t> bytes(static_cast<std::size_t>(size)); input.seekg(0);
  if (size) input.read(reinterpret_cast<char*>(bytes.data()), size);
  Require(bool(input) || size == 0, "cannot read " + path); return bytes;
}

std::vector<float> ReadF32(const std::string& path) {
  const std::vector<uint8_t> bytes = ReadBytes(path);
  Require(bytes.size() % sizeof(float) == 0, "float32 byte count is invalid: " + path);
  std::vector<float> values(bytes.size() / sizeof(float));
  if (!bytes.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
  for (float value : values) Require(std::isfinite(value), "nonfinite float32 data: " + path);
  return values;
}

std::vector<int64_t> ReadI64(const std::string& path) {
  const std::vector<uint8_t> bytes = ReadBytes(path);
  Require(bytes.size() % sizeof(int64_t) == 0, "int64 byte count is invalid: " + path);
  std::vector<int64_t> values(bytes.size() / sizeof(int64_t));
  if (!bytes.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

void WriteBytes(const std::string& path, const void* data, std::size_t size) {
  if (!g_capture_artifacts) return;
  std::ofstream output(path.c_str(), std::ios::binary);
  Require(bool(output), "cannot create " + path);
  if (size) output.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  Require(bool(output), "write failed " + path);
}

void WriteOwnedBytes(const std::string& path, const void* data, std::size_t size) {
  const std::size_t slash = path.find_last_of('/');
  if (slash != std::string::npos) MakeDir(path.substr(0, slash));
  std::ofstream output(path.c_str(), std::ios::binary);
  Require(static_cast<bool>(output), "cannot create bounded head fixture " + path);
  if (size) output.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  Require(static_cast<bool>(output), "failed writing bounded head fixture " + path);
}

void MakeDir(const std::string& path);

void WriteText(const std::string& path, const std::string& value) {
  std::ofstream output(path.c_str()); Require(bool(output), "cannot create " + path);
  output << value; Require(bool(output), "write failed " + path);
}

void AppendOwnedText(const std::string& path, const std::string& value) {
  const std::size_t slash = path.find_last_of('/');
  if (slash != std::string::npos) MakeDir(path.substr(0, slash));
  std::ofstream output(path.c_str(), std::ios::binary | std::ios::app);
  Require(bool(output), "cannot append " + path);
  output << value;
  output.flush();
  Require(bool(output), "append failed " + path);
}

void Bq54HeadApiEvidence(const std::string& stage, int rc,
                         const std::string& detail = "null") {
  if (bq58::diagnostic_counters && !g_bq54_request_phase.empty()) ++bq58::diag_head_evidence;
  if (g_bq54_mode != "HEAD_COMPARE" || g_bq54_head_compare_root.empty()) return;
  std::ostringstream row;
  row << "{\"schema\":\"BQ54R_HEAD_API_V1\",\"event_id\":"
      << Quote(g_bq54_event_id) << ",\"mask\":" << Quote(g_bq54_head_mask)
      << ",\"fixture\":" << (g_bq54_head_compare_fixture.empty()
          ? "null" : Quote(g_bq54_head_compare_fixture))
      << ",\"stage\":" << Quote(stage) << ",\"rc\":" << rc
      << ",\"detail\":" << detail << "}\n";
  AppendOwnedText(g_bq54_head_compare_root + "/head_api.jsonl", row.str());
}

std::string ReadTextFile(const std::string& path) {
  std::ifstream input(path.c_str(), std::ios::binary);
  Require(bool(input), "cannot open text evidence " + path);
  std::ostringstream text; text << input.rdbuf();
  Require(bool(input) || input.eof(), "cannot read text evidence " + path);
  return text.str();
}

void MakeDir(const std::string& path) {
  if (path.empty() || path == "." || path == "/") return;
  const std::size_t slash = path.find_last_of('/');
  if (slash != std::string::npos) MakeDir(path.substr(0, slash));
  if (::mkdir(path.c_str(), 0755) != 0) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0 || (info.st_mode & S_IFMT) != S_IFDIR)
      throw std::runtime_error("cannot create directory " + path);
  }
}

std::size_t CountFds() {
  std::size_t count = 0;
  DIR* directory = ::opendir("/proc/self/fd");
  if (!directory) return 0;
  const int inventory_fd = ::dirfd(directory);
  while (const dirent* entry = ::readdir(directory)) {
    if (entry->d_name[0] == '.') continue;
    char* end = nullptr;
    const long fd = std::strtol(entry->d_name, &end, 10);
    if (end && *end == '\0' && fd != inventory_fd) ++count;
  }
  ::closedir(directory); return count;
}

std::string FdInventoryJson() {
  DIR* directory = ::opendir("/proc/self/fd");
  if (!directory) return "{\"available\":false,\"errno\":" + std::to_string(errno) + "}";
  const int inventory_fd = ::dirfd(directory);
  std::vector<long> observed_fds;
  while (const dirent* entry = ::readdir(directory)) {
    if (entry->d_name[0] == '.') continue;
    char* end = nullptr;
    const long fd = std::strtol(entry->d_name, &end, 10);
    if (end && *end == '\0' && fd != inventory_fd) observed_fds.push_back(fd);
  }
  std::ostringstream out;
  out << "{\"available\":true,\"entries\":[";
  bool first = true;
  std::size_t count = 0;
  for (long fd : observed_fds) {
    ++count;
    char target[4096] = {};
    const std::string link = std::string("/proc/self/fd/") + std::to_string(fd);
    const ssize_t length = ::readlink(link.c_str(), target, sizeof(target) - 1);
    struct stat fd_stat{};
    const int stat_rc = ::fstat(static_cast<int>(fd), &fd_stat);
    std::ifstream fdinfo("/proc/self/fdinfo/" + std::to_string(fd));
    std::ostringstream fdinfo_text;
    std::string fdinfo_line;
    while (std::getline(fdinfo, fdinfo_line)) {
      if (fdinfo_text.tellp() > 0) fdinfo_text << ';';
      fdinfo_text << fdinfo_line;
    }
    if (!first) out << ',';
    first = false;
    out << "{\"fd\":" << fd << ",\"target\":";
    if (length < 0) out << "null,\"readlink_errno\":" << errno;
    else out << Quote(std::string(target, static_cast<std::size_t>(length))) << ",\"readlink_errno\":0";
    out << ",\"fstat_rc\":" << stat_rc;
    if (stat_rc == 0)
      out << ",\"device\":" << static_cast<unsigned long long>(fd_stat.st_dev)
          << ",\"inode\":" << static_cast<unsigned long long>(fd_stat.st_ino)
          << ",\"mode\":" << static_cast<unsigned long long>(fd_stat.st_mode);
    out << ",\"fdinfo\":" << Quote(fdinfo_text.str());
    out << '}';
  }
  ::closedir(directory);
  out << "],\"count\":" << count << '}';
  return out.str();
}

std::string RuntimeMaps() {
  std::ifstream input("/proc/self/maps"); std::ostringstream out; std::string line;
  while (std::getline(input, line)) if (line.find("librknnrt.so") != std::string::npos) out << line << '\n';
  return out.str();
}

std::string RuntimeVersion() {
  std::ifstream maps("/proc/self/maps");
  Require(maps.is_open(), "cannot open /proc/self/maps");
  std::string line, mapped, device; unsigned long long inode = 0;
  while (std::getline(maps, line)) {
    std::istringstream fields(line);
    std::string address, permissions, offset, dev, path;
    unsigned long long ino = 0;
    Require(static_cast<bool>(fields >> address >> permissions >> offset >> dev >> ino), "invalid /proc/self/maps entry");
    std::getline(fields, path);
    const auto begin = path.find_first_not_of(' ');
    if (begin == std::string::npos) continue;
    path.erase(0, begin);
    const std::string deleted = " (deleted)";
    bool is_deleted = path.size() >= deleted.size() && path.compare(path.size()-deleted.size(), deleted.size(), deleted) == 0;
    std::string name_path = is_deleted ? path.substr(0, path.size()-deleted.size()) : path;
    const auto slash = name_path.find_last_of('/');
    if (name_path.substr(slash == std::string::npos ? 0 : slash+1) != "librknnrt.so") continue;
    Require(!is_deleted, "mapped librknnrt.so was deleted");
    if (mapped.empty()) { mapped = name_path; device = dev; inode = ino; }
    else Require(mapped == name_path && device == dev && inode == ino, "multiple or inconsistent librknnrt.so mappings");
  }
  Require(!maps.bad() && !mapped.empty() && inode != 0, "missing or unreadable librknnrt.so mapping");
  char canonical[PATH_MAX];
  Require(::realpath(mapped.c_str(), canonical) != nullptr, "cannot resolve mapped librknnrt.so");
  struct stat st{};
  Require(::stat(canonical, &st) == 0 && S_ISREG(st.st_mode), "mapped librknnrt.so is not a regular file");
  unsigned int dev_major = 0, dev_minor = 0; char extra = 0;
  Require(std::sscanf(device.c_str(), "%x:%x%c", &dev_major, &dev_minor, &extra) == 2 &&
          major(st.st_dev) == dev_major && minor(st.st_dev) == dev_minor &&
          static_cast<unsigned long long>(st.st_ino) == inode, "mapped librknnrt.so identity changed");
  const char* configured = std::getenv("QWEN_RUNTIME_PATH");
  if (configured && *configured) {
    char configured_real[PATH_MAX];
    Require(::realpath(configured, configured_real) != nullptr, "cannot resolve QWEN_RUNTIME_PATH");
    Require(std::string(canonical) == configured_real, "mapped librknnrt.so differs from QWEN_RUNTIME_PATH");
  }
  return canonical;
}

struct FileIdentity { std::string sha; std::size_t bytes = 0; };
using FileMap = std::map<std::string, FileIdentity>;
bool g_persist_graph_sessions = false;
std::map<std::string, rknn_context> g_graph_sessions;
std::map<std::string, std::size_t> g_graph_model_sizes;
std::set<std::string> g_graph_verified_paths;
std::map<std::string, FileMap> g_graph_manifests;
std::map<std::string, std::size_t> g_graph_path_ids;
struct GraphDestroyRecord {
  std::size_t record_id = 0;
  std::size_t graph_id = 0;
  std::size_t engine_generation = 0;
  int rc = -1;
};
std::vector<GraphDestroyRecord> g_graph_destroy_records;
std::size_t g_engine_generation = 0;
std::string g_fd_inventory_process_start;
std::string g_fd_inventory_after_first_matmul;
std::string g_fd_inventory_after_first_graph;
std::map<std::string, std::vector<uint8_t>> g_graph_model_data;

struct GraphCodec {
  rknn_input_output_num io{};
  std::vector<rknn_tensor_attr> input_attrs;
  std::vector<rknn_tensor_attr> output_attrs;
  int io_query_rc = -1;
  std::vector<int> input_attr_query_rcs;
  std::vector<int> output_attr_query_rcs;
  int sdk_query_rc = -1;
  int mem_query_rc = -1;
  std::string api_version;
  std::string driver_version;
  uint64_t weight_bytes = 0;
  uint64_t internal_bytes = 0;
  uint64_t dma_bytes = 0;
  std::uint64_t bq58_generation = 0;
  rknn_context bq58_context = 0;
  bool bq58_head_validated = false;
};
std::map<std::string, GraphCodec> g_graph_codecs;

void Bq58BindHeadCodec(GraphCodec* codec, rknn_context context, bool requery) {
  Require(codec && context && codec->io.n_input == 1 && codec->io.n_output == 1 &&
              codec->input_attrs.size() == 1 && codec->output_attrs.size() == 1,
          "BQ58 head IO arity differs from fixed contract");
  if (requery) {
    rknn_input_output_num io{}; rknn_tensor_attr in{}, out{}; in.index = out.index = 0;
    Require(rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) == RKNN_SUCC &&
                rknn_query(context, RKNN_QUERY_INPUT_ATTR, &in, sizeof(in)) == RKNN_SUCC &&
                rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &out, sizeof(out)) == RKNN_SUCC,
            "BQ58 head requery failed for new context generation");
    const auto same = [](const rknn_tensor_attr& a, const rknn_tensor_attr& b) {
      if (a.n_dims != b.n_dims || a.n_elems != b.n_elems || a.size != b.size ||
          a.size_with_stride != b.size_with_stride || a.w_stride != b.w_stride || a.h_stride != b.h_stride ||
          a.type != b.type || a.fmt != b.fmt || std::strcmp(a.name, b.name) != 0) return false;
      for (std::uint32_t i = 0; i < a.n_dims; ++i) if (a.dims[i] != b.dims[i]) return false;
      return true;
    };
    Require(io.n_input == 1 && io.n_output == 1 && same(in, codec->input_attrs[0]) && same(out, codec->output_attrs[0]),
            "BQ58 cached head attrs differ in new context generation");
  }
  const auto& in = codec->input_attrs[0]; const auto& out = codec->output_attrs[0];
  Require(std::string(in.name)=="normalized_hidden" && in.n_dims==2 && in.dims[0]==1 && in.dims[1]==1024 &&
              in.n_elems==1024 && in.type==RKNN_TENSOR_FLOAT16 && in.size==2048 && in.size_with_stride==2048 &&
              std::string(out.name)=="logits" && out.n_dims==2 && out.dims[0]==1 && out.dims[1]==248320 &&
              out.n_elems==248320 && out.type==RKNN_TENSOR_FLOAT16 && out.size==496640 && out.size_with_stride==496640,
          "BQ58 fixed head IO contract invalid");
  codec->bq58_generation = bq58::engine_generation; codec->bq58_context = context; codec->bq58_head_validated = true;
}

FileMap LoadFileManifest(const std::string& root) {
  std::ifstream input((root + "/files.tsv").c_str());
  Require(bool(input), "H04 package files.tsv missing: " + root);
  FileMap files; std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line); std::string sha, relative; std::size_t bytes = 0;
    if (!(row >> sha >> bytes >> relative) || sha.size() != 64 || !files.emplace(relative, FileIdentity{sha, bytes}).second)
      throw std::runtime_error("malformed/duplicate package identity row");
  }
  Require(!files.empty(), "empty package identity manifest"); return files;
}

FileMap LoadGraphFileManifest(const std::string& root) {
  std::ifstream input((root + "/graph_files.tsv").c_str());
  Require(bool(input), "package graph_files.tsv missing: " + root);
  FileMap files; std::string line;
  while (std::getline(input, line)) {
    std::istringstream row(line); std::string sha, relative; std::size_t bytes = 0;
    if (!(row >> sha >> bytes >> relative) || sha.size() != 64 || !files.emplace(relative, FileIdentity{sha, bytes}).second)
      throw std::runtime_error("malformed/duplicate graph identity row");
  }
  Require(!files.empty(), "empty graph identity manifest"); return files;
}

void VerifyGraphFile(const std::string& model_path) {
  if (g_graph_verified_paths.count(model_path)) return;
  const std::size_t marker = model_path.rfind("/graphs/");
  Require(marker != std::string::npos, "Graph path is outside its package graph directory");
  const std::string package_root = model_path.substr(0, marker);
  const std::string relative = model_path.substr(marker + 8);
  auto manifest = g_graph_manifests.find(package_root);
  if (manifest == g_graph_manifests.end())
    manifest = g_graph_manifests.emplace(package_root, LoadGraphFileManifest(package_root)).first;
  const auto found = manifest->second.find(relative);
  Require(found != manifest->second.end(), "Graph is not listed in its package graph_files.tsv: " + package_root + "/" + relative);
  struct stat info{};
  Require(::stat(model_path.c_str(), &info) == 0 && static_cast<std::size_t>(info.st_size) == found->second.bytes,
          "Graph byte count differs from graph_files.tsv: " + relative);
  Require(adapter::sha256_file(model_path) == found->second.sha, "Graph SHA-256 differs from graph_files.tsv: " + relative);
  g_graph_verified_paths.insert(model_path);
}

void VerifyPackageFile(const std::string& root, const std::string& relative, const FileMap& files) {
  const auto found = files.find(relative);
  Require(found != files.end(), "package file is not listed in files.tsv: " + relative);
  const std::string path = root + "/" + relative;
  struct stat info{};
  Require(::stat(path.c_str(), &info) == 0 && static_cast<std::size_t>(info.st_size) == found->second.bytes,
          "package byte count mismatch: " + relative);
  Require(adapter::sha256_file(path) == found->second.sha, "package SHA-256 mismatch: " + relative);
}

std::string MatmulName(const adapter::ProjectionSpec& spec) {
  if (spec.family == "GDN") return std::string("gdn.") + spec.projection;
  if (spec.family == "FA") return std::string("fa.") + spec.projection;
  return std::string("ffn.") + spec.projection;
}

struct WeightSwitchProfile {
  std::string sha256;
  std::size_t bytes = 0;
  std::size_t calls = 0;
  double call_wall_us = 0.0;
  double finite_scan_us = 0.0;
  double b_protect_us = 0.0;
  double b_memcpy_us = 0.0;
  double to_device_sync_us = 0.0;
  double rebind_us = 0.0;
  double cpu_backup_copy_us = 0.0;
  double spec_update_us = 0.0;

  double measured_children_us() const {
    return finite_scan_us + b_protect_us + b_memcpy_us + to_device_sync_us + rebind_us +
           cpu_backup_copy_us + spec_update_us;
  }
};

struct H24SharedMatmulBank {
  std::map<std::string, std::shared_ptr<b4::MatMulContext>> contexts;
  std::map<std::string, b4::LinearWeight> weights_by_spec;
  std::map<std::string, std::string> sha_by_spec;
  std::size_t active_layer = static_cast<std::size_t>(-1);
  std::size_t activation_count = 0;
  std::size_t replace_call_count = 0;
  std::size_t transferred_weight_bytes = 0;
  double replace_wall_ms = 0.0;
  std::vector<std::size_t> activation_by_layer = std::vector<std::size_t>(24, 0);
  std::map<std::string, WeightSwitchProfile> switch_by_spec;

  double Activate(std::size_t layer) {
    Require(layer < activation_by_layer.size(), "shared MatMul bank layer is outside H24");
    if (active_layer == layer) return 0.0;
    const bool measure_component_timing = !g_timing_fastpath;
    Clock::time_point started{};
    if (measure_component_timing) started = Clock::now();
    std::size_t seen = 0;
    for (const auto& spec : adapter::projection_specs()) {
      if (static_cast<std::size_t>(spec.layer) != layer) continue;
      const std::string context_name = MatmulName(spec);
      const auto context = contexts.find(context_name);
      const auto weight = weights_by_spec.find(spec.id);
      Require(context != contexts.end() && context->second != nullptr,
              "shared MatMul bank missing context " + context_name);
      Require(weight != weights_by_spec.end(), "shared MatMul bank missing layer weight " + spec.id);
      b4::ColdTiming before{};
      if (measure_component_timing) before = context->second->cold();
      context->second->replace_weight_same_shape(weight->second);
      b4::ColdTiming after{};
      if (measure_component_timing) after = context->second->cold();
      Require(context->second->weight().spec.name == spec.id &&
                  context->second->weight().spec.k == spec.k &&
                  context->second->weight().spec.n == spec.n,
              "shared MatMul bank weight identity/shape mismatch after rebind " + spec.id);
      WeightSwitchProfile& profile = switch_by_spec[spec.id];
      profile.sha256 = sha_by_spec.at(spec.id);
      profile.bytes = weight->second.b_kn.size() * sizeof(std::uint16_t);
      ++profile.calls;
      if (measure_component_timing) {
        profile.call_wall_us += after.weight_switch_call_wall_us - before.weight_switch_call_wall_us;
        profile.finite_scan_us += after.weight_switch_finite_scan_us - before.weight_switch_finite_scan_us;
        profile.b_protect_us += after.weight_switch_b_protect_us - before.weight_switch_b_protect_us;
        profile.b_memcpy_us += after.weight_switch_b_memcpy_us - before.weight_switch_b_memcpy_us;
        profile.to_device_sync_us += after.weight_switch_to_device_us - before.weight_switch_to_device_us;
        profile.rebind_us += after.weight_switch_rebind_us - before.weight_switch_rebind_us;
        profile.cpu_backup_copy_us += after.weight_switch_backup_copy_us - before.weight_switch_backup_copy_us;
        profile.spec_update_us += after.weight_switch_spec_update_us - before.weight_switch_spec_update_us;
      }
      transferred_weight_bytes += weight->second.b_kn.size() * sizeof(std::uint16_t);
      ++replace_call_count;
      ++seen;
    }
    const std::size_t expected = IsFaLayer(layer) ? 7 : 6;
    Require(seen == expected, "shared MatMul bank activation did not bind every layer projection");
    active_layer = layer;
    ++activation_count;
    ++activation_by_layer[layer];
    if (!measure_component_timing) return 0.0;
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    replace_wall_ms += elapsed;
    return elapsed;
  }

  std::string SummaryJson() const {
    std::ostringstream out;
    double call_wall_us = 0.0, child_us = 0.0;
    for (const auto& item : switch_by_spec) {
      call_wall_us += item.second.call_wall_us;
      child_us += item.second.measured_children_us();
    }
    out << "{\"policy\":\"shared-shape-bank\",\"simultaneous_contexts\":" << contexts.size()
        << ",\"distinct_weight_specs\":" << weights_by_spec.size()
        << ",\"activation_count\":" << activation_count
        << ",\"replace_call_count\":" << replace_call_count
        << ",\"transferred_weight_bytes\":" << transferred_weight_bytes
        << ",\"replace_wall_ms\":" << std::setprecision(12) << replace_wall_ms
        << ",\"replace_component_totals_us\":{\"activate_parent_wall\":" << replace_wall_ms * 1000.0
        << ",\"replace_call_wall\":" << call_wall_us
        << ",\"finite_scan\":";
    double finite_scan_us = 0.0, b_protect_us = 0.0, b_memcpy_us = 0.0;
    double sync_us = 0.0, bind_us = 0.0, backup_us = 0.0, metadata_us = 0.0;
    for (const auto& item : switch_by_spec) {
      finite_scan_us += item.second.finite_scan_us;
      b_protect_us += item.second.b_protect_us;
      b_memcpy_us += item.second.b_memcpy_us;
      sync_us += item.second.to_device_sync_us;
      bind_us += item.second.rebind_us;
      backup_us += item.second.cpu_backup_copy_us;
      metadata_us += item.second.spec_update_us;
    }
    out << finite_scan_us << ",\"B_protect\":" << b_protect_us
        << ",\"B_memcpy\":" << b_memcpy_us << ",\"TO_DEVICE_sync\":" << sync_us
        << ",\"set_io_mem_bind\":" << bind_us << ",\"CPU_backup_copy\":" << backup_us
        << ",\"weight_metadata_update\":" << metadata_us
        << ",\"replace_call_unattributed\":" << (call_wall_us - child_us)
        << ",\"activate_parent_unattributed\":"
        << (replace_wall_ms * 1000.0 - call_wall_us) << '}'
        << ",\"activation_by_layer\":[";
    for (std::size_t i = 0; i < activation_by_layer.size(); ++i)
      out << (i ? "," : "") << activation_by_layer[i];
    out << "],\"weight_identity_sha256\":{";
    bool first = true;
    for (const auto& item : sha_by_spec) {
      if (!first) out << ',';
      first = false;
      out << Quote(item.first) << ':' << Quote(item.second);
    }
    out << "},\"switch_cost_by_spec\":[";
    bool first_profile = true;
    for (const auto& item : switch_by_spec) {
      const auto& spec = adapter::projection_spec(item.first);
      const auto& profile = item.second;
      if (!first_profile) out << ',';
      first_profile = false;
      out << "{\"id\":" << Quote(item.first) << ",\"layer\":" << spec.layer
          << ",\"sha256\":" << Quote(profile.sha256) << ",\"K\":" << spec.k
          << ",\"N\":" << spec.n << ",\"bytes\":" << profile.bytes
          << ",\"calls\":" << profile.calls << ",\"call_wall_us\":" << profile.call_wall_us
          << ",\"finite_scan_us\":" << profile.finite_scan_us
          << ",\"B_protect_us\":" << profile.b_protect_us
          << ",\"B_memcpy_us\":" << profile.b_memcpy_us
          << ",\"TO_DEVICE_sync_us\":" << profile.to_device_sync_us
          << ",\"set_io_mem_bind_us\":" << profile.rebind_us
          << ",\"CPU_backup_copy_us\":" << profile.cpu_backup_copy_us
          << ",\"weight_metadata_update_us\":" << profile.spec_update_us
          << ",\"unattributed_us\":"
          << (profile.call_wall_us - profile.measured_children_us()) << '}';
    }
    out << "]}";
    return out.str();
  }
};

std::shared_ptr<H24SharedMatmulBank> g_h24_shared_matmul_bank;

std::map<std::string, std::shared_ptr<b4::MatMulContext>> CreateMatmulContexts(
    const std::string& root, const FileMap& files, std::size_t layer, const std::string& owner) {
  std::map<std::string, std::shared_ptr<b4::MatMulContext>> contexts;
  const int storage_m_capacity = g_bq51_check_policy == "C2_LEAN_TIGHT" ? 25 : b4::kMaxM;
  for (const auto& spec : adapter::projection_specs()) {
    if (static_cast<std::size_t>(spec.layer) != layer) continue;
    if (Q510SkipParent(spec.id)) continue;
    const std::string relative = "weights_fp16_bkn/" + spec.id + ".B_KN.f16le.bin";
    VerifyPackageFile(root, relative, files);
    auto weight = adapter::load_weight(spec, root + "/" + relative, files.at(relative).sha);
    if (g_bq413_initfix_block_domain == 1) {
      RecordInitResourceSample("before_matmul_context", owner + "." + spec.id);
      Require(ReadMemAvailableKiB() >= bq510::init_memory_floor_kib, "BQ413_INITFIX_MEMORY_FLOOR_REACHED");
    }
    auto context = adapter::create_backend(std::move(weight), owner + "." + spec.id, {1, 8, 16, 22, 25},
                                           g_bq413_initfix_block_domain, storage_m_capacity);
    if (g_bq413_initfix_block_domain == 1) {
      g_initfix_block_owners.push_back(owner + "." + spec.id);
      for (const auto& region : context->user_memory_regions()) {
        if (region.name == "A") g_initfix_a_bytes += region.bytes;
        else if (region.name == "B") g_initfix_b_bytes += region.bytes;
        else if (region.name == "C") g_initfix_c_bytes += region.bytes;
      }
    }
    context->set_batched_guard(true);
    contexts.emplace(MatmulName(spec), std::shared_ptr<b4::MatMulContext>(std::move(context)));
    if (g_init_only_mode || g_bq413_initfix_block_domain == 1) {
      ++g_init_context_count;
      RecordInitResourceSample("matmul_context_created", owner + "." + spec.id);
    }
    if (g_fault_matmul_map_after > 0 &&
        contexts.size() == static_cast<std::size_t>(g_fault_matmul_map_after))
      throw std::runtime_error("BQ4_INJECTED_PARTIAL_MATMUL_MAP_INIT after_contexts=" + std::to_string(contexts.size()));
  }
  const std::size_t expected = IsFaLayer(layer) ? 7 : 6;
  std::size_t replaced = 0;
  for (const auto& spec : adapter::projection_specs())
    if (static_cast<std::size_t>(spec.layer) == layer && Q510SkipParent(spec.id)) ++replaced;
  Require(contexts.size() + replaced == expected, "incomplete per-layer RKNN MatMul context set");
  return contexts;
}

std::shared_ptr<H24SharedMatmulBank> CreateH24SharedMatmulBank(
    const std::string& root, const FileMap& files) {
  auto bank = std::make_shared<H24SharedMatmulBank>();
  std::map<std::string, adapter::ProjectionSpec> representative_by_context;
  for (const auto& spec : adapter::projection_specs()) {
    const std::string relative = "weights_fp16_bkn/" + spec.id + ".B_KN.f16le.bin";
    const auto file = files.find(relative);
    Require(file != files.end(), "shared MatMul bank manifest entry missing " + relative);
    bank->weights_by_spec.emplace(spec.id,
        adapter::load_weight(spec, root + "/" + relative, file->second.sha));
    bank->sha_by_spec.emplace(spec.id, file->second.sha);
    representative_by_context.emplace(MatmulName(spec), spec);
  }
  for (const auto& item : representative_by_context) {
    const adapter::ProjectionSpec& spec = item.second;
    const auto weight = bank->weights_by_spec.find(spec.id);
    Require(weight != bank->weights_by_spec.end(), "shared bank representative weight missing");
    b4::LinearWeight initial = weight->second;
    auto context = adapter::create_backend(std::move(initial), "BQ411_H24_BANK." + item.first, {1, 8, 16, 22, 25});
    context->set_batched_guard(true);
    bank->contexts.emplace(item.first, std::shared_ptr<b4::MatMulContext>(std::move(context)));
  }
  Require(bank->weights_by_spec.size() == 150 && bank->contexts.size() == 10,
          "shared H24 MatMul bank has unexpected weight/context inventory");
  return bank;
}

struct QkvShardJob {
  std::array<b4::MatMulContext*, 3>* contexts = nullptr;
  std::array<std::vector<float>*, 3>* outputs = nullptr;
  const float* input = nullptr;
  std::size_t m = 0;
};

void RunQkvShardLane(void* opaque, int lane) {
  QkvShardJob& job = *static_cast<QkvShardJob*>(opaque);
  b4::MatMulContext* context = (*job.contexts)[static_cast<std::size_t>(lane)];
  std::vector<float>* output = (*job.outputs)[static_cast<std::size_t>(lane)];
  context->linear(job.input, output->data(), job.m * 2048u, true);
}

std::string HashBufferSha256(const void* data, std::size_t bytes) {
  static std::uint64_t sequence = 0;
  const std::string path = "/tmp/BQ54-native-hash-" + std::to_string(getpid()) + "-" +
                           std::to_string(++sequence) + ".bin";
  {
    std::ofstream output(path.c_str(), std::ios::binary | std::ios::trunc);
    Require(static_cast<bool>(output), "cannot create temporary Q5-4 hash input");
    if (bytes) output.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    Require(static_cast<bool>(output), "cannot write temporary Q5-4 hash input");
  }
  std::string digest;
  try { digest = adapter::sha256_file(path); }
  catch (...) { (void)::unlink(path.c_str()); throw; }
  Require(::unlink(path.c_str()) == 0, "cannot remove temporary Q5-4 hash input");
  return digest;
}

void AppendU64Le(std::vector<std::uint8_t>* output, std::uint64_t value) {
  for (unsigned int shift = 0; shift < 64; shift += 8)
    output->push_back(static_cast<std::uint8_t>((value >> shift) & 0xffu));
}

std::pair<std::string, std::size_t> CanonicalCommittedStateSha256(
    const state::StateSnapshot& snapshot) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(32u + snapshot.layers.size() * 32u + 20u * 1024u * 1024u);
  AppendU64Le(&bytes, snapshot.committed_tokens);
  AppendU64Le(&bytes, snapshot.layers.size());
  for (const auto& layer : snapshot.layers) {
    AppendU64Le(&bytes, layer.layer_index);
    AppendU64Le(&bytes, static_cast<std::uint64_t>(layer.layer_type));
    AppendU64Le(&bytes, layer.valid_tokens);
    const auto append_values = [&](const std::vector<float>& values, std::size_t count) {
      Require(count <= values.size(), "BQ54 canonical state active span exceeds its backing array");
      AppendU64Le(&bytes, count);
      const auto* first = reinterpret_cast<const std::uint8_t*>(values.data());
      bytes.insert(bytes.end(), first, first + count * sizeof(float));
    };
    if (IsGdnLayer(layer.layer_index)) {
      append_values(layer.convolution_history, layer.convolution_history.size());
      append_values(layer.recurrent_matrix, layer.recurrent_matrix.size());
    } else {
      const std::size_t active_kv = layer.valid_tokens * 2u * 256u;
      append_values(layer.keys, active_kv);
      append_values(layer.values, active_kv);
    }
  }
  const std::string digest = HashBufferSha256(bytes.data(), bytes.size());
  return {digest, bytes.size()};
}

std::string CanonicalCommittedStateDigest(const state::StateSnapshot& snapshot) {
  return CanonicalCommittedStateSha256(snapshot).first;
}

std::string BQ54CommittedIdentityJson(const std::string& phase, std::size_t position,
                                     const std::vector<float>& hidden,
                                     const state::StateSnapshot& snapshot) {
  const auto state_digest = CanonicalCommittedStateSha256(snapshot);
  return "{\"kind\":\"COMMITTED_STEP\",\"phase\":" + Quote(phase) +
      ",\"position\":" + std::to_string(position) + ",\"hidden_shape\":" +
      ShapeJson(phase == "P" ? std::vector<std::uint32_t>{1, 25, 1024}
                              : std::vector<std::uint32_t>{1, 1024}) +
      ",\"hidden_sha256\":" + Quote(HashBufferSha256(hidden.data(), hidden.size() * sizeof(float))) +
      ",\"state_sha256\":" + Quote(state_digest.first) +
      ",\"state_bytes\":" + std::to_string(state_digest.second) +
      ",\"state_position\":" + std::to_string(snapshot.committed_tokens) +
      ",\"state_layers\":" + std::to_string(snapshot.layers.size()) + "}";
}

void VerifyQ56FfnReplacementCertificate(
    const std::string& id, const std::string& expected_sha, int k, int n,
    const std::vector<int>& bounds,
    const std::array<std::shared_ptr<b4::MatMulContext>, 3>& children,
    const std::array<std::string, 3>& normal_shas,
    const std::vector<std::uint16_t>& source_kn) {
  if (expected_sha.size() != 64 || bounds.size() != 4 || bounds.front() != 0 || bounds.back() != n ||
      source_kn.size() != static_cast<std::size_t>(k) * static_cast<std::size_t>(n) ||
      HashBufferSha256(source_kn.data(), source_kn.size()*sizeof(std::uint16_t)) != expected_sha)
    throw std::invalid_argument("BQ56 replacement source certificate missing or malformed: " + id);
  std::vector<std::uint16_t> reconstructed(source_kn.size());
  for (std::size_t lane = 0; lane < 3; ++lane) {
    const auto& child = children[lane];
    const int width = bounds[lane+1] - bounds[lane];
    if (!child || width <= 0 || child->weight().spec.name != id + "_Q55_N" + std::to_string(lane) ||
        child->weight().spec.k != k || child->weight().spec.n != width ||
        child->core_mask() != static_cast<int>(1u << lane))
      throw std::invalid_argument("BQ56 replacement child certificate mismatch: " + id);
    std::vector<std::uint16_t> normal(static_cast<std::size_t>(k)*static_cast<std::size_t>(width));
    for (int row = 0; row < k; ++row) {
      std::copy(source_kn.begin() + static_cast<std::ptrdiff_t>(row*n + bounds[lane]),
                source_kn.begin() + static_cast<std::ptrdiff_t>(row*n + bounds[lane+1]),
                normal.begin() + static_cast<std::ptrdiff_t>(row*width));
      std::copy(normal.begin()+static_cast<std::ptrdiff_t>(row*width),
                normal.begin()+static_cast<std::ptrdiff_t>((row+1)*width),
                reconstructed.begin()+static_cast<std::ptrdiff_t>(row*n + bounds[lane]));
    }
    if (HashBufferSha256(normal.data(), normal.size()*sizeof(std::uint16_t)) != normal_shas[lane])
      throw std::invalid_argument("BQ56 replacement normal slice SHA mismatch: " + id);
  }
  if (HashBufferSha256(reconstructed.data(), reconstructed.size()*sizeof(std::uint16_t)) != expected_sha)
    throw std::invalid_argument("BQ56 replacement reconstructed source SHA mismatch: " + id);
}

std::string JsonStringField(const std::string& json, const std::string& key);
std::set<std::string> g_q56_audit_seen;

struct MatmulEngine {
  q4::BlockWeights weights;
  q4::CpuLinearExecutor cpu_small;
  q4::RknnMatmulLinearExecutor executor;
  q4::Qwen35Block block;
  bq5113::FfnGraphSession* ffn_prefill_graph = nullptr;  // non-owning; GraphRuntime outlives Engines
  bq5113::FfnGraphSession* ffn_graph8 = nullptr;
  bq5113::FfnGraphSession* ffn_graph16 = nullptr;
  std::size_t layer;
  std::string last_observations;
  std::string last_component_timing;
  std::string last_shape_switches;
  std::size_t close_context_count = 0;
  std::size_t close_success_count = 0;
  std::shared_ptr<H24SharedMatmulBank> shared_bank;
  bool close_context_owner = true;
  double last_weight_switch_ms = 0.0;
  bool projection_map_validated = false;
  std::uint64_t projection_map_generation = 0;
  std::array<std::shared_ptr<b4::MatMulContext>, 3> qkv_shards;
  std::array<std::vector<float>, 3> qkv_shard_outputs;
  std::vector<float> qkv_reference_output;
  std::map<std::string, std::array<std::shared_ptr<b4::MatMulContext>, 3>> ffn_n_shards;
  std::map<std::string, std::array<std::string, 3>> ffn_n_shard_sha;
  std::map<std::string, std::array<std::string, 3>> ffn_n_native_sha;
  std::map<std::string, std::array<std::shared_ptr<b4::MatMulContext>, 3>> ffn_k_shards;
  std::map<std::string, std::array<std::string, 3>> ffn_k_shard_sha;
  std::map<std::string, std::array<std::string, 3>> ffn_k_native_sha;
  std::map<std::string, std::array<std::size_t,2>> ffn_phase_calls;
  struct Bq58BoundFfn {
    q4::PreparedLinear* prepared;
    q4::LinearAlgorithm p, d;
    std::array<std::size_t,2>* phase_calls;
    std::size_t* projection_calls;
    std::size_t* sdk_calls;
  };
  std::vector<Bq58BoundFfn> bq58_bound_ffn;
  std::map<std::string, std::string> ffn_parent_weight_sha;
  std::map<std::string, std::vector<float>> ffn_reference_outputs;
  std::map<std::string, std::size_t> prepared_ffn_projection_calls;
  std::map<std::string, std::size_t> prepared_ffn_sdk_calls;
  std::array<std::string, 3> qkv_normal_shard_sha;
  std::array<std::string, 3> qkv_native_shard_sha;
  std::string qkv_source_weight_sha;
  std::size_t qkv_candidate_projection_calls = 0;
  std::size_t qkv_candidate_sdk_calls = 0;
  std::size_t prepared_qkv_projection_calls = 0;
  std::size_t prepared_qkv_sdk_calls = 0;
  std::size_t qkv_shadow_projection_calls = 0;
  std::size_t qkv_shadow_sdk_calls = 0;
  std::size_t qkv_active_position = 0;

#include "../models/qwen35_v04/bq510_engine_methods.inc"

  void InitializeQkvShards(const std::string& root, const FileMap& files) {
    const bool q55_full_migration = g_bq55_qkv_migration_mode == "E0" ||
                                    g_bq55_qkv_migration_mode == "E1";
    const bool in_scope = q55_full_migration ||
        (g_bq54_mode != "QKV_LOCAL" && g_bq54_qkv_phase != "NONE" &&
         (g_bq54_qkv_scope == "ALL18" || (g_bq54_qkv_scope == "L0" && layer == 0)));
    if (!in_scope || weights.kind != q4::LayerKind::kGdn || bq510::options.z==2) return;
    const adapter::ProjectionSpec& spec = adapter::projection_spec(
        "L" + std::to_string(layer) + "_GDN_QKV");
    const std::string relative = "weights_fp16_bkn/" + spec.id + ".B_KN.f16le.bin";
    VerifyPackageFile(root, relative, files);
    qkv_source_weight_sha = files.at(relative).sha;
    b4::LinearWeight full = adapter::load_weight(spec, root + "/" + relative, files.at(relative).sha);
    for (std::size_t shard = 0; shard < 3; ++shard) {
      std::vector<std::uint16_t> normal(1024u * 2048u);
      for (std::size_t k = 0; k < 1024u; ++k)
        std::copy(full.b_kn.begin() + static_cast<std::ptrdiff_t>(k * 6144u + shard * 2048u),
                  full.b_kn.begin() + static_cast<std::ptrdiff_t>(k * 6144u + (shard + 1u) * 2048u),
                  normal.begin() + static_cast<std::ptrdiff_t>(k * 2048u));
      qkv_normal_shard_sha[shard] = HashBufferSha256(
          normal.data(), normal.size() * sizeof(std::uint16_t));
      const int mask = static_cast<int>(1u << shard);
      const std::string owner = "BQ54_QKV_L" + std::to_string(layer) + "_SHARD" + std::to_string(shard);
      if (g_bq413_initfix_block_domain == 1)
        RecordInitResourceSample("before_qkv_shard_context", owner);
      qkv_shards[shard] = adapter::create_qkv_shard_backend(
          spec.id + "_NATIVE_SHARD" + std::to_string(shard), static_cast<int>(layer),
          1024, 2048, std::move(normal), owner, mask, 1, 25, true);
      qkv_shards[shard]->set_batched_guard(true);
      qkv_shards[shard]->set_component_timing(g_collect_profile);
      const b4::MatMulContext& context = *qkv_shards[shard];
      const rknn_matmul_tensor_attr& b_attr = context.io_attrs().front().B;
      Require(context.native_b_layout() && context.iommu_domain_id() == 1 &&
                  context.storage_m_capacity() == 25 &&
                  context.c_memory_mode() == b4::CMemoryMode::kSync && context.core_mask() == mask &&
                  b_attr.type == RKNN_TENSOR_FLOAT16 && b_attr.n_dims == 4 &&
                  b_attr.size == context.b_consumed_bytes(),
              "Q5-4 qkv shard failed its ready-time native/domain/capacity/C_SYNC/core-mask certificate");
      qkv_native_shard_sha[shard] = HashBufferSha256(
          context.weight().b_kn.data(), context.weight().b_kn.size() * sizeof(std::uint16_t));
      if (g_bq413_initfix_block_domain == 1) {
        g_bq54_qkv_owners.push_back(owner);
        for (const auto& region : context.user_memory_regions()) {
          if (region.name == "A") g_initfix_a_bytes += region.bytes;
          else if (region.name == "B") g_initfix_b_bytes += region.bytes;
          else if (region.name == "C") g_initfix_c_bytes += region.bytes;
        }
        ++g_init_context_count;
        RecordInitResourceSample("qkv_shard_context_created", owner);
      }
      qkv_shard_outputs[shard].resize(25u * 2048u);
    }
    qkv_reference_output.resize(25u * 6144u);
    if (g_bq55_qkv_migration_mode == "E1") {
      q4::PreparedLinearRouteSpec prefill;
      prefill.active_m = 25;
      prefill.algorithm = q4::LinearAlgorithm::kNSplit;
      prefill.contexts.assign(qkv_shards.begin(), qkv_shards.end());
      prefill.boundaries = {0, 2048, 4096, 6144};
      q4::PreparedLinearRouteSpec decode = prefill;
      decode.active_m = 1;
      executor.BindPreparedLinear("gdn.qkv", std::make_shared<q4::PreparedLinear>(
          spec.id, 1024, 6144, std::move(prefill), std::move(decode)));
    }
  }

  static std::string FfnLogicalName(const std::string& identity) {
    const std::size_t marker = identity.find("_FFN_");
    if (marker == std::string::npos) throw std::invalid_argument("not a Qwen FFN identity: " + identity);
    const std::string projection = identity.substr(marker + 5);
    if (projection == "GATE") return "ffn.gate";
    if (projection == "UP") return "ffn.up";
    if (projection == "DOWN") return "ffn.down";
    throw std::invalid_argument("unknown Qwen FFN projection identity: " + identity);
  }

  void InitializeFfnSplitChildren(const std::string& root, const FileMap& files) {
    if (g_bq55_ffn_routes.empty()) return;
    Require(g_bq55_qkv_migration_mode == "E1" && g_bq54_gdn_cpu == "HEADS4" &&
                g_bq54_head_mask == "LEGACY" && g_bq413_initfix_block_domain == 1 &&
                g_bq413_initfix_graph_first,
            "Q5-5 FFN prepared routes require accepted X, Graph-first and domain1");
    for (const auto& rule : g_bq55_ffn_routes) {
      const std::size_t marker = rule.first.find("_FFN_");
      const int rule_layer = std::stoi(rule.first.substr(1, marker - 1));
      if (static_cast<std::size_t>(rule_layer) != layer) continue;
      const adapter::ProjectionSpec& spec = adapter::projection_spec(rule.first);
      Require(static_cast<std::size_t>(spec.layer) == layer,
              "Q5-5 FFN policy identity points at a different active layer: " + rule.first);
      const std::string logical = FfnLogicalName(rule.first);
      if(bq510::options.gu_p && bq510::options.gu_d && (logical=="ffn.gate" || logical=="ffn.up"))continue;
      const auto parent_it = executor.contexts().find(logical);
      const bool replaced = Q56ReplaceFfnParent(spec.id);
      Require(replaced ? parent_it == executor.contexts().end() :
                  (parent_it != executor.contexts().end() && parent_it->second &&
                   parent_it->second->weight().spec.name == spec.id &&
                   parent_it->second->weight().spec.k == spec.k &&
                   parent_it->second->weight().spec.n == spec.n),
              "Q56 FFN parent ownership differs from selected route: " + rule.first);
      const bool split_k = rule.second.first == "SPLIT_K";
      const bool prefill_split = rule.second.first == "N_SPLIT";
      const bool decode_split = rule.second.second == "N_SPLIT";
      if (!prefill_split && !decode_split && !split_k) continue;

      const std::string relative = "weights_fp16_bkn/" + spec.id + ".B_KN.f16le.bin";
      VerifyPackageFile(root, relative, files);
      b4::LinearWeight full = adapter::load_weight(spec, root + "/" + relative,
                                                   files.at(relative).sha);
      Require((replaced || full.b_kn == parent_it->second->weight().b_kn) &&
                  full.spec.k == spec.k && full.spec.n == spec.n,
              "Q5-5 FFN source B does not match the live SINGLE context: " + spec.id);
      ffn_parent_weight_sha[spec.id] = files.at(relative).sha;
      const std::size_t k = static_cast<std::size_t>(spec.k);
      const std::size_t n = static_cast<std::size_t>(spec.n);
      const std::vector<int> boundaries = (rule.first.find("_FFN_DOWN") != std::string::npos)
          ? std::vector<int>{0, 352, 704, 1024}
          : std::vector<int>{0, 1184, 2368, 3584};
      Require(boundaries.back() == spec.n, "Q5-5 FFN N_SPLIT boundaries mismatch " + spec.id);
      auto& children = ffn_n_shards[spec.id];
      auto& child_shas = ffn_n_shard_sha[spec.id];
      for (std::size_t lane = 0; lane < children.size() && (prefill_split || decode_split); ++lane) {
        const std::size_t n0 = static_cast<std::size_t>(boundaries[lane]);
        const std::size_t child_n = static_cast<std::size_t>(boundaries[lane + 1] - boundaries[lane]);
        std::vector<std::uint16_t> child_b(k * child_n);
        for (std::size_t row = 0; row < k; ++row)
          std::copy(full.b_kn.begin() + static_cast<std::ptrdiff_t>(row * n + n0),
                    full.b_kn.begin() + static_cast<std::ptrdiff_t>(row * n + n0 + child_n),
                    child_b.begin() + static_cast<std::ptrdiff_t>(row * child_n));
        child_shas[lane] = HashBufferSha256(child_b.data(), child_b.size() * sizeof(std::uint16_t));
        const std::string owner = "BQ55_FFN_" + spec.id + "_NSPLIT_L" + std::to_string(lane);
        if (g_bq413_initfix_block_domain == 1) {
          RecordInitResourceSample("before_ffn_n_split_context", owner);
          Require(ReadMemAvailableKiB() >= 6u * 1024u * 1024u,
                  "BQ55_FFN_INIT_MEMORY_FLOOR_REACHED");
        }
        children[lane] = adapter::create_linear_child_backend(
            spec.id + "_Q55_N" + std::to_string(lane), spec.k, static_cast<int>(child_n),
            std::move(child_b), owner, static_cast<int>(1u << lane), 1, 25, true);
        children[lane]->set_component_timing(g_collect_profile);
        const b4::MatMulContext& context = *children[lane];
        const rknn_matmul_tensor_attr& b_attr = context.io_attrs().front().B;
        Require(context.native_b_layout() && context.iommu_domain_id() == 1 &&
                    context.storage_m_capacity() == 25 &&
                    context.c_memory_mode() == b4::CMemoryMode::kSync &&
                    context.core_mask() == static_cast<int>(1u << lane) &&
                    context.supported_m() == std::vector<int>({1, 8, 16, 22, 25}) &&
                    b_attr.type == RKNN_TENSOR_FLOAT16 &&
                    b_attr.size == context.b_consumed_bytes() &&
                    context.b_consumed_bytes() == k * child_n * sizeof(std::uint16_t),
                "Q5-5 FFN N_SPLIT child failed ready-time layout/domain/capacity/C_SYNC/core/weight certificate: " + owner);
        ffn_n_native_sha[spec.id][lane]=std::getenv("BQ57_NATIVE_CERTIFICATE") ? HashBufferSha256(context.weight().b_kn.data(),context.b_consumed_bytes()) : "";
        g_bq55_ffn_owners.push_back(owner);
        for (const auto& region : context.user_memory_regions()) {
          if (region.name == "A") g_initfix_a_bytes += region.bytes;
          else if (region.name == "B") g_initfix_b_bytes += region.bytes;
          else if (region.name == "C") g_initfix_c_bytes += region.bytes;
        }
        ++g_init_context_count;
        RecordInitResourceSample("ffn_n_split_context_created", owner);
        const char* fault = std::getenv("BQ56_INIT_FAULT");
        if (fault && std::string(fault) == "CHILD_AFTER_ABC" && spec.id == "L1_FFN_GATE" && lane == 0 && !g_q56_init_fault_fired) {
          g_q56_init_fault_fired = true;
          throw std::runtime_error("BQ56_INJECTED_CHILD_AFTER_ABC L1_FFN_GATE lane=0");
        }
      }

      if (replaced)
        VerifyQ56FfnReplacementCertificate(spec.id, files.at(relative).sha, spec.k, spec.n, boundaries, children, child_shas, full.b_kn);
      const std::vector<int> kb{0,1184,2368,3584};
      if (split_k) {
        Require(spec.k == 3584 && spec.n == 1024 && kb.back()==spec.k &&
                HashBufferSha256(full.b_kn.data(),full.b_kn.size()*sizeof(std::uint16_t))==files.at(relative).sha,
                "BQ57 K source identity or bounds invalid");
        auto& kc=ffn_k_shards[spec.id]; auto& kh=ffn_k_shard_sha[spec.id];
        for (std::size_t lane=0;lane<3;++lane) {
          const std::size_t start=static_cast<std::size_t>(kb[lane])*n;
          const std::size_t count=static_cast<std::size_t>(kb[lane+1]-kb[lane])*n;
          std::vector<std::uint16_t> slice(full.b_kn.begin()+start,full.b_kn.begin()+start+count);
          Require(std::equal(slice.begin(),slice.end(),full.b_kn.begin()+start),"BQ57 K B reconstruction failure");
          kh[lane]=HashBufferSha256(slice.data(),slice.size()*sizeof(std::uint16_t));
          const std::string owner="BQ57_FFN_"+spec.id+"_KSPLIT_L"+std::to_string(lane);
          RecordInitResourceSample("before_ffn_k_split_context",owner);
          Require(ReadMemAvailableKiB() >= bq510::init_memory_floor_kib,"BQ57 K initialization memory floor");
          kc[lane]=adapter::create_linear_child_backend(spec.id+"_Q57_K"+std::to_string(lane),
              kb[lane+1]-kb[lane],spec.n,std::move(slice),owner,static_cast<int>(1u<<lane),1,25,true);
          const auto& child=*kc[lane]; const auto& attr=child.io_attrs().front().B;
          Require(child.native_b_layout() && child.iommu_domain_id()==1 && child.storage_m_capacity()==25 &&
                  child.c_memory_mode()==b4::CMemoryMode::kSync && child.core_mask()==static_cast<int>(1u<<lane) &&
                  child.native_conversion_rc()==0 && attr.type==RKNN_TENSOR_FLOAT16 &&
                  attr.size==child.b_consumed_bytes() && child.b_consumed_bytes()==count*sizeof(std::uint16_t),
                  "BQ57 K native weight / owner certificate failed");
          Require(child.weight().spec.name==spec.id+"_Q57_K"+std::to_string(lane) &&
                  child.weight().spec.k==kb[lane+1]-kb[lane] && child.weight().spec.n==spec.n &&
                  !child.weight().spec.has_bias && child.supported_m()==std::vector<int>({1,8,16,22,25}),
                  "BQ57 K child identity/shape certificate failed");
          for(const auto& existing:children) if(existing)
            Require(existing.get()!=kc[lane].get() && existing->context_id()!=child.context_id(),"BQ57 K/N owner alias");
          for(std::size_t prior=0;prior<lane;++prior)
            Require(kc[prior].get()!=kc[lane].get() && kc[prior]->context_id()!=child.context_id(),"BQ57 K child owner alias");
          ffn_k_native_sha[spec.id][lane]=std::getenv("BQ57_NATIVE_CERTIFICATE") ? HashBufferSha256(child.weight().b_kn.data(),child.b_consumed_bytes()) : "";
          for(const auto& region:child.user_memory_regions()) {
            if(region.name=="A")g_initfix_a_bytes+=region.bytes;
            else if(region.name=="B")g_initfix_b_bytes+=region.bytes;
            else if(region.name=="C")g_initfix_c_bytes+=region.bytes;
          }
          g_bq55_ffn_owners.push_back(owner);++g_init_context_count;
          RecordInitResourceSample("ffn_k_split_context_created",owner);
          if (const char* fault=std::getenv("BQ57_K_INIT_FAULT"))
            if(std::string(fault)=="CHILD_AFTER_ABC" && spec.id=="L1_FFN_DOWN" && lane==1 && !g_q56_init_fault_fired) {
              g_q56_init_fault_fired=true;throw std::runtime_error("BQ57_INJECTED_K_CHILD_AFTER_ABC L1_FFN_DOWN lane=1");
            }
        }
      }
      const auto route_spec = [&](int active_m, const std::string& algorithm) {
        q4::PreparedLinearRouteSpec prepared; prepared.active_m=active_m;
        if (algorithm == "SPLIT_K") {
          Require(split_k && ffn_k_shards.count(spec.id),"BQ57 K route lacks distinct owners");
          prepared.algorithm=q4::LinearAlgorithm::kSplitK;
          const auto& kc=ffn_k_shards.at(spec.id);prepared.contexts.assign(kc.begin(),kc.end());prepared.boundaries=kb;
        } else if (algorithm == "N_SPLIT") {
          prepared.algorithm=q4::LinearAlgorithm::kNSplit;prepared.contexts.assign(children.begin(),children.end());prepared.boundaries=boundaries;
        } else {
          Require(algorithm=="SINGLE" && !replaced && parent_it!=executor.contexts().end(),"BQ57 SINGLE route requires parent owner");
          prepared.algorithm=q4::LinearAlgorithm::kSingle;prepared.contexts={parent_it->second};prepared.boundaries={0,spec.n};
        }
        return prepared;
      };
      q4::PreparedLinearRouteSpec prefill = route_spec(25, rule.second.first);
      q4::PreparedLinearRouteSpec decode = route_spec(1, rule.second.second);
      ffn_reference_outputs[spec.id].resize(25u * n);
      executor.BindPreparedLinear(logical, std::make_shared<q4::PreparedLinear>(
          spec.id, spec.k, spec.n, std::move(prefill), std::move(decode)));
      const char* fault = std::getenv("BQ56_INIT_FAULT");
      if (fault && std::string(fault) == "GROUP_AFTER_BIND" && spec.id == "L1_FFN_GATE" && !g_q56_init_fault_fired) {
        g_q56_init_fault_fired = true;
        throw std::runtime_error("BQ56_INJECTED_GROUP_AFTER_BIND L1_FFN_GATE");
      }
    }
  }

  void BindSingleLinearWrappers() {
    if (g_bq55_qkv_migration_mode != "E0" && g_bq55_qkv_migration_mode != "E1") return;
    for (const auto& item : executor.contexts()) {
      if (item.first == "gdn.qkv") continue;
      if (executor.prepared_linears().find(item.first) != executor.prepared_linears().end()) continue;
      Require(item.second != nullptr, "Q5-5 SINGLE wrapper has a null existing context: " + item.first);
      const b4::LinearWeight& weight = item.second->weight();
      q4::PreparedLinearRouteSpec prefill;
      prefill.active_m = 25;
      prefill.algorithm = q4::LinearAlgorithm::kSingle;
      prefill.contexts = {item.second};
      prefill.boundaries = {0, weight.spec.n};
      q4::PreparedLinearRouteSpec decode = prefill;
      decode.active_m = 1;
      executor.BindPreparedLinear(item.first, std::make_shared<q4::PreparedLinear>(
          weight.spec.name, weight.spec.k, weight.spec.n, std::move(prefill), std::move(decode)));
    }
  }

  bool QkvPhaseEnabled(std::size_t m, std::size_t position) const {
    if (!qkv_shards[0] || !qkv_shards[1] || !qkv_shards[2]) return false;
    const bool prefill = m == 25 && position == 0;
    const bool decode = m == 1 && position >= 25 && position < 40;
    if (g_bq55_qkv_migration_mode == "E0") return prefill || decode;
    if (g_bq55_qkv_migration_mode == "E1") return false;
    return (prefill && (g_bq54_qkv_phase == "P_ONLY" || g_bq54_qkv_phase == "PD")) ||
           (decode && (g_bq54_qkv_phase == "D_ONLY" || g_bq54_qkv_phase == "PD"));
  }

  static void DispatchQkv(void* opaque, const float* input, std::size_t m, float* output) {
    static_cast<MatmulEngine*>(opaque)->RunQkv(input, m, output);
  }

  void RunQkv(const float* input, std::size_t m, float* output) {
    Require(input != nullptr && output != nullptr && (m == 1 || m == 25) &&
                qkv_shards[0] && qkv_shards[1] && qkv_shards[2],
            "Q5-4 qkv candidate call has an invalid input or owner set");
    const bool audit = g_bq54_mode == "AUDIT";
    auto original_it = executor.contexts().find("gdn.qkv");
    Require(original_it != executor.contexts().end() && original_it->second,
            "Q5-4 qkv reference context is missing");
    b4::MatMulContext* original = original_it->second.get();
    Clock::time_point original_start{};
    if (audit) original_start = Clock::now();
    if (audit) {
      original->set_m(static_cast<int>(m));
      original->linear(input, qkv_reference_output.data(), m * 6144u, true);
      ++qkv_shadow_projection_calls;
      ++qkv_shadow_sdk_calls;
    }
    const double original_us = audit ?
        std::chrono::duration<double, std::micro>(Clock::now() - original_start).count() : 0.0;
    const auto& contexts = qkv_shards;
    for (auto& context : contexts) context->set_m(static_cast<int>(m));
    std::array<b4::MatMulContext*, 3> context_ptrs{{qkv_shards[0].get(), qkv_shards[1].get(), qkv_shards[2].get()}};
    std::array<std::vector<float>*, 3> output_ptrs{{&qkv_shard_outputs[0], &qkv_shard_outputs[1], &qkv_shard_outputs[2]}};
    QkvShardJob job{&context_ptrs, &output_ptrs, input, m};
    Require(g_bq54_workers != nullptr, "Q5-4 qkv candidate has no prepared fixed worker pool");
    const auto shards_start = audit ? Clock::now() : Clock::time_point{};
    g_bq54_workers->RunThree(&job, &RunQkvShardLane, true);
    const double shards_us = audit ?
        std::chrono::duration<double, std::micro>(Clock::now() - shards_start).count() : 0.0;
    for (std::size_t row = 0; row < m; ++row)
      for (std::size_t shard = 0; shard < 3; ++shard)
        std::copy(qkv_shard_outputs[shard].begin() + static_cast<std::ptrdiff_t>(row * 2048u),
                  qkv_shard_outputs[shard].begin() + static_cast<std::ptrdiff_t>((row + 1u) * 2048u),
                  output + row * 6144u + shard * 2048u);
    ++qkv_candidate_projection_calls;
    qkv_candidate_sdk_calls += 3;
    if (!audit) return;

    QkvAuditRow row;
    row.layer = layer;
    row.position = qkv_active_position;
    row.m = m;
    row.original_wall_us = original_us;
    row.shards_wall_us = shards_us;
    row.active_a16_equal = true;
    row.pre_bias_c_equal = true;
    row.full_output_equal = std::memcmp(output, qkv_reference_output.data(),
                                         m * 6144u * sizeof(float)) == 0;
    row.outputs_finite = std::all_of(output, output + m * 6144u,
        [](float value) { return std::isfinite(value); }) &&
        std::all_of(qkv_reference_output.begin(),
            qkv_reference_output.begin() + static_cast<std::ptrdiff_t>(m * 6144u),
            [](float value) { return std::isfinite(value); });
    std::vector<std::uint16_t> expected_a16(m * 1024u);
    for (std::size_t i = 0; i < expected_a16.size(); ++i)
      expected_a16[i] = b3::float_to_half(input[i]);
    auto compare_a = [&](const std::vector<std::uint16_t>& actual) {
      if (actual.size() * sizeof(std::uint16_t) < expected_a16.size() * sizeof(std::uint16_t)) return false;
      const auto* bytes_a = reinterpret_cast<const std::uint8_t*>(actual.data());
      const auto* bytes_b = reinterpret_cast<const std::uint8_t*>(expected_a16.data());
      const std::size_t active_bytes = expected_a16.size() * sizeof(std::uint16_t);
      if (std::memcmp(bytes_a, bytes_b, active_bytes) == 0) return true;
      for (std::size_t i = 0; i < active_bytes; ++i)
        if (bytes_a[i] != bytes_b[i]) { row.first_a16_difference = i; break; }
      return false;
    };
    if (!compare_a(original->last_a())) row.active_a16_equal = false;
    for (std::size_t shard = 0; shard < 3; ++shard)
      if (!compare_a(qkv_shards[shard]->last_a())) row.active_a16_equal = false;
    const std::vector<float>& base_c = original->last_pre_bias();
    for (std::size_t shard = 0; shard < 3; ++shard) {
      const std::vector<float>& shard_c = qkv_shards[shard]->last_pre_bias();
      for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t n = 0; n < 2048u; ++n) {
          const float reference = base_c[r * 6144u + shard * 2048u + n];
          const float actual = shard_c[r * 2048u + n];
          if (std::memcmp(&reference, &actual, sizeof(float)) != 0) {
            if (row.first_c_difference == static_cast<std::size_t>(-1))
              row.first_c_difference = r * 6144u + shard * 2048u + n;
            row.pre_bias_c_equal = false;
          }
        }
      }
    }
    row.guards_ok = true;
    for (std::size_t shard = 0; shard < 3; ++shard) {
      row.guards_ok = row.guards_ok && qkv_shards[shard]->guards_ok(true);
      Require(qkv_shards[shard]->guards_ok(true), "Q5-4 qkv shard guard failed after candidate call");
    }
    g_bq54_qkv_audit_rows.push_back(row);
  }

  static void AuditPreparedLinearCall(void* opaque, const std::string& name,
                                      const float* input, std::size_t m,
                                      const float* output,
                                      const q4::PreparedLinear& prepared) {
    MatmulEngine* self = static_cast<MatmulEngine*>(opaque);
    const auto derived=self->q510_owners.find(name);
    if(derived!=self->q510_owners.end()) {
      const auto& owner=*derived->second;
      Require(prepared.last_guards_ok(),"Q510 derived output guard failure");
      std::vector<std::uint16_t> expected(m*prepared.k());
      for(std::size_t i=0;i<expected.size();++i)expected[i]=b3::float_to_half(input[i]);
      if(prepared.last_algorithm()==q4::LinearAlgorithm::kNSplit) {
        for(const auto& child:owner.children)Require(child && child->guards_ok(true) && child->last_a().size()>=expected.size() &&
            std::memcmp(child->last_a().data(),expected.data(),expected.size()*2)==0,"Q510 derived consumed A16 mismatch");
      }
      Require(std::all_of(output,output+m*prepared.n(),[](float x){return std::isfinite(x);}),"Q510 derived nonfinite C");
      return;
    }
    if(!bq510::capture_case.empty() && (self->layer==0 || self->layer==20) &&
        (name=="gdn.qkv" || name=="ffn.gate" || name=="ffn.up" || name=="gdn.out" || name=="gdn.z")) {
      const std::string group=name.find("ffn.")==0?"F":(name=="gdn.out"?"O":"Z");
      const auto prefix=bq510::Cell(group,self->layer,self->qkv_active_position,m);
      if(!prefix.empty()) {
        std::vector<std::uint16_t> expected(m*prepared.k());
        for(std::size_t i=0;i<expected.size();++i)expected[i]=b3::float_to_half(input[i]);
        const auto check=[&](const std::shared_ptr<b4::MatMulContext>& c){Require(c && c->guards_ok(true) && c->last_a().size()>=expected.size() &&
          std::memcmp(c->last_a().data(),expected.data(),expected.size()*2)==0,"Q510 captured consumed A16 mismatch");};
        if(name=="gdn.qkv")for(const auto& c:self->qkv_shards)check(c);
        else if(name=="ffn.gate" || name=="ffn.up")for(const auto& c:self->ffn_n_shards.at(prepared.identity()))check(c);
        else check(self->executor.contexts().at(name));
        bq510::Save(prefix,"A16",expected.data(),expected.size());
      }
    }
    const char* pack_root = std::getenv("BQ58_PACK_CAPTURE_ROOT");
    const bool targeted = (self->layer==0 && name=="gdn.qkv") ||
        (self->layer==1 && (name=="ffn.gate" || name=="ffn.up" || name=="ffn.down"));
    const bool target_position = (m==25 && self->qkv_active_position==0) ||
        (m==1 && (self->qkv_active_position==25 || self->qkv_active_position==39));
    if (pack_root && targeted && target_position && g_bq54_request_phase=="QUALITY" &&
        (g_bq54_request_prompt_case=="H04" || g_bq54_request_prompt_case=="Q48")) {
      Require(bq58::pack_verify_consumed && input && output && prepared.last_guards_ok() &&
              prepared.last_algorithm()==q4::LinearAlgorithm::kNSplit, "BQ58 pack capture qualification mode invalid");
      const std::string identity=prepared.identity();const auto& spec=adapter::projection_spec(identity);
      const std::size_t k=static_cast<std::size_t>(spec.k), n=static_cast<std::size_t>(spec.n);
      const std::string phase=m==25?"P25":"D"+std::to_string(self->qkv_active_position);
      const std::string key=identity+"_"+g_bq54_request_prompt_case+"_"+phase;
      const auto& children=name=="gdn.qkv" ? self->qkv_shards : self->ffn_n_shards.at(identity);
      std::vector<std::uint16_t> a16(m*k);
      for(std::size_t i=0;i<a16.size();++i) { a16[i]=b3::float_to_half(input[i]);Require(b3::is_finite_half(a16[i]),"BQ58 fixture FP16 overflow"); }
      for(const auto& child:children) Require(child && child->guards_ok(true) && child->last_a().size()>=a16.size() &&
          std::memcmp(child->last_a().data(),a16.data(),a16.size()*sizeof(std::uint16_t))==0,
          "BQ58 fixture actual consumed A differs from scalar reference: "+key);
      std::string weight_sha;
      if (name=="gdn.qkv") {
        const auto context=self->executor.contexts().at("gdn.qkv");
        const auto& b=context->weight().b_kn;weight_sha=HashBufferSha256(b.data(),b.size()*sizeof(std::uint16_t));
      } else weight_sha=self->ffn_parent_weight_sha.at(identity);
      const std::vector<int> bounds=name=="gdn.qkv" ? std::vector<int>{0,2048,4096,6144} :
          identity.find("_FFN_DOWN")!=std::string::npos ? std::vector<int>{0,352,704,1024} : std::vector<int>{0,1184,2368,3584};
      std::vector<float> raw_c(m*n);
      for (std::size_t lane=0;lane<3;++lane) {
        const std::size_t width=static_cast<std::size_t>(bounds[lane+1]-bounds[lane]);
        const auto& child_c=children[lane]->last_pre_bias();Require(child_c.size()>=m*width,"BQ58 child raw C missing");
        for(std::size_t row=0;row<m;++row)
          std::copy(child_c.begin()+row*width,child_c.begin()+(row+1)*width,raw_c.begin()+row*n+bounds[lane]);
      }
      MakeDir(pack_root);const std::string base=std::string(pack_root)+"/"+key;
      WriteOwnedBytes(base+".prebias.bin",raw_c.data(),raw_c.size()*sizeof(float));
      WriteOwnedBytes(base+".A32.bin",input,m*k*sizeof(float));
      WriteOwnedBytes(base+".A16.bin",a16.data(),a16.size()*sizeof(std::uint16_t));
      WriteOwnedBytes(base+".C.bin",output,m*n*sizeof(float));
      WriteText(base+".json","{\"key\":"+Quote(key)+",\"B_sha256\":"+Quote(weight_sha)+
          ",\"A32_sha256\":"+Quote(adapter::sha256_file(base+".A32.bin"))+
          ",\"A16_sha256\":"+Quote(adapter::sha256_file(base+".A16.bin"))+
          ",\"prebias_sha256\":"+Quote(adapter::sha256_file(base+".prebias.bin"))+
          ",\"C_sha256\":"+Quote(adapter::sha256_file(base+".C.bin"))+"}\n");
    }
    if (name == "gdn.qkv") {
      self->AuditPreparedQkv(input, m, output, prepared);
      return;
    }
    if ((name == "ffn.gate" || name == "ffn.up" || name == "ffn.down") &&
        prepared.last_algorithm() == q4::LinearAlgorithm::kNSplit)
      self->AuditPreparedFfn(name, input, m, output, prepared);
  }

  void AuditPreparedFfn(const std::string& logical, const float* input, std::size_t m,
                        const float* output, const q4::PreparedLinear& prepared) {
    const std::string identity = prepared.identity();
    if (const char* capture_root=std::getenv("BQ57_LOCAL_CAPTURE_ROOT")) {
      if (logical=="ffn.down" && m==25 && qkv_active_position==0 && g_bq54_request_phase=="MEASURE") {
        const char* alt=std::getenv("BQ57_CAPTURE_ALTERNATE_CASE");
        const std::string prompt=g_bq54_request_prompt_case=="A"?"H04":(alt?alt:"");
        Require(prompt=="H04" || prompt=="Q48" || prompt=="N56_ZH" || prompt=="N56_EN", "BQ57 capture prompt invalid");
        const std::string key=identity+"_"+prompt+"_P25";
        const auto& children=ffn_n_shards.at(identity);
        Require(prepared.last_algorithm()==q4::LinearAlgorithm::kNSplit && prepared.last_guards_ok(),"BQ57 capture route invalid");
        std::vector<std::uint16_t> packed(m*3584);
        for(std::size_t i=0;i<packed.size();++i)packed[i]=b3::float_to_half(input[i]);
        for(const auto& child:children) Require(child && child->guards_ok(true) && child->last_a().size()>=packed.size() &&
          std::memcmp(child->last_a().data(),packed.data(),packed.size()*sizeof(std::uint16_t))==0,"BQ57 capture actual A16 mismatch");
        const std::string prefix=std::string(capture_root)+"/"+key;
        WriteOwnedBytes(prefix+".A32.bin",input,m*3584*sizeof(float));
        WriteOwnedBytes(prefix+".A16.bin",packed.data(),packed.size()*sizeof(std::uint16_t));
        WriteOwnedBytes(prefix+".C.bin",output,m*1024*sizeof(float));
        WriteText(prefix+".json","{\"key\":"+Quote(key)+",\"weight_sha256\":"+Quote(ffn_parent_weight_sha.at(identity))+
          ",\"A32_sha256\":"+Quote(adapter::sha256_file(prefix+".A32.bin"))+
          ",\"A16_sha256\":"+Quote(adapter::sha256_file(prefix+".A16.bin"))+
          ",\"C_sha256\":"+Quote(adapter::sha256_file(prefix+".C.bin"))+"}\n");
      }
      return;
    }
    if (std::getenv("BQ57_REPEAT_CAPTURE")) return;
    if (Q56ReplaceFfnParent(identity)) {
      const char* ref_root = std::getenv("BQ56_FFN_REFERENCE_ROOT");
      Require(ref_root && *ref_root && input && output && (m == 25 || m == 1),
              "Q56 independent FFN reference is required for replacement AUDIT");
      const adapter::ProjectionSpec& spec = adapter::projection_spec(identity);
      const std::string prompt = g_bq54_request_prompt_case == "A" ? "H04" : "Q48";
      Require(g_bq54_request_prompt_case == "A" || g_bq54_request_prompt_case == "B",
              "Q56 AUDIT prompt identity missing");
      const std::string phase = m == 25 ? "P25" : "D" + std::to_string(qkv_active_position);
      Require((m == 25 && qkv_active_position == 0) ||
                  (m == 1 && qkv_active_position >= 25 && qkv_active_position <= 39),
              "Q56 AUDIT unsupported M/position");
      const std::string key = identity + "_" + prompt + "_" + phase;
      const std::string occurrence = std::to_string(g_bq54_request_index) + ":" + key;
      Require(g_q56_audit_seen.insert(occurrence).second, "Q56 duplicate FFN invocation " + occurrence);
      const std::string prefix = std::string(ref_root) + "/" + key;
      const std::string manifest = ReadTextFile(prefix + ".fixture.json");
      const std::string ids_sha = prompt == "H04" ?
          "379462095a35132a1b9e90e867368e04bd614a85ce43279431989313e57abba3" :
          "100fc5c524f5056671becfdca7ebd53b10b0af74584c42cd5b426ead05d0182f";
      Require(JsonStringField(manifest, "key") == key && JsonStringField(manifest, "projection_id") == identity &&
                  JsonStringField(manifest, "input_ids_sha256") == ids_sha &&
                  JsonStringField(manifest, "B_KN_sha256") == ffn_parent_weight_sha.at(identity),
              "Q56 reference key/input/weight identity mismatch " + key);
      const std::string a16_path = prefix + ".A16.f16le.bin";
      const std::string pre_path = prefix + ".prebias.f32le.bin";
      const std::string c_path = prefix + ".C.f32le.bin";
      Require(adapter::sha256_file(a16_path) == JsonStringField(manifest, "A16_sha256") &&
                  adapter::sha256_file(pre_path) == JsonStringField(manifest, "prebias_sha256") &&
                  adapter::sha256_file(c_path) == JsonStringField(manifest, "C_sha256"),
              "Q56 reference byte SHA mismatch " + key);
      const auto a16 = ReadBytes(a16_path), refpre = ReadBytes(pre_path), refc = ReadBytes(c_path);
      const std::size_t k = static_cast<std::size_t>(spec.k), n = static_cast<std::size_t>(spec.n);
      Require(a16.size() == m*k*sizeof(std::uint16_t) && refpre.size() == m*n*sizeof(float) &&
                  refc.size() == m*n*sizeof(float), "Q56 reference sizes mismatch " + key);
      std::vector<std::uint16_t> packed(m*k);
      for (std::size_t i=0; i<packed.size(); ++i) packed[i]=b3::float_to_half(input[i]);
      Require(std::memcmp(packed.data(), a16.data(), a16.size()) == 0 &&
                  std::memcmp(output, refc.data(), refc.size()) == 0 &&
                  std::all_of(output, output+m*n, [](float x){return std::isfinite(x);}) &&
                  prepared.last_guards_ok() && prepared.last_child_run_rcs().size() == 3 &&
                  std::all_of(prepared.last_child_run_rcs().begin(), prepared.last_child_run_rcs().end(),
                              [](int rc){return rc == RKNN_SUCC;}),
              "Q56 reference A16/final C/guard mismatch " + key);
      const auto& children = ffn_n_shards.at(identity);
      const std::vector<int> bounds = identity.find("_FFN_DOWN") != std::string::npos ?
          std::vector<int>{0,352,704,1024} : std::vector<int>{0,1184,2368,3584};
      for (std::size_t lane=0; lane<3; ++lane) {
        const auto& child = children[lane]; const std::size_t width = bounds[lane+1]-bounds[lane];
        Require(child && child->guards_ok(true) && child->last_a().size()*sizeof(std::uint16_t) >= a16.size() &&
                    std::memcmp(child->last_a().data(), a16.data(), a16.size()) == 0 &&
                    child->last_pre_bias().size() >= m*width, "Q56 child A16/guard missing " + key);
        for (std::size_t r=0; r<m; ++r)
          Require(std::memcmp(child->last_pre_bias().data()+r*width,
                      refpre.data()+(r*n+static_cast<std::size_t>(bounds[lane]))*sizeof(float), width*sizeof(float)) == 0,
                  "Q56 child prebias mismatch " + key);
      }
      AppendOwnedText(g_bq54_event_output_root + "/BQ56_FFN_AUDIT_ROWS.jsonl",
          "{\"request_index\":" + std::to_string(g_bq54_request_index) +
          ",\"prompt\":" + Quote(prompt) + ",\"key\":" + Quote(key) +
          ",\"A16_exact\":true,\"prebias_exact\":true,\"C_exact\":true,\"guards\":true}\n");
      return;
    }
    const auto children_it = ffn_n_shards.find(identity);
    const auto reference_it = ffn_reference_outputs.find(identity);
    const auto parent_it = executor.contexts().find(logical);
    Require(input != nullptr && output != nullptr && (m == 1 || m == 25) &&
                children_it != ffn_n_shards.end() && reference_it != ffn_reference_outputs.end() &&
                parent_it != executor.contexts().end() && parent_it->second &&
                prepared.last_child_run_rcs().size() == 3,
            "Q5-5 prepared FFN AUDIT lacks a complete layer-specific route/reference: " + identity);
    const adapter::ProjectionSpec& spec = adapter::projection_spec(identity);
    Require(static_cast<std::size_t>(spec.layer) == layer &&
                parent_it->second->weight().spec.k == spec.k &&
                parent_it->second->weight().spec.n == spec.n &&
                prepared.k() == spec.k && prepared.n() == spec.n,
            "Q5-5 prepared FFN AUDIT identity/shape differs from the active layer: " + identity);
    b4::MatMulContext* original = parent_it->second.get();
    FfnAuditRow row;
    row.layer = layer;
    row.position = qkv_active_position;
    row.m = m;
    row.projection = identity;
    const auto original_start = Clock::now();
    original->set_m(static_cast<int>(m));
    original->linear(input, reference_it->second.data(), m * static_cast<std::size_t>(spec.n), true);
    row.original_wall_us = std::chrono::duration<double, std::micro>(
        Clock::now() - original_start).count();
    row.candidate_wall_us = prepared.last_timing().e2e_us;
    const std::size_t active_output_count = m * static_cast<std::size_t>(spec.n);
    row.full_output_equal = std::memcmp(output, reference_it->second.data(),
                                         active_output_count * sizeof(float)) == 0;
    const auto finite_range = [](const float* values, std::size_t count) {
      return std::all_of(values, values + count,
                         [](float value) { return std::isfinite(value); });
    };
    row.outputs_finite = finite_range(output, active_output_count) &&
        finite_range(reference_it->second.data(), active_output_count);
    const std::size_t k = static_cast<std::size_t>(spec.k);
    const std::size_t n = static_cast<std::size_t>(spec.n);
    std::vector<std::uint16_t> expected_a16(m * k);
    for (std::size_t i = 0; i < expected_a16.size(); ++i)
      expected_a16[i] = b3::float_to_half(input[i]);
    const std::size_t active_a_bytes = expected_a16.size() * sizeof(std::uint16_t);
    const auto compare_a = [&](const std::vector<std::uint16_t>& actual) {
      if (actual.size() * sizeof(std::uint16_t) < active_a_bytes) return false;
      if (std::memcmp(actual.data(), expected_a16.data(), active_a_bytes) == 0) return true;
      const auto* actual_bytes = reinterpret_cast<const std::uint8_t*>(actual.data());
      const auto* expected_bytes = reinterpret_cast<const std::uint8_t*>(expected_a16.data());
      for (std::size_t i = 0; i < active_a_bytes; ++i) {
        if (actual_bytes[i] != expected_bytes[i]) {
          row.first_a16_difference = i;
          break;
        }
      }
      return false;
    };
    row.active_a16_equal = compare_a(original->last_a());
    for (const auto& child : children_it->second) {
      Require(child != nullptr, "Q5-5 FFN AUDIT lost a child owner: " + identity);
      row.active_a16_equal = compare_a(child->last_a()) && row.active_a16_equal;
    }
    const std::vector<float>& reference_c = original->last_pre_bias();
    row.pre_bias_c_equal = reference_c.size() >= active_output_count;
    const std::vector<int> boundaries = (identity.find("_FFN_DOWN") != std::string::npos)
        ? std::vector<int>{0, 352, 704, 1024}
        : std::vector<int>{0, 1184, 2368, 3584};
    for (std::size_t lane = 0; lane < children_it->second.size(); ++lane) {
      const std::vector<float>& child_c = children_it->second[lane]->last_pre_bias();
      const std::size_t child_n = static_cast<std::size_t>(boundaries[lane + 1] - boundaries[lane]);
      if (child_c.size() < m * child_n || reference_c.size() < active_output_count) {
        row.pre_bias_c_equal = false;
        continue;
      }
      for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t column = 0; column < child_n; ++column) {
          const std::size_t reference_index = r * n + static_cast<std::size_t>(boundaries[lane]) + column;
          const std::size_t child_index = r * child_n + column;
          if (std::memcmp(&reference_c[reference_index], &child_c[child_index], sizeof(float)) != 0) {
            if (row.first_c_difference == static_cast<std::size_t>(-1))
              row.first_c_difference = reference_index;
            row.pre_bias_c_equal = false;
          }
        }
      }
    }
    row.guards_ok = prepared.last_guards_ok() && original->guards_ok(true) &&
        std::all_of(prepared.last_child_run_rcs().begin(), prepared.last_child_run_rcs().end(),
                    [](int rc) { return rc == RKNN_SUCC; });
    for (const auto& child : children_it->second)
      row.guards_ok = row.guards_ok && child && child->guards_ok(true);
    Require(row.active_a16_equal && row.pre_bias_c_equal && row.full_output_equal &&
                row.outputs_finite && row.guards_ok,
            "Q5-5 prepared FFN AUDIT failed exact A16/full-C/guard comparison: " + identity +
                " layer=" + std::to_string(layer) + " position=" + std::to_string(qkv_active_position));
    g_bq55_ffn_audit_rows.push_back(std::move(row));
  }

  void AuditPreparedQkv(const float* input, std::size_t m, const float* output,
                        const q4::PreparedLinear& prepared) {
    Require(input != nullptr && output != nullptr && (m == 1 || m == 25) &&
                qkv_shards[0] && qkv_shards[1] && qkv_shards[2] &&
                prepared.identity() == adapter::projection_spec(
                    "L" + std::to_string(layer) + "_GDN_QKV").id,
            "Q5-5 prepared qkv AUDIT has an incomplete layer-specific owner set");
    const auto original_it = executor.contexts().find("gdn.qkv");
    Require(original_it != executor.contexts().end() && original_it->second &&
                original_it->second->weight().spec.k == 1024 &&
                original_it->second->weight().spec.n == 6144,
            "Q5-5 prepared qkv AUDIT is missing its full SINGLE reference context");
    b4::MatMulContext* original = original_it->second.get();
    QkvAuditRow row;
    row.layer = layer;
    row.position = qkv_active_position;
    row.m = m;
    const auto original_start = Clock::now();
    original->set_m(static_cast<int>(m));
    original->linear(input, qkv_reference_output.data(), m * 6144u, true);
    row.original_wall_us = std::chrono::duration<double, std::micro>(
        Clock::now() - original_start).count();
    row.shards_wall_us = prepared.last_timing().e2e_us;
    ++qkv_shadow_projection_calls;
    ++qkv_shadow_sdk_calls;

    const std::size_t active_output_count = m * 6144u;
    row.full_output_equal = std::memcmp(output, qkv_reference_output.data(),
                                         active_output_count * sizeof(float)) == 0;
    row.outputs_finite = std::all_of(output, output + active_output_count,
        [](float value) { return std::isfinite(value); }) &&
        std::all_of(qkv_reference_output.begin(),
            qkv_reference_output.begin() + static_cast<std::ptrdiff_t>(active_output_count),
            [](float value) { return std::isfinite(value); });

    std::vector<std::uint16_t> expected_a16(m * 1024u);
    for (std::size_t i = 0; i < expected_a16.size(); ++i)
      expected_a16[i] = b3::float_to_half(input[i]);
    const std::size_t active_a_bytes = expected_a16.size() * sizeof(std::uint16_t);
    const auto compare_a = [&](const std::vector<std::uint16_t>& actual) {
      if (actual.size() * sizeof(std::uint16_t) < active_a_bytes) return false;
      if (std::memcmp(actual.data(), expected_a16.data(), active_a_bytes) == 0) return true;
      const auto* actual_bytes = reinterpret_cast<const std::uint8_t*>(actual.data());
      const auto* expected_bytes = reinterpret_cast<const std::uint8_t*>(expected_a16.data());
      for (std::size_t i = 0; i < active_a_bytes; ++i) {
        if (actual_bytes[i] != expected_bytes[i]) {
          row.first_a16_difference = i;
          break;
        }
      }
      return false;
    };
    row.active_a16_equal = compare_a(original->last_a());
    for (std::size_t lane = 0; lane < 3; ++lane)
      row.active_a16_equal = compare_a(qkv_shards[lane]->last_a()) && row.active_a16_equal;

    row.pre_bias_c_equal = original->last_pre_bias().size() >= active_output_count;
    if (row.pre_bias_c_equal) {
      for (std::size_t lane = 0; lane < 3; ++lane) {
        const std::vector<float>& child_c = qkv_shards[lane]->last_pre_bias();
        if (child_c.size() < m * 2048u) {
          row.pre_bias_c_equal = false;
          continue;
        }
        for (std::size_t r = 0; r < m; ++r) {
          for (std::size_t n = 0; n < 2048u; ++n) {
            const std::size_t reference_index = r * 6144u + lane * 2048u + n;
            const std::size_t child_index = r * 2048u + n;
            if (std::memcmp(&original->last_pre_bias()[reference_index],
                            &child_c[child_index], sizeof(float)) != 0) {
              if (row.first_c_difference == static_cast<std::size_t>(-1))
                row.first_c_difference = reference_index;
              row.pre_bias_c_equal = false;
            }
          }
        }
      }
    }
    const std::vector<int>& child_rcs = prepared.last_child_run_rcs();
    row.guards_ok = prepared.last_guards_ok() && child_rcs.size() == 3 &&
        std::all_of(child_rcs.begin(), child_rcs.end(), [](int rc) { return rc == RKNN_SUCC; });
    for (const auto& context : qkv_shards)
      row.guards_ok = row.guards_ok && context->guards_ok(true);
    Require(row.active_a16_equal && row.pre_bias_c_equal && row.full_output_equal &&
                row.outputs_finite && row.guards_ok,
            "Q5-5 prepared qkv AUDIT failed exact A16/full-C/guard comparison at layer " +
                std::to_string(layer) + " position " + std::to_string(qkv_active_position));
    g_bq54_qkv_audit_rows.push_back(row);
  }

  // C0 retains the redundant pre-pack FP32 finite scan. C1/C2 use the
  // existing FP16-pack finite check as the single input pass; every policy
  // keeps the post-copy FP32 C finite check and full MatMul guard.
  MatmulEngine(const std::string& root, const FileMap& files, std::size_t layer_index, const std::string& owner)
      : weights(q4::BlockWeights::LoadMatmulGlue(root + "/weights_f32", layer_index,
                 IsFaLayer(layer_index) ? q4::LayerKind::kFullAttention : q4::LayerKind::kGdn)),
        cpu_small(weights, q4::LinearLane::kCpuSrc32, g_bq51_check_policy != "C0_REFERENCE"),
        executor(weights, CreateMatmulContexts(root, files, layer_index, owner), cpu_small,
                 g_bq51_check_policy == "C0_REFERENCE", true),
        block(weights), layer(layer_index) {
    InitializeQkvShards(root, files);
    InitializeFfnSplitChildren(root, files);
    InitializeQ510(root,files);
    BindSingleLinearWrappers();
    if (g_bq54_mode == "AUDIT" && g_bq55_qkv_migration_mode == "E1")
      executor.set_prepared_linear_audit_hook(&MatmulEngine::AuditPreparedLinearCall, this);
    ValidateProjectionMap();
    if (bq58::hotpath_lean) {
      const auto algorithm = [](const std::string& name) {
        if (name == "SINGLE") return q4::LinearAlgorithm::kSingle;
        if (name == "N_SPLIT") return q4::LinearAlgorithm::kNSplit;
        if (name == "SPLIT_K") return q4::LinearAlgorithm::kSplitK;
        throw std::invalid_argument("BQ58 unknown prepared FFN algorithm");
      };
      bq58_bound_ffn.reserve(ffn_n_shards.size());
      for (const auto& entry : ffn_n_shards) {
        const auto prepared = executor.prepared_linears().find(FfnLogicalName(entry.first));
        Require(prepared != executor.prepared_linears().end() && prepared->second, "BQ58 missing prepared FFN");
        const auto policy = g_bq55_ffn_routes.at(entry.first);
        bq58_bound_ffn.push_back({prepared->second.get(), algorithm(policy.first), algorithm(policy.second),
            &ffn_phase_calls[entry.first], &prepared_ffn_projection_calls[entry.first], &prepared_ffn_sdk_calls[entry.first]});
      }
    }
    executor.set_collect_observations(!g_timing_fastpath);
    for (const auto& item : executor.contexts()) item.second->set_component_timing(g_collect_profile);
  }

  MatmulEngine(q4::BlockWeights layer_weights,
               const std::map<std::string, std::shared_ptr<b4::MatMulContext>>& shared_contexts,
               std::size_t layer_index, std::shared_ptr<H24SharedMatmulBank> bank,
               bool is_close_owner)
      : weights(std::move(layer_weights)),
        cpu_small(weights, q4::LinearLane::kCpuSrc32, g_bq51_check_policy != "C0_REFERENCE"),
        executor(weights, shared_contexts, cpu_small,
                 g_bq51_check_policy == "C0_REFERENCE", true),
        block(weights), layer(layer_index), shared_bank(std::move(bank)),
        close_context_owner(is_close_owner) {
    Require(g_bq55_ffn_routes.empty(),
            "Q5-5 prepared FFN policy requires resident-per-projection layer-owned contexts");
    ValidateProjectionMap();
    if (bq58::hotpath_lean) {
      const auto algorithm = [](const std::string& name) {
        if (name == "SINGLE") return q4::LinearAlgorithm::kSingle;
        if (name == "N_SPLIT") return q4::LinearAlgorithm::kNSplit;
        if (name == "SPLIT_K") return q4::LinearAlgorithm::kSplitK;
        throw std::invalid_argument("BQ58 unknown prepared FFN algorithm");
      };
      bq58_bound_ffn.reserve(ffn_n_shards.size());
      for (const auto& entry : ffn_n_shards) {
        const auto prepared = executor.prepared_linears().find(FfnLogicalName(entry.first));
        Require(prepared != executor.prepared_linears().end() && prepared->second, "BQ58 missing prepared FFN");
        const auto policy = g_bq55_ffn_routes.at(entry.first);
        bq58_bound_ffn.push_back({prepared->second.get(), algorithm(policy.first), algorithm(policy.second),
            &ffn_phase_calls[entry.first], &prepared_ffn_projection_calls[entry.first], &prepared_ffn_sdk_calls[entry.first]});
      }
    }
    executor.set_collect_observations(!g_timing_fastpath);
    for (const auto& item : executor.contexts()) item.second->set_component_timing(g_collect_profile);
  }

  void ValidateProjectionMap() {
    std::size_t count = 0;
    for (const auto& spec : adapter::projection_specs()) {
      if (static_cast<std::size_t>(spec.layer) != layer) continue;
      const auto context = executor.contexts().find(MatmulName(spec));
      const auto derived_node=q510_math_to_node.find(spec.id);
      const bool replaced_q510=(spec.id.find("_FFN_GATE")!=std::string::npos || spec.id.find("_FFN_UP")!=std::string::npos)
          ? (bq510::options.gu_p && bq510::options.gu_d)
          : (spec.id.find("_GDN_OUT")!=std::string::npos ? bq510::options.out_p && bq510::options.out_d :
             (spec.id.find("_GDN_QKV")!=std::string::npos ? bq510::options.z==2 : spec.id.find("_GDN_Z")!=std::string::npos && bq510::options.z!=0));
      if(replaced_q510) {
        Require(context==executor.contexts().end() && derived_node!=q510_math_to_node.end(),"Q510 missing replacement mapping: "+spec.id);
        const auto owner=q510_owners.find(derived_node->second);
        Require(owner!=q510_owners.end() && owner->second && owner->second->prepared,"Q510 missing actual derived owner");
        const auto& ds=owner->second->descriptor;ds.Validate();
        Require(std::find(ds.source_ids.begin(),ds.source_ids.end(),spec.id)!=ds.source_ids.end(),"Q510 source projection coverage mismatch");
        ++count;continue;
      }

      if (Q56ReplaceFfnParent(spec.id)) {
        const auto prepared = executor.prepared_linears().find(MatmulName(spec));
        const auto shards = ffn_n_shards.find(spec.id);
        Require(context == executor.contexts().end() && prepared != executor.prepared_linears().end() &&
                    prepared->second && prepared->second->identity() == spec.id &&
                    shards != ffn_n_shards.end() && shards->second[0] && shards->second[1] && shards->second[2] &&
                    ffn_parent_weight_sha.count(spec.id) == 1,
                "Q56 replacement projection certificate incomplete: " + spec.id);
        ++count;
        continue;
      }
      Require(context != executor.contexts().end() && context->second &&
                  context->second->weight().spec.name == spec.id,
              "Engine-ready MatMul weight provenance differs from active Qwen layer " + spec.id);
      const std::vector<int>& shapes = context->second->supported_m();
      Require(shapes == std::vector<int>({1, 8, 16, 22, 25}),
              "Engine-ready MatMul supported-M set changed from {1,8,16,22,25}");
      if (g_bq51_check_policy == "C2_LEAN_TIGHT")
        Require(context->second->storage_m_capacity() == 25,
                "C2 MatMul context did not allocate the approved M=25 capacity");
      else
        Require(context->second->storage_m_capacity() == b4::kMaxM,
                "C0/C1 MatMul context did not retain the original kMaxM capacity");
      ++count;
    }
    Require(count == (IsFaLayer(layer) ? 7u : 6u), "Engine-ready MatMul map has an incomplete projection set");
    projection_map_generation = g_engine_generation;
    projection_map_validated = true;
  }

  q4::BlockResult Run(const float* hidden, std::size_t m, std::size_t position,
                      state::RequestState::Transaction& tx, bool inject_failure = false,
                      const q4::Bq58BlockOutputProof* input_proof = nullptr,
                      const q712::Rope* vision_rope = nullptr) {
    const bool padded_text = q4::q10_device_m > 1 && m < 25 && m <= q4::q10_device_m;
    const std::size_t route_m = padded_text ? q4::q10_device_m : m;
    auto* selected_graph=ffn_prefill_graph;
    const std::size_t requested_ffn=q4::q10_ffn_m;
    if(padded_text && requested_ffn==8 && ffn_graph8) selected_graph=ffn_graph8;
    if(padded_text && requested_ffn==16 && ffn_graph16) selected_graph=ffn_graph16;
    struct FfnWidthRestore { std::size_t old; ~FfnWidthRestore(){q4::q10_ffn_m=old;} } ffn_restore{q4::q10_ffn_m};
    if(padded_text && selected_graph==ffn_prefill_graph) q4::q10_ffn_m=25;
    const bool graph_ffn = selected_graph && ((m == 25 &&
                           (position == 0 || (vision_rope && q712::FullChunk(position, m)))) || padded_text);
    const auto ffn_calls = graph_ffn ? selected_graph->successful_runs() : 0u;
    last_weight_switch_ms = shared_bank ? shared_bank->Activate(layer) : 0.0;
    if (g_bq51_check_policy == "C0_REFERENCE") {
      for (const auto& spec : adapter::projection_specs()) {
        if (static_cast<std::size_t>(spec.layer) != layer) continue;
        const auto context = executor.contexts().find(MatmulName(spec));
        Require(context != executor.contexts().end() && context->second &&
                    context->second->weight().spec.name == spec.id,
                "MatMul weight provenance differs from active Qwen layer " + spec.id);
      }
    } else {
      Require(projection_map_validated && projection_map_generation == g_engine_generation,
              "C1/C2 Engine projection map certificate is stale");
    }
    const std::size_t before = executor.observations().size();
    qkv_active_position = position;
    struct QkvCallbackRestore {
      q4::GdnExecutionContext& context;
      q4::GdnQkvProjectFn previous;
      void* previous_opaque;
      ~QkvCallbackRestore() {
        context.qkv_project = previous;
        context.qkv_project_opaque = previous_opaque;
      }
    } callback_restore{g_bq54_gdn_execution_context,
                       g_bq54_gdn_execution_context.qkv_project,
                       g_bq54_gdn_execution_context.qkv_project_opaque};
    if (!padded_text && QkvPhaseEnabled(m, position)) {
      g_bq54_gdn_execution_context.qkv_project = &MatmulEngine::DispatchQkv;
      g_bq54_gdn_execution_context.qkv_project_opaque = this;
    } else {
      g_bq54_gdn_execution_context.qkv_project = nullptr;
      g_bq54_gdn_execution_context.qkv_project_opaque = nullptr;
    }
    executor.set_active_position(position);
    // FFN fixtures are captured from one canonical H04 request only. The
    // executor object persists across the five-request sequence, so explicitly
    // disarm it on every later request instead of leaving the previous sink set.
    if (g_bq55_capture_ffn_fixtures && std::getenv("BQ56_ALL_FFN_CAPTURE") &&
        std::string(std::getenv("BQ56_ALL_FFN_CAPTURE")) == "1") {
      if (g_bq54_request_phase == "MEASURE")
        executor.set_ffn_fixture_capture(g_bq55_ffn_fixture_root, g_bq54_request_prompt_case);
      else executor.set_ffn_fixture_capture("", "");
    } else if (g_bq55_capture_ffn_fixtures && layer == 1) {
      if (g_bq54_request_phase == "FIRST" && g_bq54_request_prompt_case == "A")
        executor.set_ffn_fixture_capture(g_bq55_ffn_fixture_root,
                                         g_bq54_request_prompt_case);
      else
        executor.set_ffn_fixture_capture("", "");
    }
    const auto q510_before_nodes=executor.q510_nodes(),q510_before_runs=executor.q510_runs();
    q4::BlockResult result = block.Run(hidden, m, position, executor, tx, inject_failure,
                                      g_collect_profile, &g_bq54_gdn_execution_context, input_proof, selected_graph, vision_rope);
    if(g_bq55_qkv_migration_mode=="E1") {
      const bool gdn=weights.kind==q4::LayerKind::kGdn;
      if (graph_ffn && vision_rope)
        Require(selected_graph->successful_runs() == ffn_calls + 1, "Q712 FFN Graph dispatch witness");
      const std::size_t expected_nodes=(gdn?6u:7u)-(bq510::Merged(route_m)?1u:0u)-(gdn&&bq510::options.z==2?1u:0u)-(graph_ffn?2u:0u);
      const std::size_t expected_runs=(gdn?14u:13u)-(bq510::Merged(route_m)?3u:0u)+(gdn&&bq510::Out(route_m)?2u:0u)+(gdn&&bq510::options.z==1?2u:0u)-(gdn&&bq510::options.z==2?1u:0u)-(graph_ffn?6u:0u);
      Require(executor.q510_nodes()-q510_before_nodes==expected_nodes && executor.q510_runs()-q510_before_runs==expected_runs,"Q510 actual node or SDK run coverage mismatch");
      q510_actual_calls+=expected_nodes;q510_sdk_calls+=expected_runs;
    }
    if (bq510::options.z!=2 && g_bq55_qkv_migration_mode == "E1" && weights.kind == q4::LayerKind::kGdn &&
        ((m == 25 && position == 0) || (m == 1 && position >= 25 && position < 40))) {
      ++prepared_qkv_projection_calls;
      const auto prepared = executor.prepared_linears().find("gdn.qkv");
      Require(prepared != executor.prepared_linears().end() && prepared->second &&
                  prepared->second->last_child_run_rcs().size() == 3,
              "Q5 E1 qkv call did not execute all three prepared N_SPLIT children");
      prepared_qkv_sdk_calls += prepared->second->last_child_run_rcs().size();
    }
    if (bq58::hotpath_lean) {
      Require(projection_map_validated && projection_map_generation == g_engine_generation && (m == 25 || m == 1 || padded_text),
              "BQ58 bound FFN generation or dynamic M invalid");
      for (auto& bound : bq58_bound_ffn) {
        if (graph_ffn) continue;
        if(bq510::Merged(m) && (bound.prepared->identity().find("_FFN_GATE")!=std::string::npos || bound.prepared->identity().find("_FFN_UP")!=std::string::npos))continue;

        const auto actual = bound.prepared->last_algorithm();
        Require(actual == (m == 25 ? bound.p : bound.d), "BQ58 bound FFN P/D route mismatch");
        ++(*bound.phase_calls)[m == 25 ? 0 : 1];
        if (actual == q4::LinearAlgorithm::kSingle) continue;
        const auto& rcs = bound.prepared->last_child_run_rcs();
        Require(rcs.size() == 3 && std::all_of(rcs.begin(), rcs.end(), [](int rc) { return rc == RKNN_SUCC; }),
                "BQ58 bound FFN child SDK result failure");
        ++*bound.projection_calls; *bound.sdk_calls += rcs.size();
      }
    } else for (const auto& ffn_shards : ffn_n_shards) {
      const std::string logical = FfnLogicalName(ffn_shards.first);
      const auto prepared = executor.prepared_linears().find(logical);
      Require(prepared != executor.prepared_linears().end() && prepared->second,
              "Q5-5 FFN shard owner has no prepared logical route: " + ffn_shards.first);
      const auto algorithm=prepared->second->last_algorithm();
      const auto policy=g_bq55_ffn_routes.at(ffn_shards.first);
      const std::string expected=m==25?policy.first:policy.second;
      const auto actual=algorithm==q4::LinearAlgorithm::kNSplit?"N_SPLIT":algorithm==q4::LinearAlgorithm::kSplitK?"SPLIT_K":"SINGLE";
      Require(expected==actual,"BQ57 actual P/D route differs from frozen policy");
      ++ffn_phase_calls[ffn_shards.first][m==25?0:1];
      if (algorithm == q4::LinearAlgorithm::kSingle) continue;
      const std::vector<int>& child_rcs = prepared->second->last_child_run_rcs();
      Require(child_rcs.size() == 3 &&
                  std::all_of(child_rcs.begin(), child_rcs.end(), [](int rc) { return rc == RKNN_SUCC; }),
              "Q5-5 FFN N_SPLIT logical call did not execute all three successful child contexts");
      ++prepared_ffn_projection_calls[ffn_shards.first];
      prepared_ffn_sdk_calls[ffn_shards.first] += child_rcs.size();
    }
    const auto& all = executor.observations();
    if (g_timing_fastpath) { last_observations.clear(); return result; }
    std::ostringstream out; out << '[';
    for (std::size_t i = before; i < all.size(); ++i) {
      const auto& row = all[i];
      if (i != before) out << ',';
      out << "{\"projection\":" << Quote(row.projection) << ",\"M\":" << row.m << ",\"K\":" << row.k
          << ",\"N\":" << row.n << ",\"consumed_weight_bytes\":" << row.consumed_weight_bytes
          << ",\"input_max_abs\":" << row.input_max_abs << ",\"output_max_abs\":" << row.output_max_abs
          << ",\"all_finite\":" << (row.all_finite ? "true" : "false")
          << ",\"execution_place\":" << Quote(row.execution_place)
          << ",\"linear_timing_us\":{\"pack\":" << row.pack_us
          << ",\"host_to_buffer\":" << row.host_to_buffer_us << ",\"to_device\":" << row.to_device_us
          << ",\"C_to_device\":" << row.c_to_device_us << ",\"run_api\":" << row.run_api_us
          << ",\"from_device\":" << row.from_device_us << ",\"buffer_to_host\":" << row.buffer_to_host_us
          << ",\"guard\":" << row.guard_us << ",\"e2e\":" << row.e2e_us << "}}";
    }
    out << ']'; last_observations = out.str();
    const auto& components = result.component_timing;
    std::ostringstream timing;
    timing << std::setprecision(12)
           << "{\"state_copy_us\":" << components.state_copy_us
           << ",\"gdn_convolution_us\":" << components.gdn_convolution_us
           << ",\"gdn_recurrent_s_us\":" << components.gdn_recurrent_s_us
           << ",\"fa_kv_append_us\":" << components.fa_kv_append_us
           << ",\"fa_kv_attention_cpu_us\":" << components.fa_kv_attention_cpu_us
           << ",\"state_copy_bytes\":" << components.state_copy_bytes
           << ",\"gdn_conv_state_bytes\":" << components.gdn_conv_state_bytes
           << ",\"gdn_recurrent_state_bytes\":" << components.gdn_recurrent_state_bytes
           << ",\"fa_kv_prefix_state_bytes\":" << components.fa_kv_prefix_state_bytes
           << ",\"fa_kv_append_write_bytes\":" << components.fa_kv_append_write_bytes << '}';
    last_component_timing = timing.str();
    std::ostringstream switches;
    switches << std::setprecision(12) << '[';
    bool first_switch = true;
    for (const auto& item : executor.contexts()) {
      if (!first_switch) switches << ',';
      first_switch = false;
      switches << "{\"linear\":" << Quote(item.first)
               << ",\"last_set_m_ms\":" << item.second->last_switch_us() / 1000.0
               << ",\"ac_bind_count\":" << item.second->cold().ac_bind_count << '}';
    }
    switches << ']';
    last_shape_switches = switches.str();
    return result;
  }

  std::string SwitchAllM(int m, double* elapsed_ms) {
    const auto start = Clock::now();
    std::ostringstream rows;
    rows << std::setprecision(12) << '[';
    bool first = true;
    for (const auto& item : executor.contexts()) {
      item.second->set_m(m);
      if (!first) rows << ',';
      first = false;
      rows << "{\"linear\":" << Quote(item.first)
           << ",\"set_m_ms\":" << item.second->last_switch_us() / 1000.0
           << ",\"ac_bind_count\":" << item.second->cold().ac_bind_count << '}';
    }
    if (elapsed_ms != nullptr)
      *elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    rows << ']';
    return rows.str();
  }

  std::string Close() {
    close_context_count = 0;
    close_success_count = 0;
    if (!close_context_owner) return "[]";
    std::ostringstream out; out << '['; bool first = true;
    for (const auto& item : executor.contexts()) {
      const b4::ColdTiming cold = item.second->cold();
      const std::size_t cpu_storage_bytes = item.second->cpu_storage_bytes();
      const std::vector<b4::MatMulUserMemRegion> user_memory = item.second->user_memory_regions();
      const bool closed = item.second->close();
      ++close_context_count;
      if (closed) ++close_success_count;
      if (!first) out << ',';
      first = false;
      out << "{\"linear\":" << Quote(item.first) << ",\"close_succeeded\":"
          << (closed ? "true" : "false") << ",\"core_mask\":" << item.second->core_mask()
          << ",\"weight_B_bytes\":" << item.second->weight().b_kn.size() * sizeof(uint16_t)
          << ",\"cpu_storage_bytes\":" << cpu_storage_bytes
          << ",\"sdk_user_memory\":{";
      for (std::size_t i = 0; i < user_memory.size(); ++i)
        out << (i ? "," : "") << Quote(user_memory[i].name) << ':' << user_memory[i].bytes;
      out << "},\"context_create_us\":" << cold.create_us
          << ",\"buffer_allocate_us\":" << cold.buffer_allocate_us
          << ",\"initial_weight_bind_us\":" << cold.weight_bind_us
          << ",\"initial_weight_upload_us\":" << cold.weight_upload_us
          << ",\"shape_and_AC_bind_us\":" << cold.ac_bind_us
          << ",\"weight_upload_count\":" << item.second->cold().weight_upload_count
          << ",\"weight_bind_count\":" << item.second->cold().weight_bind_count
          << ",\"AC_bind_count\":" << item.second->cold().ac_bind_count << '}';
    }
    for(const auto& group:q510_owners)for(const auto& owner:group.second->children)if(owner){
      const auto memory=owner->user_memory_regions();const bool closed=owner->close();++close_context_count;if(closed)++close_success_count;
      if(!first)out<<',';
      first=false;
      out<<"{\"linear\":"<<Quote(owner->weight().spec.name)<<",\"q510_derived\":true,\"close_succeeded\":"<<(closed?"true":"false")<<",\"core_mask\":"<<owner->core_mask()<<",\"sdk_user_memory\":{";
      for(std::size_t i=0;i<memory.size();++i)out<<(i?",":"")<<Quote(memory[i].name)<<':'<<memory[i].bytes;
      out<<"}}";
    }
    for (std::size_t shard = 0; shard < qkv_shards.size(); ++shard) {
      if (!qkv_shards[shard]) continue;
      const b4::MatMulContext& context = *qkv_shards[shard];
      const rknn_matmul_tensor_attr& b_attr = context.io_attrs().front().B;
      const b4::ColdTiming cold = context.cold();
      const std::size_t cpu_bytes = context.cpu_storage_bytes();
      const std::vector<b4::MatMulUserMemRegion> memory = context.user_memory_regions();
      const bool closed = qkv_shards[shard]->close();
      ++close_context_count;
      if (closed) ++close_success_count;
      if (!first) out << ',';
      first = false;
      out << "{\"linear\":\"gdn.qkv.native_shard_" << shard
          << "\",\"layer\":" << layer << ",\"close_succeeded\":"
          << (closed ? "true" : "false") << ",\"core_mask\":" << context.core_mask()
          << ",\"native_b\":true,\"iommu_domain_id\":" << context.iommu_domain_id()
          << ",\"storage_m_capacity\":" << context.storage_m_capacity()
          << ",\"c_memory_mode\":" << Quote(b4::c_memory_mode_name(context.c_memory_mode()))
          << ",\"cpu_storage_bytes\":" << cpu_bytes
          << ",\"context_create_us\":" << cold.create_us
          << ",\"buffer_allocate_us\":" << cold.buffer_allocate_us
          << ",\"weight_bind_us\":" << cold.weight_bind_us
          << ",\"weight_upload_us\":" << cold.weight_upload_us
          << ",\"shape_and_AC_bind_us\":" << cold.ac_bind_us
          << ",\"weight_bind_count\":" << cold.weight_bind_count
          << ",\"weight_upload_count\":" << cold.weight_upload_count
          << ",\"AC_bind_count\":" << cold.ac_bind_count
          << ",\"source_full_weight_sha256\":" << Quote(qkv_source_weight_sha)
          << ",\"source_full_weight_bytes\":" << (1024u * 6144u * sizeof(std::uint16_t))
          << ",\"normal_shard_sha256\":" << Quote(qkv_normal_shard_sha[shard])
          << ",\"native_shard_sha256\":" << Quote(qkv_native_shard_sha[shard])
          << ",\"sdk_user_memory\":{";
      for (std::size_t i = 0; i < memory.size(); ++i)
        out << (i ? "," : "") << Quote(memory[i].name) << ':' << memory[i].bytes;
      out << '}'
          << ",\"B_consumed_bytes\":" << context.b_consumed_bytes()
          << ",\"queried_B_attr\":{\"n_dims\":" << b_attr.n_dims << ",\"dims\":["
          << b_attr.dims[0] << ',' << b_attr.dims[1] << ',' << b_attr.dims[2] << ',' << b_attr.dims[3]
          << "],\"type\":" << static_cast<int>(b_attr.type) << ",\"size\":" << b_attr.size << '}'
          << ",\"native_conversion_rc\":" << context.native_conversion_rc()
          << '}';
    }
    for (const auto& projection_item : ffn_n_shards) {
      const auto sha_it = ffn_n_shard_sha.find(projection_item.first);
      const auto parent_sha_it = ffn_parent_weight_sha.find(projection_item.first);
      Require(sha_it != ffn_n_shard_sha.end() && parent_sha_it != ffn_parent_weight_sha.end(),
              "Q5-5 FFN shard close lacks frozen weight identities: " + projection_item.first);
      for (std::size_t lane = 0; lane < projection_item.second.size(); ++lane) {
        const std::shared_ptr<b4::MatMulContext>& owner = projection_item.second[lane];
        if (!owner) continue;
        const b4::MatMulContext& context = *owner;
        const rknn_matmul_io_attr& io = context.io_attrs().front();
        const b4::ColdTiming cold = context.cold();
        const std::size_t cpu_bytes = context.cpu_storage_bytes();
        const std::vector<b4::MatMulUserMemRegion> memory = context.user_memory_regions();
        const auto context_handle = context.context_id();
        const bool closed = owner->close();
        ++close_context_count;
        if (closed) ++close_success_count;
        if (!first) out << ',';
        first = false;
        out << "{\"linear\":" << Quote(projection_item.first + ".N_SPLIT." + std::to_string(lane))
            << ",\"layer\":" << layer << ",\"close_succeeded\":" << (closed ? "true" : "false")
            << ",\"core_mask\":" << context.core_mask()
            << ",\"native_b\":true,\"iommu_domain_id\":" << context.iommu_domain_id()
            << ",\"storage_m_capacity\":" << context.storage_m_capacity()
            << ",\"c_memory_mode\":" << Quote(b4::c_memory_mode_name(context.c_memory_mode()))
            << ",\"source_full_weight_sha256\":" << Quote(parent_sha_it->second)
            << ",\"normal_slice_sha256\":" << Quote(sha_it->second[lane])
            << ",\"native_shard_sha256\":" << (ffn_n_native_sha.at(projection_item.first)[lane].empty() ? "null" : Quote(ffn_n_native_sha.at(projection_item.first)[lane]))
            << ",\"context_handle\":" << static_cast<std::uint64_t>(context_handle)
            << ",\"B_consumed_bytes\":" << context.b_consumed_bytes()
            << ",\"queried_B_size\":" << io.B.size
            << ",\"cpu_storage_bytes\":" << cpu_bytes
            << ",\"context_create_us\":" << cold.create_us
            << ",\"buffer_allocate_us\":" << cold.buffer_allocate_us
            << ",\"weight_bind_us\":" << cold.weight_bind_us
            << ",\"weight_upload_us\":" << cold.weight_upload_us
            << ",\"shape_and_AC_bind_us\":" << cold.ac_bind_us
            << ",\"weight_bind_count\":" << cold.weight_bind_count
            << ",\"weight_upload_count\":" << cold.weight_upload_count
            << ",\"AC_bind_count\":" << cold.ac_bind_count
            << ",\"sdk_user_memory\":{";
        for (std::size_t i = 0; i < memory.size(); ++i)
          out << (i ? "," : "") << Quote(memory[i].name) << ':' << memory[i].bytes;
        out << "}}";
      }
    }
    for (const auto& item:ffn_k_shards) for(std::size_t lane=0;lane<3;++lane) {
      const auto& owner=item.second[lane]; if(!owner)continue;
      const auto handle=owner->context_id();const auto mem=owner->user_memory_regions();
      const bool closed=owner->close();++close_context_count;if(closed)++close_success_count;
      if(!first) out<<',';
      first=false;
      const int bounds[4]={0,1184,2368,3584};
      out<<"{\"linear\":"<<Quote(item.first+".K_SPLIT."+std::to_string(lane))
         <<",\"layer\":"<<layer<<",\"close_succeeded\":"<<(closed?"true":"false")
         <<",\"context_handle\":"<<static_cast<std::uint64_t>(handle)
         <<",\"K_slice\":["<<bounds[lane]<<','<<bounds[lane+1]<<']'
         <<",\"core_mask\":"<<owner->core_mask()<<",\"native_b\":true,\"native_conversion_rc\":"<<owner->native_conversion_rc()
         <<",\"iommu_domain_id\":"<<owner->iommu_domain_id()<<",\"storage_m_capacity\":"<<owner->storage_m_capacity()
         <<",\"c_memory_mode\":"<<Quote(b4::c_memory_mode_name(owner->c_memory_mode()))
         <<",\"source_full_weight_sha256\":"<<Quote(ffn_parent_weight_sha.at(item.first))
         <<",\"normal_slice_sha256\":"<<Quote(ffn_k_shard_sha.at(item.first)[lane])
         <<",\"native_shard_sha256\":"<<(ffn_k_native_sha.at(item.first)[lane].empty() ? "null" : Quote(ffn_k_native_sha.at(item.first)[lane]))
         <<",\"B_consumed_bytes\":"<<owner->b_consumed_bytes()<<",\"sdk_user_memory\":{";
      for(std::size_t i=0;i<mem.size();++i)out<<(i?",":"")<<Quote(mem[i].name)<<':'<<mem[i].bytes;
      out<<"}}";
    }
    out << ']'; return out.str();
  }
};

struct Tensor {
  std::vector<uint32_t> shape;
  bool is_integer = false;
  std::vector<float> f32;
  std::vector<int64_t> i64;
};
using TensorMap = std::map<std::string, Tensor>;

Tensor FloatTensor(std::vector<uint32_t> shape, std::vector<float> values) {
  Tensor tensor; tensor.shape = std::move(shape); tensor.f32 = std::move(values);
  std::size_t n = 1; for (uint32_t x : tensor.shape) n *= x;
  Require(n == tensor.f32.size(), "float tensor shape/data mismatch"); return tensor;
}

Tensor IntTensor(std::vector<uint32_t> shape, std::vector<int64_t> values) {
  Tensor tensor; tensor.shape = std::move(shape); tensor.is_integer = true; tensor.i64 = std::move(values);
  std::size_t n = 1; for (uint32_t x : tensor.shape) n *= x;
  Require(n == tensor.i64.size(), "integer tensor shape/data mismatch"); return tensor;
}

std::size_t Numel(const std::vector<uint32_t>& shape) {
  std::size_t n = 1; for (uint32_t x : shape) n *= x; return n;
}

std::vector<uint32_t> AttrDims(const rknn_tensor_attr& attr) {
  std::vector<uint32_t> result;
  for (uint32_t i = 0; i < attr.n_dims; ++i) result.push_back(attr.dims[i]);
  return result;
}

bool IsNhwc(const std::vector<uint32_t>& logical, const std::vector<uint32_t>& attr) {
  if (logical.size() != 4 || attr.size() != 4) return false;
  return attr == std::vector<uint32_t>{logical[0], logical[2], logical[3], logical[1]};
}

std::vector<float> TransposeNchwToNhwc(const std::vector<float>& input, const std::vector<uint32_t>& shape) {
  Require(shape.size() == 4 && input.size() == Numel(shape), "NCHW/NHWC conversion contract mismatch");
  const uint32_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  std::vector<float> output(input.size());
  for (uint32_t b = 0; b < n; ++b) for (uint32_t ch = 0; ch < c; ++ch)
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
      const std::size_t src = ((static_cast<std::size_t>(b) * c + ch) * h + y) * w + x;
      const std::size_t dst = ((static_cast<std::size_t>(b) * h + y) * w + x) * c + ch;
      output[dst] = input[src];
    }
  return output;
}

void TransposeNchwToNhwcInto(const std::vector<float>& input,
                             const std::vector<uint32_t>& shape,
                             std::vector<float>* output) {
  Require(output != nullptr && shape.size() == 4 && input.size() == Numel(shape),
          "NCHW/NHWC reusable conversion contract mismatch");
  const uint32_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  output->resize(input.size());
  for (uint32_t b = 0; b < n; ++b) for (uint32_t ch = 0; ch < c; ++ch)
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
      const std::size_t src = ((static_cast<std::size_t>(b) * c + ch) * h + y) * w + x;
      const std::size_t dst = ((static_cast<std::size_t>(b) * h + y) * w + x) * c + ch;
      (*output)[dst] = input[src];
    }
}

std::vector<float> TransposeNhwcToNchw(const std::vector<float>& input, const std::vector<uint32_t>& shape) {
  Require(shape.size() == 4 && input.size() == Numel(shape), "NHWC/NCHW conversion contract mismatch");
  const uint32_t n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  std::vector<float> output(input.size());
  for (uint32_t b = 0; b < n; ++b) for (uint32_t ch = 0; ch < c; ++ch)
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
      const std::size_t src = ((static_cast<std::size_t>(b) * h + y) * w + x) * c + ch;
      const std::size_t dst = ((static_cast<std::size_t>(b) * c + ch) * h + y) * w + x;
      output[dst] = input[src];
    }
  return output;
}

std::size_t TypeBytes(rknn_tensor_type type) {
  switch (type) {
    case RKNN_TENSOR_FLOAT32: case RKNN_TENSOR_INT32: return 4;
    case RKNN_TENSOR_FLOAT16: case RKNN_TENSOR_INT16: return 2;
    case RKNN_TENSOR_INT64: return 8;
    case RKNN_TENSOR_INT8: case RKNN_TENSOR_UINT8: return 1;
    default: throw std::runtime_error("unsupported RKNN tensor dtype " + std::to_string(static_cast<int>(type)));
  }
}

std::string TypeName(rknn_tensor_type type) { return get_type_string(type); }

std::string AttrShape(const rknn_tensor_attr& attr) { return ShapeJson(AttrDims(attr)); }

struct ContextGuard {
  rknn_context context = 0;
  bool initialized = false;
  int close_rc = -1;
  std::size_t fd_before = 0;
  ~ContextGuard() {
    if (initialized) {
      close_rc = rknn_destroy(context);
      if (g_capture_graph_init_unwind_rc) {
        g_last_graph_init_unwind_rc = close_rc;
        g_capture_graph_init_unwind_rc = false;
      }
      if (!g_fault_point.empty())
        std::fprintf(stderr, "BQ4_RESOURCE_UNWIND owner=Engine api=rknn_destroy rc=%d fd_before=%zu fd_after=%zu\n",
                     close_rc, fd_before, CountFds());
    }
  }
};

void ApplyQ54HeadCoreMask(rknn_context context, const std::string& model_path) {
  if (g_bq54_active_head_graph.empty() || model_path != g_bq54_active_head_graph) return;
  if (g_bq54_head_mask == "LEGACY") {
    Bq54HeadApiEvidence("rknn_set_core_mask", -999,
        "{\"api_called\":false,\"policy\":\"LEGACY_DEFAULT\"}");
    return;
  }
  const bool core0 = g_bq54_head_mask == "CORE0";
  const rknn_core_mask requested_mask = core0 ? RKNN_NPU_CORE_0 : RKNN_NPU_CORE_0_1_2;
  const int rc = rknn_set_core_mask(context, requested_mask);
  g_bq54_head_mask_rc = rc;
  ++g_bq54_head_mask_calls;
  const char* mask_name = core0 ? "RKNN_NPU_CORE_0" : "RKNN_NPU_CORE_0_1_2";
  Bq54HeadApiEvidence(std::string("rknn_set_core_mask(") + mask_name + ")", rc,
      "{\"api_called\":true,\"requested_mask\":" + Quote(mask_name) +
      ",\"graph\":" + Quote(model_path) + "}");
  Require(rc == RKNN_SUCC, std::string("BQ55 rknn_set_core_mask(") + mask_name + ") rc=" +
                              std::to_string(rc));
}

double InitializeGraphSession(const std::string& model_path) {
  const auto existing = g_graph_sessions.find(model_path);
  if (existing != g_graph_sessions.end()) return 0.0;
  VerifyGraphFile(model_path);
  const auto model_it = g_graph_model_data.find(model_path);
  Require(model_it != g_graph_model_data.end() && !model_it->second.empty(), "Graph bytes were not preloaded: " + model_path);
  const std::vector<uint8_t>& model = model_it->second;
  ContextGuard guard;
  guard.fd_before = CountFds();
  const auto started = Clock::now();
  const bool collect_profile_for_graph = g_collect_sdk_profile &&
      (g_bq54_mode != "HEAD_DETAIL" || model_path == g_bq54_active_head_graph);
  const int rc = rknn_init(&guard.context, const_cast<uint8_t*>(model.data()),
                           static_cast<uint32_t>(model.size()),
                           collect_profile_for_graph ? RKNN_FLAG_COLLECT_PERF_MASK : 0, nullptr);
  const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  if (model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("rknn_init", rc, "{\"graph\":" + Quote(model_path) +
        ",\"flags\":" + std::to_string(collect_profile_for_graph ? RKNN_FLAG_COLLECT_PERF_MASK : 0) + "}");
  Require(rc == RKNN_SUCC, "rknn_init rc=" + std::to_string(rc) + " graph=" + model_path);
  guard.initialized = true;
  ApplyQ54HeadCoreMask(guard.context, model_path);
  if (g_bq413_head_init_fault_enabled && model_path == g_bq413_head_init_fault_model_path) {
    g_bq413_head_init_fault_enabled = false;
    throw std::runtime_error("BQ413_INJECTED_HEAD_AFTER_RKNN_INIT");
  }
  const auto cached_codec = g_graph_codecs.find(model_path);
  if (cached_codec != g_graph_codecs.end()) {
    if (bq58::hotpath_lean && model_path == g_bq54_active_head_graph)
      Bq58BindHeadCodec(&cached_codec->second, guard.context, true);
    g_graph_sessions.emplace(model_path, guard.context);
    if (g_fd_inventory_after_first_graph.empty()) g_fd_inventory_after_first_graph = FdInventoryJson();
    g_graph_model_sizes.emplace(model_path, model.size());
    guard.initialized = false;
    return elapsed;
  }
  GraphCodec codec;
  int query_rc = rknn_query(guard.context, RKNN_QUERY_IN_OUT_NUM, &codec.io, sizeof(codec.io));
  codec.io_query_rc = query_rc;
  if (model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("rknn_query(IN_OUT_NUM)", query_rc,
        "{\"n_input\":" + std::to_string(codec.io.n_input) +
        ",\"n_output\":" + std::to_string(codec.io.n_output) + "}");
  Require(query_rc == RKNN_SUCC, "rknn_query IN_OUT_NUM failed during Graph Engine preparation: " + model_path);
  codec.input_attrs.resize(codec.io.n_input);
  codec.output_attrs.resize(codec.io.n_output);
  codec.input_attr_query_rcs.resize(codec.io.n_input, -1);
  codec.output_attr_query_rcs.resize(codec.io.n_output, -1);
  for (uint32_t i = 0; i < codec.io.n_input; ++i) {
    codec.input_attrs[i] = {}; codec.input_attrs[i].index = i;
    query_rc = rknn_query(guard.context, RKNN_QUERY_INPUT_ATTR, &codec.input_attrs[i], sizeof(rknn_tensor_attr));
    codec.input_attr_query_rcs[i] = query_rc;
    if (model_path == g_bq54_active_head_graph)
      Bq54HeadApiEvidence("rknn_query(INPUT_ATTR)", query_rc,
          "{\"index\":" + std::to_string(i) + ",\"name\":" +
          Quote(codec.input_attrs[i].name) + ",\"dtype\":" +
          std::to_string(static_cast<int>(codec.input_attrs[i].type)) + "}");
    Require(query_rc == RKNN_SUCC, "rknn_query INPUT_ATTR failed during Graph Engine preparation: " + model_path);
  }
  for (uint32_t i = 0; i < codec.io.n_output; ++i) {
    codec.output_attrs[i] = {}; codec.output_attrs[i].index = i;
    query_rc = rknn_query(guard.context, RKNN_QUERY_OUTPUT_ATTR, &codec.output_attrs[i], sizeof(rknn_tensor_attr));
    codec.output_attr_query_rcs[i] = query_rc;
    if (model_path == g_bq54_active_head_graph)
      Bq54HeadApiEvidence("rknn_query(OUTPUT_ATTR)", query_rc,
          "{\"index\":" + std::to_string(i) + ",\"name\":" +
          Quote(codec.output_attrs[i].name) + ",\"dtype\":" +
          std::to_string(static_cast<int>(codec.output_attrs[i].type)) + "}");
    Require(query_rc == RKNN_SUCC, "rknn_query OUTPUT_ATTR failed during Graph Engine preparation: " + model_path);
  }
  rknn_sdk_version sdk{};
  codec.sdk_query_rc = rknn_query(guard.context, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk));
  if (model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("rknn_query(SDK_VERSION)", codec.sdk_query_rc,
        "{\"api_version\":" + Quote(sdk.api_version) +
        ",\"driver_version\":" + Quote(sdk.drv_version) + "}");
  if (codec.sdk_query_rc == RKNN_SUCC) {
    codec.api_version = sdk.api_version;
    codec.driver_version = sdk.drv_version;
  }
  rknn_mem_size mem{};
  codec.mem_query_rc = rknn_query(guard.context, RKNN_QUERY_MEM_SIZE, &mem, sizeof(mem));
  if (model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("rknn_query(MEM_SIZE)", codec.mem_query_rc,
        "{\"weight_bytes\":" + std::to_string(mem.total_weight_size) +
        ",\"internal_bytes\":" + std::to_string(mem.total_internal_size) +
        ",\"dma_bytes\":" + std::to_string(mem.total_dma_allocated_size) + "}");
  if (codec.mem_query_rc == RKNN_SUCC) {
    codec.weight_bytes = mem.total_weight_size;
    codec.internal_bytes = mem.total_internal_size;
    codec.dma_bytes = mem.total_dma_allocated_size;
  }
  if (bq58::hotpath_lean && model_path == g_bq54_active_head_graph) Bq58BindHeadCodec(&codec, guard.context, false);
  g_graph_sessions.emplace(model_path, guard.context);
  if (g_fd_inventory_after_first_graph.empty()) g_fd_inventory_after_first_graph = FdInventoryJson();
  g_graph_model_sizes.emplace(model_path, model.size());
  g_graph_codecs.emplace(model_path, std::move(codec));
  if (!g_graph_path_ids.count(model_path)) g_graph_path_ids.emplace(model_path, g_graph_path_ids.size());
  guard.initialized = false;
  return elapsed;
}

std::string CloseGraphSessions(bool preserve_codecs = false) {
  std::ostringstream rows;
  const bool diagnostics = !(g_timing_fastpath || g_profile_lite);
  // Always return a valid JSON array. Timing mode omits per-context diagnostics,
  // but the route report must still serialize an empty [] rather than an empty token.
  rows << '[';
  bool first = true;
  int first_destroy_error = RKNN_SUCC;
  for (const auto& item : g_graph_sessions) {
    const std::size_t before = diagnostics ? CountFds() : 0;
    const int rc = rknn_destroy(item.second);
    if (item.first == g_bq54_active_head_graph)
      Bq54HeadApiEvidence("rknn_destroy", rc, "{\"graph\":" + Quote(item.first) + "}");
    const auto graph_id = g_graph_path_ids.find(item.first);
    const std::size_t record_id = g_graph_destroy_records.size();
    if (graph_id != g_graph_path_ids.end()) {
      GraphDestroyRecord record;
      record.record_id = record_id;
      record.graph_id = graph_id->second;
      record.engine_generation = g_engine_generation;
      record.rc = rc;
      g_graph_destroy_records.push_back(record);
    }
    const std::size_t after = diagnostics ? CountFds() : 0;
    if (rc != RKNN_SUCC && first_destroy_error == RKNN_SUCC) first_destroy_error = rc;
    if (!first) rows << ',';
    first = false;
    rows << "{\"owner\":\"Engine\"";
    if (diagnostics)
      rows << ",\"graph\":" << Quote(item.first)
           << ",\"graph_sha256\":" << Quote(adapter::sha256_file(item.first));
    rows << ",\"record_id\":" << record_id
         << ",\"engine_generation\":" << g_engine_generation
         << ",\"api\":\"rknn_destroy\",\"rc\":" << rc;
    if (diagnostics) rows << ",\"fd_before\":" << before << ",\"fd_after\":" << after;
    rows << '}';
  }
  rows << ']';
  g_graph_sessions.clear();
  g_graph_model_sizes.clear();
  if (!preserve_codecs) g_graph_codecs.clear();
  g_persist_graph_sessions = false;
  if (first_destroy_error != RKNN_SUCC)
    throw std::runtime_error("Engine graph rknn_destroy failed rc=" + std::to_string(first_destroy_error));
  return rows.str();
}

bool GraphSessionsMatch(const std::vector<std::string>& expected) {
  if (g_graph_sessions.size() != expected.size()) return false;
  for (const std::string& path : expected) if (!g_graph_sessions.count(path)) return false;
  return true;
}

double ReplaceGraphSessions(const std::vector<std::string>& expected) {
  const auto started = Clock::now();
  if (!GraphSessionsMatch(expected)) {
    if (!g_graph_sessions.empty()) (void)CloseGraphSessions(g_resource_policy == "phase-switch");
    g_persist_graph_sessions = true;
    for (const std::string& path : expected) (void)InitializeGraphSession(path);
  }
  return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

std::size_t g_q56_lease_release_attempts = 0;
int g_q56_lease_last_rc = -1;

struct OutputLease {
  rknn_context context = 0;
  uint32_t count = 0;
  std::vector<rknn_output>* outputs = nullptr;
  bool active = false;
  int release_rc = -1;
  ~OutputLease() {
    if (active) {
      release_rc = rknn_outputs_release(context, count, outputs->data());
      if (std::getenv("BQ56_HEAD_SMALL_H0")) { ++g_q56_lease_release_attempts; g_q56_lease_last_rc = release_rc; }
      g_last_output_lease_unwind_rc = release_rc;
      if (g_bq54_mode == "HEAD_COMPARE" && !g_bq54_active_head_graph.empty())
        Bq54HeadApiEvidence("rknn_outputs_release_unwind", release_rc,
            "{\"output_count\":" + std::to_string(count) + "}");
      std::fprintf(stderr, "BQ4_RESOURCE_UNWIND owner=OutputLease api=rknn_outputs_release rc=%d count=%u\n",
                   release_rc, count);
    }
  }
  int Release() { if (!active) return release_rc; release_rc = rknn_outputs_release(context, count, outputs->data());
    if (std::getenv("BQ56_HEAD_SMALL_H0")) { ++g_q56_lease_release_attempts; g_q56_lease_last_rc = release_rc; }
    active = false; return release_rc; }
};

struct GraphResult {
  TensorMap outputs;
  std::string audit_json;
  double init_ms = 0.0, input_conversion_ms = 0.0, inputs_set_ms = 0.0, run_ms = 0.0;
  double outputs_get_ms = 0.0, output_copy_ms = 0.0, output_dump_ms = 0.0;
  double outputs_release_ms = 0.0, capture_ms = 0.0, total_ms = 0.0, phase_switch_ms = 0.0;
  uint64_t runtime_weight_bytes = 0, runtime_internal_bytes = 0, runtime_dma_bytes = 0;
  int inputs_set_rc = -1, run_rc = -1, outputs_get_rc = -1, outputs_release_rc = -1;
  int sdk_query_rc = -1, mem_query_rc = -1, destroy_rc = -1;
  int profile_query_rc = -1;
  std::size_t profile_bytes = 0;
  std::string profile_path;
  std::size_t fd_before = 0, fd_after = 0;
  bool all_finite = true;
  bool destroy_deferred = false;
  std::string api_version, driver_version, runtime_maps;
  std::vector<std::string> input_profile_rows;
  std::vector<std::vector<uint8_t>> replay_consumed_inputs;
  std::uintptr_t q56_output_pointer = 0;
  std::size_t q56_output_bytes = 0;
  std::vector<std::uint8_t> q56_raw_output;
};

std::size_t CurrentRssKiB();

std::string HeadFailureAttrJson(const rknn_tensor_attr& attr) {
  std::ostringstream out;
  out << "{\"name\":" << Quote(attr.name) << ",\"shape\":" << ShapeJson(AttrDims(attr))
      << ",\"type\":" << Quote(TypeName(attr.type)) << ",\"fmt\":" << static_cast<int>(attr.fmt)
      << ",\"n_elems\":" << attr.n_elems << ",\"size\":" << attr.size
      << ",\"size_with_stride\":" << attr.size_with_stride << ",\"w_stride\":" << attr.w_stride
      << ",\"h_stride\":" << attr.h_stride << '}';
  return out.str();
}

void CaptureQ55HeadFailure(const std::string& model_path, const std::string& stage, int failure_rc,
                           const TensorMap& logical_inputs,
                           const std::vector<rknn_tensor_attr>& input_attrs,
                           const std::vector<rknn_tensor_attr>& output_attrs,
                           const std::vector<std::vector<uint8_t>>& native_inputs,
                           const GraphResult& result) noexcept {
  if (model_path != g_bq54_active_head_graph || g_bq54_event_output_root.empty()) return;
  try {
    MakeDir(g_bq54_event_output_root);
    const std::size_t sequence = ++g_bq55_head_failure_sequence;
    std::string safe_stage = stage;
    for (char& ch : safe_stage)
      if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-')) ch = '_';
    std::ostringstream stem_builder;
    stem_builder << g_bq54_event_output_root << "/head_failure_" << sequence << '_' << safe_stage;
    const std::string stem = stem_builder.str();
    const auto input_it = logical_inputs.find("normalized_hidden");
    const bool have_fp32 = input_it != logical_inputs.end() && !input_it->second.is_integer &&
                           !input_it->second.f32.empty();
    if (have_fp32)
      WriteOwnedBytes(stem + "_normalized_hidden.f32le.bin", input_it->second.f32.data(),
                      input_it->second.f32.size() * sizeof(float));
    std::size_t hidden_index = input_attrs.size();
    for (std::size_t i = 0; i < input_attrs.size(); ++i)
      if (std::string(input_attrs[i].name) == "normalized_hidden") { hidden_index = i; break; }
    const bool have_native = hidden_index < native_inputs.size() && !native_inputs[hidden_index].empty();
    if (have_native)
      WriteOwnedBytes(stem + "_normalized_hidden_consumed.bin", native_inputs[hidden_index].data(),
                      native_inputs[hidden_index].size());
    const auto output_it = result.outputs.find("logits");
    const bool have_logits = output_it != result.outputs.end() && !output_it->second.f32.empty();
    if (have_logits)
      WriteOwnedBytes(stem + "_logits.f32le.bin", output_it->second.f32.data(),
                      output_it->second.f32.size() * sizeof(float));
    std::ostringstream attrs;
    attrs << "{\"inputs\":[";
    for (std::size_t i = 0; i < input_attrs.size(); ++i)
      attrs << (i ? "," : "") << HeadFailureAttrJson(input_attrs[i]);
    attrs << "],\"outputs\":[";
    for (std::size_t i = 0; i < output_attrs.size(); ++i)
      attrs << (i ? "," : "") << HeadFailureAttrJson(output_attrs[i]);
    attrs << "]}";
    const std::string fp32_path = have_fp32 ? stem + "_normalized_hidden.f32le.bin" : std::string();
    const std::string consumed_path = have_native ? stem + "_normalized_hidden_consumed.bin" : std::string();
    const std::string logits_path = have_logits ? stem + "_logits.f32le.bin" : std::string();
    std::size_t finite = 0, nan = 0, positive_inf = 0, negative_inf = 0;
    std::size_t first_nonfinite = static_cast<std::size_t>(-1);
    std::size_t top1_id = static_cast<std::size_t>(-1), top2_id = static_cast<std::size_t>(-1);
    float top1 = -std::numeric_limits<float>::infinity();
    float top2 = -std::numeric_limits<float>::infinity();
    if (have_logits) {
      for (std::size_t i = 0; i < output_it->second.f32.size(); ++i) {
        const float value = output_it->second.f32[i];
        if (std::isnan(value)) { ++nan; if (first_nonfinite == static_cast<std::size_t>(-1)) first_nonfinite = i; }
        else if (std::isinf(value)) {
          if (value > 0) ++positive_inf; else ++negative_inf;
          if (first_nonfinite == static_cast<std::size_t>(-1)) first_nonfinite = i;
        } else {
          ++finite;
          if (value > top1) { top2 = top1; top2_id = top1_id; top1 = value; top1_id = i; }
          else if (value > top2) { top2 = value; top2_id = i; }
        }
      }
    }
    const std::uint64_t monotonic_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
    std::ostringstream failure;
    failure << std::boolalpha << std::setprecision(12)
        << "{\"schema\":\"BQ55_HEAD_FAILURE_CAPTURE_V01\",\"event_id\":" << Quote(g_bq54_event_id)
        << ",\"mode\":" << Quote(g_bq54_mode) << ",\"stage\":" << Quote(stage)
        << ",\"failure_rc\":" << failure_rc << ",\"graph\":" << Quote(model_path)
        << ",\"graph_sha256\":" << Quote(adapter::sha256_file(model_path))
        << ",\"runtime_path\":" << Quote(RuntimeVersion()) << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
        << ",\"binary_sha256\":" << Quote(g_binary_sha) << ",\"pid\":" << ::getpid()
        << ",\"monotonic_ns\":" << monotonic_ns
        << ",\"sdk_version\":" << (result.api_version.empty() ? "null" : Quote(result.api_version))
        << ",\"driver_version\":" << (result.driver_version.empty() ? "null" : Quote(result.driver_version))
        << ",\"sdk_profiling_enabled\":" << g_collect_sdk_profile
        << ",\"timing_fastpath_enabled\":" << g_timing_fastpath
        << ",\"request_phase\":" << (g_bq54_request_phase.empty() ? "null" : Quote(g_bq54_request_phase))
        << ",\"request_index\":" << (g_bq54_request_index == static_cast<std::size_t>(-1)
             ? "null" : std::to_string(g_bq54_request_index))
        << ",\"prompt_case\":" << (g_bq54_request_prompt_case.empty() ? "null" : Quote(g_bq54_request_prompt_case))
        << ",\"head_call_attempt\":" << g_bq54_head_call_attempt_count
        << ",\"core_mask\":" << Quote(g_bq54_head_mask)
        << ",\"core_mask_setter_rc\":" << g_bq54_head_mask_rc
        << ",\"core_mask_setter_calls\":" << g_bq54_head_mask_calls
        << ",\"api_rc\":{\"inputs_set\":" << result.inputs_set_rc << ",\"run\":" << result.run_rc
        << ",\"outputs_get\":" << result.outputs_get_rc << ",\"outputs_release\":"
        << result.outputs_release_rc << ",\"sdk_query\":" << result.sdk_query_rc
        << ",\"mem_query\":" << result.mem_query_rc << '}'
        << ",\"resources\":{\"fd_count\":" << CountFds() << ",\"rss_kib\":" << CurrentRssKiB() << '}'
        << ",\"lease_state\":{\"outputs_get_succeeded\":" << (result.outputs_get_rc == RKNN_SUCC)
        << ",\"outputs_release_rc\":" << result.outputs_release_rc
        << ",\"copied_owned_output_available\":" << have_logits << '}'
        << ",\"tensor_attrs\":" << attrs.str()
        << ",\"normalized_hidden_fp32\":{\"available\":" << have_fp32;
    if (have_fp32)
      failure << ",\"count\":" << input_it->second.f32.size() << ",\"path\":" << Quote(fp32_path)
          << ",\"sha256\":" << Quote(adapter::sha256_file(fp32_path));
    failure << "},\"normalized_hidden_consumed\":{\"available\":" << have_native;
    if (have_native)
      failure << ",\"dtype\":\"" << (hidden_index < input_attrs.size() &&
          input_attrs[hidden_index].type == RKNN_TENSOR_FLOAT16 ? "FP16" : "queried_native")
          << "\",\"bytes\":" << native_inputs[hidden_index].size() << ",\"path\":" << Quote(consumed_path)
          << ",\"sha256\":" << Quote(adapter::sha256_file(consumed_path));
    failure << "},\"logits\":{\"available\":" << have_logits;
    if (have_logits)
      failure << ",\"count\":" << output_it->second.f32.size() << ",\"path\":" << Quote(logits_path)
          << ",\"sha256\":" << Quote(adapter::sha256_file(logits_path))
          << ",\"finite_count\":" << finite << ",\"nan_count\":" << nan
          << ",\"positive_inf_count\":" << positive_inf << ",\"negative_inf_count\":" << negative_inf
          << ",\"first_nonfinite_index\":" << (first_nonfinite == static_cast<std::size_t>(-1)
              ? "null" : std::to_string(first_nonfinite))
          << ",\"top1\":{\"id\":" << (top1_id == static_cast<std::size_t>(-1)
              ? "null" : std::to_string(top1_id)) << ",\"value\":"
          << (finite ? std::to_string(top1) : "null") << "},\"top2\":{\"id\":"
          << (top2_id == static_cast<std::size_t>(-1) ? "null" : std::to_string(top2_id))
          << ",\"value\":" << (finite > 1 ? std::to_string(top2) : "null") << '}';
    failure << "}}\n";
    WriteText(stem + ".json", failure.str());
    std::fprintf(stderr, "BQ55_HEAD_FAILURE event=%s mode=%s stage=%s rc=%d fp32=%d consumed=%d logits=%d evidence=%s.json\n",
        g_bq54_event_id.c_str(), g_bq54_mode.c_str(), stage.c_str(), failure_rc,
        have_fp32 ? 1 : 0, have_native ? 1 : 0, have_logits ? 1 : 0, stem.c_str());
  } catch (const std::exception& error) {
    std::fprintf(stderr, "BQ55_HEAD_FAILURE_CAPTURE_ERROR event=%s stage=%s error=%s\n",
        g_bq54_event_id.c_str(), stage.c_str(), error.what());
  } catch (...) {
    std::fprintf(stderr, "BQ55_HEAD_FAILURE_CAPTURE_ERROR event=%s stage=%s error=unknown\n",
        g_bq54_event_id.c_str(), stage.c_str());
  }
}

GraphResult RunGraph(const std::string& model_path, const std::string& audit_dir,
                     const TensorMap& logical_inputs, const std::map<std::string, std::vector<uint32_t>>& expected_outputs) {
  const bool component_profile = g_collect_profile;
  const auto total_start = component_profile ? Clock::now() : Clock::time_point{};
  const bool collect_diagnostics = !g_timing_fastpath && !g_profile_lite;
  const bool capture_artifacts = g_capture_artifacts && !audit_dir.empty();
  const double phase_switch_ms = g_resource_policy == "phase-switch" ?
      ReplaceGraphSessions(std::vector<std::string>{model_path}) : 0.0;
  GraphResult result; result.fd_before = collect_diagnostics ? CountFds() : 0;
  result.phase_switch_ms = phase_switch_ms;
  // Every resident or phase-switched Graph model was SHA-checked when its
  // Engine/codec was prepared, before the request parent starts.
  if (!g_timing_fastpath) VerifyGraphFile(model_path);
  ContextGuard context; context.fd_before = result.fd_before;
  std::vector<uint8_t> model;
  std::size_t model_bytes = 0;
  int rc = RKNN_SUCC;
  if (g_persist_graph_sessions) {
    result.init_ms = InitializeGraphSession(model_path);
    context.context = g_graph_sessions.at(model_path);
    context.initialized = false;
    model_bytes = g_graph_model_sizes.at(model_path);
    result.destroy_deferred = true;
  } else {
    model = ReadBytes(model_path);
    Require(!model.empty(), "empty RKNN graph: " + model_path);
    const auto init_start = Clock::now();
    rc = rknn_init(&context.context, const_cast<uint8_t*>(model.data()), static_cast<uint32_t>(model.size()),
                   g_collect_sdk_profile ? RKNN_FLAG_COLLECT_PERF_MASK : 0, nullptr);
    const auto init_end = Clock::now();
    if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph) {
      const std::vector<rknn_tensor_attr> no_attrs;
      const std::vector<std::vector<uint8_t>> no_native_inputs;
      CaptureQ55HeadFailure(model_path, "rknn_init", rc, logical_inputs,
                            no_attrs, no_attrs, no_native_inputs, result);
    }
    Require(rc == RKNN_SUCC, "rknn_init rc=" + std::to_string(rc) + " graph=" + model_path);
    context.initialized = true;
    ApplyQ54HeadCoreMask(context.context, model_path);
    result.init_ms = std::chrono::duration<double, std::milli>(init_end - init_start).count();
    model_bytes = model.size();
  }
  if (g_fault_point == "after_init" &&
      (g_fault_graph_contains.empty() || model_path.find(g_fault_graph_contains) != std::string::npos)) {
    std::fprintf(stderr,
        "BQ46_FAULT_SITE point=after_init graph=%s api_rc_init=%d io_query=NOT_CALLED inputs_set=NOT_CALLED run=NOT_CALLED outputs_get=NOT_CALLED fd_at_site=%zu\n",
        model_path.c_str(), rc, CountFds());
    throw std::runtime_error("BQ4_INJECTED_AFTER_INIT graph=" + model_path);
  }
  const GraphCodec* codec = nullptr;
  if ((g_timing_fastpath || g_profile_lite) && g_graph_codecs.count(model_path))
    codec = &g_graph_codecs.at(model_path);
  rknn_input_output_num io{};
  if (codec) io = codec->io;
  else {
    rc = rknn_query(context.context, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
    if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph) {
      const std::vector<rknn_tensor_attr> no_attrs;
      const std::vector<std::vector<uint8_t>> no_native_inputs;
      CaptureQ55HeadFailure(model_path, "query_in_out_num", rc, logical_inputs,
                            no_attrs, no_attrs, no_native_inputs, result);
    }
    Require(rc == RKNN_SUCC, "query IN_OUT_NUM rc=" + std::to_string(rc));
  }
  const bool q58_head_codec = bq58::hotpath_lean && codec && model_path == g_bq54_active_head_graph;
  if (q58_head_codec) Require(codec->bq58_head_validated && codec->bq58_generation == bq58::engine_generation &&
      codec->bq58_context == context.context, "BQ58 stale or wrong-owner head codec");
  std::vector<rknn_tensor_attr> input_owned = q58_head_codec ? std::vector<rknn_tensor_attr>{} :
      codec ? codec->input_attrs : std::vector<rknn_tensor_attr>(io.n_input);
  std::vector<rknn_tensor_attr> output_owned = q58_head_codec ? std::vector<rknn_tensor_attr>{} :
      codec ? codec->output_attrs : std::vector<rknn_tensor_attr>(io.n_output);
  const auto& input_attrs = q58_head_codec ? codec->input_attrs : input_owned;
  const auto& output_attrs = q58_head_codec ? codec->output_attrs : output_owned;
  const bool optimize_gdn_pack = model_path.find("L0_GDN_D1_B1.rknn") != std::string::npos &&
                                 g_gdn_pack_mode != "LEGACY";
  const bool optimize_head_workspace = bq58::pack_head_workspace && model_path == g_bq54_active_head_graph;
  if (optimize_head_workspace && !g_bq58_head_workspace) throw std::logic_error("BQ58 head workspace owner absent");
  GdnGraphInputWorkspace* workspace = optimize_head_workspace ? g_bq58_head_workspace :
      optimize_gdn_pack ? &g_gdn_graph_input_workspaces[model_path] : nullptr;
  std::vector<std::vector<uint8_t>> local_native_inputs;
  std::vector<std::vector<uint8_t>>& native_inputs = workspace ? workspace->native_bytes : local_native_inputs;
  native_inputs.resize(io.n_input);
  if (workspace) workspace->transposed_float.resize(io.n_input);
  std::vector<rknn_input> inputs(io.n_input);
  const bool q58_diagnostics_streams = !bq58::hotpath_lean || collect_diagnostics;
  Bq58ConditionalOstream attr_json(q58_diagnostics_streams), input_json(q58_diagnostics_streams), output_json(q58_diagnostics_streams);
  if (capture_artifacts) MakeDir(audit_dir);
  if (collect_diagnostics) { attr_json << "{\"inputs\":["; input_json << '['; }
  for (uint32_t i = 0; i < io.n_input; ++i) {
    if (!codec) {
      input_owned[i] = {}; input_owned[i].index = i;
      rc = rknn_query(context.context, RKNN_QUERY_INPUT_ATTR, &input_owned[i], sizeof(input_owned[i]));
      if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
        CaptureQ55HeadFailure(model_path, "query_input_attr", rc, logical_inputs,
                              input_attrs, output_attrs, native_inputs, result);
      Require(rc == RKNN_SUCC, "query INPUT_ATTR rc=" + std::to_string(rc));
    }
    const std::string name(input_attrs[i].name);
    const auto found = logical_inputs.find(name);
    BQ58_LAZY_REQUIRE(found != logical_inputs.end(), "no explicit input binding for graph tensor " + name);
    const Tensor& source = found->second;
    const std::vector<uint32_t> attr_dims = q58_head_codec ? std::vector<uint32_t>{} : AttrDims(input_attrs[i]);
    const bool nhwc = !q58_head_codec && !source.is_integer && IsNhwc(source.shape, attr_dims);
    BQ58_LAZY_REQUIRE(q58_head_codec ? (!source.is_integer && source.shape.size()==2 && source.shape[0]==1 && source.shape[1]==1024) : (attr_dims == source.shape || nhwc),
        "input shape mismatch name=" + name + " actual=" + AttrShape(input_attrs[i]) + " logical=" + ShapeJson(source.shape));
    const std::size_t elements = Numel(source.shape);
    BQ58_LAZY_REQUIRE(input_attrs[i].n_elems == elements, "input n_elems mismatch name=" + name);
    const std::size_t elem_bytes = TypeBytes(input_attrs[i].type);
    Require(input_attrs[i].size == elements * elem_bytes,
            "input size/stride contract requires explicit padding support name=" + name +
            " size=" + std::to_string(input_attrs[i].size) + " compact=" + std::to_string(elements * elem_bytes));
    const auto conversion_started = component_profile ? Clock::now() : Clock::time_point{};
    std::vector<uint8_t>& bytes = native_inputs[i];
    if (optimize_head_workspace && bytes.capacity() < elements * elem_bytes)
      throw std::invalid_argument("BQ58 head workspace capacity exceeded");
    bytes.resize(elements * elem_bytes);
    if (source.is_integer) {
      Require(input_attrs[i].type == RKNN_TENSOR_INT64 || input_attrs[i].type == RKNN_TENSOR_INT32,
              "unsupported integer input dtype " + TypeName(input_attrs[i].type));
      Require(source.i64.size() == elements, "integer input source size mismatch");
      for (std::size_t j = 0; j < elements; ++j) {
        if (input_attrs[i].type == RKNN_TENSOR_INT64) std::memcpy(bytes.data() + j * 8, &source.i64[j], 8);
        else {
          Require(source.i64[j] >= INT32_MIN && source.i64[j] <= INT32_MAX, "integer input exceeds int32 range");
          const int32_t value = static_cast<int32_t>(source.i64[j]); std::memcpy(bytes.data() + j * 4, &value, 4);
        }
      }
    } else {
      Require(input_attrs[i].type == RKNN_TENSOR_FLOAT32 || input_attrs[i].type == RKNN_TENSOR_FLOAT16,
              "unsupported float input dtype " + TypeName(input_attrs[i].type));
      const bool head_fused = bq58::pack_head_fuse && model_path == g_bq54_active_head_graph &&
          input_attrs[i].type == RKNN_TENSOR_FLOAT16 && !nhwc;
      if (!head_fused) for (float value : source.f32)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite logical input " + name);
      if (head_fused) {
        if (!bq58::PackInput(source.f32.data(), reinterpret_cast<std::uint16_t*>(bytes.data()), elements, false))
          throw std::runtime_error("BQ58 head input nonfinite or FP16 overflow");
      } else if (optimize_gdn_pack && g_gdn_pack_mode == "FUSED") {
        if (input_attrs[i].type == RKNN_TENSOR_FLOAT32) {
          if (!nhwc) std::memcpy(bytes.data(), source.f32.data(), bytes.size());
          else {
            const uint32_t n = source.shape[0], c = source.shape[1], h = source.shape[2], w = source.shape[3];
            const float* src = source.f32.data(); float* dst = reinterpret_cast<float*>(bytes.data());
            for (uint32_t b = 0; b < n; ++b) for (uint32_t ch = 0; ch < c; ++ch)
              for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
                const std::size_t si = ((static_cast<std::size_t>(b) * c + ch) * h + y) * w + x;
                const std::size_t di = ((static_cast<std::size_t>(b) * h + y) * w + x) * c + ch;
                dst[di] = src[si];
              }
          }
        } else {
          uint16_t* dst = reinterpret_cast<uint16_t*>(bytes.data());
          if (!nhwc) {
            for (std::size_t j = 0; j < elements; ++j) dst[j] = b3::float_to_half(source.f32[j]);
          } else {
            const uint32_t n = source.shape[0], c = source.shape[1], h = source.shape[2], w = source.shape[3];
            for (uint32_t b = 0; b < n; ++b) for (uint32_t ch = 0; ch < c; ++ch)
              for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
                const std::size_t si = ((static_cast<std::size_t>(b) * c + ch) * h + y) * w + x;
                const std::size_t di = ((static_cast<std::size_t>(b) * h + y) * w + x) * c + ch;
                dst[di] = b3::float_to_half(source.f32[si]);
              }
          }
        }
      } else {
        std::vector<float> local_consumed;
        const std::vector<float>* consumed = &source.f32;
        if (nhwc) {
          if (optimize_gdn_pack && g_gdn_pack_mode == "REUSE") {
            std::vector<float>& reusable = workspace->transposed_float[i];
            TransposeNchwToNhwcInto(source.f32, source.shape, &reusable);
            consumed = &reusable;
          } else {
            local_consumed = TransposeNchwToNhwc(source.f32, source.shape);
            consumed = &local_consumed;
          }
        }
        if (input_attrs[i].type == RKNN_TENSOR_FLOAT32)
          std::memcpy(bytes.data(), consumed->data(), bytes.size());
        else {
          uint16_t* destination = reinterpret_cast<uint16_t*>(bytes.data());
          for (std::size_t j = 0; j < elements; ++j) destination[j] = b3::float_to_half((*consumed)[j]);
        }
      }
    }
    const double conversion_ms = component_profile ?
        std::chrono::duration<double, std::milli>(Clock::now() - conversion_started).count() : 0.0;
    result.input_conversion_ms += conversion_ms;
    if (g_collect_profile) {
      std::ostringstream profile;
      profile << std::setprecision(12) << "{\"name\":" << Quote(name)
              << ",\"logical_shape\":" << ShapeJson(source.shape)
              << ",\"queried_shape\":" << AttrShape(input_attrs[i])
              << ",\"dtype\":" << Quote(TypeName(input_attrs[i].type))
              << ",\"axes\":" << Quote(nhwc ? "NCHW_to_NHWC transpose" : "identity")
              << ",\"source_bytes\":" << elements * (source.is_integer ? sizeof(int64_t) : sizeof(float))
              << ",\"consumed_bytes\":" << bytes.size()
              << ",\"gdn_pack_mode\":" << Quote(optimize_gdn_pack ? g_gdn_pack_mode : "LEGACY")
              << ",\"conversion_ms\":" << conversion_ms << '}';
      result.input_profile_rows.push_back(profile.str());
    }
    const std::string raw_path = (!bq58::hotpath_lean || capture_artifacts) ? audit_dir + "/logical_input_" + std::to_string(i) + ".bin" : std::string();
    const std::string consumed_path = (!bq58::hotpath_lean || capture_artifacts) ? audit_dir + "/consumed_input_" + std::to_string(i) + ".bin" : std::string();
    if (capture_artifacts) {
      WriteBytes(raw_path, source.is_integer ? static_cast<const void*>(source.i64.data()) : static_cast<const void*>(source.f32.data()), elements * (source.is_integer ? sizeof(int64_t) : sizeof(float)));
      WriteBytes(consumed_path, bytes.data(), bytes.size());
    }
    inputs[i] = {}; inputs[i].index = i; inputs[i].buf = native_inputs[i].data();
    inputs[i].size = static_cast<uint32_t>(native_inputs[i].size()); inputs[i].pass_through = 0;
    inputs[i].type = input_attrs[i].type; inputs[i].fmt = input_attrs[i].fmt;
    if (collect_diagnostics) {
      if (i) { attr_json << ','; input_json << ','; }
      attr_json << "{\"name\":" << Quote(name) << ",\"shape\":" << AttrShape(input_attrs[i])
                << ",\"type\":" << Quote(TypeName(input_attrs[i].type)) << ",\"size\":" << input_attrs[i].size
                << ",\"size_with_stride\":" << input_attrs[i].size_with_stride << '}';
      input_json << "{\"name\":" << Quote(name) << ",\"logical_shape\":" << ShapeJson(source.shape)
                 << ",\"queried_shape\":" << AttrShape(input_attrs[i]) << ",\"source_bytes\":"
                 << elements * (source.is_integer ? sizeof(int64_t) : sizeof(float)) << ",\"consumed_bytes\":"
                 << native_inputs[i].size() << ",\"layout\":"
                 << Quote(nhwc ? "NCHW_to_NHWC transpose" : "identity");
      if (capture_artifacts) input_json << ",\"source_path\":" << Quote(raw_path)
          << ",\"consumed_path\":" << Quote(consumed_path)
          << ",\"source_sha256\":" << Quote(adapter::sha256_file(raw_path))
          << ",\"consumed_sha256\":" << Quote(adapter::sha256_file(consumed_path));
      input_json << '}';
    }
  }
  if (collect_diagnostics) { input_json << ']'; attr_json << "],\"outputs\":["; output_json << '['; }
  if (g_bq55_capture_replay_io && model_path == g_bq54_active_head_graph)
    result.replay_consumed_inputs = native_inputs;
  Require(io.n_output == expected_outputs.size(), "output arity differs from graph contract");
  if (codec) {
    result.sdk_query_rc = codec->sdk_query_rc; result.mem_query_rc = codec->mem_query_rc;
    result.api_version = codec->api_version; result.driver_version = codec->driver_version;
    result.runtime_weight_bytes = codec->weight_bytes; result.runtime_internal_bytes = codec->internal_bytes;
    result.runtime_dma_bytes = codec->dma_bytes;
  } else {
    rknn_sdk_version sdk{}; result.sdk_query_rc = rknn_query(context.context, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk));
    rknn_mem_size mem{}; result.mem_query_rc = rknn_query(context.context, RKNN_QUERY_MEM_SIZE, &mem, sizeof(mem));
    if (result.sdk_query_rc == RKNN_SUCC) { result.api_version = sdk.api_version; result.driver_version = sdk.drv_version; }
    if (result.mem_query_rc == RKNN_SUCC) { result.runtime_weight_bytes = mem.total_weight_size; result.runtime_internal_bytes = mem.total_internal_size; result.runtime_dma_bytes = mem.total_dma_allocated_size; }
  }
  for (uint32_t i = 0; i < io.n_output; ++i) {
    if (!codec) {
      output_owned[i] = {}; output_owned[i].index = i;
      rc = rknn_query(context.context, RKNN_QUERY_OUTPUT_ATTR, &output_owned[i], sizeof(output_owned[i]));
      if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
        CaptureQ55HeadFailure(model_path, "query_output_attr", rc, logical_inputs,
                              input_attrs, output_attrs, native_inputs, result);
      Require(rc == RKNN_SUCC, "query OUTPUT_ATTR rc=" + std::to_string(rc));
    }
    const std::string name(output_attrs[i].name);
    const auto expected = expected_outputs.find(name);
    BQ58_LAZY_REQUIRE(expected != expected_outputs.end(), "unbound output tensor " + name);
    const std::vector<uint32_t> dims = q58_head_codec ? std::vector<uint32_t>{} : AttrDims(output_attrs[i]);
    const bool nhwc = !q58_head_codec && IsNhwc(expected->second, dims);
    BQ58_LAZY_REQUIRE(q58_head_codec ? (expected->second.size()==2 && expected->second[0]==1 && expected->second[1]==248320) : (dims == expected->second || nhwc),
        "output shape mismatch " + name + " queried=" + AttrShape(output_attrs[i]) + " expected=" + ShapeJson(expected->second));
    BQ58_LAZY_REQUIRE(output_attrs[i].n_elems == Numel(expected->second), "output element count mismatch " + name);
    if (collect_diagnostics) {
      if (i) attr_json << ',';
      attr_json << "{\"name\":" << Quote(name) << ",\"shape\":" << AttrShape(output_attrs[i])
                << ",\"type\":" << Quote(TypeName(output_attrs[i].type)) << ",\"size\":" << output_attrs[i].size
                << ",\"size_with_stride\":" << output_attrs[i].size_with_stride << '}';
    }
  }
  if (collect_diagnostics) attr_json << "]}";
  const auto set_start = component_profile ? Clock::now() : Clock::time_point{};
  { bq57profile::Scope scope("head_inputs_set",-1,-1); rc = rknn_inputs_set(context.context, io.n_input, inputs.data()); }
  const auto set_end = component_profile ? Clock::now() : Clock::time_point{}; result.inputs_set_rc = rc;
  if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
    CaptureQ55HeadFailure(model_path, "rknn_inputs_set", rc, logical_inputs,
                          input_attrs, output_attrs, native_inputs, result);
  if (model_path == g_bq54_active_head_graph &&
      (g_bq57_head_diag_policy == "INHERITED_SHA" ||
       (g_bq54_mode == "HEAD_COMPARE" && !g_bq54_head_compare_root.empty()))) {
    g_bq57_head_request_sha_calls += 2;
    Bq54HeadApiEvidence("rknn_inputs_set", rc,
        "{\"logical_input_sha256\":" + Quote(HashBufferSha256(
            logical_inputs.at("normalized_hidden").f32.data(),
            logical_inputs.at("normalized_hidden").f32.size() * sizeof(float))) +
        ",\"consumed_input_bytes\":" + std::to_string(native_inputs.front().size()) +
        ",\"consumed_input_sha256\":" + Quote(HashBufferSha256(
            native_inputs.front().data(), native_inputs.front().size())) + "}");
  }
  BQ58_LAZY_REQUIRE(rc == RKNN_SUCC, "rknn_inputs_set rc=" + std::to_string(rc));
  result.inputs_set_ms = component_profile ? std::chrono::duration<double, std::milli>(set_end - set_start).count() : 0.0;
  const auto run_start = component_profile ? Clock::now() : Clock::time_point{};
  { bq57profile::Scope scope("head_run",-1,-1); rc = rknn_run(context.context, nullptr); }
  const auto run_end = component_profile ? Clock::now() : Clock::time_point{};
  result.run_rc = rc;
  if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
    CaptureQ55HeadFailure(model_path, "rknn_run", rc, logical_inputs,
                          input_attrs, output_attrs, native_inputs, result);
  if (model_path == g_bq54_active_head_graph && (!bq58::hotpath_lean || (g_bq54_mode == "HEAD_COMPARE" && !g_bq54_head_compare_root.empty())))
    Bq54HeadApiEvidence("rknn_run", rc, "{\"graph\":" + Quote(model_path) + "}");
  BQ58_LAZY_REQUIRE(rc == RKNN_SUCC, "rknn_run rc=" + std::to_string(rc));
  result.run_ms = component_profile ? std::chrono::duration<double, std::milli>(run_end - run_start).count() : 0.0;
  const char* q56_head_output_env = std::getenv("BQ56_HEAD_OUTPUT_MODE");
  const std::string q56_head_output = q56_head_output_env ? q56_head_output_env : "SDK_F32";
  Require(q56_head_output == "SDK_F32" || q56_head_output == "RAW_F16",
          "BQ56_HEAD_OUTPUT_MODE must be SDK_F32 or RAW_F16");
  const bool q56_raw_head = q56_head_output == "RAW_F16" && model_path == g_bq54_active_head_graph;
  if (q56_raw_head) {
    Require(g_bq54_mode == "HEAD_REPLAY" && io.n_input == 1 && io.n_output == 1 &&
                input_attrs[0].type == RKNN_TENSOR_FLOAT16 && input_attrs[0].n_elems == 1024 &&
                input_attrs[0].size == 2048 && input_attrs[0].size_with_stride == 2048 &&
                output_attrs[0].type == RKNN_TENSOR_FLOAT16 &&
                output_attrs[0].n_elems == 248320 && output_attrs[0].size == 496640 &&
                output_attrs[0].size_with_stride == 496640,
            "BQ56 RAW_F16 head is restricted to replay with the frozen ordinary-IO tensor contract");
  }
  std::vector<rknn_output> outputs(io.n_output);
  for (uint32_t i = 0; i < io.n_output; ++i) { outputs[i] = {}; outputs[i].index = i; outputs[i].want_float = q56_raw_head ? 0 : 1; }
  const auto capture_start = component_profile ? Clock::now() : Clock::time_point{};
  const auto outputs_get_start = component_profile ? Clock::now() : Clock::time_point{};
  { bq57profile::Scope scope("head_outputs_get",-1,-1); rc = rknn_outputs_get(context.context, io.n_output, outputs.data(), nullptr); }
  const auto outputs_get_end = component_profile ? Clock::now() : Clock::time_point{};
  result.outputs_get_ms = component_profile ? std::chrono::duration<double, std::milli>(outputs_get_end - outputs_get_start).count() : 0.0;
  result.outputs_get_rc = rc;
  if (rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
    CaptureQ55HeadFailure(model_path, "rknn_outputs_get", rc, logical_inputs,
                          input_attrs, output_attrs, native_inputs, result);
  if (model_path == g_bq54_active_head_graph && (!bq58::hotpath_lean || (g_bq54_mode == "HEAD_COMPARE" && !g_bq54_head_compare_root.empty())))
    Bq54HeadApiEvidence("rknn_outputs_get", rc,
        "{\"output_count\":" + std::to_string(io.n_output) + "}");
  BQ58_LAZY_REQUIRE(rc == RKNN_SUCC, "rknn_outputs_get rc=" + std::to_string(rc));
  OutputLease lease{context.context, io.n_output, &outputs, true};
  const char* q56_head_fault = std::getenv("BQ56_HEAD_FAULT_SITE");
  if (q56_head_fault && std::string(q56_head_fault) == "AFTER_GET_BEFORE_COPY" &&
      std::getenv("BQ56_HEAD_SMALL_H0") && model_path == g_bq54_active_head_graph)
    throw std::runtime_error("BQ56_INJECTED_HEAD_AFTER_GET_BEFORE_COPY");
  if (g_fault_point == "after_outputs_get" &&
      (g_fault_graph_contains.empty() || model_path.find(g_fault_graph_contains) != std::string::npos)) {
    std::fprintf(stderr,
        "BQ46_FAULT_SITE point=after_outputs_get graph=%s api_rc_inputs_set=%d api_rc_run=%d api_rc_outputs_get=%d fd_at_site=%zu\n",
        model_path.c_str(), result.inputs_set_rc, result.run_rc, result.outputs_get_rc, CountFds());
    throw std::runtime_error("BQ4_INJECTED_AFTER_OUTPUTS_GET graph=" + model_path);
  }
  std::size_t index = 0;
  bool first_output = true;
  Bq58ConditionalOstream head_output_stats(!bq58::hotpath_lean || g_bq54_mode == "HEAD_COMPARE");
  head_output_stats << '[';
  bool first_head_output = true;
  for (const auto& pair : expected_outputs) {
    const auto output_copy_start = component_profile ? Clock::now() : Clock::time_point{};
    // output order is queried order, so find the logical shape by the actual name.
    const rknn_tensor_attr* attr = nullptr;
    for (uint32_t i = 0; i < io.n_output; ++i) if (pair.first == output_attrs[i].name) { attr = &output_attrs[i]; index = i; break; }
    BQ58_LAZY_REQUIRE(attr != nullptr && outputs[index].buf != nullptr, "missing output buffer for " + pair.first);
    const std::size_t count = Numel(pair.second);
    if (model_path == g_bq54_active_head_graph && std::getenv("BQ56_HEAD_SMALL_H0")) {
      result.q56_output_pointer = reinterpret_cast<std::uintptr_t>(outputs[index].buf);
      result.q56_output_bytes = outputs[index].size;
    }
    std::vector<float> values;
    if (q56_raw_head) {
      Require(count == 248320 && outputs[index].size == count * sizeof(std::uint16_t),
              "BQ56 RAW_F16 returned byte count mismatch");
      std::vector<std::uint16_t> owned(count);
      std::memcpy(owned.data(), outputs[index].buf, count * sizeof(std::uint16_t));
      if (std::getenv("BQ56_HEAD_SMALL_H0")) {
        result.q56_raw_output.resize(count*sizeof(std::uint16_t));
        std::memcpy(result.q56_raw_output.data(), owned.data(), result.q56_raw_output.size());
      }
      const int release_rc = lease.Release();
      Require(release_rc == RKNN_SUCC, "BQ56 RAW_F16 output release failed");
      if (q56_head_fault && std::string(q56_head_fault) == "AFTER_COPY_BEFORE_EXPAND" &&
          std::getenv("BQ56_HEAD_SMALL_H0"))
        throw std::runtime_error("BQ56_INJECTED_HEAD_AFTER_COPY_BEFORE_EXPAND");
      values.resize(count);
      for (std::size_t i = 0; i < count; ++i) values[i] = b3::half_to_float(owned[i]);
    } else {
      BQ58_LAZY_REQUIRE(outputs[index].size == count * sizeof(float), "want_float output bytes mismatch " + pair.first);
      const float* raw = static_cast<const float*>(outputs[index].buf);
      values.assign(raw, raw + count);
    }
    for (float value : values) if (!std::isfinite(value)) result.all_finite = false;
    if (!q58_head_codec && IsNhwc(pair.second, AttrDims(*attr))) values = TransposeNhwcToNchw(values, pair.second);
    const std::string output_path = (!bq58::hotpath_lean || capture_artifacts) ? audit_dir + "/canonical_output_" + std::to_string(index) + ".f32le.bin" : std::string();
    if (capture_artifacts) {
      const auto dump_start = component_profile ? Clock::now() : Clock::time_point{};
      WriteBytes(output_path, values.data(), values.size() * sizeof(float));
      if (component_profile)
        result.output_dump_ms += std::chrono::duration<double, std::milli>(Clock::now() - dump_start).count();
    }
    if (g_bq54_mode == "HEAD_COMPARE" && model_path == g_bq54_active_head_graph) {
      std::size_t nan_count = 0, inf_count = 0, finite_count = 0;
      std::size_t first_nonfinite = static_cast<std::size_t>(-1);
      float minimum = std::numeric_limits<float>::infinity();
      float maximum = -std::numeric_limits<float>::infinity();
      for (std::size_t j = 0; j < values.size(); ++j) {
        const float value = values[j];
        if (std::isnan(value)) ++nan_count;
        else if (std::isinf(value)) ++inf_count;
        else { ++finite_count; minimum = std::min(minimum, value); maximum = std::max(maximum, value); }
        if (!std::isfinite(value) && first_nonfinite == static_cast<std::size_t>(-1)) first_nonfinite = j;
      }
      head_output_stats << (first_head_output ? "" : ",")
          << "{\"name\":" << Quote(pair.first) << ",\"elements\":" << values.size()
          << ",\"finite_count\":" << finite_count << ",\"nan_count\":" << nan_count
          << ",\"inf_count\":" << inf_count << ",\"first_nonfinite_index\":"
          << (first_nonfinite == static_cast<std::size_t>(-1) ? "null" : std::to_string(first_nonfinite))
          << ",\"min_finite\":" << (finite_count ? std::to_string(minimum) : "null")
          << ",\"max_finite\":" << (finite_count ? std::to_string(maximum) : "null")
          << ",\"logits_sha256\":" << Quote(HashBufferSha256(values.data(), values.size() * sizeof(float)))
          << ",\"output_path\":" << (capture_artifacts ? Quote(output_path) : "null")
          << ",\"output_file_sha256\":" << (capture_artifacts ? Quote(adapter::sha256_file(output_path)) : "null")
          << ",\"copied_before_outputs_release\":true}"
          ;
      first_head_output = false;
    }
    if (component_profile)
      result.output_copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - output_copy_start).count();
    if (collect_diagnostics) {
      if (!first_output) output_json << ',';
      first_output = false;
      output_json << "{\"name\":" << Quote(pair.first) << ",\"logical_shape\":" << ShapeJson(pair.second)
                  << ",\"queried_shape\":" << AttrShape(*attr) << ",\"returned_bytes\":" << outputs[index].size;
      if (capture_artifacts) output_json << ",\"canonical_path\":" << Quote(output_path);
      output_json << '}';
    }
    if (bq58::pack_head_move && model_path == g_bq54_active_head_graph)
      result.outputs.emplace(pair.first, FloatTensor(pair.second, std::move(values)));
    else result.outputs.emplace(pair.first, FloatTensor(pair.second, values));
  }
  head_output_stats << ']';
  if (g_bq54_mode == "HEAD_COMPARE" && model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("output_copied_before_release", RKNN_SUCC,
        "{\"outputs\":" + head_output_stats.str() + "}");
  if (collect_diagnostics) output_json << ']';
  const bool query_sdk_profile = g_collect_sdk_profile &&
      (g_bq54_mode != "HEAD_DETAIL" ||
       (g_bq54_head_detail_query_enabled && model_path == g_bq54_active_head_graph));
  if (query_sdk_profile) {
    rknn_perf_detail detail{};
    result.profile_query_rc = rknn_query(context.context, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail));
    if (g_bq54_mode == "HEAD_DETAIL") g_bq54_head_detail_query_rc = result.profile_query_rc;
    if (g_bq54_mode == "HEAD_COMPARE" && model_path == g_bq54_active_head_graph)
      Bq54HeadApiEvidence("rknn_query(PERF_DETAIL)", result.profile_query_rc,
          "{\"data_len\":" + std::to_string(detail.data_len) +
          ",\"data_present\":" + (detail.perf_data ? std::string("true") : std::string("false")) + "}");
    if (result.profile_query_rc == RKNN_SUCC && detail.perf_data && detail.data_len > 0) {
      result.profile_bytes = static_cast<std::size_t>(detail.data_len);
      result.profile_path = audit_dir + "/rknn_perf_detail.txt";
      WriteText(result.profile_path, std::string(detail.perf_data, static_cast<std::size_t>(detail.data_len)));
      if (g_bq54_mode == "HEAD_DETAIL") {
        g_bq54_head_detail_bytes = result.profile_bytes;
        g_bq54_head_detail_path = result.profile_path;
      }
    }
  }
  const auto capture_end = component_profile ? Clock::now() : Clock::time_point{};
  result.capture_ms = component_profile ? std::chrono::duration<double, std::milli>(capture_end - capture_start).count() : 0.0;
  const auto outputs_release_start = component_profile ? Clock::now() : Clock::time_point{};
  { bq57profile::Scope scope("head_outputs_release",-1,-1); result.outputs_release_rc = lease.Release(); }
  if (model_path == g_bq54_active_head_graph && (!bq58::hotpath_lean || (g_bq54_mode == "HEAD_COMPARE" && !g_bq54_head_compare_root.empty())))
    Bq54HeadApiEvidence("rknn_outputs_release", result.outputs_release_rc,
        "{\"output_count\":" + std::to_string(io.n_output) + "}");
  result.outputs_release_ms = component_profile ?
      std::chrono::duration<double, std::milli>(Clock::now() - outputs_release_start).count() : 0.0;
  if (result.outputs_release_rc != RKNN_SUCC && model_path == g_bq54_active_head_graph)
    CaptureQ55HeadFailure(model_path, "rknn_outputs_release", result.outputs_release_rc,
                          logical_inputs, input_attrs, output_attrs, native_inputs, result);
  BQ58_LAZY_REQUIRE(result.outputs_release_rc == RKNN_SUCC, "rknn_outputs_release rc=" + std::to_string(result.outputs_release_rc));
  if (g_bq54_mode == "HEAD_COMPARE" && model_path == g_bq54_active_head_graph)
    Bq54HeadApiEvidence("original_finite_output_guard", result.all_finite ? RKNN_SUCC : -998,
        std::string("{\"all_finite\":") + (result.all_finite ? "true" : "false") + "}");
  if (collect_diagnostics) result.runtime_maps = RuntimeMaps();
  result.total_ms = component_profile ?
      std::chrono::duration<double, std::milli>(Clock::now() - total_start).count() : 0.0;
  if (g_persist_graph_sessions) {
    result.destroy_rc = -1;
  } else {
    result.destroy_rc = rknn_destroy(context.context); context.initialized = false;
    if (model_path == g_bq54_active_head_graph)
      Bq54HeadApiEvidence("rknn_destroy", result.destroy_rc, "{\"graph\":" + Quote(model_path) + "}");
    Require(result.destroy_rc == RKNN_SUCC, "rknn_destroy rc=" + std::to_string(result.destroy_rc));
  }
  result.fd_after = collect_diagnostics ? CountFds() : 0;
  if (collect_diagnostics) {
  std::ostringstream report; report << std::setprecision(12)
      << "{\"graph\":" << Quote(model_path) << ",\"model_bytes\":" << model_bytes
      << ",\"pid\":" << ::getpid() << ",\"tensor_attrs\":" << attr_json.str()
      << ",\"input_consumption\":" << input_json.str() << ",\"output_capture\":" << output_json.str()
      << ",\"api_rc\":{\"inputs_set\":" << result.inputs_set_rc << ",\"run\":" << result.run_rc
      << ",\"outputs_get\":" << result.outputs_get_rc << ",\"outputs_release\":" << result.outputs_release_rc
      << ",\"sdk_query\":" << result.sdk_query_rc << ",\"mem_query\":" << result.mem_query_rc
      << ",\"destroy\":" << result.destroy_rc << "},\"runtime\":{\"api_version\":" << Quote(result.api_version)
      << ",\"driver_version\":" << Quote(result.driver_version) << ",\"weight_bytes\":" << result.runtime_weight_bytes
      << ",\"internal_bytes\":" << result.runtime_internal_bytes << ",\"dma_bytes\":" << result.runtime_dma_bytes
      << ",\"expected_runtime_path\":" << Quote(RuntimeVersion())
      << ",\"expected_runtime_sha256\":" << Quote(g_runtime_sha)
      << ",\"maps\":" << Quote(result.runtime_maps) << "},\"fd_count_before\":" << result.fd_before
      << ",\"fd_count_after_call\":" << result.fd_after << ",\"destroy_deferred_to_engine_close\":"
      << (result.destroy_deferred ? "true" : "false") << ",\"all_finite\":" << (result.all_finite ? "true" : "false")
      << ",\"profile\":{\"enabled\":" << (g_collect_sdk_profile ? "true" : "false")
      << ",\"query_rc\":" << result.profile_query_rc << ",\"bytes\":" << result.profile_bytes
      << ",\"path\":" << (result.profile_path.empty() ? "null" : Quote(result.profile_path)) << '}'
      << ",\"timing_ms\":{\"init\":" << result.init_ms
      << ",\"input_conversion_total\":" << result.input_conversion_ms
      << ",\"inputs_set\":" << result.inputs_set_ms << ",\"run_api\":" << result.run_ms
      << ",\"outputs_get_api\":" << result.outputs_get_ms << ",\"output_copy_and_layout\":" << result.output_copy_ms
      << ",\"output_dump\":" << result.output_dump_ms
      << ",\"outputs_release_api\":" << result.outputs_release_ms
      << ",\"capture_parent\":" << result.capture_ms << ",\"phase_switch_total\":" << result.phase_switch_ms
      << ",\"graph_call_total\":" << result.total_ms
      << "},\"input_profile\":[";
  for (std::size_t i = 0; i < result.input_profile_rows.size(); ++i)
    report << (i ? "," : "") << result.input_profile_rows[i];
  report << "]}";
  result.audit_json = report.str();
  if (capture_artifacts) WriteText(audit_dir + "/graph_audit.json", result.audit_json + "\n");
  }
  if (!result.all_finite && model_path == g_bq54_active_head_graph)
    CaptureQ55HeadFailure(model_path, "nonfinite_output", -998, logical_inputs,
                          input_attrs, output_attrs, native_inputs, result);
  if (result.all_finite && model_path == g_bq54_active_head_graph &&
      g_bq55_capture_head_fixtures && !g_bq55_head_fixture_key.empty() && !audit_dir.empty()) {
    const auto source = logical_inputs.find("normalized_hidden");
    const auto logits = result.outputs.find("logits");
    std::size_t hidden_index = input_attrs.size();
    for (std::size_t i = 0; i < input_attrs.size(); ++i)
      if (std::string(input_attrs[i].name) == "normalized_hidden") { hidden_index = i; break; }
    Require(source != logical_inputs.end() && hidden_index < native_inputs.size() &&
                logits != result.outputs.end() && logits->second.f32.size() == 248320u &&
                native_inputs[hidden_index].size() == 1024u * sizeof(std::uint16_t),
            "Q5-5 head capture does not contain the full normalized input, actual FP16 buffer and vocabulary");
    MakeDir(audit_dir);
    const std::string fp32_path = audit_dir + "/normalized_hidden_fp32.bin";
    const std::string fp16_path = audit_dir + "/normalized_hidden_consumed_fp16.bin";
    const std::string logits_path = audit_dir + "/logits_fp32.bin";
    WriteOwnedBytes(fp32_path, source->second.f32.data(), source->second.f32.size() * sizeof(float));
    WriteOwnedBytes(fp16_path, native_inputs[hidden_index].data(), native_inputs[hidden_index].size());
    WriteOwnedBytes(logits_path, logits->second.f32.data(), logits->second.f32.size() * sizeof(float));
    const std::string attrs_path = audit_dir + "/tensor_attrs.json";
    std::ostringstream attrs;
    attrs << "{\"inputs\":[";
    for (std::size_t i = 0; i < input_attrs.size(); ++i)
      attrs << (i ? "," : "") << HeadFailureAttrJson(input_attrs[i]);
    attrs << "],\"outputs\":[";
    for (std::size_t i = 0; i < output_attrs.size(); ++i)
      attrs << (i ? "," : "") << HeadFailureAttrJson(output_attrs[i]);
    attrs << "]}\n";
    WriteText(attrs_path, attrs.str());
    std::ostringstream record;
    record << "{\"schema\":\"BQ55_HEAD_FIXTURE_V01\",\"event_id\":" << Quote(g_bq54_event_id)
        << ",\"fixture\":" << Quote(g_bq55_head_fixture_key)
        << ",\"request_phase\":" << Quote(g_bq54_request_phase)
        << ",\"request_index\":" << g_bq54_request_index
        << ",\"prompt_case\":" << Quote(g_bq54_request_prompt_case)
        << ",\"graph\":" << Quote(model_path)
        << ",\"graph_sha256\":" << Quote(adapter::sha256_file(model_path))
        << ",\"fp32_input\":{\"path\":" << Quote(fp32_path) << ",\"bytes\":4096,\"sha256\":"
        << Quote(adapter::sha256_file(fp32_path)) << "},\"actual_fp16_consumed\":{\"path\":"
        << Quote(fp16_path) << ",\"bytes\":2048,\"sha256\":" << Quote(adapter::sha256_file(fp16_path))
        << "},\"full_logits\":{\"path\":" << Quote(logits_path) << ",\"elements\":248320,\"bytes\":"
        << logits->second.f32.size() * sizeof(float) << ",\"sha256\":" << Quote(adapter::sha256_file(logits_path))
        << "},\"tensor_attrs_path\":" << Quote(attrs_path)
        << ",\"api_rc\":{\"inputs_set\":" << result.inputs_set_rc << ",\"run\":" << result.run_rc
        << ",\"outputs_get\":" << result.outputs_get_rc << ",\"outputs_release\":"
        << result.outputs_release_rc << "},\"core_mask\":" << Quote(g_bq54_head_mask)
        << ",\"setter_rc\":" << g_bq54_head_mask_rc << "}\n";
    WriteText(audit_dir + "/fixture.json", record.str());
  }
  Require(result.all_finite, "nonfinite output from " + model_path);
  return result;
}

void RunQ58HeadPackLocal(const float* input, const std::vector<float>& logits) {
  if (!g_bq58_head_pack_audit || g_bq54_request_phase!="QUALITY" ||
      (g_bq54_request_prompt_case!="H04" && g_bq54_request_prompt_case!="Q48") ||
      (g_bq58_head_audit_position!=24 && g_bq58_head_audit_position!=25 && g_bq58_head_audit_position!=39)) return;
  Require(input && logits.size()==248320,"BQ58 head local input shape");
  std::vector<float> reused_input(1024);std::array<std::uint16_t,1024> ref_half{},candidate_half{};
  std::array<double,10> copy_ref{},copy_candidate{},pack_ref{},pack_candidate{},out_ref{},out_candidate{};
  const auto fail=[&](const std::string& reason) {
    const std::string prefix=g_bq58_head_pack_audit_path+".failure_"+g_bq54_request_prompt_case+"_"+std::to_string(g_bq58_head_audit_position);
    WriteOwnedBytes(prefix+".input.f32le",input,1024*sizeof(float));
    WriteOwnedBytes(prefix+".logits.f32le",logits.data(),logits.size()*sizeof(float));
    WriteOwnedBytes(prefix+".ref.f16le",ref_half.data(),ref_half.size()*sizeof(std::uint16_t));
    WriteOwnedBytes(prefix+".candidate.f16le",candidate_half.data(),candidate_half.size()*sizeof(std::uint16_t));
    throw std::runtime_error("BQ58 head pack local mismatch: "+reason);
  };
  for(int iteration=0;iteration<12;++iteration) for(int order=0;order<2;++order) {
    const bool candidate=(order==0)==(iteration%2==1);const std::size_t slot=iteration>=2?static_cast<std::size_t>(iteration-2):0;
    auto start=Clock::now();
    if(candidate) {
      std::copy(input,input+1024,reused_input.begin());
      const double elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
      if(iteration>=2)copy_candidate[slot]=elapsed;
      if(std::memcmp(reused_input.data(),input,1024*sizeof(float)))fail("workspace input copy");
    } else {
      std::vector<float> temporary(input,input+1024);
      const double elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
      if(iteration>=2)copy_ref[slot]=elapsed;
      if(std::memcmp(temporary.data(),input,1024*sizeof(float)))fail("REF input copy");
    }
    start=Clock::now();
    if(candidate) {
      if(!bq58::PackInput(input,candidate_half.data(),candidate_half.size(),false))fail("fused pack rejects input");
    } else {
      for(std::size_t i=0;i<1024;++i)if(!std::isfinite(input[i]))fail("REF nonfinite input");
      for(std::size_t i=0;i<1024;++i)ref_half[i]=b3::float_to_half(input[i]);
    }
    const double pack_elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    if(iteration>=2)(candidate?pack_candidate:pack_ref)[slot]=pack_elapsed;
    std::vector<float> source(logits);start=Clock::now();
    std::vector<float> delivered;
    if (candidate) delivered = std::move(source);
    else delivered = source;
    const double output_elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    if(iteration>=2)(candidate?out_candidate:out_ref)[slot]=output_elapsed;
    if(delivered.size()!=logits.size() || std::memcmp(delivered.data(),logits.data(),logits.size()*sizeof(float)))fail("output ownership");
    if(order==1 && std::memcmp(ref_half.data(),candidate_half.data(),ref_half.size()*sizeof(std::uint16_t)))fail("fused FP16 bytes");
  }
  std::ofstream record(g_bq58_head_pack_audit_path.c_str(),std::ios::app);Require(bool(record),"BQ58 head local output open");
  record<<"{\"case\":"<<Quote(g_bq54_request_prompt_case)<<",\"position\":"<<g_bq58_head_audit_position<<",\"exact\":true,\"warmups\":2,\"pairs\":[";
  for(std::size_t i=0;i<10;++i)record<<(i?",":"")<<"{\"h01_ref_us\":"<<copy_ref[i]<<",\"h01_candidate_us\":"<<copy_candidate[i]
    <<",\"h02_ref_us\":"<<out_ref[i]<<",\"h02_candidate_us\":"<<out_candidate[i]
    <<",\"h03_ref_us\":"<<pack_ref[i]<<",\"h03_candidate_us\":"<<pack_candidate[i]<<'}';
  record<<"]}\n";Require(bool(record),"BQ58 head local output write");
}

class GraphLanguageHeadBackend final : public language_output::HeadBackend {
 public:
  explicit GraphLanguageHeadBackend(std::string model_path) : model_path_(std::move(model_path)) {
    if (bq58::pack_head_workspace) {
      if (g_bq58_head_workspace) throw std::logic_error("BQ58 duplicate head workspace owner");
      workspace_.native_bytes.resize(1); workspace_.transposed_float.resize(1);
      workspace_.native_bytes[0].resize(1024u * sizeof(std::uint16_t));
      std::fill(workspace_.native_bytes[0].begin(),workspace_.native_bytes[0].end(),0);
      g_bq58_head_workspace = &workspace_;
    }
  }
  ~GraphLanguageHeadBackend() override {
    if (g_bq58_head_workspace == &workspace_) g_bq58_head_workspace = nullptr;
  }

  std::vector<float> Compute(const float* normalized_hidden, std::size_t vocabulary,
                             std::size_t width) override {
    Require(normalized_hidden != nullptr && vocabulary == 248320 && width == kHidden,
            "Graph language head received a shape outside the frozen Qwen contract");
    std::vector<float> input_values(normalized_hidden, normalized_hidden + width);
    TensorMap logical_inputs;
    logical_inputs.emplace("normalized_hidden", FloatTensor({1, static_cast<uint32_t>(width)},
                                                              std::move(input_values)));
    std::string detail_dir;
    if (g_bq54_mode == "HEAD_DETAIL" && g_bq54_head_detail_query_enabled &&
        !g_bq54_head_detail_root.empty()) {
      detail_dir = g_bq54_head_detail_root + "/head_call_" + std::to_string(++g_bq54_head_profile_call);
      MakeDir(detail_dir);
    }
    if (g_bq55_capture_head_fixtures && !g_bq55_head_fixture_key.empty()) {
      detail_dir = g_bq54_event_output_root + "/head_fixtures/" + g_bq55_head_fixture_key;
      MakeDir(detail_dir);
    }
    ++g_bq54_head_call_attempt_count;
    GraphResult graph = RunGraph(model_path_, detail_dir, logical_inputs,
                                 {{"logits", {1, static_cast<uint32_t>(vocabulary)}}});
    last_inputs_set_rc_ = graph.inputs_set_rc;
    last_run_rc_ = graph.run_rc;
    last_outputs_get_rc_ = graph.outputs_get_rc;
    last_outputs_release_rc_ = graph.outputs_release_rc;
    Require(graph.all_finite, "Graph language head producer did not certify complete finite logits");
    auto output = graph.outputs.find("logits");
    Require(output != graph.outputs.end() && output->second.f32.size() == vocabulary,
            "Graph language head did not return the complete vocabulary");
    RunQ58HeadPackLocal(normalized_hidden, output->second.f32);
    ++call_count_;
    return std::move(output->second.f32);
  }

  std::size_t call_count() const noexcept { return call_count_; }
  const char* Name() const noexcept override { return "GRAPH"; }
  std::string LastCallStatusJson() const {
    return "{\"inputs_set\":" + std::to_string(last_inputs_set_rc_) +
        ",\"run\":" + std::to_string(last_run_rc_) +
        ",\"outputs_get\":" + std::to_string(last_outputs_get_rc_) +
        ",\"outputs_release\":" + std::to_string(last_outputs_release_rc_) + "}";
  }

 private:
  std::string model_path_;
  GdnGraphInputWorkspace workspace_;
  std::size_t call_count_ = 0;
  int last_inputs_set_rc_ = -1;
  int last_run_rc_ = -1;
  int last_outputs_get_rc_ = -1;
  int last_outputs_release_rc_ = -1;
};

std::string RunBq54HeadFixtureCompare(const std::string& graph_path,
                                      const GraphCodec& codec,
                                      const std::string& output_root) {
  Require(g_bq54_mode == "HEAD_COMPARE" &&
              (g_bq54_head_mask == "LEGACY" || g_bq54_head_mask == "THREE"),
          "head fixture comparison requires the bounded HEAD_COMPARE mode and a frozen core policy");
  Require(!g_bq54_head_fixture_root.empty() && !g_bq54_event_id.empty(),
          "head fixture comparison requires an explicit v02 fixture root and event identity");
  Require(g_capture_artifacts && codec.input_attrs.size() == 1 && codec.output_attrs.size() == 1,
          "head fixture comparison requires captured IO and one queried input/output");
  MakeDir(output_root);
  const rknn_tensor_attr& in = codec.input_attrs.front();
  const rknn_tensor_attr& out = codec.output_attrs.front();
  const std::string attr_row = "{\"schema\":\"BQ54R_HEAD_QUERY_ATTRS_V1\",\"graph\":" +
      Quote(graph_path) + ",\"graph_sha256\":" + Quote(adapter::sha256_file(graph_path)) +
      ",\"input\":{\"name\":" + Quote(in.name) + ",\"shape\":" + ShapeJson(AttrDims(in)) +
      ",\"dtype\":" + Quote(TypeName(in.type)) + ",\"size\":" + std::to_string(in.size) +
      ",\"size_with_stride\":" + std::to_string(in.size_with_stride) +
      "},\"output\":{\"name\":" + Quote(out.name) + ",\"shape\":" + ShapeJson(AttrDims(out)) +
      ",\"dtype\":" + Quote(TypeName(out.type)) + ",\"size\":" + std::to_string(out.size) +
      ",\"size_with_stride\":" + std::to_string(out.size_with_stride) +
      "},\"core_mask_query\":\"NOT_EXPOSED_BY_RKNN_2_3_2_PUBLIC_API\"}\n";
  AppendOwnedText(output_root + "/head_api.jsonl", attr_row);

  std::size_t pass_count = 0;
  std::size_t complete_count = 0;
  std::ostringstream fixture_summary;
  fixture_summary << '[';
  bool first = true;
  for (const Bq54HeadFixtureSpec& fixture : kBq54HeadFixtures) {
    const std::string fixture_id(fixture.id);
    const std::string input_path = g_bq54_head_fixture_root + "/" + fixture.normalized_path;
    g_bq54_head_compare_fixture = fixture_id;
    try {
      const std::string input_sha = adapter::sha256_file(input_path);
      Require(input_sha == fixture.normalized_sha256,
              "head normalized fixture SHA does not match accepted Q4-13 identity: " + fixture_id);
      const std::vector<float> normalized = ReadF32(input_path);
      Require(normalized.size() == kHidden,
              "head normalized fixture has an incomplete [1,1024] input: " + fixture_id);
      TensorMap logical_inputs;
      logical_inputs.emplace("normalized_hidden", FloatTensor({1, static_cast<uint32_t>(kHidden)}, normalized));
      const std::string call_root = output_root + "/fixtures/" + fixture_id;
      AppendOwnedText(output_root + "/head_api.jsonl",
          "{\"schema\":\"BQ54R_HEAD_FIXTURE_BEGIN_V1\",\"event_id\":" + Quote(g_bq54_event_id) +
          ",\"mask\":" + Quote(g_bq54_head_mask) + ",\"fixture\":" + Quote(fixture_id) +
          ",\"input_sha256\":" + Quote(input_sha) + "}\n");
      GraphResult observed = RunGraph(graph_path, call_root, logical_inputs,
                                      {{"logits", {1, 248320}}});
      const auto logits = observed.outputs.find("logits");
      Require(logits != observed.outputs.end() && logits->second.f32.size() == 248320u,
              "head Graph did not return the complete frozen vocabulary: " + fixture_id);
      const std::string logits_sha = HashBufferSha256(logits->second.f32.data(),
                                                      logits->second.f32.size() * sizeof(float));
      const std::string consumed_path = call_root + "/consumed_input_0.bin";
      const std::string output_path = call_root + "/canonical_output_0.f32le.bin";
      std::vector<uint16_t> expected_consumed(kHidden);
      for (std::size_t i = 0; i < kHidden; ++i)
        expected_consumed[i] = b3::float_to_half(normalized[i]);
      const std::string expected_consumed_sha = HashBufferSha256(
          expected_consumed.data(), expected_consumed.size() * sizeof(uint16_t));
      const bool pass = observed.all_finite && observed.inputs_set_rc == RKNN_SUCC &&
          observed.run_rc == RKNN_SUCC && observed.outputs_get_rc == RKNN_SUCC &&
          observed.outputs_release_rc == RKNN_SUCC &&
          adapter::sha256_file(consumed_path) == expected_consumed_sha;
      const char* fixture_status = pass ? "PASS" :
          (!observed.all_finite ? "NONFINITE_LOGITS" : "API_OR_CONSUMPTION_FAILURE");
      std::ostringstream row;
      row << "{\"schema\":\"BQ54R_HEAD_FIXTURE_RESULT_V1\",\"event_id\":" << Quote(g_bq54_event_id)
          << ",\"mask\":" << Quote(g_bq54_head_mask) << ",\"fixture\":" << Quote(fixture_id)
          << ",\"prompt_phase_position\":" << Quote(fixture_id)
          << ",\"input_path\":" << Quote(input_path) << ",\"input_sha256\":" << Quote(input_sha)
          << ",\"consumed_fp16_path\":" << Quote(consumed_path)
          << ",\"consumed_fp16_bytes\":" << (kHidden * sizeof(uint16_t))
          << ",\"consumed_fp16_sha256\":" << Quote(adapter::sha256_file(consumed_path))
          << ",\"full_logits_elements\":248320,\"full_logits_sha256\":" << Quote(logits_sha)
          << ",\"full_logits_path\":" << Quote(output_path)
          << ",\"full_logits_file_sha256\":" << Quote(adapter::sha256_file(output_path))
          << ",\"finite\":" << (observed.all_finite ? "true" : "false")
          << ",\"status\":" << Quote(fixture_status)
          << ",\"api_rc\":{\"inputs_set\":" << observed.inputs_set_rc
          << ",\"run\":" << observed.run_rc << ",\"outputs_get\":" << observed.outputs_get_rc
          << ",\"outputs_release\":" << observed.outputs_release_rc << "}}";
      AppendOwnedText(output_root + "/head_fixture_results.jsonl", row.str() + "\n");
      AppendOwnedText(output_root + "/head_api.jsonl",
          "{\"schema\":\"BQ54R_HEAD_FIXTURE_END_V1\",\"event_id\":" + Quote(g_bq54_event_id) +
          ",\"mask\":" + Quote(g_bq54_head_mask) + ",\"fixture\":" + Quote(fixture_id) +
          ",\"status\":" + Quote(fixture_status) +
          ",\"logits_sha256\":" + Quote(logits_sha) + "}\n");
      fixture_summary << (first ? "" : ",") << row.str();
      first = false;
      ++complete_count;
      if (pass) ++pass_count;
    } catch (const std::exception& error) {
      const std::string error_text = error.what();
      const std::string escaped_error = Quote(error_text);
      const std::string row = "{\"schema\":\"BQ54R_HEAD_FIXTURE_RESULT_V1\",\"event_id\":" +
          Quote(g_bq54_event_id) + ",\"mask\":" + Quote(g_bq54_head_mask) +
          ",\"fixture\":" + Quote(fixture_id) + ",\"status\":\"FAILED_OR_NONFINITE\",\"error\":" +
          escaped_error + ",\"logits_evidence_in_head_api_jsonl\":true}";
      AppendOwnedText(output_root + "/head_fixture_results.jsonl", row + "\n");
      fixture_summary << (first ? "" : ",") << row;
      first = false;
      ++complete_count;
    }
  }
  g_bq54_head_compare_fixture.clear();
  fixture_summary << ']';
  std::ostringstream result;
  result << "{\"schema\":\"BQ54R_HEAD_FIXTURE_COMPARE_V1\",\"event_id\":" << Quote(g_bq54_event_id)
      << ",\"mask\":" << Quote(g_bq54_head_mask) << ",\"status\":"
      << Quote(complete_count == 6 && pass_count == 6 ? "PASS_ALL_SIX" : "COMPLETE_WITH_FAILURES")
      << ",\"fixture_count\":" << complete_count << ",\"finite_api_pass_count\":" << pass_count
      << ",\"physical_contexts\":\"owned by parent H24 Engine; 150 Block MatMul plus one Graph\""
      << ",\"query_attrs\":" << attr_row.substr(0, attr_row.size() - 1)
      << ",\"fixtures\":" << fixture_summary.str() << '}';
  WriteText(output_root + "/BQ54R_HEAD_COMPARE_RESULT.json", result.str() + "\n");
  return result.str();
}

std::string LinearDifferenceJson(const std::vector<float>& reference,
                                 const std::vector<float>& actual);

struct Q55HeadReplayFixture {
  std::string id, source_dir, normalized_sha, consumed_sha, legacy_sha;
  std::vector<float> input_fp32, legacy_logits, baseline_logits;
  std::vector<std::uint8_t> consumed_fp16;
};

std::vector<std::string> Q55HeadReplayFixtureIds() {
  if (std::getenv("BQ56_HEAD_SMALL_H0")) return {"H04_D29", "Q48_D38", "Q48_P24"};
  std::vector<std::string> ids;
  for (const char* prompt : {"H04", "Q48"}) {
    ids.push_back(std::string(prompt) + "_P24");
    for (std::size_t p = 25; p <= 39; ++p)
      ids.push_back(std::string(prompt) + "_D" + std::to_string(p));
  }
  return ids;
}

std::string RunQ55HeadReplayContext(const std::string& graph_path, const GraphCodec& codec,
                                   const std::string& fixture_root, const std::string& output_root,
                                   std::size_t replicate, std::size_t block_contexts) {
  Require(g_bq54_mode == "HEAD_REPLAY" && !g_collect_sdk_profile && g_timing_fastpath &&
              !g_profile_lite && codec.io_query_rc == RKNN_SUCC &&
              codec.input_attrs.size() == 1 && codec.output_attrs.size() == 1 &&
              codec.input_attr_query_rcs == std::vector<int>{RKNN_SUCC} &&
              codec.output_attr_query_rcs == std::vector<int>{RKNN_SUCC},
          "Q5-5 head replay must use cached normal IO, profile off, and successful queried attrs");
  const rknn_tensor_attr& in_attr = codec.input_attrs.front();
  const rknn_tensor_attr& out_attr = codec.output_attrs.front();
  Require(std::string(in_attr.name) == "normalized_hidden" &&
              AttrDims(in_attr) == std::vector<uint32_t>{1, 1024} &&
              in_attr.type == RKNN_TENSOR_FLOAT16 && in_attr.size == 2048 &&
              std::string(out_attr.name) == "logits" &&
              AttrDims(out_attr) == std::vector<uint32_t>{1, 248320} &&
              out_attr.n_elems == 248320,
          "Q5-5 Graph queried attrs do not match the head contract");
  if (std::getenv("BQ56_HEAD_SMALL_H0"))
    Require(in_attr.n_elems == 1024 && in_attr.size_with_stride == 2048 &&
                out_attr.type == RKNN_TENSOR_FLOAT16 && out_attr.size == 496640 &&
                out_attr.size_with_stride == 496640 &&
                (in_attr.w_stride == 0 || in_attr.w_stride == 1024) &&
                (out_attr.w_stride == 0 || out_attr.w_stride == 248320) &&
                (in_attr.h_stride == 0 || in_attr.h_stride == 1) &&
                (out_attr.h_stride == 0 || out_attr.h_stride == 1),
            "BQ56 H0 ordinary IO dtype/size/stride contract mismatch");
  MakeDir(output_root);

  std::vector<Q55HeadReplayFixture> fixtures;
  for (const std::string& id : Q55HeadReplayFixtureIds()) {
    Q55HeadReplayFixture f;
    f.id = id;
    f.source_dir = fixture_root + "/" + id;
    const std::string manifest = ReadTextFile(f.source_dir + "/fixture.json");
    Require(manifest.find("\"fixture\":\"" + id + "\"") != std::string::npos &&
                manifest.find("\"graph_sha256\":\"d9c39fcce7bd41aaf367b10d5bcafc32235d717f0395219891a14117f04422e6\"") != std::string::npos,
            "Q5-5 head fixture manifest identity mismatch: " + id);
    f.input_fp32 = ReadF32(f.source_dir + "/normalized_hidden_fp32.bin");
    f.consumed_fp16 = ReadBytes(f.source_dir + "/normalized_hidden_consumed_fp16.bin");
    f.legacy_logits = ReadF32(f.source_dir + "/logits_fp32.bin");
    Require(f.input_fp32.size() == 1024 && f.consumed_fp16.size() == 2048 &&
                f.legacy_logits.size() == 248320,
            "Q5-5 head fixture has incomplete tensor bytes: " + id);
    std::vector<std::uint16_t> expected(1024);
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = b3::float_to_half(f.input_fp32[i]);
    Require(std::memcmp(expected.data(), f.consumed_fp16.data(), 2048) == 0,
            "Q5-5 captured consumed FP16 does not match the FP32 source: " + id);
    if (std::getenv("BQ56_HEAD_SMALL_H0")) {
      for (float value : f.legacy_logits) {
        const float roundtrip = b3::half_to_float(b3::float_to_half(value));
        Require(std::isfinite(value) && std::memcmp(&value, &roundtrip, sizeof(float)) == 0,
                "BQ56 head LEGACY fixture is nonfinite or not exact FP16 roundtrip: " + id);
      }
    }
    f.normalized_sha = adapter::sha256_file(f.source_dir + "/normalized_hidden_fp32.bin");
    f.consumed_sha = adapter::sha256_file(f.source_dir + "/normalized_hidden_consumed_fp16.bin");
    f.legacy_sha = adapter::sha256_file(f.source_dir + "/logits_fp32.bin");
    if (std::getenv("BQ56_HEAD_SMALL_H0")) {
      const std::map<std::string,std::array<std::string,4>> expected = {
          {"H04_D29", {{"70fbfa80ee0ecffeff40bbf5f1d8b1401684a69edacd8ffb70f2984851bbca43", "a7793f07769a299ca0c719a60366267c3411aa9f85cb053a948d36d198586fef", "68fbbe8e051a9d47ded8f665db51d638961023eb251ae215f70da1d2f0ee345b", "aa729e6729c5a5cd22dd2015f6e442668f877df536dd953428186a24c5beb805"}}},
          {"Q48_D38", {{"35cc061c7d75bda021d8502ce69dc61769f8d3c4251fe816aca1d6e481c8f191", "e104c34c4b820bd443c8946e34dcdd197ddfe295ec25550e5273c1ed9a0d54a2", "c34409cba1b8cb1c9ade8cc0154d1c4696188717bf8d480eaef74bd85d31d5ee", "f1a60792f4f88722c1d78be80c2fb36a08817b7f09b21b7404293e12a8aa4da9"}}},
          {"Q48_P24", {{"06fe8205e555975736616b3e4f4b12f7074c243575afe8affcfe08fa3c1bc8b4", "e490102f6c696880773980874fac0bfe7bc83dba16b31c742f02e39712099fc0", "b49d2e27f9a50f55c1788c21b07376d80963b2a5969bfd760747250bc3765ff4", "6bb48795ccc2d14e99551bf609ea1ed5866c02b231583e6ba4ad07cd5f7a99b6"}}} };
      const auto item = expected.find(id);
      Require(item != expected.end() && f.normalized_sha == item->second[0] &&
                  f.consumed_sha == item->second[1] && f.legacy_sha == item->second[2] &&
                  adapter::sha256_file(f.source_dir + "/fixture.json") == item->second[3],
              "BQ56 frozen head fixture SHA mismatch: " + id);
    }
    fixtures.push_back(std::move(f));
  }

  std::ostringstream calls;
  if (replicate == 0)
    calls << "replicate,mask,index,fixture,protocol,warmup,elapsed_us,set_rc,run_rc,get_rc,release_rc,finite,stable,legacy_equal,consumed_sha,logits_sha\n";
  std::array<std::size_t, 32> n_calls{}, n_stable{}, n_legacy{};
  std::array<bool, 32> consumed_equal{};
  std::array<bool, 32> failure_evidence_saved{};
  consumed_equal.fill(false);
  failure_evidence_saved.fill(false);
  std::ostringstream failure_evidence;
  bool all_api = true, all_finite = true, all_stable = true, all_legacy = true, all_consumed = true;
  std::size_t call_index = 0;
  const auto invoke = [&](std::size_t fi, const char* protocol, bool warmup, bool capture_io) {
    auto& f = fixtures[fi];
    const bool q56_small = std::getenv("BQ56_HEAD_SMALL_H0") != nullptr;
    if (q56_small) capture_io = true;
    TensorMap logical;
    logical.emplace("normalized_hidden", FloatTensor({1, 1024}, f.input_fp32));
    g_bq54_head_compare_fixture = f.id;
    struct CaptureScope {
      bool old;
      explicit CaptureScope(bool value) : old(g_bq55_capture_replay_io) { g_bq55_capture_replay_io = value; }
      ~CaptureScope() { g_bq55_capture_replay_io = old; }
    } capture_scope(capture_io);
    const auto begin = Clock::now();
    GraphResult got = RunGraph(graph_path, "", logical, {{"logits", {1, 248320}}});
    const double elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    const auto out = got.outputs.find("logits");
    Require(out != got.outputs.end() && out->second.f32.size() == 248320,
            "Q5-5 Graph replay omitted full vocabulary: " + f.id);
    const auto& logits = out->second.f32;
    const std::string logits_sha = HashBufferSha256(logits.data(), logits.size() * sizeof(float));
    bool consumed_ok = true;
    std::string consumed_sha = f.consumed_sha;
    if (capture_io) {
      Require(got.replay_consumed_inputs.size() == 1 &&
                  got.replay_consumed_inputs.front().size() == 2048,
              "Q5-5 did not capture actual Graph-consumed FP16 bytes");
      const auto& actual = got.replay_consumed_inputs.front();
      consumed_ok = std::memcmp(actual.data(), f.consumed_fp16.data(), 2048) == 0;
      consumed_sha = HashBufferSha256(actual.data(), actual.size());
      consumed_equal[fi] = consumed_ok;
      if (replicate == 0 && !q56_small)
        WriteOwnedBytes(output_root + "/actual_consumed_fp16/" + f.id + ".bin", actual.data(), actual.size());
    }
    const bool legacy_equal = std::memcmp(logits.data(), f.legacy_logits.data(),
                                          logits.size() * sizeof(float)) == 0;
    bool stable = true;
    if (f.baseline_logits.empty()) f.baseline_logits = logits;
    else stable = std::memcmp(logits.data(), f.baseline_logits.data(),
                              logits.size() * sizeof(float)) == 0;
    const bool api_ok = got.inputs_set_rc == RKNN_SUCC && got.run_rc == RKNN_SUCC &&
                        got.outputs_get_rc == RKNN_SUCC && got.outputs_release_rc == RKNN_SUCC;
    if (q56_small) {
      std::size_t first_diff = logits.size(), last_diff = 0, diff_count = 0;
      for (std::size_t j=0; j<logits.size(); ++j) if (std::memcmp(&logits[j], &f.legacy_logits[j], sizeof(float)) != 0) {
        if (!diff_count) first_diff=j;
        last_diff=j;
        ++diff_count;
      }
      const std::string output_mode = std::getenv("BQ56_HEAD_OUTPUT_MODE") ? std::getenv("BQ56_HEAD_OUTPUT_MODE") : "SDK_F32";
      std::ostringstream meta;
      meta << "{\"context\":" << replicate << ",\"mask\":" << Quote(g_bq54_head_mask)
           << ",\"mode\":" << Quote(output_mode) << ",\"fixture\":" << Quote(f.id)
           << ",\"protocol\":" << Quote(protocol) << ",\"call_index\":" << call_index
           << ",\"warmup\":" << (warmup ? "true" : "false")
           << ",\"inputs_set_rc\":" << got.inputs_set_rc << ",\"run_rc\":" << got.run_rc
           << ",\"get_rc\":" << got.outputs_get_rc << ",\"release_rc\":" << got.outputs_release_rc
           << ",\"returned_bytes\":" << got.q56_output_bytes << ",\"pointer\":" << got.q56_output_pointer
           << ",\"pointer_mod16\":" << got.q56_output_pointer%16 << ",\"pointer_mod32\":" << got.q56_output_pointer%32
           << ",\"pointer_mod64\":" << got.q56_output_pointer%64
           << ",\"consumed_sha256\":" << Quote(consumed_sha) << ",\"output_sha256\":" << Quote(logits_sha)
           << ",\"finite\":" << (got.all_finite ? "true" : "false")
           << ",\"repeat_stable\":" << (stable ? "true" : "false")
           << ",\"first_diff\":" << (diff_count ? std::to_string(first_diff) : "null")
           << ",\"last_diff\":" << (diff_count ? std::to_string(last_diff) : "null")
           << ",\"legacy_difference\":" << LinearDifferenceJson(f.legacy_logits, logits)
           << ",\"repeat_difference\":" << LinearDifferenceJson(f.baseline_logits, logits) << "}\n";
      AppendOwnedText(output_root + "/BQ56_HEAD_CALLS.jsonl", meta.str());
      if ((!got.all_finite || !stable || !legacy_equal || !api_ok) && !failure_evidence_saved[fi]) {
        const std::string dir = output_root + "/failure_evidence/" + f.id;
        WriteOwnedBytes(dir + "/legacy_logits.f32le.bin", f.legacy_logits.data(), f.legacy_logits.size()*sizeof(float));
        if (!got.q56_raw_output.empty()) WriteOwnedBytes(dir + "/raw_f16.bin", got.q56_raw_output.data(), got.q56_raw_output.size());
      }
    }
    if ((!got.all_finite || !stable || !legacy_equal || !api_ok) && !failure_evidence_saved[fi]) {
      const char* reason = !api_ok ? "API_STATUS" : (!got.all_finite ? "NONFINITE" :
                           (!stable ? "REPEAT_MISMATCH" : "LEGACY_MISMATCH"));
      const std::vector<float>& reference = !stable ? f.baseline_logits : f.legacy_logits;
      const std::string evidence_root = output_root + "/failure_evidence/" + f.id;
      WriteOwnedBytes(evidence_root + "/normalized_hidden_fp32.f32le.bin",
                      f.input_fp32.data(), f.input_fp32.size() * sizeof(float));
      WriteOwnedBytes(evidence_root + "/consumed_fp16.bin",
                      f.consumed_fp16.data(), f.consumed_fp16.size());
      WriteOwnedBytes(evidence_root + "/reference_logits.f32le.bin",
                      reference.data(), reference.size() * sizeof(float));
      WriteOwnedBytes(evidence_root + "/actual_logits.f32le.bin",
                      logits.data(), logits.size() * sizeof(float));
      failure_evidence << std::setprecision(12)
          << "{\"schema\":\"BQ55_HEAD_FAILURE_EVIDENCE_V1\",\"event_id\":"
          << Quote(g_bq54_event_id) << ",\"graph_path\":" << Quote(graph_path)
          << ",\"mask\":" << Quote(g_bq54_head_mask) << ",\"replicate\":" << replicate + 1
          << ",\"fixture\":" << Quote(f.id) << ",\"protocol\":" << Quote(protocol)
          << ",\"call_index\":" << call_index << ",\"reason\":" << Quote(reason)
          << ",\"block_contexts_held\":" << block_contexts
          << ",\"inputs_set_rc\":" << got.inputs_set_rc << ",\"run_rc\":" << got.run_rc
          << ",\"outputs_get_rc\":" << got.outputs_get_rc
          << ",\"outputs_release_rc\":" << got.outputs_release_rc
          << ",\"all_finite\":" << (got.all_finite ? "true" : "false")
          << ",\"repeat_stable\":" << (stable ? "true" : "false")
          << ",\"legacy_equal\":" << (legacy_equal ? "true" : "false")
          << ",\"normalized_fp32_sha256\":" << Quote(f.normalized_sha)
          << ",\"consumed_fp16_sha256\":" << Quote(f.consumed_sha)
          << ",\"reference_logits_sha256\":" << Quote(HashBufferSha256(reference.data(), reference.size() * sizeof(float)))
          << ",\"actual_logits_sha256\":" << Quote(logits_sha)
          << ",\"full_logits_elements\":" << logits.size()
          << ",\"attrs\":{\"input\":" << HeadFailureAttrJson(in_attr)
          << ",\"output\":" << HeadFailureAttrJson(out_attr) << '}'
          << ",\"evidence_root\":" << Quote(evidence_root) << "}\n";
      failure_evidence_saved[fi] = true;
    }
    all_api = all_api && got.inputs_set_rc == RKNN_SUCC && got.run_rc == RKNN_SUCC &&
              got.outputs_get_rc == RKNN_SUCC && got.outputs_release_rc == RKNN_SUCC;
    all_finite = all_finite && got.all_finite;
    all_stable = all_stable && stable;
    all_legacy = all_legacy && legacy_equal;
    all_consumed = all_consumed && consumed_ok;
    ++n_calls[fi];
    n_stable[fi] += stable ? 1u : 0u;
    n_legacy[fi] += legacy_equal ? 1u : 0u;
    calls << std::setprecision(12) << replicate << ',' << g_bq54_head_mask << ',' << call_index << ','
          << f.id << ',' << protocol << ',' << (warmup ? 1 : 0) << ',' << elapsed_us << ','
          << got.inputs_set_rc << ',' << got.run_rc << ',' << got.outputs_get_rc << ','
          << got.outputs_release_rc << ',' << (got.all_finite ? 1 : 0) << ',' << (stable ? 1 : 0)
          << ',' << (legacy_equal ? 1 : 0) << ',' << consumed_sha << ',' << logits_sha << '\n';
    ++call_index;
  };

  for (std::size_t i = 0; i < fixtures.size(); ++i) invoke(i, "WARMUP_CAPTURE", true, true);
  for (std::size_t i = 0; i < fixtures.size(); ++i) invoke(i, "WARMUP_REPEAT", true, false);
  const bool q56_small = std::getenv("BQ56_HEAD_SMALL_H0") != nullptr;
  const std::size_t repetitions = q56_small ? (g_bq54_head_mask == "THREE" ? 20u : 2u) : 5u;
  for (std::size_t i = 0; i < fixtures.size(); ++i)
    for (std::size_t r = 0; r < repetitions; ++r) invoke(i, "FIXTURE_BURST", false, false);
  for (std::size_t r = 0; r < repetitions; ++r)
    for (std::size_t i = 0; i < fixtures.size(); ++i) invoke(i, "ROUND_ROBIN", false, false);
  const std::size_t expected_calls = fixtures.size()*(2u + 2u*repetitions);
  Require(call_index == expected_calls, "head replay call count differs from frozen protocol");
  const std::string calls_path = output_root + "/head_calls_R" + std::to_string(replicate + 1) + ".csv";
  WriteText(calls_path, calls.str());
  if (!failure_evidence.str().empty())
    WriteText(output_root + "/head_failure_evidence.jsonl", failure_evidence.str());

  std::ostringstream fixture_rows;
  fixture_rows << '[';
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    const auto& f = fixtures[i];
    fixture_rows << (i ? "," : "") << "{\"id\":" << Quote(f.id)
        << ",\"normalized_fp32_sha256\":" << Quote(f.normalized_sha)
        << ",\"source_consumed_fp16_sha256\":" << Quote(f.consumed_sha)
        << ",\"actual_consumed_equal\":" << (consumed_equal[i] ? "true" : "false")
        << ",\"legacy_logits_sha256\":" << Quote(f.legacy_sha)
        << ",\"replay_logits_sha256\":" << Quote(HashBufferSha256(
              f.baseline_logits.data(), f.baseline_logits.size() * sizeof(float)))
        << ",\"legacy_bitwise_equal\":" << (n_legacy[i] == n_calls[i] ? "true" : "false")
        << ",\"stable_calls\":" << n_stable[i] << ",\"calls\":" << n_calls[i]
        << ",\"difference\":" << LinearDifferenceJson(f.legacy_logits, f.baseline_logits) << '}';
  }
  fixture_rows << ']';
  const bool pass = all_api && all_finite && all_stable && all_legacy && all_consumed;
  std::ostringstream report;
  report << std::setprecision(12) << std::boolalpha
      << "{\"schema\":\"BQ55_HEAD_REPLAY_CONTEXT_V1\",\"event_id\":" << Quote(g_bq54_event_id)
      << ",\"replicate\":" << replicate << ",\"mask\":" << Quote(g_bq54_head_mask)
      << ",\"mask_setter_rc\":" << g_bq54_head_mask_rc << ",\"mask_setter_calls\":" << g_bq54_head_mask_calls
      << ",\"sdk_profiling_enabled\":false,\"init_flags\":0,\"cached_codec\":true,\"timing_fastpath\":true"
      << ",\"graph_path\":" << Quote(graph_path) << ",\"graph_sha256\":" << Quote(adapter::sha256_file(graph_path))
      << ",\"runtime_sha256\":" << Quote(g_runtime_sha) << ",\"binary_sha256\":" << Quote(g_binary_sha)
      << ",\"block_contexts_held\":" << block_contexts << ",\"graph_contexts_held\":1"
      << ",\"calls_expected\":" << expected_calls << ",\"calls_observed\":" << call_index
      << ",\"warmups\":" << fixtures.size()*2u << ",\"recorded_calls\":" << fixtures.size()*2u*repetitions
      << ",\"sdk\":{\"api\":" << Quote(codec.api_version) << ",\"driver\":" << Quote(codec.driver_version)
      << ",\"weight_bytes\":" << codec.weight_bytes << ",\"internal_bytes\":" << codec.internal_bytes
      << ",\"dma_bytes\":" << codec.dma_bytes << ",\"io_query_rc\":" << codec.io_query_rc
      << ",\"input_attr_query_rc\":" << codec.input_attr_query_rcs.front()
      << ",\"output_attr_query_rc\":" << codec.output_attr_query_rcs.front()
      << ",\"sdk_query_rc\":" << codec.sdk_query_rc << ",\"mem_query_rc\":" << codec.mem_query_rc << '}'
      << ",\"attrs\":{\"input\":" << HeadFailureAttrJson(in_attr)
      << ",\"output\":" << HeadFailureAttrJson(out_attr) << '}'
      << ",\"all_api_success\":" << all_api << ",\"all_finite\":" << all_finite
      << ",\"repeat_stable\":" << all_stable << ",\"full_logits_equal_LEGACY\":" << all_legacy
      << ",\"actual_fp16_equal_capture\":" << all_consumed << ",\"fixtures\":" << fixture_rows.str()
      << ",\"calls_csv\":" << Quote(calls_path) << ",\"status\":"
      << Quote(pass ? "PASS" : "QUALITY_REVIEW_OR_FAILURE") << '}';
  const std::string path = output_root + "/head_context_R" + std::to_string(replicate + 1) + ".json";
  WriteText(path, report.str() + "\n");
  return report.str();
}

std::string RunQ55HeadReplaySessions(const std::string& graph_path, const std::string& fixture_root,
                                    const std::string& output_root, std::size_t block_contexts) {
  Require(g_graph_model_data.count(graph_path) && !g_graph_model_data.at(graph_path).empty(),
          "Q5-5 replay Graph bytes were not preloaded");
  const bool parent_graph_ready = g_graph_sessions.count(graph_path) != 0;
  Require(!parent_graph_ready || g_bq54_head_mask == "LEGACY",
          "Q5-5 H1/H3 replay must start from the Graph-first LEGACY context");
  const std::array<std::string, 3> masks{{"LEGACY", "CORE0", "THREE"}};
  const std::array<std::array<std::size_t, 3>, 3> order{{{{0, 1, 2}}, {{1, 2, 0}}, {{2, 0, 1}}}};
  std::array<std::size_t, 3> mask_replicates{{0, 0, 0}};
  std::vector<std::string> sessions;
  bool all_pass = true;
  std::size_t total_init_calls = 0, total_close_calls = 0;
  for (std::size_t round = 0; round < order.size(); ++round) {
    for (std::size_t slot = 0; slot < order[round].size(); ++slot) {
      const std::size_t mask_index = order[round][slot];
      g_bq54_head_mask = masks[mask_index];
      const std::size_t replicate = mask_replicates[mask_index]++;
      const bool already_ready = g_graph_sessions.count(graph_path) != 0;
      double init_reported = 0.0, init_wall = 0.0;
      std::size_t fd_before = CountFds(), rss_before = CurrentRssKiB(), rss_after = rss_before;
      if (!already_ready) {
        g_bq54_head_mask_rc = -999;
        g_bq54_head_mask_calls = 0;
        g_persist_graph_sessions = true;
        const auto init_start = Clock::now();
        init_reported = InitializeGraphSession(graph_path);
        init_wall = std::chrono::duration<double, std::milli>(Clock::now() - init_start).count();
        rss_after = CurrentRssKiB();
      }
      ++total_init_calls;
      const auto codec = g_graph_codecs.find(graph_path);
      Require(codec != g_graph_codecs.end(), "Q5-5 replay Graph codec was not retained");
      const std::string per_context_root = output_root + "/mask_" + masks[mask_index] +
          "/R" + std::to_string(replicate + 1);
      const std::string context_report = RunQ55HeadReplayContext(
          graph_path, codec->second, fixture_root, per_context_root, replicate, block_contexts);
      const bool this_pass = context_report.find("\"status\":\"PASS\"") != std::string::npos;
      all_pass = all_pass && this_pass;
      const std::size_t fd_before_close = CountFds();
      const auto close_start = Clock::now();
      const std::string close_json = CloseGraphSessions();
      const double close_wall = std::chrono::duration<double, std::milli>(Clock::now() - close_start).count();
      const std::size_t fd_after_close = CountFds(), rss_close = CurrentRssKiB();
      ++total_close_calls;
      std::ostringstream row;
      row << std::setprecision(12) << "{\"round\":" << round << ",\"order_slot\":" << slot
          << ",\"mask\":" << Quote(masks[mask_index]) << ",\"replicate\":" << replicate
          << ",\"graph_was_ready_before_this_session\":" << (already_ready ? "true" : "false")
          << ",\"init_reported_ms\":";
      if (already_ready) row << "null";
      else row << init_reported;
      row << ",\"init_wall_ms\":";
      if (already_ready) row << "null";
      else row << init_wall;
      row << ",\"init_and_block_load_boundary\":\"existing Graph init is part of parent Engine initialization\""
          << ",\"close_wall_ms\":" << close_wall
          << ",\"rss_before_init_kib\":" << rss_before << ",\"rss_after_init_kib\":" << rss_after
          << ",\"rss_after_close_kib\":" << rss_close << ",\"fd_before_init\":" << fd_before
          << ",\"fd_before_close\":" << fd_before_close << ",\"fd_after_close\":" << fd_after_close
          << ",\"close\":" << close_json << ",\"context\":" << context_report << '}';
      sessions.push_back(row.str());
    }
  }
  g_persist_graph_sessions = false;
  std::ostringstream result;
  result << "{\"schema\":\"BQ55_HEAD_REPLAY_EVENT_V1\",\"event_id\":" << Quote(g_bq54_event_id)
      << ",\"block_contexts_held\":" << block_contexts
      << ",\"parent_graph_ready_before_replay\":" << (parent_graph_ready ? "true" : "false")
      << ",\"mask_order\":[[\"LEGACY\",\"CORE0\",\"THREE\"],[\"CORE0\",\"THREE\",\"LEGACY\"],[\"THREE\",\"LEGACY\",\"CORE0\"]]"
      << ",\"independent_graph_inits\":" << total_init_calls << ",\"independent_graph_closes\":" << total_close_calls
      << ",\"three_inits_per_mask\":"
      << (mask_replicates[0] == 3 && mask_replicates[1] == 3 && mask_replicates[2] == 3 ? "true" : "false")
      << ",\"all_contexts_pass\":" << (all_pass ? "true" : "false") << ",\"sessions\":[";
  for (std::size_t i = 0; i < sessions.size(); ++i) result << (i ? "," : "") << sessions[i];
  result << "]}";
  WriteText(output_root + "/BQ55_HEAD_REPLAY_RESULT.json", result.str() + "\n");
  return result.str();
}

std::string RunQ56HeadSmallSessions(const std::string& graph_path, const std::string& fixture_root,
                                    const std::string& output_root) {
  Require(g_graph_sessions.empty() && g_graph_model_data.count(graph_path), "BQ56 H0 must begin Graph-only");
  std::vector<std::pair<std::string,std::string>> matrix = {
      {"LEGACY","SDK_F32"},{"LEGACY","RAW_F16"},{"CORE0","SDK_F32"},{"CORE0","RAW_F16"},
      {"THREE","SDK_F32"},{"THREE","RAW_F16"},{"THREE","RAW_F16"},{"THREE","SDK_F32"},
      {"THREE","SDK_F32"},{"THREE","RAW_F16"}};
  std::ostringstream contexts; contexts << '[';
  std::map<std::string,std::size_t> counts;
  for (std::size_t i=0; i<matrix.size(); ++i) {
    g_bq54_head_mask=matrix[i].first;
    Require(::setenv("BQ56_HEAD_OUTPUT_MODE", matrix[i].second.c_str(), 1) == 0, "BQ56 head mode environment failed");
    g_bq54_head_mask_rc = -999; g_bq54_head_mask_calls = 0; g_persist_graph_sessions=true;
    (void)InitializeGraphSession(graph_path);
    const auto codec = g_graph_codecs.find(graph_path);
    Require(codec != g_graph_codecs.end(), "BQ56 H0 missing fresh Graph codec");
    const std::string key = matrix[i].first + "_" + matrix[i].second;
    const std::size_t replicate=counts[key]++;
    const std::string dir=output_root + "/" + key + "/R" + std::to_string(replicate+1);
    const std::string row=RunQ55HeadReplayContext(graph_path, codec->second, fixture_root, dir, replicate, 0);
    const std::string closed=CloseGraphSessions();
    contexts << (i ? "," : "") << "{\"index\":" << i << ",\"mode\":" << Quote(matrix[i].second)
             << ",\"mask\":" << Quote(matrix[i].first) << ",\"context\":" << row << ",\"close\":" << closed << '}';
  }
  // Independent stable LEGACY control context; fault/retry calls are not part of the 828-call matrix.
  g_bq54_head_mask = "LEGACY"; g_persist_graph_sessions = true;
  (void)InitializeGraphSession(graph_path);
  const std::string fixture_dir = fixture_root + "/Q48_P24";
  const auto f32 = ReadF32(fixture_dir + "/normalized_hidden_fp32.bin");
  const auto golden = ReadF32(fixture_dir + "/logits_fp32.bin");
  Require(f32.size() == 1024 && golden.size() == 248320, "BQ56 lease fixture incomplete");
  TensorMap input; input.emplace("normalized_hidden", FloatTensor({1,1024}, f32));
  std::ostringstream fault_rows; fault_rows << '[';
  const std::array<std::pair<const char*,const char*>,3> faults{{
      {"RAW_F16","AFTER_GET_BEFORE_COPY"},{"RAW_F16","AFTER_COPY_BEFORE_EXPAND"},
      {"SDK_F32","AFTER_GET_BEFORE_COPY"}}};
  for (std::size_t i=0; i<faults.size(); ++i) {
    Require(::setenv("BQ56_HEAD_OUTPUT_MODE", faults[i].first, 1) == 0 &&
                ::setenv("BQ56_HEAD_FAULT_SITE", faults[i].second, 1) == 0,
            "BQ56 lease fault environment failed");
    const auto before = g_q56_lease_release_attempts;
    bool caught = false;
    try { (void)RunGraph(graph_path, "", input, {{"logits",{1,248320}}}); }
    catch (const std::exception& error) { caught = std::string(error.what()).find("BQ56_INJECTED_HEAD_") == 0; }
    ::unsetenv("BQ56_HEAD_FAULT_SITE");
    const bool released_once = g_q56_lease_release_attempts == before+1 && g_q56_lease_last_rc == RKNN_SUCC;
    Require(caught && released_once, "BQ56 lease injection failed exact release");
    const auto retry = RunGraph(graph_path, "", input, {{"logits",{1,248320}}});
    const auto& values = retry.outputs.at("logits").f32;
    const bool exact = values.size() == golden.size() && std::memcmp(values.data(), golden.data(), golden.size()*sizeof(float)) == 0;
    Require(retry.all_finite && exact && retry.outputs_release_rc == RKNN_SUCC,
            "BQ56 lease same-context retry failed");
    fault_rows << (i ? "," : "") << "{\"mode\":" << Quote(faults[i].first)
               << ",\"site\":" << Quote(faults[i].second)
               << ",\"caught\":true,\"lease_released_once\":true,\"same_context_retry_exact\":true}";
  }
  fault_rows << ']';
  const std::string fault_close = CloseGraphSessions();
  WriteText(output_root + "/BQ56_HEAD_LEASE_FAULTS_V1.json",
            "{\"schema\":\"BQ56_HEAD_LEASE_FAULTS_V1\",\"faults\":" + fault_rows.str() +
            ",\"close\":" + fault_close + "}\n");
  ::unsetenv("BQ56_HEAD_OUTPUT_MODE"); g_persist_graph_sessions=false;
  contexts << ']';
  const std::string result="{\"schema\":\"BQ56_HEAD_H0_SMALL_V1\",\"contexts\":" + contexts.str() +
      ",\"context_count\":10,\"expected_calls\":828}";
  WriteText(output_root + "/BQ56_HEAD_H0_SMALL_V1.json", result + "\n");
  return result;
}

std::string RunQ55HeadOnlyReplay(const std::string& graph_package_root,
                                const std::string& fixture_root, const std::string& output_root) {
  const std::string graph_path = g_bq413_head_graph_path.empty()
      ? graph_package_root + "/graphs/B/LANGUAGE_HEAD.rknn" : g_bq413_head_graph_path;
  g_bq54_active_head_graph = graph_path;
  g_bq54_event_output_root = output_root;
  VerifyGraphFile(graph_path);
  g_graph_path_ids.emplace(graph_path, 0);
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  Require(!g_graph_model_data[graph_path].empty(), "Q5-5 head-only Graph is empty");
  const std::string report = std::getenv("BQ56_HEAD_SMALL_H0") ?
      RunQ56HeadSmallSessions(graph_path, fixture_root, output_root) :
      RunQ55HeadReplaySessions(graph_path, fixture_root, output_root, 0);
  g_graph_model_data.erase(graph_path);
  return report;
}

class MatmulLanguageHeadBackend final : public language_output::HeadBackend {
 public:
  struct Chunk {
    std::size_t start = 0;
    std::size_t count = 0;
    std::unique_ptr<b4::MatMulContext> context;
  };

  explicit MatmulLanguageHeadBackend(const std::string& weight_path,
                                     const std::string& layout = "FULL")
      : weight_path_(weight_path), layout_(layout) {
    Require(layout_ == "FULL" || layout_ == "CHUNK16",
            "BQ413 MatMul head layout must be FULL or CHUNK16");
    Require(!weight_path_.empty(), "BQ413 MatMul head weight path is empty");
    weight_sha256_ = adapter::sha256_file(weight_path_);
    const auto init_started = Clock::now();
    if (layout_ == "FULL") {
      b4::LinearWeight weight = LoadFullHeadWeight(weight_path_, "BQ413_LANGUAGE_HEAD_FULL");
      chunks_.push_back({0, kVocabulary, adapter::create_language_head_backend(
          std::move(weight), "BQ413_LANGUAGE_HEAD_FULL", 1)});
    } else {
      InitializeChunked(weight_path_);
    }
    init_wall_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - init_started).count();
    const std::size_t count = std::accumulate(chunks_.begin(), chunks_.end(), std::size_t{0},
        [](std::size_t sum, const Chunk& chunk) { return sum + chunk.count; });
    Require(count == kVocabulary && !chunks_.empty(),
            "BQ413 MatMul head context set does not cover the complete vocabulary");
  }

  std::vector<float> Compute(const float* normalized_hidden, std::size_t vocabulary,
                             std::size_t width) override {
    Require(normalized_hidden != nullptr && vocabulary == kVocabulary && width == kHidden,
            "MatMul language head received a shape outside the frozen Qwen contract");
    Require(!closed_, "MatMul language head was already closed");
    for (std::size_t i = 0; i < width; ++i)
      Require(std::isfinite(normalized_hidden[i]), "non-finite MatMul head input");
    std::vector<float> logits(vocabulary);
    for (Chunk& chunk : chunks_) {
      Require(chunk.context != nullptr && chunk.count > 0 && chunk.start + chunk.count <= vocabulary,
              "MatMul head chunk ownership or vocabulary range is invalid");
      (void)chunk.context->linear(normalized_hidden, logits.data() + chunk.start,
                                  chunk.count, true);
    }
    for (float value : logits)
      Require(std::isfinite(value), "non-finite MatMul language head logit");
    if (post_compute_fault_armed_) {
      post_compute_fault_armed_ = false;
      throw std::runtime_error("BQ413_INJECTED_HEAD_AFTER_MATMUL_LOGITS_BEFORE_RETURN");
    }
    ++compute_count_;
    return logits;
  }

  const char* Name() const noexcept override { return "MATMUL"; }
  void ArmPostComputeFaultForTest() { post_compute_fault_armed_ = true; }
  std::size_t context_count() const { return chunks_.size(); }
  double init_wall_ms() const { return init_wall_ms_; }
  double close_wall_ms() const { return close_wall_ms_; }
  std::size_t close_success_count() const { return close_success_count_; }
  bool close_succeeded() const { return close_success_count_ == chunks_.size(); }
  const std::string& layout() const { return layout_; }
  const std::string& weight_sha256() const { return weight_sha256_; }
  bool LastInputMatchesFp16(const float* input, std::size_t width) const {
    if (chunks_.empty() || !input || width != kHidden || !chunks_.front().context) return false;
    const std::vector<std::uint16_t>& consumed = chunks_.front().context->last_a();
    if (consumed.size() != width) return false;
    for (std::size_t i = 0; i < width; ++i)
      if (consumed[i] != b3::float_to_half(input[i])) return false;
    return true;
  }
  std::vector<std::uint16_t> LastInputFp16() const {
    if (chunks_.empty() || !chunks_.front().context) return {};
    return chunks_.front().context->last_a();
  }
  std::string LastCallStatusJson() const {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < chunks_.size(); ++i) {
      const auto& chunk = chunks_[i];
      if (i) out << ",";
      out << "{\"start\":" << chunk.start << ",\"count\":" << chunk.count
          << ",\"a_to_device\":" << chunk.context->last_a_to_device_rc()
          << ",\"c_to_device_attempted\":"
          << (chunk.context->last_c_to_device_attempted() ? "true" : "false")
          << ",\"c_to_device\":" << chunk.context->last_c_to_device_rc()
          << ",\"run\":" << chunk.context->last_run_rc()
          << ",\"c_from_device\":" << chunk.context->last_c_from_device_rc()
          << ",\"guards_ok\":" << (chunk.context->guards_ok(true) ? "true" : "false") << "}";
    }
    out << "]";
    return out.str();
  }
  std::string ResourcesJson() const {
    std::ostringstream out;
    out << "{\"layout\":" << Quote(layout_) << ",\"weight_path\":" << Quote(weight_path_)
        << ",\"weight_sha256\":" << Quote(weight_sha256_)
        << ",\"weight_bytes\":" << (kHidden * kVocabulary * sizeof(std::uint16_t))
        << ",\"context_count\":" << chunks_.size() << ",\"weight_uploads_total\":";
    std::size_t upload_count = 0;
    for (const auto& chunk : chunks_) upload_count += chunk.context->cold().weight_upload_count;
    out << upload_count << ",\"contexts\":[";
    for (std::size_t i = 0; i < chunks_.size(); ++i) {
      const Chunk& chunk = chunks_[i];
      const auto& attrs = chunk.context->io_attrs();
      const auto regions = chunk.context->user_memory_regions();
      if (i) out << ",";
      out << "{\"owner\":" << Quote(chunk.context->weight().spec.name)
          << ",\"start\":" << chunk.start << ",\"N\":" << chunk.count
          << ",\"K\":" << kHidden << ",\"M\":1,\"queried\":{\"A\":["
          << attrs.front().A.dims[0] << "," << attrs.front().A.dims[1] << "],\"B\":["
          << attrs.front().B.dims[0] << "," << attrs.front().B.dims[1] << "],\"C\":["
          << attrs.front().C.dims[0] << "," << attrs.front().C.dims[1] << "]}"
          << ",\"memory\":{\"A\":" << regions[0].bytes << ",\"B\":" << regions[1].bytes
          << ",\"C\":" << regions[2].bytes << "},\"weight_bind_count\":"
          << chunk.context->cold().weight_bind_count << ",\"weight_upload_count\":"
          << chunk.context->cold().weight_upload_count << ",\"C_sync\":"
          << Quote(b4::c_memory_mode_name(chunk.context->c_memory_mode())) << "}";
    }
    out << "]}";
    return out.str();
  }
  bool Close() noexcept {
    if (closed_) return close_succeeded();
    const auto started = Clock::now();
    close_success_count_ = 0;
    for (Chunk& chunk : chunks_) {
      if (chunk.context && chunk.context->close()) ++close_success_count_;
    }
    close_wall_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    closed_ = true;
    return close_succeeded();
  }

 private:
  static constexpr std::size_t kVocabulary = 248320;
  static b4::LinearWeight LoadFullHeadWeight(const std::string& path, const std::string& name) {
    std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
    Require(static_cast<bool>(in), "cannot open MatMul language head weight " + path);
    const std::streamoff expected = static_cast<std::streamoff>(kHidden * kVocabulary * sizeof(std::uint16_t));
    Require(in.tellg() == expected, "MatMul language head weight byte count mismatch");
    b4::LinearWeight weight;
    weight.spec = {name, static_cast<int>(kHidden), static_cast<int>(kVocabulary), false};
    weight.b_kn.resize(kHidden * kVocabulary);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(weight.b_kn.data()), expected);
    Require(static_cast<bool>(in), "MatMul language head full-width weight read failed");
    return weight;
  }
  void InitializeChunked(const std::string& path) {
    constexpr std::size_t kChunkN = 16384;
    std::vector<std::uint16_t> full = LoadFullHeadWeight(path, "BQ413_LANGUAGE_HEAD_CHUNK_SOURCE").b_kn;
    for (std::size_t start = 0; start < kVocabulary; start += kChunkN) {
      const std::size_t count = std::min(kChunkN, kVocabulary - start);
      const std::string name = "BQ413_LANGUAGE_HEAD_CHUNK" +
          (chunks_.size() < 10 ? std::string("0") : std::string()) + std::to_string(chunks_.size());
      b4::LinearWeight weight;
      weight.spec = {name, static_cast<int>(kHidden), static_cast<int>(count), false};
      weight.b_kn.resize(kHidden * count);
      for (std::size_t row = 0; row < kHidden; ++row)
        std::copy_n(full.data() + row * kVocabulary + start, count,
                    weight.b_kn.data() + row * count);
      Chunk chunk;
      chunk.start = start;
      chunk.count = count;
      chunk.context = adapter::create_language_head_backend(std::move(weight), name, 1);
      chunks_.push_back(std::move(chunk));
    }
    full.clear();
    full.shrink_to_fit();
  }

  std::string weight_path_;
  std::string weight_sha256_;
  std::string layout_;
  std::vector<Chunk> chunks_;
  double init_wall_ms_ = 0.0;
  double close_wall_ms_ = 0.0;
  std::size_t close_success_count_ = 0;
  std::size_t compute_count_ = 0;
  bool post_compute_fault_armed_ = false;
  bool closed_ = false;
};

struct HeadProbeFixture {
  std::string id;
  std::vector<float> normalized_hidden;
  std::vector<float> c0_logits;
  std::vector<float> captured_graph_logits;
  std::vector<float> measured_graph_logits;
  double c0_ms = 0.0;
  double graph_ms = 0.0;
  std::string timing_order;
  std::string last_graph_api_rc;
};

std::string HeadProbeAttrJson(const rknn_tensor_attr& attr) {
  std::ostringstream out;
  out << "{\"name\":" << Quote(attr.name) << ",\"shape\":" << ShapeJson(AttrDims(attr))
      << ",\"dtype\":" << Quote(TypeName(attr.type))
      << ",\"fmt\":" << static_cast<int>(attr.fmt)
      << ",\"n_elems\":" << attr.n_elems << ",\"size\":" << attr.size
      << ",\"size_with_stride\":" << attr.size_with_stride
      << ",\"w_stride\":" << attr.w_stride << ",\"h_stride\":" << attr.h_stride << '}';
  return out.str();
}

std::string HeadProbeSampleName(std::size_t index) {
  static const std::vector<std::string> names{
      "H04_P24", "H04_D25", "H04_D32", "H04_D39",
      "Q48_P24", "Q48_D25", "Q48_D32", "Q48_D39"};
  Require(index < names.size(), "head probe fixture index is outside the frozen eight-entry set");
  return names[index];
}

std::size_t CurrentRssKiB() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.compare(0, 6, "VmRSS:") != 0) continue;
    std::istringstream row(line.substr(6));
    std::size_t value = 0;
    if (row >> value) return value;
    return 0;
  }
  return 0;
}

std::string RunHeadProbe(const std::string& graph_package_root, const std::string& input_root,
                         const std::string& output_root, std::size_t process_index) {
  Require(process_index < 3, "head probe process index must be one of 0, 1, 2");
  const char* capture_env = std::getenv("BQ4_CAPTURE_ARTIFACTS");
  Require(capture_env != nullptr && std::string(capture_env) == "0",
          "head probe requires BQ4_CAPTURE_ARTIFACTS=0; its bounded IO evidence is separately enabled internally");
  Require(g_bq413_head_backend == "GRAPH", "head probe requires the selected Graph candidate");
  const char* init_fault_env = std::getenv("BQ413_HEAD_INIT_FAULT");
  Require(init_fault_env != nullptr && std::string(init_fault_env) == "1",
          "head probe requires the planned one-shot partial-initialization fault audit");
  const std::string graph_path = g_bq413_head_graph_path.empty()
      ? graph_package_root + "/graphs/B/LANGUAGE_HEAD.rknn" : g_bq413_head_graph_path;
  MakeDir(output_root);

  const FileMap input_files = LoadFileManifest(input_root);
  VerifyPackageFile(input_root, "token_embedding.f32le.bin", input_files);
  g_embedding_table = ReadF32(input_root + "/token_embedding.f32le.bin");
  Require(g_embedding_table.size() == 248320u * kHidden,
          "head probe CPU reference embedding does not cover the frozen [248320,1024] table");

  std::vector<HeadProbeFixture> fixtures(8);
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    HeadProbeFixture& fixture = fixtures[i];
    fixture.id = HeadProbeSampleName(i);
    const std::string prefix = input_root + "/head_fixtures/" + fixture.id;
    VerifyPackageFile(input_root, "head_fixtures/" + fixture.id +
        "_normalized_hidden_fp32le.bin", input_files);
    VerifyPackageFile(input_root, "head_fixtures/" + fixture.id +
        "_c0_logits_fp32le.bin", input_files);
    fixture.normalized_hidden = ReadF32(prefix + "_normalized_hidden_fp32le.bin");
    fixture.c0_logits = ReadF32(prefix + "_c0_logits_fp32le.bin");
    Require(fixture.normalized_hidden.size() == kHidden && fixture.c0_logits.size() == 248320u,
            "head probe fixture has incomplete input or vocabulary coverage: " + fixture.id);
  }

  // Load and query exactly one Engine-owned Graph context; no Block MatMul contexts are created.
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  Require(!g_graph_model_data[graph_path].empty(), "head Graph model is empty");
  g_bq413_head_init_fault_model_path = graph_path;
  const std::size_t fd_before_init_fault = CountFds();
  g_bq413_head_init_fault_enabled = true;
  g_capture_graph_init_unwind_rc = true;
  g_last_graph_init_unwind_rc = -1;
  bool init_fault_caught = false;
  std::string init_fault_message;
  const auto init_fault_started = Clock::now();
  try {
    (void)InitializeGraphSession(graph_path);
  } catch (const std::exception& error) {
    init_fault_message = error.what();
    init_fault_caught = init_fault_message == "BQ413_INJECTED_HEAD_AFTER_RKNN_INIT";
  }
  if (g_graph_sessions.count(graph_path)) {
    g_capture_graph_init_unwind_rc = false;
    (void)CloseGraphSessions();
  }
  const double init_fault_wall_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - init_fault_started).count();
  const int init_fault_destroy_rc = g_last_graph_init_unwind_rc;
  g_bq413_head_init_fault_enabled = false;
  g_capture_graph_init_unwind_rc = false;
  g_bq413_head_init_fault_model_path.clear();
  const std::size_t fd_after_init_fault = CountFds();
  Require(init_fault_caught && init_fault_destroy_rc == RKNN_SUCC &&
              !g_graph_sessions.count(graph_path) && !g_graph_codecs.count(graph_path),
          "partial head Graph initialization did not destroy its context and leave no Engine entry");

  g_persist_graph_sessions = true;
  ++g_engine_generation; bq58::engine_generation = g_engine_generation;
  const std::size_t fd_before_init = CountFds();
  const std::size_t rss_before_graph_init_kib = CurrentRssKiB();
  const auto init_started = Clock::now();
  const double init_reported_ms = InitializeGraphSession(graph_path);
  const double init_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - init_started).count();
  const std::size_t rss_after_graph_init_kib = CurrentRssKiB();
  const auto codec_it = g_graph_codecs.find(graph_path);
  Require(codec_it != g_graph_codecs.end(), "head probe Graph query codec was not retained by Engine");
  const GraphCodec codec = codec_it->second;
  Require(codec.input_attrs.size() == 1 && codec.output_attrs.size() == 1,
          "head probe Graph must have exactly one input and one output");
  const rknn_tensor_attr& input_attr = codec.input_attrs.front();
  const rknn_tensor_attr& output_attr = codec.output_attrs.front();
  Require(std::string(input_attr.name) == "normalized_hidden" &&
              AttrDims(input_attr) == std::vector<uint32_t>{1, 1024} &&
              input_attr.n_elems == 1024 && input_attr.type == RKNN_TENSOR_FLOAT16 &&
              input_attr.size == 1024 * sizeof(std::uint16_t),
          "head probe queried input must be compact FP16 normalized_hidden [1,1024]");
  Require(std::string(output_attr.name) == "logits" &&
              AttrDims(output_attr) == std::vector<uint32_t>{1, 248320} &&
              output_attr.n_elems == 248320 &&
              (output_attr.type == RKNN_TENSOR_FLOAT16 || output_attr.type == RKNN_TENSOR_FLOAT32),
          "head probe queried output must cover logits [1,248320] as native FP16 or FP32");
  GraphLanguageHeadBackend backend(graph_path);

  std::vector<std::string> input_consumption_rows;
  input_consumption_rows.reserve(fixtures.size());
  g_timing_fastpath = false;
  g_collect_profile = true;
  const bool persist_probe_raw = process_index == 0;
  g_capture_artifacts = persist_probe_raw;
  for (HeadProbeFixture& fixture : fixtures) {
    TensorMap logical_inputs;
    logical_inputs.emplace("normalized_hidden", FloatTensor({1, 1024}, fixture.normalized_hidden));
    const std::string audit_dir = output_root + "/consumption/" + fixture.id;
    const GraphResult observed = RunGraph(graph_path, audit_dir, logical_inputs,
                                          {{"logits", {1, 248320}}});
    std::vector<uint16_t> expected_half(fixture.normalized_hidden.size());
    for (std::size_t j = 0; j < expected_half.size(); ++j)
      expected_half[j] = b3::float_to_half(fixture.normalized_hidden[j]);
    const std::size_t expected_input_bytes = expected_half.size() * sizeof(uint16_t);
    const std::string consumed_path = audit_dir + "/consumed_input_0.bin";
    std::string consumed_sha;
    if (persist_probe_raw) {
      const std::vector<uint8_t> consumed = ReadBytes(consumed_path);
      const std::vector<uint8_t> expected_bytes(
          reinterpret_cast<const uint8_t*>(expected_half.data()),
          reinterpret_cast<const uint8_t*>(expected_half.data()) + expected_input_bytes);
      Require(consumed == expected_bytes,
              "Graph consumed FP16 head input bytes differ from the frozen Host cast for " + fixture.id);
      consumed_sha = adapter::sha256_file(consumed_path);
    } else {
      Require(observed.input_profile_rows.size() == 1 &&
                  observed.input_profile_rows.front().find("\"consumed_bytes\":2048") != std::string::npos,
              "head probe queried input conversion did not consume 2048 FP16 bytes for " + fixture.id);
    }
    fixture.captured_graph_logits = observed.outputs.at("logits").f32;
    std::ostringstream row;
    row << "{\"id\":" << Quote(fixture.id) << ",\"bytes\":" << expected_input_bytes
        << ",\"raw_persisted\":" << (persist_probe_raw ? "true" : "false")
        << ",\"sha256\":" << (persist_probe_raw ? Quote(consumed_sha) : "null")
        << ",\"matches_b3_float_to_half\":" << (persist_probe_raw ? "true" : "null")
        << ",\"profile\":[";
    for (std::size_t i = 0; i < observed.input_profile_rows.size(); ++i)
      row << (i ? "," : "") << observed.input_profile_rows[i];
    row << "],\"api_rc\":{\"inputs_set\":" << observed.inputs_set_rc
        << ",\"run\":" << observed.run_rc << ",\"outputs_get\":" << observed.outputs_get_rc
        << ",\"outputs_release\":" << observed.outputs_release_rc << "}}";
    input_consumption_rows.push_back(row.str());
  }
  g_capture_artifacts = false;
  g_collect_profile = false;
  g_timing_fastpath = true;

  // Audit OutputLease unwinding after an injected post-outputs_get exception,
  // followed by an exact same-input retry on the still-owned Engine context.
  const std::vector<float> lease_control = backend.Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  g_fault_point = "after_outputs_get";
  g_fault_graph_contains = "LANGUAGE_HEAD";
  bool lease_exception_caught = false;
  std::string lease_exception_message;
  try {
    (void)backend.Compute(fixtures.front().normalized_hidden.data(), 248320, kHidden);
  } catch (const std::exception& error) {
    lease_exception_message = error.what();
    lease_exception_caught = lease_exception_message.find("BQ4_INJECTED_AFTER_OUTPUTS_GET") != std::string::npos;
  }
  const int lease_unwind_rc = g_last_output_lease_unwind_rc;
  g_fault_point.clear();
  g_fault_graph_contains.clear();
  Require(lease_exception_caught && lease_unwind_rc == RKNN_SUCC,
          "head output lease did not release successfully after the injected post-get exception");
  const std::vector<float> lease_retry = backend.Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool lease_retry_exact = std::memcmp(lease_control.data(), lease_retry.data(),
      lease_control.size() * sizeof(float)) == 0;
  Require(lease_retry_exact, "head same-input retry after output-lease exception changed complete logits");

  // Two complete-entry warm cycles over all eight inputs. These are separate
  // from the eight interleaved timing pairs below.
  for (std::size_t cycle = 0; cycle < 2; ++cycle) {
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      HeadProbeFixture& fixture = fixtures[i];
      auto warm_cpu = [&]() {
        const std::vector<float> logits = language_output::FullVocabularyLogits(
            fixture.normalized_hidden.data(), g_embedding_table.data(), 248320, kHidden);
        Require(logits.size() == fixture.c0_logits.size(), "head probe CPU warm output is incomplete");
      };
      auto warm_graph = [&]() {
        const std::vector<float> logits = backend.Compute(fixture.normalized_hidden.data(), 248320, kHidden);
        Require(logits.size() == fixture.c0_logits.size(), "head probe Graph warm output is incomplete");
      };
      const bool cpu_first = ((cycle + i + process_index) % 2) == 0;
      if (cpu_first) { warm_cpu(); warm_graph(); } else { warm_graph(); warm_cpu(); }
    }
  }

  std::ostringstream timing_rows;
  timing_rows << '[';
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    HeadProbeFixture& fixture = fixtures[i];
    auto run_cpu = [&]() {
      const auto started = Clock::now();
      std::vector<float> logits = language_output::FullVocabularyLogits(
          fixture.normalized_hidden.data(), g_embedding_table.data(), 248320, kHidden);
      const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
      return std::make_pair(elapsed, std::move(logits));
    };
    auto run_graph = [&]() {
      const auto started = Clock::now();
      std::vector<float> logits = backend.Compute(fixture.normalized_hidden.data(), 248320, kHidden);
      const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
      return std::make_pair(elapsed, std::move(logits));
    };
    std::pair<double, std::vector<float>> cpu_result;
    std::pair<double, std::vector<float>> graph_result;
    const bool cpu_first = ((process_index + i) % 2) == 0;
    if (cpu_first) {
      cpu_result = run_cpu();
      graph_result = run_graph();
      fixture.timing_order = "C0_then_GRAPH";
    } else {
      graph_result = run_graph();
      cpu_result = run_cpu();
      fixture.timing_order = "GRAPH_then_C0";
    }
    fixture.c0_ms = cpu_result.first;
    fixture.graph_ms = graph_result.first;
    fixture.measured_graph_logits = std::move(graph_result.second);
    fixture.last_graph_api_rc = backend.LastCallStatusJson();
    Require(cpu_result.second.size() == fixture.c0_logits.size() &&
                std::memcmp(cpu_result.second.data(), fixture.c0_logits.data(),
                            fixture.c0_logits.size() * sizeof(float)) == 0,
            "timed C0 CPU head differs bitwise from its captured output: " + fixture.id);
    Require(std::memcmp(fixture.measured_graph_logits.data(), fixture.captured_graph_logits.data(),
                        fixture.measured_graph_logits.size() * sizeof(float)) == 0,
            "head Graph output changed between captured, warm, and measured calls: " + fixture.id);
    const std::string candidate_path = output_root + "/" + fixture.id + "_candidate_logits.f32le.bin";
    if (persist_probe_raw)
      WriteOwnedBytes(candidate_path, fixture.measured_graph_logits.data(),
                      fixture.measured_graph_logits.size() * sizeof(float));
    timing_rows << (i ? "," : "") << std::setprecision(12)
        << "{\"id\":" << Quote(fixture.id) << ",\"process_index\":" << process_index
        << ",\"order\":" << Quote(fixture.timing_order) << ",\"c0_ms\":" << fixture.c0_ms
        << ",\"graph_ms\":" << fixture.graph_ms << ",\"graph_api_rc\":" << fixture.last_graph_api_rc
        << ",\"candidate_logits\":";
    if (persist_probe_raw)
      timing_rows << "{\"path\":" << Quote(candidate_path)
          << ",\"bytes\":" << fixture.measured_graph_logits.size() * sizeof(float)
          << ",\"sha256\":" << Quote(adapter::sha256_file(candidate_path)) << '}';
    else
      timing_rows << "null";
    timing_rows << '}';
  }
  timing_rows << ']';

  std::vector<float> zero(kHidden, 0.0f);
  const std::vector<float> zero_logits = backend.Compute(zero.data(), 248320, kHidden);
  const bool zero_exact = std::all_of(zero_logits.begin(), zero_logits.end(),
                                      [](float value) { return value == 0.0f; });
  const std::int64_t zero_argmax = language_output::GreedyArgmax(zero_logits.data(), zero_logits.size());
  const std::vector<float> first_replay_a = backend.Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const std::vector<float> after_zero = backend.Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool after_zero_exact = std::memcmp(first_replay_a.data(), after_zero.data(),
      first_replay_a.size() * sizeof(float)) == 0;
  std::vector<float> negative = fixtures.front().normalized_hidden;
  for (float& value : negative) value = -value;
  const std::vector<float> negative_a = backend.Compute(negative.data(), 248320, kHidden);
  const std::vector<float> negative_b = backend.Compute(negative.data(), 248320, kHidden);
  const bool negative_exact = std::memcmp(negative_a.data(), negative_b.data(),
      negative_a.size() * sizeof(float)) == 0;
  Require(zero_exact && zero_argmax == 0 && after_zero_exact && negative_exact,
          "head Graph zero/sign/replay control failed");
  const std::string zero_path = output_root + "/zero_candidate_logits.f32le.bin";
  const std::string negative_path = output_root + "/negative_first_candidate_logits.f32le.bin";
  if (persist_probe_raw) {
    WriteOwnedBytes(zero_path, zero_logits.data(), zero_logits.size() * sizeof(float));
    WriteOwnedBytes(negative_path, negative_a.data(), negative_a.size() * sizeof(float));
  }

  const std::size_t graph_model_bytes = g_graph_model_data.at(graph_path).size();
  const std::size_t embedding_bytes = g_embedding_table.size() * sizeof(float);
  const std::size_t fd_before_close_generation1 = CountFds();
  const auto close_generation1_started = Clock::now();
  const std::string graph_close_generation1 = CloseGraphSessions();
  const double close_generation1_wall_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - close_generation1_started).count();
  const std::size_t fd_after_close_generation1 = CountFds();

  ++g_engine_generation; bq58::engine_generation = g_engine_generation;
  g_persist_graph_sessions = true;
  const std::size_t fd_before_rebuild = CountFds();
  const auto rebuild_init_started = Clock::now();
  const double rebuild_init_reported_ms = InitializeGraphSession(graph_path);
  const double rebuild_init_wall_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - rebuild_init_started).count();
  const std::vector<float> replay_after_rebuild = backend.Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool rebuild_replay_exact = std::memcmp(first_replay_a.data(), replay_after_rebuild.data(),
      first_replay_a.size() * sizeof(float)) == 0;
  const std::size_t fd_before_close_generation2 = CountFds();
  const auto close_generation2_started = Clock::now();
  const std::string graph_close_generation2 = CloseGraphSessions();
  const double close_generation2_wall_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - close_generation2_started).count();
  const std::size_t fd_after_close_generation2 = CountFds();
  const std::size_t rss_after_close_kib = CurrentRssKiB();
  Require(rebuild_replay_exact && g_graph_sessions.empty(),
          "second head Engine generation did not reproduce the first generation output or close cleanly");

  g_graph_model_data.erase(graph_path);
  g_embedding_table.clear();
  g_embedding_table.shrink_to_fit();
  g_persist_graph_sessions = false;

  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ413_HEAD_ONLY_PROBE_V01\",\"status\":\"PASS\""
      << ",\"process_index\":" << process_index << ",\"head_context_count\":1"
      << ",\"max_live_head_contexts\":1,\"head_context_init_attempts\":3"
      << ",\"block_matmul_context_count\":0,\"graph_path\":" << Quote(graph_path)
      << ",\"graph_sha256\":" << Quote(adapter::sha256_file(graph_path))
      << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
      << ",\"binary_sha256\":" << Quote(g_binary_sha)
      << ",\"sdk_version\":{\"api\":" << Quote(codec.api_version)
      << ",\"driver\":" << Quote(codec.driver_version) << '}'
      << ",\"graph_memory_bytes\":{\"weight\":" << codec.weight_bytes
      << ",\"internal\":" << codec.internal_bytes << ",\"dma\":" << codec.dma_bytes << '}'
      << ",\"head_init_partial_fault\":{\"injected_after_rknn_init\":true"
      << ",\"exception_caught\":" << (init_fault_caught ? "true" : "false")
      << ",\"message\":" << Quote(init_fault_message)
      << ",\"rknn_destroy_rc\":" << init_fault_destroy_rc
      << ",\"wall_ms\":" << init_fault_wall_ms
      << ",\"fd_before\":" << fd_before_init_fault
      << ",\"fd_after\":" << fd_after_init_fault << '}'
      << ",\"query\":{\"input\":" << HeadProbeAttrJson(input_attr)
      << ",\"output\":" << HeadProbeAttrJson(output_attr)
      << ",\"sdk_query_rc\":" << codec.sdk_query_rc << ",\"mem_query_rc\":" << codec.mem_query_rc << '}'
      << ",\"init\":{\"wall_ms\":" << init_wall_ms << ",\"rknn_init_ms\":" << init_reported_ms
      << ",\"graph_model_bytes\":" << graph_model_bytes
      << ",\"embedding_bytes_resident\":" << embedding_bytes
      << ",\"rss_before_graph_init_kib\":" << rss_before_graph_init_kib
      << ",\"rss_after_graph_init_kib\":" << rss_after_graph_init_kib
      << ",\"fd_before\":" << fd_before_init << ",\"fd_after\":" << fd_before_close_generation1 << '}'
      << ",\"input_consumption\":[";
  for (std::size_t i = 0; i < input_consumption_rows.size(); ++i)
    report << (i ? "," : "") << input_consumption_rows[i];
  report << "],\"warm_cycles\":2,\"timings\":" << timing_rows.str()
      << ",\"full_logits_and_consumed_bytes_persisted\":" << (persist_probe_raw ? "true" : "false")
      << ",\"controls\":{\"zero_all_exact_zero\":" << (zero_exact ? "true" : "false")
      << ",\"zero_argmax\":" << zero_argmax
      << ",\"nonzero_zero_replay_bitwise_equal\":" << (after_zero_exact ? "true" : "false")
      << ",\"negative_replay_bitwise_equal\":" << (negative_exact ? "true" : "false")
      << ",\"zero_logits_sha256\":" << (persist_probe_raw ? Quote(adapter::sha256_file(zero_path)) : "null")
      << ",\"negative_logits_sha256\":" << (persist_probe_raw ? Quote(adapter::sha256_file(negative_path)) : "null") << '}'
      << ",\"output_lease_fault_audit\":{\"injected_after_outputs_get\":true"
      << ",\"exception_caught\":" << (lease_exception_caught ? "true" : "false")
      << ",\"message\":" << Quote(lease_exception_message)
      << ",\"release_rc\":" << lease_unwind_rc
      << ",\"same_input_retry_bitwise_equal\":" << (lease_retry_exact ? "true" : "false") << '}'
      << ",\"two_generation_rebuild\":{\"generation1_destroy_wall_ms\":" << close_generation1_wall_ms
      << ",\"generation1_fd_before\":" << fd_before_close_generation1
      << ",\"generation1_fd_after\":" << fd_after_close_generation1
      << ",\"generation1_destroy\":" << graph_close_generation1
      << ",\"generation2_init_wall_ms\":" << rebuild_init_wall_ms
      << ",\"generation2_rknn_init_ms\":" << rebuild_init_reported_ms
      << ",\"generation2_fd_before\":" << fd_before_rebuild
      << ",\"generation2_fd_after_init\":" << fd_before_close_generation2
      << ",\"generation2_same_input_bitwise_equal\":" << (rebuild_replay_exact ? "true" : "false")
      << ",\"generation2_destroy_wall_ms\":" << close_generation2_wall_ms
      << ",\"generation2_fd_before_destroy\":" << fd_before_close_generation2
      << ",\"generation2_fd_after_destroy\":" << fd_after_close_generation2
      << ",\"generation2_destroy\":" << graph_close_generation2 << '}'
      << ",\"close\":{\"rss_after_close_kib\":" << rss_after_close_kib
      << ",\"graph_model_bytes_freed_from_owner\":" << graph_model_bytes
      << ",\"embedding_bytes_freed_from_probe_owner\":" << embedding_bytes << "}}";
  return report.str();
}

std::string GraphTimingJson(const GraphResult& graph) {
  std::ostringstream out;
  out << std::setprecision(12)
      << "{\"input_conversion_ms\":" << graph.input_conversion_ms
      << ",\"inputs_set_ms\":" << graph.inputs_set_ms
      << ",\"run_api_ms\":" << graph.run_ms
      << ",\"outputs_get_api_ms\":" << graph.outputs_get_ms
      << ",\"output_copy_layout_ms\":" << graph.output_copy_ms
      << ",\"outputs_release_api_ms\":" << graph.outputs_release_ms
      << ",\"graph_call_total_ms\":" << graph.total_ms
      << ",\"phase_switch_ms\":" << graph.phase_switch_ms
      << ",\"destroy_deferred\":" << (graph.destroy_deferred ? "true" : "false")
      << ",\"api_rc\":{\"inputs_set\":" << graph.inputs_set_rc
      << ",\"run\":" << graph.run_rc << ",\"outputs_get\":" << graph.outputs_get_rc
      << ",\"outputs_release\":" << graph.outputs_release_rc << "}}";
  return out.str();
}

std::vector<float> CausalMask(std::size_t length) {
  std::vector<float> values(length * length);
  for (std::size_t q = 0; q < length; ++q) for (std::size_t k = 0; k < length; ++k)
    values[q * length + k] = k <= q ? 0.0f : std::numeric_limits<float>::lowest();
  return values;
}

Tensor PositionIds(std::size_t position, std::size_t length) {
  std::vector<int64_t> values(4 * length);
  for (std::size_t group = 0; group < 4; ++group) for (std::size_t j = 0; j < length; ++j)
    values[group * length + j] = static_cast<int64_t>(position + j);
  return IntTensor({4, 1, static_cast<uint32_t>(length)}, std::move(values));
}

Tensor StepMask(std::size_t past) {
  return FloatTensor({1, 1, 1, static_cast<uint32_t>(past + 1)}, std::vector<float>(past + 1, 0.0f));
}

std::vector<float> PackFaState(const std::vector<float>& state_values, std::size_t past) {
  Require(state_values.size() >= past * 512u, "FA state shorter than committed prefix");
  std::vector<float> packed(2u * past * 256u);
  for (std::size_t t = 0; t < past; ++t) for (std::size_t h = 0; h < 2; ++h)
    for (std::size_t d = 0; d < 256; ++d)
      packed[(h * past + t) * 256 + d] = state_values[t * 512 + h * 256 + d];
  return packed;
}

void StageGdn(state::RequestState::Transaction* tx, std::size_t layer,
              const Tensor& conv, const Tensor& recurrent) {
  state::LayerRequestState& pending = tx->Layer(layer);
  Require(conv.f32.size() == pending.convolution_history.size() &&
          recurrent.f32.size() == pending.recurrent_matrix.size(), "GDN output state shape mismatch");
  pending.convolution_history = conv.f32; pending.recurrent_matrix = recurrent.f32;
}

void StageFaPrefill(state::RequestState::Transaction* tx, std::size_t layer,
                    const Tensor& key, const Tensor& value, std::size_t length) {
  Require(IsFaLayer(layer), "FA Prefill state routed to a non-FA ModelSpec layer");
  state::LayerRequestState& pending = tx->Layer(layer);
  Require(key.shape == std::vector<uint32_t>{1, 2, static_cast<uint32_t>(length), 256} && key.f32.size() == length * 512 &&
          value.shape == key.shape && value.f32.size() == key.f32.size(), "FA Prefill state shape mismatch");
  for (std::size_t t = 0; t < length; ++t) for (std::size_t h = 0; h < 2; ++h)
    for (std::size_t d = 0; d < 256; ++d) {
      pending.keys[t * 512 + h * 256 + d] = key.f32[(h * length + t) * 256 + d];
      pending.values[t * 512 + h * 256 + d] = value.f32[(h * length + t) * 256 + d];
    }
}

void StageFaPrefill(state::RequestState::Transaction* tx, const Tensor& key, const Tensor& value,
                    std::size_t length) {
  StageFaPrefill(tx, 3, key, value, length);
}

void StageFaDecode(state::RequestState::Transaction* tx, std::size_t layer, std::size_t position,
                   const Tensor& key, const Tensor& value) {
  Require(IsFaLayer(layer), "FA Decode state routed to a non-FA ModelSpec layer");
  state::LayerRequestState& pending = tx->Layer(layer);
  const std::size_t length = position + 1;
  Require(key.shape == std::vector<uint32_t>{1, 2, static_cast<uint32_t>(length), 256} && key.f32.size() == length * 512 &&
          value.shape == key.shape && value.f32.size() == key.f32.size(), "FA Decode state shape mismatch");
  // Preserve the committed prefix at its current precision; copy only the new K/V row.
  for (std::size_t h = 0; h < 2; ++h) for (std::size_t d = 0; d < 256; ++d) {
    pending.keys[position * 512 + h * 256 + d] = key.f32[(h * length + position) * 256 + d];
    pending.values[position * 512 + h * 256 + d] = value.f32[(h * length + position) * 256 + d];
  }
}

void StageFaDecode(state::RequestState::Transaction* tx, std::size_t position,
                   const Tensor& key, const Tensor& value) {
  StageFaDecode(tx, 3, position, key, value);
}

std::string StateInventoryJson(const state::RequestState::Transaction& tx) {
  std::ostringstream out; out << "{\"shadow_vector_count\":" << (2 * g_active_layers.size()) << ",\"layers\":[";
  std::size_t shadow_copy_bytes = 0;
  for (std::size_t i = 0; i < g_active_layers.size(); ++i) {
    const std::size_t layer = g_active_layers[i];
    const state::LayerRequestState& current = tx.ReadLayer(layer);
    if (i) out << ',';
    if (IsGdnLayer(layer)) {
      const std::size_t conv_f32 = current.convolution_history.size() * sizeof(float);
      const std::size_t state_f32 = current.recurrent_matrix.size() * sizeof(float);
      shadow_copy_bytes += conv_f32 + state_f32;
      out << "{\"layer\":" << layer << ",\"kind\":\"GDN\",\"conv_shadow_bytes_fp32\":" << conv_f32
          << ",\"S_shadow_bytes_fp32\":" << state_f32
          << ",\"conv_expected_consumed_bytes_fp16\":" << current.convolution_history.size() * sizeof(uint16_t)
          << ",\"S_expected_consumed_bytes_fp16\":" << current.recurrent_matrix.size() * sizeof(uint16_t) << '}';
    } else {
      const std::size_t key_capacity = current.keys.size() * sizeof(float);
      const std::size_t value_capacity = current.values.size() * sizeof(float);
      const std::size_t valid_cache_fp32 = current.valid_tokens * 512u * sizeof(float);
      shadow_copy_bytes += key_capacity + value_capacity;
      out << "{\"layer\":" << layer << ",\"kind\":\"FA\",\"valid_tokens\":" << current.valid_tokens
          << ",\"K_shadow_capacity_bytes_fp32\":" << key_capacity
          << ",\"V_shadow_capacity_bytes_fp32\":" << value_capacity
          << ",\"K_valid_prefix_bytes_fp32\":" << valid_cache_fp32
          << ",\"V_valid_prefix_bytes_fp32\":" << valid_cache_fp32
          << ",\"KV_expected_consumed_bytes_fp16\":" << current.valid_tokens * 512u * sizeof(uint16_t) * 2u << '}';
    }
  }
  out << "],\"shadow_copy_bytes_fp32\":" << shadow_copy_bytes << '}';
  return out.str();
}

template <typename T>
bool ExactVector(const std::vector<T>& left, const std::vector<T>& right) {
  return left.size() == right.size() &&
      (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(T)) == 0);
}

bool ExactSnapshot(const state::StateSnapshot& left, const state::StateSnapshot& right,
                   bool compare_generation = true) {
  if (left.committed_tokens != right.committed_tokens || left.active_layers != right.active_layers ||
      (compare_generation && left.generation != right.generation) || left.layers.size() != right.layers.size()) return false;
  for (std::size_t i = 0; i < left.layers.size(); ++i) {
    const state::LayerRequestState& a = left.layers[i];
    const state::LayerRequestState& b = right.layers[i];
    if (a.layer_index != b.layer_index || a.layer_type != b.layer_type || a.valid_tokens != b.valid_tokens ||
        !ExactVector(a.convolution_history, b.convolution_history) ||
        !ExactVector(a.recurrent_matrix, b.recurrent_matrix) ||
        !ExactVector(a.keys, b.keys) || !ExactVector(a.values, b.values)) return false;
  }
  return true;
}

bool ZeroSnapshot(const state::StateSnapshot& snapshot) {
  if (snapshot.committed_tokens != 0) return false;
  const auto zero = [](const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float value) { return value == 0.0f; });
  };
  for (const state::LayerRequestState& layer : snapshot.layers)
    if (layer.valid_tokens != 0 || !zero(layer.convolution_history) || !zero(layer.recurrent_matrix) ||
        !zero(layer.keys) || !zero(layer.values)) return false;
  return true;
}

bool ExactOutputs(const TensorMap& left, const TensorMap& right) {
  if (left.size() != right.size()) return false;
  for (const auto& item : left) {
    const auto found = right.find(item.first);
    if (found == right.end() || item.second.shape != found->second.shape ||
        item.second.is_integer != found->second.is_integer ||
        !ExactVector(item.second.f32, found->second.f32) || !ExactVector(item.second.i64, found->second.i64)) return false;
  }
  return true;
}

bool ExactGraphOutputs(const std::vector<GraphResult>& left, const std::vector<GraphResult>& right) {
  if (left.size() != right.size()) return false;
  for (std::size_t i = 0; i < left.size(); ++i)
    if (!ExactOutputs(left[i].outputs, right[i].outputs)) return false;
  return true;
}

void AddAStates(TensorMap* inputs, const state::RequestState::Transaction& tx, std::size_t past) {
  for (std::size_t layer = 0; layer < 3; ++layer) {
    const state::LayerRequestState& current = tx.ReadLayer(layer);
    const std::string prefix = "past_layer_0" + std::to_string(layer);
    (*inputs)[prefix + "_conv_state"] = FloatTensor({1, 6144, 4}, current.convolution_history);
    (*inputs)[prefix + "_recurrent_state"] = FloatTensor({1, 16, 128, 128}, current.recurrent_matrix);
  }
  const state::LayerRequestState& fa = tx.ReadLayer(3);
  (*inputs)["past_layer_03_key_cache"] = FloatTensor({1, 2, static_cast<uint32_t>(past), 256}, PackFaState(fa.keys, past));
  (*inputs)["past_layer_03_value_cache"] = FloatTensor({1, 2, static_cast<uint32_t>(past), 256}, PackFaState(fa.values, past));
}

void AddBlockStates(TensorMap* inputs, const state::RequestState::Transaction& tx,
                    std::size_t layer, std::size_t past) {
  const state::LayerRequestState& current = tx.ReadLayer(layer);
  if (IsGdnLayer(layer)) {
    (*inputs)["past_conv_state"] = FloatTensor({1, 6144, 4}, current.convolution_history);
    (*inputs)["past_recurrent_state"] = FloatTensor({1, 16, 128, 128}, current.recurrent_matrix);
  } else {
    (*inputs)["past_key_cache"] = FloatTensor({1, 2, static_cast<uint32_t>(past), 256}, PackFaState(current.keys, past));
    (*inputs)["past_value_cache"] = FloatTensor({1, 2, static_cast<uint32_t>(past), 256}, PackFaState(current.values, past));
  }
}

std::string LayerKind(std::size_t layer) {
  static const model_spec::ModelSpec spec = model_spec::BuildModelSpec();
  Require(layer < spec.layers.size(), "layer kind query outside frozen Qwen ModelSpec");
  return model_spec::ToString(spec.layers[layer].layer_type);
}

std::map<std::string, std::vector<uint32_t>> AOutputShapes(std::size_t length, bool prefill) {
  const uint32_t tokens = static_cast<uint32_t>(length);
  std::map<std::string, std::vector<uint32_t>> out{
    {"hidden_after_h4", {1, tokens, 1024}},
    {"layer_00_conv_state", {1, 6144, 4}}, {"layer_00_recurrent_state", {1, 16, 128, 128}},
    {"layer_01_conv_state", {1, 6144, 4}}, {"layer_01_recurrent_state", {1, 16, 128, 128}},
    {"layer_02_conv_state", {1, 6144, 4}}, {"layer_02_recurrent_state", {1, 16, 128, 128}},
    {"layer_03_key_cache", {1, 2, tokens, 256}}, {"layer_03_value_cache", {1, 2, tokens, 256}}};
  (void)prefill; return out;
}

std::map<std::string, std::vector<uint32_t>> BlockOutputShapes(std::size_t layer, std::size_t length,
                                                               bool decode = false) {
  const uint32_t tokens = static_cast<uint32_t>(length);
  const uint32_t hidden_tokens = decode ? 1u : tokens;
  if (IsGdnLayer(layer)) return {{HiddenOutputName(layer), {1, hidden_tokens, 1024}},
                         {"present_conv_state", {1, 6144, 4}}, {"present_recurrent_state", {1, 16, 128, 128}}};
  return {{HiddenOutputName(layer), {1, hidden_tokens, 1024}},
          {"present_key_cache", {1, 2, tokens, 256}}, {"present_value_cache", {1, 2, tokens, 256}}};
}

struct LegacyLifecycleCase {
  std::string scope;
  std::string graph_file;
  TensorMap inputs;
  std::map<std::string, std::vector<uint32_t>> outputs;
  std::vector<std::string> output_order;
};

std::string RunMatmulHeadProbe(const std::string& input_root, const std::string& output_root,
                               std::size_t process_index) {
  Require(process_index < 3, "MatMul head probe process index must be 0, 1, or 2");
  Require(g_bq413_head_backend == "MATMUL" && !g_bq413_head_matmul_weight_path.empty(),
          "MatMul head probe requires the selected MatMul backend and B weight");
  const char* capture = std::getenv("BQ4_CAPTURE_ARTIFACTS");
  Require(capture && std::string(capture) == "0",
          "MatMul head probe requires BQ4_CAPTURE_ARTIFACTS=0");
  const FileMap files = LoadFileManifest(input_root);
  VerifyPackageFile(input_root, "token_embedding.f32le.bin", files);
  g_embedding_table = ReadF32(input_root + "/token_embedding.f32le.bin");
  Require(g_embedding_table.size() == 248320u * kHidden,
          "MatMul CPU reference embedding does not cover the frozen vocabulary");
  std::vector<HeadProbeFixture> fixtures(8);
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    HeadProbeFixture& fixture = fixtures[i];
    fixture.id = HeadProbeSampleName(i);
    const std::string prefix = input_root + "/head_fixtures/" + fixture.id;
    VerifyPackageFile(input_root, "head_fixtures/" + fixture.id +
        "_normalized_hidden_fp32le.bin", files);
    VerifyPackageFile(input_root, "head_fixtures/" + fixture.id +
        "_c0_logits_fp32le.bin", files);
    fixture.normalized_hidden = ReadF32(prefix + "_normalized_hidden_fp32le.bin");
    fixture.c0_logits = ReadF32(prefix + "_c0_logits_fp32le.bin");
    Require(fixture.normalized_hidden.size() == kHidden && fixture.c0_logits.size() == 248320u,
            "MatMul head fixture has incomplete input or vocabulary: " + fixture.id);
  }
  MakeDir(output_root);
  const bool persist = process_index == 0;
  const std::size_t fd_before_fault = CountFds();
  const auto fault_start = Clock::now();
  const char* fault_owner = g_bq413_head_matmul_layout == "FULL"
      ? "BQ413_LANGUAGE_HEAD_FULL" : "BQ413_LANGUAGE_HEAD_CHUNK00";
  Require(::setenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES", fault_owner, 1) == 0,
          "cannot arm the planned MatMul head partial-init fault");
  bool fault_caught = false;
  std::string fault_message;
  try {
    MatmulLanguageHeadBackend partial(g_bq413_head_matmul_weight_path,
                                      g_bq413_head_matmul_layout);
  } catch (const std::exception& error) {
    fault_message = error.what();
    fault_caught = fault_message.find(
        "BQ4_INJECTED_MATMUL_CONTEXT_CONSTRUCTOR_AFTER_RESOURCES") != std::string::npos;
  }
  ::unsetenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES");
  const double fault_wall_ms = std::chrono::duration<double, std::milli>(
      Clock::now() - fault_start).count();
  const std::size_t fd_after_fault = CountFds();
  Require(fault_caught, "MatMul head partial-init fault was not caught after A/B/C allocation");

  const std::size_t rss_before_init_kib = CurrentRssKiB();
  const std::size_t fd_before_init = CountFds();
  auto backend = std::unique_ptr<MatmulLanguageHeadBackend>(
      new MatmulLanguageHeadBackend(g_bq413_head_matmul_weight_path,
                                    g_bq413_head_matmul_layout));
  const std::size_t rss_after_init_kib = CurrentRssKiB();
  std::vector<std::vector<float>> captured_logits(fixtures.size());
  std::vector<std::string> input_rows;
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    HeadProbeFixture& fixture = fixtures[i];
    captured_logits[i] = backend->Compute(fixture.normalized_hidden.data(), 248320, kHidden);
    Require(captured_logits[i].size() == 248320 &&
                backend->LastInputMatchesFp16(fixture.normalized_hidden.data(), kHidden),
            "MatMul head did not consume exact FP16 input bytes or cover full vocabulary: " + fixture.id);
    const std::vector<std::uint16_t> consumed = backend->LastInputFp16();
    const std::string consumed_path = output_root + "/" + fixture.id + "_consumed_input_fp16le.bin";
    std::string consumed_sha;
    if (persist) {
      WriteOwnedBytes(consumed_path, consumed.data(), consumed.size() * sizeof(std::uint16_t));
      consumed_sha = adapter::sha256_file(consumed_path);
    }
    std::ostringstream row;
    row << "{\"id\":" << Quote(fixture.id) << ",\"bytes\":"
        << consumed.size() * sizeof(std::uint16_t) << ",\"matches_b3_float_to_half\":true"
        << ",\"raw_persisted\":" << (persist ? "true" : "false")
        << ",\"sha256\":" << (persist ? Quote(consumed_sha) : "null") << '}';
    input_rows.push_back(row.str());
  }
  const std::vector<float> control_logits = captured_logits.front();
  backend->ArmPostComputeFaultForTest();
  bool post_fault_caught = false;
  std::string post_fault_message;
  try {
    (void)backend->Compute(fixtures.front().normalized_hidden.data(), 248320, kHidden);
  } catch (const std::exception& error) {
    post_fault_message = error.what();
    post_fault_caught = post_fault_message == "BQ413_INJECTED_HEAD_AFTER_MATMUL_LOGITS_BEFORE_RETURN";
  }
  const std::vector<float> post_fault_retry = backend->Compute(
      fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool post_fault_retry_exact = post_fault_caught &&
      std::memcmp(control_logits.data(), post_fault_retry.data(),
                  control_logits.size() * sizeof(float)) == 0;
  Require(post_fault_retry_exact, "MatMul head same-input retry changed after a pre-return exception");

  for (std::size_t cycle = 0; cycle < 2; ++cycle) {
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      const HeadProbeFixture& fixture = fixtures[i];
      auto cpu = [&]() {
        const auto start = Clock::now();
        auto logits = language_output::FullVocabularyLogits(
            fixture.normalized_hidden.data(), g_embedding_table.data(), 248320, kHidden);
        return std::make_pair(std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
                              std::move(logits));
      };
      auto candidate = [&]() {
        auto logits = backend->Compute(fixture.normalized_hidden.data(), 248320, kHidden);
        return std::make_pair(0.0, std::move(logits));
      };
      if (((cycle + i + process_index) % 2) == 0) { (void)cpu(); (void)candidate(); }
      else { (void)candidate(); (void)cpu(); }
    }
  }

  std::ostringstream timing_rows;
  timing_rows << '[';
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    HeadProbeFixture& fixture = fixtures[i];
    auto run_cpu = [&]() {
      const auto start = Clock::now();
      auto logits = language_output::FullVocabularyLogits(
          fixture.normalized_hidden.data(), g_embedding_table.data(), 248320, kHidden);
      return std::make_pair(std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
                            std::move(logits));
    };
    auto run_candidate = [&]() {
      const auto start = Clock::now();
      auto logits = backend->Compute(fixture.normalized_hidden.data(), 248320, kHidden);
      return std::make_pair(std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
                            std::move(logits));
    };
    std::pair<double, std::vector<float>> cpu_result, candidate_result;
    if (((process_index + i) % 2) == 0) {
      cpu_result = run_cpu(); candidate_result = run_candidate();
      fixture.timing_order = "C0_then_MATMUL";
    } else {
      candidate_result = run_candidate(); cpu_result = run_cpu();
      fixture.timing_order = "MATMUL_then_C0";
    }
    fixture.c0_ms = cpu_result.first;
    fixture.graph_ms = candidate_result.first;
    fixture.measured_graph_logits = std::move(candidate_result.second);
    fixture.last_graph_api_rc = backend->LastCallStatusJson();
    Require(cpu_result.second.size() == fixture.c0_logits.size() &&
                std::memcmp(cpu_result.second.data(), fixture.c0_logits.data(),
                            fixture.c0_logits.size() * sizeof(float)) == 0,
            "timed C0 output differs from the captured head: " + fixture.id);
    Require(std::memcmp(fixture.measured_graph_logits.data(), captured_logits[i].data(),
                        captured_logits[i].size() * sizeof(float)) == 0,
            "MatMul output changed between capture, warm, and timed calls: " + fixture.id);
    const std::string logits_path = output_root + "/" + fixture.id + "_candidate_logits.f32le.bin";
    if (persist)
      WriteOwnedBytes(logits_path, fixture.measured_graph_logits.data(),
                      fixture.measured_graph_logits.size() * sizeof(float));
    timing_rows << (i ? "," : "") << std::setprecision(12)
        << "{\"id\":" << Quote(fixture.id) << ",\"process_index\":" << process_index
        << ",\"order\":" << Quote(fixture.timing_order) << ",\"c0_ms\":" << fixture.c0_ms
        << ",\"candidate_ms\":" << fixture.graph_ms << ",\"api_rc\":" << fixture.last_graph_api_rc
        << ",\"candidate_logits\":";
    if (persist)
      timing_rows << "{\"path\":" << Quote(logits_path) << ",\"bytes\":"
          << fixture.measured_graph_logits.size() * sizeof(float)
          << ",\"sha256\":" << Quote(adapter::sha256_file(logits_path)) << '}';
    else timing_rows << "null";
    timing_rows << '}';
  }
  timing_rows << ']';

  std::vector<float> zero(kHidden, 0.0f);
  const auto zero_logits = backend->Compute(zero.data(), 248320, kHidden);
  const bool zero_exact = std::all_of(zero_logits.begin(), zero_logits.end(),
                                      [](float value) { return value == 0.0f; });
  const std::int64_t zero_argmax = language_output::GreedyArgmax(zero_logits.data(), zero_logits.size());
  const auto after_zero = backend->Compute(fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool replay_exact = std::memcmp(captured_logits.front().data(), after_zero.data(),
      captured_logits.front().size() * sizeof(float)) == 0;
  std::vector<float> negative = fixtures.front().normalized_hidden;
  for (float& value : negative) value = -value;
  const auto negative_a = backend->Compute(negative.data(), 248320, kHidden);
  const auto negative_b = backend->Compute(negative.data(), 248320, kHidden);
  const bool negative_exact = std::memcmp(negative_a.data(), negative_b.data(),
      negative_a.size() * sizeof(float)) == 0;
  Require(zero_exact && zero_argmax == 0 && replay_exact && negative_exact,
          "MatMul head zero/sign/replay controls failed");
  const std::string zero_path = output_root + "/zero_candidate_logits.f32le.bin";
  const std::string negative_path = output_root + "/negative_first_candidate_logits.f32le.bin";
  if (persist) {
    WriteOwnedBytes(zero_path, zero_logits.data(), zero_logits.size() * sizeof(float));
    WriteOwnedBytes(negative_path, negative_a.data(), negative_a.size() * sizeof(float));
  }

  const std::string resources = backend->ResourcesJson();
  const std::size_t context_count = backend->context_count();
  const double init_ms = backend->init_wall_ms();
  const std::size_t fd_before_close1 = CountFds();
  const bool close1 = backend->Close();
  const double close1_ms = backend->close_wall_ms();
  const std::size_t destroy1 = backend->close_success_count();
  const std::size_t fd_after_close1 = CountFds();
  Require(close1, "MatMul head generation 1 failed to release every owner");
  backend.reset();
  const std::size_t fd_before_rebuild = CountFds();
  auto backend2 = std::unique_ptr<MatmulLanguageHeadBackend>(
      new MatmulLanguageHeadBackend(g_bq413_head_matmul_weight_path,
                                    g_bq413_head_matmul_layout));
  const double init2_ms = backend2->init_wall_ms();
  const auto rebuilt = backend2->Compute(fixtures.front().normalized_hidden.data(), 248320, kHidden);
  const bool rebuild_exact = std::memcmp(control_logits.data(), rebuilt.data(),
      control_logits.size() * sizeof(float)) == 0;
  const bool close2 = backend2->Close();
  const double close2_ms = backend2->close_wall_ms();
  const std::size_t destroy2 = backend2->close_success_count();
  const std::size_t fd_after_close2 = CountFds();
  const std::size_t rss_after_close_kib = CurrentRssKiB();
  Require(rebuild_exact && close2, "MatMul head generation 2 replay or cleanup failed");
  backend2.reset();

  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ413_HEAD_MATMUL_ONLY_PROBE_V01\",\"status\":\"PASS\""
      << ",\"process_index\":" << process_index << ",\"candidate\":\"H_M head-only RKNN MatMul API\""
      << ",\"layout\":" << Quote(g_bq413_head_matmul_layout)
      << ",\"head_context_count\":" << context_count
      << ",\"max_live_head_contexts\":" << context_count << ",\"head_context_init_attempts\":3"
      << ",\"block_matmul_context_count\":0,\"runtime_sha256\":" << Quote(g_runtime_sha)
      << ",\"binary_sha256\":" << Quote(g_binary_sha)
      << ",\"weight_path\":" << Quote(g_bq413_head_matmul_weight_path)
      << ",\"weight_sha256\":" << Quote(adapter::sha256_file(g_bq413_head_matmul_weight_path))
      << ",\"weight_bytes\":" << (kHidden * 248320u * sizeof(std::uint16_t))
      << ",\"head_init_partial_fault\":{\"injected_after_context_and_ABC_mem\":true"
      << ",\"exception_caught\":" << (fault_caught ? "true" : "false")
      << ",\"message\":" << Quote(fault_message) << ",\"wall_ms\":" << fault_wall_ms
      << ",\"fd_before\":" << fd_before_fault << ",\"fd_after\":" << fd_after_fault << '}'
      << ",\"init\":{\"wall_ms\":" << init_ms << ",\"rss_before_kib\":" << rss_before_init_kib
      << ",\"rss_after_kib\":" << rss_after_init_kib << ",\"fd_before\":" << fd_before_init
      << ",\"fd_after\":" << fd_before_close1 << "},\"resources\":" << resources
      << ",\"input_consumption\":[";
  for (std::size_t i = 0; i < input_rows.size(); ++i) report << (i ? "," : "") << input_rows[i];
  report << "],\"warm_cycles\":2,\"timings\":" << timing_rows.str()
      << ",\"full_logits_and_consumed_bytes_persisted\":" << (persist ? "true" : "false")
      << ",\"controls\":{\"zero_all_exact_zero\":" << (zero_exact ? "true" : "false")
      << ",\"zero_argmax\":" << zero_argmax
      << ",\"nonzero_zero_replay_bitwise_equal\":" << (replay_exact ? "true" : "false")
      << ",\"negative_replay_bitwise_equal\":" << (negative_exact ? "true" : "false")
      << ",\"zero_logits_sha256\":" << (persist ? Quote(adapter::sha256_file(zero_path)) : "null")
      << ",\"negative_logits_sha256\":" << (persist ? Quote(adapter::sha256_file(negative_path)) : "null") << '}'
      << ",\"post_compute_exception_audit\":{\"injected_before_return\":true"
      << ",\"exception_caught\":" << (post_fault_caught ? "true" : "false")
      << ",\"message\":" << Quote(post_fault_message)
      << ",\"same_input_retry_bitwise_equal\":" << (post_fault_retry_exact ? "true" : "false") << '}'
      << ",\"output_lease_fault_audit\":{\"applicable\":false"
      << ",\"reason\":\"MatMul returns copied FP32 logits from Engine-owned C buffers\"}"
      << ",\"two_generation_rebuild\":{\"generation1_close_ms\":" << close1_ms
      << ",\"generation1_fd_before\":" << fd_before_close1 << ",\"generation1_fd_after\":" << fd_after_close1
      << ",\"generation1_destroy_success_count\":" << destroy1
      << ",\"generation2_init_ms\":" << init2_ms
      << ",\"generation2_fd_before\":" << fd_before_rebuild << ",\"generation2_close_ms\":" << close2_ms
      << ",\"generation2_fd_after\":" << fd_after_close2
      << ",\"generation2_destroy_success_count\":" << destroy2
      << ",\"generation2_same_input_bitwise_equal\":" << (rebuild_exact ? "true" : "false") << '}'
      << ",\"close\":{\"rss_after_kib\":" << rss_after_close_kib << "}"
      << ",\"runtime_api\":\"rknn_matmul_create_dynamic_shape M=1 K=1024; FP16 A/B to FP32 C; C_SYNC; core mask 1\"}";
  g_embedding_table.clear();
  g_embedding_table.shrink_to_fit();
  return report.str();
}

std::string RunMatmulHeadWidthQuery(const std::string& output_root) {
  Require(g_bq413_head_backend == "MATMUL" && g_bq413_head_matmul_layout == "FULL" &&
              !g_bq413_head_matmul_weight_path.empty(),
          "full-width query requires MATMUL backend, FULL layout, and the FP16 B weight");
  MakeDir(output_root);
  const std::size_t fd_before = CountFds();
  const std::size_t rss_before_kib = CurrentRssKiB();
  const auto started = Clock::now();
  bool available = false;
  std::string error_message;
  std::string resources = "null";
  double init_ms = 0.0;
  double close_ms = 0.0;
  std::size_t close_count = 0;
  try {
    MatmulLanguageHeadBackend backend(g_bq413_head_matmul_weight_path, "FULL");
    init_ms = backend.init_wall_ms();
    resources = backend.ResourcesJson();
    Require(backend.context_count() == 1,
            "full-width MatMul query unexpectedly created more than one context");
    Require(backend.Close(), "full-width MatMul query context failed to close");
    close_ms = backend.close_wall_ms();
    close_count = backend.close_success_count();
    available = true;
  } catch (const std::exception& error) {
    error_message = error.what();
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  const std::size_t fd_after = CountFds();
  const std::size_t rss_after_kib = CurrentRssKiB();
  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ413_HEAD_MATMUL_WIDTH_QUERY_V01\""
      << ",\"status\":" << Quote(available ? "FULL_WIDTH_CREATE_QUERY_PASS" : "FULL_WIDTH_UNAVAILABLE")
      << ",\"backend\":\"RKNN MatMul API\",\"M\":1,\"K\":1024,\"N\":248320"
      << ",\"A\":\"FP16\",\"B\":\"FP16\",\"C\":\"FP32\",\"layout\":\"NORM\""
      << ",\"weight_path\":" << Quote(g_bq413_head_matmul_weight_path)
      << ",\"weight_sha256\":" << Quote(adapter::sha256_file(g_bq413_head_matmul_weight_path))
      << ",\"weight_bytes\":" << (kHidden * 248320u * sizeof(std::uint16_t))
      << ",\"init_ms\":" << init_ms << ",\"close_ms\":" << close_ms
      << ",\"close_success_count\":" << close_count << ",\"wall_ms\":" << wall_ms
      << ",\"rss_before_kib\":" << rss_before_kib << ",\"rss_after_kib\":" << rss_after_kib
      << ",\"fd_before\":" << fd_before << ",\"fd_after\":" << fd_after
      << ",\"resources\":" << resources << ",\"error\":" << (error_message.empty() ? "null" : Quote(error_message))
      << ",\"policy\":\"Use one full-width context only when create and queried A/B/C shapes pass; if the SDK or co-resident allocation clearly limits full width, the sole bounded fallback is 15x16384 plus 2560 N chunks.\"}";
  return report.str();
}

std::string RunLegacyGraphLifecycle(const std::string& package_root, const std::string& input_root,
                                   const std::string& output_root) {
  const FileMap input_files = LoadFileManifest(input_root);
  const auto f32 = [&](const std::string& relative) {
    VerifyPackageFile(input_root, relative, input_files); return ReadF32(input_root + "/" + relative);
  };
  const auto i64 = [&](const std::string& relative) {
    VerifyPackageFile(input_root, relative, input_files); return ReadI64(input_root + "/" + relative);
  };
  std::vector<LegacyLifecycleCase> cases;
  {
    LegacyLifecycleCase c; c.scope = "FA3_P"; c.graph_file = "FA3_P.rknn";
    c.inputs = {{"hidden_at_block_input", FloatTensor({1, 22, 1024}, f32("inputs/FA3_P/hidden.f32le.bin"))},
                {"attention_mask", FloatTensor({1, 1, 22, 22}, f32("inputs/FA3_P/mask.f32le.bin"))},
                {"position_ids", IntTensor({4, 1, 22}, i64("inputs/FA3_P/position_ids.i64le.bin"))}};
    c.outputs = BlockOutputShapes(3, 22);
    c.output_order = {"hidden_after_layer_03", "present_key_cache", "present_value_cache"};
    cases.push_back(std::move(c));
  }
  {
    LegacyLifecycleCase c; c.scope = "FA3_D"; c.graph_file = "FA3_D.rknn";
    c.inputs = {{"hidden_at_block_input", FloatTensor({1, 1, 1024}, f32("inputs/FA3_D/hidden.f32le.bin"))},
                {"attention_mask", FloatTensor({1, 1, 1, 23}, f32("inputs/FA3_D/mask.f32le.bin"))},
                {"position_ids", IntTensor({4, 1, 1}, i64("inputs/FA3_D/position_ids.i64le.bin"))},
                {"past_key_cache", FloatTensor({1, 2, 22, 256}, f32("inputs/FA3_D/past_key.f32le.bin"))},
                {"past_value_cache", FloatTensor({1, 2, 22, 256}, f32("inputs/FA3_D/past_value.f32le.bin"))}};
    c.outputs = BlockOutputShapes(3, 23, true);
    c.output_order = {"hidden_after_layer_03", "present_key_cache", "present_value_cache"};
    cases.push_back(std::move(c));
  }
  {
    LegacyLifecycleCase c; c.scope = "GDN0_D"; c.graph_file = "GDN0_D.rknn";
    c.inputs = {{"hidden_at_block_input", FloatTensor({1, 1, 1024}, f32("inputs/GDN0_D/hidden.f32le.bin"))},
                {"past_conv_state", FloatTensor({1, 6144, 4}, f32("inputs/GDN0_D/past_conv.f32le.bin"))},
                {"past_recurrent_state", FloatTensor({1, 16, 128, 128}, f32("inputs/GDN0_D/past_recurrent.f32le.bin"))}};
    c.outputs = BlockOutputShapes(0, 23, true);
    c.output_order = {"hidden_after_layer_00", "present_conv_state", "present_recurrent_state"};
    cases.push_back(std::move(c));
  }
  {
    LegacyLifecycleCase c; c.scope = "H4_D"; c.graph_file = "H4_D.rknn";
    c.inputs = {{"input_ids", IntTensor({1, 1}, i64("inputs/H4_D/token_id.i64le.bin"))},
                {"attention_mask", FloatTensor({1, 1, 1, 23}, f32("inputs/H4_D/mask.f32le.bin"))},
                {"position_ids", IntTensor({4, 1, 1}, i64("inputs/H4_D/position_ids.i64le.bin"))},
                {"layer_00_conv_state.1", FloatTensor({1, 6144, 4}, f32("inputs/H4_D/conv_0.f32le.bin"))},
                {"layer_00_recurrent_state.1", FloatTensor({1, 16, 128, 128}, f32("inputs/H4_D/recurrent_0.f32le.bin"))},
                {"layer_01_conv_state.1", FloatTensor({1, 6144, 4}, f32("inputs/H4_D/conv_1.f32le.bin"))},
                {"layer_01_recurrent_state.1", FloatTensor({1, 16, 128, 128}, f32("inputs/H4_D/recurrent_1.f32le.bin"))},
                {"layer_02_conv_state.1", FloatTensor({1, 6144, 4}, f32("inputs/H4_D/conv_2.f32le.bin"))},
                {"layer_02_recurrent_state.1", FloatTensor({1, 16, 128, 128}, f32("inputs/H4_D/recurrent_2.f32le.bin"))},
                {"layer_03_key_cache.1", FloatTensor({1, 2, 22, 256}, f32("inputs/H4_D/past_key.f32le.bin"))},
                {"layer_03_value_cache.1", FloatTensor({1, 2, 22, 256}, f32("inputs/H4_D/past_value.f32le.bin"))}};
    c.outputs = {{"hidden_after_layer_03", {1, 1, 1024}},
                 {"layer_00_conv_state", {1, 6144, 4}}, {"layer_00_recurrent_state", {1, 16, 128, 128}},
                 {"layer_01_conv_state", {1, 6144, 4}}, {"layer_01_recurrent_state", {1, 16, 128, 128}},
                 {"layer_02_conv_state", {1, 6144, 4}}, {"layer_02_recurrent_state", {1, 16, 128, 128}},
                 {"layer_03_key_cache", {1, 2, 23, 256}}, {"layer_03_value_cache", {1, 2, 23, 256}}};
    c.output_order = {"hidden_after_layer_03", "layer_00_conv_state", "layer_00_recurrent_state",
                      "layer_01_conv_state", "layer_01_recurrent_state", "layer_02_conv_state",
                      "layer_02_recurrent_state", "layer_03_key_cache", "layer_03_value_cache"};
    cases.push_back(std::move(c));
  }

  std::ostringstream rows; rows << '[';
  bool first_case = true;
  for (const LegacyLifecycleCase& c : cases) {
    const std::string model = package_root + "/graphs/" + c.graph_file;
    const std::string filter = c.graph_file;
    bool after_init_caught = false, after_outputs_caught = false;
    try {
      g_fault_point = "after_init"; g_fault_graph_contains = filter;
      (void)RunGraph(model, output_root + "/" + c.scope + "/generation1_after_init", c.inputs, c.outputs);
    } catch (const std::exception& error) {
      after_init_caught = std::string(error.what()).find("BQ4_INJECTED_AFTER_INIT") != std::string::npos;
    }
    Require(after_init_caught, c.scope + " generation 1 failed to catch the post-init injected exception");
    try {
      g_fault_point = "after_outputs_get"; g_fault_graph_contains = filter;
      (void)RunGraph(model, output_root + "/" + c.scope + "/generation2_after_outputs_get", c.inputs, c.outputs);
    } catch (const std::exception& error) {
      after_outputs_caught = std::string(error.what()).find("BQ4_INJECTED_AFTER_OUTPUTS_GET") != std::string::npos;
    }
    Require(after_outputs_caught, c.scope + " generation 2 failed to catch the post-outputs_get injected exception");
    g_fault_point.clear(); g_fault_graph_contains.clear();
    GraphResult normal = RunGraph(model, output_root + "/" + c.scope + "/generation3_normal", c.inputs, c.outputs);
    TensorMap control;
    for (std::size_t i = 0; i < c.output_order.size(); ++i) {
      const std::string relative = "controls/" + c.scope + "/output_" + std::to_string(i) + ".f32le.bin";
      control.emplace(c.output_order[i], FloatTensor(c.outputs.at(c.output_order[i]), f32(relative)));
    }
    const bool control_exact = ExactOutputs(control, normal.outputs);
    Require(control_exact, c.scope + " third-generation output differs from archived no-fault same-input control");
    if (!first_case) rows << ',';
    first_case = false;
    rows << "{\"scope\":" << Quote(c.scope) << ",\"graph\":" << Quote(c.graph_file)
         << ",\"generation1_post_init_exception_caught\":true,\"generation2_post_outputs_get_exception_caught\":true"
         << ",\"generation3_same_input_control_bitwise_equal\":" << (control_exact ? "true" : "false")
         << ",\"generation3_graph_audit\":" << normal.audit_json << '}';
  }
  rows << ']';
  return "{\"schema\":\"BQ4_S04_OLD_GRAPH_LIFECYCLE_V01\",\"status\":\"FOUR_OLD_GRAPHS_THREE_GENERATIONS_COMPLETE\","
      "\"module\":\"旧全注意力 FA3 Prefill/Decode、第0层 GDN Decode、前四层 H4 Decode 图\","
      "\"sample_role\":\"H04_NUM22 known replay; source-seeded legacy graph inputs\","
      "\"generations_per_graph\":3,\"graph_count\":4,\"cases\":" + rows.str() +
      ",\"faults\":\"generation 1 after init before IO preparation; generation 2 after outputs_get before state commit; generation 3 normal and compared with archived same-input control\"}";
}

std::string RunC1ResourceTwoGeneration(const std::string& package_root,
                                     const std::string& input_root,
                                     const std::string& output_root) {
  const std::string fd_before_c1 = FdInventoryJson();
  const FileMap input_files = LoadFileManifest(input_root);
  const std::string hidden_rel = "cases/H04_CHAT_FULL/L0_GDN/P_L0_STEP00_input.f32le.bin";
  VerifyPackageFile(input_root, hidden_rel, input_files);
  const std::vector<float> hidden = ReadF32(input_root + "/" + hidden_rel);
  Require(hidden.size() == 25u * kHidden, "C1 resource input must be H04 GDN0 P25 hidden");
  const std::string c1_graph = package_root + "/graphs/B/L0_GDN_P25_C1.rknn";
  const std::string d04_graph = package_root + "/graphs/B/L0_GDN_P25_D04.rknn";
  VerifyGraphFile(c1_graph); VerifyGraphFile(d04_graph);
  const TensorMap p_inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, hidden)},
                           {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                           {"position_ids", PositionIds(0, 25)}};
  const std::map<std::string, std::vector<uint32_t>> p_outputs = BlockOutputShapes(0, 25);
  state::RequestState request({0}, 64);
  const state::StateSnapshot before_c1 = request.Snapshot();
  bool c1_guard_caught = false, c1_nonfinite_reproduced = false, c1_fallback_finite_guard = false;
  bool c1_stage_reached = false, c1_commit_reached = false;
  std::string c1_error;
  try {
    auto tx = request.BeginTransaction(0, 25);
    try {
      GraphResult c1 = RunGraph(c1_graph, output_root + "/generation1_c1", p_inputs, p_outputs);
      if (c1.all_finite) {
        c1_fallback_finite_guard = true;
        throw std::runtime_error("BQ46_C1_RESOURCE_INJECTED_FINITE_GUARD");
      }
      c1_stage_reached = true;
      StageGdn(&tx, 0, c1.outputs.at("present_conv_state"), c1.outputs.at("present_recurrent_state"));
      tx.Commit(); c1_commit_reached = true;
    } catch (const std::exception& error) {
      c1_error = error.what();
      c1_nonfinite_reproduced = c1_error.find("nonfinite output from ") != std::string::npos;
      c1_guard_caught = c1_nonfinite_reproduced ||
          c1_error.find("BQ46_C1_RESOURCE_INJECTED_FINITE_GUARD") != std::string::npos;
    }
  } catch (const std::exception& error) {
    c1_error = error.what();
  }
  const bool c1_state_unchanged = ExactSnapshot(before_c1, request.Snapshot());
  const std::string fd_after_c1 = FdInventoryJson();
  Require(c1_guard_caught && c1_state_unchanged && !c1_stage_reached && !c1_commit_reached,
          "C1 resource generation did not stop before staging/commit and rollback exact state");
  const std::string c1_audit_path = output_root + "/generation1_c1/graph_audit.json";
  std::string c1_audit = ReadTextFile(c1_audit_path);
  const bool c1_audit_nonfinite = c1_audit.find("\"all_finite\":false") != std::string::npos;

  const auto run_d04_fault = [&](const std::string& point, const std::string& subdir) {
    const std::string fd_before_fault = FdInventoryJson();
    bool caught = false, state_exact = false;
    const state::StateSnapshot before = request.Snapshot();
    try {
      auto tx = request.BeginTransaction(0, 25);
      g_fault_point = point; g_fault_graph_contains = "L0_GDN_P25_D04.rknn";
      try {
        (void)RunGraph(d04_graph, output_root + "/" + subdir, p_inputs, p_outputs);
        if (point == "after_init")
          throw std::runtime_error("BQ46 expected after_init fault was not raised");
      } catch (const std::exception& error) {
        const std::string expected = point == "after_init" ? "BQ4_INJECTED_AFTER_INIT" :
                                                              "BQ4_INJECTED_AFTER_OUTPUTS_GET";
        caught = std::string(error.what()).find(expected) != std::string::npos;
      }
    } catch (const std::exception&) {
      caught = false;
    }
    g_fault_point.clear(); g_fault_graph_contains.clear();
    state_exact = ExactSnapshot(before, request.Snapshot());
    const std::string fd_after_fault = FdInventoryJson();
    Require(caught && state_exact, "D04 injected resource exception did not rollback exact state: " + point);
    return std::string("{\"point\":") + Quote(point) + ",\"caught\":true,\"state_unchanged\":true," +
        "\"api_rc_source\":\"per-call BQ46_FAULT_SITE and BQ4_RESOURCE_UNWIND stderr records\",\"output_dir\":" +
        Quote(subdir) + ",\"fd_before\":" + fd_before_fault + ",\"fd_after\":" + fd_after_fault + "}";
  };
  const std::string after_init = run_d04_fault("after_init", "fault_after_init");
  const std::string after_outputs = run_d04_fault("after_outputs_get", "fault_after_outputs_get");

  bool d04_finite = false;
  {
    auto tx = request.BeginTransaction(0, 25);
    GraphResult d04 = RunGraph(d04_graph, output_root + "/generation2_d04_control", p_inputs, p_outputs);
    Require(d04.all_finite, "D04 second-generation control returned nonfinite outputs");
    const Tensor& conv = d04.outputs.at("present_conv_state");
    const Tensor& recurrent = d04.outputs.at("present_recurrent_state");
    StageGdn(&tx, 0, conv, recurrent);
    tx.Commit(); d04_finite = true;
  }
  const state::StateSnapshot after_d04 = request.Snapshot();
  const std::string fd_after_d04 = FdInventoryJson();
  Require(d04_finite && request.position() == 25 && after_d04.layers.size() == 1 &&
          after_d04.layers.front().valid_tokens == 25,
          "D04 generation did not rebuild finite state and commit through position 25");
  const std::string d04_audit = ReadTextFile(output_root + "/generation2_d04_control/graph_audit.json");
  std::ostringstream report; report << "{\"schema\":\"BQ46_C1_RESOURCE_TWO_GENERATION_V01\","
      << "\"status\":\"C1_FAILURE_CLEANED_D04_REBUILD_COMMITTED\","
      << "\"module\":\"Qwen3.5-0.8B第0层门控差分网络GDN0完整块；C1 chunk Prefill失败后同进程改建D04递归Prefill Engine\","
      << "\"sample_role\":\"H04_CHAT_FULL已见固定输入，不是盲测或自主生成\","
      << "\"input_sha256\":" << Quote(adapter::sha256_file(input_root + "/" + hidden_rel))
      << ",\"c1_graph_sha256\":" << Quote(adapter::sha256_file(c1_graph))
      << ",\"d04_graph_sha256\":" << Quote(adapter::sha256_file(d04_graph))
      << ",\"generation1_c1\":{\"guard_caught\":true,\"nonfinite_reproduced\":"
      << (c1_nonfinite_reproduced ? "true" : "false") << ",\"finite_guard_fallback_injected\":"
      << (c1_fallback_finite_guard ? "true" : "false") << ",\"state_staged\":"
      << (c1_stage_reached ? "true" : "false") << ",\"state_committed\":"
      << (c1_commit_reached ? "true" : "false") << ",\"rollback_exact\":"
      << (c1_state_unchanged ? "true" : "false") << ",\"outputs_captured_before_guard\":"
      << (c1_audit_nonfinite || c1_fallback_finite_guard ? "true" : "false")
      << ",\"guard_error\":" << Quote(c1_error) << ",\"graph_audit\":" << c1_audit << "},"
      << "\"fault_lifecycle\":[" << after_init << ',' << after_outputs << "],"
      << "\"generation2_d04_control\":{\"finite\":true,\"position\":25,\"valid_tokens\":25,"
      << "\"state_commit\":true,\"graph_audit\":" << d04_audit << "},"
      << "\"runtime_sha256\":" << Quote(g_runtime_sha) << ",\"binary_sha256\":" << Quote(g_binary_sha)
      << ",\"fd_baseline\":" << g_app_fd_baseline << ",\"fd_after\":" << CountFds()
      << ",\"fd_inventory\":{\"before_c1\":" << fd_before_c1 << ",\"after_c1\":" << fd_after_c1
      << ",\"after_d04_control\":" << fd_after_d04 << "}"
      << ",\"runtime_maps\":" << Quote(RuntimeMaps()) << '}';
  request.Close();
  return report.str();
}

void SaveState(const std::string& root, const state::StateSnapshot& snapshot, std::size_t position, bool owned = false) {
  const auto write = owned ? &WriteOwnedBytes : &WriteBytes;
  const std::string base = root + "/state_position_" + std::to_string(position);
  for (const auto& layer : snapshot.layers) {
    const std::string prefix = base + "/L" + std::to_string(layer.layer_index);
    MakeDir(prefix);
    // H8 adds GDN layers 4, 5 and 6 beyond the original H4 boundary.
    // Select the state codec from the actual model block type.
    if (IsGdnLayer(layer.layer_index)) {
      write(prefix + "/conv.f32le.bin", layer.convolution_history.data(), layer.convolution_history.size() * sizeof(float));
      write(prefix + "/recurrent.f32le.bin", layer.recurrent_matrix.data(), layer.recurrent_matrix.size() * sizeof(float));
    } else {
      write(prefix + "/key_capacity.f32le.bin", layer.keys.data(), layer.keys.size() * sizeof(float));
      write(prefix + "/value_capacity.f32le.bin", layer.values.data(), layer.values.size() * sizeof(float));
    }
  }
}

struct Timing { double init = 0, set = 0, run = 0, capture = 0, phase_switch = 0, graph_total = 0; };

void Accumulate(Timing* timing, const GraphResult& graph) {
  timing->init += graph.init_ms; timing->set += graph.inputs_set_ms; timing->run += graph.run_ms;
  timing->capture += graph.capture_ms; timing->phase_switch += graph.phase_switch_ms;
  timing->graph_total += graph.total_ms;
}

struct RouteResult { std::string report; double prefill_ms = 0; std::vector<double> decode_ms; };

RouteResult RunA(const std::string& package_root, const std::string& input_root, const std::string& out_root) {
  const FileMap input_files = LoadFileManifest(input_root);
  VerifyPackageFile(input_root, "prefill_ids.bin", input_files);
  VerifyPackageFile(input_root, "feedback_ids.bin", input_files);
  const std::vector<int64_t> ids = ReadI64(input_root + "/prefill_ids.bin");
  const std::vector<int64_t> feedback = ReadI64(input_root + "/feedback_ids.bin");
  Require(ids.size() == 25 && feedback.size() == 4, "H04 sealed token/feedback size mismatch");
  state::RequestState request(kLayers, 64);
  std::vector<std::string> records; Timing all_timing;
  const auto prefill_start = Clock::now();
  auto prefill_tx = request.BeginTransaction(0, 25);
  TensorMap p_inputs;
  p_inputs["input_ids"] = IntTensor({1, 25}, ids);
  p_inputs["attention_mask"] = FloatTensor({1, 1, 25, 25}, CausalMask(25));
  p_inputs["position_ids"] = PositionIds(0, 25);
  GraphResult p = RunGraph(package_root + "/graphs/A/H4_P25.rknn", out_root + "/A/P25", p_inputs, AOutputShapes(25, true));
  Accumulate(&all_timing, p);
  for (std::size_t layer = 0; layer < 3; ++layer) {
    const std::string prefix = "layer_0" + std::to_string(layer);
    StageGdn(&prefill_tx, layer, p.outputs.at(prefix + "_conv_state"), p.outputs.at(prefix + "_recurrent_state"));
  }
  StageFaPrefill(&prefill_tx, p.outputs.at("layer_03_key_cache"), p.outputs.at("layer_03_value_cache"), 25);
  prefill_tx.Commit();
  WriteBytes(out_root + "/A/prefill_hidden.f32le.bin", p.outputs.at("hidden_after_h4").f32.data(), p.outputs.at("hidden_after_h4").f32.size() * sizeof(float));
  SaveState(out_root + "/A", request.Snapshot(), 25);
  const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
  records.push_back(p.audit_json);
  std::vector<double> decode_ms;
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t position = 25 + step;
    const auto decode_start = Clock::now();
    auto tx = request.BeginTransaction(position, 1);
    TensorMap inputs;
    inputs["input_ids"] = IntTensor({1, 1}, {feedback[step]});
    inputs["attention_mask"] = StepMask(position);
    inputs["position_ids"] = PositionIds(position, 1);
    AddAStates(&inputs, tx, position);
    const std::string graph_name = "H4_D_PAST" + std::to_string(position) + ".rknn";
    GraphResult d = RunGraph(package_root + "/graphs/A/" + graph_name,
                             out_root + "/A/D" + std::to_string(position), inputs, AOutputShapes(position + 1, false));
    Accumulate(&all_timing, d);
    for (std::size_t layer = 0; layer < 3; ++layer) {
      const std::string prefix = "layer_0" + std::to_string(layer);
      StageGdn(&tx, layer, d.outputs.at(prefix + "_conv_state"), d.outputs.at(prefix + "_recurrent_state"));
    }
    StageFaDecode(&tx, position, d.outputs.at("layer_03_key_cache"), d.outputs.at("layer_03_value_cache"));
    tx.Commit();
    WriteBytes(out_root + "/A/decode_position_" + std::to_string(position) + "_hidden.f32le.bin",
               d.outputs.at("hidden_after_h4").f32.data(), d.outputs.at("hidden_after_h4").f32.size() * sizeof(float));
    SaveState(out_root + "/A", request.Snapshot(), position + 1);
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count();
    decode_ms.push_back(elapsed); records.push_back(d.audit_json);
  }
  Require(request.position() == 29, "A route did not commit four Decode positions");
  std::ostringstream json; json << std::setprecision(12)
    << "{\"schema\":\"BQ4_BOARD_ROUTE_A_V01\",\"status\":\"DEVICE_GRAPH_A_SELF_P_CONTINUOUS_4D\","
    << "\"module\":\"前四层混合链，真实模型层0-3，整张Graph含embedding\",\"position\":\"25-token Prefill then 25→29\","
    << "\"artifact_capture\":" << (g_capture_artifacts ? "true" : "false") << ","
    << "\"state_source\":\"this route own RKNN Graph outputs only\",\"prefill_ms\":" << prefill_ms
    << ",\"decode_ms_by_step\":[";
  for (std::size_t i = 0; i < decode_ms.size(); ++i) json << (i ? "," : "") << decode_ms[i];
  json << "],\"decode_total_ms\":"; double dsum = 0; for (double v : decode_ms) dsum += v; json << dsum
       << ",\"graph_api_timing_sum_ms\":{\"init\":" << all_timing.init << ",\"inputs_set\":" << all_timing.set
       << ",\"run_api\":" << all_timing.run << ",\"outputs_get_capture_release\":" << all_timing.capture
       << "},\"request_position\":" << request.position() << ",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) json << (i ? "," : "") << records[i];
  json << "]}"; request.Close(); return {json.str(), prefill_ms, decode_ms};
}

std::string RunATransactionAudit(const std::string& package_root, const std::string& input_root,
                                const std::string& out_root) {
  const FileMap input_files = LoadFileManifest(input_root);
  VerifyPackageFile(input_root, "prefill_ids.bin", input_files);
  VerifyPackageFile(input_root, "feedback_ids.bin", input_files);
  const std::vector<int64_t> ids = ReadI64(input_root + "/prefill_ids.bin");
  const std::vector<int64_t> feedback = ReadI64(input_root + "/feedback_ids.bin");
  Require(ids.size() == 25 && feedback.size() == 4, "H04 transaction audit input identity mismatch");
  state::RequestState request(kLayers, 64);
  const auto prefill = [&](const std::string& name) {
    auto tx = request.BeginTransaction(0, 25);
    TensorMap inputs{{"input_ids", IntTensor({1, 25}, ids)},
                     {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                     {"position_ids", PositionIds(0, 25)}};
    GraphResult p = RunGraph(package_root + "/graphs/A/H4_P25.rknn", out_root + "/" + name,
                             inputs, AOutputShapes(25, true));
    for (std::size_t layer = 0; layer < 3; ++layer) {
      const std::string prefix = "layer_0" + std::to_string(layer);
      StageGdn(&tx, layer, p.outputs.at(prefix + "_conv_state"), p.outputs.at(prefix + "_recurrent_state"));
    }
    StageFaPrefill(&tx, p.outputs.at("layer_03_key_cache"), p.outputs.at("layer_03_value_cache"), 25);
    tx.Commit();
    return p;
  };
  const auto decode = [&](const std::string& name, state::RequestState::Transaction* tx) {
    TensorMap inputs;
    inputs["input_ids"] = IntTensor({1, 1}, {feedback[0]});
    inputs["attention_mask"] = StepMask(25);
    inputs["position_ids"] = PositionIds(25, 1);
    AddAStates(&inputs, *tx, 25);
    return RunGraph(package_root + "/graphs/A/H4_D_PAST25.rknn", out_root + "/" + name,
                    inputs, AOutputShapes(26, false));
  };
  const auto stage = [](state::RequestState::Transaction* tx, const GraphResult& d) {
    for (std::size_t layer = 0; layer < 3; ++layer) {
      const std::string prefix = "layer_0" + std::to_string(layer);
      StageGdn(tx, layer, d.outputs.at(prefix + "_conv_state"), d.outputs.at(prefix + "_recurrent_state"));
    }
    StageFaDecode(tx, 25, d.outputs.at("layer_03_key_cache"), d.outputs.at("layer_03_value_cache"));
  };

  const GraphResult source_prefill = prefill("A_TX/P_source");
  const state::StateSnapshot before = request.Snapshot();
  GraphResult aborted;
  bool caught_injected_exception = false;
  try {
    auto tx = request.BeginTransaction(25, 1);
    aborted = decode("A_TX/D25_aborted", &tx);
    stage(&tx, aborted);
    throw std::runtime_error("BQ4_INJECTED_AFTER_ALL_A_STATE_STAGED_BEFORE_COMMIT");
  } catch (const std::runtime_error& error) {
    caught_injected_exception = std::string(error.what()) == "BQ4_INJECTED_AFTER_ALL_A_STATE_STAGED_BEFORE_COMMIT";
    if (!caught_injected_exception) throw;
  }
  const state::StateSnapshot after_rollback = request.Snapshot();
  Require(caught_injected_exception && ExactSnapshot(before, after_rollback),
          "A state did not rollback exactly after staged-output exception");

  GraphResult retry;
  {
    auto tx = request.BeginTransaction(25, 1);
    retry = decode("A_TX/D25_retry", &tx);
    Require(ExactOutputs(aborted.outputs, retry.outputs), "A same-position retry differs from aborted computation");
    stage(&tx, retry);
    tx.Commit();
  }
  Require(request.position() == 26, "A same-position retry did not commit position 26");
  request.Reset();
  const bool reset_zero = ZeroSnapshot(request.Snapshot());
  Require(reset_zero, "A reset did not clear all candidate state");
  const GraphResult replay = prefill("A_TX/P_after_reset");
  const bool replay_output_exact = ExactOutputs(source_prefill.outputs, replay.outputs);
  const bool replay_state_exact = ExactSnapshot(before, request.Snapshot(), false);
  Require(replay_output_exact && replay_state_exact, "A reset/replay changed its candidate Prefill output/state");
  const std::string report = "{\"schema\":\"BQ4_A_TRANSACTION_AUDIT_V01\",\"route\":\"A full H4 Graph\","
      "\"sample\":\"H04 known replay\",\"aborted_after_all_four_layer_outputs_staged\":true,"
      "\"exception_caught\":" + std::string(caught_injected_exception ? "true" : "false") +
      ",\"rollback_snapshot_bitwise_exact\":true,\"same_position\":25,\"retry_graph_outputs_bitwise_equal\":true,"
      "\"retry_committed_position\":26,\"reset_zero_state_exact\":" + (reset_zero ? "true" : "false") +
      ",\"prefill_replay_outputs_bitwise_equal\":" + (replay_output_exact ? "true" : "false") +
      ",\"prefill_replay_states_bitwise_equal\":" + (replay_state_exact ? "true" : "false") +
      ",\"artifact_capture\":" + (g_capture_artifacts ? "true" : "false") + "}";
  request.Close();
  return report;
}

RouteResult RunB(const std::string& package_root, const std::string& input_root, const std::string& out_root,
                 int replace_layer = -1, std::vector<std::unique_ptr<MatmulEngine>>* matmul_engines = nullptr,
                 const std::string& route_name = "B", double matmul_engine_load_ms = 0.0) {
  const FileMap input_files = LoadFileManifest(input_root);
  for (const std::string& name : {"prefill_ids.bin", "feedback_ids.bin", "prefill_embeddings.bin", "feedback_embeddings.bin"})
    VerifyPackageFile(input_root, name, input_files);
  const std::vector<int64_t> ids = ReadI64(input_root + "/prefill_ids.bin");
  const std::vector<int64_t> feedback = ReadI64(input_root + "/feedback_ids.bin");
  const std::vector<float> prompt_embedding = ReadF32(input_root + "/prefill_embeddings.bin");
  const std::vector<float> feedback_embedding = ReadF32(input_root + "/feedback_embeddings.bin");
  Require(ids.size() == 25 && feedback.size() == 4 && prompt_embedding.size() == 25 * kHidden &&
          feedback_embedding.size() == 4 * kHidden, "H04 input package identity/shape mismatch");
  state::RequestState request(kLayers, 64);
  const bool all_matmul = replace_layer == 4;
  if (all_matmul || replace_layer >= 0)
    Require(matmul_engines != nullptr, "MatMul route missing prepared engines");
  std::vector<std::string> records; Timing all_timing;
  std::vector<float> hidden = prompt_embedding;
  const auto prefill_start = Clock::now();
  auto tx = request.BeginTransaction(0, 25);
  for (std::size_t layer : kLayers) {
    const std::string kind = LayerKind(layer);
    const bool use_matmul = all_matmul || static_cast<int>(layer) == replace_layer;
    if (use_matmul) {
      Require(layer < matmul_engines->size() && (*matmul_engines)[layer], "missing MatMul engine for replaced layer");
      q4::BlockResult block = (*matmul_engines)[layer]->Run(hidden.data(), 25, 0, tx);
      Require(block.finite, "nonfinite H04 C++/MatMul Prefill output");
      hidden = std::move(block.output);
      records.push_back("{\"kind\":\"cpp_matmul_block\",\"layer\":" + std::to_string(layer) +
                        ",\"placement\":\"NPU MatMul for large Linear; CPU GDN/FA state and small projections\",\"linears\":" +
                        (*matmul_engines)[layer]->last_observations + "}");
      continue;
    }
    TensorMap inputs;
    inputs["hidden_at_block_input"] = FloatTensor({1, 25, 1024}, hidden);
    inputs["attention_mask"] = FloatTensor({1, 1, 25, 25}, CausalMask(25));
    inputs["position_ids"] = PositionIds(0, 25);
    const std::string stem = "L" + std::to_string(layer) + "_" + kind + "_P25.rknn";
    const std::string relative = "L" + std::to_string(layer) + "_" + kind + "_P25";
    const auto expected = BlockOutputShapes(layer, 25);
    GraphResult p = RunGraph(package_root + "/graphs/B/" + stem, out_root + "/B/P/" + relative, inputs, expected);
    Accumulate(&all_timing, p);
    const std::string hidden_name = "hidden_after_layer_0" + std::to_string(layer);
    hidden = p.outputs.at(hidden_name).f32;
    if (layer < 3) StageGdn(&tx, layer, p.outputs.at("present_conv_state"), p.outputs.at("present_recurrent_state"));
    else StageFaPrefill(&tx, p.outputs.at("present_key_cache"), p.outputs.at("present_value_cache"), 25);
    records.push_back(p.audit_json);
  }
  tx.Commit();
  WriteBytes(out_root + "/B/prefill_hidden.f32le.bin", hidden.data(), hidden.size() * sizeof(float));
  SaveState(out_root + "/B", request.Snapshot(), 25);
  const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
  std::vector<double> decode_ms;
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t position = 25 + step;
    const auto decode_start = Clock::now();
    auto dtx = request.BeginTransaction(position, 1);
    const std::size_t emb_begin = step * kHidden;
    hidden.assign(feedback_embedding.begin() + static_cast<std::ptrdiff_t>(emb_begin),
                  feedback_embedding.begin() + static_cast<std::ptrdiff_t>(emb_begin + kHidden));
    for (std::size_t layer : kLayers) {
      const std::string kind = LayerKind(layer);
      const bool use_matmul = all_matmul || static_cast<int>(layer) == replace_layer;
      if (use_matmul) {
        Require(layer < matmul_engines->size() && (*matmul_engines)[layer], "missing MatMul engine for replaced layer");
        q4::BlockResult block = (*matmul_engines)[layer]->Run(hidden.data(), 1, position, dtx);
        Require(block.finite, "nonfinite H04 C++/MatMul Decode output");
        hidden = std::move(block.output);
        records.push_back("{\"kind\":\"cpp_matmul_block\",\"position\":" + std::to_string(position) +
                          ",\"layer\":" + std::to_string(layer) +
                          ",\"placement\":\"NPU MatMul for large Linear; CPU GDN/FA state and small projections\",\"linears\":" +
                          (*matmul_engines)[layer]->last_observations + "}");
        continue;
      }
      TensorMap inputs;
      inputs["hidden_at_block_input"] = FloatTensor({1, 1, 1024}, hidden);
      inputs["attention_mask"] = StepMask(position);
      inputs["position_ids"] = PositionIds(position, 1);
      AddBlockStates(&inputs, dtx, layer, position);
      const std::string relative = layer < 3 ? "L" + std::to_string(layer) + "_GDN_D1.rknn" :
          "L3_FA_D_PAST" + std::to_string(position) + ".rknn";
      GraphResult d = RunGraph(package_root + "/graphs/B/" + relative,
                               out_root + "/B/D" + std::to_string(position) + "/" + relative,
                               inputs, BlockOutputShapes(layer, position + 1, true));
      Accumulate(&all_timing, d);
      const std::string hidden_name = "hidden_after_layer_0" + std::to_string(layer);
      hidden = d.outputs.at(hidden_name).f32;
      if (layer < 3) StageGdn(&dtx, layer, d.outputs.at("present_conv_state"), d.outputs.at("present_recurrent_state"));
      else StageFaDecode(&dtx, position, d.outputs.at("present_key_cache"), d.outputs.at("present_value_cache"));
      records.push_back(d.audit_json);
    }
    dtx.Commit();
    WriteBytes(out_root + "/B/decode_position_" + std::to_string(position) + "_hidden.f32le.bin",
               hidden.data(), hidden.size() * sizeof(float));
    SaveState(out_root + "/B", request.Snapshot(), position + 1);
    decode_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count());
  }
  Require(request.position() == 29, "B route did not commit four Decode positions");
  std::ostringstream json; json << std::setprecision(12)
    << "{\"schema\":\"BQ4_BOARD_ROUTE_" << route_name << "_V01\",\"status\":\"DEVICE_" << route_name << "_SELF_P_CONTINUOUS_4D\","
    << "\"module\":\"四个完整Decoder Block，真实层0/1/2 GDN与层3 FA，候选Graph／C++ MatMul按层连接\","
    << "\"artifact_capture\":" << (g_capture_artifacts ? "true" : "false") << ","
    << "\"state_source\":\"this route candidate outputs only; no official state injection\","
    << "\"matmul_engine_load_ms_separate\":" << matmul_engine_load_ms
    << ",\"prefill_ms\":" << prefill_ms << ",\"decode_ms_by_step\":[";
  for (std::size_t i = 0; i < decode_ms.size(); ++i) json << (i ? "," : "") << decode_ms[i];
  double dsum = 0; for (double value : decode_ms) dsum += value;
  json << "],\"decode_total_ms\":" << dsum << ",\"graph_api_timing_sum_ms\":{\"init\":" << all_timing.init
       << ",\"inputs_set\":" << all_timing.set << ",\"run_api\":" << all_timing.run
       << ",\"outputs_get_capture_release\":" << all_timing.capture << "},\"request_position\":" << request.position()
       << ",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) json << (i ? "," : "") << records[i];
  json << "],\"matmul_context_close\":[";
  bool first_close = true;
  if (matmul_engines) for (std::size_t layer = 0; layer < matmul_engines->size(); ++layer) {
    if (!(*matmul_engines)[layer]) continue;
    if (!first_close) json << ',';
    first_close = false;
    json << "{\"layer\":" << layer << ",\"contexts\":" << (*matmul_engines)[layer]->Close() << '}';
  }
  json << "]}"; request.Close(); return {json.str(), prefill_ms, decode_ms};
}

std::string RunBTransactionAudit(const std::string& package_root, const std::string& input_root,
                                const std::string& out_root) {
  const FileMap input_files = LoadFileManifest(input_root);
  for (const std::string& name : {"prefill_ids.bin", "feedback_ids.bin", "prefill_embeddings.bin", "feedback_embeddings.bin"})
    VerifyPackageFile(input_root, name, input_files);
  const std::vector<int64_t> ids = ReadI64(input_root + "/prefill_ids.bin");
  const std::vector<int64_t> feedback = ReadI64(input_root + "/feedback_ids.bin");
  const std::vector<float> prompt_embedding = ReadF32(input_root + "/prefill_embeddings.bin");
  const std::vector<float> feedback_embedding = ReadF32(input_root + "/feedback_embeddings.bin");
  Require(ids.size() == 25 && feedback.size() == 4 && prompt_embedding.size() == 25 * kHidden &&
          feedback_embedding.size() == 4 * kHidden, "B transaction audit H04 identity/shape mismatch");
  state::RequestState request(kLayers, 64);
  const auto prefill = [&](const std::string& name) {
    auto tx = request.BeginTransaction(0, 25);
    std::vector<float> hidden = prompt_embedding;
    std::vector<GraphResult> graphs;
    for (std::size_t layer : kLayers) {
      TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, hidden)},
                       {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                       {"position_ids", PositionIds(0, 25)}};
      const std::string kind = LayerKind(layer);
      const std::string file = "L" + std::to_string(layer) + "_" + kind + "_P25.rknn";
      GraphResult p = RunGraph(package_root + "/graphs/B/" + file, out_root + "/" + name + "/" + file,
                               inputs, BlockOutputShapes(layer, 25));
      hidden = p.outputs.at("hidden_after_layer_0" + std::to_string(layer)).f32;
      if (layer < 3) StageGdn(&tx, layer, p.outputs.at("present_conv_state"), p.outputs.at("present_recurrent_state"));
      else StageFaPrefill(&tx, p.outputs.at("present_key_cache"), p.outputs.at("present_value_cache"), 25);
      graphs.push_back(std::move(p));
    }
    tx.Commit();
    return graphs;
  };
  const auto decode = [&](const std::string& name, state::RequestState::Transaction* tx) {
    const std::size_t position = 25;
    std::vector<float> hidden(feedback_embedding.begin(), feedback_embedding.begin() + static_cast<std::ptrdiff_t>(kHidden));
    std::vector<GraphResult> graphs;
    for (std::size_t layer : kLayers) {
      TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 1, 1024}, hidden)},
                       {"attention_mask", StepMask(position)}, {"position_ids", PositionIds(position, 1)}};
      AddBlockStates(&inputs, *tx, layer, position);
      const std::string kind = LayerKind(layer);
      const std::string file = layer < 3 ? "L" + std::to_string(layer) + "_GDN_D1.rknn" : "L3_FA_D_PAST25.rknn";
      GraphResult d = RunGraph(package_root + "/graphs/B/" + file, out_root + "/" + name + "/" + file,
                               inputs, BlockOutputShapes(layer, position + 1, true));
      hidden = d.outputs.at("hidden_after_layer_0" + std::to_string(layer)).f32;
      if (layer < 3) StageGdn(tx, layer, d.outputs.at("present_conv_state"), d.outputs.at("present_recurrent_state"));
      else StageFaDecode(tx, position, d.outputs.at("present_key_cache"), d.outputs.at("present_value_cache"));
      graphs.push_back(std::move(d));
    }
    return graphs;
  };

  const std::vector<GraphResult> source_prefill = prefill("B_TX/P_source");
  const state::StateSnapshot before = request.Snapshot();
  std::vector<GraphResult> aborted;
  bool caught_injected_exception = false;
  try {
    auto tx = request.BeginTransaction(25, 1);
    aborted = decode("B_TX/D25_aborted", &tx);
    throw std::runtime_error("BQ4_INJECTED_AFTER_ALL_FOUR_BLOCK_OUTPUTS_STAGED_BEFORE_COMMIT");
  } catch (const std::runtime_error& error) {
    caught_injected_exception = std::string(error.what()) == "BQ4_INJECTED_AFTER_ALL_FOUR_BLOCK_OUTPUTS_STAGED_BEFORE_COMMIT";
    if (!caught_injected_exception) throw;
  }
  const state::StateSnapshot after_rollback = request.Snapshot();
  Require(caught_injected_exception && ExactSnapshot(before, after_rollback),
          "B state did not rollback exactly after all layer outputs were staged");

  std::vector<GraphResult> retry;
  {
    auto tx = request.BeginTransaction(25, 1);
    retry = decode("B_TX/D25_retry", &tx);
    Require(ExactGraphOutputs(aborted, retry), "B same-position retry differs from aborted layer outputs");
    tx.Commit();
  }
  Require(request.position() == 26, "B same-position retry did not commit position 26");
  request.Reset();
  const bool reset_zero = ZeroSnapshot(request.Snapshot());
  Require(reset_zero, "B reset did not clear all four layer states");
  const std::vector<GraphResult> replay = prefill("B_TX/P_after_reset");
  const bool replay_outputs_exact = ExactGraphOutputs(source_prefill, replay);
  const bool replay_state_exact = ExactSnapshot(before, request.Snapshot(), false);
  Require(replay_outputs_exact && replay_state_exact, "B reset/replay changed its candidate Prefill outputs/state");
  const std::string report = "{\"schema\":\"BQ4_B_TRANSACTION_AUDIT_V01\",\"route\":\"three per-layer GDN Graphs plus FA Graph\","
      "\"sample\":\"H04 known replay\",\"aborted_after_all_four_layer_outputs_staged\":true,"
      "\"exception_caught\":" + std::string(caught_injected_exception ? "true" : "false") +
      ",\"rollback_snapshot_bitwise_exact\":true,\"same_position\":25,\"retry_all_four_graph_outputs_bitwise_equal\":true,"
      "\"retry_committed_position\":26,\"reset_zero_state_exact\":" + (reset_zero ? "true" : "false") +
      ",\"prefill_replay_outputs_bitwise_equal\":" + (replay_outputs_exact ? "true" : "false") +
      ",\"prefill_replay_states_bitwise_equal\":" + (replay_state_exact ? "true" : "false") +
      ",\"artifact_capture\":" + (g_capture_artifacts ? "true" : "false") + "}";
  request.Close();
  return report;
}

std::vector<std::unique_ptr<MatmulEngine>> PrepareMatmulEngines(const std::string& input_root,
                                                                int replacement_layer,
                                                                double* elapsed_ms) {
  const auto start = Clock::now();
  const FileMap files = LoadFileManifest(input_root);
  std::vector<std::unique_ptr<MatmulEngine>> engines(4);
  for (std::size_t layer = 0; layer < 4; ++layer) {
    if (replacement_layer == 4 || static_cast<int>(layer) == replacement_layer) {
      const std::string f32_prefix = "weights_f32/L" + std::to_string(layer) + "_";
      std::size_t verified_f32_weight_files = 0;
      for (const auto& file : files) if (file.first.compare(0, f32_prefix.size(), f32_prefix) == 0) {
        VerifyPackageFile(input_root, file.first, files);
        ++verified_f32_weight_files;
      }
      Require(verified_f32_weight_files > 0, "no layer-specific FP32 block weights in package manifest");
      const std::string owner = "BQ4_" + (replacement_layer == 4 ? std::string("C") : std::string("BF_L" + std::to_string(layer))) +
                                "_L" + std::to_string(layer);
      engines[layer].reset(new MatmulEngine(input_root, files, layer, owner));
    }
  }
  *elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  return engines;
}

std::vector<std::unique_ptr<MatmulEngine>> PrepareMatmulEnginesForLayers(
    const std::string& input_root, const std::vector<std::size_t>& selected_layers,
    const std::string& route, double* elapsed_ms) {
  const auto start = Clock::now();
  const FileMap files = LoadFileManifest(input_root);
  std::vector<std::unique_ptr<MatmulEngine>> engines(24);
  if (selected_layers.size() == 24 && g_h24_matmul_context_policy == "shared-shape-bank") {
    g_h24_shared_matmul_bank = CreateH24SharedMatmulBank(input_root, files);
    for (std::size_t layer : selected_layers) {
      Require(layer < engines.size(), "selected MatMul layer is outside the frozen 24-layer Qwen model");
      const std::string prefix = "weights_f32/L" + std::to_string(layer) + "_";
      std::size_t count = 0;
      for (const auto& file : files) if (file.first.compare(0, prefix.size(), prefix) == 0) {
        VerifyPackageFile(input_root, file.first, files);
        ++count;
      }
      Require(count > 0, "missing route-specific FP32 weights for layer " + std::to_string(layer));
      q4::BlockWeights layer_weights = q4::BlockWeights::LoadMatmulGlue(
          input_root + "/weights_f32", layer,
          IsFaLayer(layer) ? q4::LayerKind::kFullAttention : q4::LayerKind::kGdn);
      engines[layer].reset(new MatmulEngine(std::move(layer_weights),
          g_h24_shared_matmul_bank->contexts, layer, g_h24_shared_matmul_bank, layer == selected_layers.front()));
      if (g_fd_inventory_after_first_matmul.empty()) g_fd_inventory_after_first_matmul = FdInventoryJson();
    }
    *elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return engines;
  }
  Require(g_h24_matmul_context_policy == "resident-per-projection",
          "shared-shape-bank policy is only supported for the complete H24 route");
  g_h24_matmul_context_policy = "resident-per-projection";
  for (std::size_t layer : selected_layers) {
    Require(layer < engines.size(), "selected MatMul layer is outside the frozen 24-layer Qwen model");
    const std::string prefix = "weights_f32/L" + std::to_string(layer) + "_";
    std::size_t count = 0;
    for (const auto& file : files) if (file.first.compare(0, prefix.size(), prefix) == 0) {
      VerifyPackageFile(input_root, file.first, files);
      ++count;
    }
    Require(count > 0, "missing route-specific FP32 weights for layer " + std::to_string(layer));
    engines[layer].reset(new MatmulEngine(input_root, files, layer, "BQ411_" + route + "_L" + std::to_string(layer)));
    if (g_fd_inventory_after_first_matmul.empty()) g_fd_inventory_after_first_matmul = FdInventoryJson();
  }
  *elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  return engines;
}

std::vector<float> LookupEmbedding(const std::vector<int64_t>& token_ids) {
  Require(g_embedding_table.size() == 248320u * kHidden, "embedding table is not loaded with frozen Qwen dimensions");
  std::vector<float> hidden;
  hidden.reserve(token_ids.size() * kHidden);
  for (int64_t token : token_ids) {
    Require(token >= 0 && token < 248320, "token ID outside Qwen vocabulary");
    const std::size_t offset = static_cast<std::size_t>(token) * kHidden;
    hidden.insert(hidden.end(), g_embedding_table.begin() + static_cast<std::ptrdiff_t>(offset),
                  g_embedding_table.begin() + static_cast<std::ptrdiff_t>(offset + kHidden));
  }
  return hidden;
}

bool IsH4DecodeRoute(const std::string& route) { return route == "R1H" || route == "R2H"; }
bool IsBlockDecodeRoute(const std::string& route) { return route == "R1B" || route == "R2B" || route == "R3B" || route == "R2BGDN0B1"; }
bool IsH24Route(const std::string& route) {
  return route == "H24_MM" || route == "H24_MIX" || route == "H24_HEAD_MM" ||
         route == "H24_HEAD_MIX" || route == "H24_GREEDY_MM" || route == "H24_GREEDY_MIX" ||
         route == "H24_HEAD_AUDIT_MIX" || route == "H24REBUILD_MM" || route == "H24REBUILD_MIX";
}
bool IsH24MixRoute(const std::string& route) {
  return route == "H24_MIX" || route == "H24_HEAD_MIX" || route == "H24_GREEDY_MIX" ||
         route == "H24_HEAD_AUDIT_MIX" || route == "H24REBUILD_MIX";
}
bool IsH24HeadRoute(const std::string& route) {
  return route == "H24_HEAD_MM" || route == "H24_HEAD_MIX" ||
         route == "H24_GREEDY_MM" || route == "H24_GREEDY_MIX" || route == "H24_HEAD_AUDIT_MIX";
}
bool IsH24GreedyRoute(const std::string& route) {
  return route == "H24_GREEDY_MM" || route == "H24_GREEDY_MIX";
}
bool IsKnownQ4_2Route(const std::string& route) {
  return route == "R0" || route == "R1H" || route == "R1B" || route == "R2H" || route == "R2B" || route == "R3B" || route == "R4M" || route == "R2BGDN0B1" || route == "GDN0_C1_ROW_CAT" || route == "H8_MM" || route == "H8_GMASK" || route == "H4_C1L0_GMASK" || route == "H8_MIX" || route == "H8_MM_SMOKE" || route == "H8_MIX_SMOKE" || route == "H12_MM" || route == "H12_MIX" || route == "H24_GREEDYREBUILD_MM" || route == "H24_GREEDYREBUILD_MIX" || IsH24Route(route);
}
std::string NormalizeRoute(const std::string& route) {
  if (route == "R2B-GDN0-B1") return "R2BGDN0B1";
  if (route == "R4-M") return "R4M";
  if (route == "R1-H") return "R1H";
  if (route == "R1-B") return "R1B";
  if (route == "R2-H") return "R2H";
  if (route == "R2-B") return "R2B";
  if (route == "R3-B") return "R3B";
  return route;
}

std::string DisplayRoute(const std::string& route) {
  if (route == "R2BGDN0B1") return "R2B-GDN0-B1";
  if (route == "R4M") return "R4-M";
  if (route == "R1H") return "R1-H";
  if (route == "R1B") return "R1-B";
  if (route == "R2H") return "R2-H";
  if (route == "R2B") return "R2-B";
  if (route == "R3B") return "R3-B";
  return route;
}
bool PUsesMatmul(const std::string& route, std::size_t layer) {
  if (route == "GDN0_C1_ROW_CAT") return false;
  if (IsH24Route(route)) return !IsH24MixRoute(route) || IsGdnLayer(layer);
  if (route == "H8_MM" || route == "H8_MM_SMOKE" || route == "H12_MM" || route == "H24_MM") return true;
  if (route == "H8_MIX" || route == "H8_MIX_SMOKE" || route == "H12_MIX") return IsGdnLayer(layer);
  if (route == "H8_GMASK") return IsGdnLayer(layer);
  if (route == "H4_C1L0_GMASK") return layer == 1 || layer == 2;
  if (route == "R0" || route == "R1H" || route == "R1B") return true;
  if (route == "R2H" || route == "R2B" || route == "R4M" || route == "R2BGDN0B1") return layer < 3;
  return false;
}
bool PUsesGraph(const std::string& route, std::size_t layer) {
  if (route == "GDN0_C1_ROW_CAT") return layer == 0;
  if (IsH24MixRoute(route)) return IsFaLayer(layer);
  if (route == "H8_GMASK" || route == "H8_MIX" || route == "H8_MIX_SMOKE" || route == "H12_MIX") return IsFaLayer(layer);
  if (route == "H4_C1L0_GMASK") return layer == 0 || layer == 3;
  if (route == "R2H" || route == "R2B" || route == "R4M" || route == "R2BGDN0B1") return layer == 3;
  return route == "R3B";
}
bool DUsesMatmul(const std::string& route) { return route == "R0" || route == "R4M" || route == "GDN0_C1_ROW_CAT" || route == "H8_MM" || route == "H8_GMASK" || route == "H4_C1L0_GMASK" || route == "H8_MIX" || route == "H8_MM_SMOKE" || route == "H8_MIX_SMOKE" || route == "H12_MM" || route == "H12_MIX" || IsH24Route(route); }

struct RunSpec {
  std::string route;
  std::size_t active_layers = 4;
  std::size_t prefill_tokens = 25;
  std::size_t decode_steps = 4;
  std::size_t capacity = 64;
  std::vector<std::string> prefill_backend_by_layer;
  std::string decode_backend = "MatMul";
  bool run_language_head = false;
  std::size_t greedy_cap = 0;
  std::set<int64_t> stopset{248044, 248046};
};

RunSpec MakeRunSpec(const std::string& route) {
  RunSpec spec;
  spec.route = route;
  if (route == "GDN0_C1_ROW_CAT") spec.active_layers = 1;
  else if (route == "H8_MM" || route == "H8_GMASK" || route == "H8_MIX" || route == "H8_MM_SMOKE" || route == "H8_MIX_SMOKE") spec.active_layers = 8;
  else if (route == "H12_MM" || route == "H12_MIX") spec.active_layers = 12;
  else if (IsH24Route(route)) spec.active_layers = 24;
  const bool long_route = route == "H8_MM" || route == "H8_MIX" || route == "H12_MM" || route == "H12_MIX" ||
                          IsH24Route(route);
  spec.decode_steps = route == "H24_HEAD_AUDIT_MIX" ? 1 : long_route ? 32 : 4;
  spec.run_language_head = IsH24HeadRoute(route);
  spec.greedy_cap = IsH24GreedyRoute(route) ? 16 : 0;
  if (IsH24GreedyRoute(route)) {
    const char* configured_cap = std::getenv("BQ412_DIAG_GREEDY_NEW_TOKEN_CAP");
    if (configured_cap && configured_cap[0] != '\0') {
      std::size_t cap = 0;
      for (const char* digit = configured_cap; *digit != '\0'; ++digit) {
        Require(*digit >= '0' && *digit <= '9',
                "BQ412_DIAG_GREEDY_NEW_TOKEN_CAP must contain decimal digits only");
        cap = cap * 10 + static_cast<std::size_t>(*digit - '0');
        Require(cap <= 16, "BQ412_DIAG_GREEDY_NEW_TOKEN_CAP cannot exceed the fixed cap of 16");
      }
      Require(cap >= 2, "BQ412_DIAG_GREEDY_NEW_TOKEN_CAP must allow one generated token and one Decode");
      spec.greedy_cap = cap;
    }
  }
  spec.prefill_backend_by_layer.reserve(spec.active_layers);
  for (std::size_t layer = 0; layer < spec.active_layers; ++layer)
    spec.prefill_backend_by_layer.push_back(PUsesGraph(route, layer) ? "G_MASK_GRAPH" : "MATMUL");
  return spec;
}

std::string GraphPathForRoute(const std::string& package_root, const std::string& route,
                              std::size_t layer, const std::string& phase, std::size_t position) {
  if (route == "R2BGDN0B1" && phase == "D" && layer == 0) {
    const char* override_path = std::getenv("BQ44_GDN0_B1_GRAPH");
    Require(override_path != nullptr && *override_path != '\0', "R2B-GDN0-B1 requires BQ44_GDN0_B1_GRAPH");
    return std::string(override_path);
  }
  if (route == "GDN0_C1_ROW_CAT" && phase == "P" && layer == 0)
    return package_root + "/graphs/B/L0_GDN_P25_C1_ROW_CAT_FULL.rknn";
  const std::string selected_package = package_root +
      (route == "R3B" ? "/BQ42_D04_R3B_GRAPH_PACKAGE_REPAIR01" : "");
  if (phase == "H4D") return selected_package + "/graphs/A/H4_D_PAST" + std::to_string(position) + ".rknn";
  if (phase == "P") {
    if (route == "H4_C1L0_GMASK" && layer == 0)
      return selected_package + "/graphs/B/L0_GDN_P25_C1_SCAN_FULL.rknn";
    if (route == "H8_GMASK" && IsFaLayer(layer))
      return selected_package + "/graphs/B/L" + std::to_string(layer) + "_FA_P25.rknn";
    if (IsFaLayer(layer)) return selected_package + "/graphs/B/L" + std::to_string(layer) + "_FA_P25.rknn";
    return selected_package + "/graphs/B/L" + std::to_string(layer) + "_GDN_P25.rknn";
  }
  if (layer < 3) return selected_package + "/graphs/B/L" + std::to_string(layer) + "_GDN_D1.rknn";
  return selected_package + "/graphs/B/L3_FA_D_PAST" + std::to_string(position) + ".rknn";
}

std::map<std::string, std::vector<uint32_t>> H4DecodeOutputShapes(std::size_t length) {
  const uint32_t tokens = static_cast<uint32_t>(length);
  return {{"hidden_after_h4", {1, 1, 1024}},
          {"layer_00_conv_state", {1, 6144, 4}}, {"layer_00_recurrent_state", {1, 16, 128, 128}},
          {"layer_01_conv_state", {1, 6144, 4}}, {"layer_01_recurrent_state", {1, 16, 128, 128}},
          {"layer_02_conv_state", {1, 6144, 4}}, {"layer_02_recurrent_state", {1, 16, 128, 128}},
          {"layer_03_key_cache", {1, 2, tokens, 256}}, {"layer_03_value_cache", {1, 2, tokens, 256}}};
}

struct RouteMeasurement {
  double prefill_ms = 0.0;
  double prefill_to_decode_ms = 0.0;
  std::vector<double> decode_ms;
  double decode_parent_wall_ms = 0.0;
  double decode_between_steps_ms = 0.0;
  double total_ms = 0.0;
  std::uint64_t t_accept_monotonic_ns = 0;
  std::uint64_t t_first_publish_monotonic_ns = 0;
  std::uint64_t t_last_publish_monotonic_ns = 0;
  std::uint64_t t_return_monotonic_ns = 0;
  std::vector<std::uint64_t> published_id_monotonic_ns;
  q512::IdReceiverState id_receiver;
  Clock::time_point first_publish_time{};
  Clock::time_point last_publish_time{};
  double rearm_ms = 0.0;
  double prefill_to_decode_rearm_ms = 0.0;
  double graph_phase_switch_ms = 0.0;
  std::size_t graph_context_switch_count = 0;
  double other_ms = 0.0;
  std::size_t final_position = 0;
  std::vector<float> prefill_hidden;
  state::StateSnapshot prefill_state;
  std::vector<std::vector<float>> decode_hidden;
  std::vector<state::StateSnapshot> decode_states;
  bool injected_fault_caught = false;
  bool rollback_snapshot_exact = false;
  std::string injected_fault_message;
  bool phase_switch_fault_caught = false;
  bool phase_switch_snapshot_exact = false;
  std::size_t phase_switch_position = 0;
  double phase_switch_fault_graph_switch_ms = 0.0;
  std::string phase_switch_fault_message;
  bool precommit_fault_caught = false;
  bool precommit_fault_snapshot_exact = false;
  std::size_t precommit_fault_position = 0;
  std::string precommit_fault_message;
  bool fault_attempt_token_unpublished = false;
  bool fault_attempt_generated_ids_unchanged = false;
  bool fault_attempt_id_timestamps_unchanged = false;
  bool fault_attempt_language_ids_unchanged = false;
  bool fault_attempt_language_records_unchanged = false;
  bool fault_attempt_receiver_state_unchanged = false;
  bool fault_attempt_pending_head_state_unchanged = false;
  bool fault_attempt_worker_pool_quiescent = false;
  std::size_t fault_attempt_timestamp_count_before = 0;
  std::size_t fault_attempt_timestamp_count_after = 0;
  std::size_t fault_attempt_language_id_count_before = 0;
  std::size_t fault_attempt_language_id_count_after = 0;
  std::size_t fault_attempt_language_record_count_before = 0;
  std::size_t fault_attempt_language_record_count_after = 0;
  std::size_t fault_attempt_published_count_before = 0;
  std::size_t fault_attempt_published_count_after = 0;
  bool fault_attempt_head_selected_token = false;
  int64_t fault_attempt_selected_token_id = -1;
  bool fault_attempt_decode_input_token_rollback_exact = false;
  int64_t fault_attempt_decode_input_token_before = -1;
  int64_t fault_attempt_decode_input_token_after = -1;
  state::StateSnapshot injected_fault_before_state;
  state::StateSnapshot injected_fault_rollback_state;
  bool h4_ready_d25_repeat_attempted = false;
  bool h4_ready_d25_repeat_outputs_bitwise_equal = false;
  double h4_ready_d25_repeat_wall_ms = 0.0;
  bool h4_ready_d25_repeat_had_no_init_switch = false;
  std::vector<float> final_hidden;
  state::StateSnapshot final_state;
  std::vector<std::string> graph_records;
  std::vector<std::string> graph_phase_switches;
  std::vector<std::string> matmul_records;
  std::vector<std::string> prefill_profile_records;
  std::vector<std::string> profile_records;
  std::vector<std::string> language_output_records;
  std::vector<std::string> bq54_head_identity_rows;
  std::vector<std::string> bq54_committed_identity_rows;
  std::vector<std::string> head_fixture_records;
  std::vector<int64_t> language_token_ids;
  std::vector<int64_t> generated_token_ids;
  std::string generation_stop_reason;
  std::size_t decode_steps_executed = 0;
};

std::string CommittedStateProbeJson(const state::StateSnapshot& snapshot) {
  std::uint64_t hash = 14695981039346656037ull;
  std::size_t bytes = 0;
  const auto append = [&](const std::vector<float>& values) {
    const unsigned char* data = reinterpret_cast<const unsigned char*>(values.data());
    const std::size_t count = values.size() * sizeof(float);
    for (std::size_t i = 0; i < count; ++i) {
      hash ^= data[i];
      hash *= 1099511628211ull;
    }
    bytes += count;
  };
  for (const auto& layer : snapshot.layers) {
    if (IsGdnLayer(layer.layer_index)) {
      append(layer.convolution_history);
      append(layer.recurrent_matrix);
    } else {
      append(layer.keys);
      append(layer.values);
    }
  }
  std::ostringstream value;
  value << std::hex << std::setw(16) << std::setfill('0') << hash;
  return "{\"algorithm\":\"FNV-1a-64 over serialized active-layer float32 state arrays\","
         "\"hex\":" + Quote(value.str()) + ",\"bytes\":" + std::to_string(bytes) +
         ",\"position\":" + std::to_string(snapshot.committed_tokens) +
         ",\"layers\":" + std::to_string(snapshot.layers.size()) + "}";
}

std::string Q5AuditLogitPath(const std::string& root, const std::string& phase, std::size_t position) {
  return root + "/" + phase + std::to_string(position) + ".fp32.f32le.bin";
}

void Q5AuditLogitEvidence(const std::vector<float>& logits, const std::string& phase,
                          std::size_t position) {
  const char* capture_env = std::getenv("BQ51_AUDIT_EVIDENCE_CAPTURE_ROOT");
  const char* reference_env = std::getenv("BQ51_AUDIT_EVIDENCE_REFERENCE_ROOT");
  const char* compare_env = std::getenv("BQ51_AUDIT_EVIDENCE_COMPARE_ROOT");
  if ((!capture_env || !capture_env[0]) && (!reference_env || !reference_env[0])) return;
  Require(g_bq51_mode_active && g_bq51_audit_mode,
          "Q5-1 full-logit evidence is restricted to an explicit q5-audit-once event");
  const std::size_t bytes = logits.size() * sizeof(float);
  if (capture_env && capture_env[0]) {
    WriteOwnedBytes(Q5AuditLogitPath(capture_env, phase, position), logits.data(), bytes);
  }
  if (reference_env && reference_env[0]) {
    Require(compare_env && compare_env[0], "Q5-1 logit comparison requires a report root");
    const std::string reference_path = Q5AuditLogitPath(reference_env, phase, position);
    const std::vector<uint8_t> reference = ReadBytes(reference_path);
    const bool equal = reference.size() == bytes &&
        (bytes == 0 || std::memcmp(reference.data(), logits.data(), bytes) == 0);
    const std::string report_root(compare_env);
    MakeDir(report_root);
    std::ostringstream report;
    report << "{\"schema\":\"BQ51_FULL_LOGIT_EQUALITY_V1\",\"phase\":" << Quote(phase)
           << ",\"position\":" << position << ",\"reference_path\":" << Quote(reference_path)
           << ",\"reference_bytes\":" << reference.size() << ",\"candidate_bytes\":" << bytes
           << ",\"bitwise_equal\":" << (equal ? "true" : "false") << "}";
    WriteText(report_root + "/logits_" + phase + std::to_string(position) + ".json", report.str());
  }
}

void Q5AuditStateEvidence(const state::StateSnapshot& snapshot) {
  const char* capture_env = std::getenv("BQ51_AUDIT_EVIDENCE_CAPTURE_ROOT");
  const char* reference_env = std::getenv("BQ51_AUDIT_EVIDENCE_REFERENCE_ROOT");
  const char* compare_env = std::getenv("BQ51_AUDIT_EVIDENCE_COMPARE_ROOT");
  if ((!capture_env || !capture_env[0]) && (!reference_env || !reference_env[0])) return;
  Require(g_bq51_mode_active && g_bq51_audit_mode,
          "Q5-1 state evidence is restricted to an explicit q5-audit-once event");
  const std::string state_root = "state_position_" + std::to_string(snapshot.committed_tokens);
  std::ostringstream report;
  report << "{\"schema\":\"BQ51_FINAL_STATE_EQUALITY_V1\",\"position\":"
         << snapshot.committed_tokens << ",\"layers\":" << snapshot.layers.size()
         << ",\"arrays\":[";
  bool all_equal = true;
  bool first = true;
  const auto compare_array = [&](const state::LayerRequestState& layer, const std::string& name,
                                 const std::vector<float>& values) {
    const std::string relative = state_root + "/L" + std::to_string(layer.layer_index) + "/" + name;
    const std::size_t bytes = values.size() * sizeof(float);
    if (capture_env && capture_env[0])
      WriteOwnedBytes(std::string(capture_env) + "/" + relative, values.data(), bytes);
    if (reference_env && reference_env[0]) {
      const std::vector<uint8_t> reference = ReadBytes(std::string(reference_env) + "/" + relative);
      const bool equal = reference.size() == bytes &&
          (bytes == 0 || std::memcmp(reference.data(), values.data(), bytes) == 0);
      all_equal = all_equal && equal;
      report << (first ? "" : ",") << "{\"layer\":" << layer.layer_index
             << ",\"name\":" << Quote(name) << ",\"elements\":" << values.size()
             << ",\"bytes\":" << bytes << ",\"reference_bytes\":" << reference.size()
             << ",\"bitwise_equal\":" << (equal ? "true" : "false") << "}";
      first = false;
    }
  };
  for (const auto& layer : snapshot.layers) {
    if (IsGdnLayer(layer.layer_index)) {
      compare_array(layer, "conv.f32le.bin", layer.convolution_history);
      compare_array(layer, "recurrent.f32le.bin", layer.recurrent_matrix);
    } else {
      compare_array(layer, "key_capacity.f32le.bin", layer.keys);
      compare_array(layer, "value_capacity.f32le.bin", layer.values);
    }
  }
  if (reference_env && reference_env[0]) {
    Require(compare_env && compare_env[0], "Q5-1 state comparison requires a report root");
    report << "],\"bitwise_equal\":" << (all_equal ? "true" : "false") << "}";
    const std::string report_root(compare_env);
    MakeDir(report_root);
    WriteText(report_root + "/final_state.json", report.str());
  }
}

std::string FloatVectorFnv1a64(const std::vector<float>& values) {
  std::uint64_t hash = 14695981039346656037ull;
  const unsigned char* data = reinterpret_cast<const unsigned char*>(values.data());
  const std::size_t bytes = values.size() * sizeof(float);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= data[i];
    hash *= 1099511628211ull;
  }
  std::ostringstream out;
  out << std::hex << std::setw(16) << std::setfill('0') << hash;
  return out.str();
}

void RequireGreedyMeasurementCommitted(const RouteMeasurement& sample,
                                       const state::RequestState& request,
                                       const RunSpec& run_spec, const char* phase) {
  const std::size_t generated_count = sample.generated_token_ids.size();
  Require(run_spec.greedy_cap > 0 && generated_count > 0 && generated_count <= run_spec.greedy_cap,
          std::string(phase) + " greedy output count is outside the configured cap");
  Require((g_timing_fastpath ? sample.language_token_ids.empty()
                             : sample.language_token_ids.size() == generated_count) &&
              (g_timing_fastpath ? sample.language_output_records.empty()
                                 : sample.language_output_records.size() == generated_count),
          std::string(phase) + " greedy language outputs are not aligned with committed publications");
  Require(sample.decode_steps_executed + 1 == generated_count,
          std::string(phase) + " greedy Decode count does not match committed generated IDs");
  Require(sample.final_position == request.position() &&
              sample.final_position == run_spec.prefill_tokens + sample.decode_steps_executed,
          std::string(phase) + " greedy committed state position does not match completed Prefill/Decode");

  const std::int64_t last_token = sample.generated_token_ids.back();
  const bool stopped_by_token = run_spec.stopset.count(last_token) != 0;
  const bool reached_cap = generated_count == run_spec.greedy_cap;
  Require(stopped_by_token || reached_cap,
          std::string(phase) + " greedy generation ended without a stop token or the output cap");
  const std::string expected_reason = stopped_by_token
      ? "stopset_token_" + std::to_string(last_token)
      : "max_new_tokens";
  Require(sample.generation_stop_reason == expected_reason,
          std::string(phase) + " greedy stop reason disagrees with the last committed output");
  if (g_timing_fastpath)
    Require(sample.t_accept_monotonic_ns > 0 &&
                sample.t_first_publish_monotonic_ns >= sample.t_accept_monotonic_ns &&
                sample.t_last_publish_monotonic_ns >= sample.t_first_publish_monotonic_ns,
            std::string(phase) + " monotonic token publication timestamps are incomplete or unordered");
  if (g_bq51_mode_active)
    Require(sample.published_id_monotonic_ns.size() == sample.generated_token_ids.size(),
            std::string(phase) + " bounded ID/timestamp receiver lengths differ");
}

void BQ57RepeatSnapshot(const std::vector<float>& hidden, const state::StateSnapshot& snapshot) {
  if (!g_bq57_repeat_states) return;
  auto bytes = [&](const void* p, std::size_t n) {g_bq57_repeat_states->write(static_cast<const char*>(p), static_cast<std::streamsize>(n));};
  auto number = [&](std::uint64_t n) {bytes(&n,sizeof(n));};
  auto floats = [&](const std::vector<float>& x, std::size_t n) {
    Require(n<=x.size(),"BQ57 repeat valid state length invalid");number(n);if(n)bytes(x.data(),n*sizeof(float));
  };
  number(snapshot.committed_tokens); number(snapshot.layers.size());floats(hidden,hidden.size());
  for (const auto& layer:snapshot.layers) {
    number(layer.layer_index);number(static_cast<std::uint64_t>(layer.layer_type));number(layer.valid_tokens);
    floats(layer.convolution_history,layer.convolution_history.size());floats(layer.recurrent_matrix,layer.recurrent_matrix.size());
    floats(layer.keys,layer.keys.empty()?0:layer.valid_tokens*512);floats(layer.values,layer.values.empty()?0:layer.valid_tokens*512);
  }
  Require(static_cast<bool>(*g_bq57_repeat_states),"BQ57 repeat state write failed");
}

RouteMeasurement RunQ4_2Request(const std::string& package_root, const std::string& output_root,
                                const std::string& route, const std::vector<int64_t>& ids,
                                const std::vector<int64_t>& feedback,
                                std::vector<std::unique_ptr<MatmulEngine>>& engines,
                                bool capture, std::size_t request_index,
                                const std::vector<std::string>& prefill_graphs,
                                const std::vector<std::string>& decode_graphs,
                                double* graph_init_ms_total,
                                state::RequestState* request_override = nullptr,
                                int audit_fault_layer = -1,
                                bool retry_after_injected_fault = false,
                                bool inject_phase_switch_fault = false,
                                bool repeat_ready_h4_d25 = false,
                                int audit_precommit_position = -1,
                                bool audit_prefill_graph_fault = false,
                                int audit_fault_position = 25) {
  RunSpec run_spec = MakeRunSpec(route);
  if (g_bq51_mode_active && g_bq51_stop_policy == "CAP_ONLY") run_spec.stopset.clear();
  if (g_bq51_mode_active) {
    Require(route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH" &&
                g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first &&
                g_h24_matmul_context_policy == "resident-per-projection" &&
                g_resource_policy == "resident" && run_spec.prefill_tokens == 25 && run_spec.greedy_cap == 16,
            "Q5-1 requires the accepted Graph-first resident H24 P25/cap16 F2 baseline");
    Require(g_bq51_stop_policy == "NATURAL" || g_bq51_stop_policy == "CAP_ONLY",
            "Q5-1 stop policy must be NATURAL or CAP_ONLY");
  }
  if (g_bq57_replay_feedback) {
    Require(!g_bq57_replay_feedback->empty() && g_bq57_replay_feedback->size()<=16,
            "BQ57 replay requires 1..16 frozen control IDs");
    run_spec.greedy_cap=g_bq57_replay_feedback->size();run_spec.stopset.clear();
  }
  const bool autonomous = IsH24GreedyRoute(route);
  const std::size_t decode_limit = autonomous ? (run_spec.greedy_cap == 0 ? 0 : run_spec.greedy_cap - 1) : g_decode_steps;
  Require(ids.size() == g_prefill_tokens && (autonomous ? feedback.empty() : feedback.size() == g_decode_steps),
          "token identity/shape mismatch against active RunSpec");
  std::unique_ptr<state::RequestState> owned_request;
  if (request_override == nullptr) owned_request.reset(new state::RequestState(g_active_layers, 64));
  state::RequestState& request = request_override != nullptr ? *request_override : *owned_request;
  RouteMeasurement measured;
  if (autonomous) {
    if (g_bq51_mode_active) {
      measured.id_receiver = q512::PrepareIdReceiver(
          &measured.generated_token_ids, &measured.published_id_monotonic_ns,
          run_spec.greedy_cap);
      Require(measured.id_receiver.id_storage_ready &&
                  measured.id_receiver.timestamp_storage_ready &&
                  measured.id_receiver.paired_lengths && measured.id_receiver.no_growth,
              "Q5 bounded published-ID/timestamp receiver was not fully prepared before accept");
    } else {
      measured.generated_token_ids.reserve(run_spec.greedy_cap);
    }
    if (!g_timing_fastpath) {
      measured.language_token_ids.reserve(run_spec.greedy_cap);
      measured.language_output_records.reserve(run_spec.greedy_cap);
    }
  }
  std::vector<std::string> route_graphs = prefill_graphs;
  route_graphs.insert(route_graphs.end(), decode_graphs.begin(), decode_graphs.end());
  if (g_resource_policy == "phase-switch" && !route_graphs.empty()) {
    const std::string& first_phase_graph = !prefill_graphs.empty() ? prefill_graphs.front() : decode_graphs.front();
    measured.rearm_ms = ReplaceGraphSessions(std::vector<std::string>{first_phase_graph});
  } else if (!route_graphs.empty()) {
    Require(GraphSessionsMatch(route_graphs), "resident route Graph Engine set is incomplete");
  }
  const auto route_start = Clock::now();
  const bool record_all_id_times = g_bq51_mode_active;
  const bool q54_audit_request = g_bq51_mode_active &&
      (g_bq54_mode == "AUDIT" || g_bq54_mode == "HEAD_DETAIL");
  if (g_timing_fastpath || g_profile_lite || q54_audit_request)
    measured.t_accept_monotonic_ns = MonotonicNs(route_start);
  if ((g_timing_fastpath || g_profile_lite || q54_audit_request) && request_override != nullptr &&
      !g_bq54_preserve_request_state_on_call) request.Reset();
  std::ostringstream sample_root_stream;
  if (capture) sample_root_stream << output_root << "/request_" << std::setw(2) << std::setfill('0') << request_index;
  const std::string sample_root = capture ? sample_root_stream.str() : std::string();
  if (capture) MakeDir(sample_root);
  std::vector<float> hidden;
  std::int64_t next_token = -1;
  std::int64_t pending_generated_token = -1;
  std::string pending_language_record;
  bool head_selected_this_attempt = false;
  const auto prefill_start = route_start;
  const bool q58_prefill_fault_evidence = !bq58::hotpath_lean || g_bq54_mode == "CPU_FAULT" || g_bq54_mode == "LINEAR_FAULT" || (g_bq62_fault==7 && g_bq54_request_index==1);
  if (q58_prefill_fault_evidence && bq58::diagnostic_counters) ++bq58::diag_prefill_snapshot;
  const state::StateSnapshot prefill_before_attempt = q58_prefill_fault_evidence ? request.Snapshot() : state::StateSnapshot{};
  const std::vector<std::int64_t> prefill_generated_ids_before = measured.generated_token_ids;
  const std::vector<std::uint64_t> prefill_timestamps_before = measured.published_id_monotonic_ns;
  const std::vector<std::int64_t> prefill_language_ids_before = measured.language_token_ids;
  const std::vector<std::string> prefill_language_records_before = measured.language_output_records;
  const q512::IdReceiverState prefill_receiver_before = measured.id_receiver;
  const std::int64_t prefill_next_token_before = next_token;
  const std::int64_t prefill_pending_token_before = pending_generated_token;
  const std::string prefill_pending_record_before = pending_language_record;
  const bool prefill_head_selected_before = head_selected_this_attempt;
  auto ptx = request.BeginTransaction(0, g_prefill_tokens);
  hidden = LookupEmbedding(ids);
  q4::Bq58BlockOutputProof prefill_input_proof;
  try {
    for (std::size_t layer : g_active_layers) {
      if (PUsesMatmul(route, layer)) {
        BQ58_LAZY_REQUIRE(engines[layer] != nullptr, "Prefill MatMul engine missing for layer " + std::to_string(layer));
        q4::BlockResult block = engines[layer]->Run(hidden.data(), g_prefill_tokens, 0, ptx, false, &prefill_input_proof);
        Require(block.finite && block.output.size() == g_prefill_tokens * kHidden, "invalid MatMul Prefill output");
        hidden = std::move(block.output);
        prefill_input_proof = block.output_proof;
        if (g_collect_profile)
          measured.prefill_profile_records.push_back(
              "{\"layer\":" + std::to_string(layer) + ",\"backend\":\"MatMul\",\"weight_switch_ms\":" +
              std::to_string(engines[layer]->last_weight_switch_ms) + ",\"linear_observations\":" +
              engines[layer]->last_observations + ",\"cpu_component_timing\":" +
              engines[layer]->last_component_timing + "}");
        if (!g_timing_fastpath)
          measured.matmul_records.push_back("{\"phase\":\"P\",\"layer\":" + std::to_string(layer) +
                                            ",\"observations\":" + engines[layer]->last_observations + "}");
      } else {
        prefill_input_proof = q4::Bq58BlockOutputProof{};
        Require(PUsesGraph(route, layer), "unsupported Prefill backend route/layer");
        TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, static_cast<uint32_t>(g_prefill_tokens), 1024}, hidden)},
                         {"attention_mask", FloatTensor({1, 1, static_cast<uint32_t>(g_prefill_tokens), static_cast<uint32_t>(g_prefill_tokens)}, CausalMask(g_prefill_tokens))},
                         {"position_ids", PositionIds(0, g_prefill_tokens)}};
        const std::string graph_path = GraphPathForRoute(package_root, route, layer, "P", 0);
        GraphResult graph = RunGraph(graph_path, capture ? sample_root + "/P/L" + std::to_string(layer) : std::string(),
                                     inputs, BlockOutputShapes(layer, g_prefill_tokens));
        measured.graph_phase_switch_ms += graph.phase_switch_ms;
        if (graph.phase_switch_ms > 0.0) ++measured.graph_context_switch_count;
        hidden = graph.outputs.at(HiddenOutputName(layer)).f32;
        if (IsGdnLayer(layer)) StageGdn(&ptx, layer, graph.outputs.at("present_conv_state"), graph.outputs.at("present_recurrent_state"));
        else StageFaPrefill(&ptx, layer, graph.outputs.at("present_key_cache"), graph.outputs.at("present_value_cache"), g_prefill_tokens);
        if (capture) measured.graph_records.push_back(graph.audit_json);
        if (audit_prefill_graph_fault && PUsesGraph(route, layer) &&
            ((IsFaLayer(layer) && layer == (g_active_layers.size() > 4 ? g_active_layers.back() : 3)) ||
             route == "GDN0_C1_ROW_CAT"))
          throw std::runtime_error((route == "GDN0_C1_ROW_CAT" ?
              "BQ411_AUDIT_INJECTED_AFTER_GDN_GRAPH_OUTPUTS_OWNED_AND_STAGED_BEFORE_PREFILL_COMMIT layer=" :
              "BQ411_AUDIT_INJECTED_AFTER_FINAL_FA_GRAPH_OUTPUTS_OWNED_AND_STAGED_BEFORE_PREFILL_COMMIT layer=") +
              std::to_string(layer));
        if (g_collect_profile) measured.prefill_profile_records.push_back(
            "{\"layer\":" + std::to_string(layer) + ",\"backend\":\"Graph\",\"graph_timing\":" +
            GraphTimingJson(graph) + ",\"io\":" + (graph.input_profile_rows.empty() ? std::string("null") : "[") +
            (graph.input_profile_rows.empty() ? std::string() : [&]() {
              std::ostringstream profile;
              for (std::size_t i = 0; i < graph.input_profile_rows.size(); ++i)
                profile << (i ? "," : "") << graph.input_profile_rows[i];
              profile << ']';
              return profile.str();
            }()) + "}");
      }
      if (capture) WriteBytes(sample_root + "/P_layer_" + std::to_string(layer) + "_hidden.f32le.bin",
                              hidden.data(), hidden.size() * sizeof(float));
    }
  } catch (const std::exception& error) {
    const std::string message(error.what());
    bool q55_prefill_child_fault_fired = false;
    if (g_bq54_mode == "LINEAR_FAULT" || std::getenv("BQ510_FAULT_GROUP"))
      for (const auto& engine : engines)
        if (engine && engine->executor.child_failure_fired()) q55_prefill_child_fault_fired = true;
    q55_prefill_child_fault_fired = q55_prefill_child_fault_fired || bq58::guard_test_detected || bq58::conv_fault_detected || bq58::head_fault_detected;
    const bool cpu_prefill_fault = (g_bq54_mode == "CPU_FAULT" &&
        message == "BQ54_CPU_FAULT layer0_head7_first_row_after_write" &&
        g_bq54_fault_position == 0 && g_bq54_fault_injected) ||
        ((g_bq54_mode == "LINEAR_FAULT" || std::getenv("BQ510_FAULT_GROUP")) && q55_prefill_child_fault_fired &&
         message.find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos);
    if (cpu_prefill_fault) {
      ptx.Rollback();
      const state::StateSnapshot after_attempt = request.Snapshot();
      const bool rollback_exact = ExactSnapshot(prefill_before_attempt, after_attempt, true) &&
          request.position() == 0;
      const bool generated_unchanged = measured.generated_token_ids == prefill_generated_ids_before;
      const bool timestamps_unchanged = measured.published_id_monotonic_ns == prefill_timestamps_before;
      const bool language_ids_unchanged = measured.language_token_ids == prefill_language_ids_before;
      const bool language_records_unchanged = measured.language_output_records == prefill_language_records_before;
      const bool receiver_unchanged = prefill_receiver_before.cap == measured.id_receiver.cap &&
          prefill_receiver_before.id_capacity_before == measured.id_receiver.id_capacity_before &&
          prefill_receiver_before.timestamp_capacity_before == measured.id_receiver.timestamp_capacity_before &&
          prefill_receiver_before.id_base_before == measured.id_receiver.id_base_before &&
          prefill_receiver_before.timestamp_base_before == measured.id_receiver.timestamp_base_before &&
          prefill_receiver_before.id_capacity_after == measured.id_receiver.id_capacity_after &&
          prefill_receiver_before.timestamp_capacity_after == measured.id_receiver.timestamp_capacity_after &&
          prefill_receiver_before.id_base_after == measured.id_receiver.id_base_after &&
          prefill_receiver_before.timestamp_base_after == measured.id_receiver.timestamp_base_after &&
          prefill_receiver_before.published_count == measured.id_receiver.published_count &&
          prefill_receiver_before.id_storage_ready == measured.id_receiver.id_storage_ready &&
          prefill_receiver_before.timestamp_storage_ready == measured.id_receiver.timestamp_storage_ready &&
          prefill_receiver_before.paired_lengths == measured.id_receiver.paired_lengths &&
          prefill_receiver_before.no_growth == measured.id_receiver.no_growth;
      const bool decode_input_unchanged = next_token == prefill_next_token_before;
      const bool pending_unchanged = pending_generated_token == prefill_pending_token_before &&
          pending_language_record == prefill_pending_record_before &&
          head_selected_this_attempt == prefill_head_selected_before;
      const bq54::FaultPublicationEvidence publication_evidence{
          0u, prefill_generated_ids_before.size(), measured.generated_token_ids.size(),
          prefill_timestamps_before.size(), measured.published_id_monotonic_ns.size(),
          generated_unchanged, timestamps_unchanged, language_ids_unchanged,
          language_records_unchanged, receiver_unchanged, pending_unchanged};
      const bool token_unpublished = bq54::FaultAttemptRemainedUnpublished(publication_evidence);
      const bool worker_pool_quiescent = g_bq54_workers != nullptr && g_bq54_workers->quiescent();
      std::ostringstream evidence;
      evidence << std::boolalpha << "{\"position\":0,\"attempt_index\":0"
          << ",\"failure_point\":" << Quote(message)
          << ",\"rollback_snapshot_exact\":" << rollback_exact
          << ",\"state_before_sha256\":" << Quote(CanonicalCommittedStateDigest(prefill_before_attempt))
          << ",\"state_after_rollback_sha256\":" << Quote(CanonicalCommittedStateDigest(after_attempt))
          << ",\"decode_input_token_unchanged\":" << decode_input_unchanged
          << ",\"publication_stage_expected\":" << (prefill_generated_ids_before.empty() && prefill_timestamps_before.empty())
          << ",\"expected_published_count_before\":0"
          << ",\"published_ids_unchanged\":" << generated_unchanged
          << ",\"published_id_count_before\":" << prefill_generated_ids_before.size()
          << ",\"published_id_count_after\":" << measured.generated_token_ids.size()
          << ",\"published_id_timestamps_unchanged\":" << timestamps_unchanged
          << ",\"timestamp_count_before\":" << prefill_timestamps_before.size()
          << ",\"timestamp_count_after\":" << measured.published_id_monotonic_ns.size()
          << ",\"language_token_ids_unchanged\":" << language_ids_unchanged
          << ",\"language_token_id_count_before\":" << prefill_language_ids_before.size()
          << ",\"language_token_id_count_after\":" << measured.language_token_ids.size()
          << ",\"language_output_records_unchanged\":" << language_records_unchanged
          << ",\"language_output_record_count_before\":" << prefill_language_records_before.size()
          << ",\"language_output_record_count_after\":" << measured.language_output_records.size()
          << ",\"id_receiver_state_unchanged\":" << receiver_unchanged
          << ",\"worker_pool_quiescent_after_exception\":" << worker_pool_quiescent
          << ",\"pending_head_state_unchanged\":" << pending_unchanged
          << ",\"head_selected_before_failure\":false,\"pending_token_id\":null"
          << ",\"receiver_cap\":" << prefill_receiver_before.cap
          << ",\"receiver_id_capacity_before\":" << prefill_receiver_before.id_capacity_before
          << ",\"receiver_timestamp_capacity_before\":" << prefill_receiver_before.timestamp_capacity_before
          << ",\"receiver_id_base_before\":" << prefill_receiver_before.id_base_before
          << ",\"receiver_timestamp_base_before\":" << prefill_receiver_before.timestamp_base_before
          << ",\"timing_fastpath\":" << g_timing_fastpath << '}';
      g_bq54_cpu_fault_attempt_rows.push_back(evidence.str());
      g_bq54_cpu_fault_attempts_pass = g_bq54_cpu_fault_attempts_pass && rollback_exact &&
          token_unpublished && decode_input_unchanged && worker_pool_quiescent;
      Require(!g_bq54_cpu_fault_progress_path.empty(),
              "BQ54 CPU_FAULT progress path was not initialized before Prefill request execution");
      AppendOwnedText(g_bq54_cpu_fault_progress_path, evidence.str() + "\n");
    }
    throw;
  }
  bool greedy_stopped = false;
  struct PendingHeadFixture {
    bool enabled = false;
    std::string phase;
    std::size_t position = 0;
    int attempt = 0;
    std::int64_t top1_id = -1;
    float top1 = 0.0f;
    float top2 = 0.0f;
    std::vector<float> hidden_pre_norm;
    std::vector<float> normalized_hidden;
    std::vector<float> c0_logits;
  } pending_head_fixture;
  std::vector<float> pending_quality_logits;
  auto evaluate_head = [&](const float* head_hidden, const std::string& phase,
                           std::size_t position, int attempt, language_output::HeadBackend* selected_backend) {
    bq57profile::Scope head_profile("head_total",-1,static_cast<int>(position));
    Require(run_spec.run_language_head, "language head requested on a route without language output");
    Require(g_final_norm_weight.size() == kHidden, "final norm weight is missing or has a wrong width");
    struct HeadDetailQueryScope {
      bool previous;
      explicit HeadDetailQueryScope(bool enabled) : previous(g_bq54_head_detail_query_enabled) {
        g_bq54_head_detail_query_enabled = enabled;
      }
      ~HeadDetailQueryScope() { g_bq54_head_detail_query_enabled = previous; }
    } head_detail_scope(g_bq54_head_detail_final_target_request && phase == "D" && position == 39);
    struct HeadFixtureKeyScope {
      std::string previous;
      ~HeadFixtureKeyScope() { g_bq55_head_fixture_key = std::move(previous); }
    } head_fixture_key_scope{g_bq55_head_fixture_key};
    g_bq55_head_fixture_key.clear();
    const bool selected_capture_request = g_bq54_request_phase == "FIRST" ||
        (g_bq54_request_phase == "WARMUP" && g_bq54_request_prompt_case == "B") ||
        g_bq54_request_phase == "CAPTURE";
    const bool selected_capture_position = (phase == "P" && position == 24) ||
        (phase == "D" && position >= 25 && position <= 39);
    if (g_bq55_capture_head_fixtures && selected_capture_request && selected_capture_position) {
      const std::string prompt = g_bq54_request_prompt_case == "B" ? "Q48" : "H04";
      g_bq55_head_fixture_key = prompt + "_" + phase + std::to_string(position);
    }
    if (g_bq58_head_pack_audit) g_bq58_head_audit_position=static_cast<int>(position);
    if (g_bq58_head_sharded)
      static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend)->SetCallPosition(
          phase=="P" ? 0 : static_cast<int>(position));
    language_output::LanguageOutput value = language_output::EvaluateLanguageOutput(
        head_hidden, g_final_norm_weight.data(), g_embedding_table.data(), 248320, kHidden,
        1.0e-6f, !g_timing_fastpath, selected_backend,
        g_bq51_check_policy != "C0_REFERENCE",
        g_bq51_check_policy != "C0_REFERENCE" && g_bq413_head_backend == "GRAPH");
    if (g_bq54_identity_capture) {
      measured.bq54_head_identity_rows.push_back(
          "{\"kind\":\"HEAD_CALL\",\"phase\":" + Quote(phase) +
          ",\"position\":" + std::to_string(position) +
          ",\"token_id\":" + std::to_string(value.token_id) +
          ",\"normalized_hidden_shape\":[1,1024],\"normalized_hidden_sha256\":" +
          Quote(HashBufferSha256(value.normalized_hidden.data(),
                                 value.normalized_hidden.size() * sizeof(float))) +
          ",\"logits_shape\":[1,248320],\"logits_sha256\":" +
          Quote(HashBufferSha256(value.logits.data(), value.logits.size() * sizeof(float))) +
          ",\"logits_bytes\":" + std::to_string(value.logits.size() * sizeof(float)) + "}");
    }
    if (g_bq57_quality_logits) {
      Require(value.logits.size()==248320,"BQ57 quality requires full vocabulary logits");
      pending_quality_logits = value.logits;  // publish only after state commit
    }
    Q5AuditLogitEvidence(value.logits, phase, position);
    if (!g_timing_fastpath) {
      std::ostringstream row;
      row << std::setprecision(12) << "{\"phase\":" << Quote(phase) << ",\"position\":" << position
          << ",\"token_id\":" << value.token_id << ",\"top_logit\":" << value.top_logit
          << ",\"runner_up_logit\":" << value.runner_up_logit << ",\"margin\":"
          << (value.top_logit - value.runner_up_logit) << ",\"norm_ms\":" << value.norm_ms
          << ",\"head_backend\":" << Quote(g_active_language_head_backend == nullptr
                                                       ? "CPU" : g_active_language_head_backend->Name())
          << ",\"head_ms\":" << value.head_ms << ",\"argmax_ms\":" << value.argmax_ms << '}';
      if (g_bq51_audit_mode) {
        const std::string digest = FloatVectorFnv1a64(value.logits);
        const std::size_t close = row.str().size();
        std::string serialized = row.str();
        serialized.insert(close - 1, ",\"logits_fnv1a64\":" + Quote(digest));
        pending_language_record = std::move(serialized);
      } else {
        pending_language_record = row.str();
      }
    }
    pending_generated_token = value.token_id;
    if (phase == "D" && autonomous) head_selected_this_attempt = true;
    const bool fixture_position = (phase == "P" && position == g_prefill_tokens - 1) ||
        (phase == "D" && (position == 25 || position == 32 || position == 39));
    if (g_bq413_capture_head_fixtures && fixture_position) {
      pending_head_fixture.enabled = true;
      pending_head_fixture.phase = phase;
      pending_head_fixture.position = position;
      pending_head_fixture.attempt = attempt;
      pending_head_fixture.top1_id = value.token_id;
      pending_head_fixture.top1 = value.top_logit;
      pending_head_fixture.top2 = value.runner_up_logit;
      pending_head_fixture.hidden_pre_norm.assign(head_hidden, head_hidden + kHidden);
      pending_head_fixture.normalized_hidden = value.normalized_hidden;
      pending_head_fixture.c0_logits = value.logits;
    }
    const bool capture_language_tensors = capture &&
        (!autonomous || phase == "P" || measured.generated_token_ids.size() == 1 ||
         run_spec.stopset.count(value.token_id) != 0 ||
         measured.generated_token_ids.size() + 1 == run_spec.greedy_cap);
    if (capture_language_tensors) {
      const std::string base = sample_root + "/language_" + phase + "_" + std::to_string(position) +
                               "_attempt_" + std::to_string(attempt);
      WriteBytes(base + "_normalized_hidden.f32le.bin", value.normalized_hidden.data(),
                 value.normalized_hidden.size() * sizeof(float));
      WriteBytes(base + "_logits.f32le.bin", value.logits.data(), value.logits.size() * sizeof(float));
    }
  };
  auto publish_pending_head_output = [&]() {
    if (g_bq57_quality_logits) {
      Require(pending_quality_logits.size()==248320,"BQ622 pending quality logits missing");
      g_bq57_quality_logits->write(reinterpret_cast<const char*>(pending_quality_logits.data()),
                                   static_cast<std::streamsize>(pending_quality_logits.size()*sizeof(float)));
      Require(static_cast<bool>(*g_bq57_quality_logits),"BQ57 quality logits write failed");
      pending_quality_logits.clear();
    }
    if (pending_head_fixture.enabled) {
      std::vector<std::int64_t> history(ids.begin(), ids.end());
      history.insert(history.end(), measured.generated_token_ids.begin(), measured.generated_token_ids.end());
      std::ostringstream base_stream;
      base_stream << output_root << "/head_fixtures/" << pending_head_fixture.phase
                  << "_position_" << pending_head_fixture.position
                  << "_attempt_" << pending_head_fixture.attempt;
      const std::string base = base_stream.str();
      const std::string pre_norm_path = base + "_hidden_pre_final_norm.f32le.bin";
      const std::string normalized_path = base + "_normalized_hidden_fp32.f32le.bin";
      const std::string logits_path = base + "_c0_logits_fp32.f32le.bin";
      WriteOwnedBytes(pre_norm_path, pending_head_fixture.hidden_pre_norm.data(),
                      pending_head_fixture.hidden_pre_norm.size() * sizeof(float));
      WriteOwnedBytes(normalized_path, pending_head_fixture.normalized_hidden.data(),
                      pending_head_fixture.normalized_hidden.size() * sizeof(float));
      WriteOwnedBytes(logits_path, pending_head_fixture.c0_logits.data(),
                      pending_head_fixture.c0_logits.size() * sizeof(float));
      std::ostringstream record;
      record << std::setprecision(9) << "{\"phase\":" << Quote(pending_head_fixture.phase)
             << ",\"position\":" << pending_head_fixture.position
             << ",\"attempt\":" << pending_head_fixture.attempt
             << ",\"input_history_ids\":[";
      for (std::size_t i = 0; i < history.size(); ++i) record << (i ? "," : "") << history[i];
      record << "],\"input_history_count\":" << history.size()
             << ",\"input_token_id\":" << (history.empty() ? -1 : history.back())
             << ",\"hidden_shape\":[1,1024],\"normalized_shape\":[1,1024]"
             << ",\"logits_shape\":[1,248320],\"dtype\":\"float32_le\""
             << ",\"c0_top1_id\":" << pending_head_fixture.top1_id
             << ",\"c0_top1\":" << pending_head_fixture.top1
             << ",\"c0_top2\":" << pending_head_fixture.top2
             << ",\"c0_margin\":" << (pending_head_fixture.top1 - pending_head_fixture.top2)
             << ",\"files\":{\"hidden_pre_final_norm\":{\"path\":" << Quote(pre_norm_path)
             << ",\"bytes\":" << pending_head_fixture.hidden_pre_norm.size() * sizeof(float)
             << ",\"sha256\":" << Quote(adapter::sha256_file(pre_norm_path))
             << "},\"normalized_hidden\":{\"path\":" << Quote(normalized_path)
             << ",\"bytes\":" << pending_head_fixture.normalized_hidden.size() * sizeof(float)
             << ",\"sha256\":" << Quote(adapter::sha256_file(normalized_path))
             << "},\"c0_logits\":{\"path\":" << Quote(logits_path)
             << ",\"bytes\":" << pending_head_fixture.c0_logits.size() * sizeof(float)
             << ",\"sha256\":" << Quote(adapter::sha256_file(logits_path)) << "}}}";
      measured.head_fixture_records.push_back(record.str());
      pending_head_fixture = PendingHeadFixture{};
    }
    if (!g_timing_fastpath) {
      measured.language_output_records.push_back(pending_language_record);
      measured.language_token_ids.push_back(pending_generated_token);
    }
    if (autonomous) {
      const bool first_publication = measured.generated_token_ids.empty();
      Clock::time_point publication_time{};
      std::uint64_t publication_ns = 0;
      if (record_all_id_times) {
        std::size_t timestamp_slot = 0;
        Require(q512::AppendPublishedIdSlot(&measured.generated_token_ids,
                    &measured.published_id_monotonic_ns, run_spec.greedy_cap,
                    pending_generated_token, &timestamp_slot),
                "Q5 published-ID receiver rejected an ID outside the prepared cap");
        publication_time = Clock::now();
        publication_ns = MonotonicNs(publication_time);
        Require(q512::SetPublishedIdTimestamp(&measured.published_id_monotonic_ns,
                    timestamp_slot, publication_ns),
                "Q5 published-ID receiver could not complete its prepared timestamp slot");
      } else {
        measured.generated_token_ids.push_back(pending_generated_token);
      }
      next_token = pending_generated_token;
      greedy_stopped = language_output::ShouldStopGreedyAfterSelection(
          next_token, measured.generated_token_ids.size(), run_spec.greedy_cap, run_spec.stopset);
      if (greedy_stopped) measured.generation_stop_reason = run_spec.stopset.count(next_token) ?
          "stopset_token_" + std::to_string(next_token) : "max_new_tokens";
      if (g_bq57_replay_feedback && !greedy_stopped)
        next_token=(*g_bq57_replay_feedback)[measured.generated_token_ids.size()-1];
      if (record_all_id_times && (first_publication || greedy_stopped)) {
        if (first_publication) {
          measured.t_first_publish_monotonic_ns = publication_ns;
          measured.first_publish_time = publication_time;
        }
        if (greedy_stopped) {
          measured.t_last_publish_monotonic_ns = publication_ns;
          measured.last_publish_time = publication_time;
        }
      } else if (g_timing_fastpath && (first_publication || greedy_stopped)) {
        const Clock::time_point published = Clock::now();
        if (first_publication) {
          measured.first_publish_time = published;
          measured.t_first_publish_monotonic_ns = MonotonicNs(published);
        }
        if (greedy_stopped) {
          measured.last_publish_time = published;
          measured.t_last_publish_monotonic_ns = MonotonicNs(published);
        }
      }
    }
  };
  if (bq63::overlap_prefill && run_spec.run_language_head) {
    if (!g_bq58_head_sharded || g_bq58_head_policy != "VOCAB3_PAR" || !g_active_language_head_backend)
      throw std::logic_error("BQ63 Prefill overlap requires VOCAB3_PAR");
    const std::size_t head_identity_before=measured.bq54_head_identity_rows.size();
    try {
      ptx.SealForValidation();
      bq622::ReceiptSlot receipt(ptx);
      auto& real_head=*static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend);
      bq622::OverlapAdapter adapter(real_head,receipt);
      evaluate_head(hidden.data() + (g_prefill_tokens - 1) * kHidden, "P", g_prefill_tokens - 1, 0, &adapter);
      { bq57profile::Scope scope("prefill_commit",-1,24); receipt.Commit(); }
    } catch (...) {
      // ComputeWithValidation drains all head and validation lanes before throwing.
      // Pending data are private until publish; restore their pre-attempt values.
      pending_generated_token=prefill_pending_token_before;
      pending_language_record=prefill_pending_record_before;
      head_selected_this_attempt=prefill_head_selected_before;
      next_token=prefill_next_token_before;
      pending_quality_logits.clear();
      pending_head_fixture=PendingHeadFixture{};
      measured.bq54_head_identity_rows.resize(head_identity_before);
      ptx.Rollback();
      throw;
    }
  } else {
    if (run_spec.run_language_head) {
      try { evaluate_head(hidden.data() + (g_prefill_tokens - 1) * kHidden, "P", g_prefill_tokens - 1, 0, g_active_language_head_backend); }
      catch (...) {
        if ((g_bq54_mode=="LINEAR_FAULT" || (g_bq62_fault==7 && g_bq54_request_index==1)) && bq58::head_fault_detected && g_bq54_fault_position==0) {
          ptx.Rollback();
          const state::StateSnapshot after=request.Snapshot();
          const bool rollback=ExactSnapshot(prefill_before_attempt,after,true) && request.position()==0;
          const bool unpublished=measured.generated_token_ids==prefill_generated_ids_before &&
            measured.published_id_monotonic_ns==prefill_timestamps_before && measured.language_token_ids==prefill_language_ids_before &&
            measured.language_output_records==prefill_language_records_before;
          const bool drained=g_bq54_workers && g_bq54_workers->quiescent();
          const auto& receiver=measured.id_receiver;
          const bool receiver_unchanged=receiver.cap==prefill_receiver_before.cap &&
            receiver.id_base_before==prefill_receiver_before.id_base_before && receiver.timestamp_base_before==prefill_receiver_before.timestamp_base_before &&
            receiver.id_capacity_before==prefill_receiver_before.id_capacity_before && receiver.timestamp_capacity_before==prefill_receiver_before.timestamp_capacity_before &&
            receiver.published_count==prefill_receiver_before.published_count;
          const bool pending_unchanged=next_token==prefill_next_token_before && pending_generated_token==prefill_pending_token_before &&
            pending_language_record==prefill_pending_record_before && head_selected_this_attempt==prefill_head_selected_before;
          g_bq54_cpu_fault_attempts_pass=g_bq54_cpu_fault_attempts_pass && rollback && unpublished && drained && receiver_unchanged && pending_unchanged;
          const std::string row="{\"failure_point\":\"BQ58_HEAD_FAULT_DRAINED\",\"position\":0,\"rollback_snapshot_exact\":"+
            std::string(rollback?"true":"false")+",\"published_ids_unchanged\":"+(unpublished?"true":"false")+
            ",\"receiver_state_unchanged\":"+(receiver_unchanged?"true":"false")+
            ",\"pending_head_and_next_token_unchanged\":"+(pending_unchanged?"true":"false")+
            ",\"worker_pool_quiescent_after_exception\":"+(drained?"true":"false")+"}";
          g_bq54_cpu_fault_attempt_rows.push_back(row);AppendOwnedText(g_bq54_cpu_fault_progress_path,row+"\n");
        }
        throw;
      }
    }
    { bq57profile::Scope scope("prefill_commit",-1,24); ptx.Commit(); }
  }
  { bq57profile::Scope scope("prefill_publish",-1,24); if (run_spec.run_language_head) publish_pending_head_output(); }
  if (g_bq54_identity_capture)
    measured.bq54_committed_identity_rows.push_back(
        BQ54CommittedIdentityJson("P", g_prefill_tokens - 1, hidden, request.Snapshot()));
  if (g_bq57_repeat_states) BQ57RepeatSnapshot(hidden,request.Snapshot());
  const auto prefill_end = Clock::now();
  measured.prefill_ms = std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();
  if (!prefill_graphs.empty() && g_resource_policy == "phase-switch") {
    const auto switch_start = Clock::now();
    if (!g_timing_fastpath) measured.graph_phase_switches.push_back(CloseGraphSessions(true));
    else (void)CloseGraphSessions(true);
    g_persist_graph_sessions = true;
    if (!decode_graphs.empty()) *graph_init_ms_total += InitializeGraphSession(decode_graphs.front());
    measured.prefill_to_decode_rearm_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - switch_start).count();
  }
  if (capture) {
    WriteBytes(sample_root + "/P_final_hidden.f32le.bin", hidden.data(), hidden.size() * sizeof(float));
    SaveState(sample_root, request.Snapshot(), g_prefill_tokens);
  }
  if (!g_timing_fastpath) {
    measured.prefill_hidden = hidden;
    measured.prefill_state = request.Snapshot();
  }
  const auto first_decode_prepare = Clock::now();
  const auto decode_parent_start = first_decode_prepare;
  measured.prefill_to_decode_ms = std::chrono::duration<double, std::milli>(first_decode_prepare - prefill_end).count();
  Clock::time_point request_end = first_decode_prepare;
  bool audit_fault_pending = audit_fault_layer >= 0;
  bool phase_switch_fault_pending = inject_phase_switch_fault;
  bool precommit_fault_pending = audit_precommit_position >= 0;
  for (std::size_t step = 0; step < decode_limit && !(autonomous && greedy_stopped); ++step) {
    const std::size_t position = g_prefill_tokens + step;
    const Clock::time_point decode_start = g_timing_fastpath ? Clock::time_point{} : Clock::now();
    bool step_committed = false;
    int attempt_index = 0;
    while (!step_committed) {
      state::StateSnapshot before_attempt;
      const std::size_t published_count_before = autonomous
          ? measured.generated_token_ids.size() : measured.language_token_ids.size();
      const bool bq62_target = g_bq62_fault && g_bq62_fault!=7 && g_bq54_request_index==1 && !g_bq62_fault_fired;
      const int bq62_pos = (g_bq62_fault==2 || g_bq62_fault==4) ? 39 : 25;
      const bool q58_fault_evidence = bq62_target || !bq58::hotpath_lean || audit_fault_layer >= 0 || inject_phase_switch_fault ||
          audit_precommit_position >= 0 || g_bq54_mode == "CPU_FAULT" || g_bq54_mode == "LINEAR_FAULT";
      if (q58_fault_evidence && bq58::diagnostic_counters) ++bq58::diag_decode_history;
      const std::vector<std::int64_t> generated_ids_before_attempt = q58_fault_evidence ? measured.generated_token_ids : std::vector<std::int64_t>{};
      const std::vector<std::uint64_t> id_timestamps_before_attempt = q58_fault_evidence ? measured.published_id_monotonic_ns : std::vector<std::uint64_t>{};
      const std::vector<std::int64_t> language_ids_before_attempt = q58_fault_evidence ? measured.language_token_ids : std::vector<std::int64_t>{};
      const std::vector<std::string> language_records_before_attempt = q58_fault_evidence ? measured.language_output_records : std::vector<std::string>{};
      const q512::IdReceiverState receiver_before_attempt = measured.id_receiver;
      const int64_t decode_input_token_before_attempt = next_token;
      const int64_t pending_generated_token_before_attempt = pending_generated_token;
      const std::string pending_language_record_before_attempt = pending_language_record;
      head_selected_this_attempt = false;
      const bool head_selected_before_attempt = head_selected_this_attempt;
      if (bq62_target || audit_fault_layer >= 0 || inject_phase_switch_fault || audit_precommit_position >= 0 ||
          (retry_after_injected_fault &&
           (g_bq54_mode == "CPU_FAULT" || g_bq54_mode == "LINEAR_FAULT")))
        before_attempt = request.Snapshot();
      try {
        auto execute_attempt = [&]() {
          const auto tx_begin_started = g_collect_profile ? Clock::now() : Clock::time_point{};
          auto dtx = request.BeginTransaction(position, 1);
          if (bq62_target && g_bq62_fault==8 && position==static_cast<std::size_t>(bq62_pos)) {
            bq622::fault_s_fired.store(false,std::memory_order_relaxed);
            bq622::fault_s_armed.store(true,std::memory_order_relaxed);
          }
          const double transaction_shadow_copy_ms = g_collect_profile ?
              std::chrono::duration<double, std::milli>(Clock::now() - tx_begin_started).count() : 0.0;
          const std::string state_inventory = g_collect_profile ? StateInventoryJson(dtx) : std::string();
          double state_pack_ms = 0.0;
          double state_stage_ms = 0.0;
          std::vector<std::string> profile_layers;
          const std::string attempt_root = sample_root +
              (attempt_index == 0 ? std::string() : "/retry_" + std::to_string(attempt_index));
          auto maybe_inject_after_layer = [&](std::size_t layer) {
            if (position == static_cast<std::size_t>(audit_fault_position) && audit_fault_pending && audit_fault_layer == static_cast<int>(layer))
              throw std::runtime_error("BQ42_AUDIT_INJECTED_AFTER_LAYER_STAGE layer=" + std::to_string(layer));
          };
          if (IsH4DecodeRoute(route)) {
            const auto pack_started = g_collect_profile ? Clock::now() : Clock::time_point{};
            TensorMap inputs{{"input_ids", IntTensor({1, 1}, {autonomous ? next_token : feedback[step]})},
                             {"attention_mask", StepMask(position)}, {"position_ids", PositionIds(position, 1)}};
            AddAStates(&inputs, dtx, position);
            if (g_collect_profile)
              state_pack_ms += std::chrono::duration<double, std::milli>(Clock::now() - pack_started).count();
            const std::string graph_path = GraphPathForRoute(package_root, route, 0, "H4D", position);
            GraphResult graph = RunGraph(graph_path, capture ? attempt_root + "/D" + std::to_string(position) : std::string(),
                                         inputs, H4DecodeOutputShapes(position + 1));
            measured.graph_phase_switch_ms += graph.phase_switch_ms;
            if (graph.phase_switch_ms > 0.0) ++measured.graph_context_switch_count;
            if (repeat_ready_h4_d25 && position == 25 && attempt_index == 0) {
              const auto repeat_started = Clock::now();
              GraphResult repeat = RunGraph(graph_path,
                  capture ? attempt_root + "/D25_ready_fixed_input_repeat" : std::string(),
                  inputs, H4DecodeOutputShapes(position + 1));
              measured.h4_ready_d25_repeat_wall_ms =
                  std::chrono::duration<double, std::milli>(Clock::now() - repeat_started).count();
              measured.h4_ready_d25_repeat_attempted = true;
              measured.h4_ready_d25_repeat_outputs_bitwise_equal = ExactOutputs(graph.outputs, repeat.outputs);
              measured.h4_ready_d25_repeat_had_no_init_switch = repeat.phase_switch_ms == 0.0;
              if (capture) measured.graph_records.push_back(repeat.audit_json);
            }
            hidden = graph.outputs.at("hidden_after_h4").f32;
            const auto stage_started = g_collect_profile ? Clock::now() : Clock::time_point{};
            for (std::size_t layer : g_active_layers) {
              const std::string suffix = HiddenOutputName(layer).substr(std::string("hidden_after_layer_").size());
              const std::string prefix = "layer_" + suffix;
              if (IsGdnLayer(layer))
                StageGdn(&dtx, layer, graph.outputs.at(prefix + "_conv_state"), graph.outputs.at(prefix + "_recurrent_state"));
              else
                StageFaDecode(&dtx, layer, position, graph.outputs.at(prefix + "_key_cache"), graph.outputs.at(prefix + "_value_cache"));
            }
            if (g_collect_profile)
              state_stage_ms += std::chrono::duration<double, std::milli>(Clock::now() - stage_started).count();
            if (capture) measured.graph_records.push_back(graph.audit_json);
            if (g_collect_profile) profile_layers.push_back(
                "{\"scope\":\"full_H4_graph\",\"layer_internal_split\":\"UNKNOWN\",\"graph_timing\":" +
                GraphTimingJson(graph) + "}");
            if (phase_switch_fault_pending && position == 26) {
              Require(g_resource_policy == "phase-switch" && graph.phase_switch_ms > 0.0,
                      "D26 phase-switch audit did not observe an actual graph destroy/init switch");
              measured.phase_switch_fault_graph_switch_ms = graph.phase_switch_ms;
              throw std::runtime_error("BQ44_PHASE_SWITCH_AUDIT_INJECTED_AFTER_D26_GRAPH_INIT_AND_OUTPUTS_BEFORE_COMMIT");
            }
            if (position == static_cast<std::size_t>(audit_fault_position) && audit_fault_pending && audit_fault_layer == 4)
              throw std::runtime_error("BQ42_AUDIT_INJECTED_AFTER_H4_OUTPUTS_STAGED");
          } else {
            hidden = LookupEmbedding({autonomous ? next_token : feedback[step]});
            q4::Bq58BlockOutputProof decode_input_proof;
            for (std::size_t layer : g_active_layers) {
              if (DUsesMatmul(route)) {
                BQ58_LAZY_REQUIRE(engines[layer] != nullptr, "Decode MatMul engine missing for layer " + std::to_string(layer));
                const auto block_started = g_collect_profile ? Clock::now() : Clock::time_point{};
                q4::BlockResult block = engines[layer]->Run(hidden.data(), 1, position, dtx, false, &decode_input_proof);
                const double block_ms = g_collect_profile ?
                    std::chrono::duration<double, std::milli>(Clock::now() - block_started).count() : 0.0;
                Require(block.finite && block.output.size() == kHidden, "invalid MatMul Decode output");
                hidden = std::move(block.output);
                decode_input_proof = block.output_proof;
                if (g_collect_profile) profile_layers.push_back(
                    "{\"layer\":" + std::to_string(layer) + ",\"scope\":\"C++ block plus RKNN MatMul API\",\"block_wall_ms\":" +
                    std::to_string(block_ms) + ",\"weight_switch_ms\":" +
                    std::to_string(engines[layer]->last_weight_switch_ms) + ",\"linears\":" + engines[layer]->last_observations +
                    ",\"cpu_component_timing\":" + engines[layer]->last_component_timing +
                    ",\"S_conv_KV_internal_split\":\"UNKNOWN within GDN/FA CPU math\"}");
                if (!g_timing_fastpath)
                  measured.matmul_records.push_back("{\"phase\":\"D\",\"position\":" + std::to_string(position) +
                                                    ",\"layer\":" + std::to_string(layer) +
                                                    ",\"observations\":" + engines[layer]->last_observations + "}");
              } else {
                decode_input_proof = q4::Bq58BlockOutputProof{};
                Require(IsBlockDecodeRoute(route), "unsupported Decode backend route");
                const auto pack_started = g_collect_profile ? Clock::now() : Clock::time_point{};
                TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 1, 1024}, hidden)},
                                 {"attention_mask", StepMask(position)}, {"position_ids", PositionIds(position, 1)}};
                AddBlockStates(&inputs, dtx, layer, position);
                if (g_collect_profile)
                  state_pack_ms += std::chrono::duration<double, std::milli>(Clock::now() - pack_started).count();
                const std::string graph_path = GraphPathForRoute(package_root, route, layer, "D", position);
                GraphResult graph = RunGraph(graph_path, capture ? attempt_root + "/D" + std::to_string(position) + "/L" + std::to_string(layer) : std::string(),
                                             inputs, BlockOutputShapes(layer, position + 1, true));
                measured.graph_phase_switch_ms += graph.phase_switch_ms;
                if (graph.phase_switch_ms > 0.0) ++measured.graph_context_switch_count;
                hidden = graph.outputs.at(HiddenOutputName(layer)).f32;
                const auto stage_started = g_collect_profile ? Clock::now() : Clock::time_point{};
                if (IsGdnLayer(layer)) StageGdn(&dtx, layer, graph.outputs.at("present_conv_state"), graph.outputs.at("present_recurrent_state"));
                else StageFaDecode(&dtx, layer, position, graph.outputs.at("present_key_cache"), graph.outputs.at("present_value_cache"));
                if (g_collect_profile)
                  state_stage_ms += std::chrono::duration<double, std::milli>(Clock::now() - stage_started).count();
                if (capture) measured.graph_records.push_back(graph.audit_json);
                if (g_collect_profile) profile_layers.push_back(
                    "{\"layer\":" + std::to_string(layer) + ",\"graph_timing\":" +
                    GraphTimingJson(graph) + "}");
              }
              maybe_inject_after_layer(layer);
            }
          }
          const bool inject_here=bq62_target && position==static_cast<std::size_t>(bq62_pos);
          if (inject_here && (g_bq62_fault==1 || g_bq62_fault==4 || g_bq62_fault==5)) {
            dtx.Layer(22).recurrent_matrix.back()=std::numeric_limits<float>::quiet_NaN();g_bq62_fault_fired=true;
          } else if (inject_here && g_bq62_fault==2) {
            float& key=dtx.Layer(23).keys[0];std::uint32_t bits;std::memcpy(&bits,&key,sizeof(bits));bits^=1u;std::memcpy(&key,&bits,sizeof(bits));g_bq62_fault_fired=true;
          }
          if (inject_here && (g_bq62_fault==3 || g_bq62_fault==5)) {
            static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend)->ArmFault(1,1,static_cast<int>(position));g_bq62_fault_fired=true;
          }
          Clock::time_point commit_started{};
          if (bq622::overlap_decode && run_spec.run_language_head) {
            if (!g_bq58_head_sharded || g_bq58_head_policy != "VOCAB3_PAR" || !g_active_language_head_backend)
              throw std::logic_error("BQ622 overlap requires VOCAB3_PAR");
            dtx.SealForValidation();
            bq622::ReceiptSlot receipt(dtx);
            auto& real_head=*static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend);
            if (inject_here && g_bq62_fault==4) {
              bq622::AuditOverlapAdapter adapter(real_head,receipt);
              evaluate_head(hidden.data(), "D", position, attempt_index, &adapter);
            } else {
              bq622::OverlapAdapter adapter(real_head,receipt);
              evaluate_head(hidden.data(), "D", position, attempt_index, &adapter);
            }
            if (inject_here && g_bq62_fault==6) { g_bq62_fault_fired=true; throw std::runtime_error("BQ62_F6_AFTER_JOIN_BEFORE_COMMIT"); }
            if (precommit_fault_pending && static_cast<int>(position) == audit_precommit_position)
              throw std::runtime_error("BQ411_AUDIT_INJECTED_AFTER_ALL_ACTIVE_BLOCK_OUTPUTS_STAGED_BEFORE_COMMIT position=" + std::to_string(position));
            commit_started = g_collect_profile ? Clock::now() : Clock::time_point{};
            { bq57profile::Scope scope("decode_commit",-1,static_cast<int>(position)); receipt.Commit(); }
          } else {
            if (run_spec.run_language_head) evaluate_head(hidden.data(), "D", position, attempt_index, g_active_language_head_backend);
            if (precommit_fault_pending && static_cast<int>(position) == audit_precommit_position)
              throw std::runtime_error("BQ411_AUDIT_INJECTED_AFTER_ALL_ACTIVE_BLOCK_OUTPUTS_STAGED_BEFORE_COMMIT position=" + std::to_string(position));
            commit_started = g_collect_profile ? Clock::now() : Clock::time_point{};
            { bq57profile::Scope scope("decode_commit",-1,static_cast<int>(position)); dtx.Commit(); }
          }
          if (g_bq54_identity_capture)
            measured.bq54_committed_identity_rows.push_back(
                BQ54CommittedIdentityJson("D", position, hidden, request.Snapshot()));
          if (g_bq57_repeat_states) BQ57RepeatSnapshot(hidden,request.Snapshot());
          const double commit_ms = g_collect_profile ?
              std::chrono::duration<double, std::milli>(Clock::now() - commit_started).count() : 0.0;
          if (g_collect_profile) {
            std::ostringstream profile;
            profile << std::setprecision(12) << "{\"position\":" << position
                    << ",\"state_transaction_shadow_copy_ms\":" << transaction_shadow_copy_ms
                    << ",\"state_pack_ms\":" << state_pack_ms
                    << ",\"state_stage_ms\":";
            if (DUsesMatmul(route)) profile << "null,\"state_stage_scope\":\"inside C++ block wall; not isolated\"";
            else profile << state_stage_ms << ",\"state_stage_scope\":\"explicit Graph output to transaction copies\"";
            profile
                    << ",\"commit_ms\":" << commit_ms
                    << ",\"state_inventory\":" << state_inventory << ",\"layers\":[";
            for (std::size_t i = 0; i < profile_layers.size(); ++i)
              profile << (i ? "," : "") << profile_layers[i];
            profile << "]}";
            measured.profile_records.push_back(profile.str());
          }
        };
        execute_attempt();
        step_committed = true;
        { bq57profile::Scope scope("decode_publish",-1,static_cast<int>(position)); if (run_spec.run_language_head) publish_pending_head_output(); }
      } catch (const std::exception& error) {
        const std::string message(error.what());
        const bool ordinary_fault = (message.find("BQ42_AUDIT_INJECTED_AFTER_LAYER_STAGE") != std::string::npos ||
                                     message.find("BQ42_AUDIT_INJECTED_AFTER_H4_OUTPUTS_STAGED") != std::string::npos) &&
                                    audit_fault_pending && position == static_cast<std::size_t>(audit_fault_position);
        const bool phase_switch_fault = message.find(
            "BQ44_PHASE_SWITCH_AUDIT_INJECTED_AFTER_D26_GRAPH_INIT_AND_OUTPUTS_BEFORE_COMMIT") != std::string::npos &&
            inject_phase_switch_fault && position == 26 && step == 1;
      const bool precommit_fault = message.find(
          "BQ411_AUDIT_INJECTED_AFTER_ALL_ACTIVE_BLOCK_OUTPUTS_STAGED_BEFORE_COMMIT") != std::string::npos &&
            precommit_fault_pending && static_cast<int>(position) == audit_precommit_position;
        const bool cpu_worker_fault = message == "BQ54_CPU_FAULT layer0_head7_first_row_after_write" &&
            g_bq54_mode == "CPU_FAULT" && g_bq54_fault_injected &&
            position == g_bq54_fault_position;
        bool q55_linear_child_fault_fired = false;
        if (g_bq54_mode == "LINEAR_FAULT" || std::getenv("BQ510_FAULT_GROUP"))
          for (const auto& engine : engines)
            if (engine && engine->executor.child_failure_fired()) q55_linear_child_fault_fired = true;
        q55_linear_child_fault_fired = q55_linear_child_fault_fired || bq58::guard_test_detected || bq58::conv_fault_detected || bq58::head_fault_detected;
        const bool prepared_linear_fault = (g_bq54_mode == "LINEAR_FAULT" || std::getenv("BQ510_FAULT_GROUP")) &&
            q55_linear_child_fault_fired &&
            message.find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos &&
            position == g_bq54_fault_position;
        const bool bq62_fault_caught = bq62_target && position==static_cast<std::size_t>(bq62_pos) &&
            (g_bq62_fault_fired || (g_bq62_fault==8 && bq622::fault_s_fired.load(std::memory_order_relaxed)));
        if (bq62_fault_caught) g_bq62_fault_fired=true;
        const bool selected_worker_fault = cpu_worker_fault || prepared_linear_fault;
        const bool external_worker_fault = selected_worker_fault && !retry_after_injected_fault;
        if ((!retry_after_injected_fault && !external_worker_fault) ||
            (!ordinary_fault && !phase_switch_fault && !precommit_fault && !selected_worker_fault && !bq62_fault_caught)) throw;
        if (bq62_fault_caught) {
          pending_generated_token=pending_generated_token_before_attempt;
          pending_language_record=pending_language_record_before_attempt;
          head_selected_this_attempt=false;pending_head_fixture.enabled=false;pending_quality_logits.clear();
        }
        const bool rollback_exact = ExactSnapshot(before_attempt, request.Snapshot());
        Require(rollback_exact, "active-layer state changed after injected pre-commit failure");
        const bool decode_input_token_rollback_exact = next_token == decode_input_token_before_attempt;
        const std::size_t published_count_after = autonomous
            ? measured.generated_token_ids.size() : measured.language_token_ids.size();
        const bool generated_ids_unchanged = measured.generated_token_ids == generated_ids_before_attempt;
        const bool id_timestamps_unchanged =
            measured.published_id_monotonic_ns == id_timestamps_before_attempt;
        const bool language_ids_unchanged = measured.language_token_ids == language_ids_before_attempt;
        const bool language_records_unchanged =
            measured.language_output_records == language_records_before_attempt;
        const q512::IdReceiverState& receiver_after_attempt = measured.id_receiver;
        const bool receiver_state_unchanged =
            receiver_after_attempt.cap == receiver_before_attempt.cap &&
            receiver_after_attempt.id_capacity_before == receiver_before_attempt.id_capacity_before &&
            receiver_after_attempt.timestamp_capacity_before == receiver_before_attempt.timestamp_capacity_before &&
            receiver_after_attempt.id_base_before == receiver_before_attempt.id_base_before &&
            receiver_after_attempt.timestamp_base_before == receiver_before_attempt.timestamp_base_before &&
            receiver_after_attempt.id_capacity_after == receiver_before_attempt.id_capacity_after &&
            receiver_after_attempt.timestamp_capacity_after == receiver_before_attempt.timestamp_capacity_after &&
            receiver_after_attempt.id_base_after == receiver_before_attempt.id_base_after &&
            receiver_after_attempt.timestamp_base_after == receiver_before_attempt.timestamp_base_after &&
            receiver_after_attempt.published_count == receiver_before_attempt.published_count &&
            receiver_after_attempt.id_storage_ready == receiver_before_attempt.id_storage_ready &&
            receiver_after_attempt.timestamp_storage_ready == receiver_before_attempt.timestamp_storage_ready &&
            receiver_after_attempt.paired_lengths == receiver_before_attempt.paired_lengths &&
            receiver_after_attempt.no_growth == receiver_before_attempt.no_growth;
        const bool pending_head_state_unchanged =
            next_token == decode_input_token_before_attempt &&
            pending_generated_token == pending_generated_token_before_attempt &&
            pending_language_record == pending_language_record_before_attempt &&
            head_selected_this_attempt == head_selected_before_attempt;
        const bq54::FaultPublicationEvidence publication_evidence{
            position == 0 ? 0u :
                (position == g_prefill_tokens ? 1u :
                 ((g_bq62_fault || std::getenv("BQ56_FFN_FAULT_SITE")) && position > g_prefill_tokens ?
                  position - g_prefill_tokens + 1u : std::numeric_limits<std::size_t>::max())),
            generated_ids_before_attempt.size(), measured.generated_token_ids.size(),
            id_timestamps_before_attempt.size(), measured.published_id_monotonic_ns.size(),
            generated_ids_unchanged, id_timestamps_unchanged, language_ids_unchanged,
            language_records_unchanged, receiver_state_unchanged, pending_head_state_unchanged};
        const bool token_unpublished = bq54::FaultAttemptRemainedUnpublished(publication_evidence);
        const bool worker_pool_quiescent = g_bq54_workers != nullptr && g_bq54_workers->quiescent();
        measured.fault_attempt_token_unpublished = token_unpublished;
        measured.fault_attempt_generated_ids_unchanged = generated_ids_unchanged;
        measured.fault_attempt_id_timestamps_unchanged = id_timestamps_unchanged;
        measured.fault_attempt_language_ids_unchanged = language_ids_unchanged;
        measured.fault_attempt_language_records_unchanged = language_records_unchanged;
        measured.fault_attempt_receiver_state_unchanged = receiver_state_unchanged;
        measured.fault_attempt_pending_head_state_unchanged = pending_head_state_unchanged;
        measured.fault_attempt_worker_pool_quiescent = worker_pool_quiescent;
        measured.fault_attempt_published_count_before = published_count_before;
        measured.fault_attempt_published_count_after = published_count_after;
        measured.fault_attempt_timestamp_count_before = id_timestamps_before_attempt.size();
        measured.fault_attempt_timestamp_count_after = measured.published_id_monotonic_ns.size();
        measured.fault_attempt_language_id_count_before = language_ids_before_attempt.size();
        measured.fault_attempt_language_id_count_after = measured.language_token_ids.size();
        measured.fault_attempt_language_record_count_before = language_records_before_attempt.size();
        measured.fault_attempt_language_record_count_after = measured.language_output_records.size();
        measured.fault_attempt_head_selected_token = head_selected_this_attempt;
        measured.fault_attempt_selected_token_id =
            head_selected_this_attempt ? pending_generated_token : -1;
        measured.fault_attempt_decode_input_token_rollback_exact = decode_input_token_rollback_exact;
        measured.fault_attempt_decode_input_token_before = decode_input_token_before_attempt;
        measured.fault_attempt_decode_input_token_after = next_token;
        measured.injected_fault_before_state = before_attempt;
        measured.injected_fault_rollback_state = request.Snapshot();
        if ((g_bq54_mode == "CPU_FAULT" && cpu_worker_fault) || prepared_linear_fault) {
          const std::size_t expected_published_before = position == 0 ? 0u :
              (position == g_prefill_tokens ? 1u :
               ((g_bq62_fault || std::getenv("BQ56_FFN_FAULT_SITE")) && position > g_prefill_tokens ?
                position - g_prefill_tokens + 1u : static_cast<std::size_t>(-1)));
          const bool publication_stage_expected = expected_published_before != static_cast<std::size_t>(-1) &&
              generated_ids_before_attempt.size() == expected_published_before &&
              id_timestamps_before_attempt.size() == expected_published_before;
          std::ostringstream evidence;
          evidence << std::boolalpha
              << "{\"position\":" << position
              << ",\"attempt_index\":" << attempt_index
              << ",\"rollback_snapshot_exact\":" << rollback_exact
              << ",\"failure_point\":" << Quote(message)
              << ",\"state_before_sha256\":" << Quote(CanonicalCommittedStateDigest(before_attempt))
              << ",\"state_after_rollback_sha256\":" << Quote(CanonicalCommittedStateDigest(request.Snapshot()))
              << ",\"decode_input_token_before\":" << decode_input_token_before_attempt
              << ",\"decode_input_token_after\":" << next_token
              << ",\"publication_stage_expected\":" << publication_stage_expected
              << ",\"expected_published_count_before\":"
              << (expected_published_before == static_cast<std::size_t>(-1) ? 0u : expected_published_before)
              << ",\"published_ids_unchanged\":" << generated_ids_unchanged
              << ",\"published_id_count_before\":" << generated_ids_before_attempt.size()
              << ",\"published_id_count_after\":" << measured.generated_token_ids.size()
              << ",\"published_id_timestamps_unchanged\":" << id_timestamps_unchanged
              << ",\"timestamp_count_before\":" << id_timestamps_before_attempt.size()
              << ",\"timestamp_count_after\":" << measured.published_id_monotonic_ns.size()
              << ",\"language_token_ids_unchanged\":" << language_ids_unchanged
              << ",\"language_token_id_count_before\":" << language_ids_before_attempt.size()
              << ",\"language_token_id_count_after\":" << measured.language_token_ids.size()
              << ",\"language_output_records_unchanged\":" << language_records_unchanged
              << ",\"language_output_record_count_before\":" << language_records_before_attempt.size()
              << ",\"language_output_record_count_after\":" << measured.language_output_records.size()
              << ",\"id_receiver_state_unchanged\":" << receiver_state_unchanged
              << ",\"worker_pool_quiescent_after_exception\":" << worker_pool_quiescent
              << ",\"pending_head_state_unchanged\":" << pending_head_state_unchanged
              << ",\"head_selected_before_failure\":" << head_selected_this_attempt
              << ",\"pending_token_id\":"
              << (head_selected_this_attempt ? std::to_string(pending_generated_token) : std::string("null"))
              << ",\"receiver_cap\":" << receiver_before_attempt.cap
              << ",\"receiver_id_capacity_before\":" << receiver_before_attempt.id_capacity_before
              << ",\"receiver_timestamp_capacity_before\":" << receiver_before_attempt.timestamp_capacity_before
              << ",\"receiver_id_base_before\":" << receiver_before_attempt.id_base_before
              << ",\"receiver_timestamp_base_before\":" << receiver_before_attempt.timestamp_base_before
              << ",\"timing_fastpath\":" << g_timing_fastpath << '}';
          g_bq54_cpu_fault_attempt_rows.push_back(evidence.str());
          g_bq54_cpu_fault_attempts_pass = g_bq54_cpu_fault_attempts_pass && token_unpublished &&
              publication_stage_expected && worker_pool_quiescent;
          Require(!g_bq54_cpu_fault_progress_path.empty(),
                  "Q5 worker fault progress path was not initialized before request execution");
          AppendOwnedText(g_bq54_cpu_fault_progress_path, evidence.str() + "\n");
        }
        if (capture) {
          const std::string evidence_root = sample_root + "/fault_attempt_position_" +
              std::to_string(position) + "_attempt_" + std::to_string(attempt_index);
          SaveState(evidence_root + "/before", before_attempt, before_attempt.committed_tokens);
          SaveState(evidence_root + "/after_rollback", request.Snapshot(), request.position());
          WriteText(evidence_root + "/fault_attempt.json",
              "{\"schema\":\"BQ412_GREEDY_FAULT_ATTEMPT_V01\",\"position\":" +
              std::to_string(position) + ",\"attempt_index\":" + std::to_string(attempt_index) +
              ",\"failure_point\":" + Quote(message) +
              ",\"last_committed_position_before_attempt\":" +
              std::to_string(before_attempt.committed_tokens) +
              ",\"position_after_rollback\":" + std::to_string(request.position()) +
              ",\"rollback_snapshot_bitwise_exact\":" + (rollback_exact ? "true" : "false") +
              ",\"decode_input_token_before_attempt\":" +
              std::to_string(decode_input_token_before_attempt) +
              ",\"decode_input_token_after_rollback\":" + std::to_string(next_token) +
              ",\"decode_input_token_rollback_exact\":" +
              (decode_input_token_rollback_exact ? "true" : "false") +
              ",\"published_token_count_before\":" + std::to_string(published_count_before) +
              ",\"published_token_count_after_failed_attempt\":" +
              std::to_string(published_count_after) +
              ",\"language_head_selected_token_before_failure\":" +
              (head_selected_this_attempt ? "true" : "false") +
              ",\"selected_token_id_pending\":" +
              (head_selected_this_attempt ? std::to_string(pending_generated_token) : std::string("null")) +
              ",\"head_output_record\":" +
              (head_selected_this_attempt ? pending_language_record : std::string("null")) +
              ",\"token_published_before_commit\":false}\n");
        }
        Require(decode_input_token_rollback_exact,
                "a failed head attempt changed the next Decode input token before commit");
        Require(token_unpublished,
                "a failed autonomous attempt published a token before the state commit");
        if (external_worker_fault) throw;
        if (bq62_fault_caught) {
          const std::string row="{\"fault\":"+std::to_string(g_bq62_fault)+",\"position\":"+std::to_string(position)+
              ",\"error\":"+Quote(message)+",\"rollback_exact\":"+(rollback_exact?"true":"false")+
              ",\"token_unpublished\":"+(token_unpublished?"true":"false")+
              ",\"receiver_unchanged\":"+(receiver_state_unchanged?"true":"false")+
              ",\"pending_unchanged\":"+(pending_head_state_unchanged?"true":"false")+
              ",\"workers_drained\":"+(worker_pool_quiescent?"true":"false")+
              ",\"before_sha256\":"+Quote(CanonicalCommittedStateDigest(before_attempt))+
              ",\"after_sha256\":"+Quote(CanonicalCommittedStateDigest(request.Snapshot()))+"}";
          AppendOwnedText(output_root+"/BQ62_FAULT_ATTEMPTS.jsonl",row+"\n");
          Require(rollback_exact && token_unpublished && receiver_state_unchanged && pending_head_state_unchanged && worker_pool_quiescent, "BQ62 fault contract failed");
          measured.injected_fault_caught=true;measured.rollback_snapshot_exact=true;
          bq58::head_fault_detected=false;
        } else if (precommit_fault) {
          precommit_fault_pending = false;
          measured.precommit_fault_caught = true;
          measured.precommit_fault_snapshot_exact = rollback_exact && request.position() == position;
          measured.precommit_fault_position = position;
          measured.precommit_fault_message = message;
          Require(measured.precommit_fault_snapshot_exact,
                  "unified transaction rollback changed the last committed state or position");
        } else if (phase_switch_fault) {
          phase_switch_fault_pending = false;
          measured.phase_switch_fault_caught = true;
          measured.phase_switch_snapshot_exact = rollback_exact && request.position() == 26;
          measured.phase_switch_position = position;
          measured.phase_switch_fault_message = message;
          Require(measured.phase_switch_snapshot_exact,
                  "D26 graph-switch exception changed the last committed request state");
        } else if (selected_worker_fault) {
          Require(rollback_exact && request.position() == position,
                  "Q5-4 CPU worker exception changed the committed state position or bytes");
          measured.injected_fault_caught = true;
          measured.rollback_snapshot_exact = rollback_exact;
          measured.injected_fault_message = message;
          if (message.find("BQ58_HEAD_FAULT_DRAINED") != std::string::npos) bq58::head_fault_detected=false;
          if (message.find("BQ58_CONV_FAULT_DRAINED") != std::string::npos) bq58::conv_fault_detected=false;
          if (message.find("BQ58_INVALID_PACKED_INPUT_REJECTED") != std::string::npos) bq58::guard_test_detected=false;
        } else {
          measured.injected_fault_caught = true;
          measured.injected_fault_message = message;
          measured.rollback_snapshot_exact = rollback_exact;
          audit_fault_pending = false;
        }
        ++attempt_index;
      }
    }
    Require(!audit_fault_pending || step + 1 < g_decode_steps,
            "audit layer fault point was not reached at the configured Decode position");
    Require(!precommit_fault_pending || static_cast<int>(position) != audit_precommit_position,
            "unified commit audit fault point was not reached");
    Clock::time_point decode_end{};
    if (!g_timing_fastpath) {
      decode_end = Clock::now();
      measured.decode_ms.push_back(std::chrono::duration<double, std::milli>(decode_end - decode_start).count());
    }
    ++measured.decode_steps_executed;
    if (step + 1 == g_decode_steps || autonomous) {
      if (g_timing_fastpath && autonomous) request_end = measured.last_publish_time;
      else if (g_timing_fastpath) request_end = Clock::now();
      else request_end = decode_end;
    }
    if (capture) {
      WriteBytes(sample_root + "/D" + std::to_string(position) + "_final_hidden.f32le.bin",
                 hidden.data(), hidden.size() * sizeof(float));
      if (position == g_prefill_tokens || position == 28 || position == 32 || position == 40 || position == 56 ||
          position + 1 == g_prefill_tokens + g_decode_steps || (autonomous && greedy_stopped))
        SaveState(sample_root, request.Snapshot(), position + 1);
    }
    if (!g_timing_fastpath) {
      measured.decode_hidden.push_back(hidden);
      if (position == 28 || position == 32 || position == 40 || position == 56 ||
          step + 1 == g_decode_steps)
        measured.decode_states.push_back(request.Snapshot());
    }
  }
  if (decode_limit == 0) {
    request_end = g_timing_fastpath && autonomous && measured.last_publish_time != Clock::time_point{}
        ? measured.last_publish_time : first_decode_prepare;
  }
  Require(request.position() == g_prefill_tokens + measured.decode_steps_executed,
          "route did not commit all configured Decode positions");
  double decode_step_sum_ms = 0.0;
  for (double step_ms : measured.decode_ms) decode_step_sum_ms += step_ms;
  measured.decode_parent_wall_ms = std::chrono::duration<double, std::milli>(request_end - decode_parent_start).count();
  measured.decode_between_steps_ms = measured.decode_parent_wall_ms - decode_step_sum_ms;
  Require(measured.decode_between_steps_ms >= -1.0e-9,
          "continuous Decode parent is shorter than its child intervals");
  measured.total_ms = std::chrono::duration<double, std::milli>(request_end - route_start).count();
  measured.final_position = request.position();
  if (autonomous)
    RequireGreedyMeasurementCommitted(measured, request, run_spec, "H24 autonomous Greedy");
  if (record_all_id_times) {
    measured.id_receiver = q512::FinalizeIdReceiver(measured.id_receiver,
        measured.generated_token_ids, measured.published_id_monotonic_ns);
    Require(measured.id_receiver.no_growth &&
                measured.id_receiver.published_count == measured.generated_token_ids.size(),
            "Q5 published-ID/timestamp storage grew or changed base during the request");
  }
  if (record_all_id_times) measured.t_return_monotonic_ns = MonotonicNs(Clock::now());
  if (!g_timing_fastpath || g_state_probe_enabled) {
    measured.final_hidden = hidden;
    measured.final_state = request.Snapshot();
  }
  if (owned_request) request.Close();
  return measured;
}

bool ExactRouteMeasurement(const RouteMeasurement& left, const RouteMeasurement& right,
                           bool compare_generation = true) {
  if (!ExactVector(left.prefill_hidden, right.prefill_hidden) ||
      !ExactSnapshot(left.prefill_state, right.prefill_state, compare_generation) ||
      left.language_token_ids != right.language_token_ids ||
      left.generated_token_ids != right.generated_token_ids ||
      left.decode_hidden.size() != right.decode_hidden.size() ||
      left.decode_states.size() != right.decode_states.size()) return false;
  for (std::size_t i = 0; i < left.decode_hidden.size(); ++i)
    if (!ExactVector(left.decode_hidden[i], right.decode_hidden[i])) return false;
  for (std::size_t i = 0; i < left.decode_states.size(); ++i)
    if (!ExactSnapshot(left.decode_states[i], right.decode_states[i], compare_generation)) return false;
  return true;
}

bool ExactFaCommittedPrefix(const state::StateSnapshot& left,
                            const state::StateSnapshot& right,
                            std::size_t committed_tokens) {
  if (left.layers.size() != right.layers.size()) return false;
  const std::size_t prefix_values = committed_tokens * 2u * 256u;
  for (const auto& left_layer : left.layers) {
    if (!IsFaLayer(left_layer.layer_index)) continue;
    const auto right_layer = std::find_if(right.layers.begin(), right.layers.end(),
        [&](const auto& layer) { return layer.layer_index == left_layer.layer_index; });
    if (right_layer == right.layers.end() || left_layer.keys.size() < prefix_values ||
        left_layer.values.size() < prefix_values || right_layer->keys.size() < prefix_values ||
        right_layer->values.size() < prefix_values) return false;
    const std::size_t bytes = prefix_values * sizeof(float);
    if (std::memcmp(left_layer.keys.data(), right_layer->keys.data(), bytes) != 0 ||
        std::memcmp(left_layer.values.data(), right_layer->values.data(), bytes) != 0) return false;
  }
  return true;
}

std::uint32_t OrderedFloatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

std::string LinearDifferenceJson(const std::vector<float>& reference,
                                 const std::vector<float>& actual) {
  const std::size_t count = std::min(reference.size(), actual.size());
  std::size_t bitwise_differences = reference.size() == actual.size() ? 0u :
      std::max(reference.size(), actual.size()) - count;
  std::size_t max_index = static_cast<std::size_t>(-1);
  std::uint64_t max_ulp = 0;
  long double error2 = 0.0L, reference2 = 0.0L, actual2 = 0.0L, dot = 0.0L;
  double max_abs = 0.0;
  bool all_finite = reference.size() == actual.size();
  for (std::size_t i = 0; i < count; ++i) {
    const float ref = reference[i], value = actual[i];
    all_finite = all_finite && std::isfinite(ref) && std::isfinite(value);
    if (std::memcmp(&ref, &value, sizeof(float)) != 0) ++bitwise_differences;
    const long double difference = static_cast<long double>(value) - ref;
    const double absolute = std::fabs(static_cast<double>(difference));
    error2 += difference * difference;
    reference2 += static_cast<long double>(ref) * ref;
    actual2 += static_cast<long double>(value) * value;
    dot += static_cast<long double>(ref) * value;
    if (absolute > max_abs) { max_abs = absolute; max_index = i; }
    if (std::isfinite(ref) && std::isfinite(value)) {
      const std::uint32_t a = OrderedFloatBits(ref), b = OrderedFloatBits(value);
      const std::uint64_t ulp = a > b ? static_cast<std::uint64_t>(a - b) :
          static_cast<std::uint64_t>(b - a);
      max_ulp = std::max(max_ulp, ulp);
    }
  }
  const long double root_error = std::sqrt(error2);
  const double rmse = count ? static_cast<double>(root_error / std::sqrt(static_cast<long double>(count))) : 0.0;
  const double nrmse = static_cast<double>(root_error /
      std::max<long double>(std::sqrt(reference2), 1.0e-30L));
  const double cosine = reference2 > 0.0L && actual2 > 0.0L ?
      static_cast<double>(dot / std::sqrt(reference2 * actual2)) : 1.0;
  std::ostringstream row;
  row << std::setprecision(12) << "{\"count\":" << count
      << ",\"bitwise_difference_count\":" << bitwise_differences
      << ",\"max_abs\":" << max_abs
      << ",\"rmse\":" << rmse << ",\"nrmse_l2_relative\":" << nrmse
      << ",\"cosine\":" << cosine << ",\"max_ulp\":" << max_ulp
      << ",\"max_abs_flat_index\":";
  if (max_index == static_cast<std::size_t>(-1)) row << "null";
  else row << max_index;
  row << ",\"all_finite\":" << (all_finite ? "true" : "false") << '}';
  return row.str();
}

struct QkvFixture {
  const char* name;
  const char* a32_file;
  const char* a16_file;
  const char* c_file;
  const char* a32_sha;
  const char* a16_sha;
  const char* c_sha;
  std::size_t m;
  std::size_t position;
};

#include "qkv_fixture_table.generated.h"

std::string RunQkvLocalTestImpl(const std::string& input_root, const std::string& output_root,
                                MatmulEngine* layer0_engine,
                                q4::FixedThreeWorkerExecutor* workers) {
  Require(layer0_engine != nullptr && workers != nullptr,
          "BQ54 QKV local test requires the prepared layer0 engine and fixed workers");
  MakeDir(output_root);
  const std::size_t rss_before_kib = CurrentRssKiB();
  const std::size_t fd_before = CountFds();
  const char* fixture_env = std::getenv("BQ55_QKV_FIXTURE_ROOT");
  if (fixture_env == nullptr || fixture_env[0] == '\0')
    fixture_env = std::getenv("BQ54_QKV_FIXTURE_ROOT");
  Require(fixture_env != nullptr && fixture_env[0] != '\0',
          "BQ54 QKV local test requires BQ54_QKV_FIXTURE_ROOT");
  const std::string fixture_root(fixture_env);
  const std::vector<QkvFixture>& fixtures = kBq53L0QkvFixtures;
  const FileMap package_files = LoadFileManifest(input_root);
  const adapter::ProjectionSpec& spec = adapter::projection_spec("L0_GDN_QKV");
  const std::string weight_rel = "weights_fp16_bkn/L0_GDN_QKV.B_KN.f16le.bin";
  VerifyPackageFile(input_root, weight_rel, package_files);
  b4::LinearWeight full_weight = adapter::load_weight(
      spec, input_root + "/" + weight_rel, package_files.at(weight_rel).sha);
  Require(package_files.at(weight_rel).sha ==
              "ad057fc28e8e42635e088ef1bfb7cfa0e6c14d726b2a7fdf6f9178ecf554af46",
          "BQ54 layer0 QKV weight differs from the accepted Q5-3 fixture identity");

  struct LoadedQkvFixture {
    const QkvFixture* identity = nullptr;
    std::vector<float> a32;
    std::vector<std::uint8_t> a16_bytes;
    std::vector<float> expected_c;
  };
  g_bq54_qkv_local_phase = "fixture_preflight";
  const std::string progress_path = output_root + "/BQ55_QKV_LOCAL_PROGRESS.jsonl";
  WriteText(progress_path, "{\"event\":\"START\",\"fixture_index_sha256\":" +
      Quote(kBq53QkvFixtureIndexSha256) + ",\"weight_sha256\":" +
      Quote(package_files.at(weight_rel).sha) + "}\n");
  std::vector<LoadedQkvFixture> loaded_fixtures;
  loaded_fixtures.reserve(fixtures.size());
  for (const QkvFixture& fixture : fixtures) {
    g_bq54_qkv_local_phase = std::string("fixture_preflight:") + fixture.name;
    const std::string a32_path = fixture_root + "/" + fixture.a32_file;
    const std::string a16_path = fixture_root + "/" + fixture.a16_file;
    const std::string c_path = fixture_root + "/" + fixture.c_file;
    Require(adapter::sha256_file(a32_path) == fixture.a32_sha &&
                adapter::sha256_file(a16_path) == fixture.a16_sha &&
                adapter::sha256_file(c_path) == fixture.c_sha,
            std::string("BQ54 fixture SHA mismatch: ") + fixture.name);
    LoadedQkvFixture loaded;
    loaded.identity = &fixture;
    loaded.a32 = ReadF32(a32_path);
    loaded.a16_bytes = ReadBytes(a16_path);
    const std::vector<std::uint8_t> c_bytes = ReadBytes(c_path);
    Require(loaded.a32.size() == fixture.m * 1024u &&
                loaded.a16_bytes.size() == fixture.m * 1024u * sizeof(std::uint16_t) &&
                c_bytes.size() == fixture.m * 6144u * sizeof(float),
            std::string("BQ54 fixture active byte count mismatch: ") + fixture.name);
    std::vector<std::uint16_t> expected_a16(loaded.a32.size());
    for (std::size_t i = 0; i < loaded.a32.size(); ++i)
      expected_a16[i] = b3::float_to_half(loaded.a32[i]);
    Require(std::memcmp(expected_a16.data(), loaded.a16_bytes.data(), loaded.a16_bytes.size()) == 0,
            std::string("BQ54 fixture consumed A16 differs from the original FP32-to-FP16 pack: ") +
                fixture.name);
    loaded.expected_c.resize(c_bytes.size() / sizeof(float));
    std::memcpy(loaded.expected_c.data(), c_bytes.data(), c_bytes.size());
    Require(std::all_of(loaded.expected_c.begin(), loaded.expected_c.end(),
                [](float value) { return std::isfinite(value); }),
            std::string("BQ54 fixture pre-bias C has nonfinite values: ") + fixture.name);
    loaded_fixtures.push_back(std::move(loaded));
    AppendOwnedText(progress_path, "{\"event\":\"FIXTURE_PREFLIGHT_PASS\",\"fixture\":" +
        Quote(fixture.name) + ",\"M\":" + std::to_string(fixture.m) +
        ",\"A16_active_bytes\":" + std::to_string(fixture.m * 1024u * sizeof(std::uint16_t)) +
        ",\"weight_sha256\":" + Quote(package_files.at(weight_rel).sha) + "}\n");
  }
  Require(loaded_fixtures.size() == 3,
          "BQ54 QKV fixture preflight did not validate all three canonical inputs");
  g_bq54_qkv_local_phase = "diagnostic_context_creation";

  std::array<std::vector<std::uint16_t>, 3> normal_shards;
  for (std::size_t shard = 0; shard < 3; ++shard) {
    normal_shards[shard].resize(1024u * 2048u);
    for (std::size_t k = 0; k < 1024u; ++k)
      std::copy(full_weight.b_kn.begin() + static_cast<std::ptrdiff_t>(k * 6144u + shard * 2048u),
                full_weight.b_kn.begin() + static_cast<std::ptrdiff_t>(k * 6144u + (shard + 1u) * 2048u),
                normal_shards[shard].begin() + static_cast<std::ptrdiff_t>(k * 2048u));
  }
  std::unique_ptr<b4::MatMulContext> native_full = adapter::create_qkv_shard_backend(
      "L0_GDN_QKV_NATIVE_FULL", 0, 1024, 6144, full_weight.b_kn,
      "BQ55_QKV_LOCAL.BN_FULL", 1, 1, 25, true);
  std::array<std::shared_ptr<b4::MatMulContext>, 3> parallel_shards;
  std::array<std::shared_ptr<b4::MatMulContext>, 3> split_k_shards;
  for (std::size_t shard = 0; shard < 3; ++shard) {
    parallel_shards[shard] = layer0_engine->qkv_shards[shard];
    Require(parallel_shards[shard] != nullptr && parallel_shards[shard]->native_b_layout() &&
                parallel_shards[shard]->core_mask() == static_cast<int>(1u << shard) &&
                parallel_shards[shard]->iommu_domain_id() == 1,
            "BQ55 QKV local must reuse the accepted E1 N_SPLIT context for each lane");
  }
  const std::vector<int> n_boundaries{0, 2048, 4096, 6144};
  const std::vector<int> k_boundaries{0, 352, 704, 1024};
  for (std::size_t shard = 0; shard < 3; ++shard) {
    const int k0 = k_boundaries[shard], k1 = k_boundaries[shard + 1];
    const std::size_t child_k = static_cast<std::size_t>(k1 - k0);
    std::vector<std::uint16_t> child_b(child_k * 6144u);
    for (std::size_t row = 0; row < child_k; ++row)
      std::copy(full_weight.b_kn.begin() + static_cast<std::ptrdiff_t>((static_cast<std::size_t>(k0) + row) * 6144u),
                full_weight.b_kn.begin() + static_cast<std::ptrdiff_t>((static_cast<std::size_t>(k0) + row + 1u) * 6144u),
                child_b.begin() + static_cast<std::ptrdiff_t>(row * 6144u));
    split_k_shards[shard] = adapter::create_linear_child_backend(
        "L0_GDN_QKV_NATIVE_K_SPLIT" + std::to_string(shard), static_cast<int>(child_k), 6144,
        std::move(child_b), "BQ55_QKV_LOCAL.SPLIT_K_SHARD" + std::to_string(shard),
        static_cast<int>(1u << shard), 1, 25, true);
  }
  const std::size_t rss_after_extra_create_kib = CurrentRssKiB();
  const std::size_t fd_after_extra_create = CountFds();
  const auto make_prepared = [&](q4::LinearAlgorithm algorithm,
                                 const std::array<std::shared_ptr<b4::MatMulContext>, 3>& contexts,
                                 const std::vector<int>& boundaries) {
    q4::PreparedLinearRouteSpec prefill;
    prefill.active_m = 25; prefill.algorithm = algorithm;
    prefill.contexts.assign(contexts.begin(), contexts.end()); prefill.boundaries = boundaries;
    q4::PreparedLinearRouteSpec decode = prefill; decode.active_m = 1;
    return std::make_shared<q4::PreparedLinear>(spec.id, 1024, 6144,
                                                 std::move(prefill), std::move(decode));
  };
  auto prepared_n_split = make_prepared(q4::LinearAlgorithm::kNSplit, parallel_shards, n_boundaries);
  auto prepared_split_k = make_prepared(q4::LinearAlgorithm::kSplitK, split_k_shards, k_boundaries);

  const auto original_it = layer0_engine->executor.contexts().find("gdn.qkv");
  Require(original_it != layer0_engine->executor.contexts().end() && original_it->second,
          "BQ54 original NORM QKV context is missing from the retained H24 owner");
  b4::MatMulContext* original = original_it->second.get();
  std::ostringstream rows;
  rows << std::setprecision(12) << '[';
  bool first_cell = true;
  const std::array<std::string, 4> modes{{"SINGLE_NORMAL", "SINGLE_NATIVE",
                                           "SPLIT_K_NATIVE", "N_SPLIT_NATIVE"}};
  bool all_cells_a16 = true;
  bool all_cells_c = true;
  bool all_cells_finite = true;
  const auto finite = [](const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
  };
  std::size_t actual_run_calls_total = 0;
  for (const LoadedQkvFixture& loaded_fixture : loaded_fixtures) {
    const QkvFixture& fixture = *loaded_fixture.identity;
    g_bq54_qkv_local_phase = std::string("fixture_modes:") + fixture.name;
    const std::vector<float>& a32 = loaded_fixture.a32;
    const std::vector<std::uint8_t>& a16_bytes = loaded_fixture.a16_bytes;
    const std::vector<float>& expected_c = loaded_fixture.expected_c;
    auto prepare_shape = [&](const std::string& mode) {
      if (mode == "SINGLE_NORMAL") original->set_m(static_cast<int>(fixture.m));
      else if (mode == "SINGLE_NATIVE") native_full->set_m(static_cast<int>(fixture.m));
      else if (mode == "SPLIT_K_NATIVE") {
        for (const auto& context : split_k_shards) context->set_m(static_cast<int>(fixture.m));
      } else {
        const auto& contexts = parallel_shards;
        for (const auto& context : contexts) context->set_m(static_cast<int>(fixture.m));
      }
    };
    std::size_t actual_run_calls = 0;
    auto execute = [&](const std::string& mode, std::vector<float>* complete) {
      if (mode == "SINGLE_NORMAL") {
        original->linear(a32.data(), complete->data(), complete->size(), true);
        ++actual_run_calls;
      } else if (mode == "SINGLE_NATIVE") {
        native_full->linear(a32.data(), complete->data(), complete->size(), true);
        ++actual_run_calls;
      } else if (mode == "SPLIT_K_NATIVE") {
        prepared_split_k->Run(a32.data(), fixture.m, complete->data(), workers);
        actual_run_calls += 3;
      } else {
        prepared_n_split->Run(a32.data(), fixture.m, complete->data(), workers);
        actual_run_calls += 3;
      }
    };
    const auto mode_contexts = [&](const std::string& mode) {
      std::vector<const b4::MatMulContext*> contexts;
      if (mode == "SINGLE_NORMAL") contexts.push_back(original);
      else if (mode == "SINGLE_NATIVE") contexts.push_back(native_full.get());
      else {
        const auto& selected = mode == "SPLIT_K_NATIVE" ? split_k_shards : parallel_shards;
        for (const auto& context : selected) contexts.push_back(context.get());
      }
      return contexts;
    };
    const auto mode_api_status_json = [&](const std::string& mode) {
      std::ostringstream status;
      status << '[';
      const auto contexts = mode_contexts(mode);
      for (std::size_t i = 0; i < contexts.size(); ++i) {
        const b4::MatMulContext* context = contexts[i];
        status << (i ? "," : "") << "{\"context_id\":"
            << static_cast<std::uint64_t>(context->context_id())
            << ",\"last_A_to_device_rc\":" << context->last_a_to_device_rc()
            << ",\"last_C_to_device_rc\":" << context->last_c_to_device_rc()
            << ",\"last_run_rc\":" << context->last_run_rc()
            << ",\"last_C_from_device_rc\":" << context->last_c_from_device_rc()
            << ",\"guard_ok\":" << (context->guards_ok(true) ? "true" : "false")
            << '}';
      }
      status << ']';
      return status.str();
    };
    struct LocalModeAccum {
      std::vector<double> samples;
      bool a16_exact = true;
      bool c_exact = true;
      bool finite_outputs = true;
      std::string c_metrics_json = "null";
    };
    std::array<LocalModeAccum, 4> accum;
    std::array<double, 4> shape_switch_us{};
    std::array<std::vector<float>, 4> complete_outputs;
    for (auto& output : complete_outputs) output.resize(fixture.m * 6144u);
    std::ostringstream recorded_order;
    recorded_order << '[';
    bool first_recorded_round = true;
    for (int iteration = 0; iteration < 12; ++iteration) {
      if (iteration >= 2) {
        if (!first_recorded_round) recorded_order << ',';
        first_recorded_round = false;
        recorded_order << '[';
      }
      for (std::size_t order_index = 0; order_index < modes.size(); ++order_index) {
        const std::size_t mode_index = iteration % 2 == 0
            ? order_index : modes.size() - 1u - order_index;
        const std::string& mode_name = modes[mode_index];
        g_bq54_qkv_local_phase = std::string("fixture_modes:") + fixture.name + ":" + mode_name;
        prepare_shape(mode_name);
        if (mode_name == "SINGLE_NORMAL") shape_switch_us[mode_index] += original->last_switch_us();
        else if (mode_name == "SINGLE_NATIVE") shape_switch_us[mode_index] += native_full->last_switch_us();
        else {
          const auto& contexts = mode_name == "SPLIT_K_NATIVE" ? split_k_shards : parallel_shards;
          for (const auto& context : contexts) shape_switch_us[mode_index] += context->last_switch_us();
        }
        std::vector<float>& complete = complete_outputs[mode_index];
        const auto started = Clock::now();
        try {
          execute(mode_name, &complete);
        } catch (const std::exception& error) {
          const double failed_elapsed = std::chrono::duration<double, std::micro>(
              Clock::now() - started).count();
          AppendOwnedText(progress_path, "{\"event\":\"PROJECTION_ATTEMPT_FAILED\",\"fixture\":" +
              Quote(fixture.name) + ",\"mode\":" + Quote(mode_name) +
              ",\"iteration\":" + std::to_string(iteration) +
              ",\"elapsed_us\":" + std::to_string(failed_elapsed) +
              ",\"error\":" + Quote(error.what()) +
              ",\"context_api_status\":" + mode_api_status_json(mode_name) + "}\n");
          throw;
        }
        const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
        if (iteration >= 2) {
          accum[mode_index].samples.push_back(elapsed);
          if (order_index) recorded_order << ',';
          recorded_order << Quote(mode_name);
        }
        const std::size_t active_a_bytes = fixture.m * 1024u * sizeof(std::uint16_t);
        auto compare_a = [&](const b4::MatMulContext* context) {
          return context->last_a().size() * sizeof(std::uint16_t) >= active_a_bytes &&
              std::memcmp(context->last_a().data(), a16_bytes.data(), active_a_bytes) == 0;
        };
        auto compare_split_k_a = [&](const b4::MatMulContext* context, std::size_t lane) {
          const std::size_t k0 = static_cast<std::size_t>(k_boundaries[lane]);
          const std::size_t child_k = static_cast<std::size_t>(k_boundaries[lane + 1] - k_boundaries[lane]);
          std::vector<std::uint16_t> expected(fixture.m * child_k);
          const auto* source = reinterpret_cast<const std::uint16_t*>(a16_bytes.data());
          for (std::size_t row = 0; row < fixture.m; ++row)
            std::copy(source + row * 1024u + k0, source + row * 1024u + k0 + child_k,
                      expected.begin() + static_cast<std::ptrdiff_t>(row * child_k));
          const std::size_t active_bytes = expected.size() * sizeof(std::uint16_t);
          return context->last_a().size() * sizeof(std::uint16_t) >= active_bytes &&
              std::memcmp(context->last_a().data(), expected.data(), active_bytes) == 0;
        };
        bool a16_exact = true;
        if (mode_name == "SINGLE_NORMAL") a16_exact = compare_a(original);
        else if (mode_name == "SINGLE_NATIVE") a16_exact = compare_a(native_full.get());
        else if (mode_name == "SPLIT_K_NATIVE") {
          for (std::size_t lane = 0; lane < split_k_shards.size(); ++lane)
            a16_exact = a16_exact && compare_split_k_a(split_k_shards[lane].get(), lane);
        } else {
          const auto& contexts = parallel_shards;
          for (const auto& context : contexts) a16_exact = a16_exact && compare_a(context.get());
        }
        bool output_equal = complete.size() == expected_c.size() &&
            std::memcmp(complete.data(), expected_c.data(), complete.size() * sizeof(float)) == 0;
        const std::string c_metrics_json = LinearDifferenceJson(expected_c, complete);
        if (mode_name == "N_SPLIT_NATIVE") {
          const auto& contexts = parallel_shards;
          for (std::size_t shard = 0; shard < 3; ++shard) {
            const std::vector<float>& shard_c = contexts[shard]->last_pre_bias();
            bool shard_match = shard_c.size() >= fixture.m * 2048u;
            for (std::size_t row = 0; shard_match && row < fixture.m; ++row) {
              const std::size_t expected_offset = row * 6144u + shard * 2048u;
              shard_match = std::memcmp(shard_c.data() + row * 2048u,
                  expected_c.data() + expected_offset, 2048u * sizeof(float)) == 0;
            }
            output_equal = output_equal && shard_match;
          }
        }
        accum[mode_index].a16_exact = accum[mode_index].a16_exact && a16_exact;
        accum[mode_index].c_exact = accum[mode_index].c_exact && output_equal;
        accum[mode_index].finite_outputs = accum[mode_index].finite_outputs && finite(complete);
        accum[mode_index].c_metrics_json = c_metrics_json;
        AppendOwnedText(progress_path, "{\"event\":\"PROJECTION_ATTEMPT_COMPLETE\",\"fixture\":" +
            Quote(fixture.name) + ",\"mode\":" + Quote(mode_name) +
            ",\"iteration\":" + std::to_string(iteration) +
            ",\"warmup\":" + (iteration < 2 ? "true" : "false") +
            ",\"elapsed_us\":" + std::to_string(elapsed) +
            ",\"active_A16_prefix_equal\":" + (a16_exact ? "true" : "false") +
            ",\"full_pre_bias_C_equal\":" + (output_equal ? "true" : "false") +
            ",\"output_finite\":" + (finite(complete) ? "true" : "false") +
            ",\"C_difference\":" + c_metrics_json +
            ",\"context_api_status\":" + mode_api_status_json(mode_name) + "}\n");
      }
      if (iteration >= 2) recorded_order << ']';
    }
    if (!first_recorded_round) recorded_order << ']';
    for (std::size_t mode_index = 0; mode_index < modes.size(); ++mode_index) {
      const std::string& mode_name = modes[mode_index];
      const LocalModeAccum& result = accum[mode_index];
      all_cells_a16 = all_cells_a16 && result.a16_exact;
      all_cells_c = all_cells_c && result.c_exact;
      all_cells_finite = all_cells_finite && result.finite_outputs;
      std::vector<std::size_t> a16_storage_vector_bytes;
      if (mode_name == "SINGLE_NORMAL")
        a16_storage_vector_bytes.push_back(original->last_a().size() * sizeof(std::uint16_t));
      else if (mode_name == "SINGLE_NATIVE")
        a16_storage_vector_bytes.push_back(native_full->last_a().size() * sizeof(std::uint16_t));
      else {
        const auto& contexts = mode_name == "SPLIT_K_NATIVE" ? split_k_shards : parallel_shards;
        for (const auto& context : contexts)
          a16_storage_vector_bytes.push_back(context->last_a().size() * sizeof(std::uint16_t));
      }
      std::ostringstream cell_row;
      cell_row << std::setprecision(12) << "{\"fixture\":" << Quote(fixture.name) << ",\"M\":" << fixture.m
          << ",\"position\":" << fixture.position << ",\"mode\":" << Quote(mode_name)
          << ",\"warmups\":2,\"recorded_rounds\":10,\"shape_switch_us_separate\":"
          << shape_switch_us[mode_index] << ",\"complete_projection_us\":[";
      for (std::size_t i = 0; i < result.samples.size(); ++i) cell_row << (i ? "," : "") << result.samples[i];
      cell_row << "],\"A32_sha256\":" << Quote(fixture.a32_sha)
          << ",\"A16_sha256\":" << Quote(fixture.a16_sha)
          << ",\"reference_C_sha256\":" << Quote(fixture.c_sha)
          << ",\"active_A16_bytes\":" << fixture.m * 1024u * sizeof(std::uint16_t)
          << ",\"active_A16_prefix_bytes_compared\":"
          << (fixture.m * 1024u * sizeof(std::uint16_t))
          << ",\"A16_context_vector_bytes\":[";
      for (std::size_t i = 0; i < a16_storage_vector_bytes.size(); ++i)
        cell_row << (i ? "," : "") << a16_storage_vector_bytes[i];
      cell_row << ']'
          << ",\"active_A16_memcmp_equal\":" << (result.a16_exact ? "true" : "false")
          << ",\"full_pre_bias_C_memcmp_equal\":" << (result.c_exact ? "true" : "false")
          << ",\"C_difference\":" << result.c_metrics_json
          << ",\"all_finite\":" << (result.finite_outputs ? "true" : "false")
          << ",\"native_conversion_rc\":";
      if (mode_name == "SINGLE_NATIVE") cell_row << native_full->native_conversion_rc();
      else if (mode_name == "SPLIT_K_NATIVE") cell_row << '[' << split_k_shards[0]->native_conversion_rc()
          << ',' << split_k_shards[1]->native_conversion_rc() << ',' << split_k_shards[2]->native_conversion_rc() << ']';
      else if (mode_name == "N_SPLIT_NATIVE") cell_row << '[' << parallel_shards[0]->native_conversion_rc()
          << ',' << parallel_shards[1]->native_conversion_rc() << ',' << parallel_shards[2]->native_conversion_rc() << ']';
      else cell_row << "null";
      cell_row << ",\"queried_native_B_bytes\":";
      if (mode_name == "SINGLE_NATIVE") cell_row << native_full->b_consumed_bytes();
      else if (mode_name == "SPLIT_K_NATIVE") cell_row << '[' << split_k_shards[0]->b_consumed_bytes()
          << ',' << split_k_shards[1]->b_consumed_bytes() << ',' << split_k_shards[2]->b_consumed_bytes() << ']';
      else if (mode_name == "N_SPLIT_NATIVE") cell_row << '[' << parallel_shards[0]->b_consumed_bytes()
          << ',' << parallel_shards[1]->b_consumed_bytes() << ',' << parallel_shards[2]->b_consumed_bytes() << ']';
      else cell_row << "null";
      cell_row << ",\"recorded_mode_order\":" << recorded_order.str() << "}";
      const std::string cell_json = cell_row.str();
      if (!first_cell) rows << ',';
      first_cell = false;
      rows << cell_json;
      AppendOwnedText(progress_path, "{\"event\":\"CELL_COMPLETED\",\"fixture\":" +
          Quote(fixture.name) + ",\"mode\":" + Quote(mode_name) +
          ",\"cell\":" + cell_json + "}\n");
    }
    Require(actual_run_calls == 96,
            std::string("BQ54 QKV local runtime-call count mismatch: ") + fixture.name);
    actual_run_calls_total += actual_run_calls;
  }
  rows << ']';
  std::ostringstream diagnostic_contexts;
  diagnostic_contexts << '[';
  bool first_diagnostic_context = true;
  const auto append_diagnostic_context = [&](const std::string& owner, const b4::MatMulContext& context,
                                            const std::string& normal_sha) {
    const rknn_matmul_tensor_attr& attr = context.io_attrs().front().B;
    const b4::ColdTiming cold = context.cold();
    const std::vector<b4::MatMulUserMemRegion> memory = context.user_memory_regions();
    if (!first_diagnostic_context) diagnostic_contexts << ',';
    first_diagnostic_context = false;
    diagnostic_contexts << "{\"owner\":" << Quote(owner)
        << ",\"context_handle\":" << static_cast<std::uint64_t>(context.context_id())
        << ",\"core_mask\":" << context.core_mask()
        << ",\"domain\":" << context.iommu_domain_id()
        << ",\"capacity_M\":" << context.storage_m_capacity()
        << ",\"native_B\":" << (context.native_b_layout() ? "true" : "false")
        << ",\"normal_B_source_bytes\":" << (context.native_b_layout()
             ? context.weight().spec.k * context.weight().spec.n * sizeof(std::uint16_t)
             : context.b_consumed_bytes())
        << ",\"normal_B_source_sha256\":" << Quote(normal_sha)
        << ",\"native_B_sha256\":" << Quote(HashBufferSha256(context.weight().b_kn.data(),
             context.weight().b_kn.size() * sizeof(std::uint16_t)))
        << ",\"B_consumed_bytes\":" << context.b_consumed_bytes()
        << ",\"B_attr\":{\"n_dims\":" << attr.n_dims << ",\"dims\":["
        << attr.dims[0] << ',' << attr.dims[1] << ',' << attr.dims[2] << ',' << attr.dims[3]
        << "],\"type\":" << static_cast<int>(attr.type) << ",\"size\":" << attr.size << '}'
        << ",\"native_conversion_rc\":" << context.native_conversion_rc()
        << ",\"c_memory_mode\":" << Quote(b4::c_memory_mode_name(context.c_memory_mode()))
        << ",\"cpu_storage_bytes\":" << context.cpu_storage_bytes()
        << ",\"sdk_user_memory\":{";
    for (std::size_t i = 0; i < memory.size(); ++i)
      diagnostic_contexts << (i ? "," : "") << Quote(memory[i].name) << ':' << memory[i].bytes;
    diagnostic_contexts << "},\"init_us\":{\"context_create\":" << cold.create_us
        << ",\"buffer_allocate\":" << cold.buffer_allocate_us
        << ",\"weight_bind\":" << cold.weight_bind_us
        << ",\"weight_upload\":" << cold.weight_upload_us
        << ",\"shape_AC_bind\":" << cold.ac_bind_us << "}"
        << ",\"bind_counts\":{\"weight_bind\":" << cold.weight_bind_count
        << ",\"weight_upload\":" << cold.weight_upload_count
        << ",\"AC_bind\":" << cold.ac_bind_count << "}}";
  };
  append_diagnostic_context("BQ55_QKV_LOCAL.BN_FULL", *native_full,
      HashBufferSha256(full_weight.b_kn.data(), full_weight.b_kn.size() * sizeof(std::uint16_t)));
  for (std::size_t shard = 0; shard < 3; ++shard) {
    const std::string normal_sha = HashBufferSha256(normal_shards[shard].data(),
        normal_shards[shard].size() * sizeof(std::uint16_t));
    append_diagnostic_context("BQ55_QKV_LOCAL.N_SPLIT_SHARD" + std::to_string(shard),
        *parallel_shards[shard], normal_sha);
    append_diagnostic_context("BQ55_QKV_LOCAL.SPLIT_K_SHARD" + std::to_string(shard),
        *split_k_shards[shard], HashBufferSha256(split_k_shards[shard]->weight().b_kn.data(),
            split_k_shards[shard]->weight().b_kn.size() * sizeof(std::uint16_t)));
  }
  diagnostic_contexts << ']';
  const std::size_t expected_sdk_calls = 288;
  Require(actual_run_calls_total == expected_sdk_calls,
          "BQ54 QKV local total MatMul run count mismatch");
  std::size_t close_count = 0, close_success = 0;
  auto close = [&](std::unique_ptr<b4::MatMulContext>* context) {
    if (*context) { ++close_count; if ((*context)->close()) ++close_success; context->reset(); }
  };
  auto close_shared = [&](std::shared_ptr<b4::MatMulContext>* context) {
    if (*context) { ++close_count; if ((*context)->close()) ++close_success; context->reset(); }
  };
  prepared_split_k.reset();
  prepared_n_split.reset();
  close(&native_full);
  for (auto& context : split_k_shards) close_shared(&context);
  const std::size_t rss_after_extra_close_kib = CurrentRssKiB();
  const std::size_t fd_after_extra_close = CountFds();
  std::ostringstream report;
  report << "{\"schema\":\"BQ55_QKV_LOCAL_RESULT_V02\",\"status\":"
      << Quote((all_cells_a16 && all_cells_c && all_cells_finite && close_count == 4 && close_success == 4)
                   ? "LOCAL_EXACT_AND_OWNERS_CLOSED" : "QUALITY_REVIEW_OR_RESOURCE_FAILURE")
      << ",\"projection\":\"L0_GDN_QKV\",\"weight_sha256\":"
      << Quote(package_files.at(weight_rel).sha)
      << ",\"normal_weight_bytes\":" << full_weight.b_kn.size() * sizeof(std::uint16_t)
      << ",\"modes\":[\"SINGLE_NORMAL\",\"SINGLE_NATIVE\",\"SPLIT_K_NATIVE\",\"N_SPLIT_NATIVE\"]"
      << ",\"fixtures\":3,\"cell_count\":12,\"warm_calls\":24,\"recorded_calls\":120"
      << ",\"complete_projection_calls\":144,\"actual_rknn_matmul_run_calls\":" << actual_run_calls_total
      << ",\"expected_rknn_matmul_run_calls\":" << expected_sdk_calls
      << ",\"physical_matmul_contexts_with_background\":208,\"extra_contexts\":4"
      << ",\"reused_accepted_N_SPLIT_contexts\":3"
      << ",\"resource_snapshot\":{\"rss_before_kib\":" << rss_before_kib
      << ",\"rss_after_extra_create_kib\":" << rss_after_extra_create_kib
      << ",\"rss_after_extra_close_kib\":" << rss_after_extra_close_kib
      << ",\"fd_before\":" << fd_before << ",\"fd_after_extra_create\":" << fd_after_extra_create
      << ",\"fd_after_extra_close\":" << fd_after_extra_close << '}'
      << ",\"diagnostic_contexts\":" << diagnostic_contexts.str()
      << ",\"A16_all_cells_equal\":" << (all_cells_a16 ? "true" : "false")
      << ",\"C_all_cells_equal\":" << (all_cells_c ? "true" : "false")
      << ",\"all_cells_finite\":" << (all_cells_finite ? "true" : "false")
      << ",\"extra_context_close_count\":" << close_count
      << ",\"extra_context_close_success\":" << close_success
      << ",\"cells\":" << rows.str() << "}";
  const std::string report_text = report.str();
  WriteOwnedBytes(output_root + "/BQ55_QKV_LOCAL_RESULT.json", report_text.data(), report_text.size());
  AppendOwnedText(progress_path, "{\"event\":\"COMPLETE\",\"cell_count\":12,\"matmul_run_calls\":" +
      std::to_string(actual_run_calls_total) + ",\"status\":" +
      Quote((all_cells_a16 && all_cells_c && all_cells_finite && close_count == 4 && close_success == 4)
          ? "LOCAL_EXACT_AND_OWNERS_CLOSED" : "QUALITY_REVIEW_OR_RESOURCE_FAILURE") + "}\n");
  g_bq54_qkv_local_phase = "complete";
  return report_text;
}

std::string RunQkvLocalTest(const std::string& input_root, const std::string& output_root,
                            MatmulEngine* layer0_engine,
                            q4::FixedThreeWorkerExecutor* workers) {
  g_bq54_qkv_local_phase = "entry";
  try {
    return RunQkvLocalTestImpl(input_root, output_root, layer0_engine, workers);
  } catch (const std::exception& error) {
    std::ostringstream failure;
    failure << "{\"schema\":\"BQ55_QKV_LOCAL_FAILURE_V01\",\"phase\":"
            << Quote(g_bq54_qkv_local_phase) << ",\"error\":" << Quote(error.what())
            << ",\"diagnostic_context_cleanup\":\"MatMulContext RAII destructor after stack unwind\"}";
    try {
      WriteText(output_root + "/BQ55_QKV_LOCAL_FAILURE.json", failure.str() + "\n");
      const std::string progress = output_root + "/BQ55_QKV_LOCAL_PROGRESS.jsonl";
      std::ifstream existing(progress.c_str(), std::ios::binary);
      if (existing.good()) AppendOwnedText(progress, "{\"event\":\"FAILURE\",\"phase\":" +
          Quote(g_bq54_qkv_local_phase) + ",\"error\":" + Quote(error.what()) + "}\n");
    } catch (...) {
      std::fprintf(stderr, "BQ55_QKV_LOCAL_FAILURE_PERSIST_FAILED phase=%s error=%s\n",
                   g_bq54_qkv_local_phase.c_str(), error.what());
    }
    throw;
  }
}

struct FfnFixture {
  std::string key;
  std::string phase;
  std::size_t m = 0;
  std::size_t position = 0;
  std::vector<float> a32;
  std::vector<std::uint16_t> a16;
  std::vector<float> expected_c;
  std::string a32_sha;
  std::string a16_sha;
  std::string c_sha;
};

std::string JsonStringField(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\":\"";
  const std::size_t begin = json.find(needle);
  if (begin == std::string::npos) throw std::runtime_error("fixture JSON field missing: " + key);
  const std::size_t value_begin = begin + needle.size();
  const std::size_t end = json.find('"', value_begin);
  if (end == std::string::npos) throw std::runtime_error("fixture JSON field is unterminated: " + key);
  return json.substr(value_begin, end - value_begin);
}

std::string RunQ56L1ReplacementCells(const std::string& output_root,
                                      MatmulEngine* engine,
                                      q4::FixedThreeWorkerExecutor* workers) {
  Require(engine && workers && engine->layer == 1 && g_init_context_count == 210,
          "Q56 L1 cell test requires 210-context replacement engine and workers");
  const char* env = std::getenv("BQ56_L1_FIXTURE_ROOT");
  Require(env && *env, "BQ56_L1_FIXTURE_ROOT is required");
  std::ostringstream result;
  result << "{\"schema\":\"BQ56_L1_CELLS_V1\",\"cells\":[";
  std::size_t cells = 0;
  for (const std::string projection : {std::string("GATE"), std::string("UP"), std::string("DOWN")}) {
    const std::string id = "L1_FFN_" + projection;
    const std::string logical = projection == "GATE" ? "ffn.gate" :
                                projection == "UP" ? "ffn.up" : "ffn.down";
    const auto prepared = engine->executor.prepared_linears().find(logical);
    const auto shards = engine->ffn_n_shards.find(id);
    Require(prepared != engine->executor.prepared_linears().end() && prepared->second &&
                shards != engine->ffn_n_shards.end() && engine->executor.contexts().count(logical) == 0,
            "Q56 L1 replacement route lacks qualified owners: " + id);
    const adapter::ProjectionSpec& spec = adapter::projection_spec(id);
    float unknown_input = 0.0f, unknown_output = 0.0f;
    bool unknown_m_rejected = false;
    try { prepared->second->Run(&unknown_input, 2, &unknown_output, workers); }
    catch (const std::invalid_argument&) { unknown_m_rejected = true; }
    Require(unknown_m_rejected, "Q56 replacement route accepted unknown M: " + id);
    const std::vector<int> bounds = projection == "DOWN" ? std::vector<int>{0,352,704,1024} :
                                                         std::vector<int>{0,1184,2368,3584};
    const auto source_bytes = ReadBytes(std::string(env) + "/" + id + ".B_KN.f16le.bin");
    Require(source_bytes.size() % sizeof(std::uint16_t) == 0, "BQ56 L1 source weight bytes malformed: " + id);
    std::vector<std::uint16_t> source_kn(source_bytes.size()/sizeof(std::uint16_t));
    std::memcpy(source_kn.data(), source_bytes.data(), source_bytes.size());
    const auto& normal_shas = engine->ffn_n_shard_sha.at(id);
    for (const std::string invalid : {std::string(), std::string(64, '0')}) {
      bool rejected = false;
      try { VerifyQ56FfnReplacementCertificate(id, invalid, spec.k, spec.n, bounds, shards->second, normal_shas, source_kn); }
      catch (const std::invalid_argument&) { rejected = true; }
      Require(rejected, "BQ56 replacement missing/wrong certificate was accepted: " + id);
    }
    bool wrong_identity_rejected = false;
    try { VerifyQ56FfnReplacementCertificate("L1_FFN_WRONG", engine->ffn_parent_weight_sha.at(id),
                                             spec.k, spec.n, bounds, shards->second, normal_shas, source_kn); }
    catch (const std::invalid_argument&) { wrong_identity_rejected = true; }
    Require(wrong_identity_rejected, "BQ56 replacement accepted wrong projection identity: " + id);
    for (const std::string phase : {std::string("P25"), std::string("D25"), std::string("D39")}) {
      const std::size_t m = phase == "P25" ? 25u : 1u;
      const std::string key = id + "_H04_" + phase;
      const std::string prefix = std::string(env) + "/" + key;
      const auto raw_manifest = ReadBytes(prefix + ".fixture.json");
      const std::string manifest(raw_manifest.begin(), raw_manifest.end());
      const std::string a32path = prefix + ".A32.f32le.bin";
      const std::string a16path = prefix + ".A16_consumed.f16le.bin";
      const std::string cpath = prefix + ".C.f32le.bin";
      Require(JsonStringField(manifest, "key") == key &&
                  JsonStringField(manifest, "B_KN_sha256") == engine->ffn_parent_weight_sha.at(id) &&
                  adapter::sha256_file(a32path) == JsonStringField(manifest, "A32_sha256") &&
                  adapter::sha256_file(a16path) == JsonStringField(manifest, "A16_consumed_sha256") &&
                  adapter::sha256_file(cpath) == JsonStringField(manifest, "C_sha256"),
              "Q56 L1 fixture identity or SHA mismatch: " + key);
      const std::vector<float> a = ReadF32(a32path);
      const auto a16 = ReadBytes(a16path);
      const auto c = ReadBytes(cpath);
      Require(a.size() == m * static_cast<std::size_t>(spec.k) &&
                  a16.size() == a.size() * sizeof(std::uint16_t) &&
                  c.size() == m * static_cast<std::size_t>(spec.n) * sizeof(float),
              "Q56 L1 fixture shape mismatch: " + key);
      std::vector<float> output(m * static_cast<std::size_t>(spec.n));
      prepared->second->Run(a.data(), m, output.data(), workers);
      Require(prepared->second->last_guards_ok() &&
                  std::memcmp(output.data(), c.data(), c.size()) == 0,
              "Q56 L1 full output or guards mismatch: " + key);
      for (std::size_t lane=0; lane<3; ++lane) {
        const auto& child = shards->second[lane];
        Require(child && !child->weight().spec.has_bias && child->last_a().size() * sizeof(std::uint16_t) >= a16.size() &&
                    std::memcmp(child->last_a().data(), a16.data(), a16.size()) == 0,
                "Q56 L1 child A16 or bias mismatch: " + key);
        const std::size_t width = static_cast<std::size_t>(bounds[lane+1]-bounds[lane]);
        const auto& partial = child->last_pre_bias();
        Require(partial.size() >= m * width, "Q56 L1 child pre-bias output missing: " + key);
        for (std::size_t row=0; row<m; ++row)
          Require(std::memcmp(partial.data()+row*width,
                      c.data()+(row*static_cast<std::size_t>(spec.n)+static_cast<std::size_t>(bounds[lane]))*sizeof(float),
                      width*sizeof(float)) == 0,
                  "Q56 L1 child pre-bias output mismatch: " + key);
      }
      if (cells++) result << ',';
      result << "{\"key\":" << Quote(key) << ",\"A16_exact\":true,\"pre_bias_C_exact\":true,\"final_C_exact\":true}";
    }
  }
  Require(cells == 9, "Q56 L1 expected nine cells");
  result << "],\"unknown_m_rejected\":true,\"missing_wrong_certificate_rejected\":true,\"wrong_identity_rejected\":true,\"status\":\"PASS_NINE_CELLS\"}";
  WriteText(output_root + "/BQ56_L1_CELLS_V1.json", result.str() + "\n");
  return result.str();
}

std::string RunQ58PackLocal(const std::string& input_root, const std::string& output_root,
                            MatmulEngine* l0, MatmulEngine* l1, q4::FixedThreeWorkerExecutor* workers) {
  const char* root=std::getenv("BQ58_PACK_LOCAL_ROOT");const char* selected=std::getenv("BQ58_PACK_LOCAL_CANDIDATE");
  Require(root && selected && l0 && l1 && workers && bq58::pack_verify_consumed, "BQ58 pack local inputs missing");
  const std::string candidate(selected);
  Require((candidate!="P01" && candidate!="P04") || bq58::pack_p01, "BQ58 P01/P04 local test requires prepared pack scratch");
  Require(candidate=="P01" || candidate=="P04" || candidate=="P03" || candidate=="P05" || candidate=="P06", "BQ58 unknown pack candidate");
  const auto manifest=LoadFileManifest(input_root);std::ostringstream report;report<<std::setprecision(12)<<"{\"schema\":\"BQ58_PACK_LOCAL_V1\",\"candidate\":"<<Quote(candidate)<<",\"cells\":[";
  std::size_t cells=0;const bool saved_p01=bq58::pack_p01,saved_neon=bq58::pack_neon,saved_direct=bq58::pack_direct,
      saved_output=bq58::pack_direct_output,saved_scatter=bq58::pack_scatter_finite;
  struct RestoreFlags { bool p,n,d,o,s;~RestoreFlags(){bq58::pack_p01=p;bq58::pack_neon=n;bq58::pack_direct=d;bq58::pack_direct_output=o;bq58::pack_scatter_finite=s;} } restore{saved_p01,saved_neon,saved_direct,saved_output,saved_scatter};
  for(const std::string id:{std::string("L0_GDN_QKV"),std::string("L1_FFN_GATE"),std::string("L1_FFN_UP"),std::string("L1_FFN_DOWN")}) {
    auto* engine=id=="L0_GDN_QKV"?l0:l1;const auto& spec=adapter::projection_spec(id);
    const std::string logical=id=="L0_GDN_QKV"?"gdn.qkv":id=="L1_FFN_GATE"?"ffn.gate":id=="L1_FFN_UP"?"ffn.up":"ffn.down";
    const std::string rel="weights_fp16_bkn/"+id+".B_KN.f16le.bin";VerifyPackageFile(input_root,rel,manifest);
    auto full=adapter::load_weight(spec,input_root+"/"+rel,manifest.at(rel).sha);
    auto& shards=id=="L0_GDN_QKV"?engine->qkv_shards:engine->ffn_n_shards.at(id);
    const std::vector<int> bounds=id=="L0_GDN_QKV"?std::vector<int>{0,2048,4096,6144}:id=="L1_FFN_DOWN"?std::vector<int>{0,352,704,1024}:std::vector<int>{0,1184,2368,3584};
    for(std::size_t lane=0;lane<3;++lane){const std::size_t width=static_cast<std::size_t>(bounds[lane+1]-bounds[lane]);const auto& b=shards[lane]->weight().b_kn;
      std::vector<std::uint16_t> normal(static_cast<std::size_t>(spec.k)*width);
      for(int row=0;row<spec.k;++row)
        std::copy_n(full.b_kn.data()+static_cast<std::size_t>(row)*spec.n+bounds[lane],width,normal.data()+static_cast<std::size_t>(row)*width);
      const auto& normal_sha=id=="L0_GDN_QKV"?engine->qkv_normal_shard_sha[lane]:engine->ffn_n_shard_sha.at(id)[lane];
      Require(HashBufferSha256(normal.data(),normal.size()*sizeof(std::uint16_t))==normal_sha,"BQ58 normal B slice identity");
      Require(shards[lane]->native_b_layout() && b.size()*sizeof(std::uint16_t)==shards[lane]->io_attrs().front().B.size,"BQ58 native B size");
      std::vector<std::uint16_t> expected_native(b.size(),0);rknn_matmul_info info{};
      info.M=0;info.K=spec.k;info.N=static_cast<int>(width);info.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
      info.B_layout=RKNN_MM_LAYOUT_NATIVE;info.AC_layout=RKNN_MM_LAYOUT_NORM;
      info.B_quant_type=RKNN_QUANT_TYPE_PER_LAYER_SYM;info.AC_quant_type=RKNN_QUANT_TYPE_PER_LAYER_SYM;info.iommu_domain_id=1;
      const int conversion_rc=rknn_B_normal_layout_to_native_layout(normal.data(),expected_native.data(),spec.k,static_cast<int>(width),&info);
      Require(conversion_rc==RKNN_SUCC && expected_native==b,"BQ58 native B slice identity");
      shards[lane]->set_component_timing(true);
    }
    std::shared_ptr<b4::MatMulContext> single;
    std::unique_ptr<q4::PreparedLinear> local_single;
    if(candidate=="P03") {
      single=std::shared_ptr<b4::MatMulContext>(adapter::create_backend(std::move(full),"BQ58_PACK_LOCAL_"+id,{1,25},1,25).release());
      single->set_component_timing(true);q4::PreparedLinearRouteSpec p;p.active_m=25;p.algorithm=q4::LinearAlgorithm::kSingle;p.contexts={single};p.boundaries={0,spec.n};auto d=p;d.active_m=1;
      local_single.reset(new q4::PreparedLinear(id,spec.k,spec.n,std::move(p),std::move(d)));
    }
    q4::PreparedLinear* prepared=candidate=="P03"?local_single.get():engine->executor.prepared_linears().at(logical).get();
    for(const std::string prompt:{std::string("H04"),std::string("Q48")}) for(const std::string phase:{std::string("P25"),std::string("D25"),std::string("D39")}) {
      const std::size_t m=phase=="P25"?25u:1u;const std::string key=id+"_"+prompt+"_"+phase,base=std::string(root)+"/"+key;
      const std::string meta=ReadTextFile(base+".json");Require(JsonStringField(meta,"key")==key && JsonStringField(meta,"B_sha256")==manifest.at(rel).sha &&
        adapter::sha256_file(base+".A32.bin")==JsonStringField(meta,"A32_sha256") && adapter::sha256_file(base+".A16.bin")==JsonStringField(meta,"A16_sha256") &&
        adapter::sha256_file(base+".C.bin")==JsonStringField(meta,"C_sha256") &&
        adapter::sha256_file(base+".prebias.bin")==JsonStringField(meta,"prebias_sha256"),"BQ58 pack fixture identity");
      const auto a=ReadF32(base+".A32.bin");const auto a16=ReadBytes(base+".A16.bin");const auto golden=ReadBytes(base+".C.bin");const auto raw_c=ReadBytes(base+".prebias.bin");
      Require(a.size()==m*static_cast<std::size_t>(spec.k) && a16.size()==a.size()*2 && golden.size()==m*static_cast<std::size_t>(spec.n)*sizeof(float) && raw_c.size()==golden.size(),"BQ58 pack fixture shape");
      std::vector<float> baseline(m*spec.n),test(m*spec.n);std::ostringstream pairs;pairs<<'[';
      for(int iteration=0;iteration<12;++iteration) {double wall[2]{},shared_pack[2]{};b4::LinearTiming stats[2]{};
        for(int order=0;order<2;++order){const bool is_candidate=(order==0)==(iteration%2==1);
          bq58::pack_p01=(candidate=="P04") || (candidate=="P01" && is_candidate);
          bq58::pack_neon=candidate=="P04" && is_candidate;
          bq58::pack_direct=candidate=="P03" && is_candidate;
          bq58::pack_direct_output=candidate=="P05" && is_candidate;
          bq58::pack_scatter_finite=candidate=="P06" && is_candidate;
          auto& output=is_candidate?test:baseline;const auto start=Clock::now();prepared->Run(a.data(),m,output.data(),workers);wall[is_candidate]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();stats[is_candidate]=prepared->last_timing();shared_pack[is_candidate]=prepared->last_shared_pack_us();
          Require(prepared->last_guards_ok() && std::memcmp(output.data(),golden.data(),golden.size())==0,"BQ58 local full C/guard mismatch: "+key);
          if (candidate=="P04" && is_candidate) Require(prepared->last_shared_pack_used_neon(), "BQ58 P04 local NEON was not active");
          if(single){Require(single->last_a().size()>=a16.size()/2 && std::memcmp(single->last_a().data(),a16.data(),a16.size())==0 &&
                single->last_pre_bias().size()*sizeof(float)>=raw_c.size() && std::memcmp(single->last_pre_bias().data(),raw_c.data(),raw_c.size())==0,
                "BQ58 SINGLE actual A16/pre-bias C mismatch");}
          else for(std::size_t lane=0;lane<3;++lane) {
            const auto& child=shards[lane];const std::size_t width=static_cast<std::size_t>(bounds[lane+1]-bounds[lane]);
            Require(child->guards_ok(true) && child->last_a().size()>=a16.size()/2 && std::memcmp(child->last_a().data(),a16.data(),a16.size())==0 && child->last_pre_bias().size()>=m*width,"BQ58 N child A16/C unavailable");
            for (std::size_t row=0;row<m;++row)
              Require(std::memcmp(child->last_pre_bias().data()+row*width,raw_c.data()+(row*static_cast<std::size_t>(spec.n)+bounds[lane])*sizeof(float),width*sizeof(float))==0,"BQ58 N child pre-bias C mismatch");
          }
        }
        if(iteration>=2)pairs<<(iteration==2?"":",")<<"{\"order\":"<<Quote(iteration%2?"C_R":"R_C")<<",\"ref_wall_us\":"<<wall[0]<<",\"candidate_wall_us\":"<<wall[1]
          <<",\"ref_shared_cast_us\":"<<shared_pack[0]<<",\"candidate_shared_cast_us\":"<<shared_pack[1]
          <<",\"ref_pack_child_work_us\":"<<stats[0].pack_us<<",\"candidate_pack_child_work_us\":"<<stats[1].pack_us
          <<",\"ref_copy_child_work_us\":"<<stats[0].host_to_buffer_us<<",\"candidate_copy_child_work_us\":"<<stats[1].host_to_buffer_us
          <<",\"ref_sync_child_work_us\":"<<(stats[0].to_device_us+stats[0].from_device_us+stats[0].c_to_device_us)
          <<",\"candidate_sync_child_work_us\":"<<(stats[1].to_device_us+stats[1].from_device_us+stats[1].c_to_device_us)<<'}';
      }
      pairs<<']';report<<(cells++?",":"")<<"{\"key\":"<<Quote(key)<<",\"actual_a16_exact\":true,\"weight_slices_exact\":true,\"full_c_exact\":true,\"guards\":true,\"warmups\":2,\"pairs\":"<<pairs.str()<<'}';
    }
    if(single){local_single.reset();Require(single->close(),"BQ58 local SINGLE context close failed");single.reset();}
  }
  Require(cells==24,"BQ58 pack local expected 24 cells");report<<"],\"status\":\"LOCAL_EXACT_COMPLETE\"}";WriteText(output_root+"/BQ58_PACK_LOCAL_V1.json",report.str()+"\n");return report.str();
}

std::string RunQ57KLocal(const std::string& input_root,const std::string& output_root) {
  const char* ref_hq=std::getenv("BQ57_LOCAL_REF_HQ"); const char* ref_zh=std::getenv("BQ57_LOCAL_REF_ZH"); const char* ref_en=std::getenv("BQ57_LOCAL_REF_EN");
  Require(ref_hq && ref_zh && ref_en,"BQ57 local requires three fresh R348 capture roots");
  const FileMap files=LoadFileManifest(input_root); q4::FixedThreeWorkerExecutor workers;
  std::ostringstream report; report << "{\"schema\":\"BQ57_SPLITK_LOCAL_V1\",\"cells\":[";
  std::size_t cellcount=0,created=0,closed=0; const std::vector<int> nb{0,352,704,1024}, kb{0,1184,2368,3584};
  for (int layer:{1,12,23}) {
    const std::string id="L"+std::to_string(layer)+"_FFN_DOWN";const auto& spec=adapter::projection_spec(id);
    const std::string rel="weights_fp16_bkn/"+id+".B_KN.f16le.bin";VerifyPackageFile(input_root,rel,files);
    const auto full=adapter::load_weight(spec,input_root+"/"+rel,files.at(rel).sha); Require(full.b_kn.size()==3584u*1024u,"BQ57 local B size mismatch");
    const std::string bpath=output_root+"/k_local/"+id+".B16.bin";WriteOwnedBytes(bpath,full.b_kn.data(),full.b_kn.size()*sizeof(std::uint16_t));
    std::array<std::shared_ptr<b4::MatMulContext>,3> nc,kc;
    for (int lane=0;lane<3;++lane) {
      const std::size_t n0=nb[lane],nw=nb[lane+1]-nb[lane],k0=kb[lane],kw=kb[lane+1]-kb[lane];
      std::vector<std::uint16_t> bn(3584u*nw),bk(kw*1024u);
      for(std::size_t row=0;row<3584u;++row)std::copy(full.b_kn.begin()+row*1024+n0,full.b_kn.begin()+row*1024+n0+nw,bn.begin()+row*nw);
      std::copy(full.b_kn.begin()+k0*1024,full.b_kn.begin()+(k0+kw)*1024,bk.begin());
      nc[lane]=adapter::create_linear_child_backend(id+"_N"+std::to_string(lane),3584,static_cast<int>(nw),std::move(bn),"BQ57_LOCAL_N_"+id+"_"+std::to_string(lane),1<<lane,1,25,true);++created;
      kc[lane]=adapter::create_linear_child_backend(id+"_K"+std::to_string(lane),static_cast<int>(kw),1024,std::move(bk),"BQ57_LOCAL_K_"+id+"_"+std::to_string(lane),1<<lane,1,25,true);++created;
      nc[lane]->set_component_timing(true);kc[lane]->set_component_timing(true);
      Require(nc[lane]->native_conversion_rc()==0 && kc[lane]->native_conversion_rc()==0 && nc[lane]->b_consumed_bytes()==3584u*nw*2 && kc[lane]->b_consumed_bytes()==kw*1024u*2,"BQ57 local native owner certificate");
    }
    auto create=[&](q4::LinearAlgorithm algorithm,const std::array<std::shared_ptr<b4::MatMulContext>,3>& ctx,const std::vector<int>& bounds){
      q4::PreparedLinearRouteSpec p;p.active_m=25;p.algorithm=algorithm;p.contexts.assign(ctx.begin(),ctx.end());p.boundaries=bounds;
      auto d=p;d.active_m=1;return std::make_shared<q4::PreparedLinear>(id,3584,1024,std::move(p),std::move(d));};
    auto n=create(q4::LinearAlgorithm::kNSplit,nc,nb), k=create(q4::LinearAlgorithm::kSplitK,kc,kb);
    for(const std::string prompt:{std::string("H04"),std::string("Q48"),std::string("N56_ZH"),std::string("N56_EN")}) {
      const std::string key=id+"_"+prompt+"_P25";const char* ref=(prompt=="N56_ZH"?ref_zh:prompt=="N56_EN"?ref_en:ref_hq);
      const std::string src=std::string(ref)+"/"+key;const auto manifest_bytes=ReadBytes(src+".json");const std::string manifest(manifest_bytes.begin(),manifest_bytes.end());
      Require(JsonStringField(manifest,"key")==key && JsonStringField(manifest,"weight_sha256")==files.at(rel).sha &&
          adapter::sha256_file(src+".A32.bin")==JsonStringField(manifest,"A32_sha256") &&
          adapter::sha256_file(src+".A16.bin")==JsonStringField(manifest,"A16_sha256") &&
          adapter::sha256_file(src+".C.bin")==JsonStringField(manifest,"C_sha256"),"BQ57 local fixture identity mismatch");
      const auto a=ReadF32(src+".A32.bin");const auto a16=ReadBytes(src+".A16.bin");const auto reference=ReadBytes(src+".C.bin");
      Require(a.size()==25u*3584u && a16.size()==a.size()*2 && reference.size()==25u*1024u*4,"BQ57 local input shape");
      std::vector<float> no(25u*1024u),ko(25u*1024u),first_n,first_k;std::array<std::vector<float>,3> partial;
      std::ostringstream pairs;pairs<<'[';
      for(int it=0;it<12;++it) {
        const bool nfirst=(it%2==0); double times[2]{}; double runwork[2]{}; b4::LinearTiming work[2]{};
        for(int order=0;order<2;++order) {
          const bool is_n=(order==0)==nfirst;auto& prep=is_n?n:k;auto& out=is_n?no:ko;
          const auto begin=Clock::now();prep->Run(a.data(),25,out.data(),&workers);const auto end=Clock::now();
          times[is_n?0:1]=std::chrono::duration<double,std::micro>(end-begin).count();work[is_n?0:1]=prep->last_timing();runwork[is_n?0:1]=work[is_n?0:1].run_us;
          Require(prep->last_guards_ok() && prep->last_child_run_rcs().size()==3 && std::all_of(out.begin(),out.end(),[](float v){return std::isfinite(v);}),"BQ57 local run/guard/finite");
        }
        Require(std::memcmp(no.data(),reference.data(),reference.size())==0,"BQ57 local N differs from actual R348 control");
        for(int lane=0;lane<3;++lane) {
          const std::size_t k0=kb[lane],kw=kb[lane+1]-kb[lane];Require(nc[lane]->last_a().size()*2>=a16.size(),"BQ57 local N A16 size");
          Require(std::memcmp(nc[lane]->last_a().data(),a16.data(),a16.size())==0,"BQ57 local N A16 mismatch");
          for(std::size_t row=0;row<25;++row)Require(std::memcmp(kc[lane]->last_a().data()+row*kw,a16.data()+(row*3584+k0)*2,kw*2)==0,"BQ57 local K gather mismatch");
          const auto& part=kc[lane]->last_pre_bias();Require(part.size()>=25u*1024u,"BQ57 K partial missing");
          if(it==2)partial[lane].assign(part.begin(),part.begin()+25u*1024u);
          if(it>2)Require(std::memcmp(partial[lane].data(),part.data(),25u*1024u*4)==0,"BQ57 K partial instability");
        }
        if(it==2){first_n=no;first_k=ko;}if(it>2)Require(std::memcmp(first_n.data(),no.data(),no.size()*4)==0 && std::memcmp(first_k.data(),ko.data(),ko.size()*4)==0,"BQ57 local repeat unstable");
        if(it>=2)pairs<<(it==2?"":",")<<"{\"order\":"<<Quote(nfirst?"N_K":"K_N")<<",\"N_wall_us\":"<<times[0]<<",\"K_wall_us\":"<<times[1]<<",\"N_child_run_work_sum_us\":"<<runwork[0]<<",\"K_child_run_work_sum_us\":"<<runwork[1]
          <<",\"N_pack_work_sum_us\":"<<work[0].pack_us<<",\"K_pack_work_sum_us\":"<<work[1].pack_us
          <<",\"N_host_copy_work_sum_us\":"<<work[0].host_to_buffer_us<<",\"K_host_copy_work_sum_us\":"<<work[1].host_to_buffer_us
          <<",\"N_sync_work_sum_us\":"<<(work[0].to_device_us+work[0].c_to_device_us+work[0].from_device_us)
          <<",\"K_sync_work_sum_us\":"<<(work[1].to_device_us+work[1].c_to_device_us+work[1].from_device_us)
          <<",\"N_output_copy_work_sum_us\":"<<work[0].buffer_to_host_us<<",\"K_output_copy_work_sum_us\":"<<work[1].buffer_to_host_us
          <<",\"N_guard_work_sum_us\":"<<work[0].guard_us<<",\"K_guard_work_sum_us\":"<<work[1].guard_us<<'}';
      }
      pairs<<']';const std::string dst=output_root+"/k_local/"+key;
      WriteOwnedBytes(dst+".A16.bin",a16.data(),a16.size());WriteOwnedBytes(dst+".N.bin",first_n.data(),first_n.size()*4);WriteOwnedBytes(dst+".K.bin",first_k.data(),first_k.size()*4);
      for(int lane=0;lane<3;++lane)WriteOwnedBytes(dst+".partial"+std::to_string(lane)+".bin",partial[lane].data(),partial[lane].size()*4);
      report<<(cellcount++?",":"")<<"{\"key\":"<<Quote(key)<<",\"input_weight_exact\":true,\"candidate_repeat_exact\":true,\"warmups\":2,\"pairs\":"<<pairs.str()<<'}';
    }
    n.reset();k.reset();for(int lane=0;lane<3;++lane){if(nc[lane]->close())++closed;if(kc[lane]->close())++closed;nc[lane].reset();kc[lane].reset();}
  }
  workers.Close();Require(cellcount==12 && created==18 && closed==18,"BQ57 local cells or owner close count");
  report<<"],\"contexts_created\":"<<created<<",\"contexts_closed\":"<<closed<<",\"status\":\"LOCAL_COMPLETE_PENDING_FP64\"}";
  WriteText(output_root+"/BQ57_K_LOCAL_V1.json",report.str()+"\n");return report.str();
}

std::string RunFfnLocalTestImpl(const std::string& input_root, const std::string& output_root,
                               MatmulEngine* layer1_engine,
                               q4::FixedThreeWorkerExecutor* workers,
                               const std::string& projection) {
  Require(layer1_engine != nullptr && workers != nullptr,
          "BQ55 FFN local test requires layer1 Engine and its fixed worker pool");
  const auto projection_info = std::map<std::string, std::pair<std::string, std::string>>{
      {"GATE", {"ffn.gate", "L1_FFN_GATE"}},
      {"UP", {"ffn.up", "L1_FFN_UP"}},
      {"DOWN", {"ffn.down", "L1_FFN_DOWN"}}};
  const auto projection_it = projection_info.find(projection);
  Require(projection_it != projection_info.end(), "BQ55 FFN projection must be GATE, UP or DOWN");
  const std::string& logical_name = projection_it->second.first;
  const std::string& projection_id = projection_it->second.second;
  const char* fixture_env = std::getenv("BQ55_FFN_FIXTURE_ROOT");
  Require(fixture_env != nullptr && fixture_env[0] != '\0',
          "BQ55_FFN_FIXTURE_ROOT is required for finite local projection tests");
  const std::string fixture_root(fixture_env);
  MakeDir(output_root);
  const std::size_t rss_before_kib = CurrentRssKiB();
  const std::size_t fd_before = CountFds();
  const FileMap package_files = LoadFileManifest(input_root);
  const adapter::ProjectionSpec& spec = adapter::projection_spec(projection_id);
  const std::string weight_rel = "weights_fp16_bkn/" + projection_id + ".B_KN.f16le.bin";
  VerifyPackageFile(input_root, weight_rel, package_files);
  const b4::LinearWeight parent_weight = adapter::load_weight(
      spec, input_root + "/" + weight_rel, package_files.at(weight_rel).sha);
  const auto parent_it = layer1_engine->executor.contexts().find(logical_name);
  Require(parent_it != layer1_engine->executor.contexts().end() && parent_it->second &&
              parent_it->second->weight().spec.name == projection_id &&
              parent_it->second->weight().b_kn == parent_weight.b_kn &&
              parent_weight.spec.k == spec.k && parent_weight.spec.n == spec.n,
          "BQ55 FFN parent context is not bound to this layer/projection's own B weight");
  const std::size_t k = static_cast<std::size_t>(spec.k);
  const std::size_t n = static_cast<std::size_t>(spec.n);
  const std::vector<int> n_boundaries = projection == "DOWN"
      ? std::vector<int>{0, 352, 704, 1024} : std::vector<int>{0, 1184, 2368, 3584};
  const std::vector<int> k_boundaries = projection == "DOWN"
      ? std::vector<int>{0, 1184, 2368, 3584} : std::vector<int>{0, 352, 704, 1024};
  const std::array<std::pair<const char*, std::size_t>, 3> fixture_phases{{
      {"P25", 0}, {"D25", 25}, {"D39", 39}}};
  std::vector<FfnFixture> fixtures;
  fixtures.reserve(fixture_phases.size());
  const std::string progress_path = output_root + "/BQ55_FFN_LOCAL_PROGRESS.jsonl";
  WriteText(progress_path, "{\"event\":\"START\",\"projection\":\"" + projection_id +
      "\",\"parent_weight_sha256\":" + Quote(package_files.at(weight_rel).sha) + "}\n");
  for (const auto& phase : fixture_phases) {
    FfnFixture fixture;
    fixture.phase = phase.first;
    fixture.position = phase.second;
    fixture.m = phase.first == std::string("P25") ? 25u : 1u;
    fixture.key = "L1_FFN_" + projection + "_H04_" + phase.first;
    const std::string prefix = fixture_root + "/" + fixture.key;
    const std::string a32_path = prefix + ".A32.f32le.bin";
    const std::string a16_path = prefix + ".A16_consumed.f16le.bin";
    const std::string c_path = prefix + ".C.f32le.bin";
    const std::string manifest_path = prefix + ".fixture.json";
    const std::string manifest_bytes = [&]() {
      const std::vector<std::uint8_t> bytes = ReadBytes(manifest_path);
      return std::string(bytes.begin(), bytes.end());
    }();
    Require(JsonStringField(manifest_bytes, "key") == fixture.key &&
                JsonStringField(manifest_bytes, "projection_id") == projection_id &&
                JsonStringField(manifest_bytes, "prompt_case") == "H04" &&
                JsonStringField(manifest_bytes, "phase") == fixture.phase,
            "BQ55 FFN fixture manifest identity mismatch: " + fixture.key);
    fixture.a32_sha = adapter::sha256_file(a32_path);
    fixture.a16_sha = adapter::sha256_file(a16_path);
    fixture.c_sha = adapter::sha256_file(c_path);
    Require(fixture.a32_sha == JsonStringField(manifest_bytes, "A32_sha256") &&
                fixture.a16_sha == JsonStringField(manifest_bytes, "A16_consumed_sha256") &&
                fixture.c_sha == JsonStringField(manifest_bytes, "C_sha256") &&
                JsonStringField(manifest_bytes, "B_KN_sha256") == package_files.at(weight_rel).sha,
            "BQ55 FFN fixture bytes or parent weight SHA mismatch: " + fixture.key);
    const std::string fixture_b_path = fixture_root + "/L1_FFN_" + projection + ".B_KN.f16le.bin";
    Require(adapter::sha256_file(fixture_b_path) == package_files.at(weight_rel).sha,
            "BQ55 FFN fixture B does not match the source package: " + fixture.key);
    const std::vector<std::uint8_t> fixture_b = ReadBytes(fixture_b_path);
    Require(fixture_b.size() == parent_weight.b_kn.size() * sizeof(std::uint16_t) &&
                std::memcmp(fixture_b.data(), parent_weight.b_kn.data(), fixture_b.size()) == 0,
            "BQ55 FFN fixture B bytes differ from the actual per-layer model weight");
    fixture.a32 = ReadF32(a32_path);
    const std::vector<std::uint8_t> a16_bytes = ReadBytes(a16_path);
    const std::vector<std::uint8_t> c_bytes = ReadBytes(c_path);
    Require(fixture.a32.size() == fixture.m * k &&
                a16_bytes.size() == fixture.m * k * sizeof(std::uint16_t) &&
                c_bytes.size() == fixture.m * n * sizeof(float),
            "BQ55 FFN fixture active byte count mismatch: " + fixture.key);
    fixture.a16.resize(a16_bytes.size() / sizeof(std::uint16_t));
    std::memcpy(fixture.a16.data(), a16_bytes.data(), a16_bytes.size());
    std::vector<std::uint16_t> repacked(fixture.a32.size());
    for (std::size_t i = 0; i < repacked.size(); ++i) repacked[i] = b3::float_to_half(fixture.a32[i]);
    Require(std::memcmp(repacked.data(), fixture.a16.data(), a16_bytes.size()) == 0,
            "BQ55 FFN fixture consumed A16 differs from FP32 source repack: " + fixture.key);
    fixture.expected_c.resize(c_bytes.size() / sizeof(float));
    std::memcpy(fixture.expected_c.data(), c_bytes.data(), c_bytes.size());
    Require(std::all_of(fixture.expected_c.begin(), fixture.expected_c.end(),
                [](float value) { return std::isfinite(value); }),
            "BQ55 FFN fixture reference C is nonfinite: " + fixture.key);
    AppendOwnedText(progress_path, "{\"event\":\"FIXTURE_PREFLIGHT_PASS\",\"key\":" +
        Quote(fixture.key) + ",\"A16_active_bytes\":" +
        std::to_string(fixture.a16.size() * sizeof(std::uint16_t)) +
        ",\"source_B_sha256\":" + Quote(package_files.at(weight_rel).sha) + "}\n");
    fixtures.push_back(std::move(fixture));
  }

  const std::uint64_t owner_baseline = g_init_context_count;
  Require(owner_baseline == 204,
          "Q5-5 FFN local must retain the accepted 204-context X background");
  std::shared_ptr<b4::MatMulContext> native_single = adapter::create_linear_child_backend(
      projection_id + "_Q55_SINGLE_NATIVE", spec.k, spec.n, parent_weight.b_kn,
      "BQ55_FFN_LOCAL." + projection + ".SINGLE_NATIVE", 1, 1, 25, true);
  std::array<std::shared_ptr<b4::MatMulContext>, 3> n_contexts;
  std::array<std::shared_ptr<b4::MatMulContext>, 3> k_contexts;
  const auto slice_n = [&](std::size_t lane) {
    const std::size_t n0 = static_cast<std::size_t>(n_boundaries[lane]);
    const std::size_t child_n = static_cast<std::size_t>(n_boundaries[lane + 1] - n_boundaries[lane]);
    std::vector<std::uint16_t> child_b(k * child_n);
    for (std::size_t row = 0; row < k; ++row)
      std::copy(parent_weight.b_kn.begin() + static_cast<std::ptrdiff_t>(row * n + n0),
                parent_weight.b_kn.begin() + static_cast<std::ptrdiff_t>(row * n + n0 + child_n),
                child_b.begin() + static_cast<std::ptrdiff_t>(row * child_n));
    return child_b;
  };
  const auto slice_k = [&](std::size_t lane) {
    const std::size_t k0 = static_cast<std::size_t>(k_boundaries[lane]);
    const std::size_t child_k = static_cast<std::size_t>(k_boundaries[lane + 1] - k_boundaries[lane]);
    std::vector<std::uint16_t> child_b(child_k * n);
    std::copy(parent_weight.b_kn.begin() + static_cast<std::ptrdiff_t>(k0 * n),
              parent_weight.b_kn.begin() + static_cast<std::ptrdiff_t>((k0 + child_k) * n),
              child_b.begin());
    return child_b;
  };
  std::array<std::string, 3> n_source_shas{}, k_source_shas{};
  for (std::size_t lane = 0; lane < 3; ++lane) {
    std::vector<std::uint16_t> n_b = slice_n(lane);
    n_source_shas[lane] = HashBufferSha256(n_b.data(), n_b.size() * sizeof(std::uint16_t));
    const std::size_t child_n = static_cast<std::size_t>(n_boundaries[lane + 1] - n_boundaries[lane]);
    n_contexts[lane] = adapter::create_linear_child_backend(
        projection_id + "_Q55_N" + std::to_string(lane), spec.k, static_cast<int>(child_n),
        std::move(n_b), "BQ55_FFN_LOCAL." + projection + ".N_SPLIT.L" + std::to_string(lane),
        static_cast<int>(1u << lane), 1, 25, true);
    std::vector<std::uint16_t> k_b = slice_k(lane);
    k_source_shas[lane] = HashBufferSha256(k_b.data(), k_b.size() * sizeof(std::uint16_t));
    const std::size_t child_k = static_cast<std::size_t>(k_boundaries[lane + 1] - k_boundaries[lane]);
    k_contexts[lane] = adapter::create_linear_child_backend(
        projection_id + "_Q55_K" + std::to_string(lane), static_cast<int>(child_k), spec.n,
        std::move(k_b), "BQ55_FFN_LOCAL." + projection + ".SPLIT_K.L" + std::to_string(lane),
        static_cast<int>(1u << lane), 1, 25, true);
  }
  const auto make_prepared = [&](q4::LinearAlgorithm algorithm,
                                 const std::array<std::shared_ptr<b4::MatMulContext>, 3>& contexts,
                                 const std::vector<int>& boundaries) {
    q4::PreparedLinearRouteSpec p; p.active_m = 25; p.algorithm = algorithm;
    p.contexts.assign(contexts.begin(), contexts.end()); p.boundaries = boundaries;
    q4::PreparedLinearRouteSpec d = p; d.active_m = 1;
    return std::make_shared<q4::PreparedLinear>(projection_id, spec.k, spec.n,
                                                 std::move(p), std::move(d));
  };
  auto prepared_n = make_prepared(q4::LinearAlgorithm::kNSplit, n_contexts, n_boundaries);
  auto prepared_k = make_prepared(q4::LinearAlgorithm::kSplitK, k_contexts, k_boundaries);
  const std::size_t rss_after_create_kib = CurrentRssKiB();
  const std::size_t fd_after_create = CountFds();
  const std::array<std::string, 4> modes{{"SINGLE_NORMAL", "SINGLE_NATIVE", "N_SPLIT_NATIVE", "SPLIT_K_NATIVE"}};
  struct Accum {
    std::vector<double> samples;
    bool a16_equal = true;
    bool c_equal = true;
    bool finite = true;
    bool guards = true;
    std::string metrics = "null";
  };
  std::vector<std::string> cell_rows;
  std::array<bool, 4> candidate_a16{{true, true, true, true}};
  std::array<bool, 4> candidate_c{{true, true, true, true}};
  std::array<bool, 4> candidate_finite{{true, true, true, true}};
  std::array<bool, 4> candidate_guards{{true, true, true, true}};
  std::size_t total_matmul_calls = 0;
  for (const FfnFixture& fixture : fixtures) {
    std::array<Accum, 4> accum;
    std::array<std::vector<float>, 4> outputs;
    for (auto& output : outputs) output.resize(fixture.m * n);
    std::array<double, 4> shape_switch_us{};
    std::ostringstream order;
    order << '[';
    bool first_recorded = true;
    const auto selected_contexts = [&](std::size_t mode_index) {
      std::vector<b4::MatMulContext*> result;
      if (mode_index == 0) result.push_back(parent_it->second.get());
      else if (mode_index == 1) result.push_back(native_single.get());
      else {
        const auto& refs = mode_index == 2 ? n_contexts : k_contexts;
        for (const auto& context : refs) result.push_back(context.get());
      }
      return result;
    };
    const auto prepare_shape = [&](std::size_t mode_index) {
      const std::vector<b4::MatMulContext*> contexts = selected_contexts(mode_index);
      for (b4::MatMulContext* context : contexts) {
        context->set_m(static_cast<int>(fixture.m));
        shape_switch_us[mode_index] += context->last_switch_us();
      }
    };
    const auto api_json = [&](std::size_t mode_index) {
      std::ostringstream row;
      row << '[';
      const std::vector<b4::MatMulContext*> contexts = selected_contexts(mode_index);
      for (std::size_t i = 0; i < contexts.size(); ++i) {
        const b4::MatMulContext& context = *contexts[i];
        row << (i ? "," : "") << "{\"context_id\":"
            << static_cast<std::uint64_t>(context.context_id())
            << ",\"core_mask\":" << context.core_mask()
            << ",\"native_conversion_rc\":" << context.native_conversion_rc()
            << ",\"last_A_to_device_rc\":" << context.last_a_to_device_rc()
            << ",\"last_C_to_device_rc\":" << context.last_c_to_device_rc()
            << ",\"last_C_to_device_attempted\":" <<
                (context.last_c_to_device_attempted() ? "true" : "false")
            << ",\"last_run_rc\":" << context.last_run_rc()
            << ",\"last_C_from_device_rc\":" << context.last_c_from_device_rc()
            << ",\"guard_ok\":" << (context.guards_ok(true) ? "true" : "false")
            << ",\"B_consumed_bytes\":" << context.b_consumed_bytes() << '}';
      }
      row << ']';
      return row.str();
    };
    const auto execute = [&](std::size_t mode_index, std::vector<float>* output) {
      if (mode_index == 0) {
        parent_it->second->linear(fixture.a32.data(), output->data(), output->size(), true);
        ++total_matmul_calls;
      } else if (mode_index == 1) {
        native_single->linear(fixture.a32.data(), output->data(), output->size(), true);
        ++total_matmul_calls;
      } else if (mode_index == 2) {
        prepared_n->Run(fixture.a32.data(), fixture.m, output->data(), workers);
        total_matmul_calls += 3;
      } else {
        prepared_k->Run(fixture.a32.data(), fixture.m, output->data(), workers);
        total_matmul_calls += 3;
      }
    };
    for (int iteration = 0; iteration < 12; ++iteration) {
      if (iteration >= 2) {
        if (!first_recorded) order << ',';
        first_recorded = false;
        order << '[';
      }
      for (std::size_t order_index = 0; order_index < modes.size(); ++order_index) {
        const std::size_t mode_index = iteration % 2 == 0 ? order_index : modes.size() - 1u - order_index;
        prepare_shape(mode_index);
        std::vector<float>& output = outputs[mode_index];
        const auto started = Clock::now();
        bool finite = false;
        bool executed = false;
        try {
          execute(mode_index, &output);
          executed = true;
          finite = std::all_of(output.begin(), output.end(),
              [](float value) { return std::isfinite(value); });
          if (!finite)
            throw std::runtime_error("FFN local candidate returned nonfinite full C: " + modes[mode_index]);
        } catch (const std::exception& error) {
          const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
          std::string failed_output_path;
          if (executed && !finite && output.size() == fixture.m * n) {
            failed_output_path = output_root + "/failed_" + fixture.key + "_" + modes[mode_index] +
                "_iter" + std::to_string(iteration) + ".C.f32le.bin";
            WriteBytes(failed_output_path, output.data(), output.size() * sizeof(float));
          }
          AppendOwnedText(progress_path, "{\"event\":\"CELL_ATTEMPT_FAILED\",\"fixture\":" +
              Quote(fixture.key) + ",\"mode\":" + Quote(modes[mode_index]) +
              ",\"iteration\":" + std::to_string(iteration) + ",\"elapsed_us\":" +
              std::to_string(elapsed) + ",\"error\":" + Quote(error.what()) +
              ",\"failed_output_path\":" + (failed_output_path.empty() ? "null" : Quote(failed_output_path)) +
              ",\"failed_output_sha256\":" +
              (failed_output_path.empty() ? "null" : Quote(adapter::sha256_file(failed_output_path))) +
              ",\"context_api_status\":" + api_json(mode_index) + "}\n");
          throw;
        }
        const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
        if (iteration >= 2) {
          accum[mode_index].samples.push_back(elapsed);
          if (order_index) order << ',';
          order << Quote(modes[mode_index]);
        }
        const std::size_t active_a_bytes = fixture.m * k * sizeof(std::uint16_t);
        const bool active_a_bytes_valid = fixture.a16.size() * sizeof(std::uint16_t) == active_a_bytes;
        const auto active_a_equal = [&](const b4::MatMulContext& context,
                                        const std::vector<std::uint16_t>& expected) {
          return context.last_a().size() * sizeof(std::uint16_t) >= expected.size() * sizeof(std::uint16_t) &&
              std::memcmp(context.last_a().data(), expected.data(), expected.size() * sizeof(std::uint16_t)) == 0;
        };
        bool a16_equal = true;
        if (mode_index < 2) a16_equal = active_a_bytes_valid &&
            active_a_equal(*selected_contexts(mode_index).front(), fixture.a16);
        else if (mode_index == 2) {
          for (std::size_t lane = 0; lane < 3; ++lane)
            a16_equal = a16_equal && active_a_bytes_valid &&
                active_a_equal(*n_contexts[lane], fixture.a16);
        } else {
          a16_equal = active_a_bytes_valid;
          for (std::size_t lane = 0; lane < 3; ++lane) {
            const std::size_t k0 = static_cast<std::size_t>(k_boundaries[lane]);
            const std::size_t child_k = static_cast<std::size_t>(k_boundaries[lane + 1] - k_boundaries[lane]);
            std::vector<std::uint16_t> expected(fixture.m * child_k);
            for (std::size_t row = 0; row < fixture.m; ++row)
              std::copy(fixture.a16.begin() + static_cast<std::ptrdiff_t>(row * k + k0),
                        fixture.a16.begin() + static_cast<std::ptrdiff_t>(row * k + k0 + child_k),
                        expected.begin() + static_cast<std::ptrdiff_t>(row * child_k));
            a16_equal = a16_equal && active_a_equal(*k_contexts[lane], expected);
          }
        }
        bool c_equal = output.size() == fixture.expected_c.size() &&
            std::memcmp(output.data(), fixture.expected_c.data(), output.size() * sizeof(float)) == 0;
        bool reconstruction_equal = true;
        if (mode_index == 2) {
          for (std::size_t lane = 0; lane < 3; ++lane) {
            const std::size_t n0 = static_cast<std::size_t>(n_boundaries[lane]);
            const std::size_t child_n = static_cast<std::size_t>(n_boundaries[lane + 1] - n_boundaries[lane]);
            const std::vector<float>& child_c = n_contexts[lane]->last_pre_bias();
            if (child_c.size() < fixture.m * child_n) { reconstruction_equal = false; continue; }
            for (std::size_t row = 0; row < fixture.m; ++row) {
              const std::size_t output_base = row * n + n0;
              const std::size_t child_base = row * child_n;
              if (std::memcmp(child_c.data() + child_base,
                              fixture.expected_c.data() + output_base,
                              child_n * sizeof(float)) != 0 ||
                  std::memcmp(output.data() + output_base, child_c.data() + child_base,
                              child_n * sizeof(float)) != 0) reconstruction_equal = false;
            }
          }
          c_equal = c_equal && reconstruction_equal;
        } else if (mode_index == 3) {
          const bool partials_ready = k_contexts[0]->last_pre_bias().size() >= fixture.m * n &&
              k_contexts[1]->last_pre_bias().size() >= fixture.m * n &&
              k_contexts[2]->last_pre_bias().size() >= fixture.m * n;
          reconstruction_equal = partials_ready;
          for (std::size_t i = 0; i < fixture.m * n; ++i) {
            if (!partials_ready) break;
            const float p0 = k_contexts[0]->last_pre_bias()[i];
            const float p1 = k_contexts[1]->last_pre_bias()[i];
            const float p2 = k_contexts[2]->last_pre_bias()[i];
            const float reduced = (p0 + p1) + p2;
            if (std::memcmp(&reduced, output.data() + i, sizeof(float)) != 0) reconstruction_equal = false;
          }
          c_equal = c_equal && reconstruction_equal;
        }
        const std::string metrics_json = LinearDifferenceJson(fixture.expected_c, output);
        bool guards = true;
        for (b4::MatMulContext* context : selected_contexts(mode_index))
          guards = guards && context->guards_ok(true) && context->last_run_rc() == 0 &&
              context->last_a_to_device_rc() == 0 && context->last_c_from_device_rc() == 0 &&
              (!context->last_c_to_device_attempted() || context->last_c_to_device_rc() == 0);
        accum[mode_index].a16_equal = accum[mode_index].a16_equal && a16_equal;
        accum[mode_index].c_equal = accum[mode_index].c_equal && c_equal;
        accum[mode_index].finite = accum[mode_index].finite && finite;
        accum[mode_index].guards = accum[mode_index].guards && guards;
        accum[mode_index].metrics = metrics_json;
        const std::string attempt = "{\"event\":\"CELL_ATTEMPT_COMPLETE\",\"fixture\":" +
            Quote(fixture.key) + ",\"mode\":" + Quote(modes[mode_index]) +
            ",\"iteration\":" + std::to_string(iteration) + ",\"warmup\":" +
            (iteration < 2 ? "true" : "false") + ",\"elapsed_us\":" + std::to_string(elapsed) +
            ",\"active_A16_equal\":" + (a16_equal ? "true" : "false") +
            ",\"full_C_equal\":" + (c_equal ? "true" : "false") +
            ",\"reconstruction_equal\":" + (reconstruction_equal ? "true" : "false") +
            ",\"finite\":" + (finite ? "true" : "false") +
            ",\"guards_and_run_rc\":" + (guards ? "true" : "false") +
            ",\"C_difference\":" + metrics_json + ",\"context_api_status\":" +
            api_json(mode_index) + "}";
        AppendOwnedText(progress_path, attempt + "\n");
      }
      if (iteration >= 2) order << ']';
    }
    if (!first_recorded) order << ']';
    for (std::size_t mode_index = 0; mode_index < modes.size(); ++mode_index) {
      Accum& result = accum[mode_index];
      candidate_a16[mode_index] = candidate_a16[mode_index] && result.a16_equal;
      candidate_c[mode_index] = candidate_c[mode_index] && result.c_equal;
      candidate_finite[mode_index] = candidate_finite[mode_index] && result.finite;
      candidate_guards[mode_index] = candidate_guards[mode_index] && result.guards;
      const std::vector<b4::MatMulContext*> contexts = selected_contexts(mode_index);
      std::ostringstream cell;
      cell << std::setprecision(12) << "{\"fixture\":" << Quote(fixture.key)
          << ",\"phase\":" << Quote(fixture.phase) << ",\"position\":" << fixture.position
          << ",\"M\":" << fixture.m << ",\"projection_id\":" << Quote(projection_id)
          << ",\"parent_weight_sha256\":" << Quote(package_files.at(weight_rel).sha)
          << ",\"A32_sha256\":" << Quote(fixture.a32_sha)
          << ",\"A16_consumed_sha256\":" << Quote(fixture.a16_sha)
          << ",\"reference_C_sha256\":" << Quote(fixture.c_sha)
          << ",\"mode\":" << Quote(modes[mode_index]) << ",\"warmups\":2,\"recorded_rounds\":10"
          << ",\"shape_switch_us_separate\":" << shape_switch_us[mode_index]
          << ",\"active_A16_bytes\":" << fixture.a16.size() * sizeof(std::uint16_t)
          << ",\"active_A16_equal\":" << (result.a16_equal ? "true" : "false")
          << ",\"full_C_equal\":" << (result.c_equal ? "true" : "false")
          << ",\"finite\":" << (result.finite ? "true" : "false")
          << ",\"guards_and_run_rc\":" << (result.guards ? "true" : "false")
          << ",\"C_difference\":" << result.metrics << ",\"complete_projection_us\":[";
      for (std::size_t i = 0; i < result.samples.size(); ++i) cell << (i ? "," : "") << result.samples[i];
      cell << "],\"recorded_mode_order\":" << order.str() << ",\"context_metadata\":[";
      for (std::size_t i = 0; i < contexts.size(); ++i) {
        const b4::MatMulContext& context = *contexts[i];
        const b4::ColdTiming& cold = context.cold();
        const auto& b_attr = context.io_attrs().front().B;
        cell << (i ? "," : "") << "{\"context_id\":"
            << static_cast<std::uint64_t>(context.context_id())
            << ",\"core_mask\":" << context.core_mask()
            << ",\"domain\":" << context.iommu_domain_id()
            << ",\"capacity_M\":" << context.storage_m_capacity()
            << ",\"native_B\":" << (context.native_b_layout() ? "true" : "false")
            << ",\"B_consumed_bytes\":" << context.b_consumed_bytes()
            << ",\"B_attr\":{\"n_dims\":" << b_attr.n_dims << ",\"dims\":["
            << b_attr.dims[0] << ',' << b_attr.dims[1] << ',' << b_attr.dims[2] << ',' << b_attr.dims[3]
            << "],\"type\":" << static_cast<int>(b_attr.type) << ",\"size\":" << b_attr.size << '}'
            << ",\"native_conversion_rc\":" << context.native_conversion_rc()
            << ",\"native_B_sha256\":" << Quote(HashBufferSha256(
                context.weight().b_kn.data(), context.weight().b_kn.size() * sizeof(std::uint16_t)))
            << ",\"cold_us\":{\"create\":" << cold.create_us
            << ",\"buffer_allocate\":" << cold.buffer_allocate_us
            << ",\"weight_bind\":" << cold.weight_bind_us
            << ",\"weight_upload\":" << cold.weight_upload_us
            << ",\"shape_AC_bind\":" << cold.ac_bind_us << "}}";
      }
      cell << "],\"source_B_slice_sha256\":[";
      if (mode_index == 2) {
        for (std::size_t lane = 0; lane < 3; ++lane)
          cell << (lane ? "," : "") << Quote(n_source_shas[lane]);
      } else if (mode_index == 3) {
        for (std::size_t lane = 0; lane < 3; ++lane)
          cell << (lane ? "," : "") << Quote(k_source_shas[lane]);
      } else {
        cell << Quote(package_files.at(weight_rel).sha);
      }
      cell << "]}";
      cell_rows.push_back(cell.str());
      AppendOwnedText(progress_path, "{\"event\":\"CELL_COMPLETED\",\"fixture\":" +
          Quote(fixture.key) + ",\"mode\":" + Quote(modes[mode_index]) +
          ",\"cell\":" + cell.str() + "}\n");
    }
  }
  Require(total_matmul_calls == 288 && cell_rows.size() == 12,
          "BQ55 FFN local fixed matrix call/cell count mismatch");
  prepared_n.reset();
  prepared_k.reset();
  std::size_t close_count = 0, close_success = 0;
  const auto close_shared = [&](std::shared_ptr<b4::MatMulContext>* context) {
    if (*context) {
      ++close_count;
      if ((*context)->close()) ++close_success;
      context->reset();
    }
  };
  close_shared(&native_single);
  for (auto& context : n_contexts) close_shared(&context);
  for (auto& context : k_contexts) close_shared(&context);
  const std::size_t rss_after_close_kib = CurrentRssKiB();
  const std::size_t fd_after_close = CountFds();
  std::ostringstream candidates;
  candidates << '[';
  for (std::size_t i = 0; i < modes.size(); ++i) {
    candidates << (i ? "," : "") << "{\"mode\":" << Quote(modes[i])
        << ",\"all_A16_equal\":" << (candidate_a16[i] ? "true" : "false")
        << ",\"all_full_C_equal\":" << (candidate_c[i] ? "true" : "false")
        << ",\"all_finite\":" << (candidate_finite[i] ? "true" : "false")
        << ",\"all_guards_and_run_rc_ok\":" << (candidate_guards[i] ? "true" : "false")
        << ",\"eligible_for_exact_quality_gate\":" <<
            ((candidate_a16[i] && candidate_c[i] && candidate_finite[i] && candidate_guards[i])
                 ? "true" : "false") << '}';
  }
  candidates << ']';
  std::ostringstream cells;
  cells << '[';
  for (std::size_t i = 0; i < cell_rows.size(); ++i) cells << (i ? "," : "") << cell_rows[i];
  cells << ']';
  const bool owners_closed = close_count == 7 && close_success == 7;
  const std::string status = owners_closed ? "LOCAL_MATRIX_COMPLETE" : "RESOURCE_CLOSE_FAILURE";
  const std::string report = "{\"schema\":\"BQ55_FFN_LOCAL_RESULT_V01\",\"status\":" +
      Quote(status) + ",\"projection\":" + Quote(projection_id) +
      ",\"logical_projection\":" + Quote(logical_name) +
      ",\"parent_weight_sha256\":" + Quote(package_files.at(weight_rel).sha) +
      ",\"K\":" + std::to_string(k) + ",\"N\":" + std::to_string(n) +
      ",\"phase_fixtures\":3,\"cell_count\":12,\"warmups_per_cell\":2,\"recorded_per_cell\":10," +
      "\"actual_matmul_run_calls\":" + std::to_string(total_matmul_calls) +
      ",\"expected_matmul_run_calls\":288,\"baseline_engine_contexts\":" +
      std::to_string(owner_baseline) + ",\"physical_matmul_contexts_with_background\":" +
      std::to_string(owner_baseline + 7u) + "," +
      "\"extra_contexts\":7,\"extra_context_close_count\":" + std::to_string(close_count) +
      ",\"extra_context_close_success\":" + std::to_string(close_success) +
      ",\"owners_closed_exactly_once\":" + (owners_closed ? "true" : "false") +
      ",\"resource_snapshot\":{\"rss_before_kib\":" + std::to_string(rss_before_kib) +
      ",\"rss_after_create_kib\":" + std::to_string(rss_after_create_kib) +
      ",\"rss_after_close_kib\":" + std::to_string(rss_after_close_kib) +
      ",\"fd_before\":" + std::to_string(fd_before) + ",\"fd_after_create\":" +
      std::to_string(fd_after_create) + ",\"fd_after_close\":" + std::to_string(fd_after_close) +
      "},\"candidate_summary\":" + candidates.str() + ",\"cells\":" + cells.str() + '}';
  WriteText(output_root + "/BQ55_FFN_LOCAL_RESULT.json", report + "\n");
  AppendOwnedText(progress_path, "{\"event\":\"COMPLETE\",\"cell_count\":12,\"actual_matmul_run_calls\":288,\"status\":" +
      Quote(status) + "}\n");
  return report;
}

std::string RunFfnLocalTest(const std::string& input_root, const std::string& output_root,
                            MatmulEngine* layer1_engine,
                            q4::FixedThreeWorkerExecutor* workers,
                            const std::string& projection) {
  try {
    return RunFfnLocalTestImpl(input_root, output_root, layer1_engine, workers, projection);
  } catch (const std::exception& error) {
    try {
      WriteText(output_root + "/BQ55_FFN_LOCAL_FAILURE.json",
          "{\"schema\":\"BQ55_FFN_LOCAL_FAILURE_V01\",\"projection\":" +
          Quote(projection) + ",\"error\":" + Quote(error.what()) +
          ",\"diagnostic_context_cleanup\":\"shared MatMulContext owners release after stack unwind\"}\n");
      const std::string progress = output_root + "/BQ55_FFN_LOCAL_PROGRESS.jsonl";
      std::ifstream existing(progress.c_str(), std::ios::binary);
      if (existing.good()) AppendOwnedText(progress, "{\"event\":\"FAILURE\",\"error\":" +
          Quote(error.what()) + "}\n");
    } catch (...) {
      std::fprintf(stderr, "BQ55_FFN_LOCAL_FAILURE_PERSIST_FAILED projection=%s error=%s\n",
                   projection.c_str(), error.what());
    }
    throw;
  }
}

std::string SnapshotDifference(const state::StateSnapshot& left, const state::StateSnapshot& right,
                               bool compare_generation) {
  if (left.committed_tokens != right.committed_tokens) return "committed_tokens";
  if (left.active_layers != right.active_layers) return "active_layers";
  if (compare_generation && left.generation != right.generation) return "generation";
  if (left.layers.size() != right.layers.size()) return "layer_count";
  for (std::size_t i = 0; i < left.layers.size(); ++i) {
    const auto& a = left.layers[i]; const auto& b = right.layers[i];
    const std::string prefix = "layer_" + std::to_string(a.layer_index) + ".";
    if (a.layer_index != b.layer_index) return prefix + "identity";
    if (a.layer_type != b.layer_type) return prefix + "type";
    if (a.valid_tokens != b.valid_tokens) return prefix + "valid_tokens";
    if (!ExactVector(a.convolution_history, b.convolution_history)) return prefix + "conv";
    if (!ExactVector(a.recurrent_matrix, b.recurrent_matrix)) return prefix + "recurrent";
    if (!ExactVector(a.keys, b.keys)) return prefix + "keys";
    if (!ExactVector(a.values, b.values)) return prefix + "values";
  }
  return "equal";
}

std::string RouteMeasurementDifference(const RouteMeasurement& left, const RouteMeasurement& right,
                                       bool compare_generation = true) {
  if (!ExactVector(left.prefill_hidden, right.prefill_hidden)) return "prefill_hidden";
  std::string difference = SnapshotDifference(left.prefill_state, right.prefill_state, compare_generation);
  if (difference != "equal") return "prefill_state." + difference;
  if (left.decode_hidden.size() != right.decode_hidden.size()) return "decode_hidden_count";
  if (left.decode_states.size() != right.decode_states.size()) return "decode_state_count";
  for (std::size_t i = 0; i < left.decode_hidden.size(); ++i)
    if (!ExactVector(left.decode_hidden[i], right.decode_hidden[i])) return "decode_hidden_index_" + std::to_string(i);
  for (std::size_t i = 0; i < left.decode_states.size(); ++i) {
    difference = SnapshotDifference(left.decode_states[i], right.decode_states[i], compare_generation);
    if (difference != "equal") return "decode_state_index_" + std::to_string(i) + "." + difference;
  }
  difference = SnapshotDifference(left.final_state, right.final_state, compare_generation);
  if (difference != "equal") return "final_state." + difference;
  if (left.final_position != right.final_position) return "final_position";
  return "equal";
}

void* Bq5117LoadGraphManifest(const std::string& dir, const std::string& expected_sha) {
  Require(adapter::sha256_file(dir + "/files.tsv") == expected_sha, "BQ5113 Graph index SHA mismatch");
  return new FileMap(LoadFileManifest(dir));
}
void Bq5117VerifyGraphFile(void* manifest, const std::string& dir, const std::string& name) {
  VerifyPackageFile(dir, name, *static_cast<FileMap*>(manifest));
}
void Bq5117DeleteGraphManifest(void* manifest) noexcept { delete static_cast<FileMap*>(manifest); }

#include "q712_vision_runner.inc"
#include "q10_text_runner.inc"

std::string RunQ4_2Route(const std::string& package_root, const std::string& input_root,
                         const std::string& output_root, const std::string& route,
                         const std::string& mode, std::size_t timing_round) {
  Require(IsKnownQ4_2Route(route), "unknown B-Q4-11 route");
  const bool q10_text = std::getenv("Q10_MODE") != nullptr;
  const bool q11_daemon = q10_text && std::string(std::getenv("Q10_MODE")) == "DAEMON";
  g_bq54_event_output_root = output_root;
  g_bq55_ffn_fixture_root.clear();
  if (g_bq55_capture_ffn_fixtures) {
    g_bq55_ffn_fixture_root = output_root + "/ffn_fixtures";
    MakeDir(g_bq55_ffn_fixture_root);
  }
  g_bq54_head_call_attempt_count = 0;
  g_bq54_request_phase.clear();
  g_bq54_request_prompt_case.clear();
  g_bq54_request_index = static_cast<std::size_t>(-1);
  if (g_bq413_initfix_block_domain != 0 || g_bq413_initfix_graph_first)
    Require(route == "H24_GREEDY_MM" && g_h24_matmul_context_policy == "resident-per-projection" &&
                g_bq413_head_backend == "GRAPH" && g_resource_policy == "resident",
            "BQ413_INITFIX_BLOCK_DOMAIN=1 requires H24_GREEDY_MM resident Graph head");
  Require(g_bq58_head_policy == "LEGACY" ||
          (g_bq413_initfix_graph_first && g_bq413_initfix_block_domain == 1 &&
           g_bq413_head_backend == "GRAPH" && g_bq54_gdn_cpu == "HEADS4" && g_bq54_head_mask == "LEGACY"),
          "VOCAB3 requires Graph-first, domain 1, HEADS4 and no competing legacy head-mask override");
  g_initfix_block_owners.clear();
  g_initfix_a_bytes = g_initfix_b_bytes = g_initfix_c_bytes = 0;
  ActiveLanguageHeadBackendScope active_head_backend_scope;
  g_active_language_head_backend = nullptr;
  std::unique_ptr<language_output::HeadBackend> route_head_backend;
  GraphCodec head_graph_codec_snapshot;
  bool have_head_graph_codec_snapshot = false;
  bool bq58_head_init_fault_pass = false;
  std::string head_matmul_resources_snapshot;
  std::string head_matmul_last_call_status;
  double head_matmul_close_wall_ms = 0.0;
  std::size_t head_matmul_close_success_count = 0;
  const std::size_t graph_destroy_begin = g_graph_destroy_records.size();
  std::size_t engine_generation = ++g_engine_generation;
  bq58::engine_generation = g_engine_generation;
  g_bq54_cpu_audit_rows.clear();
  g_bq54_qkv_audit_rows.clear();
  g_bq55_ffn_audit_rows.clear();
  g_bq54_qkv_owners.clear();
  g_bq55_ffn_owners.clear();
  g_bq54_fault_injected = false;
  g_bq54_head_mask_rc = -999;
  g_bq54_head_mask_calls = 0;
  g_bq54_head_detail_query_enabled = false;
  g_bq54_head_detail_final_target_request = false;
  g_bq54_identity_capture = false;
  g_bq54_head_detail_query_rc = -1;
  g_bq54_head_detail_bytes = 0;
  g_bq54_head_detail_path.clear();
  g_bq54_head_compare_root =
      (mode == "head-compare" || mode == "head-replay") ? output_root : std::string();
  g_bq54_head_compare_fixture.clear();
  if (mode == "head-compare" || mode == "head-replay") {
    MakeDir(output_root);
    WriteText(output_root + "/head_api.jsonl", "");
    WriteText(output_root + "/head_fixture_results.jsonl", "");
  }
  g_bq54_gdn_execution_context.audit_heads = false;
  g_bq54_gdn_execution_context.inject_fault_once = false;
  g_bq54_gdn_execution_context.injected_fault = &g_bq54_fault_injected;
  g_bq54_gdn_execution_context.qkv_project = nullptr;
  g_bq54_gdn_execution_context.qkv_project_opaque = nullptr;
  g_init_only_mode = mode == "init-only";
  const char* q56_replace = std::getenv("BQ56_FFN_REPLACE_PARENTS");
  Require(q56_replace == nullptr || std::string(q56_replace) == "0" ||
              (std::string(q56_replace) == "1" && (g_init_only_mode || mode == "q56-l1-cells" ||
                  (mode == "q5-sequence" && g_bq54_mode == "AUDIT" && (std::getenv("BQ56_FFN_REFERENCE_ROOT") || std::getenv("BQ57_LOCAL_CAPTURE_ROOT") || std::getenv("BQ57_REPEAT_CAPTURE"))) ||
                  (mode == "q56-ffn-fault" && g_bq54_mode == "LINEAR_FAULT") ||
                  (mode == "qkv-local" && g_bq54_mode == "QKV_LOCAL" && std::getenv("BQ58_PACK_LOCAL_ROOT") && std::getenv("BQ58_PACK_LOCAL_CANDIDATE")) ||
                  (mode == "q5-sequence" && g_bq54_mode == "BENCH" &&
                   g_bq55_ffn_routes.size() == 72 && std::getenv("BQ56_GUD_BENCH_QUALIFICATION") &&
                   std::string(std::getenv("BQ56_GUD_BENCH_QUALIFICATION")) == "a37e5ec5011a13a107fa7b79cffcffb808c95137bc8fd671db26d46b45906e6a"))),
          "Q56 replacement prototype is restricted to init-only or L1 cell qualification");
  const char* q56_fault_setting = std::getenv("BQ56_INIT_FAULT");
  if (q56_fault_setting && *q56_fault_setting) {
    Require(g_init_only_mode && q56_replace && std::string(q56_replace) == "1" &&
                (std::string(q56_fault_setting) == "CHILD_AFTER_ABC" ||
                 std::string(q56_fault_setting) == "GROUP_AFTER_BIND") &&
                g_bq55_ffn_routes.size() == 3 && Q56ReplaceFfnParent("L1_FFN_GATE") &&
                Q56ReplaceFfnParent("L1_FFN_UP") && Q56ReplaceFfnParent("L1_FFN_DOWN"),
            "Q56 init fault requires exactly the three L1 replacement routes");
  }
  if (mode == "q56-l1-cells") {
    Require(q56_replace && std::string(q56_replace) == "1" && g_bq55_ffn_routes.size() == 3 &&
                Q56ReplaceFfnParent("L1_FFN_GATE") && Q56ReplaceFfnParent("L1_FFN_UP") &&
                Q56ReplaceFfnParent("L1_FFN_DOWN"),
            "Q56 L1 cell diagnostic requires exactly the three L1 replacement routes");
  }
  if (g_init_only_mode || g_bq413_initfix_block_domain == 1) {
    g_init_context_count = 0;
    g_init_resource_samples.clear();
    g_init_resource_log_path = output_root + "/init_resource_samples.jsonl";
    std::ofstream init_log(g_init_resource_log_path.c_str(), std::ios::out | std::ios::trunc);
    Require(static_cast<bool>(init_log), "cannot create init-only resource sample log");
    Require((!g_init_only_mode || route == "H24_MM" || (route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH")) &&
                g_h24_matmul_context_policy == "resident-per-projection",
            "init-only requires H24 resident-per-projection contexts");
  } else {
    g_init_resource_log_path.clear();
  }
  RunSpec run_spec = MakeRunSpec(route);
  if (g_bq51_mode_active && g_bq51_stop_policy == "CAP_ONLY") run_spec.stopset.clear();
  Require(g_bq413_head_backend == "CPU" || g_bq413_head_backend == "GRAPH" ||
              g_bq413_head_backend == "MATMUL",
          "BQ413_HEAD_BACKEND must be CPU, GRAPH or MATMUL");
  Require(g_bq413_head_backend != "MATMUL" || !g_bq413_head_matmul_weight_path.empty(),
          "BQ413 MatMul head requires BQ413_HEAD_MATMUL_WEIGHT_PATH");
  if (g_bq413_head_backend != "CPU")
    Require(IsH24GreedyRoute(route) && run_spec.run_language_head,
            "BQ413 head acceleration is scoped to the complete autonomous H24 language route");
  if (g_bq413_capture_head_fixtures)
    Require(g_bq413_head_backend == "CPU" && route == "H24_GREEDY_MM" && mode == "normal" &&
                !g_capture_artifacts,
            "BQ413 fixture capture requires CPU H24_GREEDY_MM normal mode and BQ4_CAPTURE_ARTIFACTS=0");
  const std::size_t active_layer_count = run_spec.active_layers;
  g_prefill_tokens = run_spec.prefill_tokens;
  g_decode_steps = run_spec.decode_steps;
  g_active_layers.clear();
  for (std::size_t layer = 0; layer < active_layer_count; ++layer) {
    (void)IsGdnLayer(layer);
    g_active_layers.push_back(layer);
  }
  Require(mode == "qualify" || mode == "normal" || mode == "timing" || mode == "audit" ||
          mode == "profile-lite" || mode == "profile-detail" || mode == "head-audit" ||
          mode == "greedy-audit" || mode == "bench-check" || mode == "init-only" ||
          mode == "q5-once" || mode == "q5-audit-once" || mode == "q5-profile-once" ||
          mode == "q5-sequence" || mode == "qkv-local" || mode == "ffn-local" ||
          mode == "cpu-fault" || mode == "head-compare" || mode == "head-replay" ||
              mode == "q56-l1-cells" || mode == "q56-ffn-fault" || mode == "q5-linear-fault",
          "route mode is outside the supported legacy and Q5-1 set");
  if (g_bq51_mode_active)
    Require(mode == "q5-once" || mode == "q5-audit-once" || mode == "q5-profile-once" ||
                mode == "q5-sequence" || mode == "cpu-fault" || mode == "q56-ffn-fault" || mode == "q5-linear-fault",
            "Q5-1 mode activation must use an explicit q5-* runner mode");
  if (mode == "head-audit")
    Require(route == "H24_HEAD_AUDIT_MIX" && run_spec.run_language_head && !IsH24GreedyRoute(route),
            "head-audit is reserved for the bounded H24 language-head precommit case");
  if (mode == "greedy-audit")
    Require(IsH24GreedyRoute(route) && run_spec.run_language_head,
            "greedy-audit requires an autonomous H24 language-output route");
  if (mode == "bench-check")
    Require(IsH24GreedyRoute(route) && run_spec.run_language_head,
            "bench-check requires an autonomous H24 language-output route");
  if (mode == "timing")
    Require(IsH24GreedyRoute(route) && run_spec.run_language_head,
            "timing mode is reserved for the autonomous H24 language-output route");
  const bool capture_fd_stages = mode == "qualify" && active_layer_count >= 12;
  if (capture_fd_stages) {
    g_fd_inventory_after_first_matmul.clear();
    g_fd_inventory_after_first_graph.clear();
  }
  const std::string fd_route_start = capture_fd_stages ? FdInventoryJson() : "null";
  const FileMap input_files = LoadFileManifest(input_root);
  VerifyPackageFile(input_root, "token_embedding.f32le.bin", input_files);
  if (!q10_text) VerifyPackageFile(input_root, "prefill_ids.i64le.bin", input_files);
  const char* q10_ids_path = q10_text ? std::getenv("Q10_PREFILL_IDS") : nullptr;
  if (q10_text && !q11_daemon)
    Require(q10_ids_path != nullptr && q10_ids_path[0] == '/',
            "Q10_TEXT requires an absolute Q10_PREFILL_IDS path");
  std::vector<int64_t> ids = q11_daemon ? std::vector<int64_t>{} : ReadI64(q10_text ? std::string(q10_ids_path) :
                                      input_root + "/prefill_ids.i64le.bin");
  if (q10_text && !q11_daemon) {
    Require(route == "H24_GREEDY_MM" && ids.size() >= 1 && ids.size() <= 255 &&
            ids.size() + Q10MaxNewTokens() - 1 <= Q10RequestCapacity(),
            "Q10_TEXT requires H24 and a prompt/cap within request capacity");
    for (const auto token : ids) Require(token >= 0 && token < 248320, "Q10 input token is outside vocabulary");
    if (const char* fixed = std::getenv("Q10_FIXED_FEEDBACK_IDS")) {
      const auto feedback_ids = ReadI64(fixed);
      Require(feedback_ids.size() <= Q10MaxNewTokens() - 1, "Q10 fixed feedback exceeds cap Decode slots");
      for (const auto token : feedback_ids) Require(token >= 0 && token < 248320, "Q10 feedback token outside vocabulary");
    }
    g_prefill_tokens = ids.size();
  }
  std::vector<int64_t> q5_ids_b;
  if (g_bq51_mode_active && mode == "q5-sequence") {
    const char* alternate_ids_path = std::getenv("BQ51_ALTERNATE_PREFILL_IDS");
    const char* alternate_ids_sha = std::getenv("BQ51_ALTERNATE_PREFILL_SHA256");
    Require(alternate_ids_path != nullptr && alternate_ids_sha != nullptr,
            "Q5-1 sequence requires a frozen alternate P25 ID path and SHA");
    Require(adapter::sha256_file(alternate_ids_path) == alternate_ids_sha,
            "Q5-1 alternate P25 ID file SHA does not match its frozen manifest");
    q5_ids_b = ReadI64(alternate_ids_path);
    Require(q5_ids_b.size() == 25, "Q5-1 alternate fixture must contain exactly 25 P25 IDs");
  }
  const bool autonomous = IsH24GreedyRoute(route);
  std::vector<int64_t> feedback;
  if (!autonomous) {
    VerifyPackageFile(input_root, "feedback_ids.i64le.bin", input_files);
    feedback = ReadI64(input_root + "/feedback_ids.i64le.bin");
    Require(feedback.size() >= g_decode_steps, "fixed-feedback source is shorter than RunSpec Decode length");
    feedback.resize(g_decode_steps);
  }
  g_embedding_table = ReadF32(input_root + "/token_embedding.f32le.bin");
  Require((q10_text || ids.size() == g_prefill_tokens) &&
          (autonomous ? feedback.empty() : feedback.size() == g_decode_steps),
          "package token-ID counts do not match active P/D RunSpec");
  for (int64_t token : ids) Require(token >= 0 && token < 248320, "H04 Prefill token ID is outside the frozen vocabulary");
  for (int64_t token : feedback) Require(token >= 0 && token < 248320, "H04 feedback token ID is outside the frozen vocabulary");
  Require(g_embedding_table.size() == 248320u * kHidden, "token embedding table shape mismatch");
  if (run_spec.run_language_head) {
    VerifyPackageFile(input_root, "weights_f32/final_norm.weight.f32le.bin", input_files);
    g_final_norm_weight = ReadF32(input_root + "/weights_f32/final_norm.weight.f32le.bin");
    Require(g_final_norm_weight.size() == kHidden, "final norm weight shape mismatch");
    language_output::ValidateSharedEmbedding(g_embedding_table.data(), g_embedding_table.size());
  } else {
    g_final_norm_weight.clear();
  }
  std::vector<std::size_t> matmul_layers;
  for (std::size_t layer : g_active_layers)
    if (PUsesMatmul(route, layer) || DUsesMatmul(route)) matmul_layers.push_back(layer);
  std::vector<std::string> prefill_graphs;
  std::vector<std::string> decode_graphs;
  if (IsH4DecodeRoute(route)) {
    for (std::size_t position = 25; position <= 28; ++position)
      decode_graphs.push_back(GraphPathForRoute(package_root, route, 0, "H4D", position));
  } else if (IsBlockDecodeRoute(route)) {
    for (std::size_t layer = 0; layer < 3; ++layer)
      decode_graphs.push_back(GraphPathForRoute(package_root, route, layer, "D", 25));
    for (std::size_t position = 25; position <= 28; ++position)
      decode_graphs.push_back(GraphPathForRoute(package_root, route, 3, "D", position));
  }
  for (std::size_t layer : g_active_layers) if (PUsesGraph(route, layer))
    prefill_graphs.push_back(GraphPathForRoute(package_root, route, layer, "P", 0));
  std::vector<std::string> required_graphs = prefill_graphs;
  required_graphs.insert(required_graphs.end(), decode_graphs.begin(), decode_graphs.end());
  std::string head_graph_path;
  if (run_spec.run_language_head && g_bq413_head_backend == "GRAPH" && g_bq58_head_policy == "LEGACY") {
    head_graph_path = g_bq413_head_graph_path.empty()
        ? package_root + "/graphs/B/LANGUAGE_HEAD.rknn" : g_bq413_head_graph_path;
    g_bq54_active_head_graph = head_graph_path;
    required_graphs.push_back(head_graph_path);
  }
  // Close the route's immutable asset dependency set before the first SDK initialization.
  for (const std::string& graph : required_graphs) {
    VerifyGraphFile(graph);
    if (!g_graph_path_ids.count(graph)) g_graph_path_ids.emplace(graph, g_graph_path_ids.size());
    if (!g_graph_model_data.count(graph)) g_graph_model_data.emplace(graph, ReadBytes(graph));
  }
  for (std::size_t layer : matmul_layers) {
    const std::string prefix = "weights_f32/L" + std::to_string(layer) + "_";
    std::size_t f32_count = 0;
    for (const auto& file : input_files) if (file.first.compare(0, prefix.size(), prefix) == 0) {
      VerifyPackageFile(input_root, file.first, input_files);
      ++f32_count;
    }
    Require(f32_count > 0, "route preflight found no FP32 block weights for layer " + std::to_string(layer));
    std::size_t fp16_count = 0;
    for (const auto& spec : adapter::projection_specs()) {
      if (static_cast<std::size_t>(spec.layer) != layer) continue;
      const std::string relative = "weights_fp16_bkn/" + spec.id + ".B_KN.f16le.bin";
      VerifyPackageFile(input_root, relative, input_files);
      ++fp16_count;
    }
    Require(fp16_count > 0, "route preflight found no FP16 MatMul projection weights for layer " + std::to_string(layer));
  }
  double graph_first_load_ms = 0.0;
  if (g_bq413_initfix_graph_first) {
    Require(ReadMemAvailableKiB() >= 6u * 1024u * 1024u, "BQ413_INITFIX_MEMORY_FLOOR_REACHED before Graph");
    if (g_bq58_head_policy == "LEGACY") {
      Require(!head_graph_path.empty(), "INITFIX graph-first requires a head Graph");
      RecordInitResourceSample("before_graph_first_init", head_graph_path);
      g_persist_graph_sessions = true;
      graph_first_load_ms = InitializeGraphSession(head_graph_path);
      RecordInitResourceSample("after_graph_first_init", head_graph_path);
    } else {
      Require(mode == "init-only" || mode == "q5-sequence" ||
                  (mode == "q56-ffn-fault" && std::getenv("BQ58_SHARD_HEAD_FAULT_SITE")),
              "VOCAB3 requires init-only, q5-sequence, or explicit shard-head fault audit");
      const char* root = std::getenv("BQ58_HEAD_SHARD_DIR");
      Require(root && *root, "BQ58_HEAD_SHARD_DIR is required for VOCAB3");
      const std::array<std::string,3> paths{{std::string(root)+"/H0.rknn",std::string(root)+"/H1.rknn",std::string(root)+"/H2.rknn"}};
      const std::array<const char*,3> hashes{{"088af633d3c430f702f583b617ae34f11990b12288ce854f7b3df48b6cf9fc74","287b8c160de1628cf65af290ed4e75101a96c15607db85dc8927202867623f27","3dd3c7b836e2ae7fba480fd13663523e5dd002061049abcf394802feec7f3c69"}};
      for (std::size_t i=0;i<3;++i) Require(adapter::sha256_file(paths[i])==hashes[i], "VOCAB3 graph identity mismatch: " + paths[i]);
      RecordInitResourceSample("before_graph_first_init", "BQ58_VOCAB3");
      const auto started = Clock::now();
      const char* init_fault = std::getenv("BQ58_HEAD_INIT_FAULT");
      Require(!init_fault || (std::string(init_fault)=="1" && mode=="init-only"), "BQ58 head init fault requires init-only");
      const int destroy_before=bq58::HeadDestroyCount(), success_before=bq58::HeadDestroySuccessCount();
      try { route_head_backend.reset(new bq58::ShardedLanguageHeadBackend(paths, g_bq58_head_policy=="VOCAB3_PAR")); }
      catch(const std::exception& error) {
        if (!init_fault || std::string(error.what())!="BQ58_HEAD_INJECTED_AFTER_SECOND_SHARD_READY") throw;
        Require(bq58::HeadDestroyCount()-destroy_before==2 && bq58::HeadDestroySuccessCount()-success_before==2,
                "BQ58 head partial init did not release both owners");
        engine_generation = ++g_engine_generation; bq58::engine_generation = engine_generation;
        route_head_backend.reset(new bq58::ShardedLanguageHeadBackend(paths, g_bq58_head_policy=="VOCAB3_PAR"));
        bq58_head_init_fault_pass=true;
      }
      if (init_fault) Require(bq58_head_init_fault_pass, "BQ58 head partial init fault was not reached");
      g_active_language_head_backend = route_head_backend.get();
      graph_first_load_ms = std::chrono::duration<double,std::milli>(Clock::now()-started).count();
      RecordInitResourceSample("after_graph_first_init", "BQ58_VOCAB3");
    }
  }
  std::unique_ptr<bq5117::GraphRuntime> bq5117_ffn_graphs;
  std::size_t bq5113_graph_count = 0;
  if (bq510::Ffn5113Selected() && bq510::FfnPrefill5113() == 2) {
    const bq5117::GraphServices services{&Require, &ReadMemAvailableKiB, &RecordInitResourceSample,
        &AppendOwnedText, &Quote, &Bq5117LoadGraphManifest, &Bq5117VerifyGraphFile, &Bq5117DeleteGraphManifest};
    bq5117_ffn_graphs.reset(new bq5117::GraphRuntime(services, output_root,
        g_bq413_initfix_graph_first, g_bq58_head_policy == "VOCAB3_PAR"));
    bq5113_graph_count = bq5117_ffn_graphs->count();
  }
  double matmul_engine_load_ms = 0.0;
  if (g_init_only_mode || g_bq413_initfix_graph_first) RecordInitResourceSample("before_matmul_engine_init", route);
  const std::size_t fd_before_matmul_engine_init = CountFds();
  std::vector<std::unique_ptr<MatmulEngine>> engines;
  try {
    engines = PrepareMatmulEnginesForLayers(input_root, matmul_layers, route, &matmul_engine_load_ms);
  } catch (const std::exception& error) {
    if(const char* injected=std::getenv("BQ510_INIT_FAULT")) {
      Require(g_init_only_mode && std::string(error.what()).find("BQ510_INIT_FAULT after child1 before child2 ")==0,"Q510 unexpected init exception");
      auto* head=dynamic_cast<bq58::ShardedLanguageHeadBackend*>(route_head_backend.get());
      Require(head && head->Close(),"Q510 partial init head close failed");
      g_active_language_head_backend=nullptr;
      const std::string report="{\"schema\":\"BQ510_INIT_FAULT_V1\",\"status\":\"Q510_EXPECTED_PARTIAL_INIT_CLOSED\",\"group\":"+Quote(injected)+",\"caught\":true,\"head_graphs_closed\":3,\"requests\":0,\"message\":"+Quote(error.what())+"}";
      WriteText(output_root+"/BQ510_INIT_FAULT.json",report+"\n");return report;
    }
    const char* q56_fault = std::getenv("BQ56_INIT_FAULT");
    const std::string q56_message = error.what();
    const bool q56_expected = g_init_only_mode && q56_fault && g_q56_init_fault_fired &&
        ((std::string(q56_fault) == "CHILD_AFTER_ABC" && q56_message == "BQ56_INJECTED_CHILD_AFTER_ABC L1_FFN_GATE lane=0") ||
         (std::string(q56_fault) == "GROUP_AFTER_BIND" && q56_message == "BQ56_INJECTED_GROUP_AFTER_BIND L1_FFN_GATE"));
    const char* q57_fault = std::getenv("BQ57_K_INIT_FAULT");
    const bool q57_expected = g_init_only_mode && q57_fault && g_q56_init_fault_fired &&
        std::string(q57_fault)=="CHILD_AFTER_ABC" && q56_message=="BQ57_INJECTED_K_CHILD_AFTER_ABC L1_FFN_DOWN lane=1";
    if (q56_expected || q57_expected) {
      const char* accepted_fault = q57_expected ? q57_fault : q56_fault;
      const auto failed_count = g_init_context_count;
      const auto graph_records_before = g_graph_destroy_records.size();
      (void)CloseGraphSessions();
      Require(g_graph_sessions.empty() && g_graph_destroy_records.size() == graph_records_before + 1 &&
                  g_graph_destroy_records.back().rc == RKNN_SUCC,
              "Q56 injected initialization fault did not close the Graph successfully");
      WriteText(output_root + (q57_expected ? "/BQ57_K_INIT_FAULT_RECOVERY.json" : "/BQ56_INIT_FAULT_RECOVERY.json"),
          "{\"fault\":" + Quote(accepted_fault) + ",\"caught\":true,\"created_before_fault\":" +
          std::to_string(failed_count) + ",\"graph_destroy_rc\":0,\"retry_requested\":\"SAME_PROCESS\"}\n");
      g_init_context_count = 0;
      g_initfix_block_owners.clear();
      g_bq54_qkv_owners.clear();
      g_bq55_ffn_owners.clear();
      g_initfix_a_bytes = g_initfix_b_bytes = g_initfix_c_bytes = 0;
      g_persist_graph_sessions = true;
      graph_first_load_ms += InitializeGraphSession(head_graph_path);
      engines = PrepareMatmulEnginesForLayers(input_root, matmul_layers, route, &matmul_engine_load_ms);
    } else {
    const char* internal_fault = std::getenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES");
    const char* context_fault = std::getenv("BQ4_FAULT_MATMUL_MAP_AFTER");
    const bool constructor_fault_expected = g_init_only_mode && route == "H24_MM" &&
        g_h24_matmul_context_policy == "resident-per-projection" && internal_fault &&
        std::string(internal_fault) == "L0_GDN_QKV" && !context_fault;
    const bool context_map_fault_expected = g_init_only_mode && route == "H24_MM" &&
        g_h24_matmul_context_policy == "resident-per-projection" && context_fault &&
        std::string(context_fault) == "1" && !internal_fault;
    const std::string expected_error = constructor_fault_expected
        ? "BQ4_INJECTED_MATMUL_CONTEXT_CONSTRUCTOR_AFTER_RESOURCES L0_GDN_QKV"
        : (context_map_fault_expected ? "BQ4_INJECTED_PARTIAL_MATMUL_MAP_INIT after_contexts=1" : "");
    if (expected_error.empty() || error.what() != expected_error) throw;

    // These two init-only fault points deliberately abort before Prefill or
    // Decode. Serialize the expected failure and post-unwind FD inventory so
    // the durable board supervisor can record a complete, successful audit.
    RecordInitResourceSample("expected_init_only_fault_caught", route);
    const std::size_t fd_after_partial_init_cleanup = CountFds();
    const std::string fd_inventory_after_partial_init_cleanup = FdInventoryJson();
    std::ostringstream expected_fault_report;
    expected_fault_report << "{\"schema\":\"BQ412_H24_INIT_ONLY_EXPECTED_FAULT_V01\""
        << ",\"status\":\"H24_CONTEXT_INITIALIZATION_EXPECTED_FAULT_CAPTURED\""
        << ",\"route\":\"H24_MM\",\"mode\":\"init-only\""
        << ",\"resource_policy\":" << Quote(g_resource_policy)
        << ",\"matmul_context_policy\":" << Quote(g_h24_matmul_context_policy)
        << ",\"fault_kind\":" << Quote(constructor_fault_expected
            ? "constructor_after_context_and_A_B_C_resources" : "per_layer_context_map_after_one_real_context")
        << ",\"fault_environment_name\":" << Quote(constructor_fault_expected
            ? "BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES" : "BQ4_FAULT_MATMUL_MAP_AFTER")
        << ",\"fault_environment_value\":" << Quote(constructor_fault_expected ? internal_fault : context_fault)
        << ",\"expected_fault_caught\":true,\"fault_message\":" << Quote(error.what())
        << ",\"matmul_contexts_created_before_fault\":" << g_init_context_count
        << ",\"prefill_executed\":false,\"decode_executed\":false,\"matmul_run_executed\":false"
        << ",\"process_fd_baseline\":" << g_app_fd_baseline
        << ",\"fd_count_before_matmul_engine_init\":" << fd_before_matmul_engine_init
        << ",\"fd_count_after_partial_init_cleanup\":" << fd_after_partial_init_cleanup
        << ",\"fd_delta_after_partial_init_cleanup\":"
        << static_cast<long long>(fd_after_partial_init_cleanup) - static_cast<long long>(fd_before_matmul_engine_init)
        << ",\"fd_inventory_after_partial_init_cleanup\":" << fd_inventory_after_partial_init_cleanup
        << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
        << ",\"binary_sha256\":" << Quote(g_binary_sha)
        << ",\"init_resource_guard\":{\"enabled\":true,\"floor_mem_available_kib\":"
        << kInitOnlyMemAvailableFloorKiB << ",\"raw_log\":\"init_resource_samples.jsonl\",\"samples\":[";
    for (std::size_t i = 0; i < g_init_resource_samples.size(); ++i)
      expected_fault_report << (i ? "," : "") << g_init_resource_samples[i];
    expected_fault_report << "]}}";
    return expected_fault_report.str();
    }
  }
  if (bq5117_ffn_graphs) for (std::size_t layer=0; layer<24; ++layer) {
    auto* graph = bq5117_ffn_graphs->Get(layer);
    if (!graph) continue;
    Require(layer < engines.size() && engines[layer], "BQ5113 graph without Block owner");
    engines[layer]->ffn_prefill_graph = graph;
    engines[layer]->ffn_graph8 = bq5117_ffn_graphs->GetWidth(layer,8);
    engines[layer]->ffn_graph16 = bq5117_ffn_graphs->GetWidth(layer,16);
  }
  const std::string fd_after_matmul_set = capture_fd_stages ? FdInventoryJson() : "null";
  double graph_engine_load_ms = graph_first_load_ms;
  const auto graph_engine_started = Clock::now();
  g_persist_graph_sessions = !required_graphs.empty();
  std::vector<std::string> initial_graphs = required_graphs;
  if (g_resource_policy == "phase-switch") {
    initial_graphs.clear();
    if (!prefill_graphs.empty()) initial_graphs.push_back(prefill_graphs.front());
    else if (!decode_graphs.empty()) initial_graphs.push_back(decode_graphs.front());
    if (!head_graph_path.empty() &&
        std::find(initial_graphs.begin(), initial_graphs.end(), head_graph_path) == initial_graphs.end())
      initial_graphs.push_back(head_graph_path);
    // Query and freeze each graph's IO codec once while holding only one SDK
    // context. Keep one phase-entry context live; later bucket changes reuse
    // the cached descriptors and count init/destroy in the request boundary.
    for (const std::string& graph : required_graphs) {
      if (std::find(initial_graphs.begin(), initial_graphs.end(), graph) != initial_graphs.end()) continue;
      g_persist_graph_sessions = true;
      graph_engine_load_ms += InitializeGraphSession(graph);
      (void)CloseGraphSessions(true);
    }
    g_persist_graph_sessions = !initial_graphs.empty();
  }
  if (g_bq413_initfix_block_domain == 1) {
    std::size_t expected_parent_owners = 0;
    for (const auto& spec : adapter::projection_specs())
      if (!Q510SkipParent(spec.id)) ++expected_parent_owners;
    Require(g_initfix_block_owners.size() == expected_parent_owners,
            "Q56 INITFIX requested-domain parent owner count differs from policy");
    Require(ReadMemAvailableKiB() >= bq510::init_memory_floor_kib, "BQ413_INITFIX_MEMORY_FLOOR_REACHED before Graph");
  }
  if (g_bq413_initfix_block_domain == 1) RecordInitResourceSample("before_graph_init", head_graph_path);
  for (const std::string& graph : initial_graphs)
    if (!(g_bq413_initfix_graph_first && graph == head_graph_path))
      graph_engine_load_ms += InitializeGraphSession(graph);
  if (g_bq413_initfix_graph_first && g_bq58_head_policy == "LEGACY")
    Require(g_graph_sessions.size() == 1 && g_graph_sessions.count(head_graph_path) == 1,
            "INITFIX graph-first requires one retained head Graph session");
  if (g_bq413_initfix_graph_first && g_bq58_head_policy != "LEGACY")
    Require(g_graph_sessions.empty() && dynamic_cast<bq58::ShardedLanguageHeadBackend*>(route_head_backend.get()),
            "VOCAB3 must exclusively own all three head Graph sessions");
  if (g_bq413_initfix_block_domain == 1) RecordInitResourceSample("after_graph_init", head_graph_path);
  if (!head_graph_path.empty()) {
    route_head_backend.reset(new GraphLanguageHeadBackend(head_graph_path));
    g_active_language_head_backend = route_head_backend.get();
    const auto codec = g_graph_codecs.find(head_graph_path);
    Require(codec != g_graph_codecs.end(), "head Graph codec was not retained after Engine preparation");
    head_graph_codec_snapshot = codec->second;
    have_head_graph_codec_snapshot = true;
    Require(head_graph_codec_snapshot.input_attrs.size() == 1 &&
                head_graph_codec_snapshot.output_attrs.size() == 1,
            "head Graph must expose one input and one output");
    const rknn_tensor_attr& input_attr = head_graph_codec_snapshot.input_attrs.front();
    const rknn_tensor_attr& output_attr = head_graph_codec_snapshot.output_attrs.front();
    Require(AttrDims(input_attr) == std::vector<uint32_t>{1, 1024} &&
                input_attr.n_elems == 1024 && input_attr.type == RKNN_TENSOR_FLOAT16 &&
                input_attr.size == 1024 * sizeof(std::uint16_t),
            "head Graph input query must be compact FP16 [1,1024]");
    Require(AttrDims(output_attr) == std::vector<uint32_t>{1, 248320} &&
                output_attr.n_elems == 248320 &&
                (output_attr.type == RKNN_TENSOR_FLOAT16 || output_attr.type == RKNN_TENSOR_FLOAT32),
            "head Graph output query must cover the complete FP16/FP32 vocabulary");
  }
  if (run_spec.run_language_head && g_bq413_head_backend == "MATMUL") {
    auto backend = std::unique_ptr<MatmulLanguageHeadBackend>(
        new MatmulLanguageHeadBackend(g_bq413_head_matmul_weight_path,
                                      g_bq413_head_matmul_layout));
    head_matmul_resources_snapshot = backend->ResourcesJson();
    route_head_backend = std::move(backend);
    g_active_language_head_backend = route_head_backend.get();
  }
  if ((g_bq54_mode != "OFF" && g_bq54_mode != "HEAD_COMPARE") || mode == "qkv-local") {
    g_bq54_workers.reset(new q4::FixedThreeWorkerExecutor());
    g_bq54_gdn_execution_context.workers = g_bq54_workers.get();
    g_bq54_gdn_execution_context.parallel_heads = g_bq54_gdn_cpu == "HEADS4";
    g_bq54_gdn_execution_context.audit_rows = &g_bq54_cpu_audit_rows;
  } else {
    g_bq54_workers.reset();
    g_bq54_gdn_execution_context = q4::GdnExecutionContext{};
  }
  for (auto& engine : engines) engine->executor.set_worker_pool(g_bq54_workers.get());
  if (auto* shard = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(route_head_backend.get())) {
    Require(g_bq54_workers && !g_bq54_workers->closed(), "VOCAB3 requires the fixed worker pool");
    shard->BindWorkers(g_bq54_workers.get());
  }
  const std::string fd_after_graph_set = capture_fd_stages ? FdInventoryJson() : "null";
  const double graph_engine_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - graph_engine_started).count();
  const bool capture = (mode != "timing" && mode != "bench-check" && mode != "profile-lite") && g_capture_artifacts;
  Require((mode != "audit" && mode != "greedy-audit") || g_capture_artifacts,
          "transaction audit requires artifact capture for failure evidence");
  const std::size_t warmup_count =
      (mode == "timing" || mode == "bench-check" || mode == "profile-lite" || mode == "q5-sequence") ? 2 : 0;
  std::vector<std::string> rows;
  std::vector<double> warmup_total_ms;
  double rearm_total_ms = 0.0;
  std::string transaction_audit_json = "null";
  std::string qkv_local_report_json = "null";
  std::string ffn_local_report_json = "null";
  std::string cpu_fault_report_json = "null";
  std::string head_compare_report_json = "null";
  std::size_t request_index = 0;
  WriteText(output_root+"/BQ510_READY.json","{\"schema\":\"BQ510_READY_V1\",\"monotonic_ns\":"+std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count())+",\"actual_matmul_contexts\":"+std::to_string(g_init_context_count)+",\"graphs\":"+std::to_string(3+bq5113_graph_count)+"}\n");
  std::size_t q510_expected_owners=0;
  for(const auto& e:engines)if(e) {
    q510_expected_owners+=e->executor.contexts().size();
    for(const auto& c:e->qkv_shards)if(c)++q510_expected_owners;
    for(const auto& g:e->ffn_n_shards)for(const auto& c:g.second)if(c)++q510_expected_owners;
    for(const auto& g:e->ffn_k_shards)for(const auto& c:g.second)if(c)++q510_expected_owners;
    for(const auto& g:e->q510_owners)for(const auto& c:g.second->children)if(c)++q510_expected_owners;
  }
  Require(q510_expected_owners==g_init_context_count,"Q510 actual owner ledger differs from initialization count");
  if (q10_text) {
    Require(mode == "normal" || mode == "timing" || mode == "qualify" || mode == "bench-check" ||
                mode == "q5-sequence",
            "Q10_TEXT mode is outside the supported H24 execution set");
    Require(route == "H24_GREEDY_MM" && bq5113_graph_count == 24 && bq5117_ffn_graphs &&
                route_head_backend && g_bq54_workers && !bq63::overlap_prefill &&
                !g_collect_profile,
            "Q10 requires the frozen resident H24 Graph-first resources");
    const char* q10_mode = std::getenv("Q10_MODE");
    Require(q10_mode != nullptr, "Q10_MODE disappeared before text dispatch");
    if (std::string(q10_mode) == "RECOVERY")
      return RunQ10Recovery(q10_mode, output_root, ids, engines,
                            *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners,
                            matmul_engine_load_ms, graph_engine_wall_ms);
    state::RequestState q11_request(g_active_layers, Q10RequestCapacity());
    if (q11_daemon) {
      Require(q11_request.capacity() == 256, "Q11 daemon requires physical C256");
      const char* fifo = std::getenv("Q11_COMMAND_FIFO");
      const char* event_base = std::getenv("Q11_DAEMON_EVENTS");
      Require(fifo && event_base && fifo[0]=='/' && event_base[0]=='/', "Q11 daemon IPC paths required");
      WriteText(output_root+"/Q11_ENGINE_READY.json", "{\"state\":\"READY\",\"physical_capacity\":256}\n");
      std::ifstream commands(fifo);
      Require(static_cast<bool>(commands), "Q11 daemon command FIFO open failed");
      for (std::string line; std::getline(commands,line);) {
        if (line == "STOP") break;
        std::istringstream in(line);
        std::string event, cap, capacity, stop, extra;
        if (!(in >> event >> cap >> capacity >> stop) || (in >> extra) || event.empty() ||
            event.size()>100 || !std::all_of(event.begin(), event.end(), [](unsigned char c) {
              return (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='-' || c=='_';
            })) continue;
        const std::string root=std::string(event_base)+"/"+event;
        try {
          Require(::setenv("Q10_MAX_NEW_TOKENS",cap.c_str(),1)==0 &&
                  ::setenv("Q10_REQUEST_CAPACITY",capacity.c_str(),1)==0 &&
                  ::setenv("Q10_STOP_POLICY",stop.c_str(),1)==0, "Q11 parameter setup failed");
          const auto request_ids=ReadI64(root+"/input_ids.i64le.bin");
          g_prefill_tokens=request_ids.size();
          const char* acceptance_fault=std::getenv("Q11_ACCEPTANCE_FAIL_EVENT");
          const bool inject=acceptance_fault && event==acceptance_fault;
          if (inject) Require(::setenv("Q10_FAIL_STAGE","Q11_DECODE_LAYER",1)==0, "Q11 fault setup failed");
          const std::string result=RunQ10Text("CHECKS",root+"/run",request_ids,engines,
              *bq5117_ffn_graphs,*route_head_backend,q510_expected_owners,
              matmul_engine_load_ms,graph_engine_wall_ms,q11_request);
          Require(!inject, "Q11 acceptance fault did not fire");
          WriteText(root+"/ENGINE_DONE.tmp", "{\"state\":\"PASS\"}\n");
        } catch (const std::exception& error) {
          (void)::unsetenv("Q10_FAIL_STAGE");
          Require(g_bq54_workers && g_bq54_workers->quiescent(), "Q11 failed request workers not drained");
          const bool audited=std::string(error.what())=="Q10_INJECT_PREFILL_LAYER_4" && !g_q11_acceptance_before.empty();
          bool state_equal=false;
          if (audited) {
            const auto after=Q10EffectiveStateBytes(q11_request.Snapshot());
            state_equal=(after==g_q11_acceptance_before && q11_request.position()==g_q11_acceptance_position);
            Q10SaveBytes(root+"/run/fault/after.bin",after);
          }
          q11_request.Reset();
          WriteText(root+"/ENGINE_DONE.tmp", "{\"state\":\"FAIL\",\"error\":"+Quote(error.what())+
              ",\"worker_quiescent\":true,\"reset_position\":"+std::to_string(q11_request.position())+
              ",\"rollback_audited\":"+(audited?"true":"false")+
              ",\"valid_state_equal\":"+(state_equal?"true":"false")+
              ",\"before_published\":"+std::to_string(audited?g_q11_acceptance_published:0)+
              ",\"before_feedback\":"+std::to_string(audited?g_q11_acceptance_feedback:0)+"}\n");
          g_q11_acceptance_before.clear();
        }
        Require(::rename((root+"/ENGINE_DONE.tmp").c_str(),(root+"/ENGINE_DONE.json").c_str())==0,
                "Q11 engine completion rename failed");
      }
      Q11CloseTextOwner(q11_request, engines, *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners, output_root);
      WriteText(output_root+"/Q11_ENGINE_CLOSED.json", "{\"state\":\"CLOSED\"}\n");
      return "{\"schema\":\"Q11_ENGINE_V1\",\"state\":\"CLOSED\"}";
    }
    if (const char* sequence = std::getenv("Q10_SEQUENCE_IDS")) {
      std::ifstream input(sequence);
      Require(static_cast<bool>(input), "Q10 sequence input list missing");
      std::vector<std::string> paths;
      for (std::string line; std::getline(input,line);) if (!line.empty()) paths.push_back(line);
      Require(!paths.empty() && paths.size()<=64, "Q10 sequence must have 1..64 input paths");
      const std::array<std::string,5> standard_labels{{"FIRST", "WARMUP_Q48", "WARMUP_H04", "MEASURE_H04", "MEASURE_Q48"}};
      MakeDir(output_root);
      WriteText(output_root+"/Q10_READY.json","{\"mode\":"+Quote(q10_mode)+",\"sequence\":true}\n");
      std::string aggregate="{\"schema\":\"Q1042A_SEQUENCE_V1\",\"requests\":[";
      for (std::size_t i=0;i<paths.size();++i) {
        const std::string label=paths.size()==5 ? standard_labels[i] : "REQUEST_"+std::to_string(i);
        const auto request_ids=ReadI64(paths[i]);
        g_prefill_tokens = request_ids.size();
        const char* fail_at = std::getenv("Q11_SEQUENCE_FAIL_AT");
        const bool inject = fail_at && std::string(fail_at) == std::to_string(i);
        if (inject) Require(::setenv("Q10_FAIL_STAGE", "DECODE_BEFORE_COMMIT", 1) == 0, "Q11 fault setup failed");
        std::string route_result;
        try {
          route_result=RunQ10Text(q10_mode, output_root+"/"+label, request_ids, engines,
              *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners,
              matmul_engine_load_ms, graph_engine_wall_ms, q11_request);
          Require(!inject, "Q11 requested sequence fault did not fire");
        } catch (const std::exception& error) {
          if (inject) (void)::unsetenv("Q10_FAIL_STAGE");
          if (!inject || std::string(error.what()) != "Q10_INJECT_DECODE_BEFORE_COMMIT") throw;
          Require(g_bq54_workers && g_bq54_workers->quiescent(), "Q11 sequence fault workers not drained");
          const auto before_reset = q11_request.position();
          q11_request.Reset();
          Require(q11_request.position() == 0, "Q11 fault reset failed");
          route_result="{\"status\":\"injected_failure\",\"error\":"+Quote(error.what())+
                       ",\"position_before_reset\":"+std::to_string(before_reset)+
                       ",\"position_after_reset\":0,\"worker_quiescent\":true}";
        }
        aggregate+=(i ? "," : "")+std::string("{\"label\":")+Quote(label)+",\"input\":"+Quote(paths[i])+",\"result\":"+route_result+"}";
      }
      aggregate+="]}";
      WriteText(output_root+"/route_report.json",aggregate+"\n");
      Q11CloseTextOwner(q11_request, engines, *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners, output_root);
      return aggregate;
    }
    const auto result = RunQ10Text(q10_mode, output_root, ids, engines,
                      *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners,
                      matmul_engine_load_ms, graph_engine_wall_ms, q11_request);
    Q11CloseTextOwner(q11_request, engines, *bq5117_ffn_graphs, *route_head_backend, q510_expected_owners, output_root);
    return result;
  }
  if (const char* vision = std::getenv("Q712_MODE")) {
    Require(mode == "q5-sequence" && route == "H24_GREEDY_MM" && bq5113_graph_count == 24 &&
            bq5117_ffn_graphs && route_head_backend && g_bq54_workers &&
            !bq63::overlap_prefill && !bq622::overlap_decode && !g_collect_profile,
            "Q712 requires the frozen resident H24 Graph-first resources and serial commits");
    return RunQ712Vision(vision, output_root, engines, *bq5117_ffn_graphs, *route_head_backend,
                         q510_expected_owners, matmul_engine_load_ms, graph_engine_wall_ms);
  }
  RouteMeasurement sample;
  if (mode == "head-replay") {
    const char* fixture_root = std::getenv("BQ54_HEAD_FIXTURE_ROOT");
    Require(g_bq54_mode == "HEAD_REPLAY" && fixture_root != nullptr && fixture_root[0] != '\0' &&
                g_bq54_qkv_scope == "OFF" && g_bq54_qkv_phase == "NONE" &&
                route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH" &&
                g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first &&
                have_head_graph_codec_snapshot,
            "Q5-5 head replay requires fixed fixtures and accepted Graph-first H24 preparation");
    std::size_t expected_blocks = g_bq55_qkv_migration_mode == "OFF" ? 150u : 204u;
    for (const auto& rule : g_bq55_ffn_routes)
      if (rule.second.first == "N_SPLIT" || rule.second.second == "N_SPLIT") expected_blocks += 3u;
    Require(g_init_context_count == expected_blocks,
            "Q5-5 head replay Block context count differs from frozen 150/204 background");
    head_compare_report_json = RunQ55HeadReplaySessions(
        head_graph_path, fixture_root, output_root, g_init_context_count);
    sample.final_position = run_spec.prefill_tokens;
  } else if (mode == "head-compare") {
    Require(g_bq54_mode == "HEAD_COMPARE" && g_bq54_qkv_scope == "OFF" &&
                g_bq54_qkv_phase == "NONE" && g_bq54_gdn_cpu == "ORIGINAL" &&
                route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH" &&
                g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first &&
                have_head_graph_codec_snapshot,
            "BQ54 head compare requires the accepted complete H24 Graph-first/domain1 context background");
    head_compare_report_json = RunBq54HeadFixtureCompare(
        head_graph_path, head_graph_codec_snapshot, output_root);
    sample.final_position = run_spec.prefill_tokens;
  } else if (mode == "qkv-local") {
    Require(g_bq54_mode == "QKV_LOCAL" &&
                ((g_bq54_qkv_scope == "L0" && g_bq54_qkv_phase == "PD" &&
                  g_bq54_gdn_cpu == "ORIGINAL" && g_bq55_qkv_migration_mode == "OFF") ||
                 (g_bq54_qkv_scope == "OFF" && g_bq54_qkv_phase == "NONE" &&
                  g_bq54_gdn_cpu == "HEADS4" && g_bq55_qkv_migration_mode == "E1")) &&
                g_bq54_head_mask == "LEGACY",
            "Q5-5 QKV local event has an invalid frozen strategy tuple");
    sample.final_position = 0;
    if (std::getenv("BQ58_PACK_LOCAL_ROOT"))
      qkv_local_report_json = RunQ58PackLocal(input_root, output_root, engines[0].get(), engines[1].get(), g_bq54_workers.get());
    else qkv_local_report_json = RunQkvLocalTest(input_root, output_root, engines[0].get(), g_bq54_workers.get());
  } else if (mode == "ffn-local") {
    const char* selected_projection = std::getenv("BQ55_FFN_PROJECTION");
    Require(g_bq54_mode == "FFN_LOCAL" && g_bq54_gdn_cpu == "HEADS4" &&
                g_bq54_qkv_scope == "OFF" && g_bq54_head_mask == "LEGACY" &&
                g_bq55_qkv_migration_mode == "E1" && route == "H24_GREEDY_MM" &&
                engines.size() > 1 && engines[1] && selected_projection != nullptr,
            "Q5-5 FFN local event has an invalid baseline or no selected projection");
    sample.final_position = 0;
    ffn_local_report_json = RunFfnLocalTest(input_root, output_root, engines[1].get(),
        g_bq54_workers.get(), selected_projection);
  } else if (mode == "q56-ffn-fault") {
    const char* ksite_env = std::getenv("BQ56_K_FAULT_SITE");
    const char* convsite_env = std::getenv("BQ58_CONV_FAULT_SITE");
    const char* headsite_env = std::getenv("BQ58_SHARD_HEAD_FAULT_SITE");
    const bool kfault = ksite_env != nullptr;
    Require(static_cast<int>(ksite_env!=nullptr)+static_cast<int>(convsite_env!=nullptr)+static_cast<int>(headsite_env!=nullptr)<=1, "fault sites conflict");
    const char* site_env = headsite_env ? headsite_env : convsite_env ? convsite_env : kfault ? ksite_env : std::getenv("BQ56_FFN_FAULT_SITE");
    Require(site_env && g_bq54_mode == "LINEAR_FAULT" && g_bq54_workers && engines.size() == 24 &&
                g_bq55_ffn_routes.size() == 72u, "Q56 fault requires its qualified topology");
    const std::string site(site_env);
    Require(site == "L1_GATE_P0" || site == "L12_UP_D25" || site == "L23_DOWN_D26" ||
            site == "K_L12_CHILD1" || site == "K_L23_AFTER_REDUCE" ||
            site == "CONV_L12_P" || site == "CONV_L22_D" || site == "HEAD_LANE1_P" || site == "HEAD_LANE2_D",
            "Q56 fault site is outside the frozen matrix");
    const std::size_t layer = site == "L1_GATE_P0" ? 1u : (site == "L12_UP_D25" || site == "K_L12_CHILD1" || site == "CONV_L12_P") ? 12u : site == "CONV_L22_D" ? 22u : 23u;
    const std::size_t position = kfault || site == "L1_GATE_P0" || site == "CONV_L12_P" || site == "HEAD_LANE1_P" ? 0u : (site == "L12_UP_D25" || site == "CONV_L22_D" || site == "HEAD_LANE2_D") ? 25u : 26u;
    const std::string projection = headsite_env ? "language.head" : convsite_env ? "gdn.convolution" : site == "L1_GATE_P0" ? "ffn.gate" : site == "L12_UP_D25" ? "ffn.up" : "ffn.down";
    std::vector<int64_t> fault_ids = ids;
    if (site == "CONV_L22_D" || site == "HEAD_LANE2_D") {
      const char* input=std::getenv("BQ51_ALTERNATE_PREFILL_IDS");
      Require(input && adapter::sha256_file(input)=="100fc5c524f5056671becfdca7ebd53b10b0af74584c42cd5b426ead05d0182f", "BQ58 convolution fault Q48 input identity");
      fault_ids=ReadI64(input);Require(fault_ids.size()==25,"BQ58 convolution fault Q48 shape");
    }
    if (site == "K_L23_AFTER_REDUCE") {
      const char* input=std::getenv("BQ56_K_FAULT_IDS");
      Require(input && adapter::sha256_file(input)=="84ba8a7a9beb1f42c35eb466efe849aca164a6461df5a9b9086e1d7eb338c507", "Q56 K fault input SHA mismatch");
      fault_ids=ReadI64(input);
      Require(fault_ids.size()==25 && std::all_of(fault_ids.begin(),fault_ids.end(),[](int64_t v){return v>=0 && v<248320;}), "Q56 K fault input invalid");
    }
    g_bq54_cpu_fault_attempt_rows.clear();
    g_bq54_cpu_fault_attempts_pass = true;
    g_bq54_cpu_fault_progress_path = output_root + "/BQ56_GUD_FAULT_PROGRESS.jsonl";
    WriteText(g_bq54_cpu_fault_progress_path, "");
    const RouteMeasurement control = RunQ4_2Request(package_root, output_root + "/q56_fault_control", route,
        fault_ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms);
    state::RequestState request(g_active_layers, run_spec.capacity);
    request.Reset();
    const state::StateSnapshot initial = request.Snapshot();
    g_bq54_fault_position = position;
    g_bq54_preserve_request_state_on_call = true;
    if (headsite_env) {
      auto* shard=dynamic_cast<bq58::ShardedLanguageHeadBackend*>(route_head_backend.get());
      Require(shard && g_bq58_head_policy=="VOCAB3_PAR", "BQ58 head fault requires VOCAB3_PAR");
      shard->ArmFault(position==0?1:2,position==0?1:2,static_cast<int>(position));
    } else if (convsite_env) {
      Require((position==0 && layer==12 && bq58::conv_policy>=2) ||
              (position==25 && layer==22 && bq58::conv_policy==3), "BQ58 convolution fault policy/site mismatch");
      bq58::conv_fault_layer=static_cast<int>(layer);bq58::conv_fault_position=static_cast<int>(position);
      bq58::conv_fault_lane=position==0?1:2;bq58::conv_fault_detected=false;bq58::conv_fault_armed=true;
    } else if (bq58::guard_test_region >= 0) {
      Require((position == 0 && bq58::guard_test_m == 25 && site == "L1_GATE_P0") ||
              (position == 25 && bq58::guard_test_m == 1 && site == "L12_UP_D25"), "BQ58 guard site mismatch");
      bq58::guard_test_detected = false; bq58::guard_test_armed = true;
    } else engines[layer]->executor.arm_child_failure_once(projection, position, site == "K_L23_AFTER_REDUCE" ? 3 : 1);
    bool caught = false, rollback = false, retry_exact = false, unpublished = false;
    RouteMeasurement recovered;
    if (position == 0) {
      try { (void)RunQ4_2Request(package_root, output_root + "/q56_fault_attempt", route,
          fault_ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &request); }
      catch (const std::exception& ex) { caught = std::string(ex.what()).find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos; }
      rollback = caught && request.position() == 0 && ExactSnapshot(initial, request.Snapshot(), true);
      unpublished = rollback;
      Require(rollback && g_bq54_workers->quiescent(), "Q56 prefill fault rollback/drain failed");
      if (headsite_env) bq58::head_fault_detected=false;
      if (convsite_env) bq58::conv_fault_detected=false;
      if (std::getenv("BQ58_TEST_PACK_FAULT")) bq58::guard_test_detected=false;
      recovered = RunQ4_2Request(package_root, output_root + "/q56_fault_retry", route,
          fault_ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &request);
      retry_exact = ExactRouteMeasurement(control, recovered, false);
    } else {
      recovered = RunQ4_2Request(package_root, output_root + "/q56_fault_retry", route,
          fault_ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &request, -1, true);
      caught = recovered.injected_fault_caught &&
          recovered.injected_fault_message.find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos;
      rollback = recovered.rollback_snapshot_exact && recovered.fault_attempt_worker_pool_quiescent &&
                 recovered.injected_fault_before_state.committed_tokens == position &&
                 recovered.injected_fault_rollback_state.committed_tokens == position;
      unpublished = recovered.fault_attempt_token_unpublished &&
          recovered.fault_attempt_published_count_before == position - 24 &&
          recovered.fault_attempt_published_count_after == position - 24 &&
          recovered.fault_attempt_timestamp_count_before == position - 24 &&
          recovered.fault_attempt_timestamp_count_after == position - 24;
      retry_exact = ExactRouteMeasurement(control, recovered, false);
    }
    g_bq54_preserve_request_state_on_call = false;
    const bool quiescent = g_bq54_workers->quiescent();
    const char* expected_state = std::getenv("BQ56_FAULT_EXPECTED_STATE_SHA");
    const char* expected_hidden = std::getenv("BQ56_FAULT_EXPECTED_HIDDEN_SHA");
    const std::string recovered_state_sha = CanonicalCommittedStateDigest(recovered.final_state);
    const std::string recovered_hidden_sha = HashBufferSha256(recovered.final_hidden.data(),
                                                              recovered.final_hidden.size()*sizeof(float));
    const char* expected_ids = std::getenv("BQ56_FAULT_EXPECTED_IDS_SHA");
    const std::string recovered_ids_sha = HashBufferSha256(recovered.generated_token_ids.data(), recovered.generated_token_ids.size()*sizeof(int64_t));
    const bool independent_identity = expected_state && expected_hidden &&
        recovered_state_sha == expected_state && recovered_hidden_sha == expected_hidden &&
        (!kfault || (expected_ids && recovered_ids_sha == expected_ids));
    request.Reset(); const bool reset_zero = ZeroSnapshot(request.Snapshot()); request.Close();
    Require(independent_identity, "Q56 fault retry differs from independently audited GUD state/hidden identity");
    Require(caught && rollback && unpublished && retry_exact && quiescent && reset_zero &&
                g_bq54_cpu_fault_attempts_pass && g_bq54_cpu_fault_attempt_rows.size() == 1,
            "Q56 GUD fault rollback, unpublished ID, retry, drain or reset failed: " + site);
    std::ostringstream f;
    f << "{\"schema\":\"BQ56_GUD_FAULT_V1\",\"site\":" << Quote(site)
      << ",\"layer\":" << layer << ",\"position\":" << position
      << ",\"projection\":" << Quote(projection)
      << ",\"fault_caught\":true,\"rollback_exact\":true,\"no_ID_publication\":true,"
         "\"retry_matches_control\":true,\"drained\":true,\"reset_zero\":true,"
      << "\"independent_state_sha256\":" << Quote(recovered_state_sha)
      << ",\"independent_hidden_sha256\":" << Quote(recovered_hidden_sha) << '}';
    WriteText(output_root + (kfault ? "/BQ56_K_FAULT_V1.json" : "/BQ56_GUD_FAULT_V1.json"), f.str() + "\n");
    sample = recovered;
  } else if (mode == "cpu-fault" || mode == "q5-linear-fault") {
    const bool q55_linear_fault = mode == "q5-linear-fault";
    Require((q55_linear_fault
                 ? (g_bq54_mode == "LINEAR_FAULT" && g_bq55_qkv_migration_mode == "E1")
                 : (g_bq54_mode == "CPU_FAULT" && g_bq55_qkv_migration_mode == "OFF")) &&
                g_bq54_gdn_cpu == "HEADS4" && g_bq54_qkv_scope == "OFF" &&
                g_bq54_head_mask == "LEGACY" && g_bq54_workers != nullptr,
            "Q5 worker fault event has an invalid frozen strategy tuple");
    g_bq54_cpu_fault_attempt_rows.clear();
    g_bq54_cpu_fault_attempts_pass = true;
    const auto same_result = [](const RouteMeasurement& left, const RouteMeasurement& right) {
      return left.generated_token_ids == right.generated_token_ids &&
          left.final_position == right.final_position &&
          ExactVector(left.final_hidden, right.final_hidden) &&
          ExactSnapshot(left.final_state, right.final_state, false);
    };
    g_bq54_cpu_fault_progress_path = output_root +
        (q55_linear_fault ? "/BQ55_LINEAR_FAULT_PROGRESS.jsonl" : "/BQ54R_CPU_FAULT_PROGRESS.jsonl");
    WriteText(g_bq54_cpu_fault_progress_path, "");
    const auto append_cpu_fault_progress = [&](const std::string& stage_name,
                                                const RouteMeasurement* measurement,
                                                const std::string& detail) {
      std::ostringstream progress;
      progress << "{\"schema\":" << Quote(q55_linear_fault ?
          "BQ55_PREPARED_LINEAR_FAULT_PROGRESS_V01" : "BQ54R_CPU_FAULT_PROGRESS_V1")
          << ",\"event_id\":"
          << Quote(g_bq54_event_id) << ",\"stage\":" << Quote(stage_name)
          << ",\"detail\":" << Quote(detail);
      if (measurement != nullptr) {
        progress << ",\"published_ids\":[";
        for (std::size_t i = 0; i < measurement->generated_token_ids.size(); ++i)
          progress << (i ? "," : "") << measurement->generated_token_ids[i];
        progress << "],\"published_timestamps\":" << measurement->published_id_monotonic_ns.size()
            << ",\"final_position\":" << measurement->final_position
            << ",\"final_state_sha256\":"
            << (measurement->final_state.layers.empty() ? "null" :
                Quote(CanonicalCommittedStateDigest(measurement->final_state)));
      }
      progress << "}\n";
      AppendOwnedText(g_bq54_cpu_fault_progress_path, progress.str());
    };
    append_cpu_fault_progress("BEGIN", nullptr, "fixed four logical H04 requests");
    const RouteMeasurement control_p = RunQ4_2Request(package_root, output_root + "/cpu_control_p",
        route, ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms);
    append_cpu_fault_progress("CONTROL_P_COMPLETE", &control_p, "baseline control");
    state::RequestState prefill_fault_request(g_active_layers, run_spec.capacity);
    prefill_fault_request.Reset();
    const state::StateSnapshot prefill_before = prefill_fault_request.Snapshot();
    g_bq54_fault_injected = false;
    g_bq54_fault_position = 0;
    g_bq54_gdn_execution_context.inject_fault_once = !q55_linear_fault;
    g_bq54_gdn_execution_context.injected_fault_position = 0;
    bool prefill_fault_caught = false;
    std::string prefill_fault_message;
    g_bq54_preserve_request_state_on_call = true;
    if (q55_linear_fault)
      engines[0]->executor.arm_child_failure_once("gdn.qkv", 0, 1);
    try {
      (void)RunQ4_2Request(package_root, output_root + "/cpu_fault_p_attempt",
          route, ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &prefill_fault_request);
    } catch (const std::exception& error) {
      prefill_fault_message = error.what();
      prefill_fault_caught = q55_linear_fault
          ? prefill_fault_message.find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos
          : prefill_fault_message == "BQ54_CPU_FAULT layer0_head7_first_row_after_write";
    }
    append_cpu_fault_progress("P_FAULT_CAUGHT", nullptr, prefill_fault_message);
    g_bq54_preserve_request_state_on_call = false;
    const state::StateSnapshot prefill_after_rollback = prefill_fault_request.Snapshot();
    const bool prefill_rollback_exact = prefill_fault_caught &&
        ExactSnapshot(prefill_before, prefill_after_rollback, true) && prefill_fault_request.position() == 0;
    append_cpu_fault_progress("P_ROLLBACK_CHECKED", nullptr,
        prefill_rollback_exact ? "exact position-zero rollback" : "rollback check failed");
    RouteMeasurement recovered_p;
    bool prefill_recovery_exact = false;
    if (prefill_rollback_exact) {
      g_bq54_gdn_execution_context.inject_fault_once = false;
      g_bq54_preserve_request_state_on_call = true;
      recovered_p = RunQ4_2Request(package_root, output_root + "/cpu_fault_p_recovered",
          route, ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &prefill_fault_request);
      g_bq54_preserve_request_state_on_call = false;
      prefill_recovery_exact = same_result(control_p, recovered_p);
      sample = recovered_p;
      append_cpu_fault_progress("P_SAME_POSITION_RETRY_COMPLETE", &recovered_p,
          prefill_recovery_exact ? "exactly matches independent control" : "retry differs from control");
      prefill_fault_request.Close();
    } else prefill_fault_request.Close();
    bool control_d_done = false, decode_fault_caught = false, decode_rollback_exact = false;
    bool decode_recovery_exact = false;
    std::string decode_fault_message;
    RouteMeasurement control_d, recovered_d;
    if (prefill_recovery_exact) {
      control_d = RunQ4_2Request(package_root, output_root + "/cpu_control_d",
          route, ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms);
      control_d_done = true;
      append_cpu_fault_progress("CONTROL_D_COMPLETE", &control_d, "baseline Decode control");
      state::RequestState decode_fault_request(g_active_layers, run_spec.capacity);
      decode_fault_request.Reset();
      g_bq54_fault_injected = false;
      g_bq54_fault_position = 25;
      g_bq54_gdn_execution_context.inject_fault_once = !q55_linear_fault;
      g_bq54_gdn_execution_context.injected_fault_position = 25;
      g_bq54_preserve_request_state_on_call = true;
      if (q55_linear_fault)
        engines[0]->executor.arm_child_failure_once("gdn.qkv", 25, 1);
      recovered_d = RunQ4_2Request(package_root, output_root + "/cpu_fault_d_recovered",
          route, ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs,
          &graph_engine_load_ms, &decode_fault_request, -1, true);
      g_bq54_preserve_request_state_on_call = false;
      decode_fault_message = recovered_d.injected_fault_message;
      decode_fault_caught = recovered_d.injected_fault_caught &&
          (q55_linear_fault
              ? decode_fault_message.find("BQ55_PREPARED_LINEAR_CHILD_FAULT") != std::string::npos
              : decode_fault_message == "BQ54_CPU_FAULT layer0_head7_first_row_after_write");
      decode_rollback_exact = recovered_d.rollback_snapshot_exact &&
          recovered_d.fault_attempt_token_unpublished &&
          recovered_d.fault_attempt_published_count_before == 1 &&
          recovered_d.fault_attempt_published_count_after == 1 &&
          recovered_d.fault_attempt_timestamp_count_before == 1 &&
          recovered_d.fault_attempt_timestamp_count_after == 1 &&
          recovered_d.fault_attempt_worker_pool_quiescent &&
          recovered_d.final_position == static_cast<std::size_t>(g_prefill_tokens + 15);
      decode_recovery_exact = decode_fault_caught && decode_rollback_exact &&
          same_result(control_d, recovered_d);
      sample = recovered_d;
      append_cpu_fault_progress("D_FAULT_AND_SAME_POSITION_RETRY_COMPLETE", &recovered_d,
          decode_recovery_exact ? "position-25 rollback and replay match control" :
              (decode_fault_message.empty() ? "Decode fault path incomplete" : decode_fault_message));
      decode_fault_request.Close();
    }
    g_bq54_gdn_execution_context.inject_fault_once = false;
    g_bq54_gdn_execution_context.audit_heads = false;
    const bool complete_attempt_evidence = g_bq54_cpu_fault_attempt_rows.size() == 2 &&
        g_bq54_cpu_fault_attempts_pass;
    std::uint64_t linear_failed_jobs_total = 0;
    for (const auto& lane : g_bq54_workers->Stats())
      linear_failed_jobs_total += lane.linear_failed_jobs;
    const bool worker_failure_count_matches = q55_linear_fault
        ? linear_failed_jobs_total == 2u : linear_failed_jobs_total == 0u;
    std::ostringstream fault_report;
    const char* event_id_env = std::getenv("BQ55_EVENT_ID");
    if (!event_id_env || !event_id_env[0]) event_id_env = std::getenv("BQ54R_EVENT_ID");
    const std::string cpu_fault_event_id = event_id_env && event_id_env[0] ? event_id_env :
        (q55_linear_fault ? "BQ55-LINEAR-FAULT-UNSPECIFIED" : "BQ54R-CPU-FAULT-UNSPECIFIED");
    const auto token_ids_json = [](const std::vector<std::int64_t>& ids_value) {
      std::ostringstream out; out << '[';
      for (std::size_t i = 0; i < ids_value.size(); ++i) out << (i ? "," : "") << ids_value[i];
      out << ']'; return out.str();
    };
    fault_report << std::boolalpha << "{\"schema\":" << Quote(q55_linear_fault ?
        "BQ55_PREPARED_LINEAR_FAULT_ACCEPTANCE_V01" : "BQ54R_CPU_FAULT_ACCEPTANCE_V02")
        << ",\"event_id\":"
        << Quote(cpu_fault_event_id) << ','
        << "\"logical_requests\":4,\"runner_calls_including_prefill_retry\":" << request_index
        << ",\"successful_head_calls_expected\":64,\"prefill_fault\":{\"caught\":" << prefill_fault_caught
        << ",\"message\":" << Quote(prefill_fault_message)
        << ",\"position_before_fault\":" << prefill_before.committed_tokens
        << ",\"position_after_rollback\":" << prefill_fault_request.position()
        << ",\"state_before_sha256\":" << Quote(CanonicalCommittedStateDigest(prefill_before))
        << ",\"state_after_rollback_sha256\":" << Quote(CanonicalCommittedStateDigest(prefill_after_rollback))
        << ",\"rollback_exact_position_zero\":" << prefill_rollback_exact
        << ",\"worker_pool_quiescent_after_exception\":" << g_bq54_workers->quiescent()
        << ",\"recovered_ids_state_equal_control\":" << prefill_recovery_exact
        << ",\"control_p_count\":" << control_p.generated_token_ids.size()
        << ",\"recovered_p_count\":" << recovered_p.generated_token_ids.size()
        << ",\"control_p_ids\":" << token_ids_json(control_p.generated_token_ids)
        << ",\"recovered_p_ids\":" << token_ids_json(recovered_p.generated_token_ids)
        << ",\"control_p_final_state_sha256\":" << Quote(CanonicalCommittedStateDigest(control_p.final_state))
        << ",\"recovered_p_final_state_sha256\":" << Quote(CanonicalCommittedStateDigest(recovered_p.final_state))
        << ",\"recovered_p_final_position\":" << recovered_p.final_position << "}"
        << ",\"decode_control_completed\":" << control_d_done
        << ",\"decode_fault\":{\"caught\":" << decode_fault_caught
        << ",\"message\":" << Quote(decode_fault_message)
        << ",\"position_before_fault\":" << recovered_d.injected_fault_before_state.committed_tokens
        << ",\"position_after_rollback\":" << recovered_d.injected_fault_rollback_state.committed_tokens
        << ",\"state_before_sha256\":" << Quote(CanonicalCommittedStateDigest(recovered_d.injected_fault_before_state))
        << ",\"state_after_rollback_sha256\":" << Quote(CanonicalCommittedStateDigest(recovered_d.injected_fault_rollback_state))
        << ",\"rollback_exact_position_25_and_no_token_publication\":" << decode_rollback_exact
        << ",\"worker_pool_quiescent_after_exception\":" << recovered_d.fault_attempt_worker_pool_quiescent
        << ",\"recovered_ids_state_equal_control\":" << decode_recovery_exact
        << ",\"control_d_count\":" << control_d.generated_token_ids.size()
        << ",\"recovered_d_count\":" << recovered_d.generated_token_ids.size()
        << ",\"control_d_ids\":" << token_ids_json(control_d.generated_token_ids)
        << ",\"recovered_d_ids\":" << token_ids_json(recovered_d.generated_token_ids)
        << ",\"control_d_final_state_sha256\":" << Quote(CanonicalCommittedStateDigest(control_d.final_state))
        << ",\"recovered_d_final_state_sha256\":" << Quote(CanonicalCommittedStateDigest(recovered_d.final_state))
        << ",\"recovered_d_final_position\":" << recovered_d.final_position
        << ",\"fault_attempt_unpublished_checks\":[";
    for (std::size_t i = 0; i < g_bq54_cpu_fault_attempt_rows.size(); ++i)
      fault_report << (i ? "," : "") << g_bq54_cpu_fault_attempt_rows[i];
    fault_report << "]}"
        << ",\"fault_attempts_complete_and_unpublished\":" << complete_attempt_evidence
        << ",\"linear_failed_jobs_total\":" << linear_failed_jobs_total
        << ",\"worker_failure_count_matches_injection_count\":" << worker_failure_count_matches
        << ",\"status\":\"" << ((prefill_rollback_exact && prefill_recovery_exact &&
             decode_recovery_exact && complete_attempt_evidence && worker_failure_count_matches)
            ? "PASS" : "FAIL_OR_INCOMPLETE") << "\"}";
    cpu_fault_report_json = fault_report.str();
    WriteText(output_root + (q55_linear_fault ? "/BQ55_LINEAR_FAULT_RESULT.json" :
        "/BQ54R_CPU_FAULT_RESULT.json"), cpu_fault_report_json + "\n");
    append_cpu_fault_progress("COMPLETE", nullptr,
        (prefill_rollback_exact && prefill_recovery_exact && decode_recovery_exact && complete_attempt_evidence)
            ? "PASS" : "FAIL_OR_INCOMPLETE");
    rows.push_back(cpu_fault_report_json);
  } else if (mode == "q56-l1-cells") {
    Require(g_bq54_mode == "BENCH" && g_bq54_gdn_cpu == "HEADS4" && g_bq55_qkv_migration_mode == "E1" &&
                route == "H24_GREEDY_MM" && engines.size() == 24,
            "Q56 L1 cells require frozen B and replacement context");
    rows.push_back(RunQ56L1ReplacementCells(output_root, engines[1].get(), g_bq54_workers.get()));
    sample.final_position = 0;
  } else if (mode == "init-only") {
    sample.final_position = 0;
  } else if (mode == "q5-once" || mode == "q5-audit-once" || mode == "q5-profile-once") {
    const char* prompt_case_env = std::getenv("BQ51_PROMPT_CASE");
    const std::string prompt_case = prompt_case_env == nullptr ? "A" : prompt_case_env;
    Require(prompt_case == "A" || prompt_case == "B", "BQ51_PROMPT_CASE must be A or B");
    if (g_bq55_capture_ffn_fixtures)
      Require(prompt_case == "A" && mode == "q5-once",
              "Q5-5 canonical FFN fixture capture is one H04 q5-once request");
    g_bq54_request_phase = g_bq55_capture_head_fixtures ? "CAPTURE" : "MEASURE";
    g_bq54_request_prompt_case = prompt_case;
    g_bq54_request_index = 0;
    state::RequestState one_request(g_active_layers, run_spec.capacity);
    sample = RunQ4_2Request(package_root, output_root, route, ids, feedback, engines, false,
        request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms, &one_request);
    RequireGreedyMeasurementCommitted(sample, one_request, run_spec, "Q5-1 one-request protocol");
    Q5AuditStateEvidence(sample.final_state);
    std::ostringstream qrow;
    qrow << std::setprecision(12) << "{\"sequence\":0,\"request_index\":0,\"phase\":"
         << Quote(mode == "q5-audit-once" ? "AUDIT" : mode == "q5-profile-once" ? "DIAGNOSTIC" : "MEASURE")
         << ",\"prompt_case\":" << Quote(prompt_case) << ",\"is_engine_first\":true"
         << ",\"isolation\":\"explicit_full_reset\",\"check_policy\":" << Quote(g_bq51_check_policy)
         << ",\"stop_policy\":" << Quote(g_bq51_stop_policy) << ",\"published_ids\":[";
    for (std::size_t i = 0; i < sample.generated_token_ids.size(); ++i)
      qrow << (i ? "," : "") << sample.generated_token_ids[i];
    qrow << "],\"published_id_monotonic_ns\":[";
    for (std::size_t i = 0; i < sample.published_id_monotonic_ns.size(); ++i)
      qrow << (i ? "," : "") << sample.published_id_monotonic_ns[i];
    qrow << "],\"t_accept_monotonic_ns\":" << sample.t_accept_monotonic_ns
         << ",\"t_first_id_monotonic_ns\":" << sample.t_first_publish_monotonic_ns
         << ",\"t_last_id_monotonic_ns\":" << sample.t_last_publish_monotonic_ns
         << ",\"t_return_monotonic_ns\":" << sample.t_return_monotonic_ns
         << ",\"generated_token_count\":" << sample.generated_token_ids.size()
         << ",\"stop_reason\":" << Quote(sample.generation_stop_reason)
         << ",\"final_position\":" << sample.final_position
         << ",\"id_receiver\":{\"requested\":" << (g_bq51_mode_active ? "true" : "false")
         << ",\"cap\":" << sample.id_receiver.cap
         << ",\"id_storage_ready_before_accept\":" << (sample.id_receiver.id_storage_ready ? "true" : "false")
         << ",\"timestamp_storage_ready_before_accept\":" << (sample.id_receiver.timestamp_storage_ready ? "true" : "false")
         << ",\"id_capacity_before\":" << sample.id_receiver.id_capacity_before
         << ",\"timestamp_capacity_before\":" << sample.id_receiver.timestamp_capacity_before
         << ",\"id_capacity_after\":" << sample.id_receiver.id_capacity_after
         << ",\"timestamp_capacity_after\":" << sample.id_receiver.timestamp_capacity_after
         << ",\"id_base_before\":" << sample.id_receiver.id_base_before
         << ",\"id_base_after\":" << sample.id_receiver.id_base_after
         << ",\"timestamp_base_before\":" << sample.id_receiver.timestamp_base_before
         << ",\"timestamp_base_after\":" << sample.id_receiver.timestamp_base_after
         << ",\"base_addresses_stable\":"
         << ((sample.id_receiver.id_base_before == sample.id_receiver.id_base_after &&
              sample.id_receiver.timestamp_base_before == sample.id_receiver.timestamp_base_after) ? "true" : "false")
         << ",\"paired_lengths\":" << (sample.id_receiver.paired_lengths ? "true" : "false")
         << ",\"published_count\":" << sample.id_receiver.published_count
         << ",\"no_growth\":" << (sample.id_receiver.no_growth ? "true" : "false") << "}"
         << ",\"committed_state_probe\":"
         << (sample.final_state.layers.empty() ? std::string("null") : CommittedStateProbeJson(sample.final_state))
         << ",\"prefill_ids\":[";
    for (std::size_t i = 0; i < ids.size(); ++i) qrow << (i ? "," : "") << ids[i];
    qrow << "]}";
    rows.push_back(qrow.str());
    one_request.Close();
  } else if (mode == "q5-sequence") {
    Require(timing_round == 1 || timing_round == 2, "Q5-1 sequence id must be 1 or 2");
    const std::vector<int64_t>& ids_a = ids;
    const std::vector<int64_t>& ids_b = q5_ids_b;
    struct SequenceItem { const char* phase; const char* prompt; const std::vector<int64_t>* ids; };
    std::vector<SequenceItem> order;
    if (timing_round == 1) {
      order = {{"FIRST", "A", &ids_a}, {"WARMUP", "B", &ids_b}, {"WARMUP", "A", &ids_a},
               {"MEASURE", "A", &ids_a}, {"MEASURE", "B", &ids_b}};
    } else {
      order = {{"FIRST", "B", &ids_b}, {"WARMUP", "A", &ids_a}, {"WARMUP", "B", &ids_b},
               {"MEASURE", "B", &ids_b}, {"MEASURE", "A", &ids_a}};
    }
    struct QualityCase { std::string label, id_path, id_sha, feedback_path, feedback_sha; std::vector<int64_t> tokens, feedback; };
    std::vector<QualityCase> quality_cases;
    const char* batch_path=std::getenv("BQ57_QUALITY_BATCH");
    const bool quality_batch=batch_path && *batch_path;
    std::string quality_role;
    if (quality_batch) {
      const char* batch_sha=std::getenv("BQ57_QUALITY_BATCH_SHA");const char* role=std::getenv("BQ57_QUALITY_ROLE");
      Require(batch_sha && role && adapter::sha256_file(batch_path)==batch_sha && (g_bq54_mode=="BENCH" || (g_bq54_mode=="AUDIT" && std::getenv("BQ57_REPEAT_CAPTURE"))) &&
              (g_bq51_stop_policy=="NATURAL" || (g_bq51_stop_policy=="CAP_ONLY" && std::getenv("BQ57_ENGINEERING_CAP") && std::getenv("BQ57_REPEAT_CAPTURE") && g_bq54_mode=="AUDIT")) &&
              g_bq57_head_diag_policy=="CLEAN" && !bq57profile::mode,
              "BQ57 quality requires frozen list, NATURAL, CLEAN, no profile");
      quality_role=role;Require(quality_role=="CONTROL_AUTO" || quality_role=="CANDIDATE_AUTO" || quality_role=="CANDIDATE_REPLAY", "BQ57 quality role invalid");
      std::ifstream batch(batch_path);Require(static_cast<bool>(batch),"BQ57 quality batch open failure");
      quality_cases.reserve(40);std::set<std::string> labels;std::string line;
      while(std::getline(batch,line)) {
        if (line.empty()) continue;
        const auto cols=SplitExact(line,'|');Require(cols.size()==5,"BQ57 quality manifest column count");
        QualityCase q{cols[0],cols[1],cols[2],cols[3],cols[4],{}, {}};
        Require(!q.label.empty() && labels.insert(q.label).second && adapter::sha256_file(q.id_path)==q.id_sha, "BQ57 quality input identity mismatch");
        q.tokens=ReadI64(q.id_path);Require(q.tokens.size()==25 && std::all_of(q.tokens.begin(),q.tokens.end(),[](int64_t v){return v>=0 && v<248320;}),"BQ57 quality input invalid");
        if(quality_role=="CANDIDATE_REPLAY") {
          Require(q.feedback_path!="-" && adapter::sha256_file(q.feedback_path)==q.feedback_sha,"BQ57 replay control IDs identity mismatch");
          q.feedback=ReadI64(q.feedback_path);Require(!q.feedback.empty() && q.feedback.size()<=16 && std::all_of(q.feedback.begin(),q.feedback.end(),[](int64_t v){return v>=0 && v<248320;}),"BQ57 replay feedback invalid");
        } else Require(q.feedback_path=="-" && q.feedback_sha=="-","BQ57 autonomous quality must not have feedback");
        quality_cases.push_back(std::move(q));
      }
      Require(!quality_cases.empty() && quality_cases.size()<=40,"BQ57 quality batch size invalid");
      Require(!bq622::repeat_audit || quality_cases.size()==20,"BQ623 repeat audit requires 20 targets");
      if (g_bq62_fault) { Require(quality_cases.size()==2 && quality_cases[0].tokens==quality_cases[1].tokens,"BQ62 fault requires control and target with identical prompt"); order.clear(); }
      else order={{"WARMUP","A",&ids_a},{"WARMUP","B",&ids_b}};
      for(const auto& q:quality_cases)order.push_back({"QUALITY",q.label.c_str(),&q.tokens});
    }
    state::RequestState sequence_request(g_active_layers, run_spec.capacity);
    for (std::size_t i = 0; i < order.size(); ++i) {
      const SequenceItem& item = order[i];
      g_bq54_request_phase = item.phase;
      g_bq54_request_prompt_case = item.prompt;
      if (bq58::conv_audit || bq58::block_workspace_audit) { bq58::conv_audit_case = item.prompt; bq58::conv_audit_phase = item.phase; }
      g_bq54_request_index = i;
      bq510::capture_case=(std::getenv("BQ510_CAPTURE_ROOT") && std::string(item.phase)=="QUALITY" && (std::string(item.prompt)=="H04" || std::string(item.prompt)=="Q48"))?item.prompt:"";
      bq511::capture_case=(!bq511::capture_root.empty() && std::string(item.phase)=="QUALITY") ? item.prompt : "";
      g_bq54_head_detail_final_target_request = g_bq54_mode == "HEAD_DETAIL" &&
          std::string(item.phase) == "MEASURE" && i + 1 == order.size();
      g_bq54_gdn_execution_context.audit_heads =
          g_bq54_mode == "AUDIT" && g_bq54_gdn_cpu == "HEADS4" &&
          (std::string(item.phase) == "MEASURE" || (quality_batch && std::string(item.phase) == "QUALITY" && bq642::neon_prefill));
      g_bq54_identity_capture =
          (g_bq54_mode == "AUDIT" || g_bq54_mode == "HEAD_DETAIL") &&
          (std::string(item.phase) == "MEASURE" ||
           (g_bq54_mode == "AUDIT" && std::getenv("BQ56_FFN_REFERENCE_ROOT")));
      g_bq57_head_request_sha_calls = 0;
      std::ofstream logits_stream, repeat_stream;std::string quality_logits_path;
      if (quality_batch && std::string(item.phase)=="QUALITY") {
        const auto& q=quality_cases.at(i-(g_bq62_fault?0:2));
        if(quality_role=="CANDIDATE_REPLAY")g_bq57_replay_feedback=&q.feedback;
        if(quality_role!="CANDIDATE_AUTO" || std::getenv("BQ57_REPEAT_CAPTURE")) {
          quality_logits_path=output_root+"/quality_data/"+q.label+".logits.f32le.bin";
          MakeDir(output_root+"/quality_data");logits_stream.open(quality_logits_path,std::ios::binary|std::ios::out|std::ios::trunc);
          Require(static_cast<bool>(logits_stream),"BQ57 cannot open quality logits");g_bq57_quality_logits=&logits_stream;
        }
        if(std::getenv("BQ57_REPEAT_CAPTURE")) {
          const std::string state_path=output_root+"/quality_data/"+q.label+".state_sequence.bin";
          repeat_stream.open(state_path,std::ios::binary|std::ios::out|std::ios::trunc);
          Require(static_cast<bool>(repeat_stream),"BQ57 cannot open repeat state stream");g_bq57_repeat_states=&repeat_stream;
        }
      }
      if (bq57profile::mode) {
        bq57profile::coordinator_count=0; bq57profile::generation=0;
        std::memset(bq57profile::lane_count,0,sizeof(bq57profile::lane_count));
        std::memset(bq57profile::overflow,0,sizeof(bq57profile::overflow));
        std::memset(bq57profile::coordinator,0,sizeof(bq57profile::coordinator));
        std::memset(bq57profile::lanes,0,sizeof(bq57profile::lanes));
      }
      const char* q510_fault=std::getenv("BQ510_FAULT_GROUP");
      const bool q510_inject=q510_fault && std::string(item.phase)=="QUALITY";
      state::StateSnapshot q510_before;
      const std::size_t q510_position=std::string(item.prompt)=="H04"?0:25;
      if(q510_inject) {
        Require(g_bq54_mode=="AUDIT" && quality_cases.size()==2 && g_bq54_workers,"Q510 fault requires two-target numerical AUDIT");
        sequence_request.Reset();q510_before=sequence_request.Snapshot();g_bq54_preserve_request_state_on_call=true;
        g_bq54_fault_position=q510_position;bq510::fault_layer=q510_position?20:0;bq510::fault_position=q510_position;
        bq510::fault_fired=false;bq58::head_fault_detected=false;
        g_bq54_cpu_fault_attempt_rows.clear();g_bq54_cpu_fault_attempts_pass=true;
        g_bq54_cpu_fault_progress_path=output_root+"/BQ510_FAULT_ATTEMPTS.jsonl";
        std::string group=q510_fault;if(group=="T")group=q510_position?"F":"C";
        if(group=="C") {Require(bq510::Rec(q510_position?1:25)!=0,"Q510 CPU fault inactive route");bq510::cpu_fault_armed=true;}
        else if(group=="ZB" && q510_position) bq510::split_fault_armed=true;
        else {
          const std::string name=group=="F"?"ffn.gu":group=="O"?"gdn.out":group=="ZA"?"gdn.z":"gdn.qkvz";
          Require(engines.at(bq510::fault_layer)->q510_owners.count(name),"Q510 selected fault missing owner");
          engines.at(bq510::fault_layer)->executor.arm_child_failure_once(name,q510_position,q510_position?2:1);
        }
      }
      const bool q62_inject=g_bq62_fault && i==1;
      state::StateSnapshot q62_before;
      if (q62_inject && g_bq62_fault==7) {
        sequence_request.Reset();q62_before=sequence_request.Snapshot();g_bq54_preserve_request_state_on_call=true;
        g_bq54_fault_position=0;g_bq54_cpu_fault_progress_path=output_root+"/BQ62_F7_ATTEMPTS.jsonl";
        static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend)->ArmFault(1,1,0);
      }
      RouteMeasurement current;
      bool q510_p_caught=false;
      try {
        current=RunQ4_2Request(package_root,output_root,route,*item.ids,feedback,engines,false,request_index++,prefill_graphs,decode_graphs,&graph_engine_load_ms,&sequence_request,-1,(q510_inject&&q510_position==25)||(q62_inject && g_bq62_fault!=7));
      } catch(const std::exception& ex) {
        if (q62_inject && g_bq62_fault==7 && bq58::head_fault_detected && std::string(ex.what()).find("BQ58_HEAD_FAULT_DRAINED")!=std::string::npos) {
          Require(ExactSnapshot(q62_before,sequence_request.Snapshot(),true) && sequence_request.position()==0 && g_bq54_workers->quiescent(),"BQ62 F7 rollback/drain failed");
          g_bq62_fault_fired=true;bq58::head_fault_detected=false;
          current=RunQ4_2Request(package_root,output_root,route,*item.ids,feedback,engines,false,request_index++,prefill_graphs,decode_graphs,&graph_engine_load_ms,&sequence_request);
          g_bq54_preserve_request_state_on_call=false;
        } else {
        if(!q510_inject || q510_position!=0 || std::string(ex.what()).find("BQ55_PREPARED_LINEAR_CHILD_FAULT")==std::string::npos)throw;
        q510_p_caught=true;
        Require(ExactSnapshot(q510_before,sequence_request.Snapshot(),true) && sequence_request.position()==0 && g_bq54_workers->quiescent(),"Q510 P rollback/drain failed");
        current=RunQ4_2Request(package_root,output_root,route,*item.ids,feedback,engines,false,request_index++,prefill_graphs,decode_graphs,&graph_engine_load_ms,&sequence_request);
        }
      }
      if (q62_inject) Require(g_bq62_fault_fired && (g_bq62_fault==7 || current.injected_fault_caught),"BQ62 fault did not fire and retry");
      if(q510_inject) {
        const bool caught=q510_position?current.injected_fault_caught:q510_p_caught;
        const bool rollback=q510_position?current.rollback_snapshot_exact:true;
        const bool unpublished=q510_position?current.fault_attempt_token_unpublished:true;
        Require(caught && rollback && unpublished && g_bq54_workers->quiescent(),"Q510 fault incomplete rollback or publication evidence");
        AppendOwnedText(output_root+"/BQ510_FAULT_RESULTS.jsonl","{\"case\":"+Quote(item.prompt)+",\"group\":"+Quote(q510_fault)+",\"position\":"+std::to_string(q510_position)+",\"caught\":true,\"rollback_exact\":true,\"unpublished\":true,\"drained\":true,\"same_engine_request_retry\":true}\n");
        g_bq54_preserve_request_state_on_call=false;bq58::head_fault_detected=false;
      }
      if (quality_batch && std::string(item.phase)=="QUALITY") {
        g_bq57_quality_logits=nullptr;g_bq57_replay_feedback=nullptr;g_bq57_repeat_states=nullptr;
        if(repeat_stream.is_open()){repeat_stream.flush();Require(static_cast<bool>(repeat_stream),"BQ57 repeat state flush failed");repeat_stream.close();}
        if(logits_stream.is_open()) {logits_stream.flush();Require(static_cast<bool>(logits_stream),"BQ57 quality logits flush failed");logits_stream.close();}
        const auto& q=quality_cases.at(i-(g_bq62_fault?0:2));const std::string ids_path=output_root+"/quality_data/"+q.label+".ids.i64le.bin";
        WriteOwnedBytes(ids_path,current.generated_token_ids.data(),current.generated_token_ids.size()*sizeof(int64_t));
        std::ostringstream quality;quality<<"{\"schema\":\"BQ57_QUALITY_REQUEST_V1\",\"case\":"<<Quote(q.label)<<",\"role\":"<<Quote(quality_role)
          <<",\"input_sha256\":"<<Quote(q.id_sha)<<",\"ids_sha256\":"<<Quote(adapter::sha256_file(ids_path))
          <<",\"generated_count\":"<<current.generated_token_ids.size()<<",\"final_position\":"<<current.final_position
          <<",\"stop_reason\":"<<Quote(current.generation_stop_reason)<<",\"logits_path\":"<<(quality_logits_path.empty()?"null":Quote(quality_logits_path))
          <<",\"logits_sha256\":"<<(quality_logits_path.empty()?"null":Quote(adapter::sha256_file(quality_logits_path)))
          <<",\"final_state_sha256\":"<<(std::getenv("BQ57_REPEAT_CAPTURE") ? Quote(CanonicalCommittedStateDigest(current.final_state)) : "null")
          <<",\"final_hidden_sha256\":"<<(std::getenv("BQ57_REPEAT_CAPTURE") ? Quote(HashBufferSha256(current.final_hidden.data(),current.final_hidden.size()*sizeof(float))) : "null")
          <<",\"feedback_ids\":[";
        if(quality_role=="CANDIDATE_REPLAY")for(std::size_t k=0;k+1<q.feedback.size();++k)quality<<(k?",":"")<<q.feedback[k];
        quality<<"]}";AppendOwnedText(output_root+"/BQ57_QUALITY_ROWS.jsonl",quality.str()+"\n");
      }
      if (bq622::repeat_audit) {
        const std::size_t fd=CountFds(), rss=CurrentRssKiB();
        auto* shard=static_cast<bq58::ShardedLanguageHeadBackend*>(g_active_language_head_backend);
        Require(shard && g_bq54_workers && g_bq54_workers->quiescent(),"BQ623 repeat owner/drain failure");
        std::ostringstream endpoint;
        endpoint << "{\"request_index\":" << i << ",\"phase\":" << Quote(item.phase)
                 << ",\"case\":" << Quote(item.prompt) << ",\"request_generation\":" << sequence_request.generation()
                 << ",\"transaction_epoch\":" << sequence_request.transaction_epoch() << ",\"position\":" << sequence_request.position()
                 << ",\"capacity\":" << sequence_request.capacity() << ",\"worker_quiescent\":true"
                 << ",\"head_calls\":" << shard->calls() << ",\"head_workspace_bytes\":" << shard->workspace_bytes()
                 << ",\"matmul_owner_count\":" << g_init_context_count
                 << ",\"fd_count\":" << (fd?std::to_string(fd):"null")
                 << ",\"rss_kib\":" << (rss?std::to_string(rss):"null") << "}";
        AppendOwnedText(output_root+"/BQ623_REPEAT_ENDPOINTS.jsonl",endpoint.str()+"\n");
      }
      if (bq57profile::mode) {
        for(bool overflow:bq57profile::overflow) Require(!overflow,"BQ57 profile buffer overflow");
        const std::string prefix=output_root+"/BQ57_PROFILE_REQUEST_"+std::to_string(i);
        WriteOwnedBytes(prefix+".coordinator.bin",bq57profile::coordinator,bq57profile::coordinator_count*sizeof(bq57profile::Record));
        for(int lane=0;lane<3;++lane) WriteOwnedBytes(prefix+".lane"+std::to_string(lane)+".bin",bq57profile::lanes[lane],bq57profile::lane_count[lane]*sizeof(bq57profile::Record));
        WriteText(prefix+".json","{\"record_size\":"+std::to_string(sizeof(bq57profile::Record))+",\"mode\":"+Quote(bq57profile::mode==1?"COARSE":"DETAIL")+",\"coordinator_count\":"+std::to_string(bq57profile::coordinator_count)+",\"overflow\":false}\n");
      }
      g_bq54_head_detail_final_target_request = false;
      g_bq54_gdn_execution_context.audit_heads = false;
      g_bq54_identity_capture = false;
      if (!quality_batch || quality_role!="CANDIDATE_REPLAY" || std::string(item.phase)!="QUALITY")
        RequireGreedyMeasurementCommitted(current, sequence_request, run_spec, "Q5-1 sequence request");
      if (std::string(item.phase) == "WARMUP") warmup_total_ms.push_back(current.total_ms);
      if (std::string(item.phase) == "MEASURE" || std::string(item.phase)=="QUALITY") sample = current;
      std::ostringstream qrow;
      qrow << std::setprecision(12) << "{\"head_diag_policy\":" << Quote(g_bq57_head_diag_policy)
           << ",\"head_request_sha_calls\":" << g_bq57_head_request_sha_calls << ",\"sequence\":" << timing_round << ",\"request_index\":" << i
           << ",\"phase\":" << Quote(item.phase) << ",\"prompt_case\":" << Quote(item.prompt)
           << ",\"is_engine_first\":" << (i == 0 ? "true" : "false")
           << ",\"isolation\":\"explicit_full_reset\",\"check_policy\":" << Quote(g_bq51_check_policy)
           << ",\"stop_policy\":" << Quote(g_bq51_stop_policy) << ",\"published_ids\":[";
      for (std::size_t k = 0; k < current.generated_token_ids.size(); ++k)
        qrow << (k ? "," : "") << current.generated_token_ids[k];
      qrow << "],\"published_id_monotonic_ns\":[";
      for (std::size_t k = 0; k < current.published_id_monotonic_ns.size(); ++k)
        qrow << (k ? "," : "") << current.published_id_monotonic_ns[k];
      qrow << "],\"t_accept_monotonic_ns\":" << current.t_accept_monotonic_ns
           << ",\"t_first_id_monotonic_ns\":" << current.t_first_publish_monotonic_ns
           << ",\"t_last_id_monotonic_ns\":" << current.t_last_publish_monotonic_ns
           << ",\"t_return_monotonic_ns\":" << current.t_return_monotonic_ns
           << ",\"generated_token_count\":" << current.generated_token_ids.size()
           << ",\"stop_reason\":" << Quote(current.generation_stop_reason)
           << ",\"final_position\":" << current.final_position
           << ",\"committed_state_probe\":"
           << (current.final_state.layers.empty() ? std::string("null") : CommittedStateProbeJson(current.final_state))
           << ",\"bq54_identity\":{\"head_calls\":[";
      for (std::size_t k = 0; k < current.bq54_head_identity_rows.size(); ++k)
        qrow << (k ? "," : "") << current.bq54_head_identity_rows[k];
      qrow << "],\"committed_steps\":[";
      for (std::size_t k = 0; k < current.bq54_committed_identity_rows.size(); ++k)
        qrow << (k ? "," : "") << current.bq54_committed_identity_rows[k];
      qrow << "]},\"prefill_ids\":[";
      for (std::size_t k = 0; k < item.ids->size(); ++k) qrow << (k ? "," : "") << (*item.ids)[k];
      qrow << "]}";
      rows.push_back(qrow.str());
    }
    sequence_request.Close();
  } else if (mode == "head-audit") {
    state::RequestState audit_request(g_active_layers, run_spec.capacity);
    const RouteMeasurement control = RunQ4_2Request(package_root, output_root + "/head_control", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms);
    const RouteMeasurement retried = RunQ4_2Request(package_root, output_root + "/head_fault", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request, -1, true, false, false, 25);
    const bool rollback = retried.precommit_fault_caught && retried.precommit_fault_snapshot_exact &&
                          retried.precommit_fault_position == 25;
    const bool retry_matches = ExactRouteMeasurement(control, retried);
    const std::size_t position_after_retry = audit_request.position();
    audit_request.Reset();
    const bool reset_zero = ZeroSnapshot(audit_request.Snapshot());
    const RouteMeasurement replay = RunQ4_2Request(package_root, output_root + "/head_replay", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request);
    const bool replay_matches = ExactRouteMeasurement(control, replay, false);
    audit_request.Close();
    Require(rollback && retry_matches && position_after_retry == 26 && reset_zero && replay_matches,
            "language-head precommit failure did not roll back, retry and reset/replay against independent control");
    sample = control;
    transaction_audit_json = "{\"schema\":\"BQ411_LANGUAGE_HEAD_PRECOMMIT_AUDIT_V01\","
        "\"route\":\"H24_HEAD_AUDIT_MIX\",\"fault_after_full_vocab_head_and_argmax_before_state_commit\":true,"
        "\"failure_point\":" + Quote(retried.precommit_fault_message) +
        ",\"fault_caught\":true,\"last_committed_position_after_rollback\":25,"
        "\"all_24_layer_states_rollback_exact\":true,\"selected_token_not_published_before_commit\":true,"
        "\"same_position_retry_matches_independent_control_hidden_states_and_token_ids\":true,"
        "\"position_after_retry\":" + std::to_string(position_after_retry) +
        ",\"reset_zero_exact\":" + (reset_zero ? "true" : "false") +
        ",\"reset_replay_matches_control\":" + (replay_matches ? "true" : "false") + "}";
  } else if (mode == "greedy-audit") {
    Require(g_fault_point.empty() && g_fault_matmul_context_after == 0,
            "greedy-audit uses only its internal RequestState fault points");
    const RouteMeasurement control = RunQ4_2Request(package_root, output_root + "/control", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms);
    Require(control.generated_token_ids.size() >= 3,
            "D26 precommit qualification requires at least three committed Greedy outputs");
    state::RequestState audit_request(g_active_layers, run_spec.capacity);
    const RouteMeasurement d25 = RunQ4_2Request(package_root, output_root + "/d25_gdn_staged_fault", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request, 0, true, false, false, -1, false, 25);
    const bool d25_fault_valid = d25.injected_fault_caught && d25.rollback_snapshot_exact &&
        d25.fault_attempt_token_unpublished && !d25.fault_attempt_head_selected_token &&
        d25.fault_attempt_published_count_before == d25.fault_attempt_published_count_after &&
        d25.injected_fault_before_state.committed_tokens == run_spec.prefill_tokens &&
        ExactFaCommittedPrefix(control.prefill_state, d25.injected_fault_rollback_state,
                               run_spec.prefill_tokens);
    const bool d25_retry_matches_control = ExactRouteMeasurement(control, d25, false);
    const std::size_t position_after_d25_retry = audit_request.position();
    Require(d25_fault_valid && d25_retry_matches_control && position_after_d25_retry == d25.final_position,
            "D25 GDN staged-state fault failed rollback, unpublished-token or same-position retry qualification");
    audit_request.Reset();
    const bool d25_reset_zero = ZeroSnapshot(audit_request.Snapshot());
    const RouteMeasurement d25_replay = RunQ4_2Request(package_root, output_root + "/d25_reset_replay", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request);
    const bool d25_reset_replay_matches = ExactRouteMeasurement(control, d25_replay, false);
    Require(d25_reset_zero && d25_reset_replay_matches,
            "D25 fault request reset/replay changed outputs or committed states");

    audit_request.Reset();
    const bool before_d26_zero = ZeroSnapshot(audit_request.Snapshot());
    const RouteMeasurement d26 = RunQ4_2Request(package_root, output_root + "/d26_head_precommit_fault", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request, -1, true, false, false, 26, false, 25);
    const std::size_t d26_prefix_tokens = d26.injected_fault_before_state.committed_tokens;
    const bool d26_fault_valid = before_d26_zero && d26.precommit_fault_caught &&
        d26.precommit_fault_snapshot_exact && d26.fault_attempt_token_unpublished &&
        d26.fault_attempt_decode_input_token_rollback_exact &&
        d26.fault_attempt_head_selected_token &&
        d26.fault_attempt_published_count_before == d26.fault_attempt_published_count_after &&
        d26.fault_attempt_selected_token_id == control.generated_token_ids.at(2) &&
        d26_prefix_tokens == 26 &&
        ExactFaCommittedPrefix(d26.injected_fault_before_state, d26.injected_fault_rollback_state,
                               d26_prefix_tokens);
    const bool d26_retry_matches_control = ExactRouteMeasurement(control, d26, false);
    const std::size_t position_after_d26_retry = audit_request.position();
    Require(d26_fault_valid && d26_retry_matches_control && position_after_d26_retry == d26.final_position,
            "D26 full-head precommit fault failed rollback, unpublished-token or same-position retry qualification");
    audit_request.Reset();
    const bool d26_reset_zero = ZeroSnapshot(audit_request.Snapshot());
    const RouteMeasurement d26_replay = RunQ4_2Request(package_root, output_root + "/d26_reset_replay", route,
        ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs,
        &graph_engine_load_ms, &audit_request);
    const bool d26_reset_replay_matches = ExactRouteMeasurement(control, d26_replay, false);
    audit_request.Close();
    Require(d26_reset_zero && d26_reset_replay_matches,
            "D26 fault request reset/replay changed outputs or committed states");
    sample = control;
    std::ostringstream greedy_audit;
    greedy_audit << "{\"schema\":\"BQ412_H24_AUTONOMOUS_GREEDY_TRANSACTION_AUDIT_V01\""
        << ",\"route\":" << Quote(route)
        << ",\"weight_strategy\":" << Quote(g_h24_matmul_context_policy)
        << ",\"control_is_independent_nofault_autonomous_request\":true"
        << ",\"control_generated_token_count\":" << control.generated_token_ids.size()
        << ",\"control_decode_steps\":" << control.decode_steps_executed
        << ",\"control_stop_reason\":" << Quote(control.generation_stop_reason)
        << ",\"control_final_position\":" << control.final_position
        << ",\"d25_gdn_state_staged_before_unified_commit\":{\"failure_point\":"
        << Quote(d25.injected_fault_message)
        << ",\"fault_caught\":" << (d25.injected_fault_caught ? "true" : "false")
        << ",\"rollback_all_layer_state_bitwise_exact\":" << (d25.rollback_snapshot_exact ? "true" : "false")
        << ",\"fa_committed_kv_prefix_unchanged\":" << (d25_fault_valid ? "true" : "false")
        << ",\"last_committed_position_before_fault\":" << d25.injected_fault_before_state.committed_tokens
        << ",\"published_count_before\":" << d25.fault_attempt_published_count_before
        << ",\"published_count_after_failed_attempt\":" << d25.fault_attempt_published_count_after
        << ",\"decode_input_token_rollback_exact\":"
        << (d25.fault_attempt_decode_input_token_rollback_exact ? "true" : "false")
        << ",\"token_published_before_commit\":false"
        << ",\"same_position_retry_matches_control_bitwise\":" << (d25_retry_matches_control ? "true" : "false")
        << ",\"position_after_retry\":" << position_after_d25_retry
        << ",\"reset_zero_state_exact\":" << (d25_reset_zero ? "true" : "false")
        << ",\"reset_replay_matches_control_bitwise\":" << (d25_reset_replay_matches ? "true" : "false") << '}'
        << ",\"d26_full_vocab_head_argmax_before_commit\":{\"failure_point\":"
        << Quote(d26.precommit_fault_message)
        << ",\"fault_caught\":" << (d26.precommit_fault_caught ? "true" : "false")
        << ",\"selected_pending_token_id\":" << d26.fault_attempt_selected_token_id
        << ",\"last_committed_position_before_fault\":" << d26_prefix_tokens
        << ",\"rollback_all_layer_state_bitwise_exact\":"
        << (d26.precommit_fault_snapshot_exact ? "true" : "false")
        << ",\"fa_committed_kv_prefix_unchanged\":" << (d26_fault_valid ? "true" : "false")
        << ",\"published_count_before\":" << d26.fault_attempt_published_count_before
        << ",\"published_count_after_failed_attempt\":" << d26.fault_attempt_published_count_after
        << ",\"decode_input_token_before_attempt\":" << d26.fault_attempt_decode_input_token_before
        << ",\"decode_input_token_after_rollback\":" << d26.fault_attempt_decode_input_token_after
        << ",\"decode_input_token_rollback_exact\":"
        << (d26.fault_attempt_decode_input_token_rollback_exact ? "true" : "false")
        << ",\"token_published_before_commit\":false"
        << ",\"same_position_retry_matches_control_bitwise\":" << (d26_retry_matches_control ? "true" : "false")
        << ",\"position_after_retry\":" << position_after_d26_retry
        << ",\"reset_zero_state_exact\":" << (d26_reset_zero ? "true" : "false")
        << ",\"reset_replay_matches_control_bitwise\":" << (d26_reset_replay_matches ? "true" : "false") << "}}";
    transaction_audit_json = greedy_audit.str();
    WriteText(output_root + "/transaction_audit.json", transaction_audit_json + "\n");
  } else if (mode == "audit") {
    const bool h4_phase_switch_control = IsH4DecodeRoute(route) && g_resource_policy == "phase-switch";
    const RouteMeasurement control = RunQ4_2Request(package_root, output_root + "/control", route, ids, feedback,
        engines, capture, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
        nullptr, -1, false, false, h4_phase_switch_control);
    const std::vector<int> fault_layers = route == "GDN0_C1_ROW_CAT" ? std::vector<int>{0} :
        route == "H8_MIX" ? std::vector<int>{7} :
        route == "H12_MIX" ? std::vector<int>{10, 11} :
        route == "H24_MIX" ? std::vector<int>{22, 23} :
        ((route == "H8_MM" || route == "H8_GMASK") ? std::vector<int>{4, 7} :
        (IsH4DecodeRoute(route) ? std::vector<int>{4} :
        ((route == "R2B" || route == "R2BGDN0B1") ? std::vector<int>{0} :
         (route == "R4M" ? std::vector<int>{0, 3} : std::vector<int>{1, 3}))));
    std::ostringstream audit;
    state::RequestState prefill_fault_request(g_active_layers, 64);
    const state::StateSnapshot prefill_fault_before = prefill_fault_request.Snapshot();
    bool prefill_fault_caught = false;
    std::string prefill_fault_message;
    try {
      (void)RunQ4_2Request(package_root, output_root + "/audit_prefill_fault", route, ids, feedback,
          engines, capture, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
          &prefill_fault_request, -1, false, false, false, -1, true);
    } catch (const std::exception& error) {
      prefill_fault_message = error.what();
      prefill_fault_caught = prefill_fault_message.find(
          "BQ411_AUDIT_INJECTED_AFTER_FINAL_FA_GRAPH_OUTPUTS_OWNED_AND_STAGED_BEFORE_PREFILL_COMMIT") != std::string::npos ||
          prefill_fault_message.find("BQ411_AUDIT_INJECTED_AFTER_GDN_GRAPH_OUTPUTS_OWNED_AND_STAGED_BEFORE_PREFILL_COMMIT") != std::string::npos;
      if (!prefill_fault_caught) throw;
    }
    const bool prefill_fault_rollback_exact = ExactSnapshot(prefill_fault_before, prefill_fault_request.Snapshot());
    Require(prefill_fault_caught && prefill_fault_rollback_exact && prefill_fault_request.position() == 0,
            "FA Graph Prefill staged-output fault did not roll back the empty active-layer state");
    const RouteMeasurement prefill_retry = RunQ4_2Request(package_root, output_root + "/audit_prefill_retry", route,
        ids, feedback, engines, false, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
        &prefill_fault_request);
    const bool prefill_retry_matches_control = ExactRouteMeasurement(control, prefill_retry);
    const std::string prefill_retry_difference = RouteMeasurementDifference(control, prefill_retry);
    WriteText(output_root + "/audit_prefill_retry_compare.json",
              "{\"schema\":\"BQ411_ROUTE_COMPARE_DIAGNOSTIC_V01\",\"route\":" + Quote(route) +
              ",\"control_capture_enabled\":" + (capture ? "true" : "false") +
              ",\"same_position_retry_matches_control\":" + (prefill_retry_matches_control ? "true" : "false") +
              ",\"first_difference\":" + Quote(prefill_retry_difference) + "}\n");
    const std::size_t prefill_retry_position = prefill_fault_request.position();
    Require(prefill_retry_matches_control && prefill_retry_position == g_prefill_tokens + g_decode_steps,
            "FA Graph Prefill same-position retry differs from independent no-fault control");
    prefill_fault_request.Close();
    audit << "{\"schema\":\"BQ411_ROUTE_TRANSACTION_AUDIT_V01\",\"active_layers\":" << g_active_layers.size()
          << ",\"control_is_independent_nofault_request\":true"
          << ",\"prefill_FA_graph_post_outputs_staged_fault\":{\"fault_after_graph_outputs_get_copy_and_state_stage_before_unified_commit\":true"
          << ",\"exception_caught\":" << (prefill_fault_caught ? "true" : "false")
          << ",\"failure_point\":" << Quote(prefill_fault_message)
          << ",\"rollback_snapshot_bitwise_exact\":" << (prefill_fault_rollback_exact ? "true" : "false")
          << ",\"position_after_rollback\":" << prefill_fault_before.committed_tokens
          << ",\"same_position_retry_matches_independent_nofault_control_bitwise\":"
          << (prefill_retry_matches_control ? "true" : "false")
          << ",\"position_after_retry\":" << prefill_retry_position << "},\"scenarios\":[";
    for (std::size_t i = 0; i < fault_layers.size(); ++i) {
      const int fault_layer = fault_layers[i];
      const int fault_position = (route == "H8_MIX" || route == "H12_MIX" || route == "H24_MIX") ?
          ((route == "H12_MIX" && fault_layer == 10) || route == "H8_MIX" ? 32 : 56) : 25;
      if (i) audit << ',';
      state::RequestState audit_request(g_active_layers, 64);
      const std::size_t fault_request_index = request_index++;
      const RouteMeasurement retried = RunQ4_2Request(package_root, output_root + "/audit", route, ids, feedback,
          engines, false, fault_request_index, prefill_graphs, decode_graphs, &graph_engine_load_ms,
          &audit_request, fault_layer, true, false, false, -1, false, fault_position);
      Require(retried.injected_fault_caught && retried.rollback_snapshot_exact,
              "active-layer audit did not catch an exact pre-commit rollback");
      const bool retry_matches_control = ExactRouteMeasurement(control, retried);
      const std::size_t post_fault_position = audit_request.position();
      audit_request.Reset();
      const bool reset_zero = ZeroSnapshot(audit_request.Snapshot());
      const RouteMeasurement reset_replay = RunQ4_2Request(package_root, output_root + "/audit", route, ids, feedback,
          engines, false, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
          &audit_request, -1, false);
      const bool reset_replay_matches_control = ExactRouteMeasurement(control, reset_replay, false);
      audit_request.Close();
      Require(retry_matches_control, "same-position retry differs from independent no-fault route control");
      Require(reset_zero && reset_replay_matches_control,
              "active-layer reset/replay differs from independent no-fault route control");
      audit << "{\"failure_point\":" << Quote(retried.injected_fault_message)
            << ",\"fault_layer_index\":" << fault_layer
            << ",\"position\":" << fault_position << ",\"injected_fault_caught\":true,\"rollback_snapshot_bitwise_exact\":true"
            << ",\"position_after_retry\":" << retried.final_state.committed_tokens
            << ",\"retry_hidden_and_all_states_match_independent_control_bitwise\":"
            << (retry_matches_control ? "true" : "false")
            << ",\"position_before_reset\":" << post_fault_position
            << ",\"reset_all_states_zero_bitwise\":" << (reset_zero ? "true" : "false")
            << ",\"reset_replay_hidden_and_all_states_match_control_bitwise\":"
            << (reset_replay_matches_control ? "true" : "false") << '}';
    }
    audit << "],\"long_decode_unified_commit_scenario\":";
    {
      state::RequestState d26_request(g_active_layers, 64);
      const int precommit_position = (route == "H8_MIX" || route == "H12_MIX" || route == "H24_MIX") ? 56 : 26;
      const RouteMeasurement d26 = RunQ4_2Request(package_root, output_root + "/audit_d26", route, ids, feedback,
          engines, capture, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
          &d26_request, -1, true, false, false, precommit_position);
      const bool retry_matches_control = ExactRouteMeasurement(control, d26);
      const std::size_t position_after_retry = d26_request.position();
      d26_request.Reset();
      const bool reset_zero = ZeroSnapshot(d26_request.Snapshot());
      const RouteMeasurement replay = RunQ4_2Request(package_root, output_root + "/audit_d26", route, ids, feedback,
          engines, false, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms, &d26_request);
      const bool replay_matches_control = ExactRouteMeasurement(control, replay, false);
      d26_request.Close();
      Require(d26.precommit_fault_caught && d26.precommit_fault_snapshot_exact && retry_matches_control &&
              position_after_retry == g_prefill_tokens + g_decode_steps && reset_zero && replay_matches_control,
              "unified commit rollback/retry/reset did not match independent no-fault control");
      audit << "{\"failure_point\":" << Quote(d26.precommit_fault_message)
            << ",\"fault_position\":" << precommit_position << ",\"last_committed_position_before_fault\":" << precommit_position
            << ",\"fault_after_all_actual_block_outputs_and_states_staged_before_unified_commit\":true"
            << ",\"fault_caught\":true,\"rollback_snapshot_bitwise_exact\":true"
            << ",\"retry_same_position_to_end_and_all_states_match_independent_control_bitwise\":true"
            << ",\"position_after_retry\":" << position_after_retry
            << ",\"reset_zero_state_exact\":" << (reset_zero ? "true" : "false")
            << ",\"reset_replay_matches_independent_control_bitwise\":" << (replay_matches_control ? "true" : "false") << '}';
    }
    audit << ",\"h4_ready_d25_repeat_control\":";
    if (control.h4_ready_d25_repeat_attempted) {
      audit << "{\"fixed_input_repeated_after_graph_ready\":true,\"repeat_had_no_init_or_destroy_switch\":"
            << (control.h4_ready_d25_repeat_had_no_init_switch ? "true" : "false")
            << ",\"outputs_bitwise_equal\":"
            << (control.h4_ready_d25_repeat_outputs_bitwise_equal ? "true" : "false")
            << ",\"repeat_graph_wall_ms\":" << control.h4_ready_d25_repeat_wall_ms << '}';
    } else {
      audit << "null";
    }
    if (g_resource_policy == "phase-switch" && !prefill_graphs.empty()) {
      state::RequestState phase_request(g_active_layers, 64);
      const RouteMeasurement phase_switch = RunQ4_2Request(package_root, output_root + "/phase_switch", route,
          ids, feedback, engines, capture, request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms,
          &phase_request, -1, true, true);
      const bool phase_retry_matches_control = ExactRouteMeasurement(control, phase_switch);
      Require(phase_switch.phase_switch_fault_caught && phase_switch.phase_switch_snapshot_exact &&
              phase_retry_matches_control,
              "phase-switch exception/retry differs from independent no-fault control");
      audit << ",\"phase_switch_scenario\":{\"failure_point\":"
            << Quote(phase_switch.phase_switch_fault_message)
            << ",\"fault_position\":" << phase_switch.phase_switch_position
            << ",\"last_committed_position_before_fault\":26"
            << ",\"decode_graph_destroy_init_switch_observed_at_fault\":true"
            << ",\"d26_graph_switch_ms_before_fault\":" << phase_switch.phase_switch_fault_graph_switch_ms
            << ",\"fault_after_d26_outputs_staged_before_unified_commit\":true,\"fault_caught\":true"
            << ",\"last_committed_state_and_position_rollback_bitwise_exact\":true"
            << ",\"same_position_d26_to_d28_retry_matches_independent_control_bitwise\":true}}";
      phase_request.Close();
    } else {
      audit << ",\"phase_switch_scenario\":null}";
    }
    transaction_audit_json = audit.str();
  } else {
    if (mode == "timing" || mode == "bench-check" || mode == "profile-lite") {
      state::RequestState timed_request(g_active_layers, 64);
      for (std::size_t warm = 0; warm < warmup_count; ++warm) {
        const RouteMeasurement warmup = RunQ4_2Request(package_root, output_root, route, ids, feedback, engines, false,
            request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms, &timed_request);
        rearm_total_ms += warmup.rearm_ms + warmup.prefill_to_decode_rearm_ms;
        warmup_total_ms.push_back(warmup.total_ms);
        if (autonomous) {
          RequireGreedyMeasurementCommitted(warmup, timed_request, run_spec, "timing warmup");
        } else {
          Require(timed_request.position() == g_prefill_tokens + g_decode_steps,
                  "timing warmup did not reach the configured final position");
        }
      }
      sample = RunQ4_2Request(package_root, output_root, route, ids, feedback, engines, false,
          request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms, &timed_request);
      rearm_total_ms += sample.rearm_ms + sample.prefill_to_decode_rearm_ms;
      if (autonomous) {
        RequireGreedyMeasurementCommitted(sample, timed_request, run_spec, "timing request");
      } else {
        Require(timed_request.position() == g_prefill_tokens + g_decode_steps,
                "timing request did not reach the configured final position");
      }
      timed_request.Close();
    } else {
      sample = RunQ4_2Request(package_root, output_root, route, ids, feedback, engines, capture,
          request_index++, prefill_graphs, decode_graphs, &graph_engine_load_ms);
    }
    double decode_sum_ms = 0.0;
    for (double value : sample.decode_ms) decode_sum_ms += value;
    sample.other_ms = sample.total_ms - sample.prefill_ms - sample.prefill_to_decode_ms - sample.decode_parent_wall_ms;
    Require(sample.other_ms >= -1.0e-6, "timing endpoint segments exceed the common parent interval");
    std::ostringstream row;
    row << std::setprecision(12) << "{\"round\":" << timing_round << ",\"prefill_ms\":" << sample.prefill_ms
        << ",\"bridge_ms\":" << sample.prefill_to_decode_ms << ",\"decode_ms_by_step\":";
    if (g_timing_fastpath) row << "null";
    else {
      row << '[';
      for (std::size_t i = 0; i < sample.decode_ms.size(); ++i) row << (i ? "," : "") << sample.decode_ms[i];
      row << ']';
    }
    row << ",\"decode_step_sum_ms\":";
    if (g_timing_fastpath) row << "null";
    else row << decode_sum_ms;
    row << ",\"decode_parent_wall_ms\":" << sample.decode_parent_wall_ms
        << ",\"decode_between_steps_ms\":" << sample.decode_between_steps_ms
        << ",\"decode_total_ms\":" << (g_timing_fastpath ? sample.decode_parent_wall_ms : decode_sum_ms)
        << ",\"decode_total_ms_alias\":"
        << Quote(g_timing_fastpath ? "decode_parent_wall_ms" : "decode_step_sum_ms")
        << ",\"total_ms\":" << sample.total_ms
        << ",\"decode_steps\":" << sample.decode_steps_executed
        << ",\"generated_token_count\":" << sample.generated_token_ids.size()
        << ",\"generation_stop_reason\":" << Quote(sample.generation_stop_reason)
        << ",\"other_ms\":" << sample.other_ms << ",\"rearm_before_request_ms\":" << sample.rearm_ms
        << ",\"prefill_to_decode_rearm_ms\":" << sample.prefill_to_decode_rearm_ms
        << ",\"graph_phase_switch_ms\":" << sample.graph_phase_switch_ms
        << ",\"graph_context_switch_count\":" << sample.graph_context_switch_count
        << ",\"final_position\":" << sample.final_position << ",\"graph_phase_switches\":[";
    for (std::size_t i = 0; i < sample.graph_phase_switches.size(); ++i)
      row << (i ? "," : "") << sample.graph_phase_switches[i];
    row << ']';
    if (g_timing_fastpath) {
      const std::size_t published = sample.generated_token_ids.size();
      const std::uint64_t first_delta_ns = sample.t_first_publish_monotonic_ns - sample.t_accept_monotonic_ns;
      const std::uint64_t decode_delta_ns = sample.t_last_publish_monotonic_ns - sample.t_first_publish_monotonic_ns;
      const std::uint64_t total_delta_ns = sample.t_last_publish_monotonic_ns - sample.t_accept_monotonic_ns;
      row << ",\"t_accept_monotonic_ns\":" << sample.t_accept_monotonic_ns
          << ",\"t_first_monotonic_ns\":" << sample.t_first_publish_monotonic_ns
          << ",\"t_last_monotonic_ns\":" << sample.t_last_publish_monotonic_ns
          << ",\"TTFT_ms\":" << (static_cast<double>(first_delta_ns) / 1.0e6)
          << ",\"Decode_TPS\":";
      if (published > 1 && decode_delta_ns > 0)
        row << (static_cast<double>(published - 1) * 1.0e9 / static_cast<double>(decode_delta_ns));
      else row << "null";
      row << ",\"TPOT_ms\":";
      if (published > 1 && decode_delta_ns > 0)
        row << (static_cast<double>(decode_delta_ns) / 1.0e6 / static_cast<double>(published - 1));
      else row << "null";
      row << ",\"TOTAL_ms\":" << (static_cast<double>(total_delta_ns) / 1.0e6)
          << ",\"decode_rate_null_reason\":"
          << Quote(published == 1 ? "N=1" : (decode_delta_ns == 0 ? "t_last<=t_first" : ""))
          << ",\"publication_clock\":\"steady_clock monotonic nanoseconds since epoch\"";
    }
    row << '}';
    rows.push_back(row.str());
    if (capture) {
      WriteBytes(output_root + "/final_hidden_round_" + std::to_string(timing_round) + ".f32le.bin",
                 sample.final_hidden.data(), sample.final_hidden.size() * sizeof(float));
    }
  }
  const std::string fd_before_owner_close = capture_fd_stages ? FdInventoryJson() : "null";
  std::ostringstream close_rows;
  std::size_t matmul_context_close_count = 0;
  std::size_t matmul_context_close_success_count = 0;
  MatmulLanguageHeadBackend* matmul_head_backend =
      dynamic_cast<MatmulLanguageHeadBackend*>(route_head_backend.get());
  if (matmul_head_backend != nullptr) {
    head_matmul_last_call_status = matmul_head_backend->LastCallStatusJson();
    const bool head_closed = matmul_head_backend->Close();
    head_matmul_close_wall_ms = matmul_head_backend->close_wall_ms();
    head_matmul_close_success_count = matmul_head_backend->close_success_count();
    Require(head_closed, "Engine failed to release every language-head MatMul owner");
  }
  if (g_bq54_workers) g_bq54_workers->Close();
  close_rows << '['; bool first = true;
  for (auto& engine : engines) if (engine) {
    if (!first) close_rows << ',';
    first = false;
    const std::string context_close = engine->Close();
    matmul_context_close_count += engine->close_context_count;
    matmul_context_close_success_count += engine->close_success_count;
    close_rows << "{\"layer\":" << engine->layer << ",\"owner\":\"Engine\",\"engine_generation\":"
               << engine_generation << ",\"contexts\":" << context_close << '}';
  }
  close_rows << ']';
  Require(matmul_context_close_count==q510_expected_owners && matmul_context_close_success_count==q510_expected_owners,"Q510 incomplete actual context close");
  std::size_t q510_total_nodes=0,q510_total_runs=0;
  for(const auto& e:engines)if(e){q510_total_nodes+=e->q510_actual_calls;q510_total_runs+=e->q510_sdk_calls;}
  WriteText(output_root+"/BQ510_ACTUAL_EXECUTION.json","{\"schema\":\"BQ510_ACTUAL_EXECUTION_V1\",\"owners\":"+std::to_string(q510_expected_owners)+",\"closed\":"+std::to_string(matmul_context_close_success_count)+",\"successful_nodes\":"+std::to_string(q510_total_nodes)+",\"successful_sdk_runs\":"+std::to_string(q510_total_runs)+"}\n");
  if (bq5117_ffn_graphs) bq5117_ffn_graphs->CloseAndRecord();
  auto* sharded_head = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(route_head_backend.get());
  bool sharded_head_closed = true;
  if (sharded_head) sharded_head_closed = sharded_head->Close();
  Require(sharded_head_closed, "VOCAB3 failed to close all shard owners");
  const std::string graph_close = CloseGraphSessions();
  if (g_bq413_initfix_block_domain == 1) RecordInitResourceSample("after_owner_close", head_graph_path);
  const std::size_t graph_destroy_end = g_graph_destroy_records.size();
  const std::string fd_after_owner_close = capture_fd_stages ? FdInventoryJson() : "null";
  std::size_t graph_destroy_success_count = 0;
  for (std::size_t i = graph_destroy_begin; i < graph_destroy_end; ++i)
    if (g_graph_destroy_records[i].engine_generation == engine_generation &&
        g_graph_destroy_records[i].rc == RKNN_SUCC) ++graph_destroy_success_count;
  g_graph_model_data.clear();
  const char* component_timing_env = std::getenv("BQ412_COMPONENT_TIMING");
  const char* resource_trace_env = std::getenv("BQ4_RESOURCE_TRACE");
  const char* capture_env = std::getenv("BQ4_CAPTURE_ARTIFACTS");
  const char* supervisor_resource_sampling_env = std::getenv("BQ412_SUPERVISOR_RESOURCE_SAMPLING");
  std::ostringstream report;
  const std::string depth_label = active_layer_count == 1 ? "GDN0" : active_layer_count == 4 ? "H4" : active_layer_count == 8 ? "H8" :
                                  active_layer_count == 12 ? "H12" : "H24";
  const std::string depth_module = active_layer_count == 1 ?
      "模型第0层门控差分网络GDN0完整块；Graph Prefill生成自身conv/S，MatMul Decode读取该状态" :
      active_layer_count == 4 ?
      "前四层真实链：第0/1/2层门控差分网络GDN与第3层全注意力FA" :
      active_layer_count == 8 ? "前八层真实链：GDN为0/1/2/4/5/6层，FA为3/7层" :
      active_layer_count == 12 ? "前十二层真实链：GDN为0/1/2/4/5/6/8/9/10层，FA为3/7/11层" :
      "完整二十四层真实链：18个GDN与第3/7/11/15/19/23层六个FA";
  auto tensor_attr_json = [](const rknn_tensor_attr& attr) {
    std::ostringstream value;
    value << "{\"name\":" << Quote(attr.name) << ",\"shape\":" << ShapeJson(AttrDims(attr))
          << ",\"dtype\":" << Quote(TypeName(attr.type)) << ",\"fmt\":"
          << static_cast<int>(attr.fmt) << ",\"n_elems\":" << attr.n_elems
          << ",\"size\":" << attr.size << ",\"size_with_stride\":"
          << attr.size_with_stride << '}';
    return value.str();
  };
  std::ostringstream initfix_owners_json;
  initfix_owners_json << "[";
  for (std::size_t i = 0; i < g_initfix_block_owners.size(); ++i) {
    if (i) initfix_owners_json << ",";
    initfix_owners_json << Quote(g_initfix_block_owners[i]);
  }
  initfix_owners_json << "]";
  std::ostringstream head_backend_report;
  head_backend_report << "{\"configured\":" << Quote(g_bq413_head_backend)
      << ",\"selected\":" << Quote(g_active_language_head_backend == nullptr
                                             ? "CPU" : g_active_language_head_backend->Name())
      << ",\"owner\":" << Quote(g_bq413_head_backend == "CPU" ? "none" : "Engine")
      << ",\"head_context_count\":"
      << (sharded_head ? 3 : (g_bq413_head_backend == "GRAPH" && !head_graph_path.empty() ? 1 :
          (matmul_head_backend != nullptr ? matmul_head_backend->context_count() : 0)));
  if (sharded_head) head_backend_report << ",\"policy\":" << Quote(g_bq58_head_policy)
      << ",\"graph_call_count\":" << sharded_head->calls() << ",\"workspace_bytes\":" << sharded_head->workspace_bytes()
      << ",\"closed\":" << (sharded_head_closed ? "true" : "false")
      << ",\"partial_init_fault_test\":" << (bq58_head_init_fault_pass ? "\"PASS_SAME_PROCESS_RETRY\"" : "null")
      << ",\"shards\":" << sharded_head->StatsJson();
  if (!head_graph_path.empty()) {
    Require(have_head_graph_codec_snapshot && head_graph_codec_snapshot.input_attrs.size() == 1 &&
                head_graph_codec_snapshot.output_attrs.size() == 1,
            "head Graph IO codec is missing or has unexpected arity");
    const auto* graph_backend = dynamic_cast<GraphLanguageHeadBackend*>(route_head_backend.get());
    Require(graph_backend != nullptr, "head Graph backend missing");
    head_backend_report << ",\"graph_call_count\":" << graph_backend->call_count()
        << ",\"last_call_api_rc\":" << graph_backend->LastCallStatusJson()
        << ",\"graph_path\":" << Quote(head_graph_path)
        << ",\"graph_sha256\":" << Quote(adapter::sha256_file(head_graph_path))
        << ",\"input_attr\":" << tensor_attr_json(head_graph_codec_snapshot.input_attrs.front())
        << ",\"output_attr\":" << tensor_attr_json(head_graph_codec_snapshot.output_attrs.front())
        << ",\"runtime_memory_bytes\":{\"weight\":" << head_graph_codec_snapshot.weight_bytes
        << ",\"internal\":" << head_graph_codec_snapshot.internal_bytes
        << ",\"dma\":" << head_graph_codec_snapshot.dma_bytes << '}'
        << ",\"requested_core_mask\":" << Quote(g_bq54_head_mask == "THREE" ? "RKNN_NPU_CORE_0_1_2" :
              (g_bq54_head_mask == "CORE0" ? "RKNN_NPU_CORE_0" : "LEGACY_DEFAULT"))
        << ",\"core_mask_setter_call_count\":" << g_bq54_head_mask_calls
        << ",\"core_mask_setter_rc\":" << g_bq54_head_mask_rc
        << ",\"sdk_perf_detail\":";
    if (g_bq54_mode == "HEAD_DETAIL") {
      head_backend_report << "{\"query_enabled\":true,\"query_rc\":" << g_bq54_head_detail_query_rc
          << ",\"bytes\":" << g_bq54_head_detail_bytes << ",\"path\":"
          << (g_bq54_head_detail_path.empty() ? "null" : Quote(g_bq54_head_detail_path))
          << ",\"sha256\":"
          << (g_bq54_head_detail_path.empty() ? "null" : Quote(adapter::sha256_file(g_bq54_head_detail_path))) << '}';
    } else {
      head_backend_report << "null";
    }
  }
  if (matmul_head_backend != nullptr) {
    head_backend_report << ",\"matmul\":" << head_matmul_resources_snapshot
        << ",\"layout\":" << Quote(matmul_head_backend->layout())
        << ",\"initialization_wall_ms\":" << matmul_head_backend->init_wall_ms()
        << ",\"last_call_api_rc\":" << head_matmul_last_call_status
        << ",\"close_wall_ms\":" << head_matmul_close_wall_ms
        << ",\"close_success_count\":" << head_matmul_close_success_count;
  }
  head_backend_report << '}';
  std::ostringstream gdn_cpu_report;
  gdn_cpu_report << "{\"mode\":" << Quote(g_bq54_mode)
      << ",\"strategy\":" << Quote(g_bq54_gdn_cpu)
      << ",\"audit_invocations\":" << g_bq54_cpu_audit_rows.size()
      << ",\"audit_rows\":[";
  for (std::size_t i = 0; i < g_bq54_cpu_audit_rows.size(); ++i) {
    const q4::GdnHeadAuditRow& row = g_bq54_cpu_audit_rows[i];
    if (i) gdn_cpu_report << ',';
    gdn_cpu_report << "{\"layer\":" << row.layer << ",\"position\":" << row.position
        << ",\"M\":" << row.m
        << ",\"original_vs_single_core_equal\":" << (row.original_core_equal ? "true" : "false")
        << ",\"original_vs_single_state_equal\":" << (row.original_state_equal ? "true" : "false")
        << ",\"original_vs_parallel_core_equal\":" << (row.parallel_core_equal ? "true" : "false")
        << ",\"original_vs_parallel_state_equal\":" << (row.parallel_state_equal ? "true" : "false")
        << ",\"first_core_difference\":" <<
            (row.first_core_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_core_difference))
        << ",\"first_state_difference\":" <<
            (row.first_state_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_state_difference))
        << ",\"path_wall_us\":{\"original_row_head\":" << row.original_wall_us
        << ",\"helper_single_head\":" << row.helper_single_wall_us
        << ",\"helper_four_head\":" << row.helper_parallel_wall_us << '}'
        << '}';
  }
  gdn_cpu_report << "],\"workers\":[";
  if (g_bq54_workers) {
    const auto lane_rows = g_bq54_workers->Stats();
    for (std::size_t i = 0; i < lane_rows.size(); ++i) {
      const auto& lane = lane_rows[i];
      if (i) gdn_cpu_report << ',';
      gdn_cpu_report << "{\"lane\":" << lane.lane << ",\"cpu\":" << lane.cpu
          << ",\"tid\":" << lane.tid << ",\"affinity\":[";
      for (std::size_t j = 0; j < lane.affinity.size(); ++j)
        gdn_cpu_report << (j ? "," : "") << lane.affinity[j];
      gdn_cpu_report << "],\"head_jobs\":" << lane.head_jobs
          << ",\"qkv_jobs\":" << lane.qkv_jobs
          << ",\"linear_jobs\":" << lane.linear_jobs
          << ",\"head_shard_jobs\":" << lane.head_shard_jobs
          << ",\"head_shard_failed_jobs\":" << lane.head_shard_failed_jobs
          << ",\"validate_jobs\":" << lane.validate_jobs
          << ",\"validate_failed_jobs\":" << lane.validate_failed_jobs
          << ",\"conv_jobs\":" << lane.conv_jobs
          << ",\"conv_failed_jobs\":" << lane.conv_failed_jobs
          << ",\"linear_failed_jobs\":" << lane.linear_failed_jobs
          << ",\"thread_cpu_time_us\":" << lane.cpu_time_us << '}';
    }
  }
  gdn_cpu_report << "]}";
  std::size_t qkv_candidate_projection_calls = 0, qkv_candidate_sdk_calls = 0;
  std::size_t qkv_shadow_projection_calls = 0, qkv_shadow_sdk_calls = 0;
  std::size_t prepared_qkv_projection_calls = 0, prepared_qkv_sdk_calls = 0;
  std::size_t qkv_physical_contexts = 0;
  for (const auto& engine : engines) if (engine) {
    qkv_candidate_projection_calls += engine->qkv_candidate_projection_calls;
    qkv_candidate_sdk_calls += engine->qkv_candidate_sdk_calls;
    prepared_qkv_projection_calls += engine->prepared_qkv_projection_calls;
    prepared_qkv_sdk_calls += engine->prepared_qkv_sdk_calls;
    qkv_shadow_projection_calls += engine->qkv_shadow_projection_calls;
    qkv_shadow_sdk_calls += engine->qkv_shadow_sdk_calls;
    for (const auto& context : engine->qkv_shards) if (context) ++qkv_physical_contexts;
  }
  std::ostringstream qkv_report;
  qkv_report << "{\"scope\":" << Quote(g_bq54_qkv_scope)
      << ",\"phase\":" << Quote(g_bq54_qkv_phase)
      << ",\"physical_extra_contexts\":" << qkv_physical_contexts
      << ",\"candidate_projection_calls\":" << qkv_candidate_projection_calls
      << ",\"candidate_sdk_calls\":" << qkv_candidate_sdk_calls
      << ",\"shadow_projection_calls\":" << qkv_shadow_projection_calls
      << ",\"shadow_sdk_calls\":" << qkv_shadow_sdk_calls
      << ",\"prepared_E1_projection_calls\":" << prepared_qkv_projection_calls
      << ",\"prepared_E1_sdk_calls\":" << prepared_qkv_sdk_calls
      << ",\"prepared_E1_N_SPLIT_child_count\":3"
      << ",\"owner_ids\":[";
  for (std::size_t i = 0; i < g_bq54_qkv_owners.size(); ++i)
    qkv_report << (i ? "," : "") << Quote(g_bq54_qkv_owners[i]);
  qkv_report << "],\"audit_rows\":[";
  for (std::size_t i = 0; i < g_bq54_qkv_audit_rows.size(); ++i) {
    const QkvAuditRow& row = g_bq54_qkv_audit_rows[i];
    if (i) qkv_report << ',';
    qkv_report << "{\"layer\":" << row.layer << ",\"position\":" << row.position
        << ",\"M\":" << row.m << ",\"active_A16_equal\":"
        << (row.active_a16_equal ? "true" : "false") << ",\"pre_bias_C_equal\":"
        << (row.pre_bias_c_equal ? "true" : "false") << ",\"full_output_equal\":"
        << (row.full_output_equal ? "true" : "false") << ",\"first_A16_difference_byte\":"
        << (row.first_a16_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_a16_difference))
        << ",\"first_C_difference_float\":"
        << (row.first_c_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_c_difference))
        << ",\"outputs_finite\":" << (row.outputs_finite ? "true" : "false")
        << ",\"guards_ok\":" << (row.guards_ok ? "true" : "false")
        << ",\"host_observed_wall_us\":{\"original\":" << row.original_wall_us
        << ",\"three_shards_including_dispatch\":" << row.shards_wall_us << "}}";
  }
  qkv_report << "]}";
  if (mode == "q5-sequence" && g_bq54_mode == "AUDIT" && std::getenv("BQ56_FFN_REFERENCE_ROOT"))
    Require(g_q56_audit_seen.size() == g_bq55_ffn_routes.size() * 16u * 5u,
            "Q56 independent FFN audit coverage is incomplete");
  std::size_t ffn_physical_contexts = 0, ffn_projection_calls = 0, ffn_child_sdk_calls = 0;
  std::map<std::string, std::pair<std::size_t, std::size_t>> ffn_call_counts;
  for (const auto& engine : engines) if (engine) {
    for (const auto& item : engine->ffn_n_shards) {
      ffn_physical_contexts += std::count_if(item.second.begin(),item.second.end(),[](const auto& p){return static_cast<bool>(p);});
      ffn_call_counts[item.first].first += engine->prepared_ffn_projection_calls[item.first];
      ffn_call_counts[item.first].second += engine->prepared_ffn_sdk_calls[item.first];
    }
    for(const auto& item:engine->ffn_k_shards)
      ffn_physical_contexts += std::count_if(item.second.begin(),item.second.end(),[](const auto& p){return static_cast<bool>(p);});
  }
  for (const auto& item : ffn_call_counts) {
    ffn_projection_calls += item.second.first;
    ffn_child_sdk_calls += item.second.second;
  }
  std::size_t bq58_extra_pack_workspace_bytes=0,bq58_extra_block_workspace_bytes=0;
  for (const auto& engine : engines) if (engine) {
    bq58_extra_block_workspace_bytes += engine->block.extra_block_workspace_bytes();
    for (const auto& entry : engine->executor.prepared_linears()) if (entry.second)
      bq58_extra_pack_workspace_bytes += entry.second->extra_packed_workspace_bytes();
  }
  std::ostringstream ffn_report;
  ffn_report << std::setprecision(12)
      << "{\"policy\":" << Quote(g_bq55_ffn_linear_policy)
      << ",\"qwen_prefill_split_k\":" << Quote(std::getenv("QWEN_PREFILL_SPLIT_K") ? std::getenv("QWEN_PREFILL_SPLIT_K") : "0")
      << ",\"policy_route_count\":" << g_bq55_ffn_routes.size()
      << ",\"bq58_extra_packed_workspace_bytes\":" << bq58_extra_pack_workspace_bytes
      << ",\"bq58_extra_block_workspace_bytes\":" << bq58_extra_block_workspace_bytes
      << ",\"physical_extra_contexts\":" << ffn_physical_contexts
      << ",\"prepared_projection_calls\":" << ffn_projection_calls
      << ",\"prepared_child_sdk_calls\":" << ffn_child_sdk_calls
      << ",\"owner_ids\":[";
  for (std::size_t i = 0; i < g_bq55_ffn_owners.size(); ++i)
    ffn_report << (i ? "," : "") << Quote(g_bq55_ffn_owners[i]);
  ffn_report << "],\"routes\":[";
  bool first_ffn_route = true;
  for (const auto& engine : engines) if (engine) {
    for (const auto& item : engine->ffn_n_shards) {
      const auto policy = g_bq55_ffn_routes.find(item.first);
      const auto call_counts = ffn_call_counts.find(item.first);
      const auto parent_sha = engine->ffn_parent_weight_sha.find(item.first);
      const auto child_shas = engine->ffn_n_shard_sha.find(item.first);
      Require(policy != g_bq55_ffn_routes.end() && parent_sha != engine->ffn_parent_weight_sha.end() &&
                  child_shas != engine->ffn_n_shard_sha.end(),
              "Q5-5 FFN route report lacks policy/weight identities: " + item.first);
      if (!first_ffn_route) ffn_report << ',';
      first_ffn_route = false;
      ffn_report << "{\"identity\":" << Quote(item.first)
          << ",\"layer\":" << engine->layer
          << ",\"K\":" << adapter::projection_spec(item.first).k
          << ",\"N\":" << adapter::projection_spec(item.first).n
          << ",\"P25_route\":" << Quote(policy->second.first)
          << ",\"D1_route\":" << Quote(policy->second.second)
          << ",\"parent_weight_sha256\":" << Quote(parent_sha->second)
          << ",\"prefill_calls\":" << engine->ffn_phase_calls[item.first][0]
          << ",\"decode_calls\":" << engine->ffn_phase_calls[item.first][1]
          << ",\"prepared_projection_calls\":" <<
              (call_counts == ffn_call_counts.end() ? 0u : call_counts->second.first)
          << ",\"prepared_child_sdk_calls\":" <<
              (call_counts == ffn_call_counts.end() ? 0u : call_counts->second.second)
          << ",\"children\":[";
      bool first_child=true;
      for (std::size_t lane = 0; lane < item.second.size(); ++lane) {
        if (!item.second[lane]) continue;
        const b4::MatMulContext& context = *item.second[lane];
        const std::size_t child_n = static_cast<std::size_t>(context.weight().spec.n);
        const int n0 = lane == 0 ? 0 : item.second[0]->weight().spec.n +
            (lane == 2 ? item.second[1]->weight().spec.n : 0);
        ffn_report << (first_child ? "" : ",") << "{\"lane\":" << lane; first_child=false;
        ffn_report
            << ",\"core_mask\":" << context.core_mask()
            << ",\"N_slice\":[" << n0 << ',' << (n0 + static_cast<int>(child_n)) << ']'
            << ",\"source_slice_sha256\":" << Quote(child_shas->second[lane])
            << ",\"weight_consumed_bytes\":" << context.b_consumed_bytes()
            << ",\"iommu_domain_id\":" << context.iommu_domain_id()
            << ",\"storage_m_capacity\":" << context.storage_m_capacity()
            << ",\"c_memory_mode\":" << Quote(b4::c_memory_mode_name(context.c_memory_mode())) << '}';
      }
      ffn_report << "]}";
    }
  }
  ffn_report << "],\"audit_rows\":[";
  for (std::size_t i = 0; i < g_bq55_ffn_audit_rows.size(); ++i) {
    const FfnAuditRow& row = g_bq55_ffn_audit_rows[i];
    if (i) ffn_report << ',';
    ffn_report << "{\"layer\":" << row.layer << ",\"identity\":" << Quote(row.projection)
        << ",\"position\":" << row.position << ",\"M\":" << row.m
        << ",\"active_A16_equal\":" << (row.active_a16_equal ? "true" : "false")
        << ",\"pre_bias_C_equal\":" << (row.pre_bias_c_equal ? "true" : "false")
        << ",\"full_output_equal\":" << (row.full_output_equal ? "true" : "false")
        << ",\"outputs_finite\":" << (row.outputs_finite ? "true" : "false")
        << ",\"guards_ok\":" << (row.guards_ok ? "true" : "false")
        << ",\"first_A16_difference_byte\":"
        << (row.first_a16_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_a16_difference))
        << ",\"first_C_difference_float\":"
        << (row.first_c_difference == static_cast<std::size_t>(-1) ? "null" : std::to_string(row.first_c_difference))
        << ",\"shadow_original_wall_us\":" << row.original_wall_us
        << ",\"candidate_inclusive_us\":" << row.candidate_wall_us << '}';
  }
  ffn_report << "]}";
  report << "{\"schema\":\"BQ411_ROUTE_EXECUTION_V01\",\"status\":"
         << Quote(mode == "q56-l1-cells" ? "Q56_L1_CELLS_COMPLETE" : mode == "init-only" ? "H24_CONTEXT_INITIALIZATION_ONLY_COMPLETE" :
                  (mode == "head-compare" || mode == "head-replay") ? "HEAD_FIXTURE_COMPARE_COMPLETE" :
                  depth_label + "_ROUTE_P25_CONTINUOUS_D" + std::to_string(sample.decode_steps_executed) + "_COMPLETE") << ','
         << "\"binary_sha256\":" << Quote(g_binary_sha) << ",\"runtime_sha256\":" << Quote(g_runtime_sha) << ','
         << "\"bq58_hotpath_policy\":" << Quote(bq58::hotpath_lean ? "LEAN" : "REF")
         << ",\"bq58_effective_options\":{\"pack_p01\":" << (bq58::pack_p01?"true":"false")
         << ",\"pack_neon\":" << (bq58::pack_neon?"true":"false") << ",\"pack_direct\":" << (bq58::pack_direct?"true":"false")
         << ",\"pack_direct_output\":" << (bq58::pack_direct_output?"true":"false") << ",\"pack_scatter_finite\":" << (bq58::pack_scatter_finite?"true":"false")
         << ",\"pack_block_workspace\":" << (bq58::pack_block_workspace?"true":"false") << ",\"pack_head_workspace\":" << (bq58::pack_head_workspace?"true":"false")
         << ",\"pack_head_move\":" << (bq58::pack_head_move?"true":"false") << ",\"pack_head_fuse\":" << (bq58::pack_head_fuse?"true":"false")
         << ",\"conv_policy\":" << Quote(bq58::conv_policy==0?"SERIAL":bq58::conv_policy==1?"SERIAL_HELPER":bq58::conv_policy==2?"CHANNELS4_P":"CHANNELS4_PD")
         << ",\"head_policy\":" << Quote(g_bq58_head_policy) << ",\"prefill_split_k\":"
         << Quote(std::getenv("QWEN_PREFILL_SPLIT_K")?std::getenv("QWEN_PREFILL_SPLIT_K"):"0") << '}'
         << ",\"bq58_diagnostic_counters\":{\"enabled\":" << (bq58::diagnostic_counters ? "true" : "false")
         << ",\"guard_scans\":" << bq58::guard_scans.load() << ",\"guard_cert_ok\":" << bq58::guard_cert_ok.load()
         << ",\"finite_cert_ok\":" << bq58::finite_cert_ok.load() << ",\"task_cpu_calls\":" << bq58::task_cpu_calls.load()
         << ",\"block_cert_ok\":" << bq58::block_cert_ok.load() << ",\"cpu_input_cert_ok\":" << bq58::cpu_input_cert_ok.load()
         << ",\"prefill_fault_snapshot\":" << bq58::diag_prefill_snapshot.load() << ",\"decode_fault_history\":" << bq58::diag_decode_history.load()
         << ",\"head_evidence_calls\":" << bq58::diag_head_evidence.load() << ",\"head_diagnostic_streams\":" << bq58::diag_head_streams.load()
         << ",\"prepared_linear_timing\":" << bq58::diag_linear_timing.load() << "},"
         << "\"route\":" << Quote(DisplayRoute(route)) << ",\"mode\":" << Quote(mode)
         << ",\"q5_check_policy\":" << Quote(g_bq51_mode_active ? g_bq51_check_policy : "NOT_APPLICABLE")
         << ",\"q5_stop_policy\":" << Quote(g_bq51_mode_active ? g_bq51_stop_policy : "NOT_APPLICABLE")
         << ",\"resource_policy\":" << Quote(g_resource_policy)
         << ",\"initfix_graph_first\":" << (g_bq413_initfix_graph_first ? "true" : "false")
         << ",\"initfix_requested_block_domain\":" << g_bq413_initfix_block_domain
         << ",\"initfix_requested_block_owners\":" << initfix_owners_json.str()
         << ",\"initfix_block_abc_bytes\":[" << g_initfix_a_bytes << "," << g_initfix_b_bytes << "," << g_initfix_c_bytes << "]"
         << ",\"matmul_context_policy\":" << Quote(g_h24_matmul_context_policy)
         << ",\"head_backend\":" << head_backend_report.str()
         << ",\"q54_gdn_cpu_evidence\":" << gdn_cpu_report.str()
         << ",\"q54_qkv_evidence\":" << qkv_report.str()
         << ",\"q55_ffn_linear_evidence\":" << ffn_report.str()
         << ",\"q54_qkv_local\":" << qkv_local_report_json
         << ",\"q55_ffn_local\":" << ffn_local_report_json
         << ",\"q54_cpu_fault\":" << cpu_fault_report_json
         << ",\"q54_head_fixture_compare\":" << head_compare_report_json
         << ",\"matmul_weight_bank\":" <<
              (g_h24_shared_matmul_bank ? g_h24_shared_matmul_bank->SummaryJson() : std::string("null"))
         << ",\"active_layers\":" << g_active_layers.size()
         << ",\"module\":" << Quote(depth_module) << ','
         << "\"sample_role\":" << Quote(IsH24GreedyRoute(route) ?
             "two original P25 prompts; autonomous board-side greedy; fixed feedback IDs are not read or consumed" : g_sample_role) << ','
         << "\"prefill_ids\":[";
  for (std::size_t i = 0; i < ids.size(); ++i) report << (i ? "," : "") << ids[i];
  report << "],\"feedback_ids\":[";
  for (std::size_t i = 0; i < feedback.size(); ++i) report << (i ? "," : "") << feedback[i];
  report << "],\"generation_kind\":" << Quote(IsH24GreedyRoute(route) ? "autonomous greedy; no fixed feedback consumed" :
                                                      "fixed-feedback replay; not autonomous")
         << ",\"generated_token_ids\":[";
  for (std::size_t i = 0; i < sample.generated_token_ids.size(); ++i)
    report << (i ? "," : "") << sample.generated_token_ids[i];
  report << "],\"generation_stop_reason\":" << Quote(sample.generation_stop_reason)
         << ",\"generated_token_count\":" << sample.generated_token_ids.size()
         << ",\"decode_steps_executed\":" << sample.decode_steps_executed
         << ",\"final_position\":" << sample.final_position
         << ",\"language_token_ids\":[";
  for (std::size_t i = 0; i < sample.language_token_ids.size(); ++i)
    report << (i ? "," : "") << sample.language_token_ids[i];
  report << "],\"language_outputs\":[";
  for (std::size_t i = 0; i < sample.language_output_records.size(); ++i)
    report << (i ? "," : "") << sample.language_output_records[i];
  report << "],\"head_fixtures\":[";
  for (std::size_t i = 0; i < sample.head_fixture_records.size(); ++i)
    report << (i ? "," : "") << sample.head_fixture_records[i];
  report << "],\"embedding\":{\"path\":\"token_embedding.f32le.bin\",\"shape\":[248320,1024],\"dtype\":\"float32_le\",\"lookup_in_memory_from_token_ids\":true},"
         << "\"run_spec\":{\"active_layers\":" << run_spec.active_layers << ",\"prefill_tokens\":" << run_spec.prefill_tokens
         << ",\"decode_steps\":" << sample.decode_steps_executed
         << ",\"configured_decode_steps\":" << run_spec.decode_steps
         << ",\"max_decode_steps\":" << (IsH24GreedyRoute(route) ? run_spec.greedy_cap - 1 : run_spec.decode_steps)
         << ",\"language_head_enabled\":" << (run_spec.run_language_head ? "true" : "false")
         << ",\"greedy_new_token_cap\":" << run_spec.greedy_cap << ",\"stopset\":[";
  std::size_t stop_index = 0;
  for (int64_t token_id : run_spec.stopset) report << (stop_index++ ? "," : "") << token_id;
  report << "],\"capacity\":" << run_spec.capacity
         << ",\"decode_backend\":\"" << run_spec.decode_backend << "\",\"prefill_backend_by_layer\":[";
  for (std::size_t i = 0; i < run_spec.prefill_backend_by_layer.size(); ++i)
    report << (i ? "," : "") << Quote(run_spec.prefill_backend_by_layer[i]);
  report << "]},"
         << "\"state_source\":\"route candidate's own Prefill outputs and each preceding Decode output only\","
         << "\"position\":" << Quote(IsH24GreedyRoute(route) ?
             "empty→P25 commits 0→25; autonomous Decode advances only after a selected non-stop token; final position is reported separately" :
             "empty→P25 commits 0→25; own continuous Decode commits only after all active outputs, states, guards and optional language head succeed") << ','
         << "\"transaction\":" << Quote("one RequestState transaction for all active layers per phase; one commit after all outputs, states, guards and finite checks") << ','
         << "\"backend_policy\":{\"R0\":\"P/D all C++ CPU glue plus RKNN NPU MatMul\","
         << "\"R1H\":\"P all MatMul; D full H4 Graph\",\"R1B\":\"P all MatMul; D 3 GDN plus FA per-layer Graph\","
         << "\"R2H\":\"P GDN0-2 MatMul plus FA3 Graph; D full H4 Graph\","
         << "\"R2B\":\"P GDN0-2 MatMul plus FA3 Graph; D 3 GDN plus FA per-layer Graph\","
         << "\"R3B\":\"P four per-layer Graph blocks; D four per-layer Graph blocks\","
         << "\"R4M\":\"P GDN0-2 C++ CPU glue plus RKNN NPU MatMul; FA3 Prefill Graph; D all four layers C++ CPU glue plus RKNN NPU MatMul\","
         << "\"H4_C1L0_GMASK\":\"P L0 C1-SCAN Graph; L1/2 MatMul; L3 G_MASK Graph; D all four layers MatMul\"},"
         << "\"engine_init_ms_separate\":{\"matmul_wall\":" << matmul_engine_load_ms
         << ",\"graph_rknn_init_api_sum\":" << graph_engine_load_ms
         << ",\"graph_prepare_wall\":" << graph_engine_wall_ms << "},"
         << "\"init_resource_guard\":{\"enabled\":" << (g_init_only_mode ? "true" : "false")
         << ",\"floor_mem_available_kib\":" << kInitOnlyMemAvailableFloorKiB
         << ",\"raw_log\":" << (g_init_only_mode ? Quote("init_resource_samples.jsonl") : std::string("null"))
         << ",\"samples\":[";
  for (std::size_t i = 0; i < g_init_resource_samples.size(); ++i)
    report << (i ? "," : "") << g_init_resource_samples[i];
  report << "]},"
         << "\"graph_resource_strategy\":"
         << Quote(g_resource_policy == "phase-switch" ?
             "one live Graph context; immutable codecs prequeried serially; live context switches are included in P/Decode timing and P-D rearm is listed separately" :
             "all route Graph contexts resident") << ','
         << "\"fd_inventory_stages\":{\"process_start\":"
         << (capture_fd_stages && !g_fd_inventory_process_start.empty() ? g_fd_inventory_process_start : "null")
         << ",\"route_start\":" << fd_route_start
         << ",\"after_first_matmul_context_set\":"
         << (capture_fd_stages && !g_fd_inventory_after_first_matmul.empty() ? g_fd_inventory_after_first_matmul : "null")
         << ",\"after_all_matmul_engine_init\":" << fd_after_matmul_set
         << ",\"after_first_graph_init\":"
         << (capture_fd_stages && !g_fd_inventory_after_first_graph.empty() ? g_fd_inventory_after_first_graph : "null")
         << ",\"after_all_graph_engine_init\":" << fd_after_graph_set
         << ",\"before_owner_close\":" << fd_before_owner_close
         << ",\"after_owner_close\":" << fd_after_owner_close << "},"
         << "\"timing_contract\":" << Quote("CLOCK_MONOTONIC nanoseconds; t_accept is immediately before explicit RequestState reset; per-ID timestamps are after commit and publication; t_return is after request logic and before final state snapshot/report serialization; TTFT includes reset, embedding, all active blocks, final Norm, complete vocabulary head, ArgMax, commit and publication; model load, Engine init, warmups and close are separate") << ','
         << "\"effective_diagnostics\":{" 
         << "\"artifact_capture\":" << (capture ? "true" : "false")
         << ",\"matmul_observations\":" << (g_timing_fastpath ? "false" : "true")
         << ",\"component_profile\":" << (g_collect_profile ? "true" : "false")
         << ",\"sdk_profile\":" << (g_collect_sdk_profile ? "true" : "false")
         << ",\"h24_shared_bank_component_clocks\":" << (g_timing_fastpath ? "false" : "true")
         << ",\"matmul_backend_component_clocks\":"
         << ((component_timing_env && std::string(component_timing_env) == "0") ? "false" :
             (g_collect_profile ? "true" : "false"))
         << ",\"language_output_component_clocks\":" << (g_timing_fastpath ? "false" : "true")
         << ",\"per_token_language_json\":" << (g_timing_fastpath ? "false" : "true")
         << ",\"sdk_resource_trace_env\":" << (resource_trace_env ? Quote(resource_trace_env) : "null")
         << ",\"artifact_capture_env\":" << (capture_env ? Quote(capture_env) : "null")
         << ",\"component_timing_env\":" << (component_timing_env ? Quote(component_timing_env) : "null")
         << ",\"supervisor_resource_sampling_env\":"
         << (supervisor_resource_sampling_env ? Quote(supervisor_resource_sampling_env) : "null")
         << ",\"supervisor_periodic_proc_sampling_enabled\":"
         << (supervisor_resource_sampling_env ?
             (std::string(supervisor_resource_sampling_env) == "1" ? "true" : "false") : "null")
         << ",\"supervisor_monitoring_contract\":\"RUNNING/DONE watchdog and exit status remain; periodic /proc telemetry policy is recorded in the supervisor status\""
         << ",\"token_id_storage_preallocated\":" << (sample.id_receiver.id_storage_ready ? "true" : "false")
         << ",\"token_timestamp_storage_preallocated\":" << (sample.id_receiver.timestamp_storage_ready ? "true" : "false")
         << ",\"token_id_receiver_preallocated\":"
         << ((sample.id_receiver.id_storage_ready && sample.id_receiver.timestamp_storage_ready) ? "true" : "false")
         << ",\"token_id_receiver_no_growth\":" << (sample.id_receiver.no_growth ? "true" : "false")
         << ",\"state_probe_enabled\":" << (g_state_probe_enabled ? "true" : "false") << "},"
         << "\"committed_state_probe\":"
         << (sample.final_state.layers.empty() ? std::string("null") : CommittedStateProbeJson(sample.final_state)) << ','
         << "\"timing_samples\":[";
  for (std::size_t i = 0; i < rows.size(); ++i) report << (i ? "," : "") << rows[i];
  report << "],\"timing_round\":" << timing_round << ",\"warmup_full_requests_per_sample\":" << warmup_count
         << ",\"warmup_total_ms\":[";
  for (std::size_t i = 0; i < warmup_total_ms.size(); ++i) report << (i ? "," : "") << warmup_total_ms[i];
  report << "],\"phase_switch_rearm_total_ms\":" << rearm_total_ms
         << ",\"matmul_context_close\":" << close_rows.str()
         << ",\"matmul_context_close_count\":" << matmul_context_close_count
         << ",\"matmul_context_close_success_count\":" << matmul_context_close_success_count
         << ",\"graph_session_close\":" << graph_close
         << ",\"graph_destroy_api_returns\":[";
  bool first_graph_record = true;
  for (std::size_t i = graph_destroy_begin; i < graph_destroy_end; ++i) {
    const auto& record = g_graph_destroy_records[i];
    if (record.engine_generation != engine_generation) continue;
    auto path = std::find_if(g_graph_path_ids.begin(), g_graph_path_ids.end(),
        [&](const auto& item) { return item.second == record.graph_id; });
    report << (first_graph_record ? "" : ",") << "{\"record_id\":" << record.record_id
           << ",\"owner\":\"Engine\",\"engine_generation\":" << record.engine_generation
           << ",\"graph\":" << Quote(path == g_graph_path_ids.end() ? "UNKNOWN" : path->first)
           << ",\"api\":\"rknn_destroy\",\"rc\":" << record.rc << '}';
    first_graph_record = false;
  }
  report << ']'
         << ",\"graph_destroy_record_range\":{\"begin\":" << graph_destroy_begin
         << ",\"end\":" << graph_destroy_end << ",\"engine_generation\":" << engine_generation << '}'
         << ",\"graph_destroy_record_count\":" << (graph_destroy_end - graph_destroy_begin)
         << ",\"graph_destroy_success_count\":" << graph_destroy_success_count
         << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
         << ",\"prefill_profile_layers\":[";
  for (std::size_t i = 0; i < sample.prefill_profile_records.size(); ++i)
    report << (i ? "," : "") << sample.prefill_profile_records[i];
  report << "],\"decode_profile_steps\":[";
  for (std::size_t i = 0; i < sample.profile_records.size(); ++i)
    report << (i ? "," : "") << sample.profile_records[i];
  report << ']'
         << ",\"transaction_audit\":" << transaction_audit_json
         << ",\"artifact_capture\":" << (capture ? "true" : "false") << '}';
  g_embedding_table.clear(); g_embedding_table.shrink_to_fit();
  return report.str();
}

std::string RunC1RowCatLocalBoard(const std::string& package_root, const std::string& input_root,
                                  const std::string& output_root) {
  const FileMap files = LoadFileManifest(input_root);
  const std::vector<int> selected_i{1, 24, 63};
  struct CaseInput { std::string name; std::vector<float> data; std::vector<float> updates; };
  struct Observation {
    bool available = true;
    std::string failure;
    std::vector<uint16_t> output;
    std::vector<std::vector<uint8_t>> consumed;
    std::string audit;
  };
  std::map<int, std::vector<CaseInput>> cases;
  std::vector<std::string> graph_paths;
  for (int i : selected_i) {
    const std::string base = "C1_LOCAL/I" + std::to_string(i) + "/";
    for (const std::string& name : {"real", "marker", "signed_zero"}) {
      const std::string data_rel = base + name + "_data.f32le.bin";
      const std::string updates_rel = base + name + "_updates.f32le.bin";
      VerifyPackageFile(input_root, data_rel, files);
      VerifyPackageFile(input_root, updates_rel, files);
      CaseInput item{name, ReadF32(input_root + "/" + data_rel), ReadF32(input_root + "/" + updates_rel)};
      Require(item.data.size() == 16u * 64u * 64u && item.updates.size() == 16u * static_cast<std::size_t>(i),
              "C1 local data/update dimensions mismatch for i=" + std::to_string(i) + " case=" + name);
      cases[i].push_back(std::move(item));
    }
    for (const std::string& side : {"OLD", "NEW"}) {
      const std::string graph = package_root + "/graphs/B/C1_LOCAL_I" + std::to_string(i) + "_" + side + ".rknn";
      VerifyGraphFile(graph);
      graph_paths.push_back(graph);
    }
  }

  std::ostringstream rows;
  rows << '[';
  bool first_row = true;
  std::size_t graph_generations = 0;
  for (int i : selected_i) {
    std::map<std::string, Observation> old;
    for (const std::string& side : {"OLD", "NEW"}) {
      const std::string graph = package_root + "/graphs/B/C1_LOCAL_I" + std::to_string(i) + "_" + side + ".rknn";
      g_graph_model_data[graph] = ReadBytes(graph);
      Require(!g_graph_model_data.at(graph).empty(), "empty local C1 Graph: " + graph);
      g_persist_graph_sessions = true;
      ++g_engine_generation; bq58::engine_generation = g_engine_generation;
      ++graph_generations;
      double init_ms = 0.0;
      bool old_graph_failed = false;
      std::string old_graph_error;
      try {
        init_ms = InitializeGraphSession(graph);
      } catch (const std::exception& error) {
        if (side != "OLD") throw;
        old_graph_failed = true;
        old_graph_error = error.what();
      }
      if (old_graph_failed) {
        const std::string init_close_rows = CloseGraphSessions();
        for (const CaseInput& input : cases.at(i)) {
          Observation unavailable; unavailable.available = false; unavailable.failure = old_graph_error;
          unavailable.audit = "{\"engine_init_failed\":true,\"close_api\":" + init_close_rows + "}";
          old.emplace(input.name, std::move(unavailable));
        }
        g_graph_model_data.erase(graph);
        continue;
      }
      const std::string output_name = side == "OLD" ? "old" : "new";
      const std::map<std::string, std::vector<uint32_t>> output_shapes{
          {output_name, {1, 16, 1, 64, 64}}};
      for (const CaseInput& input : cases.at(i)) {
        const std::string audit_dir = output_root + "/I" + std::to_string(i) + "/" + input.name + "/" + side;
        TensorMap tensors{{"data", FloatTensor({1, 16, 1, 64, 64}, input.data)},
                          {"updates", FloatTensor({1, 16, 1, 1, static_cast<uint32_t>(i)}, input.updates)}};
        GraphResult result;
        try {
          result = RunGraph(graph, audit_dir, tensors, output_shapes);
        } catch (const std::exception& error) {
          if (side != "OLD") throw;
          old_graph_failed = true;
          old_graph_error = error.what();
          break;
        }
        Require(result.all_finite, "local C1 graph returned nonfinite output i=" + std::to_string(i) + " case=" + input.name + " side=" + side);
        const std::vector<float>& value = result.outputs.at(output_name).f32;
        Require(value.size() == input.data.size(), "local C1 output element count mismatch");
        Observation obs; obs.audit = result.audit_json;
        obs.output.reserve(value.size());
        for (float x : value) obs.output.push_back(b3::float_to_half(x));
        for (std::size_t index = 0; index < 2; ++index) {
          const std::string consumed = audit_dir + "/consumed_input_" + std::to_string(index) + ".bin";
          Require(::access(consumed.c_str(), R_OK) == 0, "missing local C1 consumed input bytes: " + consumed);
          obs.consumed.push_back(ReadBytes(consumed));
        }
        Require(obs.consumed[0].size() == input.data.size() * sizeof(uint16_t) &&
                obs.consumed[1].size() == input.updates.size() * sizeof(uint16_t),
                "local C1 actual consumed byte count differs from queried FP16 shape");

        bool manual_matches = true;
        for (std::size_t head = 0; head < 16; ++head) {
          for (std::size_t row = 0; row < 64; ++row) {
            for (std::size_t col = 0; col < 64; ++col) {
              const std::size_t out_index = (head * 64 + row) * 64 + col;
              const float expected_f = row == static_cast<std::size_t>(i) && col < static_cast<std::size_t>(i) ?
                  input.updates[head * static_cast<std::size_t>(i) + col] : input.data[out_index];
              if (obs.output[out_index] != b3::float_to_half(expected_f)) manual_matches = false;
            }
          }
        }
        Require(manual_matches, "local C1 result differs from manual row-write coordinates i=" + std::to_string(i) + " case=" + input.name + " side=" + side);
        if (side == "OLD") old.emplace(input.name, std::move(obs));
        else {
          const Observation& prior = old.at(input.name);
          const bool bytes_equal = prior.available && prior.consumed == obs.consumed;
          const bool output_equal = prior.available && prior.output == obs.output;
          if (!first_row) rows << ',';
          first_row = false;
          rows << "{\"i\":" << i << ",\"case\":" << Quote(input.name)
               << ",\"graph_sha256\":" << Quote(adapter::sha256_file(graph))
               << ",\"old_graph_available\":" << (prior.available ? "true" : "false")
               << ",\"old_graph_failure\":" << (prior.failure.empty() ? std::string("null") : Quote(prior.failure))
               << ",\"old_new_consumed_bytes_identical\":" << (prior.available ? (bytes_equal ? "true" : "false") : "null")
               << ",\"old_new_output_fp16_bits_identical\":" << (prior.available ? (output_equal ? "true" : "false") : "null")
               << ",\"manual_coordinate_write_matches\":true,\"all_finite\":true"
               << ",\"consumed_input_sha256\":[" << Quote(adapter::sha256_file(audit_dir + "/consumed_input_0.bin"))
               << ',' << Quote(adapter::sha256_file(audit_dir + "/consumed_input_1.bin")) << ']'
               << ",\"rknn_init_ms_separate\":" << init_ms
               << ",\"old_graph_api\":" << prior.audit << ",\"new_graph_api\":" << obs.audit << '}';
          if (prior.available)
            Require(bytes_equal && output_equal,
                    "old/new local C1 boundary mismatch i=" + std::to_string(i) + " case=" + input.name);
        }
      }
      std::string close_rows;
      if (old_graph_failed) {
        close_rows = CloseGraphSessions();
        for (const CaseInput& input : cases.at(i)) {
          if (old.count(input.name)) continue;
          Observation unavailable; unavailable.available = false; unavailable.failure = old_graph_error;
          unavailable.audit = "{\"run_failed\":true,\"close_api\":" + close_rows + "}";
          old.emplace(input.name, std::move(unavailable));
        }
      } else {
        close_rows = CloseGraphSessions();
      }
      g_graph_model_data.erase(graph);
      Require(close_rows.find("\"api\":\"rknn_destroy\",\"rc\":0") != std::string::npos,
              "local C1 graph Engine did not report successful rknn_destroy: " + graph);
    }
  }
  rows << ']';
  std::ostringstream report;
  report << std::setprecision(12)
         << "{\"schema\":\"BQ411_C1_ROW_CAT_LOCAL_BOARD_V01\",\"status\":\"NEW_GRAPH_AND_CPU_BOUNDARIES_PASS_OLD_GRAPH_EXECUTION_REPORTED_SEPARATELY\""
         << ",\"module\":\"Qwen3.5-0.8B第0层门控差分网络GDN0 chunk内部矩阵行写回局部验证\""
         << ",\"route\":\"RKNN Graph OLD ScatterND vs NEW ROW_CAT Slice/Concat\""
         << ",\"indices\":[1,24,63],\"per_index_cases\":[\"real\",\"marker\",\"signed_zero\"]"
         << ",\"graph_count\":" << graph_paths.size() << ",\"graph_engine_generations\":" << graph_generations
         << ",\"case_count\":9,\"checks\":" << rows.str()
         << ",\"decode_allowed\":false,\"complete_graph_qualification_required_separately\":true}"
         ;
  return report.str();
}

std::string RunFaBoardCausality(const std::string& package_root, const std::string& input_root,
                                const std::string& output_root, std::size_t layer) {
  Require(IsFaLayer(layer), "FA board causal qualification received a non-FA layer");
  const FileMap files = LoadFileManifest(input_root);
  const std::string graph_path = package_root + "/graphs/B/L" + std::to_string(layer) + "_FA_P25.rknn";
  VerifyGraphFile(graph_path);
  if (!g_graph_model_data.count(graph_path)) g_graph_model_data.emplace(graph_path, ReadBytes(graph_path));
  Require(!g_graph_model_data.at(graph_path).empty(), "FA G_MASK Graph bytes are empty");
  const std::vector<std::string> calls{"A1", "A2", "B_PLUS", "A3", "B_MINUS", "A4"};
  std::map<std::string, std::map<std::string, Tensor>> outputs;
  std::vector<std::string> graph_audits;
  const std::size_t destroy_begin = g_graph_destroy_records.size();
  ++g_engine_generation; bq58::engine_generation = g_engine_generation;
  const std::size_t engine_generation = g_engine_generation;
  g_persist_graph_sessions = true;
  const double graph_init_ms = InitializeGraphSession(graph_path);
  const std::string folder = "FA" + std::to_string(layer) + "_CAUSAL/";
  for (const std::string& call : calls) {
    const std::string prefix = folder + call + "/";
    const std::string hidden_rel = prefix + "hidden_at_block_input.f32le.bin";
    const std::string mask_rel = prefix + "attention_mask.f32le.bin";
    const std::string pos_rel = prefix + "position_ids.i64le.bin";
    for (const std::string& relative : {hidden_rel, mask_rel, pos_rel}) VerifyPackageFile(input_root, relative, files);
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, ReadF32(input_root + "/" + hidden_rel))},
                     {"attention_mask", FloatTensor({1, 1, 25, 25}, ReadF32(input_root + "/" + mask_rel))},
                     {"position_ids", IntTensor({4, 1, 25}, ReadI64(input_root + "/" + pos_rel))}};
    GraphResult graph = RunGraph(graph_path, output_root + "/" + call, inputs, BlockOutputShapes(layer, 25));
    Require(graph.all_finite, "FA board G_MASK produced a nonfinite business output at " + call);
    outputs[call] = graph.outputs;
    graph_audits.push_back(graph.audit_json);
  }
  const std::string hidden_name = "hidden_after_layer_" + (layer < 10 ? std::string("0") : std::string()) + std::to_string(layer);
  const std::vector<std::string> business{hidden_name, "present_key_cache", "present_value_cache"};
  for (const std::string& name : business)
    Require(ExactVector(outputs.at("A1").at(name).f32, outputs.at("A2").at(name).f32) &&
            ExactVector(outputs.at("A1").at(name).f32, outputs.at("A3").at(name).f32) &&
            ExactVector(outputs.at("A1").at(name).f32, outputs.at("A4").at(name).f32),
            "FA board repeated A input outputs are not bitwise equal: " + name);
  auto prefix_equal = [&](const std::string& name, const std::string& perturbed) {
    const Tensor& a = outputs.at("A1").at(name);
    const Tensor& b = outputs.at(perturbed).at(name);
    if (a.shape != b.shape || a.f32.size() != b.f32.size()) return false;
    if (name == hidden_name) {
      const std::size_t n = 24u * 1024u;
      return n <= a.f32.size() && std::equal(a.f32.begin(), a.f32.begin() + n, b.f32.begin());
    }
    Require(a.shape == std::vector<uint32_t>({1, 2, 25, 256}),
            "FA K/V business output query shape differs from frozen [1,2,25,256] layout");
    for (std::size_t head = 0; head < 2; ++head) {
      const std::size_t start = head * 25u * 256u;
      const std::size_t count = 24u * 256u;
      if (!std::equal(a.f32.begin() + start, a.f32.begin() + start + count, b.f32.begin() + start)) return false;
    }
    return true;
  };
  auto terminal_delta = [&](const std::string& name, const std::string& perturbed) {
    const Tensor& a = outputs.at("A1").at(name);
    const Tensor& b = outputs.at(perturbed).at(name);
    double maximum = 0.0;
    if (name == hidden_name) {
      const std::size_t start = 24u * 1024u;
      for (std::size_t i = start; i < a.f32.size(); ++i)
        maximum = std::max(maximum, std::fabs(static_cast<double>(a.f32[i]) - b.f32[i]));
    } else {
      Require(a.shape == std::vector<uint32_t>({1, 2, 25, 256}), "FA K/V query shape mismatch");
      for (std::size_t head = 0; head < 2; ++head) {
        const std::size_t start = head * 25u * 256u + 24u * 256u;
        for (std::size_t i = start; i < start + 256u; ++i)
          maximum = std::max(maximum, std::fabs(static_cast<double>(a.f32[i]) - b.f32[i]));
      }
    }
    return maximum;
  };
  std::ostringstream checks;
  checks << '[';
  bool first = true;
  for (const std::string& name : business) {
    const bool plus_prefix = prefix_equal(name, "B_PLUS");
    const bool minus_prefix = prefix_equal(name, "B_MINUS");
    const double plus = terminal_delta(name, "B_PLUS");
    const double minus = terminal_delta(name, "B_MINUS");
    if (!first) checks << ',';
    first = false;
    checks << "{\"output\":" << Quote(name)
           << ",\"prefix_A1_Bplus_bitwise_equal\":" << (plus_prefix ? "true" : "false")
           << ",\"prefix_A1_Bminus_bitwise_equal\":" << (minus_prefix ? "true" : "false")
           << ",\"terminal_max_abs_Bplus\":" << plus << ",\"terminal_max_abs_Bminus\":" << minus << '}';
  }
  checks << ']';
  for (const std::string& name : business)
    Require(prefix_equal(name, "B_PLUS") && prefix_equal(name, "B_MINUS") &&
            terminal_delta(name, "B_PLUS") > 0.0 && terminal_delta(name, "B_MINUS") > 0.0,
            "FA board causal property failed for " + name);
  const std::string graph_close = CloseGraphSessions();
  const std::size_t destroy_end = g_graph_destroy_records.size();
  Require(destroy_end == destroy_begin + 1 && g_graph_destroy_records[destroy_begin].rc == RKNN_SUCC,
          "FA causal Graph owner did not close exactly one context successfully");
  g_graph_model_data.clear();
  std::ostringstream report;
  report << std::setprecision(12)
         << "{\"schema\":\"BQ411_FA_BOARD_CAUSALITY_V01\",\"event_id\":\"BQ411-D-FA" << layer << "-CAUSALITY\","
         << "\"status\":\"PASS_BOARD_FA_GMASK_INTERFACE_FINITE_REPEAT_CAUSALITY\","
         << "\"module\":\"模型第" << layer << "层全注意力FA Prefill完整块，读取此前真实层hidden，产出hidden及本层K/V\","
         << "\"layer\":" << layer << ",\"machine\":\"RK3588 board; RKNN G_MASK Graph\",\"binary_sha256\":" << Quote(g_binary_sha)
         << ",\"runtime_sha256\":" << Quote(g_runtime_sha) << ",\"graph_path\":" << Quote(graph_path)
         << ",\"graph_sha256\":" << Quote(adapter::sha256_file(graph_path))
         << ",\"input_identity\":\"six frozen calls from this layer's official P25 hidden; exact consumed bytes are recorded by each Graph call\","
         << "\"perturbation\":\"terminal hidden coordinate [0,24,0] +/-0.125; no scan\",\"business_outputs\":["
         << Quote(hidden_name) << ",\"present_key_cache\",\"present_value_cache\"],"
         << "\"repeated_A1_A2_A3_A4_bitwise_equal\":true,\"prefix_and_terminal_checks\":" << checks.str()
         << ",\"graph_init_ms\":" << graph_init_ms << ",\"graph_session_close\":" << graph_close
         << ",\"engine_generation\":" << engine_generation << ",\"graph_destroy_record_count\":" << (destroy_end - destroy_begin)
         << ",\"graph_destroy_rc\":" << g_graph_destroy_records[destroy_begin].rc
         << ",\"calls\":[";
  for (std::size_t i = 0; i < graph_audits.size(); ++i) report << (i ? "," : "") << graph_audits[i];
  report << "]}";
  return report.str();
}

std::string RunD01GdnPrefillDecode(const std::string& package_root, const std::string& input_root,
                                   const std::string& output_root, const std::string& route) {
  const FileMap input_files = LoadFileManifest(input_root);
  for (const std::string& name : {"prefill_ids.i64le.bin", "feedback_ids.i64le.bin", "token_embedding.f32le.bin"})
    VerifyPackageFile(input_root, name, input_files);
  const std::vector<int64_t> ids = ReadI64(input_root + "/prefill_ids.i64le.bin");
  const std::vector<int64_t> feedback = ReadI64(input_root + "/feedback_ids.i64le.bin");
  g_embedding_table = ReadF32(input_root + "/token_embedding.f32le.bin");
  Require(ids.size() == 25 && feedback.size() == 4, "D01 H04 token-ID count mismatch");
  Require(g_embedding_table.size() == 248320u * kHidden, "D01 embedding table shape mismatch");
  const std::string prefill_file = route == "D02" ? "D02_L0_GDN_P25.rknn" :
                                   route == "D04" ? "D04_L0_GDN_P25.rknn" : "L0_GDN_P25.rknn";
  const std::string prefill_graph = package_root + "/graphs/B/" + prefill_file;
  const std::string decode_graph = package_root + "/graphs/B/L0_GDN_D1.rknn";
  VerifyGraphFile(prefill_graph);
  VerifyGraphFile(decode_graph);

  state::RequestState request({0}, 64);
  std::vector<std::string> records;
  double graph_init_ms = 0.0;
  const auto request_start = Clock::now();
  g_persist_graph_sessions = true;
  graph_init_ms += InitializeGraphSession(prefill_graph);
  const auto prefill_start = Clock::now();
  std::vector<float> hidden = LookupEmbedding(ids);
  auto ptx = request.BeginTransaction(0, 25);
  TensorMap p_inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, hidden)},
                     {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                     {"position_ids", PositionIds(0, 25)}};
  GraphResult p = RunGraph(prefill_graph, output_root + "/P_L0_GDN", p_inputs, BlockOutputShapes(0, 25));
  hidden = p.outputs.at("hidden_after_layer_00").f32;
  StageGdn(&ptx, 0, p.outputs.at("present_conv_state"), p.outputs.at("present_recurrent_state"));
  ptx.Commit();
  const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
  const auto prefill_end = Clock::now();
  records.push_back(p.audit_json);
  WriteBytes(output_root + "/prefill_hidden.f32le.bin", hidden.data(), hidden.size() * sizeof(float));
  SaveState(output_root, request.Snapshot(), 25);

  const std::string p_close = CloseGraphSessions();
  g_persist_graph_sessions = true;
  graph_init_ms += InitializeGraphSession(decode_graph);
  const double handoff_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_end).count();
  std::vector<double> decode_ms;
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t position = 25 + step;
    const auto decode_start = Clock::now();
    auto dtx = request.BeginTransaction(position, 1);
    hidden = LookupEmbedding({feedback[step]});
    TensorMap d_inputs{{"hidden_at_block_input", FloatTensor({1, 1, 1024}, hidden)},
                       {"attention_mask", StepMask(position)},
                       {"position_ids", PositionIds(position, 1)}};
    AddBlockStates(&d_inputs, dtx, 0, position);
    GraphResult d = RunGraph(decode_graph, output_root + "/D" + std::to_string(position) + "_L0_GDN",
                             d_inputs, BlockOutputShapes(0, position + 1, true));
    hidden = d.outputs.at("hidden_after_layer_00").f32;
    StageGdn(&dtx, 0, d.outputs.at("present_conv_state"), d.outputs.at("present_recurrent_state"));
    dtx.Commit();
    records.push_back(d.audit_json);
    WriteBytes(output_root + "/decode_position_" + std::to_string(position) + "_hidden.f32le.bin",
               hidden.data(), hidden.size() * sizeof(float));
    SaveState(output_root, request.Snapshot(), position + 1);
    decode_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count());
  }
  Require(request.position() == 29, "GDN Prefill graph state did not commit through position 29");
  const std::string d_close = CloseGraphSessions();
  std::ostringstream report;
  report << std::setprecision(12) << "{\"schema\":\"BQ42_GDN0_GRAPH_P25_CONTINUOUS_D4_V01\","
      << "\"binary_sha256\":" << Quote(g_binary_sha) << ",\"runtime_sha256\":" << Quote(g_runtime_sha) << ','
      << "\"diagnostic\":" << Quote(route) << ","
      << "\"status\":\"GDN0_GRAPH_P25_SELF_STATE_CONTINUOUS_D4_COMPLETE\","
      << "\"module\":\"模型第0层门控差分网络GDN，先用冻结官方纯Torch核心导出的Prefill Graph产生hidden与conv/S状态，再由同一层Decode Graph读取该状态\","
      << "\"execution\":\"board RK3588; RKNN Graph runner; NPU/CPU placement per SDK evidence, not inferred from successful compile\","
      << "\"sample_role\":\"H04_CHAT_FULL known forced-feedback replay; not autonomous generation\","
      << "\"prompt_tokens\":25,\"feedback_tokens\":4,\"state_source\":"
      << Quote(route + " candidate Prefill output and its prior Decode outputs only") << ","
      << "\"positions\":\"empty to Prefill 0→25, then D25-D28 commits 25→29\","
      << "\"prefill_ms\":" << prefill_ms << ",\"prefill_to_decode_ms\":" << handoff_ms
      << ",\"decode_ms_by_step\":[";
  for (std::size_t i = 0; i < decode_ms.size(); ++i) report << (i ? "," : "") << decode_ms[i];
  double decode_total = 0.0; for (double value : decode_ms) decode_total += value;
  report << "],\"decode_total_ms\":" << decode_total << ",\"request_total_ms\":"
      << std::chrono::duration<double, std::milli>(Clock::now() - request_start).count()
      << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"phase_switch_close_prefill\":" << p_close << ",\"engine_close_decode\":" << d_close
      << ",\"final_position\":" << request.position() << ",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) report << (i ? "," : "") << records[i];
  report << "]}";
  request.Close();
  g_embedding_table.clear(); g_embedding_table.shrink_to_fit();
  return report.str();
}

std::string DifferenceJson(const std::vector<float>& expected, const std::vector<float>& actual,
                           std::size_t compare_count = 0) {
  const std::size_t count = compare_count ? compare_count : expected.size();
  Require(actual.size() >= count && expected.size() >= count, "single-block diagnostic prefix size mismatch");
  long double error2 = 0.0L, reference2 = 0.0L, actual2 = 0.0L, dot = 0.0L;
  double maximum = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < count; ++i) {
    finite = finite && std::isfinite(expected[i]) && std::isfinite(actual[i]);
    const long double a = expected[i], b = actual[i], difference = b - a;
    error2 += difference * difference; reference2 += a * a; actual2 += b * b; dot += a * b;
    maximum = std::max(maximum, static_cast<double>(std::fabs(difference)));
  }
  const double nrmse = static_cast<double>(std::sqrt(error2) / std::max<long double>(std::sqrt(reference2), 1.0e-30L));
  const double cosine = reference2 > 0.0L && actual2 > 0.0L ?
      static_cast<double>(dot / std::sqrt(reference2 * actual2)) : 1.0;
  std::ostringstream out; out << std::setprecision(12) << "{\"count\":" << count << ",\"max_abs\":" << maximum
      << ",\"nrmse\":" << nrmse << ",\"cosine\":" << cosine
      << ",\"all_finite\":" << (finite ? "true" : "false") << '}';
  return out.str();
}

std::string RunSingleBlock(const std::string& input_root, const std::string& output_root,
                           std::size_t layer, MatmulEngine* engine, double engine_load_ms,
                           bool inject_fault = true, bool close_engine = true,
                           const std::vector<float>* prefetched_p_input = nullptr,
                           const std::vector<std::vector<float>>* prefetched_decode_inputs = nullptr,
                           std::vector<double>* timing_components_ms = nullptr,
                           bool formal_timing = false,
                           double* parent_total_ms = nullptr,
                           bool package_preverified = false) {
  Require(layer == 0 || layer == 3, "Q4 single-block route supports only GDN0 or FA3");
  Require(engine != nullptr, "single-block route is missing its RKNN MatMul engine");
  const std::string kind = LayerKind(layer);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L" + std::to_string(layer) + "_" + kind;
  FileMap files;
  const std::string prefix = "cases/H04_CHAT_FULL/L" + std::to_string(layer) + "_" + kind + "/";
  if (!package_preverified) {
    files = LoadFileManifest(input_root);
    for (const std::string& phase_step : {"P_L" + std::to_string(layer) + "_STEP00",
        "D_L" + std::to_string(layer) + "_STEP01", "D_L" + std::to_string(layer) + "_STEP02",
        "D_L" + std::to_string(layer) + "_STEP03", "D_L" + std::to_string(layer) + "_STEP04"}) {
      for (const std::string& suffix : {"_input.f32le.bin", "_output.f32le.bin", "_state0.f32le.bin", "_state1.f32le.bin"})
        VerifyPackageFile(input_root, prefix + phase_step + suffix, files);
    }
  }
  if (prefetched_p_input != nullptr)
    Require(prefetched_p_input->size() == 25 * kHidden, "cached single-block Prefill input shape mismatch");
  if (prefetched_decode_inputs != nullptr) {
    Require(prefetched_decode_inputs->size() == 4, "cached single-block Decode input count mismatch");
    for (const auto& input : *prefetched_decode_inputs)
      Require(input.size() == kHidden, "cached single-block Decode input shape mismatch");
  }
  state::RequestState request({layer}, 64);
  const auto request_start = Clock::now();
  const std::vector<float> p_input_file = prefetched_p_input == nullptr ?
      ReadF32(case_root + "/P_L" + std::to_string(layer) + "_STEP00_input.f32le.bin") : std::vector<float>{};
  const std::vector<float>& p_input = prefetched_p_input == nullptr ? p_input_file : *prefetched_p_input;
  const auto prefill_start = Clock::now();
  Require(p_input.size() == 25 * kHidden, "single-block Prefill hidden shape mismatch");
  q4::BlockResult p;
  {
    auto tx = request.BeginTransaction(0, 25);
    p = engine->Run(p_input.data(), 25, 0, tx);
    Require(p.finite, "nonfinite single-block Prefill output");
    tx.Commit();
  }
  const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
  const std::string prefill_shape_switches = engine->last_shape_switches.empty() ?
      "[]" : engine->last_shape_switches;
  const std::string prefill_linears = engine->last_observations.empty() ?
      "[]" : engine->last_observations;
  const std::string prefill_cpu_components = engine->last_component_timing;
  if (timing_components_ms != nullptr) timing_components_ms->push_back(prefill_ms);
  if (g_capture_artifacts)
    WriteBytes(output_root + "/prefill_hidden.f32le.bin", p.output.data(), p.output.size() * sizeof(float));
  const std::string p_expected_path = case_root + "/P_L" + std::to_string(layer) + "_STEP00_output.f32le.bin";
  const std::string p_expected_state0_path = case_root + "/P_L" + std::to_string(layer) + "_STEP00_state0.f32le.bin";
  const std::string p_expected_state1_path = case_root + "/P_L" + std::to_string(layer) + "_STEP00_state1.f32le.bin";
  std::vector<float> p_state0, p_state1;
  if ((!formal_timing && !g_profile_lite) || g_capture_artifacts) {
    const auto p_snapshot = request.Snapshot();
    const state::LayerRequestState& p_layer_state = p_snapshot.layers.front();
    p_state0 = layer == 3 ? p_layer_state.keys : p_layer_state.convolution_history;
    p_state1 = layer == 3 ? p_layer_state.values : p_layer_state.recurrent_matrix;
  }
  if (g_capture_artifacts) {
    WriteBytes(output_root + "/prefill_state0.f32le.bin", p_state0.data(), p_state0.size() * sizeof(float));
    WriteBytes(output_root + "/prefill_state1.f32le.bin", p_state1.data(), p_state1.size() * sizeof(float));
  }
  std::ostringstream steps;
  steps << "[";
  std::vector<double> decode_ms;
  bool fault_caught = false, rollback_exact = false;
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t position = 25 + step;
    const std::string stem = "D_L" + std::to_string(layer) + "_STEP" + (step < 9 ? "0" : "") + std::to_string(step + 1);
    const std::vector<float> input_file = prefetched_decode_inputs == nullptr ?
        ReadF32(case_root + "/" + stem + "_input.f32le.bin") : std::vector<float>{};
    const std::vector<float>& input = prefetched_decode_inputs == nullptr ? input_file : (*prefetched_decode_inputs)[step];
    Require(input.size() == kHidden, "single-block Decode hidden shape mismatch");
    if (step == 0 && inject_fault) {
      const state::StateSnapshot before_fault = request.Snapshot();
      try {
        auto fault_tx = request.BeginTransaction(position, 1);
        (void)engine->Run(input.data(), 1, position, fault_tx, true);
        fault_tx.Commit();
      } catch (const std::exception& error) {
        fault_caught = std::string(error.what()).find("INJECTED_AFTER_MIXER_STATE_STAGE") != std::string::npos;
      }
      rollback_exact = fault_caught && ExactSnapshot(before_fault, request.Snapshot());
      Require(rollback_exact, "single-block mixer-stage exception did not rollback exact state");
    }
    const auto decode_start = Clock::now();
    q4::BlockResult decoded;
    {
      auto tx = request.BeginTransaction(position, 1);
      decoded = engine->Run(input.data(), 1, position, tx);
      Require(decoded.finite, "nonfinite single-block Decode output");
      tx.Commit();
    }
    decode_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count());
    if (timing_components_ms != nullptr) timing_components_ms->push_back(decode_ms.back());
    if (g_capture_artifacts)
      WriteBytes(output_root + "/decode_position_" + std::to_string(position) + "_hidden.f32le.bin",
                 decoded.output.data(), decoded.output.size() * sizeof(float));
    std::vector<float> state0, state1;
    if ((!formal_timing && !g_profile_lite) || g_capture_artifacts) {
      const state::StateSnapshot snapshot = request.Snapshot();
      const state::LayerRequestState& current_state = snapshot.layers.front();
      state0 = layer == 3 ? current_state.keys : current_state.convolution_history;
      state1 = layer == 3 ? current_state.values : current_state.recurrent_matrix;
    }
    if (g_capture_artifacts) {
      WriteBytes(output_root + "/decode_position_" + std::to_string(position) + "_state0.f32le.bin",
                 state0.data(), state0.size() * sizeof(float));
      WriteBytes(output_root + "/decode_position_" + std::to_string(position) + "_state1.f32le.bin",
                 state1.data(), state1.size() * sizeof(float));
    }
    if (!formal_timing && !g_profile_lite) {
      if (step) steps << ',';
      steps << "{\"position\":" << position << ",\"committed_position\":" << request.position();
      const std::string expected_output_path = case_root + "/" + stem + "_output.f32le.bin";
      const std::string expected_state0_path = case_root + "/" + stem + "_state0.f32le.bin";
      const std::string expected_state1_path = case_root + "/" + stem + "_state1.f32le.bin";
      const std::vector<float> expected_state0 = ReadF32(expected_state0_path);
      const std::vector<float> expected_state1 = ReadF32(expected_state1_path);
      steps << ",\"hidden\":" << DifferenceJson(ReadF32(expected_output_path), decoded.output)
            << ",\"state0\":" << DifferenceJson(expected_state0, state0, expected_state0.size())
            << ",\"state1\":" << DifferenceJson(expected_state1, state1, expected_state1.size())
            << ",\"linears\":" << engine->last_observations
            << ",\"cpu_component_timing\":"
            << (g_collect_profile ? engine->last_component_timing : std::string("null"))
            << ",\"matmul_shape_switches\":" << engine->last_shape_switches;
      steps << '}';
    }
  }
  steps << ']';
  Require(request.position() == 29, "single-block route did not commit H04 positions 25→29");
  const double p_to_d4_parent_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - request_start).count();
  if (parent_total_ms != nullptr) *parent_total_ms = p_to_d4_parent_ms;
  const std::string close_json = close_engine ? engine->Close() : "[]";
  std::ostringstream report; report << std::setprecision(12)
      << "{\"schema\":\"BQ4_SINGLE_BLOCK_MATMUL_V01\",\"status\":\"H04_SINGLE_BLOCK_CPP_MATMUL_COMPLETE\","
      << "\"binary_sha256\":" << Quote(g_binary_sha) << ",\"runtime_sha256\":" << Quote(g_runtime_sha) << ','
      << "\"module\":" << Quote(kind == "GDN" ? "门控差分网络完整块" : "全注意力完整块")
      << ",\"model_layer\":" << layer << ",\"input_provenance\":"
      << Quote(layer == 0 ? "official token embedding at model layer 0" : "official upstream layers 0-2 hidden at model layer 3")
      << ",\"execution\":\"C++ block: CPU state/mixer/nonlinear work; RKNN NPU MatMul for large Linear\","
      << "\"prefill_ms\":" << prefill_ms << ",\"decode_ms_by_step\":[";
  for (std::size_t i = 0; i < decode_ms.size(); ++i) report << (i ? "," : "") << decode_ms[i];
  double dsum = 0.0; for (double ms : decode_ms) dsum += ms;
  report << "],\"decode_total_ms\":" << dsum << ",\"matmul_engine_load_ms_separate\":" << engine_load_ms
      << ",\"prefill_cpu_component_timing\":"
      << (g_collect_profile ? prefill_cpu_components : std::string("null"))
      << ",\"prefill_linear_observations\":" << prefill_linears
      << ",\"prefill_matmul_shape_switches\":" << prefill_shape_switches
      << ",\"prefill_diagnostics\":";
  if (formal_timing || g_profile_lite) report << "null";
  else report << "{\"hidden\":" << DifferenceJson(ReadF32(p_expected_path), p.output)
      << ",\"state0\":" << DifferenceJson(ReadF32(p_expected_state0_path), p_state0, ReadF32(p_expected_state0_path).size())
      << ",\"state1\":" << DifferenceJson(ReadF32(p_expected_state1_path), p_state1, ReadF32(p_expected_state1_path).size()) << '}';
  report << ",\"decode\":" << steps.str() << ",\"transaction\":{\"fault_injected\":"
      << (inject_fault ? "true" : "false") << ",\"fault_after_mixer_state_caught\":"
      << (fault_caught ? "true" : "false") << ",\"rollback_bitwise_exact\":" << (rollback_exact ? "true" : "false")
      << ",\"same_position_retry_position\":25},\"close_returns\":" << close_json
      << ",\"p_to_d4_parent_ms\":" << p_to_d4_parent_ms
      << ",\"artifact_capture\":" << (g_capture_artifacts ? "true" : "false") << '}';
  request.Close();
  return report.str();
}

std::string RunSingleBlockRepeated(const std::string& input_root, const std::string& output_root,
                                   std::size_t layer, MatmulEngine* engine, double engine_load_ms,
                                   const std::string& mode) {
  Require(layer == 0 || layer == 3, "BQ46 profile/timing route supports GDN0 or FA3");
  Require(mode == "timing" || mode == "profile-lite",
          "BQ46 repeated single-block mode must be timing or profile-lite");
  const std::size_t warmups = 2;
  const std::size_t repetitions = mode == "profile-lite" ? 3 : 1;
  const std::string kind = LayerKind(layer);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L" + std::to_string(layer) + "_" + kind;
  const FileMap files = LoadFileManifest(input_root);
  for (const std::string& phase_step : {"P_L" + std::to_string(layer) + "_STEP00",
      "D_L" + std::to_string(layer) + "_STEP01", "D_L" + std::to_string(layer) + "_STEP02",
      "D_L" + std::to_string(layer) + "_STEP03", "D_L" + std::to_string(layer) + "_STEP04"}) {
    VerifyPackageFile(input_root, "cases/H04_CHAT_FULL/L" + std::to_string(layer) + "_" + kind + "/" +
                      phase_step + "_input.f32le.bin", files);
    if (mode != "timing") {
      for (const std::string& suffix : {"_output.f32le.bin", "_state0.f32le.bin", "_state1.f32le.bin"})
        VerifyPackageFile(input_root, "cases/H04_CHAT_FULL/L" + std::to_string(layer) + "_" + kind + "/" +
                          phase_step + suffix, files);
    }
  }
  const std::vector<float> prefetched_p_input = ReadF32(case_root + "/P_L" + std::to_string(layer) + "_STEP00_input.f32le.bin");
  std::vector<std::vector<float>> prefetched_decode_inputs;
  prefetched_decode_inputs.reserve(4);
  for (std::size_t step = 1; step <= 4; ++step) {
    const std::string stem = std::string("D_L") + std::to_string(layer) + "_STEP" +
        (step < 10 ? "0" : "") + std::to_string(step);
    prefetched_decode_inputs.push_back(ReadF32(case_root + "/" + stem + "_input.f32le.bin"));
  }
  std::ostringstream rows;
  rows << '[';
  for (std::size_t sequence = 0; sequence < warmups + repetitions; ++sequence) {
    const bool measured = sequence >= warmups;
    if (sequence) rows << ',';
    std::vector<double> components_ms;
    double parent_total_ms = 0.0;
    const std::string report = RunSingleBlock(input_root, output_root, layer, engine, engine_load_ms,
        false, false, &prefetched_p_input, &prefetched_decode_inputs, &components_ms,
        mode == "timing", &parent_total_ms, true);
    double request_compute_ms = 0.0;
    for (double value : components_ms) request_compute_ms += value;
    rows << "{\"sequence\":" << sequence << ",\"phase\":"
         << Quote(measured ? (mode == "timing" ? "formal_measured" : "fixed_diagnostic_repeat") : "warmup")
         << ",\"file_io_during_phase_timing\":false,\"phase_components_ms\":[";
    for (std::size_t i = 0; i < components_ms.size(); ++i) rows << (i ? "," : "") << components_ms[i];
    rows << "],\"phase_sum_ms\":" << request_compute_ms
         << ",\"p_to_d4_parent_ms\":" << parent_total_ms
         << ",\"orchestration_gap_ms\":" << std::max(0.0, parent_total_ms - request_compute_ms)
         << ",\"report\":" << report << '}';
  }
  rows << ']';
  const std::string close_json = engine->Close();
  std::ostringstream repeated;
  repeated << "{\"schema\":\"BQ46_SINGLE_BLOCK_MATMUL_REPEAT_EVENT_V01\",\"status\":\"COMPLETE\","
      << "\"module\":" << Quote(layer == 0 ?
          "Qwen3.5-0.8B模型第0层完整门控差分网络GDN0；CPU执行状态、卷积和递归计算，RKNN MatMul API执行大Linear" :
          "Qwen3.5-0.8B模型第3层完整全注意力FA3；CPU执行状态和非线性工作，RKNN MatMul API执行大Linear")
      << ",\"route\":\"MatMul P25+continuous MatMul D25-D28\",\"mode\":" << Quote(mode)
      << ",\"sample_role\":" << Quote(g_sample_role)
      << ",\"prefill_and_decode_each_sequence_uses_fresh_request_state\":true"
      << ",\"matmul_contexts_resident_across_warmups_and_measurement\":true"
      << ",\"warmup_sequences\":2,\"diagnostic_repeats\":" << (mode == "profile-lite" ? repetitions : 0)
      << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
      << ",\"engine_load_ms_separate\":" << engine_load_ms
      << ",\"sequence_reports\":" << rows.str() << ",\"engine_close_returns\":" << close_json << '}';
  return repeated.str();
}

std::string RunGdn0DecodeOnlyRepeated(const std::string& package_root,
                                     const std::string& input_root,
                                     const std::string& seed_root,
                                     const std::string& output_root,
                                     const std::string& route,
                                     const std::string& mode,
                                     MatmulEngine* matmul_engine,
                                     double engine_load_ms) {
  Require(route == "D0MM" || route == "D0D04" || route == "D0B1",
          "BQ46 Decode-only backend route is not registered");
  Require(mode == "normal" || mode == "qualify" || mode == "profile-lite" ||
          mode == "profile-detail" || mode == "timing",
          "BQ46 Decode-only mode is not supported");
  const bool use_matmul = route == "D0MM";
  Require(use_matmul == (matmul_engine != nullptr),
          "Decode-only route and MatMul Engine ownership disagree");
  const std::string graph_path = package_root + "/graphs/B/" +
      (route == "D0B1" ? "L0_GDN_D1_B1.rknn" : "L0_GDN_D1.rknn");
  if (!use_matmul) {
    VerifyGraphFile(graph_path);
    g_graph_model_data[graph_path] = ReadBytes(graph_path);
    Require(!g_graph_model_data.at(graph_path).empty(), "empty GDN0 Decode graph");
    g_persist_graph_sessions = true;
  }

  const FileMap input_files = LoadFileManifest(input_root);
  const FileMap seed_files = LoadFileManifest(seed_root);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L0_GDN";
  const std::string case_prefix = "cases/H04_CHAT_FULL/L0_GDN/";
  const auto read_case = [&](const std::string& rel) {
    VerifyPackageFile(input_root, case_prefix + rel, input_files);
    return ReadF32(case_root + "/" + rel);
  };
  std::vector<std::vector<float>> decode_inputs(4), expected_hidden(4), expected_state0(4), expected_state1(4);
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t n = step + 1;
    const std::string stem = std::string("D_L0_STEP") + (n < 10 ? "0" : "") + std::to_string(n);
    decode_inputs[step] = read_case(stem + "_input.f32le.bin");
    expected_hidden[step] = read_case(stem + "_output.f32le.bin");
    expected_state0[step] = read_case(stem + "_state0.f32le.bin");
    expected_state1[step] = read_case(stem + "_state1.f32le.bin");
    Require(decode_inputs[step].size() == kHidden, "Decode-only hidden shape mismatch");
  }
  VerifyPackageFile(seed_root, "prefill_state0.f32le.bin", seed_files);
  VerifyPackageFile(seed_root, "prefill_state1.f32le.bin", seed_files);
  const std::vector<float> seed_conv = ReadF32(seed_root + "/prefill_state0.f32le.bin");
  const std::vector<float> seed_recurrent = ReadF32(seed_root + "/prefill_state1.f32le.bin");
  Require(seed_conv.size() == 6144u * 4u && seed_recurrent.size() == 16u * 128u * 128u,
          "MatMul P25 seed state shape mismatch");
  const std::map<std::string, std::vector<uint32_t>> expected_graph_outputs{
      {"hidden_after_layer_00", {1, 1, 1024}},
      {"present_conv_state", {1, 6144, 4}},
      {"present_recurrent_state", {1, 16, 128, 128}}};

  double graph_init_ms = 0.0;
  if (!use_matmul) graph_init_ms = InitializeGraphSession(graph_path);
  const std::size_t warmups = mode == "timing" || mode == "profile-lite" ? 2 : 0;
  const std::size_t diagnostic_repeats = mode == "profile-lite" ? 3 : 0;
  const std::size_t sequences = warmups + (mode == "profile-lite" ? diagnostic_repeats : 1);
  std::ostringstream sequence_rows;
  sequence_rows << '[';
  std::vector<double> measured_step_ms;
  std::vector<double> measured_total_ms;
  bool all_finite = true;
  for (std::size_t sequence = 0; sequence < sequences; ++sequence) {
    const bool is_warmup = sequence < warmups;
    const std::string phase = is_warmup ? "warmup" :
        (mode == "timing" ? "formal_measured" :
         (mode == "profile-lite" ? "fixed_diagnostic_repeat" : "qualification"));
    state::RequestState request({0}, 64);
    {
      auto seed_tx = request.BeginTransaction(0, 25);
      state::LayerRequestState& target = seed_tx.Layer(0);
      target.convolution_history = seed_conv;
      target.recurrent_matrix = seed_recurrent;
      seed_tx.Commit();
    }
    Require(request.position() == 25, "Decode-only state seed did not commit position 25");
    double sequence_total_ms = 0.0;
    std::vector<double> step_ms;
    std::vector<std::string> step_rows;
    for (std::size_t step = 0; step < 4; ++step) {
      const std::size_t position = 25 + step;
      const auto step_start = Clock::now();
      double transaction_begin_ms = 0.0, graph_input_prepare_ms = 0.0;
      double graph_stage_ms = 0.0, transaction_commit_ms = 0.0;
      q4::BlockResult matmul_result;
      GraphResult graph_result;
      {
        const auto begin_start = Clock::now();
        auto tx = request.BeginTransaction(position, 1);
        transaction_begin_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin_start).count();
        if (use_matmul) {
          matmul_result = matmul_engine->Run(decode_inputs[step].data(), 1, position, tx);
          Require(matmul_result.finite, "nonfinite GDN0 MatMul Decode result");
        } else {
          const auto input_start = Clock::now();
          const state::LayerRequestState& current = tx.ReadLayer(0);
          TensorMap graph_inputs{
              {"hidden_at_block_input", FloatTensor({1, 1, 1024}, decode_inputs[step])},
              {"past_conv_state", FloatTensor({1, 6144, 4}, current.convolution_history)},
              {"past_recurrent_state", FloatTensor({1, 16, 128, 128}, current.recurrent_matrix)}};
          graph_input_prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - input_start).count();
          const std::string audit_dir = output_root + "/sequence_" + std::to_string(sequence) +
              "/D" + std::to_string(position);
          if (g_capture_artifacts) MakeDir(audit_dir);
          graph_result = RunGraph(graph_path, g_capture_artifacts ? audit_dir : std::string(),
                                  graph_inputs, expected_graph_outputs);
          Require(graph_result.all_finite, "nonfinite GDN0 Graph Decode output; transaction rolled back");
          const auto stage_start = Clock::now();
          StageGdn(&tx, 0, graph_result.outputs.at("present_conv_state"),
                   graph_result.outputs.at("present_recurrent_state"));
          graph_stage_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
        }
        const auto commit_start = Clock::now();
        tx.Commit();
        transaction_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - commit_start).count();
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - step_start).count();
      sequence_total_ms += elapsed_ms;
      step_ms.push_back(elapsed_ms);
      if (!is_warmup && mode == "timing") measured_step_ms.push_back(elapsed_ms);
      if (request.position() != position + 1)
        throw std::runtime_error("Decode-only state did not advance by one token");

      if (!is_warmup && mode != "timing") {
        const state::StateSnapshot snapshot = request.Snapshot();
        const state::LayerRequestState& actual = snapshot.layers.front();
        const std::vector<float>& hidden = use_matmul ? matmul_result.output : graph_result.outputs.at("hidden_after_layer_00").f32;
        std::ostringstream row;
        row << std::setprecision(12) << "{\"position\":" << position
            << ",\"committed_position\":" << request.position()
            << ",\"step_total_ms\":" << elapsed_ms
            << ",\"transaction_begin_shadow_copy_ms\":" << transaction_begin_ms
            << ",\"graph_input_prepare_copy_ms\":" << graph_input_prepare_ms
            << ",\"graph_stage_ms\":" << graph_stage_ms
            << ",\"transaction_commit_ms\":" << transaction_commit_ms
            << ",\"hidden\":" << DifferenceJson(expected_hidden[step], hidden)
            << ",\"conv_state\":" << DifferenceJson(expected_state0[step], actual.convolution_history)
            << ",\"recurrent_state\":" << DifferenceJson(expected_state1[step], actual.recurrent_matrix);
        if (use_matmul) {
          row << ",\"cpu_component_timing\":" <<
              (g_collect_profile ? matmul_engine->last_component_timing : std::string("null"))
              << ",\"linear_observations\":" <<
              (g_timing_fastpath ? std::string("[]") : matmul_engine->last_observations)
              << ",\"matmul_shape_switches\":" << matmul_engine->last_shape_switches;
        } else {
          row << ",\"graph_component_timing\":" << GraphTimingJson(graph_result)
              << ",\"queried_input_consumption\":[";
          for (std::size_t i = 0; i < graph_result.input_profile_rows.size(); ++i)
            row << (i ? "," : "") << graph_result.input_profile_rows[i];
          row << "],\"graph_detail\":" << (graph_result.audit_json.empty() ? "null" : graph_result.audit_json);
        }
        row << '}';
        step_rows.push_back(row.str());
      }
    }
    Require(request.position() == 29, "Decode-only sequence did not commit positions 25→29");
    if (!is_warmup && mode == "timing") measured_total_ms.push_back(sequence_total_ms);
    if (!is_warmup && mode != "timing") {
      if (sequence > warmups) sequence_rows << ',';
      sequence_rows << "{\"sequence\":" << sequence << ",\"phase\":" << Quote(phase)
          << ",\"initial_state_source\":\"actual C++/RKNN MatMul GDN0 Prefill P25 state\""
          << ",\"state_position\":\"25→29\",\"decode_total_ms\":" << sequence_total_ms
          << ",\"decode_ms_by_step\":[";
      for (std::size_t i = 0; i < step_ms.size(); ++i) sequence_rows << (i ? "," : "") << step_ms[i];
      sequence_rows << "],\"steps\":[";
      for (std::size_t i = 0; i < step_rows.size(); ++i) sequence_rows << (i ? "," : "") << step_rows[i];
      sequence_rows << "]}";
    }
    request.Close();
    (void)step_ms;
  }
  sequence_rows << ']';
  std::string engine_close = "[]";
  std::string graph_close = "[]";
  double engine_close_ms = 0.0;
  double graph_close_ms = 0.0;
  if (use_matmul) {
    const auto close_started = Clock::now();
    engine_close = matmul_engine->Close();
    engine_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - close_started).count();
  } else {
    const auto close_started = Clock::now();
    graph_close = CloseGraphSessions();
    graph_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - close_started).count();
  }
  for (const double ms : measured_step_ms) if (!(ms >= 0.0)) all_finite = false;
  double measured_total = 0.0; for (const double ms : measured_total_ms) measured_total += ms;
  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ46_GDN0_DECODE_ONLY_BACKEND_EVENT_V01\",\"status\":\""
      << (all_finite ? "COMPLETE" : "FAIL") << "\",\"route\":" << Quote(route)
      << ",\"module\":\"Qwen3.5-0.8B第0层完整门控差分网络GDN0；用conv历史和递归S处理当前token\""
      << ",\"backend\":" << Quote(use_matmul ?
          "C++ CPU状态/卷积/Norm/FFN胶水 + RKNN NPU MatMul大Linear" :
          (route == "D0B1" ? "RKNN Graph GDN0 B1 Decode" : "RKNN Graph GDN0 D04原式Decode"))
      << ",\"graph_input_pack_mode\":" << Quote(use_matmul ? "NOT_APPLICABLE" :
          (g_gdn_pack_mode == "LEGACY" ? "LEGACY_ALLOC_TRANSPOSE_FP16" :
           g_gdn_pack_mode == "REUSE" ? "C1_REUSE_TRANSPOSE_AND_FP16" : "C2_FUSED_TRANSPOSE_FP16"))
      << ",\"sample_role\":\"known H04_CHAT_FULL fixed-feedback replay; not blind and not autonomous\""
      << ",\"mode\":" << Quote(mode) << ",\"common_state_source\":\"actual no-fault MatMul GDN0 Prefill P25 conv/S snapshot\""
      << ",\"state_seed\":{\"position_before_decode\":25,\"final_position_each_sequence\":29"
      << ",\"conv_elements\":" << seed_conv.size() << ",\"recurrent_elements\":" << seed_recurrent.size()
      << ",\"seed_state_sha256\":{\"conv\":" << Quote(adapter::sha256_file(seed_root + "/prefill_state0.f32le.bin"))
      << ",\"recurrent\":" << Quote(adapter::sha256_file(seed_root + "/prefill_state1.f32le.bin")) << "}}"
      << ",\"engine_load_ms_separate\":" << engine_load_ms
      << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"engine_close_ms_separate\":" << engine_close_ms
      << ",\"graph_close_ms_separate\":" << graph_close_ms
      << ",\"warmup_sequences\":" << warmups
      << ",\"diagnostic_repeats\":" << diagnostic_repeats
      << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
      << ",\"measured_decode_ms_by_step\":[";
  for (std::size_t i = 0; i < measured_step_ms.size(); ++i) report << (i ? "," : "") << measured_step_ms[i];
  report << "],\"measured_decode_total_ms\":" << measured_total
      << ",\"sequences\":" << sequence_rows.str()
      << ",\"matmul_engine_close\":" << engine_close
      << ",\"graph_engine_close\":" << graph_close
      << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
      << ",\"binary_sha256\":" << Quote(g_binary_sha) << '}';
  return report.str();
}

std::string RunGdn0PackTransactionAudit(const std::string& package_root,
                                       const std::string& input_root,
                                       const std::string& seed_root,
                                       const std::string& output_root) {
  Require(g_gdn_pack_mode == "REUSE" || g_gdn_pack_mode == "FUSED",
          "GDN pack transaction audit requires REUSE or FUSED mode");
  const std::string graph_path = package_root + "/graphs/B/L0_GDN_D1_B1.rknn";
  VerifyGraphFile(graph_path);
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  Require(!g_graph_model_data.at(graph_path).empty(), "GDN B1 Decode graph bytes are empty");
  g_persist_graph_sessions = true;

  const FileMap input_files = LoadFileManifest(input_root);
  const FileMap seed_files = LoadFileManifest(seed_root);
  const std::string prefix = "cases/H04_CHAT_FULL/L0_GDN/";
  const auto read_input = [&](const std::string& relative) {
    VerifyPackageFile(input_root, prefix + relative, input_files);
    return ReadF32(input_root + "/" + prefix + relative);
  };
  const std::vector<float> hidden = read_input("D_L0_STEP01_input.f32le.bin");
  Require(hidden.size() == kHidden, "GDN B1 D25 transaction input shape mismatch");
  for (const std::string& name : {"prefill_state0.f32le.bin", "prefill_state1.f32le.bin"})
    VerifyPackageFile(seed_root, name, seed_files);
  const std::vector<float> seed_conv = ReadF32(seed_root + "/prefill_state0.f32le.bin");
  const std::vector<float> seed_recurrent = ReadF32(seed_root + "/prefill_state1.f32le.bin");
  Require(seed_conv.size() == 6144u * 4u && seed_recurrent.size() == 16u * 128u * 128u,
          "GDN B1 transaction seed state shape mismatch");
  const std::map<std::string, std::vector<uint32_t>> expected_outputs{
      {"hidden_after_layer_00", {1, 1, 1024}},
      {"present_conv_state", {1, 6144, 4}},
      {"present_recurrent_state", {1, 16, 128, 128}}};
  const std::size_t fd_start = CountFds();
  const std::string fd_inventory_start = FdInventoryJson();
  const double graph_init_ms = InitializeGraphSession(graph_path);

  const auto seed_request = [&](state::RequestState* request) {
    auto tx = request->BeginTransaction(0, 25);
    state::LayerRequestState& layer = tx.Layer(0);
    layer.convolution_history = seed_conv;
    layer.recurrent_matrix = seed_recurrent;
    tx.Commit();
    Require(request->position() == 25, "GDN B1 transaction request seed did not advance to 25");
  };
  const auto run_d25 = [&](state::RequestState* request, const std::string& name,
                           bool throw_after_stage) {
    auto tx = request->BeginTransaction(25, 1);
    const state::LayerRequestState& old = tx.ReadLayer(0);
    TensorMap inputs{
        {"hidden_at_block_input", FloatTensor({1, 1, 1024}, hidden)},
        {"past_conv_state", FloatTensor({1, 6144, 4}, old.convolution_history)},
        {"past_recurrent_state", FloatTensor({1, 16, 128, 128}, old.recurrent_matrix)}};
    GraphResult result = RunGraph(graph_path, output_root + "/" + name, inputs, expected_outputs);
    Require(result.all_finite, "GDN B1 Decode produced nonfinite output; state must not commit");
    StageGdn(&tx, 0, result.outputs.at("present_conv_state"),
             result.outputs.at("present_recurrent_state"));
    if (throw_after_stage)
      throw std::runtime_error("BQ48_INJECTED_AFTER_GDN_STATE_STAGE_BEFORE_COMMIT");
    tx.Commit();
    return result;
  };

  state::RequestState control({0}, 64);
  seed_request(&control);
  GraphResult control_output = run_d25(&control, "control/D25", false);
  const state::StateSnapshot control_after = control.Snapshot();
  Require(control.position() == 26, "independent GDN B1 no-fault control did not commit D25");

  state::RequestState retry({0}, 64);
  seed_request(&retry);
  const state::StateSnapshot pre_fault = retry.Snapshot();
  g_last_output_lease_unwind_rc = -1;
  g_fault_point = "after_outputs_get";
  g_fault_graph_contains = "L0_GDN_D1_B1.rknn";
  bool output_lease_fault_caught = false;
  try {
    (void)run_d25(&retry, "fault_after_outputs_get/D25", false);
  } catch (const std::exception& error) {
    output_lease_fault_caught = std::string(error.what()).find("BQ4_INJECTED_AFTER_OUTPUTS_GET") != std::string::npos;
  }
  g_fault_point.clear();
  g_fault_graph_contains.clear();
  const int output_lease_unwind_rc = g_last_output_lease_unwind_rc;
  const std::size_t fd_after_lease_fault = CountFds();
  const bool lease_fault_rollback_exact = output_lease_fault_caught &&
      output_lease_unwind_rc == RKNN_SUCC && ExactSnapshot(pre_fault, retry.Snapshot());
  Require(lease_fault_rollback_exact,
          "GDN B1 post-outputs_get exception did not release outputs and preserve state");

  bool staged_state_fault_caught = false;
  try {
    (void)run_d25(&retry, "fault_after_state_stage/D25", true);
  } catch (const std::exception& error) {
    staged_state_fault_caught = std::string(error.what()).find(
        "BQ48_INJECTED_AFTER_GDN_STATE_STAGE_BEFORE_COMMIT") != std::string::npos;
  }
  const bool staged_state_rollback_exact = staged_state_fault_caught &&
      ExactSnapshot(pre_fault, retry.Snapshot()) && retry.position() == 25;
  Require(staged_state_rollback_exact, "GDN B1 staged-state exception changed committed state");

  GraphResult retry_output = run_d25(&retry, "retry_same_position/D25", false);
  const bool retry_outputs_match = ExactOutputs(control_output.outputs, retry_output.outputs);
  const bool retry_state_matches = ExactSnapshot(control_after, retry.Snapshot());
  Require(retry_outputs_match && retry_state_matches && retry.position() == 26,
          "GDN B1 same-position retry differs from independent no-fault control");

  retry.Reset();
  const bool reset_zero = ZeroSnapshot(retry.Snapshot());
  seed_request(&retry);
  GraphResult reset_replay_output = run_d25(&retry, "reset_reseed_replay/D25", false);
  const bool reset_replay_matches = reset_zero &&
      ExactOutputs(control_output.outputs, reset_replay_output.outputs) &&
      ExactSnapshot(control_after, retry.Snapshot(), false);
  Require(reset_replay_matches, "GDN B1 reset/reseed replay differs from independent control");

  control.Close();
  retry.Close();
  const std::size_t fd_before_close = CountFds();
  const std::string graph_close = CloseGraphSessions();
  const std::size_t fd_after_close = CountFds();
  const std::string fd_inventory_end = FdInventoryJson();
  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ48_GDN_B1_PACK_TRANSACTION_AUDIT_V01\",\"status\":\"COMPLETE\","
      << "\"route\":\"GDN0 B1 Graph D25; pack mode " << g_gdn_pack_mode << "\","
      << "\"module\":\"Qwen3.5-0.8B模型第0层完整门控差分网络GDN0；D25读取自身conv/S旧状态并追加新状态\","
      << "\"sample_role\":\"H04_CHAT_FULL已见固定反馈回放，仅单块事务测试；非盲样本、非自主生成\","
      << "\"graph_path\":" << Quote(graph_path)
      << ",\"graph_sha256\":" << Quote(adapter::sha256_file(graph_path))
      << ",\"binary_sha256\":" << Quote(g_binary_sha)
      << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
      << ",\"gdn_pack_mode\":" << Quote(g_gdn_pack_mode)
      << ",\"state_seed\":{\"position\":25,\"conv_sha256\":"
      << Quote(adapter::sha256_file(seed_root + "/prefill_state0.f32le.bin"))
      << ",\"recurrent_sha256\":" << Quote(adapter::sha256_file(seed_root + "/prefill_state1.f32le.bin"))
      << "},\"D25_input_sha256\":"
      << Quote(adapter::sha256_file(input_root + "/" + prefix + "D_L0_STEP01_input.f32le.bin"))
      << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"independent_nofault_control\":{\"position_before\":25,\"position_after\":26,\"finite\":true}"
      << ",\"after_outputs_get_fault\":{\"caught\":" << (output_lease_fault_caught ? "true" : "false")
      << ",\"OutputLease_rknn_outputs_release_rc\":" << output_lease_unwind_rc
      << ",\"state_rollback_bitwise_exact\":" << (lease_fault_rollback_exact ? "true" : "false")
      << ",\"fd_after_fault\":" << fd_after_lease_fault << '}'
      << ",\"after_state_stage_fault\":{\"caught\":" << (staged_state_fault_caught ? "true" : "false")
      << ",\"state_rollback_bitwise_exact\":" << (staged_state_rollback_exact ? "true" : "false") << '}'
      << ",\"same_position_retry\":{\"position\":25,\"outputs_bitwise_equal_to_independent_control\":"
      << (retry_outputs_match ? "true" : "false") << ",\"state_bitwise_equal_to_independent_control\":"
      << (retry_state_matches ? "true" : "false") << '}'
      << ",\"reset\":{\"all_state_zero_bitwise\":" << (reset_zero ? "true" : "false")
      << ",\"reseed_position\":25,\"replay_outputs_and_state_equal\":"
      << (reset_replay_matches ? "true" : "false") << '}'
      << ",\"fd_count\":{\"before\":" << fd_start << ",\"before_close\":" << fd_before_close
      << ",\"after_close\":" << fd_after_close << ",\"inventory_before\":" << fd_inventory_start
      << ",\"inventory_after\":" << fd_inventory_end << '}'
      << ",\"graph_engine_close\":" << graph_close << '}';
  return report.str();
}

std::string RunGdn0DecodeSameStateReplay(const std::string& package_root,
                                         const std::string& input_root,
                                         const std::string& seed_root,
                                         const std::string& output_root,
                                         const std::string& route,
                                         const std::string& mode,
                                         MatmulEngine* matmul_engine,
                                         double engine_load_ms) {
  (void)output_root;
  Require(route == "D0MM" || route == "D0D04" || route == "D0B1",
          "BQ47 same-state Decode replay route is not registered");
  Require(mode == "profile-lite-replay", "same-state Decode replay requires profile-lite-replay");
  const bool use_matmul = route == "D0MM";
  Require(use_matmul == (matmul_engine != nullptr), "same-state replay backend/Engine mismatch");
  const std::string graph_path = package_root + "/graphs/B/" +
      (route == "D0B1" ? "L0_GDN_D1_B1.rknn" : "L0_GDN_D1.rknn");
  double graph_init_ms = 0.0;
  if (!use_matmul) {
    VerifyGraphFile(graph_path);
    g_graph_model_data[graph_path] = ReadBytes(graph_path);
    Require(!g_graph_model_data.at(graph_path).empty(), "empty GDN0 Decode graph");
    g_persist_graph_sessions = true;
    graph_init_ms = InitializeGraphSession(graph_path);
  }
  const FileMap input_files = LoadFileManifest(input_root);
  const FileMap seed_files = LoadFileManifest(seed_root);
  const std::string prefix = "cases/H04_CHAT_FULL/L0_GDN/";
  const auto read_input = [&](const std::string& name) {
    VerifyPackageFile(input_root, prefix + name, input_files);
    return ReadF32(input_root + "/" + prefix + name);
  };
  const std::vector<float> decode_hidden = read_input("D_L0_STEP01_input.f32le.bin");
  const std::vector<float> expected_hidden = read_input("D_L0_STEP01_output.f32le.bin");
  const std::vector<float> expected_conv = read_input("D_L0_STEP01_state0.f32le.bin");
  const std::vector<float> expected_recurrent = read_input("D_L0_STEP01_state1.f32le.bin");
  VerifyPackageFile(seed_root, "prefill_state0.f32le.bin", seed_files);
  VerifyPackageFile(seed_root, "prefill_state1.f32le.bin", seed_files);
  const std::vector<float> seed_conv = ReadF32(seed_root + "/prefill_state0.f32le.bin");
  const std::vector<float> seed_recurrent = ReadF32(seed_root + "/prefill_state1.f32le.bin");
  Require(decode_hidden.size() == kHidden && seed_conv.size() == 6144u * 4u &&
          seed_recurrent.size() == 16u * 128u * 128u, "same-state replay input/seed size mismatch");
  const std::map<std::string, std::vector<uint32_t>> expected_graph_outputs{
      {"hidden_after_layer_00", {1, 1, 1024}},
      {"present_conv_state", {1, 6144, 4}},
      {"present_recurrent_state", {1, 16, 128, 128}}};
  const std::size_t warmups = 2, measured_repeats = 3;
  std::ostringstream rows; rows << '[';
  for (std::size_t sequence = 0; sequence < warmups + measured_repeats; ++sequence) {
    state::RequestState request({0}, 64);
    {
      auto seed_tx = request.BeginTransaction(0, 25);
      state::LayerRequestState& target = seed_tx.Layer(0);
      target.convolution_history = seed_conv;
      target.recurrent_matrix = seed_recurrent;
      seed_tx.Commit();
    }
    Require(request.position() == 25, "same-state replay did not begin at position 25");
    const auto step_start = Clock::now();
    double transaction_begin_ms = 0.0, graph_input_prepare_ms = 0.0;
    double graph_stage_ms = 0.0, commit_ms = 0.0;
    GraphResult graph_result;
    q4::BlockResult matmul_result;
    {
      const auto begin_start = Clock::now();
      auto tx = request.BeginTransaction(25, 1);
      transaction_begin_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin_start).count();
      if (use_matmul) {
        matmul_result = matmul_engine->Run(decode_hidden.data(), 1, 25, tx);
        Require(matmul_result.finite, "nonfinite MatMul same-state Decode output");
      } else {
        const auto input_start = Clock::now();
        const state::LayerRequestState& current = tx.ReadLayer(0);
        TensorMap graph_inputs{
            {"hidden_at_block_input", FloatTensor({1, 1, 1024}, decode_hidden)},
            {"past_conv_state", FloatTensor({1, 6144, 4}, current.convolution_history)},
            {"past_recurrent_state", FloatTensor({1, 16, 128, 128}, current.recurrent_matrix)}};
        graph_input_prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - input_start).count();
        graph_result = RunGraph(graph_path, "", graph_inputs, expected_graph_outputs);
        Require(graph_result.all_finite, "nonfinite GDN0 Graph same-state Decode output");
        const auto stage_start = Clock::now();
        StageGdn(&tx, 0, graph_result.outputs.at("present_conv_state"),
                 graph_result.outputs.at("present_recurrent_state"));
        graph_stage_ms = std::chrono::duration<double, std::milli>(Clock::now() - stage_start).count();
      }
      const auto commit_start = Clock::now();
      tx.Commit();
      commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - commit_start).count();
    }
    const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - step_start).count();
    Require(request.position() == 26, "same-state replay did not commit 25→26");
    const state::StateSnapshot snapshot = request.Snapshot();
    const state::LayerRequestState& current = snapshot.layers.front();
    const std::vector<float>& actual_hidden = use_matmul ? matmul_result.output : graph_result.outputs.at("hidden_after_layer_00").f32;
    if (sequence >= warmups) {
      if (sequence > warmups) rows << ',';
      rows << std::setprecision(12) << "{\"sequence\":" << sequence << ",\"phase\":\"fixed_state_diagnostic_repeat\""
           << ",\"state_source\":\"same MatMul Prefill P25 state restored before each call\",\"position\":25"
           << ",\"committed_position\":26,\"total_ms\":" << step_ms
           << ",\"transaction_begin_ms\":" << transaction_begin_ms
           << ",\"graph_input_prepare_ms\":" << graph_input_prepare_ms
           << ",\"graph_stage_ms\":" << graph_stage_ms << ",\"commit_ms\":" << commit_ms
           << ",\"hidden_vs_official\":" << DifferenceJson(expected_hidden, actual_hidden)
           << ",\"conv_vs_official\":" << DifferenceJson(expected_conv, current.convolution_history, expected_conv.size())
           << ",\"recurrent_vs_official\":" << DifferenceJson(expected_recurrent, current.recurrent_matrix, expected_recurrent.size());
      if (use_matmul) {
        rows << ",\"cpu_component_timing\":" << matmul_engine->last_component_timing
             << ",\"linear_observations\":" << matmul_engine->last_observations
             << ",\"matmul_shape_switches\":" << matmul_engine->last_shape_switches;
      } else {
        rows << ",\"graph_component_timing\":" << GraphTimingJson(graph_result)
             << ",\"queried_input_consumption\":[";
        for (std::size_t i = 0; i < graph_result.input_profile_rows.size(); ++i)
          rows << (i ? "," : "") << graph_result.input_profile_rows[i];
        rows << ']';
      }
      rows << '}';
    }
    request.Close();
  }
  rows << ']';
  std::string engine_close = "[]", graph_close = "[]";
  double engine_close_ms = 0.0, graph_close_ms = 0.0;
  if (use_matmul) {
    const auto start = Clock::now(); engine_close = matmul_engine->Close();
    engine_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  } else {
    const auto start = Clock::now(); graph_close = CloseGraphSessions();
    graph_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ47_GDN0_DECODE_SAME_STATE_REPLAY_V01\",\"status\":\"COMPLETE\","
      << "\"route\":" << Quote(route) << ",\"mode\":" << Quote(mode)
      << ",\"backend\":" << Quote(use_matmul ? "C++ CPU GDN state/mixer plus RKNN NPU MatMul" :
          (route == "D0B1" ? "RKNN Graph D04-B1 Decode" : "RKNN Graph D04 Decode"))
      << ",\"sample_role\":\"known H04_CHAT_FULL fixed feedback replay; not autonomous\","
      << "\"state_position\":25,\"position_after_each_call\":26,\"warmup_calls\":" << warmups
      << ",\"measured_calls\":" << measured_repeats
      << ",\"seed_state_sha256\":{\"conv\":" << Quote(adapter::sha256_file(seed_root + "/prefill_state0.f32le.bin"))
      << ",\"recurrent\":" << Quote(adapter::sha256_file(seed_root + "/prefill_state1.f32le.bin")) << '}'
      << ",\"decode_input_sha256\":" << Quote(adapter::sha256_file(input_root + "/" + prefix + "D_L0_STEP01_input.f32le.bin"))
      << ",\"engine_load_ms_separate\":" << engine_load_ms << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"sequences\":" << rows.str() << ",\"engine_close_ms_separate\":" << engine_close_ms
      << ",\"graph_close_ms_separate\":" << graph_close_ms
      << ",\"matmul_engine_close\":" << engine_close << ",\"graph_engine_close\":" << graph_close << '}';
  return report.str();
}

std::string RunGdn0PrefillOnlyRepeated(const std::string& package_root,
                                      const std::string& input_root,
                                      const std::string& output_root,
                                      const std::string& route,
                                      const std::string& mode,
                                      MatmulEngine* engine,
                                      double engine_load_ms) {
  Require(route == "P0MM" || route == "P0MM-CONTROL" || route == "P0D04" ||
          route == "P0B1" || route == "P0C1SCAN" || route == "P0C1ROWCAT",
          "BQ411 GDN0 Prefill-only route is not allowlisted");
  Require(mode == "qualify" || mode == "timing" || mode == "profile-lite" || mode == "profile-detail",
          "BQ411 GDN0 Prefill-only mode must be qualify, timing, profile-lite or profile-detail");
  const FileMap input_files = LoadFileManifest(input_root);
  const std::string hidden_rel = "cases/H04_CHAT_FULL/L0_GDN/P_L0_STEP00_input.f32le.bin";
  VerifyPackageFile(input_root, hidden_rel, input_files);
  const std::vector<float> hidden = ReadF32(input_root + "/" + hidden_rel);
  Require(hidden.size() == 25 * kHidden, "GDN0 Prefill hidden must contain 25x1024 floats");
  const bool use_matmul = route == "P0MM" || route == "P0MM-CONTROL";
  const bool isolate_m_switch = route == "P0MM-CONTROL";
  Require(use_matmul == (engine != nullptr), "GDN0 Prefill backend/Engine mismatch");

  std::string graph_path;
  double graph_init_ms = 0.0;
  if (!use_matmul) {
    const std::string graph_name = route == "P0C1ROWCAT" ? "L0_GDN_P25_C1_ROW_CAT_FULL.rknn" :
        route == "P0C1SCAN" ? "C1_L0_GDN_P25.rknn" :
        route == "P0B1" ? "D04_B1_L0_GDN_P25.rknn" : "D04_L0_GDN_P25.rknn";
    graph_path = package_root + "/graphs/B/" + graph_name;
    VerifyGraphFile(graph_path);
    g_graph_model_data[graph_path] = ReadBytes(graph_path);
    g_persist_graph_sessions = true;
    graph_init_ms = InitializeGraphSession(graph_path);
  }

  const std::size_t warmups = (mode == "timing" || mode == "profile-lite" || mode == "profile-detail") ? 2 : 0;
  const std::size_t repetitions = (mode == "profile-lite" || mode == "profile-detail") ? 3 : 1;
  const std::size_t sequences = warmups + repetitions;
  std::vector<double> elapsed_ms;
  elapsed_ms.reserve(sequences);
  std::ostringstream rows;
  rows << '[';
  for (std::size_t sequence = 0; sequence < sequences; ++sequence) {
    if (sequence) rows << ',';
    state::RequestState request({0}, 64);
    const auto phase_start = Clock::now();
    request.Reset();
    auto tx = request.BeginTransaction(0, 25);
    std::string linear_rows = "[]", cpu_components = "null", shape_switches = "[]";
    double graph_call_ms = 0.0;
    GraphResult graph_result;
    std::vector<float> hidden_output;
    if (use_matmul) {
      q4::BlockResult result = engine->Run(hidden.data(), 25, 0, tx);
      Require(result.finite, "GDN0 MatMul Prefill produced nonfinite output");
      hidden_output = result.output;
      linear_rows = engine->last_observations.empty() ? "[]" : engine->last_observations;
      cpu_components = g_collect_profile ? engine->last_component_timing : std::string("null");
      shape_switches = engine->last_shape_switches.empty() ? "[]" : engine->last_shape_switches;
    } else {
      TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, hidden)},
                       {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                       {"position_ids", PositionIds(0, 25)}};
      const auto graph_start = Clock::now();
      const std::string graph_audit_dir = output_root + "/sequence_" + std::to_string(sequence) + "/graph";
      graph_result = RunGraph(graph_path, graph_audit_dir, inputs, BlockOutputShapes(0, 25));
      graph_call_ms = std::chrono::duration<double, std::milli>(Clock::now() - graph_start).count();
      Require(graph_result.all_finite, "GDN0 Graph Prefill produced nonfinite output");
      hidden_output = graph_result.outputs.at("hidden_after_layer_00").f32;
      StageGdn(&tx, 0, graph_result.outputs.at("present_conv_state"),
               graph_result.outputs.at("present_recurrent_state"));
    }
    tx.Commit();
    const double phase_ms = std::chrono::duration<double, std::milli>(Clock::now() - phase_start).count();
    elapsed_ms.push_back(phase_ms);
    Require(request.position() == 25, "GDN0 Prefill did not commit 0→25");
    Require(hidden_output.size() == 25 * kHidden &&
            std::all_of(hidden_output.begin(), hidden_output.end(), [](float x) { return std::isfinite(x); }),
            "GDN0 P-only hidden output is missing or nonfinite");
    const state::StateSnapshot committed = request.Snapshot();
    Require(committed.layers.size() == 1 && committed.layers.front().valid_tokens == 25,
            "GDN0 P-only state did not commit 25 valid tokens");
    if (mode == "qualify") {
      const std::string qualify_root = output_root + "/qualification";
      MakeDir(qualify_root);
      WriteBytes(qualify_root + "/hidden_after_layer_00.f32le.bin", hidden_output.data(), hidden_output.size() * sizeof(float));
      SaveState(qualify_root, committed, 25);
    }
    double control_switch_ms = 0.0;
    std::string control_switches = "[]";
    if (isolate_m_switch) control_switches = engine->SwitchAllM(1, &control_switch_ms);
    const bool measured = sequence >= warmups;
    rows << std::setprecision(12) << "{\"sequence\":" << sequence << ",\"phase\":"
         << Quote(mode == "qualify" ? "qualification" :
             measured ? (mode == "timing" ? "formal_measured" : "fixed_diagnostic_repeat") : "warmup")
         << ",\"prefill_ms\":" << phase_ms << ",\"committed_position\":" << request.position()
         << ",\"all_finite\":true,\"valid_tokens\":" << committed.layers.front().valid_tokens
         << ",\"hidden_elements\":" << hidden_output.size()
         << ",\"file_io_during_phase_timing\":false,\"linear_observations\":" << linear_rows
         << ",\"cpu_component_timing\":" << cpu_components
         << ",\"matmul_shape_switches\":" << shape_switches
         << ",\"graph_component_timing\":" << (use_matmul ? "null" : GraphTimingJson(graph_result))
         << ",\"graph_call_wall_ms\":" << graph_call_ms
         << ",\"control_shape_switch_to_m1_ms\":" << control_switch_ms
         << ",\"control_shape_switches\":" << control_switches << '}';
    request.Close();
  }
  rows << ']';
  std::string engine_close = "[]";
  double engine_close_ms = 0.0;
  if (use_matmul) {
    const auto close_start = Clock::now();
    engine_close = engine->Close();
    engine_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - close_start).count();
  }
  std::string graph_close = "[]";
  double graph_close_ms = 0.0;
  if (!use_matmul) {
    const auto close_start = Clock::now();
    graph_close = CloseGraphSessions();
    graph_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - close_start).count();
  }
  std::ostringstream report;
  report << std::setprecision(12)
      << "{\"schema\":\"BQ411_GDN0_PREFILL_EVENT_V01\",\"status\":\"COMPLETE\","
      << "\"route\":" << Quote(route) << ",\"mode\":" << Quote(mode)
      << ",\"module\":\"Qwen3.5-0.8B模型第0层门控差分网络GDN0；空状态Prefill25建立conv/S\","
      << "\"sample_role\":\"known H04_CHAT_FULL fixed-input replay; not autonomous generation\","
      << "\"backend\":" << Quote(use_matmul ? "C++ CPU GDN state/mixer plus RKNN NPU MatMul large linears" :
           route == "P0C1ROWCAT" ? "RKNN Graph C1_ROW_CAT full Prefill" :
           route == "P0C1SCAN" ? "RKNN Graph C1-SCAN full Prefill" :
           route == "P0B1" ? "RKNN Graph D04-B1 full Prefill" : "RKNN Graph D04 original full Prefill") << ','
      << "\"status_scope\":" << Quote(mode == "qualify" ? "single P25 engineering/state qualification" :
           mode == "timing" ? "P-only timing; no Decode" : "P-only diagnostic profile; no Decode") << ','
      << "\"input_sha256\":" << Quote(adapter::sha256_file(input_root + "/" + hidden_rel)) << ','
      << "\"warmup_sequences\":" << warmups << ",\"measured_sequences\":" << repetitions
      << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
      << ",\"engine_load_ms_separate\":" << engine_load_ms << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"sequence_reports\":" << rows.str() << ",\"engine_close_ms_separate\":" << engine_close_ms
      << ",\"graph_close_ms_separate\":" << graph_close_ms
      << ",\"matmul_engine_close\":" << engine_close << ",\"graph_engine_close\":" << graph_close << '}';
  return report.str();
}

std::string RunFaGraphPrefillToMatmulDecodeRepeated(const std::string& package_root,
                                                    const std::string& input_root,
                                                    const std::string& output_root,
                                                    const std::string& mode,
                                                    MatmulEngine* engine,
                                                    double engine_load_ms) {
  Require(engine != nullptr, "FA Graph-P/MatMul-D route is missing its RKNN MatMul Engine");
  Require(mode == "normal" || mode == "profile-lite" || mode == "timing",
          "FA Graph-P/MatMul-D mode must be normal, profile-lite or timing");
  const FileMap files = LoadFileManifest(input_root);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L3_FA";
  const std::string prefix = "cases/H04_CHAT_FULL/L3_FA/";
  const auto read_case = [&](const std::string& stem, bool read_reference) {
    const std::string input_rel = prefix + stem + "_input.f32le.bin";
    VerifyPackageFile(input_root, input_rel, files);
    std::vector<float> input = ReadF32(input_root + "/" + input_rel);
    if (read_reference) {
      for (const std::string& suffix : {"_output.f32le.bin", "_state0.f32le.bin", "_state1.f32le.bin"}) {
        const std::string relative = prefix + stem + suffix;
        VerifyPackageFile(input_root, relative, files);
      }
    }
    return input;
  };
  const bool compare_reference = mode == "normal";
  const std::vector<float> prefill_hidden = read_case("P_L3_STEP00", compare_reference);
  Require(prefill_hidden.size() == 25 * kHidden, "FA Graph-P input must be 25x1024");
  std::vector<std::vector<float>> decode_hidden, expected_decode_hidden, expected_decode_key, expected_decode_value;
  decode_hidden.reserve(4);
  for (std::size_t step = 1; step <= 4; ++step) {
    const std::string stem = "D_L3_STEP0" + std::to_string(step);
    decode_hidden.push_back(read_case(stem, compare_reference));
    Require(decode_hidden.back().size() == kHidden, "FA MatMul-D input must be 1x1024");
    if (compare_reference) {
      expected_decode_hidden.push_back(ReadF32(case_root + "/" + stem + "_output.f32le.bin"));
      expected_decode_key.push_back(ReadF32(case_root + "/" + stem + "_state0.f32le.bin"));
      expected_decode_value.push_back(ReadF32(case_root + "/" + stem + "_state1.f32le.bin"));
    }
  }
  std::vector<float> expected_prefill_hidden, expected_prefill_key, expected_prefill_value;
  if (compare_reference) {
    expected_prefill_hidden = ReadF32(case_root + "/P_L3_STEP00_output.f32le.bin");
    expected_prefill_key = ReadF32(case_root + "/P_L3_STEP00_state0.f32le.bin");
    expected_prefill_value = ReadF32(case_root + "/P_L3_STEP00_state1.f32le.bin");
  }
  const std::string graph_path = package_root + "/graphs/B/L3_FA_P25.rknn";
  VerifyGraphFile(graph_path);
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  Require(!g_graph_model_data.at(graph_path).empty(), "FA Graph-P bytes are empty");
  g_persist_graph_sessions = true;
  const double graph_init_ms = InitializeGraphSession(graph_path);
  const std::size_t warmups = mode == "normal" ? 0 : 2;
  const std::size_t measured_repeats = mode == "profile-lite" ? 3 : 1;
  const std::size_t sequences = warmups + measured_repeats;
  std::ostringstream rows; rows << '[';
  for (std::size_t sequence = 0; sequence < sequences; ++sequence) {
    if (sequence) rows << ',';
    const bool measured = sequence >= warmups;
    if (g_capture_artifacts && measured) MakeDir(output_root + "/sequence_" + std::to_string(sequence));
    state::RequestState request({3}, 64);
    const auto request_start = Clock::now();
    const auto prefill_start = Clock::now();
    GraphResult prefill;
    {
      auto tx = request.BeginTransaction(0, 25);
      TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, prefill_hidden)},
                       {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                       {"position_ids", PositionIds(0, 25)}};
      prefill = RunGraph(graph_path, "", inputs, BlockOutputShapes(3, 25));
      Require(prefill.all_finite, "FA Graph-P returned nonfinite output; no state committed");
      StageFaPrefill(&tx, prefill.outputs.at("present_key_cache"),
                     prefill.outputs.at("present_value_cache"), 25);
      tx.Commit();
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
    std::ostringstream p_quality;
    if (compare_reference) {
      const state::StateSnapshot prefill_snapshot = request.Snapshot();
      const state::LayerRequestState& prefill_state = prefill_snapshot.layers.front();
      p_quality << "{\"hidden\":" << DifferenceJson(expected_prefill_hidden,
              prefill.outputs.at("hidden_after_layer_03").f32)
          << ",\"key\":" << DifferenceJson(expected_prefill_key, prefill_state.keys, expected_prefill_key.size())
          << ",\"value\":" << DifferenceJson(expected_prefill_value, prefill_state.values, expected_prefill_value.size()) << '}';
    }
    std::vector<double> decode_ms;
    std::vector<std::string> decode_quality;
    const auto p_to_d_mark = Clock::now();
    double bridge_ms = 0.0;
    // All fixed H04 inputs are already resident. The runner's explicit P→D
    // bridge is the measured interval from committed P state to D25 begin.
    for (std::size_t step = 0; step < 4; ++step) {
      const std::size_t position = 25 + step;
      const auto decode_start = Clock::now();
      if (step == 0)
        bridge_ms = std::chrono::duration<double, std::milli>(decode_start - p_to_d_mark).count();
      q4::BlockResult decoded;
      {
        auto tx = request.BeginTransaction(position, 1);
        decoded = engine->Run(decode_hidden[step].data(), 1, position, tx);
        Require(decoded.finite, "FA MatMul-D returned nonfinite output; transaction rolled back");
        tx.Commit();
      }
      decode_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count());
      if (compare_reference) {
        const state::StateSnapshot snapshot = request.Snapshot();
        const state::LayerRequestState& current = snapshot.layers.front();
        std::ostringstream quality;
        quality << "{\"position\":" << position << ",\"hidden\":"
                << DifferenceJson(expected_decode_hidden[step], decoded.output)
                << ",\"key\":" << DifferenceJson(expected_decode_key[step], current.keys,
                                                     expected_decode_key[step].size())
                << ",\"value\":" << DifferenceJson(expected_decode_value[step], current.values,
                                                       expected_decode_value[step].size()) << '}';
        decode_quality.push_back(quality.str());
      }
      if (g_capture_artifacts && measured) {
        const std::string stem = output_root + "/sequence_" + std::to_string(sequence);
        WriteBytes(stem + "/D" + std::to_string(position) + "_hidden.f32le.bin",
                   decoded.output.data(), decoded.output.size() * sizeof(float));
      }
    }
    Require(request.position() == 29, "FA Graph-P/MatMul-D failed to advance state 25→29");
    const double request_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - request_start).count();
    if (g_capture_artifacts && measured) {
      const std::string stem = output_root + "/sequence_" + std::to_string(sequence);
      WriteBytes(stem + "/P_hidden.f32le.bin",
                 prefill.outputs.at("hidden_after_layer_03").f32.data(),
                 prefill.outputs.at("hidden_after_layer_03").f32.size() * sizeof(float));
      SaveState(stem, request.Snapshot(), 29);
    }
    rows << std::setprecision(12) << "{\"sequence\":" << sequence << ",\"phase\":"
         << Quote(sequence < warmups ? "warmup" : (mode == "timing" ? "formal_measured" :
             mode == "profile-lite" ? "fixed_diagnostic_repeat" : "normal_single_request"))
         << ",\"P_ms\":" << prefill_ms << ",\"P_to_D_bridge_ms\":" << bridge_ms << ",\"D_ms_by_step\":[";
    for (std::size_t i = 0; i < decode_ms.size(); ++i) rows << (i ? "," : "") << decode_ms[i];
    double decode_total_ms = 0.0;
    for (double value : decode_ms) decode_total_ms += value;
    rows << "],\"D4_total_ms\":" << decode_total_ms
         << ",\"parent_P_to_D4_ms\":" << request_total_ms
         << ",\"other_ms\":" << std::max(0.0, request_total_ms - prefill_ms - decode_total_ms)
         << ",\"committed_position\":" << request.position()
         << ",\"state_source\":\"this Graph Prefill and this MatMul Decode path\""
         << ",\"prefill_quality\":" << (compare_reference ? p_quality.str() : "null")
         << ",\"decode_quality\":[";
    for (std::size_t i = 0; i < decode_quality.size(); ++i) rows << (i ? "," : "") << decode_quality[i];
    rows << "]}";
    request.Close();
  }
  rows << ']';
  const auto engine_close_start = Clock::now();
  const std::string engine_close = engine->Close();
  const double engine_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - engine_close_start).count();
  const auto graph_close_start = Clock::now();
  const std::string graph_close = CloseGraphSessions();
  const double graph_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - graph_close_start).count();
  std::ostringstream report;
  report << "{\"schema\":\"BQ47_FA_GRAPH_P_MATMUL_D_TIMING_V01\",\"status\":\"COMPLETE\","
         << "\"module\":\"Qwen3.5-0.8B模型第3层全注意力FA3：RKNN Graph Prefill建立K/V，C++ CPU状态管理及RKNN NPU MatMul执行连续Decode\","
         << "\"route\":\"FA3 Graph P25→C++/RKNN MatMul D25-D28\",\"mode\":" << Quote(mode)
         << ",\"sample_role\":" << Quote(g_sample_role) << ','
         << "\"input_sha256\":{\"prefill\":" << Quote(adapter::sha256_file(case_root + "/P_L3_STEP00_input.f32le.bin"))
         << ",\"graph\":" << Quote(adapter::sha256_file(graph_path)) << "},\"graph_init_ms_separate\":" << graph_init_ms
         << ",\"matmul_engine_load_ms_separate\":" << engine_load_ms
         << ",\"warmup_sequences\":" << warmups << ",\"measured_sequences\":" << measured_repeats
         << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
         << ",\"sequences\":" << rows.str() << ",\"engine_close\":" << engine_close
         << ",\"engine_close_ms_separate\":" << engine_close_ms
         << ",\"graph_close\":" << graph_close << ",\"graph_close_ms_separate\":" << graph_close_ms << '}';
  return report.str();
}

std::string RunFaGraphPrefillToMatmulDecodeAudit(const std::string& package_root,
                                                const std::string& input_root,
                                                const std::string& output_root,
                                                MatmulEngine* engine) {
  Require(engine != nullptr, "FA mixed transaction audit missing MatMul Engine");
  const FileMap files = LoadFileManifest(input_root);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L3_FA";
  const auto read = [&](const std::string& name) {
    const std::string relative = "cases/H04_CHAT_FULL/L3_FA/" + name;
    VerifyPackageFile(input_root, relative, files);
    return ReadF32(input_root + "/" + relative);
  };
  const std::vector<float> p_input = read("P_L3_STEP00_input.f32le.bin");
  const std::vector<float> d_input = read("D_L3_STEP01_input.f32le.bin");
  const std::string graph_path = package_root + "/graphs/B/L3_FA_P25.rknn";
  VerifyGraphFile(graph_path);
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  g_persist_graph_sessions = true;
  const auto do_prefill = [&](state::RequestState* request, const std::string& path) {
    auto tx = request->BeginTransaction(0, 25);
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)},
                     {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                     {"position_ids", PositionIds(0, 25)}};
    GraphResult p = RunGraph(graph_path, path, inputs, BlockOutputShapes(3, 25));
    Require(p.all_finite, "FA Graph-P transaction audit produced nonfinite output");
    StageFaPrefill(&tx, p.outputs.at("present_key_cache"), p.outputs.at("present_value_cache"), 25);
    tx.Commit();
    return p;
  };
  const std::size_t fd_start = CountFds();
  g_fault_point = "after_init"; g_fault_graph_contains = "L3_FA_P25.rknn";
  bool partial_init_caught = false;
  try {
    state::RequestState unused({3}, 64);
    (void)RunGraph(graph_path, output_root + "/partial_init", TensorMap{
        {"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)},
        {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
        {"position_ids", PositionIds(0, 25)}}, BlockOutputShapes(3, 25));
  } catch (const std::exception& error) {
    partial_init_caught = std::string(error.what()).find("BQ4_INJECTED_AFTER_INIT") != std::string::npos;
  }
  g_fault_point.clear(); g_fault_graph_contains.clear();
  Require(partial_init_caught, "FA Graph real partial-init fault was not caught");
  const std::size_t fd_after_partial_init = CountFds();

  state::RequestState control({3}, 64);
  GraphResult control_p = do_prefill(&control, output_root + "/control/P25");
  const state::StateSnapshot control_p_state = control.Snapshot();
  q4::BlockResult control_d;
  {
    auto tx = control.BeginTransaction(25, 1);
    control_d = engine->Run(d_input.data(), 1, 25, tx);
    Require(control_d.finite, "FA mixed independent control returned nonfinite output");
    tx.Commit();
  }
  const state::StateSnapshot control_after_d = control.Snapshot();

  state::RequestState retry({3}, 64);
  GraphResult retry_p = do_prefill(&retry, output_root + "/retry/P25");
  const bool p_replay_exact = ExactOutputs(control_p.outputs, retry_p.outputs) &&
      ExactSnapshot(control_p_state, retry.Snapshot(), false);
  const state::StateSnapshot before_fault = retry.Snapshot();
  bool outputs_get_fault_caught = false;
  g_fault_point = "after_outputs_get"; g_fault_graph_contains = "L3_FA_P25.rknn";
  try {
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)},
                     {"attention_mask", FloatTensor({1, 1, 25, 25}, CausalMask(25))},
                     {"position_ids", PositionIds(0, 25)}};
    (void)RunGraph(graph_path, output_root + "/output_lease_fault", inputs, BlockOutputShapes(3, 25));
  } catch (const std::exception& error) {
    outputs_get_fault_caught = std::string(error.what()).find("BQ4_INJECTED_AFTER_OUTPUTS_GET") != std::string::npos;
  }
  g_fault_point.clear(); g_fault_graph_contains.clear();
  const bool output_fault_rollback_exact = outputs_get_fault_caught &&
      ExactSnapshot(before_fault, retry.Snapshot());
  Require(p_replay_exact && output_fault_rollback_exact,
          "FA graph output-lease fault changed committed state or P replay was not exact");

  bool matmul_fault_caught = false;
  try {
    auto tx = retry.BeginTransaction(25, 1);
    (void)engine->Run(d_input.data(), 1, 25, tx, true);
    tx.Commit();
  } catch (const std::exception& error) {
    matmul_fault_caught = std::string(error.what()).find("INJECTED_AFTER_MIXER_STATE_STAGE") != std::string::npos;
  }
  const bool state_rollback_exact = matmul_fault_caught && ExactSnapshot(before_fault, retry.Snapshot());
  Require(state_rollback_exact, "FA MatMul state did not rollback after staged-state exception");
  q4::BlockResult retry_d;
  {
    auto tx = retry.BeginTransaction(25, 1);
    retry_d = engine->Run(d_input.data(), 1, 25, tx);
    Require(retry_d.finite, "FA MatMul same-position retry returned nonfinite output");
    tx.Commit();
  }
  const state::StateSnapshot after_retry = retry.Snapshot();
  const bool retry_matches_control = ExactVector(control_d.output, retry_d.output) &&
      ExactSnapshot(control_after_d, after_retry);
  Require(retry_matches_control && retry.position() == 26,
          "FA MatMul same-position retry differs from independent Graph-P control");
  retry.Reset();
  const bool reset_zero = ZeroSnapshot(retry.Snapshot());
  Require(reset_zero, "FA mixed reset did not clear all state");
  GraphResult reset_p = do_prefill(&retry, output_root + "/retry/P25_after_reset");
  const bool reset_replay_exact = ExactOutputs(control_p.outputs, reset_p.outputs) &&
      ExactSnapshot(control_p_state, retry.Snapshot(), false);
  Require(reset_replay_exact, "FA Graph Prefill output/state changed after reset replay");

  const std::string graph_close = CloseGraphSessions();
  const std::string engine_close = engine->Close();
  const std::size_t fd_end = CountFds();
  std::ostringstream report;
  report << "{\"schema\":\"BQ47_FA_GRAPH_P_MATMUL_D_TRANSACTION_AUDIT_V01\","
         << "\"status\":\"COMPLETE\",\"route\":\"Graph P25→MatMul D25\","
         << "\"fixed_sample\":\"H04_CHAT_FULL known replay\",\"partial_graph_init_fault_caught\":"
         << (partial_init_caught ? "true" : "false") << ",\"output_lease_fault_caught\":"
         << (outputs_get_fault_caught ? "true" : "false") << ",\"output_fault_state_rollback_exact\":"
         << (output_fault_rollback_exact ? "true" : "false") << ",\"matmul_staged_state_fault_caught\":"
         << (matmul_fault_caught ? "true" : "false") << ",\"matmul_fault_rollback_exact\":"
         << (state_rollback_exact ? "true" : "false") << ",\"same_position_retry_matches_independent_control\":"
         << (retry_matches_control ? "true" : "false") << ",\"reset_zero_state_exact\":"
         << (reset_zero ? "true" : "false") << ",\"reset_graph_prefill_replay_exact\":"
         << (reset_replay_exact ? "true" : "false") << ",\"fd_count\":{\"before\":" << fd_start
         << ",\"after_partial_init\":" << fd_after_partial_init << ",\"after_close\":" << fd_end
         << "},\"graph_close\":" << graph_close << ",\"engine_close\":" << engine_close << '}';
  control.Close(); retry.Close();
  return report.str();
}

std::string RunGdnScanPrefillToMatmulDecode(const std::string& package_root,
                                           const std::string& input_root,
                                           const std::string& output_root,
                                           const std::string& mode,
                                           MatmulEngine* engine,
                                           double engine_load_ms) {
  Require(engine != nullptr && engine->layer == 0, "GDN C1 Graph-P/MatMul-D needs the GDN0 MatMul engine");
  Require(mode == "normal" || mode == "profile-lite" || mode == "timing",
          "GDN C1 Graph-P/MatMul-D mode must be normal, profile-lite or timing");
  const FileMap files = LoadFileManifest(input_root);
  const std::string case_root = input_root + "/cases/H04_CHAT_FULL/L0_GDN";
  const std::string prefix = "cases/H04_CHAT_FULL/L0_GDN/";
  const auto read = [&](const std::string& stem, const std::string& suffix, bool checked) {
    const std::string relative = prefix + stem + suffix;
    if (checked) VerifyPackageFile(input_root, relative, files);
    return ReadF32(input_root + "/" + relative);
  };
  const std::vector<float> p_input = read("P_L0_STEP00", "_input.f32le.bin", true);
  Require(p_input.size() == 25 * kHidden, "GDN C1 P25 input shape mismatch");
  std::vector<std::vector<float>> d_inputs(4), expected_hidden(4), expected_conv(4), expected_rec(4);
  for (std::size_t i = 0; i < 4; ++i) {
    const std::string stem = "D_L0_STEP0" + std::to_string(i + 1);
    d_inputs[i] = read(stem, "_input.f32le.bin", true);
    expected_hidden[i] = read(stem, "_output.f32le.bin", true);
    expected_conv[i] = read(stem, "_state0.f32le.bin", true);
    expected_rec[i] = read(stem, "_state1.f32le.bin", true);
    Require(d_inputs[i].size() == kHidden, "GDN C1 D input shape mismatch");
  }
  const std::vector<float> expected_p_hidden = read("P_L0_STEP00", "_output.f32le.bin", true);
  const std::vector<float> expected_p_conv = read("P_L0_STEP00", "_state0.f32le.bin", true);
  const std::vector<float> expected_p_rec = read("P_L0_STEP00", "_state1.f32le.bin", true);
  const std::string graph_path = package_root + "/graphs/B/L0_GDN_P25_C1_SCAN_FULL.rknn";
  VerifyGraphFile(graph_path);
  g_graph_model_data[graph_path] = ReadBytes(graph_path);
  Require(!g_graph_model_data.at(graph_path).empty(), "GDN C1 Graph-P bytes are empty");
  g_persist_graph_sessions = true;
  const double graph_init_ms = InitializeGraphSession(graph_path);
  const std::size_t warmups = mode == "normal" ? 0 : 2;
  const std::size_t measured = mode == "profile-lite" ? 3 : 1;
  std::ostringstream rows; rows << '[';
  for (std::size_t sequence = 0; sequence < warmups + measured; ++sequence) {
    if (sequence) rows << ',';
    const bool warm = sequence < warmups;
    state::RequestState request({0}, 64);
    const auto request_start = Clock::now();
    const auto p_start = Clock::now();
    GraphResult p;
    {
      auto tx = request.BeginTransaction(0, 25);
      TensorMap p_inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)}};
      p = RunGraph(graph_path, "", p_inputs, BlockOutputShapes(0, 25));
      Require(p.all_finite, "GDN C1 Graph-P nonfinite; state was not committed");
      StageGdn(&tx, 0, p.outputs.at("present_conv_state"), p.outputs.at("present_recurrent_state"));
      tx.Commit();
    }
    const double p_ms = std::chrono::duration<double, std::milli>(Clock::now() - p_start).count();
    const bool collect_quality = mode != "timing";
    std::string p_quality = "null";
    if (collect_quality) {
      const state::StateSnapshot p_snapshot = request.Snapshot();
      const state::LayerRequestState& p_state = p_snapshot.layers.front();
      p_quality = "{\"hidden\":" + DifferenceJson(expected_p_hidden,
          p.outputs.at("hidden_after_layer_00").f32) + ",\"conv\":" +
          DifferenceJson(expected_p_conv, p_state.convolution_history) + ",\"recurrent\":" +
          DifferenceJson(expected_p_rec, p_state.recurrent_matrix) + "}";
    }
    std::vector<double> d_ms;
    std::vector<std::string> d_quality;
    if (g_capture_artifacts && !warm) MakeDir(output_root + "/sequence_" + std::to_string(sequence));
    const auto bridge_mark = Clock::now();
    double bridge_ms = 0.0;
    for (std::size_t step = 0; step < 4; ++step) {
      const std::size_t pos = 25 + step;
      const auto d_start = Clock::now();
      if (step == 0) bridge_ms = std::chrono::duration<double, std::milli>(d_start - bridge_mark).count();
      q4::BlockResult d;
      {
        auto tx = request.BeginTransaction(pos, 1);
        d = engine->Run(d_inputs[step].data(), 1, pos, tx);
        Require(d.finite, "GDN C1 MatMul D nonfinite; state transaction rolled back");
        tx.Commit();
      }
      d_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - d_start).count());
      if (collect_quality) {
        const auto snap = request.Snapshot();
        const state::LayerRequestState& state = snap.layers.front();
        d_quality.push_back("{\"position\":" + std::to_string(pos) + ",\"hidden\":" +
            DifferenceJson(expected_hidden[step], d.output) + ",\"conv\":" +
            DifferenceJson(expected_conv[step], state.convolution_history) + ",\"recurrent\":" +
            DifferenceJson(expected_rec[step], state.recurrent_matrix) + "}");
      }
      if (g_capture_artifacts && !warm) {
        const std::string dir = output_root + "/sequence_" + std::to_string(sequence);
        WriteBytes(dir + "/D" + std::to_string(pos) + "_hidden.f32le.bin",
                   d.output.data(), d.output.size() * sizeof(float));
      }
    }
    Require(request.position() == 29, "GDN C1 Graph-P/MatMul-D did not advance 25→29");
    if (g_capture_artifacts && !warm) {
      const std::string dir = output_root + "/sequence_" + std::to_string(sequence);
      MakeDir(dir);
      WriteBytes(dir + "/P_hidden.f32le.bin", p.outputs.at("hidden_after_layer_00").f32.data(),
                 p.outputs.at("hidden_after_layer_00").f32.size() * sizeof(float));
      SaveState(dir, request.Snapshot(), 29);
    }
    double d_total = 0.0; for (double x : d_ms) d_total += x;
    const double total = std::chrono::duration<double, std::milli>(Clock::now() - request_start).count();
    rows << std::setprecision(12) << "{\"sequence\":" << sequence << ",\"phase\":"
         << Quote(warm ? "warmup" : mode == "timing" ? "formal_measured" :
                  mode == "profile-lite" ? "fixed_diagnostic_repeat" : "normal_single_request")
         << ",\"P_ms\":" << p_ms << ",\"P_to_D_bridge_ms\":" << bridge_ms
         << ",\"D_ms_by_step\":[";
    for (std::size_t i = 0; i < d_ms.size(); ++i) rows << (i ? "," : "") << d_ms[i];
    rows << "],\"D4_total_ms\":" << d_total << ",\"parent_P_to_D4_ms\":" << total
         << ",\"other_ms\":" << std::max(0.0, total - p_ms - d_total)
         << ",\"committed_position\":" << request.position()
         << ",\"state_source\":\"this full C1 Graph Prefill and this MatMul Decode path\""
         << ",\"prefill_quality\":" << p_quality << ",\"decode_quality\":[";
    for (std::size_t i = 0; i < d_quality.size(); ++i) rows << (i ? "," : "") << d_quality[i];
    rows << "]}";
    request.Close();
  }
  rows << ']';
  const auto ec0 = Clock::now(); const std::string engine_close = engine->Close();
  const double engine_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - ec0).count();
  const auto gc0 = Clock::now(); const std::string graph_close = CloseGraphSessions();
  const double graph_close_ms = std::chrono::duration<double, std::milli>(Clock::now() - gc0).count();
  std::ostringstream report;
  report << std::setprecision(12) << "{\"schema\":\"BQ48_GDN_C1_GRAPH_P_MATMUL_D_V01\",\"status\":\"COMPLETE\","
      << "\"module\":\"模型第0层门控差分网络GDN0：RKNN Graph C1 Prefill建conv/S，MatMul Decode读自身状态\","
      << "\"route\":\"GDN0 C1 Graph P25→C++/RKNN MatMul D25-D28\",\"mode\":" << Quote(mode)
      << ",\"sample_role\":" << Quote(g_sample_role) << ','
      << "\"graph_sha256\":" << Quote(adapter::sha256_file(graph_path))
      << ",\"P_input_sha256\":" << Quote(adapter::sha256_file(case_root + "/P_L0_STEP00_input.f32le.bin"))
      << ",\"graph_init_ms_separate\":" << graph_init_ms
      << ",\"matmul_engine_load_ms_separate\":" << engine_load_ms
      << ",\"warmup_sequences\":" << warmups << ",\"measured_sequences\":" << measured
      << ",\"formal_timing_eligible\":" << (mode == "timing" ? "true" : "false")
      << ",\"sequences\":" << rows.str() << ",\"engine_close\":" << engine_close
      << ",\"engine_close_ms_separate\":" << engine_close_ms
      << ",\"graph_close\":" << graph_close << ",\"graph_close_ms_separate\":" << graph_close_ms << '}';
  return report.str();
}

std::string RunGdnScanPrefillToMatmulDecodeAudit(const std::string& package_root,
                                                const std::string& input_root,
                                                const std::string& output_root,
                                                MatmulEngine* engine) {
  Require(engine != nullptr && engine->layer == 0, "GDN C1 transaction audit requires GDN0 MatMul engine");
  const FileMap files = LoadFileManifest(input_root);
  const std::string prefix = "cases/H04_CHAT_FULL/L0_GDN/";
  const auto read = [&](const std::string& name) {
    VerifyPackageFile(input_root, prefix + name, files);
    return ReadF32(input_root + "/" + prefix + name);
  };
  const std::vector<float> p_input = read("P_L0_STEP00_input.f32le.bin");
  const std::vector<float> d_input = read("D_L0_STEP01_input.f32le.bin");
  const std::string graph_path = package_root + "/graphs/B/L0_GDN_P25_C1_SCAN_FULL.rknn";
  VerifyGraphFile(graph_path); g_graph_model_data[graph_path] = ReadBytes(graph_path);
  g_persist_graph_sessions = true;
  const auto do_prefill = [&](state::RequestState* request, const std::string& outdir) {
    auto tx = request->BeginTransaction(0, 25);
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)}};
    GraphResult p = RunGraph(graph_path, outdir, inputs, BlockOutputShapes(0, 25));
    Require(p.all_finite, "GDN C1 audit P25 nonfinite; do not stage");
    StageGdn(&tx, 0, p.outputs.at("present_conv_state"), p.outputs.at("present_recurrent_state"));
    tx.Commit(); return p;
  };
  const std::size_t fd_start = CountFds();
  g_fault_point = "after_init"; g_fault_graph_contains = "L0_GDN_P25_C1_SCAN_FULL.rknn";
  bool partial_init = false;
  try {
    state::RequestState unused({0}, 64);
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)}};
    (void)RunGraph(graph_path, output_root + "/partial_init", inputs, BlockOutputShapes(0, 25));
  } catch (const std::exception& e) {
    partial_init = std::string(e.what()).find("BQ4_INJECTED_AFTER_INIT") != std::string::npos;
  }
  g_fault_point.clear(); g_fault_graph_contains.clear();
  Require(partial_init, "GDN C1 real partial-init fault not caught");
  const std::size_t fd_partial = CountFds();
  state::RequestState control({0}, 64);
  GraphResult cp = do_prefill(&control, output_root + "/control/P25");
  const state::StateSnapshot cp_state = control.Snapshot();
  q4::BlockResult cd;
  { auto tx = control.BeginTransaction(25, 1); cd = engine->Run(d_input.data(), 1, 25, tx);
    Require(cd.finite, "GDN C1 independent control D25 nonfinite"); tx.Commit(); }
  const state::StateSnapshot cd_state = control.Snapshot();
  state::RequestState retry({0}, 64);
  GraphResult rp = do_prefill(&retry, output_root + "/retry/P25");
  const bool prefill_replay = ExactOutputs(cp.outputs, rp.outputs) &&
      ExactSnapshot(cp_state, retry.Snapshot(), false);
  const state::StateSnapshot before = retry.Snapshot();
  g_fault_point = "after_outputs_get"; g_fault_graph_contains = "L0_GDN_P25_C1_SCAN_FULL.rknn";
  bool output_lease = false;
  try {
    TensorMap inputs{{"hidden_at_block_input", FloatTensor({1, 25, 1024}, p_input)}};
    (void)RunGraph(graph_path, output_root + "/output_lease_fault", inputs, BlockOutputShapes(0, 25));
  } catch (const std::exception& e) {
    output_lease = std::string(e.what()).find("BQ4_INJECTED_AFTER_OUTPUTS_GET") != std::string::npos;
  }
  g_fault_point.clear(); g_fault_graph_contains.clear();
  const bool lease_rollback = output_lease && ExactSnapshot(before, retry.Snapshot());
  bool matmul_fault = false;
  try { auto tx = retry.BeginTransaction(25, 1); (void)engine->Run(d_input.data(), 1, 25, tx, true); tx.Commit(); }
  catch (const std::exception& e) {
    matmul_fault = std::string(e.what()).find("INJECTED_AFTER_MIXER_STATE_STAGE") != std::string::npos;
  }
  const bool state_rollback = matmul_fault && ExactSnapshot(before, retry.Snapshot());
  Require(prefill_replay && lease_rollback && state_rollback,
          "GDN C1 P/D audit failed prefill replay or state rollback");
  q4::BlockResult rd;
  { auto tx = retry.BeginTransaction(25, 1); rd = engine->Run(d_input.data(), 1, 25, tx);
    Require(rd.finite, "GDN C1 same-position retry nonfinite"); tx.Commit(); }
  const bool retry_matches = ExactVector(cd.output, rd.output) && ExactSnapshot(cd_state, retry.Snapshot());
  Require(retry_matches && retry.position() == 26, "GDN C1 same-position retry differs from independent control");
  retry.Reset(); const bool reset_zero = ZeroSnapshot(retry.Snapshot());
  GraphResult reset_p = do_prefill(&retry, output_root + "/retry/P25_after_reset");
  const bool reset_replay = reset_zero && ExactOutputs(cp.outputs, reset_p.outputs) &&
      ExactSnapshot(cp_state, retry.Snapshot(), false);
  Require(reset_replay, "GDN C1 reset and P replay mismatch");
  const std::string graph_close = CloseGraphSessions();
  const std::string engine_close = engine->Close();
  const std::size_t fd_end = CountFds();
  std::ostringstream out;
  out << "{\"schema\":\"BQ48_GDN_C1_GRAPH_P_MATMUL_D_TRANSACTION_AUDIT_V01\",\"status\":\"COMPLETE\","
      << "\"route\":\"C1 Graph P25→MatMul D25\",\"partial_init_fault_caught\":" << (partial_init?"true":"false")
      << ",\"output_lease_fault_caught\":" << (output_lease?"true":"false")
      << ",\"output_lease_state_rollback_exact\":" << (lease_rollback?"true":"false")
      << ",\"MatMul_staged_state_fault_caught\":" << (matmul_fault?"true":"false")
      << ",\"MatMul_state_rollback_exact\":" << (state_rollback?"true":"false")
      << ",\"same_position_retry_matches_independent_control\":" << (retry_matches?"true":"false")
      << ",\"reset_zero_state_exact\":" << (reset_zero?"true":"false")
      << ",\"reset_prefill_replay_exact\":" << (reset_replay?"true":"false")
      << ",\"fd_count\":{\"before\":" << fd_start << ",\"after_partial_init\":" << fd_partial
      << ",\"after_close\":" << fd_end << "},\"graph_close\":" << graph_close
      << ",\"engine_close\":" << engine_close << '}';
  control.Close(); retry.Close(); return out.str();
}

std::string RunSingleBlockTransactionAudit(const std::string& input_root,
                                           const std::string& output_root,
                                           std::size_t layer) {
  Require(layer == 0 || layer == 3, "single-block audit supports only GDN0 or FA3");
  const std::string control_root = output_root + "/independent_nofault_control";
  const std::string retry_root = output_root + "/fault_rollback_same_position_retry";
  MakeDir(control_root); MakeDir(retry_root);
  double control_load_ms = 0.0;
  auto control_engines = PrepareMatmulEngines(input_root, static_cast<int>(layer), &control_load_ms);
  const std::string control = RunSingleBlock(input_root, control_root, layer,
                                             control_engines[layer].get(), control_load_ms, false);
  control_engines.clear();
  double retry_load_ms = 0.0;
  auto retry_engines = PrepareMatmulEngines(input_root, static_cast<int>(layer), &retry_load_ms);
  const std::string retry = RunSingleBlock(input_root, retry_root, layer,
                                           retry_engines[layer].get(), retry_load_ms, true);
  retry_engines.clear();

  std::vector<std::string> compared_files{"prefill_hidden.f32le.bin", "prefill_state0.f32le.bin",
                                          "prefill_state1.f32le.bin"};
  for (std::size_t position = 25; position <= 28; ++position) {
    const std::string stem = "decode_position_" + std::to_string(position);
    compared_files.push_back(stem + "_hidden.f32le.bin");
    compared_files.push_back(stem + "_state0.f32le.bin");
    compared_files.push_back(stem + "_state1.f32le.bin");
  }
  std::ostringstream comparisons;
  comparisons << '[';
  bool all_exact = true;
  for (std::size_t i = 0; i < compared_files.size(); ++i) {
    const std::string& relative = compared_files[i];
    const std::vector<uint8_t> control_bytes = ReadBytes(control_root + "/" + relative);
    const std::vector<uint8_t> retry_bytes = ReadBytes(retry_root + "/" + relative);
    const bool exact = control_bytes == retry_bytes;
    all_exact = all_exact && exact;
    Require(control_bytes.size() == retry_bytes.size() && control_bytes.size() % sizeof(float) == 0,
            "single-block control/retry payload byte count mismatch: " + relative);
    std::vector<float> control_values(control_bytes.size() / sizeof(float));
    std::vector<float> retry_values(retry_bytes.size() / sizeof(float));
    if (!control_bytes.empty()) {
      std::memcpy(control_values.data(), control_bytes.data(), control_bytes.size());
      std::memcpy(retry_values.data(), retry_bytes.data(), retry_bytes.size());
    }
    if (i) comparisons << ',';
    comparisons << "{\"file\":" << Quote(relative) << ",\"byte_count\":" << control_bytes.size()
                << ",\"bitwise_equal\":" << (exact ? "true" : "false")
                << ",\"numeric_diagnostic\":" << DifferenceJson(control_values, retry_values)
                << ",\"control_sha256\":" << Quote(adapter::sha256_file(control_root + "/" + relative))
                << ",\"retry_sha256\":" << Quote(adapter::sha256_file(retry_root + "/" + relative)) << '}';
  }
  comparisons << ']';
  std::ostringstream report;
  report << "{\"schema\":\"BQ42_SINGLE_BLOCK_TRANSACTION_AUDIT_V01\",\"status\":"
         << Quote(all_exact ? "PASS_BITWISE_CONTROL_MATCH" : "COMPLETED_NUMERIC_DIFFERENCE_RECORDED") << ','
         << "\"module\":" << Quote(layer == 0 ? "门控差分网络完整块 GDN0" : "全注意力完整块 FA3")
         << ",\"model_layer\":" << layer
         << ",\"execution\":\"board C++ state/mixer plus RKNN NPU MatMul for large Linear; standalone block diagnostic inputs\","
         << "\"control_request\":{\"independent\":true,\"fault\":\"none\",\"engine_init_ms_separate\":"
         << control_load_ms << ",\"report\":" << control << "},"
         << "\"fault_retry_request\":{\"independent\":true,\"fault\":\"after mixer state staged at D25 before commit\","
         << "\"engine_init_ms_separate\":" << retry_load_ms << ",\"report\":" << retry << "},"
         << "\"same_position\":25,\"rollback_and_retry_vs_control\":\"bitwise comparison for prefill hidden/state and D25-D28 hidden/state\","
         << "\"all_compared_payloads_bitwise_equal\":" << (all_exact ? "true" : "false")
         << ",\"comparisons\":" << comparisons.str() << '}';
  return report.str();
}

std::string RunNum22GdnCrossBackend(const std::string& package_root, const std::string& input_root,
                                   const std::string& output_root, MatmulEngine* engine,
                                   double engine_load_ms) {
  Require(engine != nullptr && engine->layer == 0, "NUM22 cross-backend route requires the GDN0 MatMul engine");
  const FileMap files = LoadFileManifest(input_root);
  const std::string prefix = "cases/H04_NUM22/L0_GDN/";
  const std::string p_input_rel = prefix + "P22_input.f32le.bin";
  const std::string p_output_rel = prefix + "P22_official_output.f32le.bin";
  const std::string p_conv_rel = prefix + "P22_official_state0.f32le.bin";
  const std::string p_rec_rel = prefix + "P22_official_state1.f32le.bin";
  const std::string d_input_rel = prefix + "D22_input.f32le.bin";
  const std::string d_output_rel = prefix + "D22_official_output.f32le.bin";
  const std::string d_conv_rel = prefix + "D22_official_state0.f32le.bin";
  const std::string d_rec_rel = prefix + "D22_official_state1.f32le.bin";
  for (const std::string& relative : {p_input_rel, p_output_rel, p_conv_rel, p_rec_rel,
                                      d_input_rel, d_output_rel, d_conv_rel, d_rec_rel})
    VerifyPackageFile(input_root, relative, files);
  const std::vector<float> p_input = ReadF32(input_root + "/" + p_input_rel);
  Require(p_input.size() == 22 * kHidden, "NUM22 GDN0 Prefill input must contain 22 hidden rows");
  state::RequestState request({0}, 64);
  const auto p_start = Clock::now();
  q4::BlockResult p;
  {
    auto tx = request.BeginTransaction(0, 22);
    p = engine->Run(p_input.data(), 22, 0, tx);
    Require(p.finite, "nonfinite NUM22 C++/MatMul Prefill result");
    tx.Commit();
  }
  const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - p_start).count();
  const state::StateSnapshot p_state = request.Snapshot();
  const state::LayerRequestState& committed_p = p_state.layers.front();
  if (g_capture_artifacts) {
    WriteBytes(output_root + "/P22_hidden.f32le.bin", p.output.data(), p.output.size() * sizeof(float));
    WriteBytes(output_root + "/P22_candidate_conv.f32le.bin", committed_p.convolution_history.data(),
               committed_p.convolution_history.size() * sizeof(float));
    WriteBytes(output_root + "/P22_candidate_recurrent.f32le.bin", committed_p.recurrent_matrix.data(),
               committed_p.recurrent_matrix.size() * sizeof(float));
  }

  const std::vector<float> d_input = ReadF32(input_root + "/" + d_input_rel);
  Require(d_input.size() == kHidden, "NUM22 fixed-feedback Decode input must contain one hidden row");
  const auto d_start = Clock::now();
  GraphResult d;
  state::StateSnapshot d_state;
  {
    auto tx = request.BeginTransaction(22, 1);
    const state::LayerRequestState& old = tx.ReadLayer(0);
    TensorMap graph_inputs{
      {"hidden_at_block_input", FloatTensor({1, 1, 1024}, d_input)},
      {"past_conv_state", FloatTensor({1, 6144, 4}, old.convolution_history)},
      {"past_recurrent_state", FloatTensor({1, 16, 128, 128}, old.recurrent_matrix)}};
    d = RunGraph(package_root + "/graphs/GDN0_D.rknn", output_root + "/GDN0_D",
                 graph_inputs, BlockOutputShapes(0, 23, true));
    StageGdn(&tx, 0, d.outputs.at("present_conv_state"), d.outputs.at("present_recurrent_state"));
    tx.Commit();
    d_state = request.Snapshot();
  }
  const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d_start).count();
  const state::LayerRequestState& committed_d = d_state.layers.front();
  if (g_capture_artifacts) {
    const std::vector<float>& d_hidden = d.outputs.at("hidden_after_layer_00").f32;
    WriteBytes(output_root + "/D22_hidden.f32le.bin", d_hidden.data(), d_hidden.size() * sizeof(float));
    WriteBytes(output_root + "/D22_candidate_conv.f32le.bin", committed_d.convolution_history.data(),
               committed_d.convolution_history.size() * sizeof(float));
    WriteBytes(output_root + "/D22_candidate_recurrent.f32le.bin", committed_d.recurrent_matrix.data(),
               committed_d.recurrent_matrix.size() * sizeof(float));
  }
  Require(request.position() == 23 && committed_p.valid_tokens == 22 && committed_d.valid_tokens == 23,
          "NUM22 cross-backend route did not commit the expected 22→23 request state");
  const std::string close_json = engine->Close();
  const std::vector<float> p_ref = ReadF32(input_root + "/" + p_output_rel);
  const std::vector<float> p_conv_ref = ReadF32(input_root + "/" + p_conv_rel);
  const std::vector<float> p_rec_ref = ReadF32(input_root + "/" + p_rec_rel);
  const std::vector<float> d_hidden_ref = ReadF32(input_root + "/" + d_output_rel);
  const std::vector<float> d_conv_ref = ReadF32(input_root + "/" + d_conv_rel);
  const std::vector<float> d_rec_ref = ReadF32(input_root + "/" + d_rec_rel);
  std::ostringstream report; report << std::setprecision(12)
      << "{\"schema\":\"BQ4_S01_NUM22_GDN_CPP_PREFILL_TO_LEGACY_GRAPH_D_V01\","
      << "\"status\":\"NUM22_CANDIDATE_CPP_PREFILL_TO_GRAPH_D_COMPLETE\","
      << "\"module\":\"门控差分网络完整块 GDN0，真实模型第0层\","
      << "\"sample_role\":\"H04_NUM22 known replay; fixed token 271 at absolute position 22\","
      << "\"execution\":\"C++ GDN0 CPU block math/state plus RKNN NPU MatMul Prefill; legacy RKNN Graph Decode\","
      << "\"prefill_position\":\"0→22\",\"decode_position\":22,\"committed_position\":23,"
      << "\"state_source\":\"same-request C++/MatMul Prefill convolution history and recurrent S, read from RequestState and passed as explicit inputs to GDN0_D\","
      << "\"feedback_hidden_source\":\"sealed H04_NUM22 fixed-feedback token 271 embedding input\","
      << "\"candidate_artifacts\":{\"prefill_hidden\":\"P22_hidden.f32le.bin\",\"conv\":\"P22_candidate_conv.f32le.bin\",\"recurrent\":\"P22_candidate_recurrent.f32le.bin\",\"decode_hidden\":\"D22_hidden.f32le.bin\",\"decode_conv\":\"D22_candidate_conv.f32le.bin\",\"decode_recurrent\":\"D22_candidate_recurrent.f32le.bin\"},"
      << "\"prefill_ms\":" << prefill_ms << ",\"decode_graph_total_ms\":" << decode_ms
      << ",\"matmul_engine_load_ms_separate\":" << engine_load_ms
      << ",\"prefill_diagnostics\":{\"hidden\":" << DifferenceJson(p_ref, p.output)
      << ",\"conv\":" << DifferenceJson(p_conv_ref, committed_p.convolution_history)
      << ",\"recurrent\":" << DifferenceJson(p_rec_ref, committed_p.recurrent_matrix)
      << "},\"decode_diagnostics\":{\"hidden\":" << DifferenceJson(d_hidden_ref, d.outputs.at("hidden_after_layer_00").f32)
      << ",\"conv\":" << DifferenceJson(d_conv_ref, committed_d.convolution_history)
      << ",\"recurrent\":" << DifferenceJson(d_rec_ref, committed_d.recurrent_matrix)
      << "},\"prefill_matmul_observations\":" << engine->last_observations
      << ",\"graph_audit\":" << d.audit_json << ",\"matmul_close_returns\":" << close_json
      << ",\"request_valid_tokens\":" << committed_d.valid_tokens << ",\"artifact_capture\":"
      << (g_capture_artifacts ? "true" : "false") << '}';
  request.Close();
  return report.str();
}

std::string RunMatmulResourceAudit(const std::string& input_root, const std::string& output_root) {
  const std::vector<std::size_t> layers{0, 3};
  std::ostringstream rows; rows << '[';
  bool first = true;
  for (std::size_t layer : layers) {
    const std::string kind = LayerKind(layer);
    const std::string first_projection = layer == 0 ? "L0_GDN_QKV" : "L3_FA_QGATE";
    bool partial_init_caught = false, constructor_fault_caught = false;
    std::string partial_error, constructor_error;
    g_fault_matmul_context_after = 2;
    try {
      double load_ms = 0.0;
      auto unexpected = PrepareMatmulEngines(input_root, static_cast<int>(layer), &load_ms);
      for (auto& engine : unexpected) if (engine) (void)engine->Close();
    } catch (const std::exception& error) {
      partial_error = error.what();
      partial_init_caught = partial_error.find("BQ4_INJECTED_PARTIAL_MATMUL_INIT") != std::string::npos;
    }
    g_fault_matmul_context_after = 0;
    Require(partial_init_caught, kind + " partial Engine initialization fault was not caught after two real contexts");

    if (::setenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES", first_projection.c_str(), 1) != 0)
      throw std::runtime_error("could not set process-local MatMul constructor audit hook");
    try {
      double load_ms = 0.0;
      auto unexpected = PrepareMatmulEngines(input_root, static_cast<int>(layer), &load_ms);
      for (auto& engine : unexpected) if (engine) (void)engine->Close();
    } catch (const std::exception& error) {
      constructor_error = error.what();
      constructor_fault_caught = constructor_error.find("BQ4_INJECTED_MATMUL_CONTEXT_CONSTRUCTOR_AFTER_RESOURCES") != std::string::npos;
    }
    (void)::unsetenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES");
    Require(constructor_fault_caught, kind + " internal MatMul constructor fault was not caught after context and A/B/C allocation");

    const std::string generation1 = output_root + "/" + kind + "/generation1";
    const std::string generation2 = output_root + "/" + kind + "/generation2";
    MakeDir(generation1); MakeDir(generation2);
    double load1_ms = 0.0, load2_ms = 0.0;
    auto first_engines = PrepareMatmulEngines(input_root, static_cast<int>(layer), &load1_ms);
    const std::string first_report = RunSingleBlock(input_root, generation1, layer, first_engines[layer].get(), load1_ms);
    auto second_engines = PrepareMatmulEngines(input_root, static_cast<int>(layer), &load2_ms);
    const std::string second_report = RunSingleBlock(input_root, generation2, layer, second_engines[layer].get(), load2_ms);
    std::vector<std::string> exact_files{"prefill_hidden.f32le.bin", "prefill_state0.f32le.bin", "prefill_state1.f32le.bin"};
    for (std::size_t position = 25; position <= 28; ++position) {
      const std::string stem = "decode_position_" + std::to_string(position);
      exact_files.push_back(stem + "_hidden.f32le.bin");
      exact_files.push_back(stem + "_state0.f32le.bin");
      exact_files.push_back(stem + "_state1.f32le.bin");
    }
    bool identical = true;
    for (const std::string& name : exact_files)
      identical = identical && ExactVector(ReadBytes(generation1 + "/" + name), ReadBytes(generation2 + "/" + name));
    Require(identical, kind + " second Engine generation P+4D hidden/state differs from the first generation");
    if (!first) rows << ',';
    first = false;
    rows << "{\"module\":" << Quote(kind == "GDN" ? "门控差分网络完整块 GDN0，第0层" : "全注意力完整块 FA3，第3层")
         << ",\"layer\":" << layer << ",\"partial_init_after_two_contexts_caught\":true"
         << ",\"partial_init_error\":" << Quote(partial_error)
         << ",\"constructor_fault_after_real_context_and_ABC_user_memory_caught\":true"
         << ",\"constructor_error\":" << Quote(constructor_error)
         << ",\"two_engine_generations_p25_plus_4d_outputs_and_states_bitwise_equal\":" << (identical ? "true" : "false")
         << ",\"compared_artifact_count\":" << exact_files.size()
         << ",\"generation1_report\":" << first_report << ",\"generation2_report\":" << second_report << '}';
  }
  rows << ']';
  return "{\"schema\":\"BQ4_S03_CPP_MATMUL_RESOURCE_AUDIT_V01\",\"status\":\"MATMUL_PARTIAL_INIT_INTERNAL_CONSTRUCTOR_AND_TWO_GENERATIONS_PASS\","
      "\"route\":\"C++ CPU block math/state plus RKNN NPU MatMul, no full CPU route\","
      "\"injections\":\"Engine map throws after two actual MatMul contexts; MatMulContext constructor throws after actual context and A/B/C user-memory acquisition\","
      "\"cases\":" + rows.str() + "}";
}

#include "../models/qwen35_v04/bq510_local.inc"

}  // namespace

int main(int argc, char** argv) {
  try {
    bq622::ParseConfiguration();
    bq63::ParseConfiguration();
    bq642::ParseConfiguration();
    const char* hotpath = std::getenv("BQ58_HOTPATH_POLICY");
    const std::string hotpath_policy = hotpath ? hotpath : "REF";
    Require(hotpath_policy == "REF" || hotpath_policy == "LEAN", "BQ58_HOTPATH_POLICY must be REF or LEAN");
    bq58::hotpath_lean = hotpath_policy == "LEAN";
    const char* pack_p01 = std::getenv("BQ58_PACK_P01");
    const char* pack_policy_env = std::getenv("BQ58_PACK_POLICY");
    const std::string pack_policy = pack_policy_env ? pack_policy_env : "REF";
    Require(pack_policy == "REF" || pack_policy == "LEAN", "BQ58_PACK_POLICY must be REF or LEAN");
    Require(!pack_p01 || std::string(pack_p01)=="0" || std::string(pack_p01)=="1", "BQ58_PACK_P01 must be 0 or 1");
    Require(!pack_p01 || !pack_policy_env || ((std::string(pack_p01)=="1") == (pack_policy=="LEAN")),
            "BQ58_PACK_P01 conflicts with BQ58_PACK_POLICY");
    bq58::pack_p01 = pack_p01 ? std::string(pack_p01)=="1" : pack_policy=="LEAN";
    const char* pack_neon = std::getenv("BQ58_PACK_NEON");
    Require(!pack_neon || std::string(pack_neon)=="0" || std::string(pack_neon)=="1", "BQ58_PACK_NEON must be 0 or 1");
    const auto selected_pack = [&](const char* value, bool selected) {
      if (value && pack_policy_env)
        Require((std::string(value)=="1")==((pack_policy=="LEAN") && selected), "BQ58 pack suboption conflicts with policy");
      return value ? std::string(value)=="1" : ((pack_policy=="LEAN") && selected);
    };
    bq58::pack_neon = selected_pack(pack_neon, true);
    const char* pack_direct = std::getenv("BQ58_PACK_DIRECT");
    Require(!pack_direct || std::string(pack_direct)=="0" || std::string(pack_direct)=="1", "BQ58_PACK_DIRECT must be 0 or 1");
    bq58::pack_direct = selected_pack(pack_direct, false);
    Require(!bq58::pack_neon || bq58::pack_p01 || bq58::pack_direct, "BQ58_PACK_NEON requires an active packing candidate");
    const char* direct_output = std::getenv("BQ58_PACK_DIRECT_OUTPUT");
    const char* scatter_finite = std::getenv("BQ58_PACK_SCATTER_FINITE");
    Require(!direct_output || std::string(direct_output)=="0" || std::string(direct_output)=="1", "BQ58_PACK_DIRECT_OUTPUT must be 0 or 1");
    Require(!scatter_finite || std::string(scatter_finite)=="0" || std::string(scatter_finite)=="1", "BQ58_PACK_SCATTER_FINITE must be 0 or 1");
    bq58::pack_direct_output = selected_pack(direct_output, true);
    bq58::pack_scatter_finite = selected_pack(scatter_finite, true);
    const char* block_workspace = std::getenv("BQ58_PACK_BLOCK_WORKSPACE");
    Require(!block_workspace || std::string(block_workspace)=="0" || std::string(block_workspace)=="1", "BQ58_PACK_BLOCK_WORKSPACE must be 0 or 1");
    bq58::pack_block_workspace=selected_pack(block_workspace, true);
    const char* head_pack_audit=std::getenv("BQ58_HEAD_PACK_AUDIT");
    Require(!head_pack_audit || std::string(head_pack_audit)=="0" || std::string(head_pack_audit)=="1", "BQ58_HEAD_PACK_AUDIT must be 0 or 1");
    g_bq58_head_pack_audit=head_pack_audit && std::string(head_pack_audit)=="1";
    const char* head_workspace = std::getenv("BQ58_PACK_HEAD_WORKSPACE");
    const char* head_move = std::getenv("BQ58_PACK_HEAD_MOVE");
    const char* head_fuse = std::getenv("BQ58_PACK_HEAD_FUSE");
    const auto valid_bool = [](const char* x) { return !x || std::string(x)=="0" || std::string(x)=="1"; };
    Require(valid_bool(head_workspace) && valid_bool(head_move) && valid_bool(head_fuse), "BQ58_PACK_HEAD options must be 0 or 1");
    bq58::pack_head_workspace=selected_pack(head_workspace, true);
    bq58::pack_head_move=selected_pack(head_move, true);
    bq58::pack_head_fuse=selected_pack(head_fuse, true);
    const char* pack_verify = std::getenv("BQ58_PACK_VERIFY_CONSUMED");
    Require(!pack_verify || std::string(pack_verify)=="0" || std::string(pack_verify)=="1", "BQ58_PACK_VERIFY_CONSUMED must be 0 or 1");
    bq58::pack_verify_consumed = pack_verify && std::string(pack_verify)=="1";
    const char* conv = std::getenv("BQ58_GDN_CONV_POLICY");
    const char* legacy_conv = std::getenv("BQ58_CONV_POLICY");
    Require(!conv || !legacy_conv, "BQ58_GDN_CONV_POLICY conflicts with BQ58_CONV_POLICY");
    const std::string conv_policy = conv ? (std::string(conv)=="SERIAL" ? "ORIGINAL" : std::string(conv)) : legacy_conv ? legacy_conv : "ORIGINAL";
    Require(conv_policy=="ORIGINAL" || conv_policy=="SERIAL_HELPER" || conv_policy=="CHANNELS4_P" || conv_policy=="CHANNELS4_PD", "invalid BQ58_CONV_POLICY");
    bq58::conv_policy = conv_policy=="ORIGINAL" ? 0 : conv_policy=="SERIAL_HELPER" ? 1 : conv_policy=="CHANNELS4_P" ? 2 : 3;
    const char* block_audit = std::getenv("BQ58_BLOCK_WORKSPACE_AUDIT");
    Require(!block_audit || std::string(block_audit)=="0" || std::string(block_audit)=="1", "BQ58_BLOCK_WORKSPACE_AUDIT must be 0 or 1");
    bq58::block_workspace_audit=block_audit && std::string(block_audit)=="1";
    const char* conv_audit = std::getenv("BQ58_CONV_LOCAL_AUDIT");
    Require(!conv_audit || std::string(conv_audit)=="0" || std::string(conv_audit)=="1", "BQ58_CONV_LOCAL_AUDIT must be 0 or 1");
    bq58::conv_audit = conv_audit && std::string(conv_audit)=="1";
    const char* q58_head = std::getenv("BQ58_HEAD_POLICY");
    g_bq58_head_policy = q58_head ? q58_head : "LEGACY";
    Require(g_bq58_head_policy=="LEGACY" || g_bq58_head_policy=="VOCAB3_SERIAL" || g_bq58_head_policy=="VOCAB3_PAR",
            "BQ58_HEAD_POLICY must be LEGACY, VOCAB3_SERIAL or VOCAB3_PAR");
    g_bq58_head_sharded = g_bq58_head_policy != "LEGACY";
    const char* bq62_fault_env=std::getenv("BQ62_FAULT");
    if (bq62_fault_env) {
      const std::string f(bq62_fault_env);
      Require(f.size()==2 && f[0]=='F' && f[1]>='1' && f[1]<='8', "BQ622 combined branch only supports F1-F8");
      g_bq62_fault=f[1]-'0';
      Require(g_bq62_fault>=7 || bq622::overlap_decode, "BQ622 F1-F6 require overlap");
      Require(g_bq62_fault!=8 || bq622::simd_decode, "BQ622 F8 requires SIMD_D");
    }

    Require(!bq622::overlap_decode || g_bq58_head_policy == "VOCAB3_PAR", "BQ622 overlap requires VOCAB3_PAR");
    Require(!bq63::overlap_prefill || g_bq58_head_policy == "VOCAB3_PAR", "BQ63 Prefill overlap requires VOCAB3_PAR");
    const char* cpu_stats = std::getenv("BQ58_TASK_CPU_TIME");
    Require(!cpu_stats || std::string(cpu_stats)=="0" || std::string(cpu_stats)=="1", "BQ58_TASK_CPU_TIME must be 0 or 1");
    bq58::task_cpu_time = cpu_stats && std::string(cpu_stats)=="1";
    const char* q58_counters = std::getenv("BQ58_DIAGNOSTIC_COUNTERS");
    Require(!q58_counters || std::string(q58_counters)=="0" || std::string(q58_counters)=="1", "BQ58_DIAGNOSTIC_COUNTERS must be 0 or 1");
    bq58::diagnostic_counters = q58_counters && std::string(q58_counters)=="1";
    const char* guard_region = std::getenv("BQ58_TEST_GUARD_REGION");
    if (guard_region) {
      const char* side = std::getenv("BQ58_TEST_GUARD_SIDE");
      const char* phase = std::getenv("BQ58_TEST_GUARD_PHASE");
      const char* mode = std::getenv("BQ54_MODE");
      Require(bq58::hotpath_lean && side && phase && mode && std::string(mode)=="LINEAR_FAULT", "BQ58 guard injection requires LEAN LINEAR_FAULT");
      const std::string r(guard_region), edge(side), step(phase);
      Require((r=="A" || r=="B" || r=="C" || r=="STALE" || r=="OWNER" || r=="FINITE" || r=="M" || r=="CAPACITY") && (edge=="FIRST" || edge=="LAST") && (step=="P" || step=="D"), "BQ58 guard injection configuration invalid");
      bq58::guard_test_region = r=="A" ? 0 : r=="B" ? 1 : r=="C" ? 2 : r=="STALE" ? 3 : r=="OWNER" ? 4 : r=="FINITE" ? 5 : r=="M" ? 6 : 7;
      bq58::guard_test_last = edge=="LAST"; bq58::guard_test_m = step=="P" ? 25 : 1;
    }
    const char* pack_fault=std::getenv("BQ58_TEST_PACK_FAULT");
    if (pack_fault) {
      const char* phase=std::getenv("BQ58_TEST_GUARD_PHASE");
      const char* mode=std::getenv("BQ54_MODE");
      const std::string fault(pack_fault);
      Require(!guard_region && bq58::hotpath_lean && bq58::pack_p01 && phase && mode && std::string(mode)=="LINEAR_FAULT" &&
              (std::string(phase)=="P" || std::string(phase)=="D") && (fault=="STALE" || fault=="OWNER" || fault=="CAPACITY"),
              "BQ58 packed fault requires P01 LEAN LINEAR_FAULT and a valid site");
      bq58::guard_test_region=fault=="STALE"?8:fault=="OWNER"?9:10;
      bq58::guard_test_m=std::string(phase)=="P"?25:1;
    }
    Require(argc >= 5 && argc <= 9,
            "usage: qwen35_bq4_11_runner <package-root> <input-root> <output-root> <route> [mode] [round] [resource-policy] [seed-root]");
    if (const char* domain = std::getenv("BQ413_INITFIX_BLOCK_DOMAIN")) {
      Require(std::string(domain) == "0" || std::string(domain) == "1", "BQ413_INITFIX_BLOCK_DOMAIN must be 0 or 1");
      g_bq413_initfix_block_domain = std::string(domain) == "1" ? 1 : 0;
    }
    if (const char* graph_first = std::getenv("BQ413_INITFIX_GRAPH_FIRST")) {
      Require(std::string(graph_first) == "0" || std::string(graph_first) == "1", "BQ413_INITFIX_GRAPH_FIRST must be 0 or 1");
      g_bq413_initfix_graph_first = std::string(graph_first) == "1";
    }
    const char* fault_point = std::getenv("BQ4_FAULT_POINT");
    const char* fault_graph = std::getenv("BQ4_FAULT_GRAPH_CONTAINS");
    const char* capture_artifacts = std::getenv("BQ4_CAPTURE_ARTIFACTS");
    if (const char* head_backend = std::getenv("BQ413_HEAD_BACKEND"))
      if (head_backend[0] != '\0') g_bq413_head_backend = head_backend;
    if (const char* head_graph = std::getenv("BQ413_HEAD_GRAPH_PATH"))
      if (head_graph[0] != '\0') g_bq413_head_graph_path = head_graph;
    if (const char* head_weight = std::getenv("BQ413_HEAD_MATMUL_WEIGHT_PATH"))
      if (head_weight[0] != '\0') g_bq413_head_matmul_weight_path = head_weight;
    if (const char* head_layout = std::getenv("BQ413_HEAD_MATMUL_LAYOUT"))
      if (head_layout[0] != '\0') g_bq413_head_matmul_layout = head_layout;
    if (const char* capture_head = std::getenv("BQ413_CAPTURE_HEAD_FIXTURES")) {
      Require(std::string(capture_head) == "0" || std::string(capture_head) == "1",
              "BQ413_CAPTURE_HEAD_FIXTURES must be 0 or 1");
      g_bq413_capture_head_fixtures = std::string(capture_head) == "1";
    }
    Require(g_bq413_head_backend == "CPU" || g_bq413_head_backend == "GRAPH" ||
                g_bq413_head_backend == "MATMUL",
            "BQ413_HEAD_BACKEND must be CPU, GRAPH or MATMUL");
    Require(g_bq413_head_graph_path.empty() || g_bq413_head_backend == "GRAPH",
            "BQ413_HEAD_GRAPH_PATH requires BQ413_HEAD_BACKEND=GRAPH");
    Require(g_bq413_head_matmul_weight_path.empty() || g_bq413_head_backend == "MATMUL",
            "BQ413_HEAD_MATMUL_WEIGHT_PATH requires BQ413_HEAD_BACKEND=MATMUL");
    Require(g_bq413_head_matmul_layout == "FULL" || g_bq413_head_matmul_layout == "CHUNK16",
            "BQ413_HEAD_MATMUL_LAYOUT must be FULL or CHUNK16");
    if (fault_point) g_fault_point = fault_point;
    if (fault_graph) g_fault_graph_contains = fault_graph;
    const char* fault_matmul = std::getenv("BQ4_FAULT_MATMUL_CONTEXT_AFTER");
    if (fault_matmul) {
      g_fault_matmul_context_after = std::stoi(fault_matmul);
      Require(g_fault_matmul_context_after >= 0, "BQ4_FAULT_MATMUL_CONTEXT_AFTER must be nonnegative");
    }
    const char* fault_matmul_map = std::getenv("BQ4_FAULT_MATMUL_MAP_AFTER");
    if (fault_matmul_map) {
      g_fault_matmul_map_after = std::stoi(fault_matmul_map);
      Require(g_fault_matmul_map_after >= 0, "BQ4_FAULT_MATMUL_MAP_AFTER must be nonnegative");
    }
    if (capture_artifacts && std::string(capture_artifacts) == "0") g_capture_artifacts = false;
    Require(g_fault_point.empty() || g_fault_point == "after_init" || g_fault_point == "after_outputs_get",
            "BQ4_FAULT_POINT must be after_init or after_outputs_get");
    const std::string package_root(argv[1]), input_root(argv[2]), output_root(argv[3]);
    const std::string route = NormalizeRoute(argv[4]);
    const std::string mode = argc >= 6 ? argv[5] : "qualify";
    if (std::getenv("BQ58_PACK_CAPTURE_ROOT")) {
      const char* capture_mode = std::getenv("BQ54_MODE");
      Require(mode=="q5-sequence" && capture_mode && std::string(capture_mode)=="AUDIT" &&
              std::getenv("BQ57_REPEAT_CAPTURE") && bq58::pack_verify_consumed,
              "BQ58 pack fixture capture requires repeat-capture AUDIT and pre-run A verification");
    }
    if (bq58::pack_verify_consumed) {
      const char* mode_env = std::getenv("BQ54_MODE");
      Require(mode_env && (std::string(mode_env)=="AUDIT" || std::string(mode_env)=="QKV_LOCAL" ||
                            std::string(mode_env)=="FFN_LOCAL"),
              "BQ58_PACK_VERIFY_CONSUMED is restricted to AUDIT/local qualification");
    }
    if (g_bq58_head_pack_audit) {
      const char* selected_mode=std::getenv("BQ54_MODE");
      Require(mode=="q5-sequence" && selected_mode && std::string(selected_mode)=="AUDIT" &&
              g_bq58_head_policy=="LEGACY" && !bq58::pack_head_workspace && !bq58::pack_head_move && !bq58::pack_head_fuse,
              "BQ58 head pack audit requires standalone LEGACY REF q5-sequence AUDIT");
      g_bq58_head_pack_audit_path=std::string(argv[3])+"/BQ58_HEAD_PACK_LOCAL.jsonl";
    }
    if (bq58::block_workspace_audit) {
      const char* selected_mode = std::getenv("BQ54_MODE");
      Require(mode=="q5-sequence" && selected_mode && std::string(selected_mode)=="AUDIT" && !bq58::pack_block_workspace && !bq58::conv_audit,
              "BQ58 block workspace audit requires REF workspace and standalone q5-sequence AUDIT");
      bq58::block_workspace_audit_path = std::string(argv[3]) + "/BQ58_BLOCK_WORKSPACE_LOCAL.jsonl";
    }
    if (bq58::conv_audit) {
      const char* selected_mode = std::getenv("BQ54_MODE");
      Require(mode=="q5-sequence" && selected_mode && std::string(selected_mode)=="AUDIT" && bq58::conv_policy==0,
              "BQ58 convolution local audit requires ORIGINAL and q5-sequence AUDIT");
      bq58::conv_audit_path = std::string(argv[3]) + "/BQ58_CONV_LOCAL_CELLS.jsonl";
    }
    bq510::ParseOptions();
    if (bq510::Ffn5113Selected())
      std::cerr << "BQ5113_FFN_PREFILL_EFFECTIVE=" << (bq510::FfnPrefill5113() == 0 ? "MATMUL_COPY" : bq510::FfnPrefill5113() == 1 ? "MATMUL_DIRECT" : "GRAPH") << " DECODE=COPY" << std::endl;
    std::cerr << "BQ5112_FFN_CONSUMER_EFFECTIVE P=" << (bq510::FfnDirectP() ? "DIRECT" : "COPY")
              << " D=" << (bq510::FfnDirectD() ? "DIRECT" : "COPY")
              << " phase_specific=" << bq510::FfnPhaseSpecific() << std::endl;
    if(const char* group=std::getenv("BQ510_LOCAL_GROUP")) {
      const char* fixture=std::getenv("BQ510_LOCAL_FIXTURES");Require(fixture && mode=="q510-local","Q510 LOCAL requires explicit fixtures and mode");
      bq510::local_timing=true;return Q510Local(package_root,output_root,group,fixture);
    }
    if(const char* capture=std::getenv("BQ510_CAPTURE_ROOT")) {
      Require(std::getenv("BQ57_REPEAT_CAPTURE") && std::getenv("BQ54_MODE") && std::string(std::getenv("BQ54_MODE"))=="AUDIT","Q510 capture requires numerical AUDIT");
      bq510::capture_root=capture;MakeDir(bq510::capture_root);
    }
    if (const char* capture = std::getenv("BQ511_CAPTURE_ROOT")) {
      Require(std::getenv("BQ57_REPEAT_CAPTURE") && std::getenv("BQ54_MODE") &&
              std::string(std::getenv("BQ54_MODE")) == "AUDIT", "BQ511 capture requires numerical AUDIT");
      bq511::capture_root = capture; MakeDir(bq511::capture_root);
    }
    if (const char* profile = std::getenv("BQ57_PROFILE_MODE")) {
      const std::string selected(profile);
      Require(selected=="OFF" || selected=="COARSE" || selected=="DETAIL", "invalid BQ57 profile mode");
      bq57profile::mode=selected=="OFF"?0:selected=="COARSE"?1:2;
    }
    if (const char* profile = std::getenv("BQ511_PROFILE")) {
      const std::string selected(profile);
      Require(selected == "OFF" || selected == "STATE_FFN", "invalid BQ511_PROFILE");
      Require(!std::getenv("BQ57_PROFILE_MODE") || std::string(std::getenv("BQ57_PROFILE_MODE")) == "OFF",
              "BQ511_PROFILE requires BQ57_PROFILE_MODE=OFF");
      bq57profile::mode = selected == "STATE_FFN" ? 1 : 0;
    }
    if (const char* value = std::getenv("BQ57_HEAD_DIAG_POLICY")) g_bq57_head_diag_policy = value;
    Require(g_bq57_head_diag_policy == "CLEAN" || g_bq57_head_diag_policy == "INHERITED_SHA",
            "BQ57_HEAD_DIAG_POLICY must be CLEAN or INHERITED_SHA");
    if (const char* value = std::getenv("BQ54_MODE")) if (value[0] != '\0') g_bq54_mode = value;
    if (const char* value = std::getenv("BQ55_QKV_MIGRATION_MODE"))
      if (value[0] != '\0') g_bq55_qkv_migration_mode = value;
    Require(g_bq55_qkv_migration_mode == "OFF" || g_bq55_qkv_migration_mode == "E0" ||
                g_bq55_qkv_migration_mode == "E1",
            "BQ55_QKV_MIGRATION_MODE must be OFF, E0 or E1");
    ParseQ55FfnLinearPolicy(std::getenv("BQ55_FFN_LINEAR_POLICY"));
    const char* q58_split_k_env = std::getenv("QWEN_PREFILL_SPLIT_K");
    const std::string q58_split_k = q58_split_k_env ? q58_split_k_env : "0";
    Require(q58_split_k == "0" || q58_split_k == "1", "QWEN_PREFILL_SPLIT_K must be 0 or 1");
    if (q58_split_k == "1") {
      const char* replace = std::getenv("BQ56_FFN_REPLACE_PARENTS");
      Require(replace && std::string(replace) == "1" && g_bq55_ffn_routes.size() == 72,
              "QWEN_PREFILL_SPLIT_K=1 requires explicit 72-projection R348 replacement policy");
      for (int layer = 0; layer < 24; ++layer) for (const char* projection : {"GATE", "UP", "DOWN"}) {
        const std::string id = "L" + std::to_string(layer) + "_FFN_" + projection;
        const auto it = g_bq55_ffn_routes.find(id);
        Require(it != g_bq55_ffn_routes.end() && it->second.first == "N_SPLIT" && it->second.second == "N_SPLIT",
                "QWEN_PREFILL_SPLIT_K conflicts with noncanonical lower-level FFN policy: " + id);
      }
      for (int layer = 0; layer < 24; ++layer)
        g_bq55_ffn_routes.at("L" + std::to_string(layer) + "_FFN_DOWN").first = "SPLIT_K";
    } else {
      for (const auto& route : g_bq55_ffn_routes)
        Require(route.second.first != "SPLIT_K" && route.second.second != "SPLIT_K",
                "QWEN_PREFILL_SPLIT_K=0 conflicts with lower-level SPLIT_K policy: " + route.first);
    }
    if (const char* value = std::getenv("BQ54_GDN_CPU")) if (value[0] != '\0') g_bq54_gdn_cpu = value;
    if (const char* value = std::getenv("BQ54_QKV_SCOPE")) if (value[0] != '\0') g_bq54_qkv_scope = value;
    if (const char* value = std::getenv("BQ54_QKV_PHASE")) if (value[0] != '\0') g_bq54_qkv_phase = value;
    if (const char* value = std::getenv("BQ54_HEAD_MASK")) if (value[0] != '\0') g_bq54_head_mask = value;
    if (const char* value = std::getenv("BQ54_HEAD_DETAIL_ROOT"))
      if (value[0] != '\0') g_bq54_head_detail_root = value;
    if (const char* value = std::getenv("BQ54_HEAD_FIXTURE_ROOT"))
      if (value[0] != '\0') g_bq54_head_fixture_root = value;
    if (const char* value = std::getenv("BQ55_EVENT_ID")) {
      if (value[0] != '\0') g_bq54_event_id = value;
    } else if (const char* old_value = std::getenv("BQ54R_EVENT_ID")) {
      if (old_value[0] != '\0') g_bq54_event_id = old_value;
    }
    Require(!g_bq62_fault || (g_bq54_mode=="AUDIT" && mode=="q5-sequence"), "BQ622 fault requires q5-sequence AUDIT");
    Require(!bq622::repeat_audit || (g_bq54_mode=="AUDIT" && mode=="q5-sequence" && !g_bq62_fault), "BQ623 repeat audit requires q5-sequence AUDIT without fault");
    if (g_bq54_mode != "OFF" && !g_bq54_event_id.empty())
      Require(g_bq54_event_id.find("BQ57-") == 0,
              "Q5-7 model events must use the BQ57- event prefix");
    if (const char* value = std::getenv("BQ55_CAPTURE_HEAD_FIXTURES")) {
      Require(std::string(value) == "0" || std::string(value) == "1",
              "BQ55_CAPTURE_HEAD_FIXTURES must be 0 or 1");
      g_bq55_capture_head_fixtures = std::string(value) == "1";
    }
    if (const char* value = std::getenv("BQ55_CAPTURE_FFN_FIXTURES")) {
      Require(std::string(value) == "0" || std::string(value) == "1",
              "BQ55_CAPTURE_FFN_FIXTURES must be 0 or 1");
      g_bq55_capture_ffn_fixtures = std::string(value) == "1";
    }
    Require(g_bq54_mode == "OFF" || g_bq54_mode == "BENCH" || g_bq54_mode == "AUDIT" ||
                g_bq54_mode == "CPU_FAULT" || g_bq54_mode == "QKV_LOCAL" ||
                g_bq54_mode == "FFN_LOCAL" ||
                g_bq54_mode == "HEAD_DETAIL" || g_bq54_mode == "HEAD_COMPARE" ||
                g_bq54_mode == "HEAD_REPLAY" ||
                g_bq54_mode == "LINEAR_FAULT",
            "BQ54_MODE is outside the frozen finite set");
    Require(g_bq54_gdn_cpu == "ORIGINAL" || g_bq54_gdn_cpu == "HEADS4",
            "BQ54_GDN_CPU must be ORIGINAL or HEADS4");
    Require(g_bq54_qkv_scope == "OFF" || g_bq54_qkv_scope == "L0" ||
                g_bq54_qkv_scope == "ALL18",
            "BQ54_QKV_SCOPE must be OFF, L0 or ALL18");
    Require(g_bq54_qkv_phase == "NONE" || g_bq54_qkv_phase == "P_ONLY" ||
                g_bq54_qkv_phase == "D_ONLY" || g_bq54_qkv_phase == "PD",
            "BQ54_QKV_PHASE is outside the frozen finite set");
    Require(g_bq54_head_mask == "LEGACY" || g_bq54_head_mask == "CORE0" ||
                g_bq54_head_mask == "THREE",
            "BQ54_HEAD_MASK must be LEGACY, CORE0 or THREE");
    const bool qkv_off = g_bq54_qkv_scope == "OFF" && g_bq54_qkv_phase == "NONE";
    const bool qkv_on = (g_bq54_qkv_scope == "L0" || g_bq54_qkv_scope == "ALL18") &&
        g_bq54_qkv_phase != "NONE";
    const bool cpu_heads = g_bq54_gdn_cpu == "HEADS4";
    const bool head_three = g_bq54_head_mask == "THREE";
    if (!g_bq55_ffn_routes.empty())
      Require((g_bq54_mode == "AUDIT" || g_bq54_mode == "BENCH" ||
               (g_bq54_mode == "LINEAR_FAULT" && mode == "q56-ffn-fault") ||
               (g_bq54_mode == "QKV_LOCAL" && mode == "qkv-local" && std::getenv("BQ58_PACK_LOCAL_ROOT") && std::getenv("BQ58_PACK_LOCAL_CANDIDATE"))) && cpu_heads && qkv_off &&
                  g_bq55_qkv_migration_mode == "E1" && !head_three &&
                  g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first,
              "Q5-5 FFN route policy requires AUDIT/BENCH on accepted X with Graph-first/domain1/LEGACY head");
    bool valid_strategy = true;
    if (g_bq54_mode == "QKV_LOCAL")
      valid_strategy = ((!cpu_heads && g_bq54_qkv_scope == "L0" &&
          g_bq54_qkv_phase == "PD" && g_bq55_qkv_migration_mode == "OFF") ||
          (cpu_heads && qkv_off && g_bq55_qkv_migration_mode == "E1")) && !head_three;
    else if (g_bq54_mode == "LINEAR_FAULT")
      valid_strategy = cpu_heads && qkv_off && g_bq55_qkv_migration_mode == "E1" && !head_three;
    else if (g_bq54_mode == "FFN_LOCAL")
      valid_strategy = cpu_heads && qkv_off && g_bq55_qkv_migration_mode == "E1" && !head_three;
    else if (g_bq54_mode == "CPU_FAULT")
      valid_strategy = cpu_heads && qkv_off && !head_three;
    else if (g_bq54_mode == "HEAD_DETAIL")
      valid_strategy = !cpu_heads && qkv_off && head_three;
    else if (g_bq54_mode == "HEAD_COMPARE")
      valid_strategy = !cpu_heads && qkv_off;
    else if (g_bq54_mode == "HEAD_REPLAY")
      valid_strategy = qkv_off && (g_bq55_qkv_migration_mode == "OFF" ||
          g_bq55_qkv_migration_mode == "E0" || g_bq55_qkv_migration_mode == "E1");
    else if (g_bq54_mode == "AUDIT" || g_bq54_mode == "BENCH") {
      const int optimization_count = static_cast<int>(cpu_heads) +
          static_cast<int>(qkv_on) + static_cast<int>(head_three);
      const bool plain = !cpu_heads && qkv_off && !head_three;
      valid_strategy = (plain || optimization_count >= 1) && (qkv_off || qkv_on);
    }
    Require(valid_strategy, "BQ54 mode and CPU/qkv/head strategy tuple is outside the frozen finite set");
    if (g_bq54_mode != "OFF") {
      Require(g_bq413_head_backend == "GRAPH" && g_bq413_initfix_block_domain == 1 &&
                  g_bq413_initfix_graph_first,
              "Q5-4 requires the accepted Graph-first/domain1 baseline");
      if (const char* policy = std::getenv("BQ51_CHECK_POLICY")) g_bq51_check_policy = policy;
      Require(g_bq51_check_policy == "C2_LEAN_TIGHT",
              "Q5-4 holds the accepted C2_LEAN_TIGHT capacity policy");
    }
    g_bq51_mode_active = mode == "q5-once" || mode == "q5-audit-once" ||
        mode == "q5-profile-once" || mode == "q5-sequence" || mode == "cpu-fault" ||
        mode == "q5-linear-fault" || mode == "q56-ffn-fault";
    g_bq51_audit_mode = mode == "q5-audit-once";
    if (g_bq51_mode_active) {
      const char* check_policy = std::getenv("BQ51_CHECK_POLICY");
      const char* stop_policy = std::getenv("BQ51_STOP_POLICY");
      Require(check_policy != nullptr && stop_policy != nullptr,
              "Q5-1 requires explicit check and stop policy environment values");
      g_bq51_check_policy = check_policy;
      g_bq51_stop_policy = stop_policy;
      Require(g_bq51_check_policy == "C0_REFERENCE" || g_bq51_check_policy == "C1_LEAN" ||
                  g_bq51_check_policy == "C2_LEAN_TIGHT",
              "BQ51_CHECK_POLICY must be C0_REFERENCE, C1_LEAN, or C2_LEAN_TIGHT");
      Require(g_bq51_stop_policy == "NATURAL" || g_bq51_stop_policy == "CAP_ONLY",
              "BQ51_STOP_POLICY must be NATURAL or CAP_ONLY");
      Require(route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH" &&
                  g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first,
              "Q5-1 mode must retain the accepted Graph-head F2 resource order");
      Require(std::getenv("BQ4_CAPTURE_ARTIFACTS") && std::string(std::getenv("BQ4_CAPTURE_ARTIFACTS")) == "0" &&
                  std::getenv("BQ4_RESOURCE_TRACE") && std::string(std::getenv("BQ4_RESOURCE_TRACE")) == "0" &&
                  std::getenv("BQ412_COMPONENT_TIMING") && std::string(std::getenv("BQ412_COMPONENT_TIMING")) == "0" &&
                  std::getenv("BQ413_CAPTURE_HEAD_FIXTURES") && std::string(std::getenv("BQ413_CAPTURE_HEAD_FIXTURES")) == "0",
              "Q5-1 requires capture, resource trace, component timing, and head fixtures explicitly disabled");
    }
    if (g_bq55_capture_head_fixtures)
      Require((mode == "q5-sequence" || mode == "q5-once") && g_bq51_mode_active &&
                  g_bq54_mode == "AUDIT" && g_bq413_head_backend == "GRAPH" &&
                  route == "H24_GREEDY_MM" &&
                  std::getenv("BQ4_CAPTURE_ARTIFACTS") &&
                  std::string(std::getenv("BQ4_CAPTURE_ARTIFACTS")) == "0" &&
                  g_bq54_event_id.find("BQ57-") == 0,
              "Q5-5 head fixture capture requires an isolated BQ55 H24 Graph AUDIT request");
    const char* q56_capture_all = std::getenv("BQ56_ALL_FFN_CAPTURE");
    if (q56_capture_all && std::string(q56_capture_all) == "1")
      Require(g_bq55_capture_ffn_fixtures && mode == "q5-sequence" && g_bq54_mode == "AUDIT" &&
                  g_bq55_ffn_routes.empty() && g_bq55_qkv_migration_mode == "E1" &&
                  g_bq54_gdn_cpu == "HEADS4" && g_bq54_head_mask == "LEGACY" &&
                  std::getenv("BQ56_INPUT_ROOT"),
              "BQ56 all-layer fixture capture requires the B204 AUDIT configuration");
    if (g_bq55_capture_ffn_fixtures)
      Require((mode == "q5-once" || mode == "q5-sequence") && g_bq51_mode_active &&
                  g_bq54_mode == "AUDIT" && g_bq413_head_backend == "GRAPH" &&
                  route == "H24_GREEDY_MM" &&
                  std::getenv("BQ4_CAPTURE_ARTIFACTS") &&
                  std::string(std::getenv("BQ4_CAPTURE_ARTIFACTS")) == "0" &&
                  g_bq54_event_id.find("BQ57-") == 0,
              "Q5-5 FFN fixture capture requires an isolated BQ55 H24 Graph AUDIT request");
    if (g_bq413_capture_head_fixtures)
      Require(capture_artifacts != nullptr && std::string(capture_artifacts) == "0" &&
                  g_bq413_head_backend == "CPU" && route == "H24_GREEDY_MM" && mode == "normal",
              "BQ413 head fixtures require BQ4_CAPTURE_ARTIFACTS=0, CPU head, H24_GREEDY_MM and normal mode");
    if (const char* context_policy = std::getenv("BQ411_H24_CONTEXT_POLICY")) {
      if (context_policy[0] != '\0') g_h24_matmul_context_policy = context_policy;
    }
    Require(g_h24_matmul_context_policy == "resident-per-projection" ||
                g_h24_matmul_context_policy == "shared-shape-bank",
            "BQ411_H24_CONTEXT_POLICY must be resident-per-projection or shared-shape-bank");
    if (g_bq54_mode != "OFF")
      Require(g_h24_matmul_context_policy == "resident-per-projection",
              "Q5-4 retains 150 resident-per-projection MatMul contexts");
    if (g_fault_matmul_map_after > 0)
      Require(mode == "init-only" && route == "H24_MM" &&
                  g_h24_matmul_context_policy == "resident-per-projection" &&
                  g_fault_matmul_map_after == 1 && g_fault_matmul_context_after == 0 && g_fault_point.empty(),
              "BQ4_FAULT_MATMUL_MAP_AFTER is restricted to init-only H24_MM resident-per-projection after one context");
    if (const char* sample_role = std::getenv("BQ48_SAMPLE_ROLE"))
      if (sample_role[0] != '\0') g_sample_role = sample_role;
    const std::size_t timing_round = argc >= 7 ? static_cast<std::size_t>(std::stoul(argv[6])) : 0;
    const char* resource_policy = argc >= 8 ? argv[7] : std::getenv("BQ43_RESOURCE_POLICY");
    if (resource_policy) g_resource_policy = resource_policy;
    Require(g_resource_policy == "resident" || g_resource_policy == "phase-switch",
            "BQ43_RESOURCE_POLICY must be resident or phase-switch");
    if (mode == "timing" || mode == "bench-check" || mode == "profile-lite" || mode == "profile-lite-replay" ||
        mode == "q5-once" || mode == "q5-sequence" || mode == "q5-audit-once" || mode == "q5-profile-once")
      g_capture_artifacts = false;
    if (mode == "cpu-fault" || mode == "q5-linear-fault" || mode == "q56-ffn-fault") g_capture_artifacts = false;
    const bool q54_diagnostic_sequence = mode == "q5-sequence" &&
        (g_bq54_mode == "AUDIT" || g_bq54_mode == "HEAD_DETAIL");
    g_timing_fastpath = (mode == "timing" || mode == "bench-check" || mode == "q5-once" ||
        mode == "q5-sequence" || mode == "cpu-fault" || mode == "q5-linear-fault" ||
        mode == "head-replay") && !q54_diagnostic_sequence;
    // Keep one committed-state fingerprint in both the semantic control and
    // formal timing reports. Snapshot serialization runs after each request's
    // measured timing boundaries; it does not add token JSON or SDK profiling.
    g_state_probe_enabled = mode == "bench-check" || mode == "timing" || g_bq51_mode_active;
    g_profile_lite = (mode == "profile-lite" || mode == "profile-lite-replay" ||
                      mode == "q5-audit-once" || mode == "q5-profile-once");
    g_collect_profile = (mode == "profile-lite" || mode == "profile-lite-replay" || mode == "profile-detail" ||
                         mode == "q5-profile-once");
    g_collect_sdk_profile = (mode == "profile-detail" || g_bq54_mode == "HEAD_DETAIL" ||
                             g_bq54_mode == "HEAD_COMPARE");
    if (mode == "timing" || mode == "bench-check" || mode == "q5-once" ||
        mode == "q5-sequence" || mode == "cpu-fault" || mode == "q5-linear-fault") {
      const char* component_timing = std::getenv("BQ412_COMPONENT_TIMING");
      const char* resource_trace = std::getenv("BQ4_RESOURCE_TRACE");
      const char* capture_env = std::getenv("BQ4_CAPTURE_ARTIFACTS");
      Require(component_timing != nullptr && std::string(component_timing) == "0",
              "formal fastpath requires explicit BQ412_COMPONENT_TIMING=0 before engine initialization");
      Require(resource_trace != nullptr && std::string(resource_trace) == "0",
              "formal fastpath requires explicit BQ4_RESOURCE_TRACE=0");
      Require(capture_env != nullptr && std::string(capture_env) == "0",
              "formal fastpath requires explicit BQ4_CAPTURE_ARTIFACTS=0");
    }
    g_graph_destroy_records.reserve(128);
    g_app_fd_baseline = CountFds();
    g_fd_inventory_process_start = FdInventoryJson();
    g_runtime_sha = adapter::sha256_file(RuntimeVersion());
    // sha256_file shells out to sha256sum, so /proc/self/exe would resolve to
    // that child process. Hash the still-running parent executable explicitly.
    g_binary_sha = adapter::sha256_file("/proc/" + std::to_string(getpid()) + "/exe");
    if (mode == "q57-k-local" && route == "BQ57_K_LOCAL") {
      const std::string report=RunQ57KLocal(input_root,output_root);
      WriteText(output_root+"/route_report.json",report+"\n");
      std::cout<<"BQ57_K_LOCAL status=COMPLETE\n";return 0;
    }
    if (mode == "head-probe") {
      Require(route == "BQ413_HEAD_PROBE" && argc == 7,
              "head-probe usage: <graph-package-root> <input-root> <output-root> BQ413_HEAD_PROBE head-probe <process-index>");
      const std::size_t process_index = static_cast<std::size_t>(std::stoul(argv[6]));
      const std::string report = RunHeadProbe(package_root, input_root, output_root, process_index);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ413_HEAD_ONLY_PROBE status=PASS process=" << process_index << "\n";
      return 0;
    }
    if (mode == "head-replay" && route == "BQ55_HEAD_ONLY") {
      Require(g_bq54_mode == "HEAD_REPLAY" && g_bq413_head_backend == "GRAPH" &&
                  g_bq413_initfix_block_domain == 1 && g_bq413_initfix_graph_first,
              "Q5-5 H0 replay requires the accepted Graph-only resource strategy");
      const char* fixture_root = std::getenv("BQ54_HEAD_FIXTURE_ROOT");
      Require(fixture_root != nullptr && fixture_root[0] != '\0',
              "Q5-5 H0 replay requires BQ54_HEAD_FIXTURE_ROOT");
      const std::string report = RunQ55HeadOnlyReplay(package_root, fixture_root, output_root);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ55_HEAD_ONLY_REPLAY status=COMPLETE mask=" << g_bq54_head_mask << "\n";
      return 0;
    }
    if (mode == "head-matmul-probe") {
      Require(route == "BQ413_HEAD_MATMUL_PROBE" && argc == 7,
              "head-matmul-probe usage: <package-root> <input-root> <output-root> BQ413_HEAD_MATMUL_PROBE head-matmul-probe <process-index>");
      const std::size_t process_index = static_cast<std::size_t>(std::stoul(argv[6]));
      const std::string report = RunMatmulHeadProbe(input_root, output_root, process_index);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ413_HEAD_MATMUL_ONLY_PROBE status=PASS process=" << process_index << "\n";
      return 0;
    }
    if (mode == "head-matmul-query") {
      Require(route == "BQ413_HEAD_MATMUL_QUERY" && argc == 7 && std::string(argv[6]) == "0",
              "head-matmul-query usage: <package-root> <input-root> <output-root> BQ413_HEAD_MATMUL_QUERY head-matmul-query 0");
      const std::string report = RunMatmulHeadWidthQuery(output_root);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ413_HEAD_MATMUL_WIDTH_QUERY status=RECORDED\n";
      return 0;
    }
    const bool is_single_block_route = route == "S0" || route == "S3" || route == "S01" ||
                                       route == "S03" || route == "S04" || route == "D0MM" ||
                                       route == "D0D04" || route == "D0B1" || route == "D0B1AUDIT" || route == "P0MM" ||
                                       route == "P0MM-CONTROL" ||
                                       route == "P0D04" || route == "P0B1" || route == "P0C1SCAN" || route == "P0C1ROWCAT" || route == "GDN0_C1_LOCAL" || route == "C1RESOURCE" ||
                                       route == "FAGM" || route == "FAGM-AUDIT" || route == "R4MREBUILD" ||
                                       route == "H8REBUILD" || route == "H12REBUILD_MM" ||
                                       route == "H12REBUILD_MIX" || route == "H24REBUILD_MM" ||
                                       route == "H24REBUILD_MIX" || route == "H24_GREEDYREBUILD_MM" ||
                                       route == "H24_GREEDYREBUILD_MIX";
    const bool is_fa_causality_route = route == "FA11_CAUSALITY" || route == "FA15_CAUSALITY" ||
                                       route == "FA19_CAUSALITY" || route == "FA23_CAUSALITY";
    const bool is_q48_gdn_c1_route = route == "P0SCAN" || route == "P0SCAN-AUDIT";
    Require(IsKnownQ4_2Route(route) || is_single_block_route || is_q48_gdn_c1_route ||
                is_fa_causality_route || (mode == "head-replay" && route == "BQ55_HEAD_ONLY"),
            "unknown B-Q4-8 route");
    if (const char* pack_mode = std::getenv("BQ48_GDN_PACK_MODE")) g_gdn_pack_mode = pack_mode;
    Require(g_gdn_pack_mode == "LEGACY" || g_gdn_pack_mode == "REUSE" || g_gdn_pack_mode == "FUSED",
            "BQ48_GDN_PACK_MODE must be LEGACY, REUSE or FUSED");
    MakeDir(output_root);
    if (is_fa_causality_route) {
      Require(mode == "causality" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "FA causal qualification requires causality mode and no external fault injection");
      const std::size_t layer = route == "FA11_CAUSALITY" ? 11 : route == "FA15_CAUSALITY" ? 15 :
                                route == "FA19_CAUSALITY" ? 19 : 23;
      const std::string report = RunFaBoardCausality(package_root, input_root, output_root, layer);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ411_FA_BOARD_CAUSALITY status=PASS layer=" << layer << "\n";
      return 0;
    }
    if (route == "D01" || route == "D02" || route == "D04") {
      Require(mode == "normal" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "GDN Prefill diagnostic qualification requires normal mode with fault=none");
      const std::string report = RunD01GdnPrefillDecode(package_root, input_root, output_root, route);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ42_GDN_PREFILL_DIAGNOSTIC status=COMPLETE route=" << route << " mode=normal\n";
      return 0;
    }
    if (route == "D0MM" || route == "D0D04" || route == "D0B1") {
      Require(argc == 9, "BQ46 Decode-only routes require the explicit MatMul P25 seed directory");
      const std::string seed_root(argv[8]);
      Require((mode == "normal" || mode == "qualify" || mode == "profile-lite" ||
               mode == "profile-lite-replay" || mode == "profile-detail" || mode == "timing") &&
              g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "Decode-only route requires a supported no-fault mode");
      double engine_load_ms = 0.0;
      std::vector<std::unique_ptr<MatmulEngine>> engines;
      MatmulEngine* engine = nullptr;
      if (route == "D0MM") {
        engines = PrepareMatmulEngines(input_root, 0, &engine_load_ms);
        engine = engines[0].get();
      }
      const std::string report = mode == "profile-lite-replay" ?
          RunGdn0DecodeSameStateReplay(package_root, input_root, seed_root, output_root,
              route, mode, engine, engine_load_ms) :
          RunGdn0DecodeOnlyRepeated(package_root, input_root, seed_root,
              output_root, route, mode, engine, engine_load_ms);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ46_GDN0_DECODE_ONLY status=COMPLETE route=" << route << " mode=" << mode << "\n";
      return 0;
    }
    if (route == "D0B1AUDIT") {
      Require(argc == 9 && mode == "audit" && g_fault_point.empty() &&
              g_fault_matmul_context_after == 0,
              "D0B1AUDIT requires audit mode, explicit MatMul P25 seed, and no external fault");
      const std::string seed_root(argv[8]);
      const std::string report = RunGdn0PackTransactionAudit(package_root, input_root,
          seed_root, output_root);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ48_GDN_B1_PACK_TRANSACTION_AUDIT status=COMPLETE pack="
                << g_gdn_pack_mode << "\n";
      return 0;
    }
    if (route == "P0MM" || route == "P0MM-CONTROL" || route == "P0D04" || route == "P0B1" || route == "P0C1SCAN" || route == "P0C1ROWCAT") {
      Require((mode == "qualify" || mode == "timing" || mode == "profile-lite" || mode == "profile-detail") &&
              g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "GDN0 Prefill-only qualification/timing/profile requires fault=none");
      double engine_load_ms = 0.0;
      std::vector<std::unique_ptr<MatmulEngine>> engines;
      MatmulEngine* engine = nullptr;
      if (route == "P0MM" || route == "P0MM-CONTROL") {
        engines = PrepareMatmulEngines(input_root, 0, &engine_load_ms);
        engine = engines[0].get();
      }
      const std::string report = RunGdn0PrefillOnlyRepeated(package_root, input_root,
          output_root, route, mode, engine, engine_load_ms);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ46_GDN0_PREFILL_ONLY status=COMPLETE route=" << route << " mode=" << mode << "\n";
      return 0;
    }
    if (route == "GDN0_C1_LOCAL") {
      Require(mode == "local" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "C1 ROW_CAT local boundary route requires local mode with external faults disabled");
      const std::string report = RunC1RowCatLocalBoard(package_root, input_root, output_root);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ411_C1_LOCAL status=COMPLETE\n";
      return 0;
    }
    if (route == "FAGM") {
      Require((mode == "normal" || mode == "profile-lite" || mode == "timing") &&
              g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "FA Graph-P/MatMul-D route requires a no-fault normal/profile-lite/timing mode");
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), 3, &engine_load_ms);
      const std::string report = RunFaGraphPrefillToMatmulDecodeRepeated(package_root, input_root,
          output_root, mode, engines[3].get(), engine_load_ms);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ47_FA_GRAPH_P_MATMUL_D status=COMPLETE mode=" << mode << "\n";
      return 0;
    }
    if (route == "FAGM-AUDIT") {
      Require(mode == "audit" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "FA Graph-P/MatMul-D transaction audit requires audit mode with external fault=none");
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), 3, &engine_load_ms);
      const std::string report = RunFaGraphPrefillToMatmulDecodeAudit(package_root, input_root,
          output_root, engines[3].get());
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ47_FA_GRAPH_P_MATMUL_D_AUDIT status=COMPLETE\n";
      return 0;
    }
    if (route == "P0SCAN") {
      Require((mode == "normal" || mode == "profile-lite" || mode == "timing") &&
              g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "GDN C1 P/D qualification requires a supported no-fault mode");
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), 0, &engine_load_ms);
      const std::string report = RunGdnScanPrefillToMatmulDecode(package_root, input_root,
          output_root, mode, engines[0].get(), engine_load_ms);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ48_GDN_C1_GRAPH_P_MATMUL_D status=COMPLETE mode=" << mode << "\n";
      return 0;
    }
    if (route == "P0SCAN-AUDIT") {
      Require(mode == "audit" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "GDN C1 P/D audit requires audit mode with external fault=none");
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), 0, &engine_load_ms);
      const std::string report = RunGdnScanPrefillToMatmulDecodeAudit(package_root, input_root,
          output_root, engines[0].get());
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ48_GDN_C1_GRAPH_P_MATMUL_D_AUDIT status=COMPLETE\n";
      return 0;
    }
    if (route == "R4MREBUILD") {
      Require(mode == "rebuild" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "R4MREBUILD requires rebuild mode with fault=none");
      const std::size_t fd_before = CountFds();
      MakeDir(output_root + "/generation1");
      MakeDir(output_root + "/generation2");
      const std::string first = RunQ4_2Route(package_root, input_root, output_root + "/generation1",
                                              "R4M", "qualify", 0);
      WriteText(output_root + "/generation1/route_report.json", first + "\n");
      const std::size_t fd_after_generation1 = CountFds();
      const std::string second = RunQ4_2Route(package_root, input_root, output_root + "/generation2",
                                               "R4M", "qualify", 0);
      WriteText(output_root + "/generation2/route_report.json", second + "\n");
      const std::size_t fd_after_generation2 = CountFds();
      Require(first.find("H4_ROUTE_P25_CONTINUOUS_D4_COMPLETE") != std::string::npos &&
              second.find("H4_ROUTE_P25_CONTINUOUS_D4_COMPLETE") != std::string::npos,
              "one legal H4 request did not complete in both Engine generations");
      std::ostringstream rebuild;
      rebuild << "{\"schema\":\"BQ411_H4_RESOURCE_REBUILD_V01\",\"status\":\"TWO_GENERATIONS_COMPLETED\""
              << ",\"route\":\"R4M\",\"mode\":\"qualify\",\"sample_role\":" << Quote(g_sample_role)
              << ",\"same_process_two_engine_generations\":true,\"fd_count\":{\"before\":" << fd_before
              << ",\"after_generation1\":" << fd_after_generation1 << ",\"after_generation2\":" << fd_after_generation2 << '}'
              << ",\"generation1_report\":" << first << ",\"generation2_report\":" << second << '}';
      WriteText(output_root + "/route_report.json", rebuild.str() + "\n");
      std::cout << "BQ411_H4_RESOURCE_REBUILD status=COMPLETE generations=2 route=R4M\n";
      return 0;
    }
    if (route == "H8REBUILD") {
      Require(mode == "rebuild" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "H8REBUILD requires rebuild mode with fault=none");
      const std::size_t fd_before = CountFds();
      MakeDir(output_root + "/generation1");
      MakeDir(output_root + "/generation2");
      const std::string first = RunQ4_2Route(package_root, input_root, output_root + "/generation1",
                                              "H8_GMASK", "qualify", 0);
      WriteText(output_root + "/generation1/route_report.json", first + "\n");
      const std::size_t fd_after_generation1 = CountFds();
      const std::string second = RunQ4_2Route(package_root, input_root, output_root + "/generation2",
                                               "H8_GMASK", "qualify", 0);
      WriteText(output_root + "/generation2/route_report.json", second + "\n");
      const std::size_t fd_after_generation2 = CountFds();
      Require(first.find("H8_ROUTE_P25_CONTINUOUS_D4_COMPLETE") != std::string::npos &&
              second.find("H8_ROUTE_P25_CONTINUOUS_D4_COMPLETE") != std::string::npos,
              "legal H8 request did not complete in both Engine generations");
      std::vector<std::string> tensor_files;
      for (std::size_t layer : g_active_layers) {
        tensor_files.push_back("P_layer_" + std::to_string(layer) + "_hidden.f32le.bin");
      }
      tensor_files.push_back("P_final_hidden.f32le.bin");
      for (std::size_t position = 25; position <= 28; ++position)
        tensor_files.push_back("D" + std::to_string(position) + "_final_hidden.f32le.bin");
      for (std::size_t position = 25; position <= 29; ++position) {
        for (std::size_t layer : g_active_layers) {
          const std::string prefix = "state_position_" + std::to_string(position) + "/L" +
                                     std::to_string(layer) + "/";
          if (IsGdnLayer(layer)) {
            tensor_files.push_back(prefix + "conv.f32le.bin");
            tensor_files.push_back(prefix + "recurrent.f32le.bin");
          } else {
            tensor_files.push_back(prefix + "key_capacity.f32le.bin");
            tensor_files.push_back(prefix + "value_capacity.f32le.bin");
          }
        }
      }
      bool generation_tensors_bitwise_equal = true;
      for (const std::string& relative : tensor_files) {
        const std::string first_path = output_root + "/generation1/request_00/" + relative;
        const std::string second_path = output_root + "/generation2/request_00/" + relative;
        generation_tensors_bitwise_equal = generation_tensors_bitwise_equal &&
            ExactVector(ReadBytes(first_path), ReadBytes(second_path));
      }
      Require(generation_tensors_bitwise_equal,
              "H8 data tensors or committed states changed across Engine generations");
      std::ostringstream rebuild;
      rebuild << "{\"schema\":\"BQ411_H8_RESOURCE_REBUILD_V01\",\"status\":\"TWO_GENERATIONS_COMPLETED\""
              << ",\"route\":\"H8_GMASK\",\"mode\":\"qualify\",\"sample_role\":" << Quote(g_sample_role)
              << ",\"same_process_two_engine_generations\":true,\"generation1_to_generation2_tensor_and_state_files_bitwise_equal\":true"
              << ",\"compared_tensor_and_state_file_count\":" << tensor_files.size()
              << ",\"fd_count\":{\"before\":" << fd_before
              << ",\"after_generation1\":" << fd_after_generation1
              << ",\"after_generation2\":" << fd_after_generation2 << '}'
              << ",\"generation1_report\":" << first << ",\"generation2_report\":" << second << '}';
      WriteText(output_root + "/route_report.json", rebuild.str() + "\n");
      std::cout << "BQ411_H8_RESOURCE_REBUILD status=COMPLETE generations=2 tensor_files="
                << tensor_files.size() << "\n";
      return 0;
    }
    if (route == "H12REBUILD_MM" || route == "H12REBUILD_MIX") {
      Require(mode == "rebuild" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "H12REBUILD requires rebuild mode with fault=none");
      const std::string base_route = route == "H12REBUILD_MM" ? "H12_MM" : "H12_MIX";
      const std::size_t fd_before = CountFds();
      std::vector<std::string> generation_reports;
      std::vector<std::size_t> fd_counts{fd_before};
      for (std::size_t generation = 1; generation <= 2; ++generation) {
        const std::string generation_root = output_root + "/generation" + std::to_string(generation);
        MakeDir(generation_root);
        const std::string child = RunQ4_2Route(package_root, input_root, generation_root,
                                               base_route, "qualify", 0);
        WriteText(generation_root + "/route_report.json", child + "\n");
        Require(child.find("H12_ROUTE_P25_CONTINUOUS_D32_COMPLETE") != std::string::npos,
                "H12 Engine generation did not finish P25 plus continuous D32: " + base_route);
        Require(child.find("\"final_position\":57") != std::string::npos &&
                child.find("\"decode_steps\":32") != std::string::npos,
                "H12 Engine generation did not reach state length 57 after D25-D56: " + base_route);
        generation_reports.push_back(child);
        fd_counts.push_back(CountFds());
      }

      std::vector<std::string> tensors;
      for (std::size_t layer = 0; layer < 12; ++layer)
        tensors.push_back("P_layer_" + std::to_string(layer) + "_hidden.f32le.bin");
      tensors.push_back("P_final_hidden.f32le.bin");
      for (std::size_t position = 25; position <= 56; ++position)
        tensors.push_back("D" + std::to_string(position) + "_final_hidden.f32le.bin");
      const std::vector<std::size_t> state_positions{25, 26, 29, 33, 41, 57};
      for (std::size_t position : state_positions) {
        for (std::size_t layer = 0; layer < 12; ++layer) {
          const std::string prefix = "state_position_" + std::to_string(position) + "/L" +
                                     std::to_string(layer) + "/";
          if (IsGdnLayer(layer)) {
            tensors.push_back(prefix + "conv.f32le.bin");
            tensors.push_back(prefix + "recurrent.f32le.bin");
          } else {
            tensors.push_back(prefix + "key_capacity.f32le.bin");
            tensors.push_back(prefix + "value_capacity.f32le.bin");
          }
        }
      }
      bool generation_tensors_bitwise_equal = true;
      for (const std::string& relative : tensors) {
        const std::string first_path = output_root + "/generation1/request_00/" + relative;
        const std::string second_path = output_root + "/generation2/request_00/" + relative;
        generation_tensors_bitwise_equal = generation_tensors_bitwise_equal &&
            ExactVector(ReadBytes(first_path), ReadBytes(second_path));
      }
      Require(generation_tensors_bitwise_equal,
              "H12 outputs or committed states changed across Engine generations");
      auto read_count = [](const std::string& text, const std::string& key) -> std::size_t {
        const std::string needle = "\"" + key + "\":";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H12 generation report is missing " + key);
        const char* begin = text.c_str() + at + needle.size();
        char* end = nullptr;
        const unsigned long long value = std::strtoull(begin, &end, 10);
        Require(end != begin && value <= std::numeric_limits<std::size_t>::max(),
                "H12 generation report has malformed " + key);
        return static_cast<std::size_t>(value);
      };
      std::size_t all_matmul_contexts_closed = 0;
      std::size_t all_matmul_contexts_attempted = 0;
      std::size_t graph_destroy_successes = 0;
      std::size_t graph_destroy_attempts = 0;
      const std::size_t expected_graphs_per_generation = base_route == "H12_MIX" ? 3 : 0;
      for (std::size_t generation = 0; generation < generation_reports.size(); ++generation) {
        const std::string& child = generation_reports[generation];
        const std::size_t mm_attempted = read_count(child, "matmul_context_close_count");
        const std::size_t mm_succeeded = read_count(child, "matmul_context_close_success_count");
        const std::size_t graph_attempted = read_count(child, "graph_destroy_record_count");
        const std::size_t graph_succeeded = read_count(child, "graph_destroy_success_count");
        Require(mm_attempted == 75 && mm_succeeded == 75,
                "H12 Engine generation " + std::to_string(generation + 1) +
                    " must close exactly 75/75 MatMul contexts");
        Require(graph_attempted == expected_graphs_per_generation &&
                    graph_succeeded == expected_graphs_per_generation,
                "H12 Engine generation " + std::to_string(generation + 1) +
                    " has an unexpected per-generation Graph destroy count");
        all_matmul_contexts_attempted += mm_attempted;
        all_matmul_contexts_closed += mm_succeeded;
        graph_destroy_attempts += graph_attempted;
        graph_destroy_successes += graph_succeeded;
      }
      const bool fd_no_monotonic_growth = fd_counts[2] <= fd_counts[1];
      std::ostringstream rebuild;
      rebuild << "{\"schema\":\"BQ411_H12_RESOURCE_REBUILD_V01\",\"status\":\"TWO_GENERATIONS_COMPLETED\""
              << ",\"route\":" << Quote(base_route) << ",\"mode\":\"rebuild\",\"sample_role\":" << Quote(g_sample_role)
              << ",\"same_process_two_engine_generations\":true,\"generation1_to_generation2_hidden_and_state_bitwise_equal\":true"
              << ",\"compared_hidden_and_state_file_count\":" << tensors.size()
              << ",\"all_matmul_contexts_closed\":" << (all_matmul_contexts_closed == 150 ? "true" : "false")
              << ",\"matmul_context_close_attempt_count\":" << all_matmul_contexts_attempted
              << ",\"matmul_context_close_success_count\":" << all_matmul_contexts_closed
              << ",\"graph_destroy_attempt_count\":" << graph_destroy_attempts
              << ",\"graph_destroy_success_count\":" << graph_destroy_successes
              << ",\"fd_count\":{\"before\":" << fd_counts[0] << ",\"after_generation1\":" << fd_counts[1]
              << ",\"after_generation2\":" << fd_counts[2]
              << ",\"no_monotonic_growth_across_generations\":" << (fd_no_monotonic_growth ? "true" : "false") << '}'
              << ",\"generation1_report\":" << generation_reports[0]
              << ",\"generation2_report\":" << generation_reports[1] << '}';
      WriteText(output_root + "/route_report.json", rebuild.str() + "\n");
      std::cout << "BQ411_H12_RESOURCE_REBUILD status=COMPLETE route=" << base_route
                << " generations=2 compared_files=" << tensors.size() << "\n";
      return 0;
    }
    if (route == "H24_GREEDYREBUILD_MM" || route == "H24_GREEDYREBUILD_MIX") {
      Require(mode == "rebuild-greedy" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "H24 greedy rebuild requires rebuild-greedy mode with fault=none");
      const std::string base_route = route == "H24_GREEDYREBUILD_MM" ? "H24_GREEDY_MM" : "H24_GREEDY_MIX";
      const std::size_t fd_before = CountFds();
      std::vector<std::string> generation_reports;
      std::vector<std::size_t> fd_counts{fd_before};
      std::vector<std::size_t> generated_counts;
      std::vector<std::size_t> decode_counts;
      std::vector<std::size_t> final_positions;
      std::vector<std::size_t> prefill_counts;
      std::vector<std::string> token_arrays;
      std::vector<std::string> stop_reasons;
      auto read_integer = [](const std::string& text, const std::string& key) -> std::size_t {
        const std::string needle = "\"" + key + "\":";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H24 greedy generation report is missing " + key);
        const char* begin = text.c_str() + at + needle.size();
        char* end = nullptr;
        const unsigned long long value = std::strtoull(begin, &end, 10);
        Require(end != begin && value <= std::numeric_limits<std::size_t>::max(),
                "H24 greedy generation report has malformed " + key);
        return static_cast<std::size_t>(value);
      };
      auto read_string = [](const std::string& text, const std::string& key) -> std::string {
        const std::string needle = "\"" + key + "\":\"";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H24 greedy generation report is missing string " + key);
        const std::size_t begin = at + needle.size();
        const std::size_t end = text.find('"', begin);
        Require(end != std::string::npos, "H24 greedy generation report has unterminated " + key);
        return text.substr(begin, end - begin);
      };
      auto read_array = [](const std::string& text, const std::string& key) -> std::string {
        const std::string needle = "\"" + key + "\":[";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H24 greedy generation report is missing array " + key);
        const std::size_t begin = at + needle.size();
        const std::size_t end = text.find(']', begin);
        Require(end != std::string::npos, "H24 greedy generation report has unterminated array " + key);
        return text.substr(begin, end - begin);
      };
      for (std::size_t generation = 1; generation <= 2; ++generation) {
        const std::string generation_root = output_root + "/generation" + std::to_string(generation);
        MakeDir(generation_root);
        const std::string child = RunQ4_2Route(package_root, input_root, generation_root,
                                               base_route, "qualify", 0);
        WriteText(generation_root + "/route_report.json", child + "\n");
        const std::size_t generated_count = read_integer(child, "generated_token_count");
        const std::size_t decode_count = read_integer(child, "decode_steps_executed");
        const std::size_t final_position = read_integer(child, "final_position");
        const std::size_t prefill_count = read_integer(child, "prefill_tokens");
        const std::size_t configured_cap = read_integer(child, "greedy_new_token_cap");
        const std::string token_array = read_array(child, "generated_token_ids");
        const std::string stop_reason = read_string(child, "generation_stop_reason");
        Require(generated_count > 0 && generated_count <= configured_cap &&
                    decode_count + 1 == generated_count &&
                    final_position == prefill_count + decode_count &&
                    !stop_reason.empty() &&
                    child.find("\"generation_kind\":\"autonomous greedy; no fixed feedback consumed\"") !=
                        std::string::npos,
                "H24 Engine generation did not complete a valid autonomous Greedy request");
        generated_counts.push_back(generated_count);
        decode_counts.push_back(decode_count);
        final_positions.push_back(final_position);
        prefill_counts.push_back(prefill_count);
        token_arrays.push_back(token_array);
        stop_reasons.push_back(stop_reason);
        generation_reports.push_back(child);
        fd_counts.push_back(CountFds());
      }
      Require(generated_counts[0] == generated_counts[1] &&
                  decode_counts[0] == decode_counts[1] &&
                  final_positions[0] == final_positions[1] &&
                  prefill_counts[0] == prefill_counts[1] &&
                  token_arrays[0] == token_arrays[1] &&
                  stop_reasons[0] == stop_reasons[1],
              "H24 Engine generations produced different committed Greedy outputs or stop positions");
      std::vector<std::string> tensors;
      for (std::size_t layer = 0; layer < 24; ++layer)
        tensors.push_back("P_layer_" + std::to_string(layer) + "_hidden.f32le.bin");
      tensors.push_back("P_final_hidden.f32le.bin");
      for (std::size_t position = prefill_counts[0]; position < final_positions[0]; ++position)
        tensors.push_back("D" + std::to_string(position) + "_final_hidden.f32le.bin");
      std::set<std::size_t> state_positions{prefill_counts[0], prefill_counts[0] + 1,
          prefill_counts[0] + 4, prefill_counts[0] + 8, final_positions[0]};
      for (auto it = state_positions.begin(); it != state_positions.end();) {
        if (*it > final_positions[0]) it = state_positions.erase(it);
        else ++it;
      }
      for (std::size_t position : state_positions) {
        for (std::size_t layer = 0; layer < 24; ++layer) {
          const std::string prefix = "state_position_" + std::to_string(position) + "/L" +
                                     std::to_string(layer) + "/";
          if (IsGdnLayer(layer)) {
            tensors.push_back(prefix + "conv.f32le.bin");
            tensors.push_back(prefix + "recurrent.f32le.bin");
          } else {
            tensors.push_back(prefix + "key_capacity.f32le.bin");
            tensors.push_back(prefix + "value_capacity.f32le.bin");
          }
        }
      }
      bool generation_tensors_bitwise_equal = true;
      for (const std::string& relative : tensors) {
        const std::string first_path = output_root + "/generation1/request_00/" + relative;
        const std::string second_path = output_root + "/generation2/request_00/" + relative;
        generation_tensors_bitwise_equal = generation_tensors_bitwise_equal &&
            ExactVector(ReadBytes(first_path), ReadBytes(second_path));
      }
      Require(generation_tensors_bitwise_equal,
              "H24 Greedy outputs or representative states changed across Engine generations");
      auto read_count = [](const std::string& text, const std::string& key) -> std::size_t {
        const std::string needle = "\"" + key + "\":";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H24 greedy generation report is missing " + key);
        const char* begin = text.c_str() + at + needle.size();
        char* end = nullptr;
        const unsigned long long value = std::strtoull(begin, &end, 10);
        Require(end != begin && value <= std::numeric_limits<std::size_t>::max(),
                "H24 greedy generation report has malformed " + key);
        return static_cast<std::size_t>(value);
      };
      std::size_t matmul_close_attempts = 0;
      std::size_t matmul_close_successes = 0;
      std::size_t graph_destroy_attempts = 0;
      std::size_t graph_destroy_successes = 0;
      for (const std::string& child : generation_reports) {
        const std::size_t mm_attempts = read_count(child, "matmul_context_close_count");
        const std::size_t mm_successes = read_count(child, "matmul_context_close_success_count");
        const std::size_t graph_attempts = read_count(child, "graph_destroy_record_count");
        const std::size_t graph_successes = read_count(child, "graph_destroy_success_count");
        Require(mm_attempts == mm_successes && graph_attempts == graph_successes,
                "H24 Greedy Engine generation has an unmatched MatMul/Graph owner close");
        matmul_close_attempts += mm_attempts;
        matmul_close_successes += mm_successes;
        graph_destroy_attempts += graph_attempts;
        graph_destroy_successes += graph_successes;
      }
      const bool fd_no_monotonic_growth = fd_counts[2] <= fd_counts[1];
      std::ostringstream rebuild;
      rebuild << "{\"schema\":\"BQ412_H24_GREEDY_RESOURCE_REBUILD_V01\",\"status\":\"TWO_GENERATIONS_COMPLETED\""
              << ",\"route\":" << Quote(base_route) << ",\"mode\":\"rebuild-greedy\""
              << ",\"weight_strategy\":" << Quote(g_h24_matmul_context_policy)
              << ",\"same_process_two_engine_generations\":true"
              << ",\"generation1_to_generation2_greedy_ids_and_stop_reason_equal\":true"
              << ",\"generation1_to_generation2_representative_hidden_and_all_layer_state_files_bitwise_equal\":true"
              << ",\"compared_hidden_and_state_file_count\":" << tensors.size()
              << ",\"generated_token_count_each_generation\":" << generated_counts[0]
              << ",\"decode_steps_each_generation\":" << decode_counts[0]
              << ",\"final_position_each_generation\":" << final_positions[0]
              << ",\"stop_reason_each_generation\":" << Quote(stop_reasons[0])
              << ",\"matmul_context_close_attempt_count\":" << matmul_close_attempts
              << ",\"matmul_context_close_success_count\":" << matmul_close_successes
              << ",\"graph_destroy_attempt_count\":" << graph_destroy_attempts
              << ",\"graph_destroy_success_count\":" << graph_destroy_successes
              << ",\"fd_count\":{\"before\":" << fd_counts[0] << ",\"after_generation1\":" << fd_counts[1]
              << ",\"after_generation2\":" << fd_counts[2]
              << ",\"no_monotonic_growth_across_generations\":" << (fd_no_monotonic_growth ? "true" : "false") << '}'
              << ",\"generation1_report\":" << generation_reports[0]
              << ",\"generation2_report\":" << generation_reports[1] << '}';
      WriteText(output_root + "/route_report.json", rebuild.str() + "\n");
      std::cout << "BQ412_H24_GREEDY_RESOURCE_REBUILD status=COMPLETE route=" << base_route
                << " generations=2 compared_files=" << tensors.size() << "\n";
      return 0;
    }
    if (route == "H24REBUILD_MM" || route == "H24REBUILD_MIX") {
      Require(mode == "rebuild" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "H24REBUILD requires rebuild mode with fault=none");
      const std::string base_route = route == "H24REBUILD_MM" ? "H24_MM" : "H24_MIX";
      const std::size_t fd_before = CountFds();
      std::vector<std::string> generation_reports;
      std::vector<std::size_t> fd_counts{fd_before};
      for (std::size_t generation = 1; generation <= 2; ++generation) {
        const std::string generation_root = output_root + "/generation" + std::to_string(generation);
        MakeDir(generation_root);
        const std::string child = RunQ4_2Route(package_root, input_root, generation_root,
                                               base_route, "qualify", 0);
        WriteText(generation_root + "/route_report.json", child + "\n");
        Require(child.find("H24_ROUTE_P25_CONTINUOUS_D32_COMPLETE") != std::string::npos,
                "H24 Engine generation did not finish P25 plus continuous D32: " + base_route);
        Require(child.find("\"final_position\":57") != std::string::npos &&
                child.find("\"decode_steps\":32") != std::string::npos,
                "H24 Engine generation did not reach state length 57 after D25-D56: " + base_route);
        generation_reports.push_back(child);
        fd_counts.push_back(CountFds());
      }

      std::vector<std::string> tensors;
      for (std::size_t layer = 0; layer < 24; ++layer)
        tensors.push_back("P_layer_" + std::to_string(layer) + "_hidden.f32le.bin");
      tensors.push_back("P_final_hidden.f32le.bin");
      for (std::size_t position = 25; position <= 56; ++position)
        tensors.push_back("D" + std::to_string(position) + "_final_hidden.f32le.bin");
      const std::vector<std::size_t> state_positions{25, 26, 29, 33, 41, 57};
      for (std::size_t position : state_positions) {
        for (std::size_t layer = 0; layer < 24; ++layer) {
          const std::string prefix = "state_position_" + std::to_string(position) + "/L" +
                                     std::to_string(layer) + "/";
          if (IsGdnLayer(layer)) {
            tensors.push_back(prefix + "conv.f32le.bin");
            tensors.push_back(prefix + "recurrent.f32le.bin");
          } else {
            tensors.push_back(prefix + "key_capacity.f32le.bin");
            tensors.push_back(prefix + "value_capacity.f32le.bin");
          }
        }
      }
      bool generation_tensors_bitwise_equal = true;
      for (const std::string& relative : tensors) {
        const std::string first_path = output_root + "/generation1/request_00/" + relative;
        const std::string second_path = output_root + "/generation2/request_00/" + relative;
        generation_tensors_bitwise_equal = generation_tensors_bitwise_equal &&
            ExactVector(ReadBytes(first_path), ReadBytes(second_path));
      }
      Require(generation_tensors_bitwise_equal,
              "H24 outputs or committed states changed across Engine generations");
      auto read_count = [](const std::string& text, const std::string& key) -> std::size_t {
        const std::string needle = "\"" + key + "\":";
        const std::size_t at = text.find(needle);
        Require(at != std::string::npos, "H24 generation report is missing " + key);
        const char* begin = text.c_str() + at + needle.size();
        char* end = nullptr;
        const unsigned long long value = std::strtoull(begin, &end, 10);
        Require(end != begin && value <= std::numeric_limits<std::size_t>::max(),
                "H24 generation report has malformed " + key);
        return static_cast<std::size_t>(value);
      };
      std::size_t matmul_context_close_attempt_count = 0;
      std::size_t matmul_context_close_success_count = 0;
      std::size_t graph_destroy_attempt_count = 0;
      std::size_t graph_destroy_success_count = 0;
      const std::size_t expected_graphs_per_generation = base_route == "H24_MIX" ? 6 : 0;
      for (std::size_t generation = 0; generation < generation_reports.size(); ++generation) {
        const std::string& child = generation_reports[generation];
        const std::size_t mm_attempted = read_count(child, "matmul_context_close_count");
        const std::size_t mm_succeeded = read_count(child, "matmul_context_close_success_count");
        const std::size_t graph_attempted = read_count(child, "graph_destroy_record_count");
        const std::size_t graph_succeeded = read_count(child, "graph_destroy_success_count");
        Require(mm_attempted == 10 && mm_succeeded == 10,
                "H24 Engine generation " + std::to_string(generation + 1) +
                    " must close exactly 10/10 shared-shape MatMul contexts");
        Require(graph_attempted == expected_graphs_per_generation &&
                    graph_succeeded == expected_graphs_per_generation,
                "H24 Engine generation " + std::to_string(generation + 1) +
                    " has an unexpected per-generation Graph destroy count");
        matmul_context_close_attempt_count += mm_attempted;
        matmul_context_close_success_count += mm_succeeded;
        graph_destroy_attempt_count += graph_attempted;
        graph_destroy_success_count += graph_succeeded;
      }
      const bool fd_no_monotonic_growth = fd_counts[2] <= fd_counts[1];
      std::ostringstream rebuild;
      rebuild << "{\"schema\":\"BQ411_H24_RESOURCE_REBUILD_V01\",\"status\":\"TWO_GENERATIONS_COMPLETED\""
              << ",\"route\":" << Quote(base_route) << ",\"mode\":\"rebuild\",\"sample_role\":" << Quote(g_sample_role)
              << ",\"same_process_two_engine_generations\":true,\"generation1_to_generation2_hidden_and_state_bitwise_equal\":true"
              << ",\"compared_hidden_and_state_file_count\":" << tensors.size()
              << ",\"matmul_context_close_attempt_count\":" << matmul_context_close_attempt_count
              << ",\"matmul_context_close_success_count\":" << matmul_context_close_success_count
              << ",\"graph_destroy_attempt_count\":" << graph_destroy_attempt_count
              << ",\"graph_destroy_success_count\":" << graph_destroy_success_count
              << ",\"fd_count\":{\"before\":" << fd_counts[0] << ",\"after_generation1\":" << fd_counts[1]
              << ",\"after_generation2\":" << fd_counts[2]
              << ",\"no_monotonic_growth_across_generations\":" << (fd_no_monotonic_growth ? "true" : "false") << '}'
              << ",\"generation1_report\":" << generation_reports[0]
              << ",\"generation2_report\":" << generation_reports[1] << '}';
      WriteText(output_root + "/route_report.json", rebuild.str() + "\n");
      std::cout << "BQ411_H24_RESOURCE_REBUILD status=COMPLETE route=" << base_route
                << " generations=2 compared_files=" << tensors.size() << "\n";
      return 0;
    }
    if (route == "ALL_PHASE_SWITCH_AUDIT" || route == "ALL_PROFILE" || route == "ALL_TIMING") {
      const std::string required_mode = route == "ALL_PHASE_SWITCH_AUDIT" ? "audit" :
                                        route == "ALL_PROFILE" ? "profile" : "timing";
      Require(mode == required_mode && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "aggregate route mode or fault configuration mismatch");
      const std::vector<std::string> routes{"R0", "R1H", "R1B", "R2H", "R2B", "R3B"};
      std::ostringstream reports; reports << "[";
      for (std::size_t i = 0; i < routes.size(); ++i) {
        if (i) reports << ',';
        const std::string route_root = output_root + "/" + routes[i];
        MakeDir(route_root);
        const std::string report = RunQ4_2Route(package_root, input_root, route_root, routes[i], mode, 0);
        WriteText(route_root + "/route_report.json", report + "\n");
        reports << "{\"route\":" << Quote(routes[i]) << ",\"report\":" << report << '}';
      }
      reports << "]";
      const std::string aggregate = "{\"schema\":\"BQ42_AGGREGATE_ROUTE_EVENT_V01\",\"status\":\"ALL_SIX_ROUTES_COMPLETE\",\"mode\":" +
          Quote(mode) + ",\"routes\":" + reports.str() + "}";
      WriteText(output_root + "/route_report.json", aggregate + "\n");
      std::cout << "BQ42_AGGREGATE status=COMPLETE mode=" << mode << " routes=6\n";
      return 0;
    }
    if (IsKnownQ4_2Route(route)) {
      Require((mode == "qualify" || mode == "normal" || mode == "timing" || mode == "audit" ||
               mode == "profile-lite" || mode == "profile-detail" || mode == "head-audit" || mode == "init-only" ||
               mode == "q5-once" || mode == "q5-audit-once" || mode == "q5-profile-once" || mode == "q5-sequence" ||
               mode == "qkv-local" || mode == "ffn-local" || mode == "cpu-fault" ||
               mode == "head-compare" || mode == "head-replay" ||
               mode == "q5-linear-fault" || mode == "q56-l1-cells" || mode == "q56-ffn-fault" ||
               (mode == "greedy-audit" && IsH24GreedyRoute(route)) ||
               (mode == "bench-check" && IsH24GreedyRoute(route))) &&
              g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "route execution requires an explicit supported mode and no legacy fault injection");
      if (mode == "init-only")
        Require((route == "H24_MM" || (route == "H24_GREEDY_MM" && g_bq413_head_backend == "GRAPH")) &&
                    g_h24_matmul_context_policy == "resident-per-projection",
                "init-only requires H24 resident-per-projection contexts");
      const std::string report = RunQ4_2Route(package_root, input_root, output_root, route, mode, timing_round);
      WriteText(output_root + "/route_report.json", report + "\n");
      std::cout << "BQ44_ROUTE status=COMPLETE route=" << DisplayRoute(route) << " mode=" << mode << "\n";
      return 0;
    }
    RouteResult result;
    std::string transaction_audit;
    if (route == "A" || route == "ATX") {
      result = RunA(package_root, input_root, output_root);
      if (route == "ATX") transaction_audit = RunATransactionAudit(package_root, input_root, output_root);
    } else if (route == "B" || route == "BTX") {
      result = RunB(package_root, input_root, output_root);
      if (route == "BTX") transaction_audit = RunBTransactionAudit(package_root, input_root, output_root);
    } else if (route == "S0" || route == "S3") {
      const std::size_t layer = route == "S0" ? 0 : 3;
      Require((mode == "normal" || mode == "audit" ||
              ((route == "S0" || route == "S3") && (mode == "timing" || mode == "profile-lite"))) && g_fault_point.empty() &&
              g_fault_matmul_context_after == 0,
              "single-block route requires normal/audit or the planned GDN0/FA3 timing/profile mode; fault must be none");
      if (mode == "audit") {
        result.report = RunSingleBlockTransactionAudit(input_root, output_root, layer);
      } else if (mode == "timing" || mode == "profile-lite") {
        double engine_load_ms = 0.0;
        auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), static_cast<int>(layer), &engine_load_ms);
        result.report = RunSingleBlockRepeated(input_root, output_root, layer, engines[layer].get(),
                                               engine_load_ms, mode);
      } else {
        double engine_load_ms = 0.0;
        auto engines = PrepareMatmulEngines(EngineWeightInputRoot(input_root), static_cast<int>(layer), &engine_load_ms);
        result.report = RunSingleBlock(input_root, output_root, layer, engines[layer].get(), engine_load_ms, false);
      }
    } else if (route == "S01") {
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(input_root, 0, &engine_load_ms);
      result.report = RunNum22GdnCrossBackend(package_root, input_root, output_root, engines[0].get(), engine_load_ms);
    } else if (route == "S04") {
      result.report = RunLegacyGraphLifecycle(package_root, input_root, output_root);
    } else if (route == "C1RESOURCE") {
      Require(mode == "normal" && g_fault_point.empty() && g_fault_matmul_context_after == 0,
              "C1 two-generation resource audit requires normal mode with no external fault injection");
      result.report = RunC1ResourceTwoGeneration(package_root, input_root, output_root);
    } else if (route == "S03") {
      result.report = RunMatmulResourceAudit(input_root, output_root);
    }
    else {
      const int replace_layer = route == "C" ? 4 : route[2] - '0';
      double engine_load_ms = 0.0;
      auto engines = PrepareMatmulEngines(input_root, replace_layer, &engine_load_ms);
      result = RunB(package_root, input_root, output_root, replace_layer, &engines, route, engine_load_ms);
    }
    WriteText(output_root + "/route_report.json", result.report + "\n");
    if (!transaction_audit.empty()) WriteText(output_root + "/transaction_audit.json", transaction_audit + "\n");
    std::cout << "BQ4_BOARD_ROUTE status=COMPLETE route=" << route << " prefill_ms=" << result.prefill_ms << "\n";
    return 0;
  } catch (const std::exception& error) {
    const std::string graph_close = CloseGraphSessions();
    std::cerr << "BQ44_ROUTE status=FAIL error=" << error.what() << "\n";
    std::cerr << "BQ44_ENGINE_CLEANUP graph_sessions=" << graph_close << "\n";
    if (g_app_fd_baseline)
      std::fprintf(stderr, "BQ4_RESOURCE_EXCEPTION owner=ProcessRuntime fd_before=%zu fd_after=%zu\n",
                   g_app_fd_baseline, CountFds());
    return 2;
  }
}
