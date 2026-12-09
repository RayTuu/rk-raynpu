// Q10-1 floating variable-length text runner.  It deliberately reuses the
// Q7-1-2 block/graph owner and only changes request scheduling and publication.
struct Q10TextStep {
  std::size_t start = 0;
  std::size_t m = 0;
  std::size_t device_m = 0;
  std::size_t ffn_device_m = 0;
  std::size_t committed = 0;
  std::size_t graph_calls = 0;
  std::size_t matmul_nodes = 0;
  std::size_t matmul_runs = 0;
  std::uint64_t begin_ns = 0;
  std::uint64_t end_ns = 0;
};

struct Q10TextResult {
  std::vector<std::int64_t> published;
  std::vector<std::int64_t> feedback;
  std::vector<Q10TextStep> steps;
  std::string stop_reason;
  std::size_t committed = 0;
  std::size_t decode_steps = 0;
  std::uint64_t accept_ns = 0;
  std::uint64_t first_publish_ns = 0;
  std::uint64_t last_publish_ns = 0;
  std::uint64_t return_ns = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
  std::uint64_t diag_construct_done = 0, diag_reset_done = 0, diag_lookup_done = 0, diag_rope_done = 0;
  std::string state_digest;
  std::string recovery_json = "null";
  std::string numeric_json = "null";
};

// Q10-3 experiments keep the mathematical route fixed and vary only the
// request-slot capacity.  The graph set itself is still the frozen M25 set;
// refusing unsupported values here prevents a capacity experiment from
// silently changing the state contract.
std::size_t Q10RequestCapacity() {
  const char* raw = std::getenv("Q10_REQUEST_CAPACITY");
  if (raw == nullptr || *raw == '\0') return 256;
  char* end = nullptr;
  const unsigned long value = std::strtoul(raw, &end, 10);
  Require(end != raw && *end == '\0' && (value == 64 || value == 128 || value == 256),
          "Q10_REQUEST_CAPACITY must be 64, 128 or 256");
  return static_cast<std::size_t>(value);
}

std::size_t Q10MaxNewTokens() {
  const char* raw = std::getenv("Q10_MAX_NEW_TOKENS");
  if (raw == nullptr || *raw == '\0') return 16;
  const std::string value(raw);
  Require(std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; }),
          "Q10_MAX_NEW_TOKENS must be a strict integer in 1..255");
  char* end = nullptr;
  const unsigned long n = std::strtoul(raw, &end, 10);
  Require(end && *end == '\0' && n >= 1 && n <= 255,
          "Q10_MAX_NEW_TOKENS must be in 1..255");
  return static_cast<std::size_t>(n);
}

std::size_t Q10PrefillWidth() {
  const char* raw = std::getenv("Q10_PREFILL_WIDTH");
  if (raw == nullptr || *raw == '\0' || std::string(raw) == "M25" ||
      std::string(raw) == "P25PAD" || std::string(raw) == "AUTO20") return 25;
  if (std::string(raw) == "M1" || std::string(raw) == "P0") return 1;
  if (std::string(raw) == "M8") return 8;
  if (std::string(raw) == "M16") return 16;
  if (std::string(raw) == "M16_8") return 16;
  // M8/M16 need distinct exported graphs and are deliberately rejected until
  // their graph SHA, stride and consumer contract are available.
  Require(false, "Q10_PREFILL_WIDTH requires an exported M8/M16 graph; only M25 is frozen");
  return 25;
}

bool Q10PrefillPadToM25(std::size_t input_length) {
  const char* raw = std::getenv("Q10_PREFILL_WIDTH");
  return raw != nullptr && (std::string(raw) == "P25PAD" || (std::string(raw)=="AUTO20" && input_length>20u) || std::string(raw)=="M8" || std::string(raw)=="M16" || std::string(raw)=="M16_8");
}

bool Q10MixedWidth() { const char* raw=std::getenv("Q10_PREFILL_WIDTH"); return raw && std::string(raw)=="M16_8"; }
std::size_t Q10LogicalWidth(std::size_t remaining,std::size_t width,bool pad) {
  if(remaining>=25 && width!=1) return 25;
  if(Q10MixedWidth()) return remaining>=16?16:(remaining>=8?8:remaining);
  return remaining>=width?width:(pad?remaining:1);
}
std::size_t Q10DeviceWidth(std::size_t m,std::size_t width,bool pad) {
  if(!pad) return m;
  if(m==25) return 25;
  if(Q10MixedWidth()) return m<=8?8:16;
  return width;
}

std::vector<float> RunQ10TextLayers(const float* input, std::size_t m, std::size_t position,
                                    state::RequestState::Transaction& tx,
                                    const q712::Rope* rope,
                                    std::vector<std::unique_ptr<MatmulEngine>>& engines,
                                    int fault_layer = -1, bool* fault_fired = nullptr,
                                    std::size_t device_m = 0) {
  struct PadScope { std::size_t old,old_ffn; PadScope(std::size_t n,std::size_t rows):old(q4::q10_device_m),old_ffn(q4::q10_ffn_m){q4::q10_device_m=n;q4::q10_ffn_m=(n>1 && rows<25) ? n : 25;} ~PadScope(){q4::q10_device_m=old;q4::q10_ffn_m=old_ffn;} } scope(device_m,m);
  std::vector<float> current;
  q4::Bq58BlockOutputProof proof;
  for (std::size_t layer = 0; layer < engines.size(); ++layer) {
    Require(engines[layer] != nullptr, "Q10 missing layer engine");
    auto result = engines[layer]->Run(input, m, position, tx, false, &proof, rope);
    Require(result.finite && result.output.size() == m * kHidden,
            "Q10 nonfinite or malformed block output");
    current = std::move(result.output);
    proof = result.output_proof;
    input = current.data();
    if (fault_layer == static_cast<int>(layer) && fault_fired && !*fault_fired) {
      *fault_fired = true;
      throw std::runtime_error("Q10_INJECT_PREFILL_LAYER_" + std::to_string(layer));
    }
  }
  return current;
}

bool Q10FaultMatches(const char* site, std::size_t start, std::size_t input_length) {
  const char* configured = std::getenv("Q10_FAIL_STAGE");
  if (configured == nullptr || std::string(configured) != site) return false;
  const char* at = std::getenv("Q10_FAIL_START");
  return at == nullptr || std::string(at) == std::to_string(start) ||
         std::string(at) == std::to_string(input_length);
}

language_output::LanguageOutput Q10EvaluateHead(language_output::HeadBackend& backend,
                                                const float* hidden, std::size_t position,
                                                std::vector<float>* normalized_capture = nullptr,
                                                std::vector<float>* logits_capture = nullptr) {
  if (auto* sharded = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend))
    sharded->SetCallPosition(static_cast<int>(position));
  auto value = language_output::EvaluateLanguageOutput(
      hidden, g_final_norm_weight.data(), g_embedding_table.data(), 248320, kHidden,
      1.0e-6f, false, &backend, true, true);
  if (normalized_capture) *normalized_capture = value.normalized_hidden;
  if (logits_capture) *logits_capture = value.logits;
  return value;
}

// Q10-3's parallel factor uses the same sealed transaction/receipt contract
// as the production Decode route.  The serial factor keeps the original
// direct head followed by Commit.  Both paths return the same owned logits
// and publish only after the transaction is visible.
language_output::LanguageOutput Q10EvaluateHeadAndCommit(
    state::RequestState::Transaction& tx, language_output::HeadBackend& backend,
    const float* hidden, std::size_t position,
    std::vector<float>* normalized_capture = nullptr,
    std::vector<float>* logits_capture = nullptr, bool overlap = bq622::overlap_decode) {
  if (!overlap) {
    auto value = Q10EvaluateHead(backend, hidden, position,
                                 normalized_capture, logits_capture);
    tx.Commit();
    return value;
  }
  auto* sharded = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
  Require(sharded != nullptr && g_bq58_head_policy == "VOCAB3_PAR",
          "Q10-3 overlap validation requires VOCAB3_PAR");
  sharded->SetCallPosition(static_cast<int>(position));
  tx.SealForValidation();
  bq622::ReceiptSlot receipt(tx);
  bq622::OverlapAdapter adapter(*sharded, receipt);
  auto value = language_output::EvaluateLanguageOutput(
      hidden, g_final_norm_weight.data(), g_embedding_table.data(), 248320, kHidden,
      1.0e-6f, false, &adapter, true, true);
  if (normalized_capture) *normalized_capture = value.normalized_hidden;
  if (logits_capture) *logits_capture = value.logits;
  receipt.Commit();
  return value;
}

// Shared by ordinary generation and recovery; caller publishes only after
// this function returns with the transaction committed.
language_output::LanguageOutput Q10ExecuteStep(
    state::RequestState& request, const float* input, std::size_t m,
    std::size_t position, const q712::Rope* rope,
    std::vector<std::unique_ptr<MatmulEngine>>& engines,
    language_output::HeadBackend& backend, bool head, bool overlap,
    std::size_t device_m, int fault_layer, bool* fault_fired,
    bool head_fault, std::vector<float>* normalized, std::vector<float>* logits,
    std::vector<float>* hidden_capture = nullptr) {
  auto tx=request.BeginTransaction(position,m);
  const auto hidden=RunQ10TextLayers(input,m,position,tx,rope,engines,fault_layer,fault_fired,device_m);
  if (!head) { tx.Commit(); return {}; }
  if (hidden_capture) hidden_capture->assign(hidden.end()-kHidden,hidden.end());
  if (head_fault) {
    auto* shard=dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
    Require(shard != nullptr, "Q10 head fault requires sharded backend");
    bq58::head_fault_detected=false;
    shard->ArmFault(1,1,static_cast<int>(position+m-1));
  }
  return Q10EvaluateHeadAndCommit(tx,backend,hidden.data()+(m-1)*kHidden,
                                 position+m-1,normalized,logits,overlap);
}

std::vector<char> Q10EffectiveStateBytes(const state::StateSnapshot& s) {
  std::vector<char> out;
  const auto append=[&](const void* data,std::size_t n) {
    const auto* p=static_cast<const char*>(data); if(n) out.insert(out.end(),p,p+n);
  };
  append(&s.committed_tokens,sizeof(s.committed_tokens));
  for(const auto& l:s.layers) {
    append(&l.layer_index,sizeof(l.layer_index)); append(&l.valid_tokens,sizeof(l.valid_tokens));
    append(l.convolution_history.data(),l.convolution_history.size()*sizeof(float));
    append(l.recurrent_matrix.data(),l.recurrent_matrix.size()*sizeof(float));
    const auto valid=l.valid_tokens*512u;
    if (!l.keys.empty()) { Require(l.keys.size()>=valid && l.values.size()>=valid,"Q10 state prefix too short"); append(l.keys.data(),valid*sizeof(float)); append(l.values.data(),valid*sizeof(float)); }
  }
  return out;
}

void Q10SaveBytes(const std::string& path,const std::vector<char>& bytes) {
  std::ofstream f(path.c_str(),std::ios::binary|std::ios::trunc);
  if (!f || !f.write(bytes.data(),static_cast<std::streamsize>(bytes.size()))) throw std::runtime_error("Q10 state evidence write failed");
}

std::string Q10CaptureHead(const std::string& root, const std::string& label,
                           const std::vector<float>& normalized,
                           const std::vector<float>& logits) {
  if (root.empty()) return "null";
  Require(normalized.size() == kHidden && logits.size() == 248320,
          "Q10 numeric capture shape mismatch");
  MakeDir(root);
  const std::string norm_path = root + "/" + label + "_normalized_hidden.f32le.bin";
  const std::string logits_path = root + "/" + label + "_logits.f32le.bin";
  // q5-sequence deliberately disables the broad diagnostic-artifact switch
  // after engine initialization.  Q10's explicit numeric capture is a
  // requested output contract, so it must bypass that unrelated fast-path
  // switch while retaining the same bounded write/parent-directory checks.
  WriteOwnedBytes(norm_path, normalized.data(), normalized.size() * sizeof(float));
  WriteOwnedBytes(logits_path, logits.data(), logits.size() * sizeof(float));
  std::vector<std::size_t> order(logits.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      if (logits[a] != logits[b]) return logits[a] > logits[b];
                      return a < b;
                    });
  std::ostringstream json;
  json << "{\"label\":" << Quote(label)
       << ",\"normalized_path\":" << Quote(norm_path)
       << ",\"normalized_sha256\":" << Quote(adapter::sha256_file(norm_path))
       << ",\"logits_path\":" << Quote(logits_path)
       << ",\"logits_sha256\":" << Quote(adapter::sha256_file(logits_path))
       << ",\"finite\":" << (std::all_of(normalized.begin(), normalized.end(), [](float v){return std::isfinite(v);}) &&
                                   std::all_of(logits.begin(), logits.end(), [](float v){return std::isfinite(v);}) ? "true" : "false")
       << ",\"top5\":[";
  for (std::size_t i = 0; i < 5; ++i) json << (i ? "," : "") << order[i];
  json << "]}";
  return json.str();
}

bool Q10PrefillOverlap() {
  const char* raw = std::getenv("Q10_PREFILL_VALIDATE_HEAD");
  const std::string mode = raw ? raw : "";
  if (mode.empty() || mode == "SERIAL") return false;
  Require(mode == "OVERLAP", "Q10_PREFILL_VALIDATE_HEAD must be SERIAL or OVERLAP");
  Require(g_bq58_head_policy == "VOCAB3_PAR", "Q10 Prefill overlap requires VOCAB3_PAR");
  return true;
}

std::string Q10TextResultJson(const Q10TextResult& result, const std::string& mode,
                              std::size_t input_length, std::size_t graph_calls,
                              std::size_t matmul_nodes, std::size_t matmul_runs,
                              std::size_t capacity, std::size_t prefill_width,
                              const std::string& before, const std::string& after) {
  std::ostringstream json;
  json << std::setprecision(12)
       << "{\"schema\":\"Q10_TEXT_F25_V1\",\"mode\":" << Quote(mode)
       << ",\"binary_sha256\":" << Quote(g_binary_sha)
       << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
       << ",\"prefill_validate_head\":" << Quote(Q10PrefillOverlap() ? "OVERLAP" : "SERIAL")
       << ",\"decode_validate_head\":" << Quote(bq622::overlap_decode ? "OVERLAP_D" : "SERIAL")
       << ",\"input_length\":" << input_length << ",\"max_new_tokens\":" << Q10MaxNewTokens() << ",\"capacity\":" << capacity
       << ",\"prefill_width\":" << prefill_width
       << ",\"published_ids\":[";
  for (std::size_t i = 0; i < result.published.size(); ++i)
    json << (i ? "," : "") << result.published[i];
  json << "],\"feedback_ids\":[";
  for (std::size_t i = 0; i < result.feedback.size(); ++i)
    json << (i ? "," : "") << result.feedback[i];
  json << "],\"steps\":[";
  for (std::size_t i = 0; i < result.steps.size(); ++i) {
    const auto& step = result.steps[i];
    json << (i ? "," : "") << "{\"start\":" << step.start << ",\"m\":" << step.m
         << ",\"device_m\":" << step.device_m
         << ",\"matmul_device_m\":" << step.device_m << ",\"ffn_device_m_requested\":" << step.ffn_device_m
         << ",\"committed\":" << step.committed << ",\"graph_calls\":" << step.graph_calls
         << ",\"matmul_nodes\":" << step.matmul_nodes << ",\"matmul_runs\":" << step.matmul_runs
         << ",\"begin_ns\":" << step.begin_ns << ",\"end_ns\":" << step.end_ns << "}";
  }
  json << "],\"decode_steps\":" << result.decode_steps
       << ",\"graph_calls\":" << graph_calls
       << ",\"matmul_nodes\":" << matmul_nodes
       << ",\"matmul_runs\":" << matmul_runs
       << ",\"committed\":" << result.committed
       << ",\"stop_reason\":" << Quote(result.stop_reason)
       << ",\"prefill_ms\":" << result.prefill_ms
       << ",\"decode_ms\":" << result.decode_ms
       << ",\"total_ms\":" << result.total_ms
       << ",\"accept_ns\":" << result.accept_ns
       << ",\"first_publish_ns\":" << result.first_publish_ns
       << ",\"last_publish_ns\":" << result.last_publish_ns
       << ",\"return_ns\":" << result.return_ns
       << ",\"diag_construct_done_ns\":" << result.diag_construct_done
       << ",\"diag_reset_done_ns\":" << result.diag_reset_done
       << ",\"diag_lookup_done_ns\":" << result.diag_lookup_done
       << ",\"diag_rope_done_ns\":" << result.diag_rope_done
       << ",\"state_digest\":" << result.state_digest
       << ",\"recovery\":" << result.recovery_json
       << ",\"numeric\":" << result.numeric_json
       << ",\"system_before\":" << before << ",\"system_after\":" << after << "}";
  return json.str();
}

std::vector<char> g_q11_acceptance_before;
std::size_t g_q11_acceptance_position=0, g_q11_acceptance_published=0, g_q11_acceptance_feedback=0;

std::string RunQ10Text(const std::string& mode, const std::string& output,
                       const std::vector<std::int64_t>& ids,
                       std::vector<std::unique_ptr<MatmulEngine>>& engines,
                       bq5117::GraphRuntime& graphs,
                       language_output::HeadBackend& backend,
                       std::size_t expected_contexts, double matmul_init_ms,
                       double graph_init_ms, state::RequestState& external_request) {
  (void)matmul_init_ms;
  (void)graph_init_ms;
  (void)graphs;
  (void)expected_contexts;
  Require(mode == "CHECKS" || mode == "TIMING" || mode == "QUALITY",
          "Q10_MODE must be CHECKS, TIMING or QUALITY");
  Require(ids.size() >= 1 && ids.size() <= 255, "Q10 prompt length is outside the 1..255 contract");
  Require(engines.size() == 24 && g_bq54_gdn_execution_context.parallel_heads &&
              bq510::options.state_reuse && bq642::neon_prefill && bq622::simd_decode,
          "Q10 frozen owner and NEON4 configuration is incomplete");
  for (const auto token : ids)
    Require(token >= 0 && token < 248320, "Q10 input token is outside vocabulary");

  const auto before_telemetry = ReadTelemetry712();
  const std::size_t input_length = ids.size();
  const std::size_t capacity = Q10RequestCapacity();
  const std::size_t prefill_width = Q10PrefillWidth();
  const bool pad_to_m25 = Q10PrefillPadToM25(input_length);
  const bool prefill_overlap = Q10PrefillOverlap();
  const std::size_t cap = Q10MaxNewTokens();
  Require(input_length + cap - 1 <= capacity && external_request.capacity() >= capacity,
          "Q10 request capacity is too small for input and requested cap");
  std::vector<std::int64_t> fixed_feedback;
  if (const char* fixed = std::getenv("Q10_FIXED_FEEDBACK_IDS")) {
    fixed_feedback = ReadI64(fixed);
    Require(fixed_feedback.size() <= cap - 1, "Q10 fixed feedback exceeds cap Decode slots");
    for (const auto token : fixed_feedback)
      Require(token >= 0 && token < 248320, "Q10 fixed feedback token is outside vocabulary");
  }
  const std::size_t graph_before = VisionCountsNow712(engines).graphs;
  const std::size_t node_before = VisionCountsNow712(engines).nodes;
  const std::size_t run_before = VisionCountsNow712(engines).runs;
  Q10TextResult result;
  result.accept_ns = MonotonicNs(Clock::now());
  const bool cap_only = std::getenv("Q10_STOP_POLICY") != nullptr &&
                        std::string(std::getenv("Q10_STOP_POLICY")) == "CAP_ONLY";
  const bool q11_diag = std::getenv("Q11_DIAG_TIMING") && std::string(std::getenv("Q11_DIAG_TIMING")) == "1";
  const bool q11_parent_diag = q11_diag && std::getenv("Q11_DIAG_PARENT") && std::string(std::getenv("Q11_DIAG_PARENT")) == "1";
  std::unique_ptr<state::RequestState> diagnostic_request;
  if (q11_parent_diag) diagnostic_request.reset(new state::RequestState(g_active_layers, capacity));
  state::RequestState& request = diagnostic_request ? *diagnostic_request : external_request;
  if (q11_diag) result.diag_construct_done = MonotonicNs(Clock::now());
  request.Reset();
  if (q11_diag) result.diag_reset_done = MonotonicNs(Clock::now());
  std::vector<float> input = LookupEmbedding(ids);
  if (q11_diag) result.diag_lookup_done = MonotonicNs(Clock::now());
  const std::size_t physical_input_length = input_length;
  std::vector<q712::Rope> rope(physical_input_length);
  for (std::size_t i = 0; i < physical_input_length; ++i) {
    const auto p = static_cast<std::int64_t>(i);
    rope[i] = {{p, p, p}};
  }
  if (q11_diag) result.diag_rope_done = MonotonicNs(Clock::now());
  const auto prefill_start = Clock::now();
  const std::string numeric_root = (std::getenv("Q10_CAPTURE_NUMERIC") &&
                                    std::string(std::getenv("Q10_CAPTURE_NUMERIC")) == "1")
                                       ? output + "/numeric" : std::string();
  std::vector<std::string> numeric_records;
  for (std::size_t start = 0; start < input_length;) {
    const std::size_t remaining = input_length - start;
    const std::size_t m = Q10LogicalWidth(remaining,prefill_width,pad_to_m25);
    const std::size_t device_m = Q10DeviceWidth(m,prefill_width,pad_to_m25);
    const std::uint64_t block_begin_ns = MonotonicNs(Clock::now());
    if (Q10FaultMatches("PREFILL_BEFORE_COMMIT", start, input_length))
      throw std::runtime_error("Q10_INJECT_PREFILL_BEFORE_COMMIT");
    const std::size_t graph0 = VisionCountsNow712(engines).graphs;
    const std::size_t node0 = VisionCountsNow712(engines).nodes;
    const std::size_t run0 = VisionCountsNow712(engines).runs;
    if (start + m == input_length) {
      std::vector<float> normalized, logits, raw_hidden;
      // The head consumes the final row first.  Only a successful head and
      // validation permit the transaction to become visible to the request.
      if (Q10FaultMatches("HEAD_BEFORE_COMMIT", start, input_length))
        throw std::runtime_error("Q10_INJECT_HEAD_BEFORE_COMMIT");
      auto head = Q10ExecuteStep(request, input.data()+start*kHidden, m, start,
          rope.data()+start, engines, backend, true, prefill_overlap, device_m, -1, nullptr, false,
          numeric_root.empty() ? nullptr : &normalized,
          numeric_root.empty() ? nullptr : &logits, numeric_root.empty() ? nullptr : &raw_hidden);
      if (!numeric_root.empty()) {
        numeric_records.push_back(Q10CaptureHead(numeric_root, "prefill", normalized, logits));
        WriteOwnedBytes(numeric_root+"/prefill_raw_hidden.f32le.bin",raw_hidden.data(),raw_hidden.size()*sizeof(float));
      }
      result.published.push_back(head.token_id);
      result.first_publish_ns = MonotonicNs(Clock::now());
      if (!cap_only && (head.token_id == 248044 || head.token_id == 248046))
        result.stop_reason = "stopset_token_" + std::to_string(head.token_id);
    } else {
      (void)Q10ExecuteStep(request, input.data()+start*kHidden, m, start,
          rope.data()+start, engines, backend, false, false, device_m, -1, nullptr, false, nullptr, nullptr);
    }
    const auto now = VisionCountsNow712(engines);
    if (!numeric_root.empty()) { MakeDir(numeric_root); Q10SaveBytes(numeric_root+"/state_prefill_"+std::to_string(request.position())+".bin",Q10EffectiveStateBytes(request.Snapshot())); }
      result.steps.push_back({start, m, device_m, device_m, request.position(), now.graphs - graph0,
                            now.nodes - node0, now.runs - run0, block_begin_ns,
                            MonotonicNs(Clock::now())});
    start += m;
  }
  result.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_start).count();
  Require(!result.published.empty() && request.position() == input_length,
          "Q10 Prefill did not commit and publish exactly once");
  if (result.last_publish_ns == 0) result.last_publish_ns = result.first_publish_ns;

  const auto decode_start = Clock::now();
  while (result.published.size() < cap && result.stop_reason.empty()) {
    const std::size_t position = request.position();
    const std::size_t step = result.published.size() - 1;
    const std::int64_t feedback = step < fixed_feedback.size() ? fixed_feedback[step] : result.published.back();
    const q712::Rope d_rope{{static_cast<std::int64_t>(position), static_cast<std::int64_t>(position), static_cast<std::int64_t>(position)}};
    const auto input_hidden = LookupEmbedding({feedback});
    if (Q10FaultMatches("DECODE_BEFORE_COMMIT", position, input_length))
      throw std::runtime_error("Q10_INJECT_DECODE_BEFORE_COMMIT");
    std::vector<float> normalized, logits, raw_hidden;
    const char* fault_mode=std::getenv("Q10_FAIL_STAGE");
    const bool audit_fault=fault_mode && std::string(fault_mode)=="Q11_DECODE_LAYER";
    bool audit_fired=false;
    if (audit_fault) {
      g_q11_acceptance_before=Q10EffectiveStateBytes(request.Snapshot());
      g_q11_acceptance_position=request.position();
      g_q11_acceptance_published=result.published.size();
      g_q11_acceptance_feedback=result.feedback.size();
      MakeDir(output+"/fault");
      Q10SaveBytes(output+"/fault/before.bin",g_q11_acceptance_before);
    }
    auto head = Q10ExecuteStep(request, input_hidden.data(), 1, position, &d_rope, engines,
        backend, true, bq622::overlap_decode, 1, audit_fault ? 4 : -1, audit_fault ? &audit_fired : nullptr, false,
        numeric_root.empty() ? nullptr : &normalized,
        numeric_root.empty() ? nullptr : &logits, numeric_root.empty() ? nullptr : &raw_hidden);
    if (!numeric_root.empty()) {
      numeric_records.push_back(Q10CaptureHead(numeric_root,
          "decode_" + std::to_string(result.decode_steps + 1), normalized, logits));
      if (result.decode_steps < 2) {
        WriteOwnedBytes(numeric_root+"/decode_"+std::to_string(result.decode_steps+1)+"_raw_hidden.f32le.bin",raw_hidden.data(),raw_hidden.size()*sizeof(float));
        Q10SaveBytes(numeric_root+"/state_decode_"+std::to_string(result.decode_steps+1)+".bin",Q10EffectiveStateBytes(request.Snapshot()));
      }
    }
    // Decode publishes only after the new position is committed (serial) or
    // after the sealed validation receipt is consumed (overlap).
    result.published.push_back(head.token_id);
    // Do not expose a feedback token until this step has committed.  This is
    // important for a failed parallel head: the failed step must add neither
    // a published ID nor a feedback ID.
    result.feedback.push_back(feedback);
    ++result.decode_steps;
    if (result.first_publish_ns == 0) result.first_publish_ns = MonotonicNs(Clock::now());
    result.last_publish_ns = MonotonicNs(Clock::now());
    if (!cap_only && (head.token_id == 248044 || head.token_id == 248046))
      result.stop_reason = "stopset_token_" + std::to_string(head.token_id);
  }
  if (result.stop_reason.empty()) result.stop_reason = "max_new_tokens";
  result.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode_start).count();
  result.committed = request.position();
  result.return_ns = MonotonicNs(Clock::now());
  result.total_ms = result.prefill_ms + result.decode_ms;
  result.state_digest = CommittedStateProbeJson(request.Snapshot());
  if (!numeric_records.empty()) {
    result.numeric_json = "[";
    for (std::size_t i = 0; i < numeric_records.size(); ++i)
      result.numeric_json += (i ? "," : "") + numeric_records[i];
    result.numeric_json += "]";
  }
  const auto after_telemetry = ReadTelemetry712();
  const auto counts = VisionCountsNow712(engines);
  const std::string route = Q10TextResultJson(result, mode, input_length,
      counts.graphs - graph_before, counts.nodes - node_before, counts.runs - run_before,
      capacity, prefill_width, before_telemetry, after_telemetry);

  Require(g_bq54_workers->quiescent(), "Q10 workers not quiescent between requests");
  MakeDir(output);
  WriteText(output + "/Q10_READY.json", "{\"mode\":" + Quote(mode) + "}\n");
  WriteText(output + "/route_report.json", route + "\n");
  return route;
}

void Q11CloseTextOwner(state::RequestState& request,
                       std::vector<std::unique_ptr<MatmulEngine>>& engines,
                       bq5117::GraphRuntime& graphs, language_output::HeadBackend& backend,
                       std::size_t expected_contexts, const std::string& output_root) {
  bool state_closed=false, worker_closed=false, graphs_closed=false, head_closed=false;
  std::string errors;
  const auto capture=[&](const char* where, const std::exception& error) {
    if (!errors.empty()) errors += "; ";
    errors += std::string(where)+": "+error.what();
  };
  try { request.Close(); state_closed=true; } catch (const std::exception& e) { capture("state",e); }
  try {
    Require(g_bq54_workers && g_bq54_workers->quiescent(), "Q10 workers not quiescent before close");
    g_bq54_workers->Close(); worker_closed=g_bq54_workers->closed();
  } catch (const std::exception& e) { capture("workers",e); }
  std::size_t closed=0;
  for (auto& engine : engines) {
    try { (void)engine->Close(); } catch (const std::exception& e) { capture("matmul",e); }
    closed += engine->close_success_count;
  }
  try { graphs.CloseAndRecord(); graphs_closed=true; } catch (const std::exception& e) { capture("graphs",e); }
  auto* head=dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
  try { head_closed=head && head->Close(); } catch (const std::exception& e) { capture("head",e); }
  g_active_language_head_backend=nullptr;
  WriteText(output_root+"/Q11_RESOURCES_CLOSED.json", "{\"request_state_closed\":"+
    std::string(state_closed?"true":"false")+",\"workers_closed\":"+(worker_closed?"true":"false")+
    ",\"matmul_closed\":"+std::to_string(closed)+",\"matmul_expected\":"+std::to_string(expected_contexts)+
    ",\"ffn_graphs_closed\":"+(graphs_closed?std::to_string(graphs.count()):"null")+
    ",\"head_shards_closed\":"+(head_closed?"3":"null")+",\"errors\":"+Quote(errors)+"}\n");
  Require(state_closed && worker_closed && closed==expected_contexts && graphs_closed && head_closed,
          "Q11 resource close incomplete: "+errors);
}

// Recovery is deliberately a separate runner.  It exercises the real
// VOCAB3_PAR output path (rknn_run -> outputs_get -> lease release) and keeps
// the RequestState transaction private until that head has succeeded.  The
// normal runner above remains the production path; this runner is only
// selected by Q10_MODE=RECOVERY and is retained as auditable evidence.
std::string RunQ10Recovery(const std::string& mode, const std::string& output,
                           const std::vector<std::int64_t>& ids,
                           std::vector<std::unique_ptr<MatmulEngine>>& engines,
                           bq5117::GraphRuntime& graphs,
                           language_output::HeadBackend& backend,
                           std::size_t expected_contexts, double matmul_init_ms,
                           double graph_init_ms) {
  (void)matmul_init_ms;
  (void)graph_init_ms;
  Require(mode == "RECOVERY", "Q10 recovery must use Q10_MODE=RECOVERY");
  Require(engines.size() == 24 && g_bq54_gdn_execution_context.parallel_heads &&
              bq510::options.state_reuse && bq642::neon_prefill && bq622::simd_decode,
          "Q10 recovery owner and NEON4 configuration is incomplete");
  for (const auto token : ids)
    Require(token >= 0 && token < 248320, "Q10 recovery token is outside vocabulary");
  const char* case_env = std::getenv("Q10_RECOVERY_CASE");
  Require(case_env != nullptr, "Q10_RECOVERY_CASE is required");
  const std::string recovery_case(case_env);
  Require(ids.size() == 51 || (ids.size() == 49 && recovery_case == "PREFILL_HEAD"), "Q10 recovery requires 51 IDs or 49 IDs for PREFILL_HEAD");
  const bool prefill_overlap = Q10PrefillOverlap();
  Require(recovery_case == "PREFILL_BLOCK" || recovery_case == "PREFILL_HEAD" ||
              recovery_case == "DECODE_HEAD",
          "Q10 recovery case is outside PREFILL_BLOCK/PREFILL_HEAD/DECODE_HEAD");

  const auto before_telemetry = ReadTelemetry712();
  const auto input_length = ids.size();
  const auto graph_before = VisionCountsNow712(engines).graphs;
  const auto node_before = VisionCountsNow712(engines).nodes;
  const auto run_before = VisionCountsNow712(engines).runs;
  Q10TextResult result;
  result.accept_ns = MonotonicNs(Clock::now());
  const std::size_t capacity = Q10RequestCapacity();
  Require(input_length + 15 <= capacity, "Q10 recovery capacity is too small for input plus cap16");
  const std::size_t prefill_width = Q10PrefillWidth();
  state::RequestState request(g_active_layers, capacity);
  request.Reset();
  const std::vector<float> input = LookupEmbedding(ids);
  std::vector<q712::Rope> rope(input_length);
  for (std::size_t i = 0; i < input_length; ++i) {
    const auto p = static_cast<std::int64_t>(i);
    rope[i] = {{p, p, p}};
  }
  auto* shard = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
  Require(shard != nullptr && g_bq58_head_policy == "VOCAB3_PAR",
          "Q10 recovery requires the accepted VOCAB3_PAR language head");
  MakeDir(output);
  const bool pad=Q10PrefillPadToM25(input_length);
  const auto width_for=[&](std::size_t remaining) {return Q10LogicalWidth(remaining,prefill_width,pad);};
  const auto device_for=[&](std::size_t m) {return Q10DeviceWidth(m,prefill_width,pad);};
  // Produce an independent, no-fault control in the same Engine first.
  state::RequestState control(g_active_layers,capacity); control.Reset();
  std::vector<char> control_before,control_after,control_final;
  std::int64_t control_first=-1,control_next=-1;
  std::size_t last_at = 0;
  for (std::size_t at = 0; at < input_length;) { last_at = at; at += width_for(input_length-at); }
  const std::size_t fault_pos=recovery_case=="PREFILL_BLOCK" ? 25u : (recovery_case=="PREFILL_HEAD" ? last_at : input_length);
  for(std::size_t at=0;at<input_length;) {
    const auto m=width_for(input_length-at);
    if(at==fault_pos) control_before=Q10EffectiveStateBytes(control.Snapshot());
    const bool last=at+m==input_length;
    const auto h=Q10ExecuteStep(control,input.data()+at*kHidden,m,at,rope.data()+at,engines,backend,last,last && prefill_overlap,device_for(m),-1,nullptr,false,nullptr,nullptr);
    if(last) control_first=h.token_id;
    if(at==fault_pos) control_after=Q10EffectiveStateBytes(control.Snapshot());
    at+=m;
  }
  control_final=Q10EffectiveStateBytes(control.Snapshot());
  if(recovery_case=="DECODE_HEAD") {
    control_before=Q10EffectiveStateBytes(control.Snapshot());
    const auto emb=LookupEmbedding({control_first});
    const q712::Rope pos{{static_cast<std::int64_t>(input_length),static_cast<std::int64_t>(input_length),static_cast<std::int64_t>(input_length)}};
    const auto h=Q10ExecuteStep(control,emb.data(),1,input_length,&pos,engines,backend,true,bq622::overlap_decode,1,-1,nullptr,false,nullptr,nullptr);
    control_next=h.token_id; control_after=Q10EffectiveStateBytes(control.Snapshot());
  }
  control.Close();
  Require(!control_before.empty() && !control_after.empty(),"Q10 control boundary unavailable");
  Q10SaveBytes(output+"/control_before.bin",control_before);
  Q10SaveBytes(output+"/control_after.bin",control_after);
  Q10SaveBytes(output+"/control_final.bin",control_final);
  const auto prefill_begin = Clock::now();
  bool head_fault_armed = recovery_case == "PREFILL_HEAD";
  bool block_fault_armed = recovery_case == "PREFILL_BLOCK";
  bool first_id_published = false;
  std::string failure_message;
  std::size_t committed_before_failure = 0;
  std::size_t published_before_failure = 0;
  std::size_t feedback_before_failure = 0;
  bool lease_released = false;
  bool workers_quiescent = false;
  bool state_before_exact = false, state_after_exact = false;
  std::vector<char> fault_before;
  std::size_t fault_published_before=0, fault_feedback_before=0;
  std::vector<std::string> recovery_steps;

  // Execute a suffix of Prefill.  A failure leaves the transaction object to
  // roll back at scope exit, so the caller can retry from request.position().
  auto run_prefill_suffix = [&](std::size_t start) {
    for (std::size_t at = start; at < input_length;) {
      const std::size_t m = width_for(input_length-at);
      const int inject_layer = (block_fault_armed && at == 25) ? 11 : -1;
      if (inject_layer>=0 || (head_fault_armed && at+m==input_length)) {
        fault_before=Q10EffectiveStateBytes(request.Snapshot());
        fault_published_before=result.published.size(); fault_feedback_before=result.feedback.size();
        Q10SaveBytes(output+"/failure_before.bin",fault_before);
      }
      bool injected_layer = false;
      if (at + m == input_length) {
        const bool inject=head_fault_armed; head_fault_armed=false;
        const auto head=Q10ExecuteStep(request,input.data()+at*kHidden,m,at,rope.data()+at,engines,backend,true,prefill_overlap,device_for(m),inject_layer,&injected_layer,inject,nullptr,nullptr);
        result.published.push_back(head.token_id);
        first_id_published = true;
        result.first_publish_ns = MonotonicNs(Clock::now());
        result.last_publish_ns = result.first_publish_ns;
        result.stop_reason = (head.token_id == 248044 || head.token_id == 248046)
                                 ? "stopset_token_" + std::to_string(head.token_id)
                                 : "recovery_prefill_publish";
      } else {
        (void)Q10ExecuteStep(request,input.data()+at*kHidden,m,at,rope.data()+at,engines,backend,false,false,device_for(m),inject_layer,&injected_layer,false,nullptr,nullptr);
      }
      const auto now = VisionCountsNow712(engines);
      result.steps.push_back({at, m, device_for(m), device_for(m), request.position(), 0, 0, 0, 0, 0});
      recovery_steps.push_back("{\"kind\":\"prefill\",\"start\":" +
                               std::to_string(at) + ",\"m\":" + std::to_string(m) +
                               ",\"committed\":" + std::to_string(request.position()) +
                               ",\"graph_calls\":" + std::to_string(now.graphs - graph_before) +
                               ",\"matmul_nodes\":" + std::to_string(now.nodes - node_before) +
                               ",\"matmul_runs\":" + std::to_string(now.runs - run_before) + "}");
      at += m;
    }
  };

  if (recovery_case == "PREFILL_BLOCK" || recovery_case == "PREFILL_HEAD") {
    try {
      run_prefill_suffix(0);
      Require(false, "Q10 recovery fault did not fire");
    } catch (const std::exception& ex) {
      failure_message = ex.what();
      committed_before_failure = request.position();
      published_before_failure = result.published.size();
      feedback_before_failure = result.feedback.size();
      workers_quiescent = g_bq54_workers != nullptr && g_bq54_workers->quiescent();
      const auto actual=Q10EffectiveStateBytes(request.Snapshot());
      Q10SaveBytes(output+"/failure_after.bin",actual);
      state_before_exact=(fault_before==control_before && actual==fault_before);
      Require(state_before_exact && result.published.size()==fault_published_before && result.feedback.size()==fault_feedback_before,"Q10 Prefill failure changed effective state or publication bytes");
      lease_released = recovery_case == "PREFILL_HEAD" && shard->FaultLeaseReleased();
      if (recovery_case == "PREFILL_BLOCK") {
        Require(failure_message.find("Q10_INJECT_PREFILL_LAYER_11") != std::string::npos,
                "Q10 Prefill block fault was not observed at layer 11");
        Require(request.position() == 25 && result.published.empty() && workers_quiescent,
                "Q10 Prefill block rollback/publication evidence is incomplete");
        block_fault_armed = false;
      } else {
        Require(failure_message.find("BQ58_HEAD_FAULT_DRAINED") != std::string::npos,
                "Q10 Prefill head fault did not drain the real head path");
        Require(request.position() == fault_pos && result.published.empty() && lease_released &&
                    workers_quiescent,
                "Q10 Prefill head rollback/lease evidence is incomplete");
        bq58::head_fault_detected = false;
      }
    }
    const std::size_t retry_position = request.position();
    head_fault_armed = false;
    block_fault_armed = false;
    run_prefill_suffix(retry_position);
    Require(first_id_published && request.position() == input_length,
            "Q10 Prefill recovery retry did not publish the final head");
    const auto actual=Q10EffectiveStateBytes(request.Snapshot());
    Q10SaveBytes(output+"/retry_after.bin",actual);
    if(recovery_case=="PREFILL_HEAD") state_after_exact=(actual==control_after && result.published.back()==control_first);
    else state_after_exact=(actual==control_final && result.published.back()==control_first);
  } else {
    run_prefill_suffix(0);
    Require(first_id_published && request.position() == input_length,
            "Q10 Decode recovery did not establish the Prefill state");
    const std::size_t position = request.position();
    const std::int64_t feedback = result.published.back();
    const std::vector<float> decode_input = LookupEmbedding({feedback});
    const q712::Rope d_rope{{static_cast<std::int64_t>(position),
                             static_cast<std::int64_t>(position),
                             static_cast<std::int64_t>(position)}};
    bool caught = false;
    fault_before=Q10EffectiveStateBytes(request.Snapshot());
    fault_published_before=result.published.size(); fault_feedback_before=result.feedback.size();
    Q10SaveBytes(output+"/failure_before.bin",fault_before);
    try {
      (void)Q10ExecuteStep(request,decode_input.data(),1,position,&d_rope,engines,backend,true,bq622::overlap_decode,1,-1,nullptr,true,nullptr,nullptr);
      Require(false, "Q10 Decode head fault did not fire");
    } catch (const std::exception& ex) {
      caught = true;
      failure_message = ex.what();
      committed_before_failure = request.position();
      published_before_failure = result.published.size();
      feedback_before_failure = result.feedback.size();
      lease_released = shard->FaultLeaseReleased();
      workers_quiescent = g_bq54_workers != nullptr && g_bq54_workers->quiescent();
      const auto actual=Q10EffectiveStateBytes(request.Snapshot());
      Q10SaveBytes(output+"/failure_after.bin",actual);
      state_before_exact=(fault_before==control_before && actual==fault_before);
      Require(state_before_exact && result.published.size()==fault_published_before && result.feedback.size()==fault_feedback_before,"Q10 Decode failure changed effective state or publication bytes");
      Require(failure_message.find("BQ58_HEAD_FAULT_DRAINED") != std::string::npos &&
                  request.position() == position && lease_released && workers_quiescent,
              "Q10 Decode head rollback/lease evidence is incomplete");
      bq58::head_fault_detected = false;
    }
    Require(caught && result.published.size() == published_before_failure,
            "Q10 Decode recovery did not keep the failed ID private");
    const auto retry_head=Q10ExecuteStep(request,decode_input.data(),1,position,&d_rope,engines,backend,true,bq622::overlap_decode,1,-1,nullptr,false,nullptr,nullptr);
    result.published.push_back(retry_head.token_id);
    result.feedback.push_back(feedback);
    ++result.decode_steps;
    result.last_publish_ns = MonotonicNs(Clock::now());
    result.stop_reason = "recovery_decode_retry";
    const auto actual=Q10EffectiveStateBytes(request.Snapshot());
    Q10SaveBytes(output+"/retry_after.bin",actual);
    state_after_exact=(actual==control_after && retry_head.token_id==control_next);
  }
  Require(state_after_exact,"Q10 recovery retry differs from no-fault effective state or token");
  result.prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - prefill_begin).count();
  result.committed = request.position();
  result.return_ns = MonotonicNs(Clock::now());
  result.total_ms = result.prefill_ms;
  result.state_digest = CommittedStateProbeJson(request.Snapshot());
  std::ostringstream recovery;
  recovery << "{\"schema\":\"Q10_RECOVERY_V1\",\"case\":" << Quote(recovery_case)
           << ",\"prefill_validate_head\":" << Quote(prefill_overlap ? "OVERLAP" : "SERIAL")
           << ",\"decode_validate_head\":" << Quote(bq622::overlap_decode ? "OVERLAP_D" : "SERIAL")
           << ",\"failure\":" << Quote(failure_message)
           << ",\"committed_before_failure\":" << committed_before_failure
           << ",\"committed_after_retry\":" << request.position()
           << ",\"published_before_failure\":" << published_before_failure
           << ",\"published_after_retry\":" << result.published.size()
           << ",\"feedback_before_failure\":" << feedback_before_failure
           << ",\"feedback_after_retry\":" << result.feedback.size()
           << ",\"head_fault_lease_released\":" << (lease_released ? "true" : "false")
           << ",\"worker_quiescent_after_failure\":" << (workers_quiescent ? "true" : "false")
           << ",\"failure_state_bytes_equal_control\":" << (state_before_exact ? "true" : "false")
           << ",\"retry_state_bytes_equal_control\":" << (state_after_exact ? "true" : "false")
           << ",\"same_engine_request_position\":true,\"same_position_retry\":true,\"steps\":[";
  for (std::size_t i = 0; i < recovery_steps.size(); ++i)
    recovery << (i ? "," : "") << recovery_steps[i];
  recovery << "]}";
  result.recovery_json = recovery.str();
  const auto after_telemetry = ReadTelemetry712();
  const auto counts = VisionCountsNow712(engines);
  const std::string route = Q10TextResultJson(
      result, mode, input_length, counts.graphs - graph_before,
      counts.nodes - node_before, counts.runs - run_before,
      capacity, prefill_width, before_telemetry, after_telemetry);
  request.Close();
  Require(g_bq54_workers->quiescent(), "Q10 recovery workers not quiescent before close");
  g_bq54_workers->Close();
  std::size_t closed = 0;
  for (auto& engine : engines) {
    (void)engine->Close();
    closed += engine->close_success_count;
  }
  graphs.CloseAndRecord();
  Require(shard->Close(), "Q10 recovery language head close failed");
  g_active_language_head_backend = nullptr;
  Require(closed == expected_contexts && g_bq54_workers->closed(),
          "Q10 recovery owner close coverage invalid");
  MakeDir(output);
  WriteText(output + "/Q10_READY.json", "{\"mode\":\"RECOVERY\"}\n");
  WriteText(output + "/route_report.json", route + "\n");
  return route;
}
