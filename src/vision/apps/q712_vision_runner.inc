// Included by the isolated Build003 runner after its resource and snapshot helpers.
struct VisionFixture712 {
  std::vector<std::int64_t> ids;
  std::vector<float> features;
  std::vector<q712::Rope> rope;
  std::vector<float> expected_hidden;
  std::int64_t delta;
};

VisionFixture712 LoadVisionFixture712(bool audit) {
  const char* root = std::getenv("Q712_FIXTURE");
  Require(root && root[0] == '/', "Q712_FIXTURE must be an absolute path");
  const std::string stem = std::string(root) + "/A.";
  auto ids = ReadI64(stem + "ids.bin");
  auto features = ReadF32(stem + "features.bin");
  const auto thw = ReadI64(stem + "thw.bin");
  const auto delta = ReadI64(stem + "delta.bin");
  Require(ids.size() == q712::kPrompt && features.size() == 196u * kHidden &&
          thw.size() == 3 * q712::kPrompt && delta == std::vector<std::int64_t>{q712::kDelta},
          "Q712 frozen fixture shape or signed delta mismatch");
  Require(std::all_of(features.begin(), features.end(), [](float x) { return std::isfinite(x); }),
          "Q712 nonfinite feature");
  std::vector<q712::Rope> rope(q712::kPrompt);
  for (std::size_t row = 0; row < ids.size(); ++row) {
    Require((ids[row] == q712::kImageToken) == (row >= 4 && row < 200),
            "Q712 placeholder range mismatch");
    rope[row] = {{thw[row], thw[q712::kPrompt + row], thw[2 * q712::kPrompt + row]}};
    Require(rope[row] == q712::FixtureRope(row), "Q712 unexpected fixture rope coordinates");
  }
  std::vector<float> expected;
  if (audit) {
    expected = ReadF32(stem + "hidden.bin");
    Require(expected.size() == q712::kPrompt * kHidden, "Q712 audit hidden file has wrong shape");
  }
  return {std::move(ids), std::move(features), std::move(rope), std::move(expected), delta.front()};
}

struct VisionRequest712 {
  std::uint64_t accept_ns;
  std::uint64_t assembled_ns;
  std::uint64_t blocks_end_ns;
  std::uint64_t published_ns;
  std::uint64_t decode_start_ns;
  std::uint64_t decode_end_ns;
  std::uint64_t finished_ns = 0;
  std::vector<std::int64_t> published_ids;
  std::vector<std::array<std::int64_t, 5>> decoded_from;
  std::vector<std::uint64_t> publication_ns;
  std::string stop_reason;
  std::int64_t first_id = -1;
  std::int64_t decode_id = -1;
  std::size_t graph_calls = 0;
  std::size_t prefill_calls = 0;
  std::size_t mm_nodes = 0;
  std::size_t mm_runs = 0;
  std::size_t committed = 0;
  std::vector<float> block25;
  language_output::LanguageOutput prefill;
  language_output::LanguageOutput decode;
};

struct VisionCounts712 {
  std::size_t graphs = 0;
  std::size_t nodes = 0;
  std::size_t runs = 0;
};

VisionCounts712 VisionCountsNow712(const std::vector<std::unique_ptr<MatmulEngine>>& engines) {
  VisionCounts712 out;
  for (const auto& e : engines) {
    out.graphs += e->ffn_prefill_graph->successful_runs();
    out.nodes += e->q510_actual_calls;
    out.runs += e->q510_sdk_calls;
  }
  return out;
}

void LogVisionBlock712(const std::string& root, const char* phase, std::size_t start, std::size_t m,
                       std::size_t committed, std::size_t published_ids, const q712::Rope& first,
                       const q712::Rope& last,
                       const VisionCounts712& before, const VisionCounts712& after) {
  std::ostringstream row;
  row << "{\"phase\":" << Quote(phase) << ",\"start\":" << start << ",\"m\":" << m
      << ",\"committed\":" << committed << ",\"published\":" << published_ids
      << ",\"ffn_graph_calls\":" << after.graphs - before.graphs
      << ",\"matmul_nodes\":" << after.nodes - before.nodes
      << ",\"matmul_runs\":" << after.runs - before.runs
      << ",\"first_thw\":[" << first[0] << ',' << first[1] << ',' << first[2] << ']'
      << ",\"last_thw\":[" << last[0] << ',' << last[1] << ',' << last[2] << "]}";
  AppendOwnedText(root + "/blocks.jsonl", row.str() + "\n");
}

bool VisionCheckpoint712(std::size_t n) {
  return n == 25 || n == 50 || n == 200 || n == 201 || n == 220 || n == 221;
}

std::vector<float> RunVisionLayers712(const float* input, std::size_t m, std::size_t position,
                                      state::RequestState::Transaction& tx,
                                      const q712::Rope* rope,
                                      std::vector<std::unique_ptr<MatmulEngine>>& engines,
                                      bool inject) {
  std::vector<float> current;
  q4::Bq58BlockOutputProof proof;
  for (std::size_t layer = 0; layer < engines.size(); ++layer) {
    const bool trigger = inject && layer == 11;
    auto result = engines[layer]->Run(input, m, position, tx, trigger, &proof, rope);
    Require(result.finite && result.output.size() == m * kHidden, "Q712 invalid Block output");
    current = std::move(result.output);
    proof = result.output_proof;
    input = current.data();
  }
  return current;
}

language_output::LanguageOutput VisionHead712(bq58::ShardedLanguageHeadBackend& head, const float* row,
                                               std::size_t position) {
  head.SetCallPosition(static_cast<int>(position));
  return language_output::EvaluateLanguageOutput(
      row, g_final_norm_weight.data(), g_embedding_table.data(), 248320, kHidden, 1.0e-6f,
      false, &head, true, true);
}

void SaveVisionStep712(const std::string& stem, const language_output::LanguageOutput& data) {
  Require(data.normalized_hidden.size() == kHidden && data.logits.size() == 248320,
          "Q712 failed to retain full logits and normalized hidden");
  WriteOwnedBytes(stem + ".hidden.bin", data.normalized_hidden.data(), kHidden * sizeof(float));
  WriteOwnedBytes(stem + ".logits.bin", data.logits.data(), 248320u * sizeof(float));
}

void ConfirmGdnSeed712(const state::StateSnapshot& preceding, const state::RequestState::Transaction& tx) {
  for (const auto& before : preceding.layers) {
    if (!IsGdnLayer(before.layer_index)) continue;
    const auto& seed = tx.ReadLayer(before.layer_index);
    Require(ExactVector(seed.convolution_history, before.convolution_history) &&
            ExactVector(seed.recurrent_matrix, before.recurrent_matrix),
            "Q712 GDN seed differs from the preceding commit");
    Require(std::any_of(seed.convolution_history.begin(), seed.convolution_history.end(),
                        [](float v) { return v != 0.0f; }) &&
            std::any_of(seed.recurrent_matrix.begin(), seed.recurrent_matrix.end(),
                        [](float v) { return v != 0.0f; }), "Q712 missing nonzero GDN state");
  }
}

struct GenerationPolicy72 {
  std::size_t cap = 0;  // Zero selects one fixed-feedback diagnostic step.
  std::int64_t fixed_feedback = q712::kFeedback;
  bool dump_handoff = false;
};

struct VisionAudit712 {
  bool enabled = false;
  bool dump = false;
  bool perturb_last_row = false;
  bool fail_second_chunk = false;
  bool fail_decode_before_commit = false;
};

VisionRequest712 RunVisionRequest712(const VisionFixture712& fixture,
                                    bool chunked, const std::string& root,
                                    std::vector<std::unique_ptr<MatmulEngine>>& engines,
                                    bq58::ShardedLanguageHeadBackend& head,
                                    state::RequestState& request, const VisionAudit712& audit,
                                    const GenerationPolicy72& generation = {}) {
  VisionRequest712 out{};
  Require(generation.cap <= 16 && fixture.features.size() == 196u * kHidden &&
          request.capacity() >= q712::kPrompt + (generation.cap ? generation.cap - 1 : 1),
          "Q72 vision request capacity or features");
  out.published_ids.reserve(generation.cap ? generation.cap : 2);
  out.publication_ns.reserve(generation.cap ? generation.cap : 2);
  out.decoded_from.reserve(generation.cap ? generation.cap - 1 : 1);
  const auto counters = VisionCountsNow712(engines);
  const auto head_before = head.calls();
  out.accept_ns = MonotonicNs(Clock::now());
  request.Reset();
  auto input = LookupEmbedding(fixture.ids);
  std::copy(fixture.features.begin(), fixture.features.end(), input.begin() + 4u * kHidden);
  out.assembled_ns = MonotonicNs(Clock::now());
  if (audit.enabled) {
    MakeDir(root);
    Require(ZeroSnapshot(request.Snapshot()), "Q712 dirty state before first row");
    if (!ExactVector(input, fixture.expected_hidden)) {
      const auto first = std::mismatch(input.begin(), input.end(), fixture.expected_hidden.begin(),
        [](float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; });
      Require(false, "Q712 input byte mismatch, index " + std::to_string(first.first - input.begin()));
    }
  }
  if (generation.dump_handoff) {
    WriteOwnedBytes(root + "/assembled.bin", input.data(), input.size() * sizeof(float));
    WriteOwnedBytes(root + "/hidden_row4.bin", input.data() + 4u * kHidden, kHidden * sizeof(float));
  }
  if (audit.perturb_last_row) input[49u * kHidden] += 1.0f;
  const std::size_t limit = audit.perturb_last_row ? 50 : q712::kPrompt;
  for (std::size_t s = 0; s < limit;) {
    const auto m = q712::PromptWidth(chunked, s);
    const auto end = s + m;
    const bool last = end == q712::kPrompt;
    const bool inject = audit.fail_second_chunk && s == 25;
    const auto before = audit.enabled ? VisionCountsNow712(engines) : VisionCounts712{};
    const bool inspect_seed = audit.enabled && (s == 25 || s == 40 || s == 200);
    const auto previous = (inspect_seed || inject) ? request.Snapshot() : state::StateSnapshot{};
    try {
      auto tx = request.BeginTransaction(s, m);
      if (inspect_seed) ConfirmGdnSeed712(previous, tx);
      auto hidden = RunVisionLayers712(input.data() + s * kHidden, m, s, tx,
                                       fixture.rope.data() + s, engines, inject);
      if (audit.enabled && chunked && s == 25) out.block25 = hidden;
      if (last) {
        out.blocks_end_ns = MonotonicNs(Clock::now());
        out.prefill = VisionHead712(head, hidden.data() + (m - 1) * kHidden, end - 1);
      }
      tx.Commit();
      if (last) {
        out.first_id = out.prefill.token_id;
        out.published_ids.push_back(out.first_id);
        out.published_ns = MonotonicNs(Clock::now());
        out.publication_ns.push_back(out.published_ns);
      }
    } catch (const std::runtime_error& error) {
      if (!inject || std::string(error.what()) != "BQ3_INJECTED_AFTER_MIXER_STATE_STAGE") throw;
      Require(out.first_id < 0 && head.calls() == head_before && request.position() == s &&
              ExactSnapshot(previous, request.Snapshot()) && g_bq54_workers->quiescent(),
              "Q712 second-chunk rollback changed committed prefix or publication");
      AppendOwnedText(root + "/faults.jsonl",
          "{\"kind\":\"second_chunk_before_commit\",\"start\":25,\"m\":25,\"layer\":11,"
          "\"committed\":25,\"published\":0,\"snapshot_equal\":true,\"original_error\":" +
          Quote(error.what()) + "}\n");
      request.Reset();
      Require(ZeroSnapshot(request.Snapshot()), "Q712 failed to reset whole incomplete prompt");
      AppendOwnedText(root + "/faults.jsonl", "{\"kind\":\"whole_prompt_reset\",\"committed\":0}\n");
      return out;
    }
    Require(!inject && request.position() == end && (last || out.first_id < 0),
            "Q712 wrong commit or premature publication");
    if (audit.enabled) {
      LogVisionBlock712(root, "P", s, m, end, last ? 1 : 0, fixture.rope[s], fixture.rope[end - 1],
                        before, VisionCountsNow712(engines));
      if (audit.dump && VisionCheckpoint712(end)) SaveState(root, request.Snapshot(), end, true);
    }
    ++out.prefill_calls;
    s = end;
  }

  if (audit.perturb_last_row) return out;
  const auto prefill_done = VisionCountsNow712(engines);
  out.graph_calls = prefill_done.graphs - counters.graphs;
  out.mm_nodes = prefill_done.nodes - counters.nodes;
  out.mm_runs = prefill_done.runs - counters.runs;
  Require(out.graph_calls == (chunked ? 192u : 0u) && out.prefill_calls == (chunked ? 28u : 220u),
          "Q712 route mixed the planned block schedule or FFN backends");
  Require(out.mm_nodes == out.prefill_calls * 108 - out.graph_calls * 2 &&
          out.mm_runs == out.prefill_calls * 276 - out.graph_calls * 6,
          "Q712 request MatMul coverage mismatch");
  if (audit.dump || generation.dump_handoff) SaveVisionStep712(root + "/P219", out.prefill);
  if (generation.cap) {
    const std::set<std::int64_t> stopset{248044, 248046};
    while (!language_output::ShouldStopGreedyAfterSelection(
        out.published_ids.back(), out.published_ids.size(), generation.cap, stopset)) {
      const auto physical = request.position();
      const auto token = out.published_ids.back();
      const auto rotary = static_cast<std::int64_t>(physical) + fixture.delta;
      const q712::Rope rope{{rotary, rotary, rotary}};
      Require(physical == q712::kPrompt + out.published_ids.size() - 1 &&
              rope == q712::FixtureRope(physical), "Q72 autonomous physical/rotary position mismatch");
      auto tx = request.BeginTransaction(physical, 1);
      const auto input_token = LookupEmbedding({token});
      const auto row = RunVisionLayers712(input_token.data(), 1, physical, tx, &rope, engines, false);
      const auto head_out = VisionHead712(head, row.data(), physical);
      tx.Commit();
      out.published_ids.push_back(head_out.token_id);
      out.publication_ns.push_back(MonotonicNs(Clock::now()));
      out.decoded_from.push_back({{static_cast<std::int64_t>(physical), token, rope[0], rope[1], rope[2]}});
    }
    const auto stop = out.published_ids.back();
    out.finished_ns = MonotonicNs(Clock::now());
    out.stop_reason = stopset.count(stop) ? "stopset_token_" + std::to_string(stop) : "max_new_tokens";
    out.committed = request.position();
    const auto after = VisionCountsNow712(engines);
    Require(after.graphs == prefill_done.graphs &&
            after.nodes - prefill_done.nodes == out.decoded_from.size() * 108 &&
            after.runs - prefill_done.runs == out.decoded_from.size() * 276 &&
            out.committed == q712::kPrompt + out.published_ids.size() - 1 &&
            head.calls() == head_before + out.published_ids.size(),
            "Q72 autonomous head, Decode, or commit count mismatch");
    return out;
  }

  const auto dpos = request.position();
  const auto d_rotary = static_cast<std::int64_t>(dpos) + fixture.delta;
  const q712::Rope d_rope{{d_rotary, d_rotary, d_rotary}};
  Require(dpos == q712::kPrompt && d_rope == q712::FixtureRope(dpos),
          "Q712 Decode position does not match committed Prefill");
  const auto audit_previous = audit.enabled ? request.Snapshot() : state::StateSnapshot{};
  const auto attempt_decode = [&](bool inject) {
    out.decode_start_ns = MonotonicNs(Clock::now());
    auto tx = request.BeginTransaction(dpos, 1);
    if (audit.enabled) ConfirmGdnSeed712(audit_previous, tx);
    const auto feedback = LookupEmbedding({generation.fixed_feedback});
    auto hidden = RunVisionLayers712(feedback.data(), 1, dpos, tx, &d_rope, engines, false);
    auto decode = VisionHead712(head, hidden.data(), dpos);
    if (inject) throw std::runtime_error("Q712_D220_INJECTED_AFTER_HEAD_BEFORE_COMMIT");
    tx.Commit();
    out.decode_id = decode.token_id;
    out.published_ids.push_back(out.decode_id);
    out.decode_end_ns = MonotonicNs(Clock::now());
    out.publication_ns.push_back(out.decode_end_ns);
    out.decoded_from.push_back({{static_cast<std::int64_t>(dpos), generation.fixed_feedback,
                                 d_rope[0], d_rope[1], d_rope[2]}});
    out.decode = std::move(decode);
  };
  if (audit.fail_decode_before_commit) {
    try {
      attempt_decode(true);
      throw std::logic_error("Q712 missed requested Decode fault injection");
    } catch (const std::runtime_error& error) {
      if (std::string(error.what()) != "Q712_D220_INJECTED_AFTER_HEAD_BEFORE_COMMIT") throw;
      Require(request.position() == dpos && out.decode_id < 0 && out.first_id >= 0 &&
              ExactSnapshot(audit_previous, request.Snapshot()) && g_bq54_workers->quiescent(),
              "Q712 Decode rollback changed committed state or published IDs");
      AppendOwnedText(root + "/faults.jsonl",
          "{\"kind\":\"decode_before_commit\",\"start\":220,\"committed\":220,\"published\":1,"
          "\"snapshot_equal\":true,\"original_error\":" + Quote(error.what()) + "}\n");
    }
  }
  const auto decode_before = VisionCountsNow712(engines);
  attempt_decode(false);
  const auto decode_after = VisionCountsNow712(engines);
  Require(decode_after.graphs == decode_before.graphs && decode_after.nodes - decode_before.nodes == 108
          && decode_after.runs - decode_before.runs == 276, "Q712 Decode did not use full single-row kernels");
  out.committed = request.position();
  Require(out.committed == 221 && out.decode_id >= 0, "Q712 Decode must append exactly one position");
  if (audit.enabled)
    LogVisionBlock712(root, "D", dpos, 1, out.committed, 2, d_rope, d_rope, decode_before, decode_after);
  if (generation.dump_handoff) SaveVisionStep712(root + "/D220", out.decode);
  if (audit.dump) {
    SaveVisionStep712(root + "/D220", out.decode);
    SaveState(root, request.Snapshot(), out.committed, true);
  }
  return out;
}

std::string ReadTelemetry712() {
  std::ostringstream out;
  out << '{';
  const auto read = [&](const std::string& path, const std::string& name, bool& first) {
    std::ifstream file(path);
    std::string value;
    if (!std::getline(file, value)) return;
    if (!first) out << ',';
    first = false;
    out << Quote(name) << ':' << Quote(value);
  };
  bool first = true;
  for (int policy : {4, 6}) {
    const std::string root = "/sys/devices/system/cpu/cpufreq/policy" + std::to_string(policy);
    for (const auto* var : {"scaling_cur_freq", "scaling_governor", "scaling_min_freq", "scaling_max_freq"})
      read(root + "/" + var, "cpu" + std::to_string(policy) + "." + var, first);
  }
  for (const auto* var : {"cur_freq", "governor", "min_freq", "max_freq"})
    read(std::string("/sys/class/devfreq/fdab0000.npu/") + var, std::string("npu.") + var, first);
  for (int i = 0; i < 16; ++i)
    read("/sys/class/thermal/thermal_zone" + std::to_string(i) + "/temp", "thermal" + std::to_string(i), first);
  out << '}';
  return out.str();
}

std::string VisionResult712(const VisionRequest712& value, const std::string& label, bool chunked,
                            std::size_t pair, const std::string& before, const std::string& after) {
  std::ostringstream json;
  json << "{\"label\":" << Quote(label) << ",\"pair\":" << pair
       << ",\"route\":" << Quote(chunked ? "CHUNK25" : "ROW1")
       << ",\"accept_ns\":" << value.accept_ns << ",\"assembled_ns\":" << value.assembled_ns
       << ",\"blocks_end_ns\":" << value.blocks_end_ns << ",\"first_id_published_ns\":" << value.published_ns
       << ",\"decode_start_ns\":" << value.decode_start_ns << ",\"decode_end_ns\":" << value.decode_end_ns
       << ",\"first_id\":" << value.first_id << ",\"decode_id\":" << value.decode_id
       << ",\"fixed_feedback\":" << q712::kFeedback << ",\"committed\":" << value.committed
       << ",\"prefill_calls\":" << value.prefill_calls << ",\"prefill_graph_calls\":" << value.graph_calls
       << ",\"prefill_matmul_nodes\":" << value.mm_nodes << ",\"prefill_matmul_runs\":" << value.mm_runs
       << ",\"system_before\":" << before << ",\"system_after\":" << after << '}';
  return json.str();
}

std::string RunQ712Vision(const std::string& mode, const std::string& output,
                          std::vector<std::unique_ptr<MatmulEngine>>& engines, bq5117::GraphRuntime& graphs,
                          language_output::HeadBackend& backend, std::size_t expected_contexts,
                          double matmul_init_ms, double graph_init_ms) {
  Require(mode == "CHECKS" || mode == "TIMING", "Q712_MODE must be CHECKS or TIMING");
  auto* head = dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
  Require(head && engines.size() == 24 && g_bq54_gdn_execution_context.parallel_heads &&
          g_timing_fastpath && !g_collect_profile && bq510::options.state_reuse &&
          bq642::neon_prefill && bq622::simd_decode, "Q712 frozen owner and timing configuration");
  const auto fixture = LoadVisionFixture712(mode == "CHECKS");
  state::RequestState request(g_active_layers, q712::kCapacity);
  const std::string ready = output + "/Q712_READY.json";
  WriteText(ready + ".tmp", "{\"pid\":" + std::to_string(getpid()) +
            ",\"mode\":" + Quote(mode) + ",\"monotonic_ns\":" + std::to_string(MonotonicNs(Clock::now())) + "}\n");
  Require(std::rename((ready + ".tmp").c_str(), ready.c_str()) == 0, "Q712 READY rename");
  std::exception_ptr failure;
  try {
    if (mode == "CHECKS") {
      const auto run = [&](const std::string& name, bool chunked, VisionAudit712 audit) {
        const auto value = RunVisionRequest712(fixture, chunked, output + "/" + name, engines, *head, request, audit);
        if (value.committed)
          AppendOwnedText(output + "/requests.jsonl", VisionResult712(value, name, chunked, 0, "null", "null") + "\n");
        return value;
      };
      (void)run("ROW1", false, {true, true, false, false, false});
      const auto control = run("CHUNK25", true, {true, true, false, false, false});
      const auto clean_state = request.Snapshot();
      const auto changed = run("causality", true, {true, false, true, false, false});
      Require(changed.block25.size() == 25u * kHidden && control.block25.size() == changed.block25.size(),
              "Q712 causal replay hidden shape");
      WriteOwnedBytes(output + "/causal_original.bin", control.block25.data(), control.block25.size() * sizeof(float));
      WriteOwnedBytes(output + "/causal_perturbed.bin", changed.block25.data(), changed.block25.size() * sizeof(float));
      Require(std::memcmp(control.block25.data(), changed.block25.data(), 24u * kHidden * sizeof(float)) == 0 &&
              std::memcmp(control.block25.data() + 24u * kHidden, changed.block25.data() + 24u * kHidden,
                          kHidden * sizeof(float)) != 0,
              "Q712 second block causal prefix changed or intervention had no effect");
      (void)run("injected_chunk", true, {true, false, false, true, false});
      const auto clean = run("clean_after_chunk_failure", true, {true, false, false, false, false});
      const auto matches_control = [&](const VisionRequest712& value) {
        Require(value.first_id == control.first_id && value.decode_id == control.decode_id &&
                ExactVector(value.prefill.logits, control.prefill.logits) &&
                ExactVector(value.decode.logits, control.decode.logits) &&
                ExactSnapshot(clean_state, request.Snapshot(), false),
                "Q712 clean/retried request differs from independent no-fault control");
      };
      matches_control(clean);
      const auto retry = run("injected_decode_retry", true, {true, false, false, false, true});
      matches_control(retry);
      WriteText(output + "/engineering.json",
                "{\"causal_prefix_exact\":true,\"clean_after_chunk_matches\":true,\"decode_retry_matches\":true}\n");
    } else {
      const auto run = [&](bool chunked, const std::string& label, std::size_t pair) {
        const auto before = ReadTelemetry712();
        const auto value = RunVisionRequest712(fixture, chunked, "", engines, *head, request, {});
        const auto after = ReadTelemetry712();
        AppendOwnedText(output + "/requests.jsonl", VisionResult712(value, label, chunked, pair, before, after) + "\n");
        Require(value.first_id == q712::kFeedback && value.decode_id == 248046,
                "Q712 timing request no longer matches qualified IDs");
      };
      for (int i = 0; i < 2; ++i) {
        run(false, "WARMUP", 0);
        run(true, "WARMUP", 0);
      }
      for (std::size_t pair = 1; pair <= 6; ++pair) {
        const bool chunk_first = pair % 2 == 0;
        run(chunk_first, "MEASURE", pair);
        run(!chunk_first, "MEASURE", pair);
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  request.Close();
  Require(g_bq54_workers->quiescent(), "Q712 workers not drained before close");
  g_bq54_workers->Close();
  std::size_t closed = 0;
  for (auto& e : engines) {
    (void)e->Close();
    closed += e->close_success_count;
  }
  graphs.CloseAndRecord();
  Require(head->Close(), "Q712 Graph head close failed");
  g_active_language_head_backend = nullptr;
  Require(closed == expected_contexts && g_bq54_workers->closed(), "Q712 owner close coverage invalid");
  if (failure) std::rethrow_exception(failure);
  std::ostringstream json;
  json << "{\"schema\":\"Q712_ROUTE_V1\",\"mode\":" << Quote(mode)
       << ",\"binary_sha256\":" << Quote(g_binary_sha) << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
       << ",\"matmul_init_ms\":" << matmul_init_ms << ",\"graph_init_ms\":" << graph_init_ms
       << ",\"matmul_closed\":" << closed << ",\"ffn_graphs_closed\":24,\"head_graphs_closed\":3"
       << ",\"workers_closed\":true,\"capacity\":256,\"prompt_rows\":220,\"profile\":\"OFF\"}";
  return json.str();
}
