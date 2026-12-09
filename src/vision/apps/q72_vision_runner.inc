constexpr std::size_t kRgb72 = 448u * 448u * 3u;
constexpr std::size_t kFeature72 = 196u * 1024u;
constexpr const char* kQuestion72 = "Is this a kitchen? Answer yes or no.";

void CheckRknn72(const char* api, int rc) {
  if (rc != RKNN_SUCC) throw std::runtime_error(std::string(api) + " rc=" + std::to_string(rc));
}

struct Context72 {
  rknn_context value = 0;
  Context72() = default;
  Context72(const Context72&) = delete;
  Context72& operator=(const Context72&) = delete;
  ~Context72() { if (value) (void)Close(); }
  int Close() {
    const auto handle = value;
    value = 0;
    return handle ? rknn_destroy(handle) : RKNN_SUCC;
  }
};

struct OutputLease72 {
  rknn_context context;
  rknn_output output{};
  bool active = false;
  ~OutputLease72() { if (active) (void)Release(); }
  int Release() {
    active = false;
    return rknn_outputs_release(context, 1, &output);
  }
};

class VisionEncoder72 {
 public:
  explicit VisionEncoder72(const std::string& model) {
    CheckRknn72("vision rknn_init", rknn_init(&context_.value, const_cast<char*>(model.c_str()), 0, 0, nullptr));
    CheckRknn72("vision set_core_mask", rknn_set_core_mask(context_.value, RKNN_NPU_CORE_0_1_2));
    rknn_input_output_num count{};
    CheckRknn72("vision query IO count", rknn_query(context_.value, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)));
    Require(count.n_input == 1 && count.n_output == 1, "Q72 visual IO count");
    CheckRknn72("vision query input", rknn_query(context_.value, RKNN_QUERY_INPUT_ATTR, &in_, sizeof(in_)));
    CheckRknn72("vision query output", rknn_query(context_.value, RKNN_QUERY_OUTPUT_ATTR, &out_, sizeof(out_)));
    native_rc_ = rknn_query(context_.value, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &native_, sizeof(native_));
    const auto input = AttrDims(in_);
    const auto output = AttrDims(out_);
    Require(in_.fmt == RKNN_TENSOR_NHWC && in_.type == RKNN_TENSOR_FLOAT16 &&
            input == std::vector<uint32_t>({1,448,448,3}) && in_.n_elems == kRgb72 &&
            out_.type == RKNN_TENSOR_FLOAT16 && output == std::vector<uint32_t>({196,1024}) &&
            out_.n_elems == kFeature72 && out_.size == kFeature72 * 2 &&
            (native_rc_ != RKNN_SUCC || native_.type == RKNN_TENSOR_FLOAT16),
            "Q72 visual IO attr mismatch");
    CheckRknn72("vision query SDK", rknn_query(context_.value, RKNN_QUERY_SDK_VERSION, &version_, sizeof(version_)));
    mem_rc_ = rknn_query(context_.value, RKNN_QUERY_MEM_SIZE, &memory_, sizeof(memory_));
  }

  std::vector<float> Run(cv::Mat& rgb) {
    Require(rgb.isContinuous() && rgb.type() == CV_8UC3 && rgb.total() * rgb.elemSize() == kRgb72,
            "Q72 vision expects contiguous RGB U8");
    std::vector<float> features(kFeature72);
    rknn_input input{};
    input.buf = rgb.data;
    input.size = kRgb72;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    CheckRknn72("vision inputs_set", rknn_inputs_set(context_.value, 1, &input));
    CheckRknn72("vision run", rknn_run(context_.value, nullptr));
    OutputLease72 lease{context_.value};
    lease.output.want_float = 1;
    CheckRknn72("vision outputs_get", rknn_outputs_get(context_.value, 1, &lease.output, nullptr));
    lease.active = true;
    Require(lease.output.buf && lease.output.size == features.size() * sizeof(float), "Q72 vision FP32 output size");
    std::memcpy(features.data(), lease.output.buf, features.size() * sizeof(float));
    CheckRknn72("vision outputs_release", lease.Release());
    Require(std::all_of(features.begin(), features.end(), [](float x) { return std::isfinite(x); }),
            "Q72 nonfinite vision output");
    ++calls_;
    return features;
  }

  std::size_t calls() const { return calls_; }
  int Close() { return context_.Close(); }
  std::string Info() const {
    std::ostringstream out;
    out << "{\"sdk\":" << Quote(version_.api_version) << ",\"driver\":" << Quote(version_.drv_version)
        << ",\"opencv\":" << Quote(CV_VERSION) << ",\"core_mask\":7,\"input_query\":{\"type\":\"FP16\",\"fmt\":\"NHWC\",\"size\":"
        << in_.size << ",\"size_with_stride\":" << in_.size_with_stride
        << "},\"output_query\":{\"type\":\"FP16\",\"size\":" << out_.size
        << ",\"native_rc\":" << native_rc_ << ",\"native_stride_bytes\":" << native_.size_with_stride
        << "},\"supplied_input\":\"UINT8 NHWC\",\"pass_through\":0,\"returned_output\":\"FP32\",\"returned_bytes\":802816"
        << ",\"query_mem_rc\":" << mem_rc_ << ",\"weight_bytes\":" << memory_.total_weight_size
        << ",\"internal_bytes\":" << memory_.total_internal_size
        << ",\"dma_bytes\":" << memory_.total_dma_allocated_size << '}';
    return out.str();
  }
 private:
  Context72 context_;
  rknn_tensor_attr in_{}, out_{}, native_{};
  rknn_sdk_version version_{};
  rknn_mem_size memory_{};
  int native_rc_ = -1, mem_rc_ = -1;
  std::size_t calls_ = 0;
};

std::unique_ptr<VisionEncoder72> g_q11_vision_owner;
std::uint64_t g_q11_vision_begin=0, g_q11_vision_ready=0;

class BadJpeg72 : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Budget is checked from JPEG SOF before OpenCV can allocate decoded pixels.
void Q11JpegBudget72(const std::vector<std::uint8_t>& image) {
  if (image.size()<4 || image.size()>8u*1024u*1024u || image[0]!=0xff || image[1]!=0xd8)
    throw BadJpeg72("JPEG size or signature outside Q11 budget");
  for (std::size_t i=2; i+3<image.size();) {
    if (image[i++]!=0xff) throw BadJpeg72("invalid JPEG marker");
    while (i<image.size() && image[i]==0xff) ++i;
    if (i>=image.size()) break;
    const unsigned marker=image[i++];
    if (marker==0xd9 || marker==0xda) break;
    if (marker==0x01 || (marker>=0xd0 && marker<=0xd7)) continue;
    if (i+2>image.size()) break;
    const std::size_t length=(static_cast<std::size_t>(image[i])<<8)|image[i+1];
    if (length<2 || length>image.size()-i) throw BadJpeg72("invalid JPEG segment length");
    const bool sof=(marker>=0xc0 && marker<=0xcf && marker!=0xc4 && marker!=0xc8 && marker!=0xcc);
    if (sof) {
      if (length<8) throw BadJpeg72("invalid JPEG SOF");
      const std::size_t h=(static_cast<std::size_t>(image[i+3])<<8)|image[i+4];
      const std::size_t w=(static_cast<std::size_t>(image[i+5])<<8)|image[i+6];
      if (!w || !h || w>8192 || h>8192 || w*h>16777216u) throw BadJpeg72("JPEG dimensions exceed Q11 budget");
      return;
    }
    i+=length;
  }
  throw BadJpeg72("JPEG SOF missing");
}

cv::Mat Preprocess72(const std::vector<std::uint8_t>& image) {
  if (image.size() < 2 || image[0] != 0xff || image[1] != 0xd8)
    throw BadJpeg72("JPEG signature invalid");
  cv::Mat decoded;
  try {
    decoded = cv::imdecode(image, cv::IMREAD_COLOR);
  } catch (const cv::Exception& error) {
    throw BadJpeg72(error.what());
  }
  if (decoded.empty()) throw BadJpeg72("OpenCV JPEG decode returned no pixels");
  cv::cvtColor(decoded, decoded, cv::COLOR_BGR2RGB);
  const int side = std::max(decoded.rows, decoded.cols);
  cv::Mat square(side, side, CV_8UC3, cv::Scalar(128,128,128));
  decoded.copyTo(square(cv::Rect((side-decoded.cols)/2, (side-decoded.rows)/2, decoded.cols, decoded.rows)));
  cv::Mat result;
  cv::resize(square, result, cv::Size(448,448), 0, 0, cv::INTER_LINEAR);
  return result;
}

std::string Environment72(const char* key) {
  const char* value = std::getenv(key);
  if (!value || value[0] != '/') throw std::invalid_argument(std::string(key) + " must be absolute");
  return value;
}

VisionFixture712 Metadata72(const std::string& root) {
  const auto question = ReadBytes(root + "/question.txt");
  Require(std::string(question.begin(), question.end()) == kQuestion72, "Q72 question key mismatch");
  Require(ReadI64(root + "/grid.bin") == std::vector<std::int64_t>({1,28,28}), "Q72 grid key mismatch");
  Require(ReadI64(root + "/mask.bin") == std::vector<std::int64_t>(220,1), "Q72 mask mismatch");
  const auto ids = ReadI64(root + "/ids.bin");
  const auto thw = ReadI64(root + "/thw.bin");
  const auto delta = ReadI64(root + "/delta.bin");
  Require(ids.size() == 220 && thw.size() == 660 && delta == std::vector<std::int64_t>{-182} &&
          adapter::sha256_file(root + "/ids.bin") == "0b8c5c62db11383f1bba1b80b3abc596d0e12a732d6077c20af99e3943cc5207",
          "Q72 deployed template or position shape");
  std::vector<q712::Rope> axes;
  for (std::size_t j=0;j<ids.size();++j) {
    const q712::Rope pos{{thw[j],thw[j+220],thw[j+440]}};
    Require(pos == q712::FixtureRope(j) && (ids[j] == q712::kImageToken) == (j >= 4 && j < 200),
            "Q72 configured image rows or M-RoPE differ");
    axes.push_back(pos);
  }
  return {ids,{},std::move(axes),{},delta[0]};
}

std::string Resources72() {
  std::ifstream status("/proc/self/status");
  std::string line, rss, allowed;
  while (std::getline(status,line)) {
    if (line.compare(0,6,"VmRSS:")==0) rss=line.substr(6);
    if (line.compare(0,18,"Cpus_allowed_list:")==0) allowed=line.substr(18);
  }
  return "{\"rss\":" + Quote(rss) + ",\"cpus_allowed_list\":" + Quote(allowed) +
         ",\"memavailable_kib\":" + std::to_string(ReadMemAvailableKiB()) + "}";
}

template<class T>
void WriteArray72(std::ostream& out, const std::vector<T>& values) {
  out << '[';
  for (std::size_t j=0;j<values.size();++j) { if (j) out << ','; out << values[j]; }
  out << ']';
}

struct Staged72 {
  bool ready = false;
  cv::Mat rgb;
  std::vector<float> features;
  std::string codec;
  std::uint64_t start = 0, decoded = 0, encoded = 0, destroyed = 0;
};
Staged72 g_staged72;

bool PrepareJpeg72(const std::string& output) {
  const auto jpeg = ReadBytes(Environment72("Q72_JPEG"));
  g_staged72.start = MonotonicNs(Clock::now());
  cv::setNumThreads(1);
  try { g_staged72.rgb = Preprocess72(jpeg); }
  catch (const BadJpeg72& error) {
    const auto now = MonotonicNs(Clock::now());
    WriteText(output + "/requests.jsonl", "{\"name\":\"jpeg\",\"status\":\"bad_jpeg\",\"error\":" + Quote(error.what()) + ",\"published_ids\":[],\"encoded\":0,\"committed\":0}\n");
    WriteText(output + "/resources_closed.json", "{\"vision_init_attempted\":false,\"matmul_created\":0,\"ffn_graphs_created\":0,\"head_graphs_created\":0,\"destroy\":\"not_applicable\"}\n");
    const std::string event = Environment72("Q72_EVENT_ID_PATH");
    const auto slash = event.find_last_of('/');
    const auto eid = event.substr(slash+1);
    const auto data = "{\"schema\":\"Q72_PREINIT_REJECT_V1\",\"event_id\":" + Quote(eid) + ",\"pid\":" + std::to_string(getpid()) + ",\"binary_sha256\":" + Quote(g_binary_sha) + ",\"runtime_path\":" + Quote(RuntimeVersion()) + ",\"runtime_sha256\":" + Quote(g_runtime_sha) + ",\"input_sha256\":" + Quote(adapter::sha256_file(Environment72("Q72_JPEG"))) + ",\"stage\":\"jpeg_decode\",\"monotonic_ns\":" + std::to_string(now) + "}\n";
    WriteText(output + "/Q72_PREINIT_REJECT.json.tmp", data);
    Require(std::rename((output+"/Q72_PREINIT_REJECT.json.tmp").c_str(), (output+"/Q72_PREINIT_REJECT.json").c_str())==0, "Q72 reject rename");
    return false;
  }
  g_staged72.decoded = MonotonicNs(Clock::now());
  const auto model = Environment72("Q72_VISION");
  Require(adapter::sha256_file(model) == "5f69be3b69d55db4fdc446246c1d265c9aec919607db4ae6ea8942f4554f86d7", "Q72 visual model SHA mismatch");
  (void)Metadata72(Environment72("Q72_FIXTURE"));
  Require(ReadMemAvailableKiB() >= 2u*1024u*1024u, "Q72 memory floor before visual init");
  const auto init = MonotonicNs(Clock::now());
  {
    VisionEncoder72 encoder(model);
    g_staged72.codec = encoder.Info();
    g_staged72.features = encoder.Run(g_staged72.rgb);
    g_staged72.encoded = MonotonicNs(Clock::now());
    CheckRknn72("vision destroy", encoder.Close());
    g_staged72.destroyed = MonotonicNs(Clock::now());
  }
  g_staged72.ready = true;
  WriteText(output+"/vision_stages.json", "{\"jpeg_start_ns\":"+std::to_string(g_staged72.start)+",\"jpeg_end_ns\":"+std::to_string(g_staged72.decoded)+",\"vision_init_start_ns\":"+std::to_string(init)+",\"outputs_release_complete_ns\":"+std::to_string(g_staged72.encoded)+",\"vision_destroy_complete_ns\":"+std::to_string(g_staged72.destroyed)+",\"owner_lifetimes_non_overlapping\":true,\"iova_state\":\"UNKNOWN\",\"codec\":"+g_staged72.codec+"}\n");
  return true;
}

struct Request72 {
  std::string name, image, file;
  std::size_t cap = 16;
  int pair = 0;
  bool replay = false, chunked = true, dump = false;
};

void RunOne72(const Request72& item, const std::string& output, const std::string& fixture_root,
              const VisionFixture712& metadata, VisionEncoder72* encoder,
              std::vector<std::unique_ptr<MatmulEngine>>& engines,
              bq58::ShardedLanguageHeadBackend& head, state::RequestState& request,
              bool timed) {
  const auto outdir = output + "/" + item.name;
  auto fixture = metadata;
  std::int64_t feedback = -1;
  if (!item.cap) {
    const auto configured = ReadI64(fixture_root + "/" + item.image + ".feedback.bin");
    Require(configured.size() == 1 && configured[0] >= 0 && configured[0] < 248320, "Q72 fixed feedback shape");
    feedback = configured[0];
    fixture.expected_hidden = ReadF32(fixture_root + "/" + item.image + ".hidden.bin");
  }
  const auto previous_calls=encoder ? encoder->calls() : 0;
  const auto before=timed ? ReadTelemetry712() : "null";
  const auto t0=MonotonicNs(Clock::now());
  std::uint64_t t1=0, t2=0, t3=0;
  cv::Mat rgb;
  try {
    if (g_staged72.ready && item.name == "jpeg") {
      rgb=g_staged72.rgb;
      fixture.features=g_staged72.features;
      t1=g_staged72.start; t2=g_staged72.decoded;
    } else if (item.replay) {
      fixture.features=ReadF32(fixture_root + "/" + item.image + ".features.bin");
    } else {
      const auto jpeg=ReadBytes(item.file);
      t1=MonotonicNs(Clock::now());
      if (std::getenv("Q72_MODE") && std::string(std::getenv("Q72_MODE"))=="DAEMON") Q11JpegBudget72(jpeg);
      rgb=Preprocess72(jpeg);
      t2=MonotonicNs(Clock::now());
      fixture.features=encoder->Run(rgb);
    }
    t3=MonotonicNs(Clock::now());
  } catch (const BadJpeg72& error) {
    request.Reset();
    Require(encoder && encoder->calls()==previous_calls && request.position()==0, "Q72 bad JPEG isolation");
    AppendOwnedText(output + "/requests.jsonl", "{\"name\":" + Quote(item.name) +
        ",\"status\":\"bad_jpeg\",\"error\":" + Quote(error.what()) + ",\"published_ids\":[],"
        "\"encoded\":0,\"committed\":0,\"t0\":" + std::to_string(t0) +
        ",\"t1\":" + std::to_string(t1) + "}\n");
    return;
  }
  const auto result=RunVisionRequest712(fixture,item.chunked,outdir,engines,head,request,
       {!item.cap,false,false,false,false}, {item.cap,feedback,item.dump});
  const auto t4=result.published_ns;
  const auto t5=item.cap ? result.finished_ns : result.decode_end_ns;
  const auto after=timed ? ReadTelemetry712() : "null";
  std::string feature_sha, rgb_sha;
  if (item.dump) {
    WriteOwnedBytes(outdir + "/features.bin",fixture.features.data(),fixture.features.size()*sizeof(float));
    WriteOwnedBytes(outdir + "/feature_row0.bin",fixture.features.data(),kHidden*sizeof(float));
    feature_sha=adapter::sha256_file(outdir + "/features.bin");
    if (!rgb.empty()) {
      WriteOwnedBytes(outdir + "/rgb.bin",rgb.data,kRgb72);
      rgb_sha=adapter::sha256_file(outdir + "/rgb.bin");
    }
  }
  std::ostringstream info;
  info << "{\"name\":" << Quote(item.name) << ",\"status\":\"ok\",\"image\":" << Quote(item.image)
       << ",\"file\":" << Quote(item.file) << ",\"cap\":" << item.cap << ",\"pair\":" << item.pair
       << ",\"source\":" << Quote(item.replay ? "replay" : "jpeg") << ",\"route\":" << Quote(item.chunked ? "CHUNK25" : "ROW1")
       << ",\"encoded\":" << (encoder ? encoder->calls()-previous_calls : 1) << ",\"vision_calls_total\":" << (encoder ? encoder->calls() : 1)
       << ",\"feature_sha256\":" << Quote(feature_sha) << ",\"rgb_sha256\":" << Quote(rgb_sha)
       << ",\"prefill_calls\":" << result.prefill_calls << ",\"prefill_graph_calls\":" << result.graph_calls
       << ",\"committed\":" << result.committed << ",\"fixed_feedback\":" << feedback
       << ",\"stop_reason\":" << Quote(result.stop_reason) << ",\"published_ids\":";
  WriteArray72(info,result.published_ids);
  info << ",\"publication_ns\":";
  WriteArray72(info,result.publication_ns);
  info << ",\"decoded_from\":[";
  for (std::size_t i=0;i<result.decoded_from.size();++i) {
    const auto& d=result.decoded_from[i];
    if (i) info << ',';
    info << "{\"physical\":" << d[0] << ",\"feedback\":" << d[1]
         << ",\"thw\":[" << d[2] << ',' << d[3] << ',' << d[4] << "]}";
  }
  info << "],\"t0\":" << t0 << ",\"t1\":" << t1 << ",\"t2\":" << t2 << ",\"t3\":" << t3
       << ",\"t4\":" << t4 << ",\"t5\":" << t5 << ",\"before\":" << before << ",\"after\":" << after << '}';
  AppendOwnedText(output + "/requests.jsonl",info.str() + "\n");
}

std::string RunQ72(const std::string& mode, const std::string& output,
                   std::vector<std::unique_ptr<MatmulEngine>>& engines, bq5117::GraphRuntime& graphs,
                   language_output::HeadBackend& backend, std::size_t expected_contexts,
                   double matmul_init_ms, double graph_init_ms) {
  Require(mode=="CHECKS" || mode=="TIMING" || mode=="JPEG" || mode=="DAEMON", "invalid Q72_MODE");
  auto* head=dynamic_cast<bq58::ShardedLanguageHeadBackend*>(&backend);
  Require(head && engines.size()==24 && g_bq54_gdn_execution_context.parallel_heads &&
          g_timing_fastpath && !g_collect_profile && bq510::options.state_reuse &&
          bq642::neon_prefill && bq622::simd_decode, "Q72 resident execution configuration");
  const auto fixture_root=Environment72("Q72_FIXTURE");
  const auto model=Environment72("Q72_VISION");
  const auto images=Environment72("Q72_INPUT");
  const auto metadata=Metadata72(fixture_root);
  Require(adapter::sha256_file(model) == "5f69be3b69d55db4fdc446246c1d265c9aec919607db4ae6ea8942f4554f86d7",
          "Q72 visual model SHA mismatch");
  cv::setNumThreads(1);
  const auto prior=Resources72();
  const auto init_begin=MonotonicNs(Clock::now());
  std::unique_ptr<VisionEncoder72> encoder;
  if (mode == "DAEMON") {
    Require(g_q11_vision_owner != nullptr, "Q11 visual owner was not initialized before H24");
    encoder=std::move(g_q11_vision_owner);
  } else if (mode != "JPEG") encoder.reset(new VisionEncoder72(model));
  else Require(g_staged72.ready, "JPEG features must be staged before H24 init");
  const auto init_end=MonotonicNs(Clock::now());
  const auto resident=Resources72();
  Require(ReadMemAvailableKiB() >= 2u*1024u*1024u, "Q72 memory floor after visual init");
  const auto codec=encoder ? encoder->Info() : g_staged72.codec;
  WriteText(output + "/vision_ready.json", "{\"codec\":" + codec + ",\"language_resident\":" + prior +
            ",\"both_resident\":" + resident + ",\"vision_init_ns\":" + std::to_string(init_end-init_begin) + "}\n");
  state::RequestState request(g_active_layers,q712::kCapacity);
  const auto ready=output + "/Q72_READY.json";
  WriteText(ready + ".tmp", "{\"pid\":" + std::to_string(getpid()) + ",\"monotonic_ns\":" +
            std::to_string(MonotonicNs(Clock::now())) + "}\n");
  Require(std::rename((ready+".tmp").c_str(),ready.c_str())==0, "Q72 READY rename");
  const auto run=[&](const std::string& name,const std::string& label,std::size_t cap,int pair,
                     bool replay,bool chunked,bool dump) {
    RunOne72({name,label,images+"/"+label+".jpg",cap,pair,replay,chunked,dump},
             output,fixture_root,metadata,encoder.get(),engines,*head,request,mode=="TIMING");
  };
  std::exception_ptr failure;
  try {
    if (mode=="DAEMON") {
      const char* fifo=std::getenv("Q11_COMMAND_FIFO");
      const char* event_base=std::getenv("Q11_DAEMON_EVENTS");
      Require(fifo && event_base && fifo[0]=='/' && event_base[0]=='/', "Q11 visual daemon IPC paths required");
      WriteText(output+"/Q11_ENGINE_READY.json", "{\"state\":\"READY\",\"physical_capacity\":256}\n");
      std::ifstream commands(fifo);
      Require(static_cast<bool>(commands), "Q11 visual FIFO open failed");
      for (std::string event; std::getline(commands,event);) {
        if (event=="STOP") break;
        if (event.empty() || event.size()>100 || !std::all_of(event.begin(),event.end(),[](unsigned char c) {
          return (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='-' || c=='_';
        })) continue;
        const std::string root=std::string(event_base)+"/"+event;
        bool failed=false;
        try {
          MakeDir(root+"/run");
          const char* diag=std::getenv("Q11_VISION_DIAG_EVENTS");
          const std::string selected=diag ? std::string(",")+diag+"," : std::string();
          const bool dump=!selected.empty() && selected.find(","+event+",")!=std::string::npos;
          RunOne72({"request","request",root+"/input.jpg",16,0,false,true,dump},
                   root+"/run",fixture_root,metadata,encoder.get(),engines,*head,request,false);
          WriteText(root+"/ENGINE_DONE.tmp","{\"state\":\"DONE\"}\n");
        } catch (const std::exception& error) {
          WriteText(root+"/ENGINE_DONE.tmp","{\"state\":\"FAIL\",\"error\":"+Quote(error.what())+"}\n");
          failed=true;
        }
        Require(std::rename((root+"/ENGINE_DONE.tmp").c_str(),(root+"/ENGINE_DONE.json").c_str())==0,
                "Q11 visual completion rename failed");
        if (failed) break;
      }
    } else if (mode=="CHECKS") {
      for (const auto* name : {"A","B"}) {
        run(std::string(name)+"_replay",name,0,0,true,true,true);
        run(std::string(name)+"_jpeg",name,0,0,false,true,true);
      }
      run("A_ROW1","A",0,0,true,false,true);
      run("answer_A1","A",16,0,false,true,true);
      run("answer_B","B",16,0,false,true,true);
      run("answer_A2","A",16,0,false,true,true);
      run("A_cap1","A",1,0,false,true,true);
      run("bad","bad",16,0,false,true,false);
      run("A_recovered","A",16,0,false,true,true);
      Require(encoder->calls()==7, "Q72 wrong count for qualification vision calls");
    } else if (mode=="TIMING") {
      run("warmup_A","A",16,0,false,true,false);
      run("warmup_B","B",16,0,false,true,false);
      for (int pair=1;pair<=3;++pair) {
        const auto a=std::string("pair")+std::to_string(pair)+"_A";
        const auto b=std::string("pair")+std::to_string(pair)+"_B";
        if (pair==2) run(b,"B",16,pair,false,true,false);
        run(a,"A",16,pair,false,true,false);
        if (pair!=2) run(b,"B",16,pair,false,true,false);
      }
      Require(encoder->calls()==8, "Q72 timing vision count");
    } else {
      const char* dump = std::getenv("Q72_DUMP_TENSORS");
      const bool dump_tensors = dump && std::strcmp(dump, "1") == 0;
      RunOne72({"jpeg","request",Environment72("Q72_JPEG"),16,0,false,true,dump_tensors},
               output,fixture_root,metadata,encoder.get(),engines,*head,request,false);
    }
  } catch (...) { failure=std::current_exception(); }
  request.Close();
  Require(g_bq54_workers->quiescent(), "Q72 workers not drained");
  g_bq54_workers->Close();
  const auto calls=encoder ? encoder->calls() : 1;
  const auto rc=encoder ? encoder->Close() : RKNN_SUCC;
  std::size_t closed=0;
  for (auto& engine:engines) {
    (void)engine->Close();
    closed+=engine->close_success_count;
  }
  graphs.CloseAndRecord();
  Require(head->Close(), "Q72 failed closing language sharded head");
  g_active_language_head_backend=nullptr;
  WriteText(output+"/resources_closed.json", "{\"vision_destroy_rc\":" + std::to_string(rc) +
    ",\"matmul_closed\":" + std::to_string(closed) + ",\"ffn_graphs_closed\":24,\"head_graphs_closed\":3,"
    "\"workers_closed\":true,\"sample\":" + Resources72() + "}\n");
  CheckRknn72("vision destroy",rc);
  Require(closed==expected_contexts && g_bq54_workers->closed(),"Q72 resource owner coverage");
  if (mode=="DAEMON") WriteText(output+"/Q11_ENGINE_CLOSED.json","{\"state\":\"CLOSED\"}\n");
  if (failure) std::rethrow_exception(failure);
  std::ostringstream report;
  report << "{\"schema\":\"Q72_ROUTE_V1\",\"mode\":" << Quote(mode)
         << ",\"binary_sha256\":" << Quote(g_binary_sha) << ",\"runtime_sha256\":" << Quote(g_runtime_sha)
         << ",\"vision_calls\":" << calls << ",\"matmul_init_ms\":" << matmul_init_ms
         << ",\"graph_init_ms\":" << graph_init_ms << ",\"vision_init_ms\":" << (init_end-init_begin)/1e6
         << ",\"vision_destroy_rc\":" << rc << ",\"matmul_closed\":" << closed << ",\"profile\":\"OFF\"}";
  return report.str();
}
