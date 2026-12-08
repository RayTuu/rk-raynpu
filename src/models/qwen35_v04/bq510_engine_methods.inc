  std::map<std::string,std::unique_ptr<bq510::DerivedOwner>> q510_owners;
  std::map<std::string,std::string> q510_math_to_node;
  std::size_t q510_actual_calls=0,q510_sdk_calls=0;
  void InitializeQ510(const std::string& root,const FileMap& files) {
    const auto load=[&](const std::string& suffix){const auto id="L"+std::to_string(layer)+"_"+suffix;const auto& spec=adapter::projection_spec(id);const auto path="weights_fp16_bkn/"+id+".B_KN.f16le.bin";VerifyPackageFile(root,path,files);return adapter::load_weight(spec,root+"/"+path,files.at(path).sha);};
    const auto build=[&](std::string logical,std::vector<std::string> sources,std::vector<int> offsets,std::vector<int> boundaries,bool p,bool d){
      std::vector<std::uint16_t> full;std::vector<std::string> ids,shas;int k=0,n=0;
      for(const auto& suffix:sources){auto w=load(suffix);if(k&&k!=w.spec.k)throw std::logic_error("Q510 derived source K mismatch");if(full.empty()){full=std::move(w.b_kn);k=w.spec.k;n=w.spec.n;}else{full=bq510::JoinWeights(full,w.b_kn,k,n,w.spec.n);n+=w.spec.n;}const auto id="L"+std::to_string(layer)+"_"+suffix;ids.push_back(id);shas.push_back(files.at("weights_fp16_bkn/"+id+".B_KN.f16le.bin").sha);}
      bq510::DerivedDescriptor spec{layer,"L"+std::to_string(layer)+"_Q510_"+logical,logical,k,n,ids,shas,offsets,boundaries,p,d};
      std::shared_ptr<b4::MatMulContext> single;const auto found=executor.contexts().find(logical);if(found!=executor.contexts().end())single=found->second;
      const char* fault=std::getenv("BQ510_INIT_FAULT");const bool inject=fault&&layer==0&&std::string(fault)==logical;
      std::vector<std::string> normal_shas;
      for(int lane=0;lane<3;++lane){const int width=boundaries[lane+1]-boundaries[lane];std::vector<std::uint16_t> slice(static_cast<std::size_t>(k)*width);for(int row=0;row<k;++row)std::copy_n(full.data()+static_cast<std::size_t>(row)*n+boundaries[lane],width,slice.data()+static_cast<std::size_t>(row)*width);normal_shas.push_back(HashBufferSha256(slice.data(),slice.size()*2));}
      auto owner=std::unique_ptr<bq510::DerivedOwner>(new bq510::DerivedOwner(spec,std::move(full),single,inject));
      for(const auto& child:owner->children){++g_init_context_count;for(const auto& mem:child->user_memory_regions()){if(mem.name=="A")g_initfix_a_bytes+=mem.bytes;else if(mem.name=="B")g_initfix_b_bytes+=mem.bytes;else if(mem.name=="C")g_initfix_c_bytes+=mem.bytes;}Require(ReadMemAvailableKiB()>=bq510::init_memory_floor_kib,"BQ510_MEMORY_FLOOR_REACHED");RecordInitResourceSample("q510_derived_owner_ready",child->weight().spec.name);}
      for(std::size_t lane=0;lane<3;++lane) {
        const auto& c=*owner->children[lane];const auto mem=c.user_memory_regions();
        std::ostringstream row;row<<"{\"derived_id\":"<<Quote(spec.id)<<",\"layer\":"<<layer<<",\"logical\":"<<Quote(logical)<<",\"K\":"<<k<<",\"N\":"<<n<<",\"lane\":"<<lane<<",\"begin\":"<<boundaries[lane]<<",\"end\":"<<boundaries[lane+1]<<",\"P\":"<<(p?"true":"false")<<",\"D\":"<<(d?"true":"false")<<",\"source_ids\":[";
        for(std::size_t i=0;i<ids.size();++i)row<<(i?",":"")<<Quote(ids[i]);
        row<<"],\"source_shas\":[";
        for(std::size_t i=0;i<shas.size();++i)row<<(i?",":"")<<Quote(shas[i]);
        row<<"],\"normal_slice_sha256\":"<<Quote(normal_shas[lane])<<",\"native_slice_sha256\":"<<Quote(HashBufferSha256(c.weight().b_kn.data(),c.weight().b_kn.size()*2))<<",\"native_consumed_bytes\":"<<c.b_consumed_bytes()<<",\"native_conversion_rc\":"<<c.native_conversion_rc()<<",\"sdk_memory\":{";
        for(std::size_t i=0;i<mem.size();++i)row<<(i?",":"")<<Quote(mem[i].name)<<':'<<mem[i].bytes;
        row<<"}}";AppendOwnedText(g_bq54_event_output_root+"/BQ510_DERIVED_OWNERS.jsonl",row.str()+"\n");
      }
      executor.BindDerivedLinear(logical,owner->prepared,k,n);
      for(const auto& source:ids)q510_math_to_node[source]=logical;
      q510_owners.emplace(logical,std::move(owner));
    };
    if(bq510::options.gu_p||bq510::options.gu_d)build("ffn.gu",{"FFN_GATE","FFN_UP"},{0,3584,7168},{0,2368,4736,7168},bq510::options.gu_p,bq510::options.gu_d);
    if(weights.kind==q4::LayerKind::kGdn){
      if(bq510::options.out_p||bq510::options.out_d)build("gdn.out",{"GDN_OUT"},{0,1024},{0,352,704,1024},bq510::options.out_p,bq510::options.out_d);
      if(bq510::options.z==1)build("gdn.z",{"GDN_Z"},{0,2048},{0,672,1344,2048},true,true);
      if(bq510::options.z==2)build("gdn.qkvz",{"GDN_QKV","GDN_Z"},{0,6144,8192},{0,2720,5440,8192},true,true);
    }
  }
