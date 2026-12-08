std::string Q510Intervals(const std::vector<std::shared_ptr<q4::PreparedLinear>>& ops) {
 std::ostringstream o;o<<'[';bool first=true;for(const auto& op:ops)if(op->last_algorithm()==q4::LinearAlgorithm::kNSplit)for(const auto& lane:op->local_intervals()){if(!first)o<<',';first=false;o<<'['<<lane[0]<<','<<lane[1]<<']';}o<<']';return o.str();
}
std::string Q510CpuIntervals(){std::ostringstream o;o<<'[';for(int lane=0;lane<4;++lane)o<<(lane?",":"")<<'['<<bq510::cpu_lane_intervals[lane][0]<<','<<bq510::cpu_lane_intervals[lane][1]<<']';o<<']';return o.str();}
// Included inside runner's private namespace. LOCAL owns only cell resources.
std::vector<float> Q510Floats(const std::string& path) {
 const auto bytes=ReadBytes(path);Require(bytes.size()%4==0,"Q510 float file size");std::vector<float> out(bytes.size()/4);std::memcpy(out.data(),bytes.data(),bytes.size());return out;
}
std::shared_ptr<q4::PreparedLinear> Q510Single(const std::shared_ptr<b4::MatMulContext>& c) {
 q4::PreparedLinearRouteSpec p;p.active_m=25;p.algorithm=q4::LinearAlgorithm::kSingle;p.contexts={c};p.boundaries={0,c->weight().spec.n};auto d=p;d.active_m=1;
 return std::make_shared<q4::PreparedLinear>(c->weight().spec.name,c->weight().spec.k,c->weight().spec.n,p,d);
}
int Q510Local(const std::string& root,const std::string& output,const std::string& group,const std::string& fixtures) {
 Require(group=="C"||group=="F"||group=="O"||group=="ZA"||group=="ZB","Q510 LOCAL unknown group");
 MakeDir(output);const auto files=LoadFileManifest(root);q4::FixedThreeWorkerExecutor pool;
 std::ostringstream result;result<<std::setprecision(12)<<"{\"schema\":\"BQ510_LOCAL_V1\",\"group\":"<<Quote(group)<<",\"timing\":\"complete parent call; independent seed copies and allocations outside timer\",\"cells\":[";bool first=true;
 for(int layer:{0,20})for(const std::string prompt:{"H04","Q48"})for(int position:{0,25,39}) {
  const int m=position?1:25;const std::string kind=group=="ZA"||group=="ZB"?"Z":group;
  const std::string key=kind+"_L"+std::to_string(layer)+"_"+prompt+"_"+(position?"D"+std::to_string(position):"P25");
  const auto prefix=fixtures+"/"+key;const auto started=Clock::now();
  if(!first)result<<',';
  first=false;
  result<<"{\"key\":"<<Quote(key)<<",\"m\":"<<m<<",\"layer\":"<<layer<<",\"position\":"<<position;
  if(group=="C") {
   const auto conv=Q510Floats(prefix+".convolved.bin"),a=Q510Floats(prefix+".a.bin"),b=Q510Floats(prefix+".b.bin"),seed=Q510Floats(prefix+".seed.bin"),expected_state=Q510Floats(prefix+".state.bin"),expected_core=Q510Floats(prefix+".core.bin");
   q4::BlockWeights weights;weights.a_log=Q510Floats(prefix+".alog.bin");weights.dt_bias=Q510Floats(prefix+".dt.bin");weights.layer_index=layer;
   Require(seed.size()==16*128*128 && conv.size()==static_cast<std::size_t>(m)*6144 && a.size()==static_cast<std::size_t>(m)*16 && b.size()==a.size(),"Q510 CPU fixture shapes");
   const auto run=[&](int candidate,std::vector<float>& state,std::vector<float>& core){bq510::options.rec_p=bq510::options.rec_d=candidate;const auto t=Clock::now();q4::Q510CpuLocal(weights,conv.data(),a.data(),b.data(),m,&state,&core,&pool);return std::chrono::duration<double,std::micro>(Clock::now()-t).count();};
   result<<",\"candidates\":[";
   for(int strategy:{1,2}) {
    std::vector<float> state=seed,core(static_cast<std::size_t>(m)*2048);run(strategy,state,core);
    const bool exact=state==expected_state&&core==expected_core&&std::memcmp(state.data(),expected_state.data(),state.size()*4)==0&&std::memcmp(core.data(),expected_core.data(),core.size()*4)==0;
    result<<(strategy==1?"":",")<<"{\"strategy\":"<<Quote(strategy==1?"CONTIG128":"CONTIG16")<<",\"exact\":"<<(exact?"true":"false")<<",\"pairs\":[";
    if(exact) {
     for(int w=0;w<3;++w)for(int route:{0,strategy}){state=seed;run(route,state,core);}
     for(int i=0;i<10;++i){std::vector<float> s0=seed,s1=seed,o0(core.size()),o1(core.size());double t0,t1;std::string i0,i1;if(i%2){t1=run(strategy,s1,o1);i1=Q510CpuIntervals();t0=run(0,s0,o0);i0=Q510CpuIntervals();}else{t0=run(0,s0,o0);i0=Q510CpuIntervals();t1=run(strategy,s1,o1);i1=Q510CpuIntervals();}Require(s0==s1&&o0==o1,"Q510 CPU repeated exact failure");result<<(i?",":"")<<"{\"control_us\":"<<t0<<",\"candidate_us\":"<<t1<<",\"control_lane_intervals_ns\":"<<i0<<",\"candidate_lane_intervals_ns\":"<<i1<<'}';}
    }
    result<<"]}";
   }
   result<<"]";
  } else {
   const auto load=[&](const std::string& suffix){const std::string id="L"+std::to_string(layer)+"_"+suffix,path="weights_fp16_bkn/"+id+".B_KN.f16le.bin";VerifyPackageFile(root,path,files);return adapter::load_weight(adapter::projection_spec(id),root+"/"+path,files.at(path).sha);};
   const auto input=Q510Floats(prefix+".A32.bin");std::vector<std::uint16_t> expected_a(input.size());for(std::size_t i=0;i<input.size();++i)expected_a[i]=b3::float_to_half(input[i]);
   const auto a_bytes=ReadBytes(prefix+".A16.bin");Require(a_bytes.size()==expected_a.size()*2&&std::memcmp(a_bytes.data(),expected_a.data(),a_bytes.size())==0,"Q510 LOCAL fixture A16 SHA/consumption mismatch");
   std::vector<std::shared_ptr<b4::MatMulContext>> controls;std::vector<std::unique_ptr<bq510::DerivedOwner>> owners;std::vector<std::shared_ptr<q4::PreparedLinear>> control_ops,candidate_ops;
   const auto source_owner=[&](const std::string& suffix){auto weight=load(suffix);auto c=std::shared_ptr<b4::MatMulContext>(adapter::create_backend(std::move(weight),"BQ510_LOCAL_L"+std::to_string(layer)+suffix,{1,22,25},1,25));controls.push_back(c);return c;};
   const auto split=[&](std::string logical,std::vector<std::string> sources,std::vector<int> offsets,std::vector<int> bounds){std::vector<std::uint16_t> full;std::vector<std::string> ids,shas;int k=0,n=0;for(const auto& src:sources){auto w=load(src);if(full.empty()){full=std::move(w.b_kn);k=w.spec.k;n=w.spec.n;}else{full=bq510::JoinWeights(full,w.b_kn,k,n,w.spec.n);n+=w.spec.n;}const auto id="L"+std::to_string(layer)+"_"+src;ids.push_back(id);shas.push_back(files.at("weights_fp16_bkn/"+id+".B_KN.f16le.bin").sha);}bq510::DerivedDescriptor ds{static_cast<std::size_t>(layer),"LOCAL_L"+std::to_string(layer)+"_"+logical,logical,k,n,ids,shas,offsets,bounds,true,true};owners.emplace_back(new bq510::DerivedOwner(ds,std::move(full)));return owners.back()->prepared;};
   std::vector<float> control,candidate;std::size_t n=0;
   if(group=="F") {control_ops={split("gate",{"FFN_GATE"},{0,3584},{0,1184,2368,3584}),split("up",{"FFN_UP"},{0,3584},{0,1184,2368,3584})};candidate_ops={split("gu",{"FFN_GATE","FFN_UP"},{0,3584,7168},{0,2368,4736,7168})};n=7168;}
   if(group=="O") {control_ops={Q510Single(source_owner("GDN_OUT"))};candidate_ops={split("out",{"GDN_OUT"},{0,1024},{0,352,704,1024})};n=1024;}
   if(group=="ZA"||group=="ZB") {auto qkv=split("qkv",{"GDN_QKV"},{0,6144},{0,2048,4096,6144});control_ops={qkv,Q510Single(source_owner("GDN_Z"))};candidate_ops=group=="ZA"?std::vector<std::shared_ptr<q4::PreparedLinear>>{qkv,split("z",{"GDN_Z"},{0,2048},{0,672,1344,2048})}:std::vector<std::shared_ptr<q4::PreparedLinear>>{split("qkvz",{"GDN_QKV","GDN_Z"},{0,6144,8192},{0,2720,5440,8192})};n=8192;}
   Require(input.size()==static_cast<std::size_t>(m)*(group=="O"?2048:1024),"Q510 local A32 shape");
   std::vector<float> branch1(static_cast<std::size_t>(m)*(group=="F"?3584:6144)),branch2(static_cast<std::size_t>(m)*(group=="F"?3584:2048));control.resize(static_cast<std::size_t>(m)*n);candidate.resize(control.size());
   const auto run=[&](const std::vector<std::shared_ptr<q4::PreparedLinear>>& ops,std::vector<float>& out){const auto t=Clock::now();if(ops.size()==1){ops[0]->Run(input.data(),m,out.data(),&pool);if(group!="O")bq510::SplitRows(out.data(),m,group=="F"?3584:6144,group=="F"?3584:2048,branch1.data(),branch2.data());}else{ops[0]->Run(input.data(),m,branch1.data(),&pool);ops[1]->Run(input.data(),m,branch2.data(),&pool);}const double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();if(ops.size()==2)for(int row=0;row<m;++row){std::copy_n(branch1.data()+row*ops[0]->n(),ops[0]->n(),out.data()+row*n);std::copy_n(branch2.data()+row*ops[1]->n(),ops[1]->n(),out.data()+row*n+ops[0]->n());}return us;};
   const double preparation_us=std::chrono::duration<double,std::micro>(Clock::now()-started).count();run(control_ops,control);run(candidate_ops,candidate);
   const auto old1=Q510Floats(prefix+(group=="F"?".gate.bin":group=="O"?".C.bin":".qkv.bin"));std::vector<float> frozen(control.size());
   if(group=="O")frozen=old1;else{const auto old2=Q510Floats(prefix+(group=="F"?".up.bin":".z.bin"));const std::size_t n1=group=="F"?3584:6144,n2=n-n1;for(int row=0;row<m;++row){std::copy_n(old1.data()+row*n1,n1,frozen.data()+row*n);std::copy_n(old2.data()+row*n2,n2,frozen.data()+row*n+n1);}}
   Require(frozen.size()==control.size()&&std::memcmp(frozen.data(),control.data(),control.size()*4)==0,"Q510 LOCAL control differs from captured B");
   bool finite=true;std::size_t differences=0,first_difference=static_cast<std::size_t>(-1);double max_abs=0;for(std::size_t i=0;i<control.size();++i){finite=finite&&std::isfinite(candidate[i]);if(std::memcmp(&control[i],&candidate[i],4)!=0){++differences;if(first_difference==static_cast<std::size_t>(-1))first_difference=i;max_abs=std::max(max_abs,std::abs(static_cast<double>(control[i])-candidate[i]));}}
   for(const auto& owner:owners)for(const auto& child:owner->children){Require(child->guards_ok(true)&&child->last_a().size()>=expected_a.size()&&std::memcmp(child->last_a().data(),expected_a.data(),a_bytes.size())==0,"Q510 LOCAL consumed A16/guard failure");}
   Require(finite,"Q510 LOCAL nonfinite candidate");const bool exact=differences==0;
   result<<",\"exact\":"<<(exact?"true":"false")<<",\"finite\":true,\"A16_exact\":true,\"native_B_certified\":true,\"guards\":true,\"differences\":"<<differences<<",\"first_difference\":"<<first_difference<<",\"max_abs\":"<<max_abs<<",\"preparation_us\":"<<preparation_us<<",\"pairs\":[";
   if(exact){for(int w=0;w<3;++w){run(control_ops,control);run(candidate_ops,candidate);}for(int i=0;i<10;++i){double t0,t1;std::string i0,i1;if(i%2){t1=run(candidate_ops,candidate);i1=Q510Intervals(candidate_ops);t0=run(control_ops,control);i0=Q510Intervals(control_ops);}else{t0=run(control_ops,control);i0=Q510Intervals(control_ops);t1=run(candidate_ops,candidate);i1=Q510Intervals(candidate_ops);}Require(std::memcmp(control.data(),candidate.data(),control.size()*4)==0,"Q510 LOCAL repeated mismatch");result<<(i?",":"")<<"{\"control_us\":"<<t0<<",\"candidate_us\":"<<t1<<",\"control_lane_intervals_ns\":"<<i0<<",\"candidate_lane_intervals_ns\":"<<i1<<'}';}}
   else {WriteOwnedBytes(output+"/"+key+".control.bin",control.data(),control.size()*4);WriteOwnedBytes(output+"/"+key+".candidate.bin",candidate.data(),candidate.size()*4);std::vector<float> repeat(candidate.size());run(candidate_ops,repeat);Require(std::memcmp(candidate.data(),repeat.data(),repeat.size()*4)==0,"Q510 LOCAL candidate unstable");}
   result<<"]";
   for(auto& owner:owners)Require(owner->Close(),"Q510 LOCAL derived close failed");
   for(auto& c:controls)Require(c->close(),"Q510 LOCAL control close failed");
  }
  result<<'}';WriteText(output+"/BQ510_LOCAL_PROGRESS.json",result.str()+"]}\n");
 }
 result<<"]}";WriteText(output+"/BQ510_LOCAL_RESULTS.json",result.str()+"\n");pool.Close();return 0;
}
