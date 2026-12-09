#include "bq5117_graph_runtime.h"
#include "bq5113_ffn_graph.h"
#include <array>
#include <cstdlib>
#include <sstream>
#include <utility>
namespace bq5117 {
struct GraphRuntime::Impl {
  GraphServices svc;
  std::string output_root;
  std::array<std::unique_ptr<bq5113::FfnGraphSession>,24> graphs;
  std::array<std::unique_ptr<bq5113::FfnGraphSession>,24> graph8, graph16;
  std::size_t graph_count = 0;
};
GraphRuntime::GraphRuntime(const GraphServices& svc, const std::string& output_root, bool graph_first, bool vocab3)
    : impl_(new Impl{}) {
  impl_->svc=svc; impl_->output_root=output_root;
  svc.require(graph_first && vocab3, "BQ5113 Graph requires VOCAB3 Graph-first");
  const char* dir=std::getenv("BQ5113_FFN_GRAPH_DIR");
  const char* set=std::getenv("BQ5113_FFN_GRAPH_LAYERS");
  const char* index_sha=std::getenv("BQ5113_FFN_GRAPH_INDEX_SHA256");
  svc.require(dir && *dir && set && index_sha && *index_sha, "BQ5113 Graph directory, layer set and index SHA required");
  const std::string graph_dir(dir), selected(set);
  svc.require(selected == "L0" || selected == "L0_7_15_23" || selected == "ALL", "BQ5113 Graph layer set invalid");
  struct ManifestLease { void* value; void (*destroy)(void*) noexcept; ~ManifestLease(){ if(value) destroy(value); } };
  ManifestLease manifest{svc.manifest_load(graph_dir, index_sha),svc.manifest_destroy};
  for (std::size_t layer=0;layer<24;++layer) {
    const bool include=selected=="ALL" || layer==0 || (selected=="L0_7_15_23" && (layer==7 || layer==15 || layer==23));
    if(!include) continue;
    svc.require(svc.memory_available_kib()>=2u*1024u*1024u,"BQ5113_GRAPH_MEMORY_FLOOR_REACHED");
    const std::string name="FFN_L"+std::to_string(layer)+"_M25.rknn";
    svc.manifest_verify(manifest.value,graph_dir,name);
    impl_->graphs[layer].reset(new bq5113::FfnGraphSession(graph_dir+"/"+name));
    ++impl_->graph_count;
    const auto& g=*impl_->graphs[layer];const auto& ia=g.input_attr();const auto& oa=g.output_attr();
    const auto& ni=g.native_input_attr();const auto& no=g.native_output_attr();const auto& mem=g.memory();
    std::ostringstream details; details << "{\"layer\":" << layer << ",\"name\":" << svc.quote(name)
      << ",\"mask_requested\":7,\"mask_rc\":0,\"model_bytes\":" << g.model_bytes()
      << ",\"input_type\":" << ia.type << ",\"input_fmt\":" << ia.fmt << ",\"input_elems\":" << ia.n_elems << ",\"input_size\":" << ia.size << ",\"input_stride_bytes\":" << ia.size_with_stride
      << ",\"output_type\":" << oa.type << ",\"output_fmt\":" << oa.fmt << ",\"output_elems\":" << oa.n_elems << ",\"output_size\":" << oa.size << ",\"output_stride_bytes\":" << oa.size_with_stride
      << ",\"native_input_type\":" << ni.type << ",\"native_input_fmt\":" << ni.fmt << ",\"native_input_stride_bytes\":" << ni.size_with_stride
      << ",\"native_output_type\":" << no.type << ",\"native_output_fmt\":" << no.fmt << ",\"native_output_stride_bytes\":" << no.size_with_stride
      << ",\"mem_query_rc\":" << g.memory_query_rc() << ",\"weight_bytes\":" << mem.total_weight_size << ",\"internal_bytes\":" << mem.total_internal_size << ",\"dma_bytes\":" << mem.total_dma_allocated_size << "}";
    svc.append_owned(output_root+"/BQ5113_FFN_GRAPH_READY.jsonl",details.str()+"\n");
    svc.record_resource("bq5113_ffn_graph_ready",name);
    svc.require(svc.memory_available_kib()>=2u*1024u*1024u,"BQ5113_GRAPH_MEMORY_FLOOR_REACHED_AFTER_INIT");
  }
  svc.require(impl_->graph_count == (selected=="ALL" ? 24u : selected=="L0" ? 1u : 4u), "BQ5113 graph count mismatch");
  for (const auto width : {8u,16u}) {
    const std::string suffix=std::to_string(width);
    const char* extra_dir=std::getenv(("Q10_FFN_M"+suffix+"_DIR").c_str());
    if (!extra_dir || !*extra_dir) continue;
    const char* extra_sha=std::getenv(("Q10_FFN_M"+suffix+"_INDEX_SHA256").c_str());
    const char* extra_set=std::getenv(("Q10_FFN_M"+suffix+"_LAYERS").c_str());
    svc.require(extra_sha && *extra_sha && extra_set && (std::string(extra_set)=="L0_23" || std::string(extra_set)=="ALL"), "Q10 extra graph manifest/layer set invalid");
    ManifestLease extra_manifest{svc.manifest_load(extra_dir,extra_sha),svc.manifest_destroy};
    auto& extra=width==8u?impl_->graph8:impl_->graph16;
    for(std::size_t layer=0;layer<24;++layer) {
      if(std::string(extra_set)=="L0_23" && layer!=0 && layer!=23) continue;
      svc.require(svc.memory_available_kib()>=2u*1024u*1024u,"Q10 extra graph memory floor reached");
      const std::string name="FFN_L"+std::to_string(layer)+"_M"+suffix+".rknn";
      svc.manifest_verify(extra_manifest.value,extra_dir,name);
      extra[layer].reset(new bq5113::FfnGraphSession(std::string(extra_dir)+"/"+name,width));
      const auto& g=*extra[layer];const auto& mem=g.memory();
      std::ostringstream details; details<<"{\"layer\":"<<layer<<",\"width\":"<<width<<",\"name\":"<<svc.quote(name)<<",\"model_bytes\":"<<g.model_bytes()<<",\"input_elems\":"<<g.input_attr().n_elems<<",\"input_stride_bytes\":"<<g.input_attr().size_with_stride<<",\"output_stride_bytes\":"<<g.output_attr().size_with_stride<<",\"mem_query_rc\":"<<g.memory_query_rc()<<",\"weight_bytes\":"<<mem.total_weight_size<<",\"internal_bytes\":"<<mem.total_internal_size<<",\"dma_bytes\":"<<mem.total_dma_allocated_size<<"}";
      svc.append_owned(output_root+"/Q1042A_EXTRA_GRAPHS_READY.jsonl",details.str()+"\n");
    }
  }
}
GraphRuntime::~GraphRuntime() = default;
bq5113::FfnGraphSession* GraphRuntime::Get(std::size_t layer) const noexcept { return layer<impl_->graphs.size() ? impl_->graphs[layer].get() : nullptr; }
bq5113::FfnGraphSession* GraphRuntime::GetWidth(std::size_t layer,std::size_t width) const noexcept { if(layer>=24)return nullptr; if(width==8)return impl_->graph8[layer].get(); if(width==16)return impl_->graph16[layer].get(); return Get(layer); }
std::size_t GraphRuntime::count() const noexcept { return impl_->graph_count; }
void GraphRuntime::CloseAndRecord() {
  std::ostringstream graph_close; graph_close << "{\"sessions\":["; bool first=true, all_closed=true;
  for(std::size_t i=0;i<impl_->graphs.size();++i) if(impl_->graphs[i]) {
    auto& graph=*impl_->graphs[i];const auto runs=graph.successful_runs(),bytes=graph.model_bytes();const int rc=graph.Close();
    graph_close << (first?"":",") << "{\"layer\":" << i << ",\"successful_runs\":" << runs << ",\"model_bytes\":" << bytes << ",\"destroy_rc\":" << rc << "}";
    first=false; all_closed=all_closed && rc==0;
  }
  for(auto* set : {&impl_->graph8,&impl_->graph16}) for(std::size_t i=0;i<set->size();++i) if((*set)[i]) {
    auto& graph=*(*set)[i];const auto runs=graph.successful_runs(),bytes=graph.model_bytes();const int rc=graph.Close();
    graph_close<<(first?"":",")<<"{\"layer\":"<<i<<",\"successful_runs\":"<<runs<<",\"model_bytes\":"<<bytes<<",\"destroy_rc\":"<<rc<<"}";
    first=false; all_closed=all_closed && rc==0;
  }
  graph_close << "]}";
  if(impl_->graph_count) impl_->svc.append_owned(impl_->output_root+"/BQ5113_FFN_GRAPH_CLOSED.json",graph_close.str()+"\n");
  impl_->svc.require(all_closed,"one or more FFN graph destroys failed; all sessions attempted");
}
} // namespace bq5117
