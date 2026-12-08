#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace bg52r1 {

inline std::uint64_t monotonic_ns() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline std::string quote_json(const std::string& s) {
  std::ostringstream o; o << '"';
  for (unsigned char c : s) {
    if (c=='"' || c=='\\') o << '\\' << static_cast<char>(c);
    else if (c=='\n') o << "\\n";
    else if (c=='\r') o << "\\r";
    else if (c=='\t') o << "\\t";
    else if (c<0x20) o << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c) << std::dec;
    else o << static_cast<char>(c);
  }
  o << '"'; return o.str();
}

struct FdItem {
  int fd=-1, readlink_errno=0, fstat_errno=0, fcntl_errno=0;
  std::string target, fdinfo, fdinfo_error;
  bool target_available=false, stat_available=false, flags_available=false;
  std::uint32_t mode=0;
  std::uint64_t dev=0, rdev=0, ino=0;
  int descriptor_flags=0;
};
struct FdSnapshot {
  std::uint64_t monotonic_time_ns=0;
  pid_t pid=0, tid=0;
  std::string stage, mode, logger_state, capture_state, sdk_first_use_state, engine_id;
  int proc_dir_fd=-1, proc_open_errno=0, proc_close_rc=0, proc_close_errno=0;
  std::vector<FdItem> fds;
  std::vector<std::string> races;
  std::size_t fd_count() const { return fds.size(); }
  bool complete() const {
    if (proc_open_errno != 0 || proc_dir_fd < 0 || proc_close_rc != 0 || !races.empty()) return false;
    for (const auto& f : fds)
      if (!f.target_available || !f.stat_available || !f.flags_available || !f.fdinfo_error.empty()) return false;
    return true;
  }
  std::string json() const {
    std::ostringstream o;
    o << "{\"schema\":\"b-g5-2-r1-fd-snapshot-v1\",\"monotonic_time_ns\":" << monotonic_time_ns
      << ",\"pid\":" << pid << ",\"tid\":" << tid << ",\"stage\":" << quote_json(stage)
      << ",\"mode\":" << quote_json(mode) << ",\"logger_state\":" << quote_json(logger_state)
      << ",\"capture_state\":" << quote_json(capture_state)
      << ",\"sdk_first_use_state\":" << quote_json(sdk_first_use_state)
      << ",\"engine_id\":" << quote_json(engine_id)
      << ",\"proc_fd_dir_self_excluded\":true,\"proc_dir_fd\":" << proc_dir_fd
      << ",\"proc_open_errno\":" << proc_open_errno << ",\"proc_close_rc\":" << proc_close_rc
      << ",\"proc_close_errno\":" << proc_close_errno << ",\"fd_count\":" << fds.size()
      << ",\"snapshot_complete\":" << (complete()?"true":"false") << ",\"fds\":[";
    for (std::size_t i=0;i<fds.size();++i) {
      const auto& f=fds[i]; if(i)o << ',';
      o << "{\"fd\":" << f.fd << ",\"target_available\":" << (f.target_available?"true":"false")
        << ",\"target\":" << quote_json(f.target) << ",\"readlink_errno\":" << f.readlink_errno
        << ",\"fstat_available\":" << (f.stat_available?"true":"false")
        << ",\"mode\":" << f.mode << ",\"dev\":" << f.dev << ",\"rdev\":" << f.rdev << ",\"inode\":" << f.ino
        << ",\"fstat_errno\":" << f.fstat_errno << ",\"fcntl_flags_available\":" << (f.flags_available?"true":"false")
        << ",\"descriptor_flags\":" << f.descriptor_flags << ",\"fcntl_errno\":" << f.fcntl_errno
        << ",\"fdinfo\":" << quote_json(f.fdinfo) << ",\"fdinfo_error\":" << quote_json(f.fdinfo_error)
        << ",\"owner_guess\":" << quote_json(f.target.find("librknn")!=std::string::npos?"Runtime library mapping/file candidate":"unclassified")
        << ",\"owner_confidence\":\"low_without_syscall_trace\"}";
    }
    o << "],\"races\":[";
    for(std::size_t i=0;i<races.size();++i)o<<(i?",":"")<<quote_json(races[i]);
    o << "]}"; return o.str();
  }
};

inline FdSnapshot capture_fds(const std::string& stage, const std::string& mode,
                              const std::string& logger_state, const std::string& capture_state,
                              const std::string& sdk_state, const std::string& engine_id) {
  FdSnapshot s; s.monotonic_time_ns=monotonic_ns(); s.pid=getpid();
#if defined(SYS_gettid)
  s.tid=static_cast<pid_t>(syscall(SYS_gettid));
#else
  s.tid=s.pid;
#endif
  s.stage=stage; s.mode=mode; s.logger_state=logger_state; s.capture_state=capture_state;
  s.sdk_first_use_state=sdk_state; s.engine_id=engine_id;
  errno=0; DIR* d=opendir("/proc/self/fd");
  if(!d){s.proc_open_errno=errno;return s;}
  s.proc_dir_fd=dirfd(d);
  std::vector<int> numbers;
  errno=0;
  while(dirent* e=readdir(d)) {
    if(std::strcmp(e->d_name,".")==0||std::strcmp(e->d_name,"..")==0)continue;
    char* end=nullptr; errno=0; long n=std::strtol(e->d_name,&end,10);
    if(errno==0&&end&&*end=='\0'&&n>=0&&n!=s.proc_dir_fd&&n<=INT32_MAX)numbers.push_back(static_cast<int>(n));
  }
  const int enum_errno=errno; errno=0; s.proc_close_rc=closedir(d); s.proc_close_errno=s.proc_close_rc==0?0:errno;
  if(enum_errno) s.races.push_back("readdir_errno="+std::to_string(enum_errno));
  std::sort(numbers.begin(),numbers.end());
  for(int n:numbers) {
    FdItem item; item.fd=n;
    char path[64]; std::snprintf(path,sizeof(path),"/proc/self/fd/%d",n);
    char target[4096]; errno=0; const ssize_t len=readlink(path,target,sizeof(target)-1);
    if(len>=0){target[len]='\0';item.target.assign(target,static_cast<std::size_t>(len));item.target_available=true;}
    else {item.readlink_errno=errno;s.races.push_back("fd="+std::to_string(n)+" readlink_errno="+std::to_string(errno));}
    struct stat st{}; errno=0;
    if(fstat(n,&st)==0){item.stat_available=true;item.mode=static_cast<std::uint32_t>(st.st_mode);item.dev=static_cast<std::uint64_t>(st.st_dev);item.rdev=static_cast<std::uint64_t>(st.st_rdev);item.ino=static_cast<std::uint64_t>(st.st_ino);}
    else {item.fstat_errno=errno;s.races.push_back("fd="+std::to_string(n)+" fstat_errno="+std::to_string(errno));}
    errno=0; const int flags=fcntl(n,F_GETFD);
    if(flags>=0){item.flags_available=true;item.descriptor_flags=flags;}else item.fcntl_errno=errno;
    {
      std::ifstream info(std::string("/proc/self/fdinfo/")+std::to_string(n));
      if(info){std::ostringstream contents;contents<<info.rdbuf();if(info.bad())item.fdinfo_error="read_error";else item.fdinfo=contents.str();}
      else item.fdinfo_error="open_errno="+std::to_string(errno);
    }
    s.fds.push_back(std::move(item));
  }
  return s;
}

inline bool same_fd_identity_set(const FdSnapshot& a, const FdSnapshot& b) {
  if (!a.complete() || !b.complete() || a.fds.size() != b.fds.size()) return false;
  for (std::size_t i = 0; i < a.fds.size(); ++i) {
    const auto& x = a.fds[i];
    const auto& y = b.fds[i];
    if (x.fd != y.fd || x.target != y.target || x.mode != y.mode ||
        x.dev != y.dev || x.ino != y.ino || x.descriptor_flags != y.descriptor_flags)
      return false;
  }
  return true;
}

inline bool fd_count_increases(const std::vector<FdSnapshot>& post_close_by_cycle) {
  for (std::size_t i = 1; i < post_close_by_cycle.size(); ++i) {
    if (!post_close_by_cycle[i - 1].complete() || !post_close_by_cycle[i].complete()) return true;
    if (post_close_by_cycle[i].fd_count() > post_close_by_cycle[i - 1].fd_count()) return true;
  }
  return false;
}

struct DestroyRecord {
  std::string owner_id, resource_kind, api, sdk_release_status;
  int layer=-1, rc=-999;
  std::uintptr_t context=0, object=0;
  int fd=-1;
  std::uint32_t flags=0, size=0;
  std::uint64_t ordinal=0;
};
using DestroyObserver = void (*)(const DestroyRecord&, void*);
// rc is an API return code when the API returns int. Pointer-returning create_mem
// calls use -999 and the result pointer to distinguish success from failure.
using ApiStageObserver = void (*)(const char*,const char*,const char*,std::uintptr_t,std::uintptr_t,int,void*);

struct GraphResourceEvent {
  std::string owner_id, api;
  std::uintptr_t context = 0;
  int rc = -999;
};

struct ApiStageEvent {
  std::string owner_id, api, boundary;
  std::uintptr_t context = 0, object = 0;
  int rc = -999;
};

inline bool matmul_destroy_pairs_complete(const std::vector<DestroyRecord>& records,
                                          std::size_t first, std::size_t expected_owners) {
  if (first > records.size()) return false;
  struct PairBits { int a = 0, b = 0, c = 0, context = 0; int layer = -1; };
  std::map<std::string, PairBits> owners;
  for (std::size_t i = first; i < records.size(); ++i) {
    const auto& r = records[i];
    if (r.owner_id.empty() || r.layer < 0 || r.rc != 0 || r.sdk_release_status != "RELEASED") return false;
    auto& p = owners[r.owner_id];
    if (p.layer != -1 && p.layer != r.layer) return false;
    p.layer = r.layer;
    if (r.resource_kind == "matmul_mem_A" && r.api == "rknn_destroy_mem") ++p.a;
    else if (r.resource_kind == "matmul_mem_B" && r.api == "rknn_destroy_mem") ++p.b;
    else if (r.resource_kind == "matmul_mem_C" && r.api == "rknn_destroy_mem") ++p.c;
    else if (r.resource_kind == "matmul_context" && r.api == "rknn_matmul_destroy") ++p.context;
    else return false;
  }
  if (owners.size() != expected_owners) return false;
  for (const auto& entry : owners) {
    const auto& p = entry.second;
    if (p.a != 1 || p.b != 1 || p.c != 1 || p.context != 1) return false;
  }
  return true;
}

inline bool graph_provider_pairs_complete(const std::vector<GraphResourceEvent>& events,
                                          std::size_t first, std::size_t expected_owners) {
  if (first > events.size()) return false;
  struct PairBits { int init = 0, destroy = 0; std::uintptr_t context = 0; };
  std::map<std::string, PairBits> owners;
  for (std::size_t i = first; i < events.size(); ++i) {
    const auto& e = events[i];
    if (e.owner_id.empty()) return false;
    if (e.api != "rknn_init_after" && e.api != "rknn_destroy") continue;
    auto& p = owners[e.owner_id];
    if (e.api == "rknn_init_after") {
      if (e.rc != 0 || e.context == 0 || p.init != 0) return false;
      p.init = 1; p.context = e.context;
    } else {
      if (e.rc != 0 || e.context == 0 || p.destroy != 0) return false;
      p.destroy = 1;
      if (p.context != 0 && p.context != e.context) return false;
      p.context = e.context;
    }
  }
  if (owners.size() != expected_owners) return false;
  for (const auto& entry : owners)
    if (entry.second.init != 1 || entry.second.destroy != 1 || entry.second.context == 0) return false;
  return true;
}

inline bool graph_output_leases_complete(const std::vector<GraphResourceEvent>& events,
                                         std::size_t first) {
  if (first > events.size()) return false;
  struct LeaseCounts { std::size_t gets=0, releases=0; };
  using LeaseKey=std::pair<std::string,std::uintptr_t>;
  std::map<LeaseKey,LeaseCounts> leases;
  for (std::size_t i=first;i<events.size();++i) {
    const auto& e=events[i];
    const bool get=e.api=="rknn_outputs_get";
    const bool release=e.api=="rknn_outputs_release" ||
                       e.api=="rknn_outputs_release_exception";
    if (!get && !release) continue;
    if (e.owner_id.empty() || e.context==0 || e.rc!=0) return false;
    auto& count=leases[LeaseKey{e.owner_id,e.context}];
    if (get) ++count.gets;
    else if (++count.releases>count.gets) return false;
  }
  for (const auto& item:leases)
    if (item.second.gets!=item.second.releases) return false;
  return true;
}

} // namespace bg52r1
