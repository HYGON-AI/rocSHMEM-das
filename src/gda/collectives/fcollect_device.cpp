// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "rocshmem/rocshmem.hpp"
#include "context_incl.hpp"
#include "gda/context_gda_tmpl_device.hpp"
#include "gda/gda_team.hpp"
#include "util.hpp"
#include <climits>
#include "fcollect_internal.hpp"

#if defined(USE_DAS)
namespace rocshmem {
namespace {

// Completion is batched at the caller: every PUT uses the original doorbell
// path. A credit miss drains this producer's partial batch or yields immediately.
template <typename Put, typename Quiet, typename Publish>
__device__ __forceinline__ size_t fcollect_put_batch(
    size_t first, size_t available, size_t count_bytes,
    FcollectSendCredits &credits, Put put, Quiet quiet, Publish publish) {
  size_t next = first, charged = 0;
  while (next < available && next - first < FcollectProgress::window) {
    const size_t remaining = count_bytes - next * FcollectProgress::slice_bytes;
    const size_t bytes = remaining < FcollectProgress::slice_bytes
        ? remaining : FcollectProgress::slice_bytes;
    if (credits.try_acquire(bytes) != FcollectSendCredits::Acquired) break;
    put(next, bytes);
    charged += bytes;
    ++next;
  }
  if (next != first) {
    quiet();
    credits.release(charged);
    publish(next);
    quiet();  // the registered ready source is now safe to reuse
  }
  return next;
}

// One leader's outstanding readers for a slice. Scalar words avoid a device
// scratch array; rank selection remains independent of external WG count.
struct FcollectPendingRanks {
  static constexpr unsigned capacity=256;
  uint64_t a, b, c, d;

  __host__ __device__ static constexpr uint64_t mask(unsigned count, unsigned offset) {
    return count <= offset ? 0 : count - offset >= 64 ? ~uint64_t{0}
                                                      : (uint64_t{1} << (count - offset)) - 1;
  }
  __host__ __device__ void reset(unsigned count) {
    a = mask(count, 0); b = mask(count, 64);
    c = mask(count, 128); d = mask(count, 192);
  }
  __host__ __device__ bool contains(unsigned rank) const {
    if (rank >= capacity) return false;
    const uint64_t word = rank < 64 ? a : rank < 128 ? b : rank < 192 ? c : d;
    return (word & (uint64_t{1} << (rank & 63))) != 0;
  }
  __host__ __device__ void erase(unsigned rank) {
    if (rank >= capacity) return;
    const uint64_t bit = ~(uint64_t{1} << (rank & 63));
    if (rank < 64) a &= bit;
    else if (rank < 128) b &= bit;
    else if (rank < 192) c &= bit;
    else d &= bit;
  }
  __host__ __device__ bool empty() const { return (a | b | c | d) == 0; }
};
// Compress out the owning IPC slot, then distribute the remaining sources
// cyclically across consumer waves. Every non-owner source has one reader.
__host__ __device__ constexpr int fcollect_consumer_rank(
    int index,int width,int slot,int first_domain,int domains) {
  int domain=index/(width-1)+first_domain;
  if(domain>=domains) domain-=domains;
  const int peer=index%(width-1);
  return domain*width+peer+(peer>=slot);
}

// Leader-only vote after equal, contiguous IPC domains have been certified.
// The caller fences every WG lane before entry and after the returned release.
// Local members acknowledge a release by clearing it before their next arrival;
// a domain leader sends its next global arrival only after gathering all local
// members. Thus no next-generation release can overwrite an unread one.
template <typename Ops>
__device__ __forceinline__ bool fcollect_hierarchical_vote(
    long *release,long *arrivals,int me,int ranks,int width,int first,int stride,
    long epoch,bool allowed,const Ops &ops) {
  auto wait=[&](const long *p) {
    long value;
    do { value=ops.load(p); } while(value!=epoch && value!=-epoch);
    return value;
  };
  const int leader=me-me%width;
  if(me!=leader) {
    const int peer=first+leader*stride;
    ops.publish_word(&arrivals[me],allowed?epoch:-epoch,peer);
    ops.drain(peer);
    const bool decision=wait(release)==epoch;
    ops.store(release,0);
    return decision;
  }
  bool decision=allowed;
  for(int rank=leader+1;rank<leader+width;++rank) {
    const long value=wait(&arrivals[rank]);
    decision=decision && value==epoch;
    ops.store(&arrivals[rank],0);
  }
  if(leader==0) {
    for(int rank=width;rank<ranks;rank+=width) {
      const long value=wait(&arrivals[rank]);
      decision=decision && value==epoch;
      ops.store(&arrivals[rank],0);
    }
    for(int rank=width;rank<ranks;rank+=width)
      ops.publish_word(release,decision?epoch:-epoch,first+rank*stride);
  } else {
    ops.publish_word(&arrivals[leader],decision?epoch:-epoch,first);
    ops.drain(first);
    decision=wait(release)==epoch;
    ops.store(release,0);
  }
  // Local release stores overlap the root's outstanding network releases.
  for(int rank=leader+1;rank<leader+width;++rank)
    ops.publish_word(release,decision?epoch:-epoch,first+rank*stride);
  if(leader==0)
    for(int rank=width;rank<ranks;rank+=width)ops.drain(first+rank*stride);
  for(int rank=leader+1;rank<leader+width;++rank)ops.drain(first+rank*stride);
  return decision;
}


// All slots are symmetric, registered, and private to non-PXN WG fcollect.
struct FcollectControl {
  enum { vote = 0, scratch = 1, decision = 2, release = 3,
         signal = 4, sync_sequence = 5 };
};

__device__ __forceinline__ long fcollect_load(const long *p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void fcollect_store(long *p, long value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One word carries both epoch and vote. Each receiver clears its inbox
// before the next arrival permits the sender to publish a new generation.
// Each inbox has one publisher; this ordering also protects WRITE publication.
// All WG threads publish their stores before the leader enters this handshake.
template <typename Ops>
__device__ __forceinline__ bool fcollect_vote_wg(
    GDATeam *team, bool allowed, const Ops &ops) {
  __syncthreads();
  __threadfence_system();
  __syncthreads();
  if (is_thread_zero_in_block()) {
    long *control = team->fcollect_control;
    const long previous = control[FcollectControl::sync_sequence];
    const long epoch = previous == LONG_MAX ? 1 : previous + 1;
    const int first = team->tinfo_wrt_world->pe_start;
    const int stride = team->tinfo_wrt_world->stride;
    long *arrivals = team->fcollect_pSync + (epoch & 1) * ROCSHMEM_BARRIER_SYNC_SIZE;
    bool decision = allowed;
    const long certified_width=fcollect_load(&control[6]);
    if(certified_width>0) {
      decision=fcollect_hierarchical_vote(&control[FcollectControl::release],
          arrivals,team->my_pe,team->num_pes,static_cast<int>(certified_width),
          first,stride,epoch,allowed,ops);
    } else if (team->my_pe == 0) {
      for (int rank = 1; rank < team->num_pes; ++rank) {
        long value;
        do { value = fcollect_load(&arrivals[rank]); }
        while (value != epoch && value != -epoch);
        decision = decision && value == epoch;
        fcollect_store(&arrivals[rank], 0);
      }
      // Every release in this phase carries the same value. Drain all peers
      // before changing the team-owned publication source.
      for (int rank = 1; rank < team->num_pes; ++rank) {
        ops.publish_word(&control[FcollectControl::release], decision ? epoch : -epoch,
                         first + rank * stride);
      }
      for (int rank = 1; rank < team->num_pes; ++rank) ops.drain(first + rank * stride);
    } else {
      ops.publish_word(&arrivals[team->my_pe], allowed ? epoch : -epoch, first);
      ops.drain(first);
      long value;
      do { value = fcollect_load(&control[FcollectControl::release]); }
      while (value != epoch && value != -epoch);
      decision = value == epoch;
      // This clear precedes the next arrival, which is the root's permission
      // to publish the next release. Thus a fast root cannot skip a waiter.
      fcollect_store(&control[FcollectControl::release], 0);
    }
    fcollect_store(&control[FcollectControl::decision], decision ? 1 : -1);
    control[FcollectControl::sync_sequence] = epoch;
  }
  __syncthreads();
  __threadfence_system();
  __syncthreads();
  return fcollect_load(&team->fcollect_control[FcollectControl::decision]) > 0;
}

template <typename Ops>
__device__ __forceinline__ void fcollect_join_wg(GDATeam *team, const Ops &ops) {
  (void)fcollect_vote_wg(team, true, ops);
}

__device__ __forceinline__ bool fcollect_heap_range(const void *ptr, size_t bytes) {
  const uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - constmem.heap_base;
  return offset < constmem.heap_size && bytes <= constmem.heap_size - offset;
}

// Per-call predicates are voted on even when one PE cannot use IPC. A positive
// width certifies equal team-aligned domains and every actual local slot map.
template <typename Ops>
__device__ __forceinline__ bool fcollect_admit_wg(
    GDATeam *team, long vote, const Ops &ops) {
  long *control = team->fcollect_control;
  if (is_thread_zero_in_block()) fcollect_store(&control[FcollectControl::vote], vote);
  fcollect_join_wg(team, ops);
  if (team->my_pe == 0 && is_thread_zero_in_block()) {
    long decision = fcollect_load(&control[FcollectControl::vote]);
    for (int rank = 1; decision > 0 && rank < team->num_pes; ++rank) {
      ops.get(&control[FcollectControl::scratch], &control[FcollectControl::vote], sizeof(long),
              team->get_pe_in_world(rank));
      if (fcollect_load(&control[FcollectControl::scratch]) != decision) decision = -1;
    }
    fcollect_store(&control[7], decision);
    for (int rank = 1; rank < team->num_pes; ++rank) {
      ops.put(&control[7], &control[7],
              sizeof(long), team->get_pe_in_world(rank));
    }
  }
  fcollect_join_wg(team, ops);
  return fcollect_load(&control[7]) > 0;
}

}  // namespace

// The canonical world-team allocation covers built-in and external modules.
// Byte admission stays independent of the host's WG count and partition size.
// Every controller polls its own posted CQ tickets before seeking more credit;
// it never blocks on admission or waits for consumer waves to release credit.
#if defined(GDA_MLX5)
__device__ bool fcollect_try_send(QueuePair *qp, void *dst, const void *src,
                                  size_t bytes, uint64_t *ticket) {
  auto *world=reinterpret_cast<GDATeam *>(device::ROCSHMEM_TEAM_WORLD);
  auto &credits=world->fcollect_progress->send_credits;
  const auto result=credits.try_acquire(bytes);
  if(result!=FcollectByteCredits::Acquired) return false;
  const bool posted=qp->fcollect_try_put(dst,src,bytes,ticket);
  if(!posted) credits.release(bytes);
  return posted;
}

__device__ void fcollect_release_send(size_t bytes) {
  auto *world=reinterpret_cast<GDATeam *>(device::ROCSHMEM_TEAM_WORLD);
  world->fcollect_progress->send_credits.release(bytes);
}
#endif

__device__ __noinline__ bool GDAContext::try_fcollectmem_same_slot_wg_nopxn(
    GDATeam *team, void *dst, const void *src, size_t rank_bytes,
    size_t offset_bytes, size_t count_bytes) {
  // Only team-uniform API properties can reject before the collective vote.
  if (constmem.pxn_enabled || team->num_pes > ROCSHMEM_BARRIER_SYNC_SIZE ||
      team->num_pes > FcollectPendingRanks::capacity ||
      team->tinfo_wrt_world->stride != 1 || count_bytes == 0 ||
      rank_bytes == 0 || offset_bytes > rank_bytes || count_bytes > rank_bytes - offset_bytes) return false;

  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  struct NativeOps {
    GDAContext &ctx;
    ActiveWFInfo &wf;
    __device__ __forceinline__ long load(const long *p) const { return fcollect_load(p); }
    __device__ __forceinline__ void store(long *p,long value) const { fcollect_store(p,value); }
    __device__ __forceinline__ void put(void *dst, const void *src, size_t bytes, int peer) const {
      ctx.internal_putmem(dst, src, bytes, peer, ctx.get_team_qp_index(team, peer), wf);
    }
    __device__ __forceinline__ void get(void *dst, const void *src, size_t bytes, int peer) const {
      ctx.internal_getmem(dst, src, bytes, peer, ctx.get_team_qp_index(team, peer), wf);
    }
    __device__ __forceinline__ void publish_word(long *dst, long value, int peer) const {
      int slot = -1;
      if (ctx.ipcImpl_.isIpcAvailable(constmem.my_pe, peer, &slot)) {
        fcollect_store(reinterpret_cast<long *>(ctx.get_local_ptr(dst, slot)), value);
      } else {
        const int qp = ctx.get_team_qp_index(team, peer);
        auto [address, key] = ctx.qps[qp].get_raddr_info(dst);
#if defined(GDA_SHCA)
        if (constmem.gda_provider == GDAProvider::SHCA) {
          // Team-owned registered source. Every receiver of this
          // publication phase receives the same value; drain precedes reuse.
          long *signal = &team->fcollect_control[FcollectControl::signal];
          fcollect_store(signal, value);
          ctx.qps[qp].put_nbi(reinterpret_cast<void *>(address), key, signal,
              ctx.qps[qp].get_lkey(reinterpret_cast<uintptr_t>(signal)), sizeof(long), wf);
          return;
        }
#endif
        ctx.qps[qp].atomic_cas_nofetch(reinterpret_cast<void *>(address), key, value, 0, wf);
      }
    }
    __device__ __forceinline__ void drain(int peer) const {
      int slot = -1;
      if (!ctx.ipcImpl_.isIpcAvailable(constmem.my_pe, peer, &slot)) {
        ctx.qps[ctx.get_team_qp_index(team, peer)].quiet(wf);
      }
    }
    GDATeam *team;
  } ops{*this, wf_info, team};

  const int width = constmem.ipc_shm_size;
  const int first = team->tinfo_wrt_world->pe_start;
  const int threads = get_flat_block_size();
  // Cache only immutable topology. Per-call buffers and WG width still vote.
  long topology = fcollect_load(&team->fcollect_control[6]);
  if (topology == 0) {
    bool supported = false;
#if defined(__HIP_DEVICE_COMPILE__) && ROCSHMEM_ARCH_HYGON && (defined(__gfx936__) || defined(__gfx938__))
    supported = (constmem.gda_provider == GDAProvider::MLX5 ||
                 constmem.gda_provider == GDAProvider::SHCA) && warpSize == WF_SIZE &&
        width > 1 && team->num_pes > width && team->num_pes % width == 0 &&
        constmem.ipc_stride == 1 && constmem.ipc_first_pe >= first &&
        (constmem.ipc_first_pe - first) % width == 0 &&
        constmem.ipc_first_pe + width <= first + team->num_pes;
#endif
    if (supported) {
      for (int slot = 0; slot < width; ++slot) {
        int mapped = -1;
        if (!ipcImpl_.isIpcAvailable(constmem.my_pe, constmem.ipc_first_pe + slot, &mapped) || mapped != slot)
          supported = false;
      }
    }
    const bool certified = fcollect_admit_wg(team, supported ? width : -1, ops);
    if (is_thread_zero_in_block()) fcollect_store(&team->fcollect_control[6], certified ? width : -1);
    __syncthreads();
    topology = fcollect_load(&team->fcollect_control[6]);
  }
  if (topology < 0) return false;
  const size_t pes = static_cast<size_t>(team->num_pes);
  bool eligible = threads >= WF_SIZE && rank_bytes <= SIZE_MAX / pes;
  const size_t output_bytes = eligible ? rank_bytes * pes : 0;
  const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
  eligible = eligible && fcollect_heap_range(dst, output_bytes) && fcollect_heap_range(src, rank_bytes) &&
      (da <= sa ? output_bytes <= sa - da : rank_bytes <= da - sa);
  if (!fcollect_vote_wg(team, eligible, ops)) {
    if (is_thread_zero_in_block()) LOGD_TRACE("fcollect same-slot fallback");
    return false;
  }

#if !defined(GDA_MLX5) && !defined(GDA_SHCA)
  return false;
#else

  constexpr size_t slice_bytes = FcollectProgress::slice_bytes;
  constexpr int window = FcollectProgress::window;
  const int ranks = team->num_pes;
  const int me = team->my_pe;
  const size_t chunks = (count_bytes - 1) / slice_bytes + 1;
  const int bank = team->fcollect_sequence_number & 1;
  if (team->fcollect_ready_base[bank] > static_cast<uint64_t>(LONG_MAX) - chunks) {
    fcollect_join_wg(team, ops);
    for (int i = get_flat_block_id(); i < 2 * ROCSHMEM_BARRIER_SYNC_SIZE; i += threads)
      fcollect_store(&team->fcollect_ready[i], 0);
    if (is_thread_zero_in_block()) team->fcollect_ready_base[0] = team->fcollect_ready_base[1] = 0;
    fcollect_join_wg(team, ops);
  }
  long *ready = team->fcollect_ready + bank * ROCSHMEM_BARRIER_SYNC_SIZE;
  const long base = team->fcollect_ready_base[bank];
  const int slot = me % width;
  const int mine = me / width;
  const int domains = ranks / width;
  // Descriptors are bounded metadata; payload always targets final output.
  auto &inflight=team->fcollect_progress->inflight;
  auto &next=team->fcollect_progress->next;
  auto &notified=team->fcollect_progress->notified;
  size_t local_published=0, consume_slice=0;
  bool net_done=false;
  FcollectPendingRanks pending;
  pending.reset(ranks);
  __shared__ int action, selected;
  __shared__ size_t selected_slice;
  if (is_thread_zero_in_block()) {
    selected_slice=0; selected=0;
    for (int d=0; d<domains; ++d) {
      next[d]=notified[d]=0;
      for (int j=0; j<window; ++j) inflight[d][j].phase=0;
    }
  }
  __threadfence_system();
  __syncthreads();

  int cursor=0;
  auto progress_net = [&] __device__ () __attribute__((always_inline)) {
#if defined(GDA_SHCA)
    if (constmem.gda_provider == GDAProvider::SHCA) {
      auto *world = reinterpret_cast<GDATeam *>(device::ROCSHMEM_TEAM_WORLD);
      auto &credits = world->fcollect_progress->send_credits;
      size_t floor = local_published;
      for (int d = 0; d < domains; ++d)
        if (d != mine) floor = min(floor, next[d]);
      // Prepare a full window when possible; never wait for credit to do so.
      if (local_published < chunks && local_published - floor < window) return;
      bool retired = true;
      for (int step = 0; step < domains; ++step) {
        const int d = (cursor + step) % domains;
        if (d == mine) continue;
        const int peer = first + d * width + slot;
        next[d] = fcollect_put_batch(next[d], local_published, count_bytes, credits,
            [&] __device__ (size_t k, size_t bytes) {
              const size_t off = offset_bytes + k * slice_bytes;
              char *out = static_cast<char *>(dst) + static_cast<size_t>(me) * rank_bytes + off;
              qps[get_team_qp_index(team, peer)].put_nbi(
                  out, static_cast<const char *>(src) + off, bytes, wf_info, true);
            },
            [&] __device__ () { ops.drain(peer); },
            [&] __device__ (size_t prefix) {
              ops.publish_word(&ready[me], base + static_cast<long>(prefix), peer);
            });
        notified[d] = next[d];
        retired = retired && next[d] == chunks;
      }
      net_done = retired;
      return;
    }
#endif
#if defined(GDA_MLX5)
    // Poll every connection, then publish only its contiguous ready prefix.
    bool retired=true;
    for(int step=0;!net_done && step<domains;++step) {
      int d=(cursor+step)%domains;
      if(d==mine) continue;
      const int qp_index=get_team_qp_index(team,first+d*width+slot);
      auto &qp=qps[qp_index];
      for(int j=0;j<window;++j) {
        auto &v=inflight[d][j];
        if(v.phase==1 || v.phase==3) {
          const bool complete=qp.fcollect_test(v.ticket);
          if(complete) {
            if(v.phase==1) {
              fcollect_release_send(min(slice_bytes,count_bytes-v.slice*slice_bytes));
              v.phase=2;
            } else v.phase=0;
          }
        }
      }
      if(notified[d]<next[d]) {
        auto &v=inflight[d][notified[d]%window];
        if(v.phase==2 && v.slice==notified[d] &&
            qp.fcollect_try_ready(&ready[me],&v.ticket)) {
          v.phase=3; ++notified[d];
        }
      }
      if(next[d]<local_published) {
        auto &v=inflight[d][next[d]%window];
        if(!v.phase) {
          size_t k=next[d],off=offset_bytes+k*slice_bytes;
          size_t len=min(slice_bytes,count_bytes-k*slice_bytes);
          char *out=static_cast<char*>(dst)+static_cast<size_t>(me)*rank_bytes+off;
          if(fcollect_try_send(&qp,out,static_cast<const char*>(src)+off,len,&v.ticket)) {
            v.slice=k;v.phase=1;++next[d];
          }
        }
      }
      retired=retired && notified[d]==chunks;
      for(int j=0;j<window;++j) retired=retired && inflight[d][j].phase==0;
    }
    net_done=net_done || retired;
#endif
  };
  const int waves=threads/WF_SIZE;
  if(waves>=2) {
    const int wave=get_flat_block_id()/WF_SIZE;
    if(wave==0) {
      // Communication and local publication progress without waiting for the
      // consumer waves. Payload lands in immutable final-output slices.
      auto &relayed=team->fcollect_progress->relayed;
      if(is_thread_zero_in_block())
        for(int d=0;d<domains;++d) relayed[d]=0;
      for(;;) {
        if(is_thread_zero_in_block()) {
          progress_net();

          bool forwarded=true;
          for(int d=0;d<domains;++d) {
            const int rank=d*width+slot;
            const long prefix=fcollect_load(&ready[rank]);
            if(prefix>base+static_cast<long>(relayed[d])) {
              const size_t available=min(chunks,static_cast<size_t>(prefix-base));
              // The release carries the acquired NIC/local-publication
              // visibility to each peer's local ready word. Peers pull data.
              for(int peer=0;peer<width;++peer) if(peer!=slot)
                fcollect_store(reinterpret_cast<long*>(get_local_ptr(&ready[rank],peer)),
                               base+static_cast<long>(available));
              relayed[d]=available;
            }
            forwarded=forwarded && relayed[d]==chunks;
          }
          size_t floor=local_published;
          for(int d=0;d<domains;++d) if(d!=mine) floor=min(floor,notified[d]);
          action=local_published<chunks && local_published-floor<window?2:0;
          selected_slice=local_published;
          if(local_published==chunks && net_done && forwarded) action=3;
        }
        __builtin_amdgcn_wave_barrier();
        if(action==3) break;
        if(action==2) {
          const size_t off=offset_bytes+selected_slice*slice_bytes;
          const size_t len=min(slice_bytes,count_bytes-selected_slice*slice_bytes);
          char *out=static_cast<char*>(dst)+static_cast<size_t>(me)*rank_bytes+off;
          memcpy_wave<MemcpyKind::Put>(out,const_cast<char*>(static_cast<const char*>(src)+off),len);
          __threadfence_system();
          __builtin_amdgcn_wave_barrier();
          if(is_thread_zero_in_block()) {
            ++local_published;
            fcollect_store(&ready[me],base+static_cast<long>(local_published));
          }
        }
        __builtin_amdgcn_wave_barrier();
        cursor=(cursor+1)%ranks;
      }
    } else if(wave<waves) {
      // Only complete waves copy. A partial trailing wave participates in the
      // WG entry/exit barriers but owns no sources.
      const int worker=wave-1, workers=waves-1;
      for(size_t k=0;k<chunks;++k) {
        const size_t off=offset_bytes+k*slice_bytes;
        const size_t len=min(slice_bytes,count_bytes-k*slice_bytes);
        for(int i=worker;i<domains*(width-1);i+=workers) {
          const int rank=fcollect_consumer_rank(i,width,slot,mine,domains);
          if(is_thread_zero_in_wave())
            while(fcollect_load(&ready[rank])<base+static_cast<long>(k)+1) {}
          __builtin_amdgcn_wave_barrier();
          // Every lane acquires before remote system-scope payload loads.
          __threadfence_system();
          char *out=static_cast<char*>(dst)+static_cast<size_t>(rank)*rank_bytes+off;
          memcpy_wave<MemcpyKind::Get>(out,get_local_ptr(out,rank%width),len);
        }
      }
    }
    __threadfence_system();
    __syncthreads();
  } else {
    for (;;) {
      if (is_thread_zero_in_block()) {
        progress_net();

        // One collective WG copy per iteration; choose a ready source fairly.
        action=0;
        for(int step=0;consume_slice<chunks && step<ranks;++step) {
          int rank=(cursor+step)%ranks;
          if(!pending.contains(rank)) continue;
          // The owning slot relays each slice and publishes into this PE's
          // local ready word. Waiting never generates remote IPC reads.
          auto *flag=&ready[rank];
          const long prefix=fcollect_load(flag);
          if(prefix>=base+static_cast<long>(consume_slice)+1) {
            action=1;selected=rank;selected_slice=consume_slice;break;
          }
        }
        // Publish local data only within a bounded distance of all NET peers.
        size_t floor=local_published;
        if(local_published<chunks)
          for(int d=0;d<domains;++d) if(d!=mine) floor=min(floor,notified[d]);
        if(!action && local_published<chunks && local_published-floor<window) {
          action=2;selected_slice=local_published;
        }
        if(consume_slice==chunks && net_done) action=3;
      }
      __syncthreads();

      if(action==3) break;
      size_t off=offset_bytes+selected_slice*slice_bytes;
      size_t len=min(slice_bytes,count_bytes-selected_slice*slice_bytes);
      if(action==1) {
        char *out=static_cast<char*>(dst)+static_cast<size_t>(selected)*rank_bytes+off;
        if(selected%width==slot) {
          // The ingress owner forwards readiness, while peers pull payload.
          if(is_thread_zero_in_block())
            for(int peer=0;peer<width;++peer) if(peer!=slot)
              fcollect_store(reinterpret_cast<long*>(get_local_ptr(&ready[selected],peer)),
                             base+static_cast<long>(selected_slice)+1);
        } else {
          __threadfence_system();
          memcpy_wg<MemcpyKind::Get>(out,get_local_ptr(out,selected%width),len);
        }
        __syncthreads();
        if(is_thread_zero_in_block()) {
          pending.erase(selected);
          if(pending.empty()) { ++consume_slice;pending.reset(ranks); }
        }
      } else if(action==2) {
        char *out=static_cast<char*>(dst)+static_cast<size_t>(me)*rank_bytes+off;
        memcpy_wg<MemcpyKind::Put>(out,const_cast<char*>(static_cast<const char*>(src)+off),len);
        __threadfence_system();
        __syncthreads();
        if(is_thread_zero_in_block()) {
          ++local_published;
          fcollect_store(&ready[me],base+local_published);
        }
      }
      __syncthreads();
      cursor=(cursor+1)%ranks;
    }
  }  // cooperative single-wave WG
  // Preserve all-reader completion before a following invocation reuses dst.
  fcollect_join_wg(team,ops);

  if(is_thread_zero_in_block()) {
    team->fcollect_ready_base[bank]+=chunks;
    ++team->fcollect_sequence_number;
  }
  __syncthreads();
  return true;
#endif
}
}  // namespace rocshmem
#endif  // USE_DAS
