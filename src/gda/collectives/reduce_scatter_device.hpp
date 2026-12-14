// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#if defined(USE_DAS)

namespace rocshmem {

namespace reduce_scatter_nopxn {
// Private scratch layout, IPC mappings and local reduction.

// Private to hybrid_reduce_scatter_wg_nopxn. No persistent Team fields, host
// allocations, diagnostic switches, or shared collective policy are required.
constexpr size_t kSliceBytes = 128 * 1024;
constexpr size_t kReadSliceBytes = 64 * 1024;
constexpr int kReadWindowSlices = 1;
constexpr size_t kSmallLimit = 1024 * 1024;
constexpr size_t kControlAlignment = 128;
constexpr size_t kControlHeaderBytes = 512;
// Reserve a separate NIC-written probe region in the legacy scratch layout.
constexpr size_t kLegacyProbeBytes = 128;
constexpr size_t kScratchAlignment = 4096;
constexpr size_t kVectorBytes = 16;
constexpr int kMaxLocalRanks = 8;
constexpr size_t kScratchBytes = ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double);
static_assert((kScratchAlignment & (kScratchAlignment - 1)) == 0);
static_assert(kControlHeaderBytes % kControlAlignment == 0);
static_assert(kSliceBytes % kScratchAlignment == 0);
static_assert(kReadSliceBytes % kScratchAlignment == 0);
static_assert(kReadWindowSlices > 0 && kReadWindowSlices <= 2);

template <typename T>
struct alignas(kVectorBytes) Pack {
  static_assert(std::is_arithmetic_v<T> && std::is_trivially_copyable_v<T>,
                "RS requires a trivially copyable arithmetic element type");
  static_assert(sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8,
                "RS supports 2-, 4- and 8-byte elements");
  static_assert(kVectorBytes % sizeof(T) == 0);
  static constexpr int width = kVectorBytes / sizeof(T);
  T value[width];
};

// Call only after checking kVectorBytes alignment. Copy representations into
// live Pack objects instead of dereferencing a Pack pointer into a T array.
template <typename T>
__device__ __forceinline__ Pack<T> load_pack(const T *source) {
  static_assert(sizeof(Pack<T>) == kVectorBytes);
  Pack<T> result;
  __builtin_memcpy(&result, __builtin_assume_aligned(source, kVectorBytes),
                   sizeof(result));
  return result;
}

template <typename T>
__device__ __forceinline__ Pack<T> load_pack_uncached(const T *source) {
  static_assert(sizeof(Pack<T>) == kVectorBytes);
  // uncached_load uses this address as an inline-assembly operand; it does
  // not dereference an __int128_t object through a C++ lvalue.
  return __builtin_bit_cast(Pack<T>, uncached_load(
      reinterpret_cast<__int128_t *>(const_cast<T *>(source))));
}

template <typename T>
__device__ __forceinline__ T load_uncached(const T *source) {
  return uncached_load(const_cast<T *>(source));
}

// put_asm reads its source through a signed integer pointer selected by size.
// Supply an actual object of that type, for both vector and scalar output.
// Publication remains the caller's publish_wg responsibility. The vector
// inline-assembly store also needs to retain its payload registers until the
// instruction has consumed them; a later caller fence is too late for that.
template <typename Value>
__device__ __forceinline__ void store_system(void *destination, const Value &value) {
  static_assert(std::is_trivially_copyable_v<Value>);
  static_assert(sizeof(Value) == 2 || sizeof(Value) == 4 ||
                sizeof(Value) == 8 || sizeof(Value) == kVectorBytes);
  using Bits = std::conditional_t<sizeof(Value) == 2, int16_t,
      std::conditional_t<sizeof(Value) == 4, int32_t,
      std::conditional_t<sizeof(Value) == 8, int64_t, __int128_t>>>;
  Bits bits = __builtin_bit_cast(Bits, value);
#if defined(__gfx936__) || defined(__gfx938__)
  if constexpr (sizeof(Value) == kVectorBytes) {
    // Keep the wait in the same asm statement: the compiler cannot otherwise
    // see the outstanding VMEM use of these input VGPRs. The fixed-width local
    // reduction exposed immediate payload-register reuse after this store.
    asm volatile("flat_store_dwordx4 %0, %1, glc slc\n"
                 "s_waitcnt vmcnt(0)"
                 :
                 : "v"(destination), "v"(bits)
                 : "memory");
    return;
  }
#endif
  put_asm(reinterpret_cast<uint8_t *>(&bits),
          reinterpret_cast<uint8_t *>(destination), sizeof(bits));
}

struct Slots {
  // NIC-written inboxes, separated from GPU-written publication words by
  // 128 bytes, as in the source RS protocol (not a cache-line-size claim).
  enum { vote = 0, decision_source = 1, received_control = 16,
         read_flush = 32, received_votes = kControlHeaderBytes / sizeof(long) };
};
static_assert(sizeof(long) == 8);
static_assert((Slots::read_flush + 1) * sizeof(long) <= kControlHeaderBytes);
static_assert(kScratchBytes >= 2 * kScratchAlignment + 3 * kSmallLimit);

// All bootstrap offsets depend only on the team size, never on a local vote.
__device__ __forceinline__ size_t control_rank_words(int ranks) {
  return (static_cast<size_t>(ranks) * sizeof(long) + kControlAlignment - 1) /
         kControlAlignment * (kControlAlignment / sizeof(long));
}

__device__ __forceinline__ size_t control_bytes(int ranks) {
  return (kControlHeaderBytes + 3 * control_rank_words(ranks) * sizeof(long) +
          kScratchAlignment - 1) & ~(kScratchAlignment - 1);
}

__device__ __forceinline__ void store(long *address, long value) {
  __hip_atomic_store(address, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool heap_range(const void *ptr, size_t bytes) {
  const uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - constmem.heap_base;
  return offset < constmem.heap_size && bytes <= constmem.heap_size - offset;
}

// Called by every WG lane. A leader-only fence cannot publish other lanes'
// input or output stores, nor acquire the payload for their subsequent loads.
template <typename Ops>
__device__ __forceinline__ void publish_wg(const Ops &ops) {
  ops.fence();
  __syncthreads();
}

__device__ __forceinline__ void acquire_wg() {
  __syncthreads();
  detail::atomic::threadfence<detail::atomic::memory_scope_system,
                             detail::atomic::memory_order_acquire>();
}

template <typename T>
struct State {
  long *control;
  T *tx;
  T *rx;
  T *partial;
  const T *inputs[kMaxLocalRanks];
  int local_size;
  int team_rank;
  int first_rank;
  int domains;
  int rank_words;
  int nreduce;
  int offset;
  int count;
};

struct ScratchLayout {
  uintptr_t control_address;
  size_t control_bytes;
  size_t bank_bytes;
  size_t required_bytes;
};

// Compute even for a rejecting PE: bootstrap words must have the same heap
// offset on every rank. Physical alignment/capacity are voted on by try_wg.
// Precondition: ranks is bounded by the barrier capacity, and small payloads
// are below kSmallLimit. pWrk belongs to a valid team even on a rejecting PE.
__device__ __forceinline__ ScratchLayout make_scratch_layout(
    const void *scratch, size_t bytes, bool small, int ranks) {
  const uintptr_t raw = reinterpret_cast<uintptr_t>(scratch);
  const size_t mask = kScratchAlignment - 1;
  const size_t padding = (kScratchAlignment - ((raw - constmem.heap_base) & mask)) & mask;
  const size_t bank_bytes = small ? max(kSliceBytes, (bytes + mask) & ~mask) : kSliceBytes;
  const size_t control = control_bytes(ranks);
  return {raw + padding, control, bank_bytes, padding + control + 3 * bank_bytes};
}

// Construct IPC input mappings only after all ranks accept the fast path.
template <typename T, typename Ops>
__device__ __forceinline__ State<T> make_state(
    const ScratchLayout &layout, const T *source, int nreduce, int offset,
    int count, int first, int rank, int ranks, int local, int slot, const Ops &ops) {
  State<T> s{};
  s.control = reinterpret_cast<long *>(layout.control_address);
  s.tx = reinterpret_cast<T *>(layout.control_address + layout.control_bytes);
  s.rx = reinterpret_cast<T *>(layout.control_address + layout.control_bytes + layout.bank_bytes);
  s.partial = reinterpret_cast<T *>(layout.control_address + layout.control_bytes + 2 * layout.bank_bytes);
  s.inputs[0] = source;
  for (int p = 0, index = 1; p < local; ++p) {
    if (p != slot) {
      s.inputs[index++] = reinterpret_cast<const T *>(ops.local_ptr(source, p));
    }
  }
  s.local_size = local;
  s.team_rank = rank;
  s.first_rank = first;
  s.domains = ranks / local;
  s.rank_words = static_cast<int>(control_rank_words(ranks));
  s.nreduce = nreduce;
  s.offset = offset;
  s.count = count;
  return s;
}

// RS-only leaf: retain the source's 16-byte vector body, scalar tail,
// uncached NIC payload reads and system-scope output stores. IPC mappings are
// prepared once per invocation, rather than looked up in the element loop.
template <typename T, ROCSHMEM_OP Op, int LocalRanks>
__device__ __forceinline__ void reduce_slice_impl(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  static_assert(LocalRanks == 0 || (LocalRanks > 1 && LocalRanks <= kMaxLocalRanks));
  const int local = LocalRanks ? LocalRanks : s.local_size;
  constexpr int width = Pack<T>::width;
  const int tid = get_flat_block_id(), threads = get_flat_block_size();
  const T *inputs[kMaxLocalRanks];
  bool aligned = (reinterpret_cast<uintptr_t>(dest) % kVectorBytes) == 0 &&
                 (!received || (reinterpret_cast<uintptr_t>(received) % kVectorBytes) == 0);
  for (int p = 0; p < local; ++p) {
    inputs[p] = s.inputs[p] + offset;
    aligned = aligned && (reinterpret_cast<uintptr_t>(inputs[p]) % kVectorBytes) == 0;
  }
  const int vectors = aligned ? count / width : 0;
  for (int i = tid; i < vectors; i += threads) {
    Pack<T> result = load_pack(inputs[0] + i * width);
    for (int p = 1; p < local; ++p) {
      Pack<T> value = load_pack(inputs[p] + i * width);
      #pragma unroll
      for (int v = 0; v < width; ++v)
        OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    }
    if (received) {
      Pack<T> value = load_pack_uncached(received + i * width);
      #pragma unroll
      for (int v = 0; v < width; ++v)
        OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    }
    store_system(dest + i * width, result);
  }
  for (int i = vectors * width + tid; i < count; i += threads) {
    T result = inputs[0][i];
    for (int p = 1; p < local; ++p) {
      T value = inputs[p][i];
      OpWrap<Op>::Calc(&value, &result, 0);
    }
    if (received) {
      T value = load_uncached(received + i);
      OpWrap<Op>::Calc(&value, &result, 0);
    }
    store_system(dest + i, result);
  }
}

template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_slice(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  reduce_slice_impl<T, Op, 0>(dest, s, offset, count, received);
}

// Only local reduction width is specialized; every domain count uses the same
// communication protocol. Other complete IPC widths use the generic leaf.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void reduce_pipeline_slice(
    T *dest, const State<T> &s, size_t offset, int count, const T *received) {
  if (s.local_size == kMaxLocalRanks)
    reduce_slice_impl<T, Op, kMaxLocalRanks>(dest, s, offset, count, received);
  else if (s.local_size == 4)
    reduce_slice_impl<T, Op, 4>(dest, s, offset, count, received);
  else if (s.local_size == 2)
    reduce_slice_impl<T, Op, 2>(dest, s, offset, count, received);
  else
    reduce_slice_impl<T, Op, 0>(dest, s, offset, count, received);
}

// Merge a staged local partial with the received contribution. Used by both
// the overlapped READ path and the general inter-node ring.
template <typename T, ROCSHMEM_OP Op>
__device__ __forceinline__ void merge_staged(
    T *output, const T *staged, const T *received, int count) {
  constexpr int width = Pack<T>::width;
  const int tid = get_flat_block_id(), threads = get_flat_block_size();
  const bool aligned = ((reinterpret_cast<uintptr_t>(staged) |
                         reinterpret_cast<uintptr_t>(received) |
                         reinterpret_cast<uintptr_t>(output)) % kVectorBytes) == 0;
  const int vectors = aligned ? count / width : 0;
  for (int i = tid; i < vectors; i += threads) {
    Pack<T> result = load_pack_uncached(staged + i * width);
    Pack<T> value = load_pack_uncached(received + i * width);
    #pragma unroll
    for (int v = 0; v < width; ++v)
      OpWrap<Op>::Calc(value.value + v, result.value + v, 0);
    store_system(output + i * width, result);
  }
  for (int i = vectors * width + tid; i < count; i += threads) {
    T result = load_uncached(staged + i);
    T value = load_uncached(received + i);
    OpWrap<Op>::Calc(&value, &result, 0);
    store_system(output + i, result);
  }
}

// Private admission, transfer progression and completion protocols.
// All lanes participate. Each QP belongs to exactly one lane; completion
// still covers the entire context, including QPs used by other teams.
// IPC completion follows every QP, and every lane joins before rendezvous.
// The adapter enables this only for transports supporting distinct-QP polls.
template <typename Ops>
__device__ __forceinline__ void complete_context_wg(
    size_t num_qps, int thread, int threads, const Ops &ops) {
  for (size_t qp = static_cast<size_t>(thread); qp < num_qps;
       qp += static_cast<size_t>(threads))
    ops.complete_qp(qp);
  __syncthreads();
  if (thread == 0) ops.complete_ipc();
  __syncthreads();
}

struct AdmissionTree {
  int parent;
  int child_begin;
  int local_children;
  int leader_begin;
  int leader_children;

  __device__ __forceinline__ int count() const {
    return local_children + leader_children;
  }
  __device__ __forceinline__ int child(int index) const {
    return index < local_children ? child_begin + index
        : leader_begin + 8 * (index - local_children);
  }
};

// Groups of at most eight contiguous ranks feed a binary tree of group leaders.
// This bootstrap uses no IPC topology that is still being voted on.
__device__ __forceinline__ AdmissionTree admission_tree(int rank, int ranks) {
  const int group = rank / 8;
  if (rank % 8) return {group * 8, 0, 0, 0, 0};
  const int groups = (ranks + 7) / 8;
  return {group ? ((group - 1) / 2) * 8 : -1, rank + 1,
          min(7, ranks - rank - 1), (2 * group + 1) * 8,
          max(0, min(2, groups - (2 * group + 1)))};
}

// Reuse the bounded-fanout admission tree for every team rendezvous. Each
// parent's arrival slots are cleared BEFORE its children are released. The
// root never writes slot zero: a released peer may already be incrementing
// it in a subsequent public atomic barrier. All WG lanes participate after
// context completion and input publication; no IPC topology is assumed.
template <typename Ops>
__device__ __forceinline__ void rendezvous_wg(
    GDATeam *team, int wave, int waves, bool wave_leader, const Ops &ops) {
  long *sync = team->barrier_pSync;
  const long flag = 1;
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  if (wave_leader) {
    for (int index = wave; index < tree.count(); index += waves) {
      long *arrival = sync + tree.child(index);
      ops.wait(arrival, flag);
      store(arrival, ROCSHMEM_SYNC_VALUE);
    }
  }
  __syncthreads();
  if (tree.parent >= 0 && is_thread_zero_in_block()) {
    ops.join_signal(sync + team->my_pe, &flag,
                    team->get_pe_in_world(tree.parent));
    ops.wait(sync, flag);
    store(sync, ROCSHMEM_SYNC_VALUE);
  }
  __syncthreads();
  for (int index = wave; index < tree.count(); index += waves)
    ops.join_signal_wave(sync, &flag, team->get_pe_in_world(tree.child(index)));
  if (wave_leader) {
    for (int index = wave; index < tree.count(); index += waves)
      ops.join_drain(team->get_pe_in_world(tree.child(index)));
  }
  ops.fence();
  __syncthreads();
}

// WG leader only. Each child sends once into its own inbox index; zero means
// not yet arrived. Negative votes or differing modes reject the whole team.
template <typename Ops>
__device__ __forceinline__ long gather_admission_votes(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  long decision = vote;
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  for (int index = 0; index < tree.count(); ++index) {
    const int child = tree.child(index);
    ops.wait_nonzero(control + Slots::received_votes + child);
    ops.hdp(team->get_pe_in_world(child));
    detail::atomic::threadfence<detail::atomic::memory_scope_system,
                               detail::atomic::memory_order_acquire>();
    if (uncached_load(control + Slots::received_votes + child) != decision)
      decision = -1;
  }
  return decision;
}

// WG leader only. Vote and decision use distinct immutable source words:
// an ancestor may deliver the decision while the upward PUT is still pending.
// Neither word can be reused before the rejection join or final payload join.
template <typename Ops>
__device__ __forceinline__ void exchange_admission_decision(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  const AdmissionTree tree = admission_tree(team->my_pe, team->num_pes);
  long decision = gather_admission_votes(team, control, vote, ops);
  if (team->my_pe != 0) {
    const int peer = team->get_pe_in_world(tree.parent);
    // No transfer has used this rank's vote word before its subtree is ready.
    store(control + Slots::vote, decision);
    ops.fence();
    ops.put_nbi(control + Slots::received_votes + team->my_pe,
                control + Slots::vote, sizeof(long), peer);
    ops.wait_nonzero(control + Slots::received_control);
    ops.hdp(peer);
    detail::atomic::threadfence<detail::atomic::memory_scope_system,
                               detail::atomic::memory_order_acquire>();
    decision = uncached_load(control + Slots::received_control);
  }
  store(control + Slots::decision_source, decision);
  ops.fence();
  for (int index = 0; index < tree.count(); ++index)
    ops.put_nbi(control + Slots::received_control,
                control + Slots::decision_source, sizeof(long),
                team->get_pe_in_world(tree.child(index)));
}

// All team WGs enter this bootstrap, including a PE whose local admission
// failed. Only existing symmetric scratch and the team barrier are needed.
template <typename Ops>
__device__ __forceinline__ bool admit_wg(
    GDATeam *team, long *control, long vote, const Ops &ops) {
  ops.join();  // Previous users of this team's pWrk have all left.
  for (int i = get_flat_block_id(); static_cast<size_t>(i) < control_bytes(team->num_pes) / sizeof(long);
       i += get_flat_block_size())
    store(control + i, 0);
  __syncthreads();
  if (is_thread_zero_in_block()) store(control + Slots::vote, vote);
  publish_wg(ops);
  ops.join();  // Every inbox is initialized and all input writers have joined.
  if (is_thread_zero_in_block())
    exchange_admission_decision(team, control, vote, ops);
  acquire_wg();
  const bool accepted = uncached_load(control + Slots::decision_source) > 0;
  __syncthreads();
  // A fallback may reuse scratch immediately; finish all control traffic first.
  // Accepted work retains these words until try_wg's final team join.
  if (!accepted) ops.join();
  return accepted;
}

// Separate peer-indexed arrays prevent a faster, different peer from advancing
// a counter past the value currently being awaited. READ visits each peer once;
// the ring advances one monotonic sequence per neighbor across all tiles/steps.
template <typename T>
__device__ __forceinline__ long *ready_word(const State<T> &s, int rank) {
  return s.control + Slots::received_votes + s.rank_words + rank;
}

template <typename T>
__device__ __forceinline__ long *credit_word(const State<T> &s, int rank) {
  return s.control + Slots::received_votes + 2 * s.rank_words + rank;
}

// Every lane participates. Only the first round computes this rank's local
// contribution while READ is outstanding; later rounds accumulate in place.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_read_window_wg(
    T *dest, const State<T> &s, int processed, int count, int peer,
    bool first_round, bool last_round, const Ops &ops) {
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  if (is_thread_zero_in_block()) {
    for (size_t off = 0; off < bytes; off += kReadSliceBytes)
      ops.read_nbi(reinterpret_cast<char *>(s.rx + processed) + off,
                    reinterpret_cast<char *>(s.tx + processed) + off,
                    min(kReadSliceBytes, bytes - off), peer);
  }
  __syncthreads();
  // Overlap this window's READ with its local partial in the third bank.
  if (first_round)
    reduce_slice<T, Op>(s.partial + processed, s,
        static_cast<size_t>(s.team_rank) * s.nreduce + s.offset + processed,
        count, nullptr);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.drain(peer);
    // CQ completion alone did not make incoming READ bytes stable to the GPU
    // in wire-witness tests. Read the local RX back through the same NIC's
    // self QP before consuming it; the probe result itself is not consumed.
    ops.flush_read_visibility(s.control + Slots::read_flush, s.rx + processed,
                              min(bytes, sizeof(long)));
    ops.hdp(peer);
  }
  acquire_wg();
  T *output = last_round ? dest + s.offset + processed : s.partial + processed;
  merge_staged<T, Op>(output, s.partial + processed,
                      s.rx + processed, count);
}

template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void small_wg(T *dest, const State<T> &s, const Ops &ops) {
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  const int domain = s.team_rank / s.local_size;
  const int slot = s.team_rank % s.local_size;
  constexpr int window = static_cast<int>(kReadSliceBytes / sizeof(T)) * kReadWindowSlices;
  for (int round = 1; round < s.domains; ++round) {
    int outgoing_domain = domain + round;
    if (outgoing_domain >= s.domains) outgoing_domain -= s.domains;
    int incoming_domain = domain - round;
    if (incoming_domain < 0) incoming_domain += s.domains;
    const int outgoing = outgoing_domain * s.local_size + slot;
    const int incoming = incoming_domain * s.local_size + slot;
    reduce_slice<T, Op>(s.tx, s, static_cast<size_t>(outgoing) * s.nreduce + s.offset,
                        s.count, nullptr);
    publish_wg(ops);
    if (is_thread_zero_in_block()) {
      ops.publish_counter(ready_word(s, s.team_rank), 1, s.first_rank + outgoing);
      ops.wait(ready_word(s, incoming), 1);
    }
    for (int processed = 0; processed < s.count;) {
      const int count = min(window, s.count - processed);
      small_read_window_wg<T, Op>(dest, s, processed, count,
          s.first_rank + incoming, round == 1, round == s.domains - 1, ops);
      processed += count;
    }
    // ACK after every lane has consumed RX. Await the outgoing receiver's
    // ACK before overwriting TX for the next round (which has another peer).
    publish_wg(ops);
    if (is_thread_zero_in_block()) {
      ops.publish_counter(credit_word(s, s.team_rank), 1, s.first_rank + incoming);
      ops.wait(credit_word(s, outgoing), 1);
      ops.drain(s.first_rank + incoming);
    }
    acquire_wg();
  }
}

// Complete the outgoing payload and its visibility probe before publishing
// ready. The receiver's credit separately protects reuse of its RX bank.
template <typename T, typename Ops>
__device__ __forceinline__ void exchange_ring_slice_wg(
    const State<T> &s, int count, int left, int right, long epoch, const Ops &ops) {
  const int left_pe = s.first_rank + left, right_pe = s.first_rank + right;
  ops.write_nbi_wg(s.rx, s.tx, static_cast<size_t>(count) * sizeof(T), right_pe);
  publish_wg(ops);
  if (is_thread_zero_in_block()) {
    ops.drain(right_pe);
    // A completed PUT alone did not suffice in the source wire-witness checks.
    ops.read_nbi(s.partial, s.rx, sizeof(long), right_pe);
    ops.drain(right_pe);
    ops.publish_counter(ready_word(s, s.team_rank), epoch, right_pe);
    ops.wait(ready_word(s, left), epoch);
    ops.hdp(left_pe);
  }
  acquire_wg();
}

// Depth-one ring between matching local slots in every IPC domain. Scratch
// payload capacity is constant with domain count. The last step writes output
// directly; intermediate steps fuse into TX for the next neighbor transfer.
template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ void pipeline_wg(T *dest, const State<T> &s, const Ops &ops) {
  const int slice = static_cast<int>(kSliceBytes / sizeof(T));
  const int domain = s.team_rank / s.local_size;
  const int slot = s.team_rank % s.local_size;
  const int left_domain = domain ? domain - 1 : s.domains - 1;
  const int right_domain = domain + 1 == s.domains ? 0 : domain + 1;
  const int left = left_domain * s.local_size + slot;
  const int right = right_domain * s.local_size + slot;
  const int left_pe = s.first_rank + left;
  // admit_wg published all input writers, joined the team, and acquired
  // on every lane before selecting this payload path.
  long last_sent = 0;
  for (int processed = 0; processed < s.count;) {
    const int count = min(slice, s.count - processed);
    const int offset = s.offset + processed;
    int target_domain = left_domain;
    for (int step = 0; step < s.domains - 1; ++step) {
      const long epoch = last_sent + 1;
      if (is_thread_zero_in_block() && last_sent)
        ops.wait(credit_word(s, right), last_sent);
      __syncthreads();
      if (step == 0)
        reduce_pipeline_slice<T, Op>(s.tx, s,
            static_cast<size_t>(left) * s.nreduce + offset, count, nullptr);
      publish_wg(ops);
      exchange_ring_slice_wg(s, count, left, right, epoch, ops);
      target_domain = target_domain ? target_domain - 1 : s.domains - 1;
      const int target = target_domain * s.local_size + slot;
      T *output = step == s.domains - 2 ? dest + offset : s.tx;
      reduce_pipeline_slice<T, Op>(output, s,
          static_cast<size_t>(target) * s.nreduce + offset, count, s.rx);
      publish_wg(ops);
      // All RX readers join before the left neighbor can refill this slot.
      if (is_thread_zero_in_block()) ops.publish_counter(credit_word(s, s.team_rank), epoch, left_pe);
      __syncthreads();
      last_sent = epoch;
    }
    processed += count;
  }
  if (is_thread_zero_in_block()) {
    ops.wait(credit_word(s, right), last_sent);
    ops.drain(left_pe);
  }
  // All payload/credit operations have completed. The enclosing final team
  // join also joins local input readers before the caller may reuse its input.
  publish_wg(ops);
}

template <typename T, ROCSHMEM_OP Op, typename Ops>
__device__ __forceinline__ bool try_wg(
    GDATeam *team, T *dest, const T *source, int nreduce, int offset, int count,
    int first, int stride, int ranks, int rank, const Ops &ops) {
  // Only team-uniform API/range properties can reject before the vote. The
  // caller has already selected a valid non-PXN hierarchical team/context.
  if (count <= 0 || nreduce <= 0 || offset < 0 || offset > nreduce || count > nreduce - offset ||
      ranks < 4 || ranks > ROCSHMEM_BARRIER_SYNC_SIZE || stride != 1) return false;
  const size_t bytes = static_cast<size_t>(count) * sizeof(T);
  const int local = constmem.ipc_shm_size;
  const int slot = ops.local_slot();
  const bool complete_domains = local > 1 && local <= kMaxLocalRanks &&
      ranks % local == 0 && ranks / local >= 2;
  const int domains = complete_domains ? ranks / local : 0;
  const bool workload_ok = complete_domains &&
      bytes <= SIZE_MAX / static_cast<size_t>(domains - 1);
  const size_t work = workload_ok ? bytes * static_cast<size_t>(domains - 1) : 0;
  bool small = workload_ok && work < kSmallLimit;
  ScratchLayout layout = make_scratch_layout(team->pWrk, bytes, small, ranks);
  if (small && layout.required_bytes > kScratchBytes) {
    small = false;
    layout = make_scratch_layout(team->pWrk, bytes, false, ranks);
  }
  const size_t tiles = bytes / kSliceBytes + (bytes % kSliceBytes != 0);
  const bool epochs_ok = workload_ok &&
      tiles <= static_cast<size_t>(INT64_MAX) / static_cast<size_t>(domains - 1);
  bool supported = (constmem.gda_provider == GDAProvider::MLX5 ||
                    constmem.gda_provider == GDAProvider::SHCA) &&
      workload_ok && epochs_ok && slot >= 0 && slot < local &&
      constmem.ipc_stride == 1 && first % local == 0 && rank >= 0 && rank < ranks &&
      rank % local == slot && constmem.ipc_first_pe == first + (rank / local) * local;
#if !(defined(__gfx936__) || defined(__gfx938__))
  supported = supported && small;
#endif
  // get_local_ptr maps the IPC heap, not arbitrary externally registered
  // user buffers. Validate complete blocks before constructing any mappings.
  const size_t block_bytes = static_cast<size_t>(nreduce) * sizeof(T);
  const bool size_ok = block_bytes <= SIZE_MAX / static_cast<size_t>(ranks);
  const size_t source_bytes = size_ok ? block_bytes * static_cast<size_t>(ranks) : 0;
  const uintptr_t da = reinterpret_cast<uintptr_t>(dest), sa = reinterpret_cast<uintptr_t>(source);
  supported = supported && size_ok && heap_range(source, source_bytes) && heap_range(dest, block_bytes) &&
      (da <= sa ? block_bytes <= sa - da : source_bytes <= da - sa);

  supported = supported && heap_range(team->pWrk, kScratchBytes) &&
      (constmem.heap_base & (kScratchAlignment - 1)) == 0 &&
      layout.required_bytes <= kScratchBytes;
  if (supported) {
    for (int p = 0; p < local; ++p)
      supported = ops.mapped_slot(constmem.ipc_first_pe + p) == p && supported;
  }
  long *control = reinterpret_cast<long *>(layout.control_address);
  // Encode the chosen mode and IPC width, so mismatching local topology or
  // capability cannot put peers on different protocols. Negative votes reject.
  const long policy = (static_cast<long>(kReadSliceBytes / 1024) << 8) |
      (static_cast<long>(kSliceBytes / 1024) << 18) |
      (static_cast<long>(kReadWindowSlices) << 28);
  const long vote = supported ? policy | local | (small ? 16 : 32) : -1;
  if (!admit_wg(team, control, vote, ops)) return false;

  const State<T> s = make_state<T>(layout, source, nreduce, offset, count,
                                  first, rank, ranks, local, slot, ops);
  if (is_thread_zero_in_block())
    LOGD_TRACE("non-PXN reduce-scatter ring=%d provider=%d bytes=%zu",
               static_cast<int>(!small), static_cast<int>(constmem.gda_provider), bytes);
  if (small) small_wg<T, Op>(dest, s, ops);
  else pipeline_wg<T, Op>(dest, s, ops);
  publish_wg(ops);
  // No state persists in pWrk. Drain/ACK/join before another collective or
  // the next invocation is allowed to overwrite either payload or control.
  ops.join();
  return true;
}

}  // namespace reduce_scatter_nopxn

// Reduce-scatter routing and device entry points.
// PXN allreduce and reduce-scatter share local reduction and domain exchange;
// only the output interval differs. Native reduce-scatter retains its ring.
template <typename T, ROCSHMEM_OP Op>
__device__ bool GDAContext::internal_try_reduce_scatter_wg_proxy(GDATeam *team_obj, T *dest, const T *source,
                                                                 int nelems, int elem_offset, int elem_count) {
  if (nelems <= 0) {
    return false;
  }

  const auto *info = team_obj->tinfo_wrt_world;
  if (!constmem.pxn_enabled) {
    const int local_size = constmem.ipc_shm_size;
    int local_slot = -1;
    if (!ipcImpl_.isIpcAvailable(constmem.my_pe, constmem.my_pe, &local_slot) || local_size <= 1 || info->stride != 1 ||
        constmem.ipc_stride != 1 || info->pe_start % local_size != 0 || team_obj->num_pes <= local_size ||
        team_obj->num_pes % local_size != 0 || nelems <= 1024) {
      return false;
    }
    if (hybrid_reduce_scatter_wg_nopxn<T, Op>(team_obj, dest, source, nelems, elem_offset, elem_count, info->pe_start,
                                        info->stride, team_obj->num_pes, team_obj->my_pe) != ROCSHMEM_SUCCESS) {
      LOGD_ERROR_ABORT("Non-PXN reduce-scatter ring failed");
    }
    // The original ring completes its own synchronization.
    return true;
  } else {
    if (proxy::SelectProxyCollectiveLayout(team_obj, info->pe_start, info->stride, team_obj->num_pes) ==
        proxy::ProxyCollectiveLayout::None) {
      return false;
    }
    internal_reduce_wg_ipc_domain_pxn<T, Op, true>(team_obj, dest, source, nelems, elem_offset, elem_count);
  }
  barrier_wg(reinterpret_cast<rocshmem_team_t>(team_obj));
  return true;
}

/*
 * Reduce-scatter: PE r receives the element-wise reduction of
 * source[r*nreduce .. (r+1)*nreduce - 1] across all PEs into dest[0..nreduce-1].
 *
 * The operation uses team-owned pWrk and pSync. Concurrent workgroups must
 * use distinct team instances and input/output buffers. All threads in the
 * invoking workgroup must participate in the operation and matching barriers.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ int GDAContext::reduce_scatter_wg_das(rocshmem_team_t team, T *dest, const T *source, int nreduce,
                                                 int elem_offset, int elem_count) {
  GDATeam *team_obj = reinterpret_cast<GDATeam *>(team);
  int PE_size = team_obj->tinfo_wrt_world->size;
  int PE_start = team_obj->tinfo_wrt_world->pe_start;
  int stride = team_obj->tinfo_wrt_world->stride;
  int my_pe = constmem.my_pe;
  int team_rank = (my_pe - PE_start) / stride;

  if (elem_count < 0) elem_count = nreduce;
  if (internal_try_collective_pxn(team_obj, PE_start, stride, PE_size, "reduce-scatter",
      [&] __device__() {
        if (proxy::SelectProxyCollectiveLayout(team_obj, PE_start, stride, PE_size) ==
            proxy::ProxyCollectiveLayout::None) {
          return false;
        }
        // Publish all inputs before a proxy reads another PE's IPC mapping.
        internal_try_sync_pxn(team_obj, team_obj->barrier_pSync, ThreadScope::wg);
        return elem_count == 0 ||
               internal_try_reduce_scatter_wg_proxy<T, Op>(team_obj, dest, source, nreduce, elem_offset, elem_count);
      })) {
    return ROCSHMEM_SUCCESS;
  }

  if (!constmem.pxn_enabled &&
      internal_try_reduce_scatter_wg_proxy<T, Op>(team_obj, dest, source, nreduce, elem_offset, elem_count)) {
    return ROCSHMEM_SUCCESS;
  }

  long *pSync = team_obj->reduce_pSync;
  T *pWrk = reinterpret_cast<T *>(team_obj->pWrk);
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  int wg_id = get_flat_block_id();
  int wg_size = get_flat_block_size();
  int pWrk_elems = static_cast<int>(ROCSHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(double) / sizeof(T));
  int chunk_size = max(1, pWrk_elems / PE_size);
  int n_chunks = (elem_count + chunk_size - 1) / chunk_size;
  int64_t flag_val = 1;
  int finish = PE_start + stride * PE_size;

  // pWrk holds one incoming contribution per PE, so process large inputs in chunks.
  for (int c = 0; c < n_chunks; c++) {
    int offset = elem_offset + c * chunk_size;
    int count = min(chunk_size, elem_offset + elem_count - offset);

    // In-place output aliases source block zero. Preserve that contribution
    // in our own scratch slot before seeding the output from another block.
    if (dest == source) {
      for (int j = wg_id; j < count; j += wg_size) {
        pWrk[team_rank * chunk_size + j] = source[offset + j];
      }
      __syncthreads();
    }

    // Seed this PE's output block with its local contribution.
    for (int j = wg_id; j < count; j += wg_size) {
      dest[offset + j] = source[team_rank * nreduce + offset + j];
    }
    __threadfence_system();
    __syncthreads();

    /*
     * Send each remote PE this PE's contribution to that remote PE's output
     * block. The payload and ready flag use the same RC QP, so the receiver
     * cannot observe the flag before the payload is remotely visible.
     */
    for (int pe = PE_start; pe < finish; pe += stride) {
      if (pe != my_pe) {
        int remote_rank = (pe - PE_start) / stride;
        int qp_index = get_qp_index(pe, wf_info);
        const T *contribution = source + remote_rank * nreduce + offset;
        if (dest == source && remote_rank == 0) {
          contribution = pWrk + team_rank * chunk_size;
        }
        internal_putmem_nbi_wg(pWrk + team_rank * chunk_size, contribution, count * sizeof(T), pe, qp_index, wf_info);
        if (is_thread_zero_in_block()) {
          pSync[team_rank] = flag_val;
          __threadfence_system();
          internal_putmem(pSync + team_rank, pSync + team_rank, sizeof(*pSync), pe, qp_index, wf_info);
          pSync[team_rank] = ROCSHMEM_SYNC_VALUE;
        }
      }
    }
    threadfence_system();
    __syncthreads();

    // Wait for every remote contribution, then reduce it into dest.
    for (int pe = PE_start; pe < finish; pe += stride) {
      if (pe != my_pe) {
        int remote_rank = (pe - PE_start) / stride;
        if (is_thread_zero_in_block()) {
          wait_until(&pSync[remote_rank], ROCSHMEM_CMP_EQ, flag_val);
        }
        __syncthreads();
        for (int j = wg_id; j < count; j += wg_size) {
          T value = uncached_load(pWrk + remote_rank * chunk_size + j);
          OpWrap<Op>::Calc(&value, dest + offset + j, 0);
        }
        __syncthreads();
        threadfence_system();
      }
    }
    __syncthreads();

    // Reset synchronization slots before the next chunk reuses them.
    for (int j = wg_id; j < PE_size; j += wg_size) {
      pSync[j] = ROCSHMEM_SYNC_VALUE;
    }
    threadfence_system();
    __syncthreads();

    // Ensure all PEs finish this chunk before pWrk and pSync are reused.
    barrier_wg(team);
  }

  return ROCSHMEM_SUCCESS;
}

/*
 * Hierarchical reduce-scatter for teams spanning multiple IPC domains.
 * The private multi-domain path below uses bounded READ rounds with local
 * overlap or a 128 KiB depth-one ring. The original ring remains the fallback:
 * Each local slot first reduces matching source blocks from its IPC peers
 * into pWrk, then matching slots exchange and reduce those partial blocks
 * through a ring connecting IPC domains. Each ring transfer uses one QP and at most
 * 64 KiB of payload.
 *
 * The caller must provide a contiguous team composed of equally sized
 * IPC domains. Concurrent workgroups must use distinct team-owned pWrk/pSync and
 * non-overlapping output ranges. Source blocks retain their full nreduce
 * stride; each workgroup processes only its assigned element range.
 * All threads in the workgroup must participate.
 */
template <typename T, ROCSHMEM_OP Op>
__device__ __noinline__ int GDAContext::hybrid_reduce_scatter_wg_nopxn(
    GDATeam *team_obj, T *dest, const T *source, int nreduce,
    int elem_offset, int elem_count, int PE_start, int stride, int PE_size,
    int team_rank) {

  // Keep access to private context methods in member scope, like the existing
  // broadcast/fcollect adapters. Only this RS entry instantiates the helpers.
  ActiveWFInfo rs_wf(ctx_id_, ThreadScope::wg);
  // Execution contract:
  // - join() and write_nbi_wg(): every lane in the invoking WG participates.
  // - wait/wait_nonzero/drain/hdp/put_nbi/read_nbi/publish_counter: WG leader only.
  // - flush_read_visibility/flush_legacy_put_visibility: WG leader only.
  // - complete_qp: distinct QP per lane; complete_ipc: WG leader only.
  // - fence(): orders the calling lane's stores; publish_wg calls it on all lanes.
  // - All transfer addresses are LOCAL symmetric addresses, relocated once by
  //   the transport. local_ptr instead returns an IPC-mapped GPU address.
  struct NativeOps {
    GDAContext &ctx;
    GDATeam *team;
    ActiveWFInfo &wf;
    __device__ __forceinline__ int local_slot() const { return ctx.ipcImpl_.shm_rank; }
    __device__ __forceinline__ int mapped_slot(int pe) const {
      int slot = -1;
      return ctx.ipcImpl_.isIpcAvailable(constmem.my_pe, pe, &slot) ? slot : -1;
    }
    __device__ __forceinline__ char *local_ptr(const void *address, int slot) const {
      return ctx.get_local_ptr(address, slot);
    }
    __device__ __forceinline__ int qp(int pe) const { return ctx.get_team_qp_index(team, pe); }
    __device__ __forceinline__ void fence() const { ctx.threadfence_system(); }
    // Used only by the MLX5 all-WG completion helper below.
    __device__ __forceinline__ void complete_qp(size_t index) const {
      ctx.qps[index].quiet_single();
    }
    __device__ __forceinline__ void complete_ipc() const {
      ctx.ipcImpl_.ipcQuiet();
    }
    // Team rendezvous plus completion of ALL QPs in this context, including
    // traffic from other teams sharing it; this is not a peer-only drain.
    __device__ __forceinline__ void join() const {
      __syncthreads();
      ctx.threadfence_system();
      __syncthreads();
      if (team->num_pes > ROCSHMEM_BARRIER_SYNC_SIZE) {
        // Out-of-capacity teams retain the existing fallback behavior.
        ctx.barrier_wg(reinterpret_cast<rocshmem_team_t>(team));
        return;
      }
      if (constmem.gda_provider == GDAProvider::MLX5) {
        reduce_scatter_nopxn::complete_context_wg(ctx.num_qps,
            get_flat_block_id(), get_flat_block_size(), *this);
      } else {
        if (is_thread_zero_in_block()) ctx.internal_quiet(wf);
        __syncthreads();
      }
      reduce_scatter_nopxn::rendezvous_wg(team,
          get_flat_block_id() / WF_SIZE,
          (get_flat_block_size() + WF_SIZE - 1) / WF_SIZE,
          is_first_active_lane(), *this);
    }
    // Preserve the barrier transport's peer-indexed QPs and completed source
    // lifetime, separate from the payload's team-selected QP.
    __device__ __forceinline__ void join_signal_wave(
        long *dst, const long *src, int pe) const {
      ctx.internal_putmem_nbi_wave(dst, src, sizeof(long), pe, pe, wf);
    }
    __device__ __forceinline__ void join_signal(
        long *dst, const long *src, int pe) const {
      ctx.internal_putmem(dst, src, sizeof(long), pe, pe, wf);
    }
    __device__ __forceinline__ void join_drain(int pe) const {
      ctx.qps[pe].quiet(wf);
    }
    __device__ __forceinline__ void wait(long *word, long epoch) const {
      ctx.wait_until(word, ROCSHMEM_CMP_EQ, epoch);
    }
    __device__ __forceinline__ void wait_nonzero(long *word) const {
      ctx.wait_until(word, ROCSHMEM_CMP_NE, 0L);
    }
    __device__ __forceinline__ void drain(int pe) const { ctx.qps[qp(pe)].quiet(wf); }
    // Leader only. Bypass the IPC copy path deliberately: a NIC read of the
    // receiving GPU is the ordering operation. The same team QP slot selects
    // the same NIC for the remote peer and self. Scratch stays valid through
    // the operation; no new QP, registration or persistent state is needed.
    __device__ __forceinline__ void flush_read_visibility(
        void *probe, const void *received, size_t bytes) const {
      auto &q = ctx.qps[qp(constmem.my_pe)];
      q.get_nbi(probe, received, bytes, wf);
      q.quiet(wf);
    }

    // Leader only, after all WG lanes submitted the legacy payload. Preserve
    // that path's original QP selection, then read back through the same QP
    // before publishing ready. The probe has independent registered storage.
    __device__ __forceinline__ void flush_legacy_put_visibility(
        void *probe, const void *received, size_t bytes, int qp_index) const {
      // get_qp_index advances a round-robin counter: reuse the submitted
      // payload's index, never select a new QP for the completion probe.
      auto &q = ctx.qps[qp_index];
      q.quiet(wf);
      q.get_nbi(probe, received, bytes, wf);
      q.quiet(wf);
    }

    // Flush the receiving GPU's HDP when available. Does not wait for RDMA;
    // callers must establish completion/readiness before hdp and acquire_wg.
    __device__ __forceinline__ void hdp(int pe) const {
      if (mapped_slot(pe) >= 0) return;
      uint32_t *reg = ctx.qps[qp(pe)].gpuHdpReg;
      if (reg) __hip_atomic_store(reg, uint32_t{1}, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __device__ __forceinline__ void put_nbi(void *dst, const void *src, size_t bytes, int pe) const {
      ctx.internal_putmem_nbi(dst, src, bytes, pe, qp(pe), wf);
    }
    __device__ __forceinline__ void read_nbi(void *dst, const void *src, size_t bytes, int pe) const {
      // This overload translates src itself; do not pass get_remote_ptr(src).
      ctx.qps[qp(pe)].get_nbi(dst, src, bytes, wf);
    }
    // Nonblocking payload submission: drain plus protocol ACK/credit govern
    // completion and buffer reuse. All WG lanes must call this adapter.
    __device__ __forceinline__ void write_nbi_wg(void *dst, const void *src, size_t bytes, int pe) const {
      ctx.internal_putmem_nbi_wg(dst, src, bytes, pe, qp(pe), wf);
    }
    // Each inbox has one publisher and starts at zero after admission.
    // Ring credit acknowledges consumption before the next epoch can replace it.
    __device__ __forceinline__ void publish_counter(long *word, [[maybe_unused]] long value, int pe) const {
      auto &q = ctx.qps[qp(pe)];
      auto [address, key] = q.get_raddr_info(word);
#if defined(GDA_SHCA)
      if (constmem.gda_provider == GDAProvider::SHCA) {
        // Host initialization guarantees inline8; capture value before return.
        // Use the same atomic wave reservation as payload and rendezvous
        // traffic. The generic single-post API has a distinct reservation
        // discipline; mixing them on a shared context can reuse an SQ slot.
        q.put_nbi(reinterpret_cast<void *>(address), key,
                  &value, 0, sizeof(value), wf);
        return;
      }
#endif
      q.atomic_add(reinterpret_cast<void *>(address), key, 1, wf);
    }
  } ops{*this, team_obj, rs_wf};
  // QP count is a context construction invariant. Check before the team's
  // modulo-based QP selection; zero cannot enter the private bootstrap.
  if (!constmem.pxn_enabled && num_qps_per_pe != 0 &&
      reduce_scatter_nopxn::try_wg<T, Op>(team_obj, dest, source, nreduce,
          elem_offset, elem_count, PE_start, stride, PE_size, team_rank, ops))
    return ROCSHMEM_SUCCESS;

  const int local_size = constmem.ipc_shm_size;
  const int local_slot = ipcImpl_.shm_rank;
  const int node_id = team_rank / local_size;
  const int num_nodes = PE_size / local_size;

  T *p_wrk = reinterpret_cast<T *>(team_obj->pWrk);
  long *p_sync = team_obj->reduce_pSync;
  ActiveWFInfo wf_info(ctx_id_, ThreadScope::wg);
  const int tid = get_flat_block_id();
  const int wg_size = get_flat_block_size();
  constexpr size_t scratch_bytes = reduce_scatter_nopxn::kScratchBytes;
  constexpr size_t probe_bytes = reduce_scatter_nopxn::kLegacyProbeBytes;
  static_assert(probe_bytes >= sizeof(long) && scratch_bytes > probe_bytes);
  static_assert(probe_bytes % sizeof(T) == 0);
  void *probe = reinterpret_cast<char *>(p_wrk) + scratch_bytes - probe_bytes;
  const int scratch_elems = static_cast<int>((scratch_bytes - probe_bytes) / sizeof(T));
  const int scratch_chunk_size = max(1, scratch_elems / num_nodes);
  const int chunk_size = collective_chunk_elems<T>(scratch_chunk_size,
                                                  kReduceScatterChunks);
  const int left_node = (node_id - 1 + num_nodes) % num_nodes;
  const int right_node = (node_id + 1) % num_nodes;
  const int right_pe = PE_start + (right_node * local_size + local_slot) * stride;
  const int left_pe = PE_start + (left_node * local_size + local_slot) * stride;

  // Iterate relative to the assigned range, keeping source PE-block strides
  // and destination offsets in the original collective's coordinates.
  for (int processed = 0; processed < elem_count;) {
    const int offset = elem_offset + processed;
    const int count = min(chunk_size, elem_count - processed);

    // Stage 1: slot s reduces, through IPC, one output block per node.  The
    // num_nodes partial blocks form this slot's input to the node-level ring.
    for (int target_node = 0; target_node < num_nodes; ++target_node) {
      const int target_rank = target_node * local_size + local_slot;
      T *partial = p_wrk + target_node * chunk_size;
      const size_t source_offset = static_cast<size_t>(target_rank) * nreduce + offset;
      internal_fused_ipc_reduce<T, Op>(partial, source + source_offset, 0, count,
                                      local_size, local_slot, tid, wg_size);
    }

    // Finish all IPC input readers before any rank writes dest. In-place
    // output aliases source block zero; a fast local slot can otherwise
    // overwrite input still needed by slot zero, especially in short tails.
    // Every rank joins, including non-aliasing ranks: aliasing is a local
    // buffer property and must not select a collective barrier conditionally.
    ops.join();

    // Stage 2: run the inter-node ring between matching local slots.
    for (int step = 0; step < num_nodes - 1; ++step) {
      const int send_idx = (node_id - step - 1 + num_nodes) % num_nodes;
      const int recv_idx = (node_id - step - 2 + num_nodes) % num_nodes;
      const size_t send_bytes = static_cast<size_t>(count) * sizeof(T);
      // Only the WG leader submits NIC work. get_qp_index increments a
      // non-atomic counter; other waves must not race on that counter.
      // internal_putmem_nbi_wg ignores qp_index on non-leader lanes.
      const int signal_qp = is_thread_zero_in_block()
                                ? get_qp_index(right_pe, wf_info) : 0;

      internal_putmem_nbi_wg(dest + offset,
                             p_wrk + send_idx * chunk_size, send_bytes,
                             right_pe, signal_qp, wf_info);
      __syncthreads();
      if (is_thread_zero_in_block()) {
        // Match the fast pipeline's PUT completion/visibility protocol.
        // The receiver cannot consume payload until this probe has completed.
        ops.flush_legacy_put_visibility(probe, dest + offset,
                                       min(send_bytes, sizeof(long)), signal_qp);
        // The payload and ready signal use the same QP.
        // Use registered team storage for the ready signal.
        p_sync[node_id] = 1;
        __threadfence_system();
        internal_putmem(p_sync + node_id, p_sync + node_id, sizeof(*p_sync), right_pe, signal_qp, wf_info);
        p_sync[node_id] = ROCSHMEM_SYNC_VALUE;
        wait_until(p_sync + left_node, ROCSHMEM_CMP_EQ, 1L);
        ops.hdp(left_pe);
      }
      reduce_scatter_nopxn::acquire_wg();

      // Use the RS-private uncached receive loads and completed system stores,
      // also when ordinary output memory served as the NIC receive buffer.
      T *partial = p_wrk + recv_idx * chunk_size;
      reduce_scatter_nopxn::merge_staged<T, Op>(partial, partial, dest + offset, count);
      reduce_scatter_nopxn::publish_wg(ops);

      // The last ring step produces this node's final block; publish it before the existing team barrier.
      if (step == num_nodes - 2) {
        for (int i = tid; i < count; i += wg_size) {
          dest[offset + i] = p_wrk[node_id * chunk_size + i];
        }
      }
      if (is_thread_zero_in_block()) {
        p_sync[left_node] = ROCSHMEM_SYNC_VALUE;
      }
      threadfence_system();
      __syncthreads();
      ops.join();
    }
    processed += count;
  }

  return ROCSHMEM_SUCCESS;
}

}  // namespace rocshmem

#endif  // USE_DAS
