// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#if defined(USE_DAS)

namespace rocshmem {
namespace reduce_scatter_nopxn {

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

}  // namespace reduce_scatter_nopxn
}  // namespace rocshmem

#endif  // USE_DAS
