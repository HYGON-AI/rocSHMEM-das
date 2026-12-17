/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include "ipc_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "rocshmem/rocshmem_config.h"  // NOLINT(build/include_subdir)
#include "backend_bc.hpp"
#include "context_incl.hpp"
#include "envvar.hpp"
#include "util.hpp"

namespace rocshmem {

namespace {

int getMnvlPesPerSupernode() {
  const int num_pes = envvar::ipc_mnvl_npes;
  if (num_pes != 4 && num_pes != 16 && num_pes != 32 && num_pes != 40) {
    fprintf(stderr,
            "ROCSHMEM_IPC_MNVL_NPES must be one of 4, 16, 32, or 40 (got %d)\n",
            num_pes);
    abort();
  }
  return num_pes;
}

std::vector<int> getMnvlRanks(int my_pe, int num_pes) {
  const int mnvl_npes = getMnvlPesPerSupernode();
  const int first_pe = (my_pe / mnvl_npes) * mnvl_npes;
  const int last_pe = std::min(first_pe + mnvl_npes, num_pes);
  std::vector<int> ranks(last_pe - first_pe);
  std::iota(ranks.begin(), ranks.end(), first_pe);
  return ranks;
}

}  // namespace

__host__ void IpcOnImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                     MPI_Comm thread_comm, size_t heap_size) {
  mnvl_enabled = envvar::ipc_mnvl == 1;
  if (mnvl_enabled) {
    int num_pes = 0;
    mpilib_ftable_.Comm_size(thread_comm, &num_pes);
    auto mnvl_ranks = getMnvlRanks(my_pe, num_pes);
    shm_size = mnvl_ranks.size();
    shm_rank = my_pe - mnvl_ranks.front();

    MPI_Comm mnvl_comm;
    mpilib_ftable_.Comm_split(thread_comm, mnvl_ranks.front(), my_pe, &mnvl_comm);

    MemHandle *vec_ipc_handle = new MemHandle[shm_size];

    char *base_heap = heap_bases[my_pe];
    assert(heap_size);
    CHECK_HIP(p2pExportInterNodeBuffer(base_heap, heap_size,
                                        &vec_ipc_handle[shm_rank].inner.hsa_mem_fabric_handle));
    vec_ipc_handle[shm_rank].size = heap_size;

    size_t ipc_handle_size = sizeof(MemHandle);
    mpilib_ftable_.Allgather(MPI_IN_PLACE, ipc_handle_size, MPI_CHAR,
                             vec_ipc_handle, ipc_handle_size, MPI_CHAR, mnvl_comm);
    mpilib_ftable_.Comm_free(&mnvl_comm);

    char **ipc_base;
    CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                        shm_size * sizeof(char **)));

    int hip_dev_id;
    CHECK_HIP(hipGetDevice(&hip_dev_id));

    for (int i = 0; i < shm_size; i++) {
      if (i != shm_rank) {
        void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
        CHECK_HIP(p2pImportInterNodeBuffer(&vec_ipc_handle[i].inner.hsa_mem_fabric_handle,
                                            hip_dev_id, ipc_base_uncast));
      } else {
        ipc_base[i] = base_heap;
      }
    }

    ipc_bases = ipc_base;
    delete[] vec_ipc_handle;

    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));
    for (int i = 0; i < shm_size; i++) {
      pes_with_ipc_avail[i] = mnvl_ranks[i];
    }
    return;
  }

  /*
   * Create an MPI communicator that deals only with local processes.
   */
  MPI_Comm shmcomm;
  mpilib_ftable_.Comm_split_type(thread_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                                 &shmcomm);

  /*
   * Figure out how many local process there are.
   */
  int Shm_size;
  mpilib_ftable_.Comm_size(shmcomm, &Shm_size);
  shm_size = Shm_size;

  /*
   * Figure out how this process' rank among local processes.
   */
  mpilib_ftable_.Comm_rank(shmcomm, &shm_rank);

  /*
   * Allocate a host-side c-array to hold the IPC handles.
   */
  void *ipc_mem_handle_uncast = malloc(shm_size * sizeof(hipIpcMemHandle_t));
  hipIpcMemHandle_t *vec_ipc_handle =
      reinterpret_cast<hipIpcMemHandle_t *>(ipc_mem_handle_uncast);

  /*
   * Call into the hip runtime to get an IPC handle for my symmetric
   * heap and store that IPC handle into the host-side c-array which was
   * just allocated.
   */
  char *base_heap = heap_bases[my_pe];
  CHECK_HIP(hipIpcGetMemHandle(&vec_ipc_handle[shm_rank], base_heap));

  /*
   * Do an all-to-all exchange with each local processing element to
   * share the symmetric heap IPC handles.
   */
  mpilib_ftable_.Allgather(MPI_IN_PLACE, sizeof(hipIpcMemHandle_t), MPI_CHAR,
                           vec_ipc_handle, sizeof(hipIpcMemHandle_t), MPI_CHAR, shmcomm);

  /*
   * Allocate device-side array to hold the IPC symmetric heap base
   * addresses.
   */
  char **ipc_base;
  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                      shm_size * sizeof(char **)));

  /*
   * For all local processing elements, initialize the device-side array
   * with the IPC symmetric heap base addresses.
   */
  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
      CHECK_HIP(hipIpcOpenMemHandle(ipc_base_uncast, vec_ipc_handle[i],
                                    hipIpcMemLazyEnablePeerAccess));
    } else {
      ipc_base[i] = base_heap;
    }
  }

  /*
   * Set member variables used by subsequent method calls.
   */
  ipc_bases = ipc_base;

  /*
   * Free the host-side memory used to exchange the symmetric heap base
   * addresses.
   */
  free(vec_ipc_handle);

  if (envvar::ro::disable_ipc || envvar::disable_ipc) {
    if (0 == my_pe) {
      printf("ROCSHMEM_RO_DISABLE_IPC and RO_DISABLE_IPC environment variables have been deprecated.\n"
             "  Please use ROCSHMEM_DISABLE_MIXED_IPC as a replacement.\n");
    }
  }
  auto disable_ipc = envvar::disable_mixed_ipc || envvar::ro::disable_ipc || envvar::disable_ipc;
  if (!disable_ipc) {
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));

    MPI_Group thread_grp;
    MPI_Group shm_grp;
    mpilib_ftable_.Comm_group(thread_comm, &thread_grp);
    mpilib_ftable_.Comm_group(shmcomm, &shm_grp);
    int *seqranks = new int[shm_size];
    for(int i = 0; i < shm_size; i++)
      seqranks[i] = i;
    mpilib_ftable_.Group_translate_ranks(shm_grp, shm_size, seqranks, thread_grp, pes_with_ipc_avail);
    delete [] seqranks;
    mpilib_ftable_.Group_free(&shm_grp);
    mpilib_ftable_.Group_free(&thread_grp);
  }
}

__host__ void IpcOnImpl::ipcHostInit(int my_pe, const HEAP_BASES_T &heap_bases,
                                     const HEAP_BASES_T &heap_bases_hdp,
                                     TcpBootstrap *bootstr, size_t heap_size,
                                     size_t heap_size_hdp) {
  mnvl_enabled = envvar::ipc_mnvl == 1;
  if (mnvl_enabled) {
    auto mnvl_ranks = getMnvlRanks(my_pe, bootstr->getNranks());
    shm_size = mnvl_ranks.size();
    shm_rank = my_pe - mnvl_ranks.front();

    MemHandle *vec_ipc_handle = new MemHandle[shm_size];
    MemHandle *vec_ipc_handle_hdp = new MemHandle[shm_size];

    char *base_heap = heap_bases[my_pe];
    char *base_heap_hdp = heap_bases_hdp[my_pe];
    assert(heap_size && heap_size_hdp);

    CHECK_HIP(p2pExportInterNodeBuffer(base_heap, heap_size,
                                        &vec_ipc_handle[shm_rank].inner.hsa_mem_fabric_handle));
    vec_ipc_handle[shm_rank].size = heap_size;
    CHECK_HIP(p2pExportInterNodeBuffer(base_heap_hdp, heap_size_hdp,
                                        &vec_ipc_handle_hdp[shm_rank].inner.hsa_mem_fabric_handle));
    vec_ipc_handle_hdp[shm_rank].size = heap_size_hdp;

    size_t ipc_handle_size = sizeof(MemHandle);
    bootstr->groupAllGather(vec_ipc_handle, ipc_handle_size, mnvl_ranks);
    bootstr->groupAllGather(vec_ipc_handle_hdp, ipc_handle_size, mnvl_ranks);

    char **ipc_base;
    CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                        shm_size * sizeof(char **)));
    char **ipc_base_hdp;
    CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base_hdp),
                        shm_size * sizeof(char **)));

    int hip_dev_id;
    CHECK_HIP(hipGetDevice(&hip_dev_id));

    for (int i = 0; i < shm_size; i++) {
      if (i != shm_rank) {
        void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
        CHECK_HIP(p2pImportInterNodeBuffer(&vec_ipc_handle[i].inner.hsa_mem_fabric_handle,
                                            hip_dev_id, ipc_base_uncast));
        void **ipc_base_uncast_hdp = reinterpret_cast<void **>(&ipc_base_hdp[i]);
        CHECK_HIP(p2pImportInterNodeBuffer(&vec_ipc_handle_hdp[i].inner.hsa_mem_fabric_handle,
                                            hip_dev_id, ipc_base_uncast_hdp));
      } else {
        ipc_base[i] = base_heap;
        ipc_base_hdp[i] = base_heap_hdp;
      }
    }

    ipc_bases = ipc_base;
    ipc_bases_hdp = ipc_base_hdp;
    delete[] vec_ipc_handle;
    delete[] vec_ipc_handle_hdp;

    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));
    for (int i = 0; i < shm_size; i++) {
      pes_with_ipc_avail[i] = mnvl_ranks[i];
    }
    return;
  }
  shm_size = bootstr->getNranksPerNode();
  auto shm_ranks = bootstr->getLocalRanks();
  shm_rank = std::find(shm_ranks.begin(), shm_ranks.end(), my_pe) - shm_ranks.begin();

  /*
   * Allocate a host-side c-array to hold the IPC handles.
   */
  void *ipc_mem_handle_uncast = malloc(shm_size * sizeof(hipIpcMemHandle_t));
  hipIpcMemHandle_t *vec_ipc_handle =
      reinterpret_cast<hipIpcMemHandle_t *>(ipc_mem_handle_uncast);
  void *ipc_mem_handle_uncast_hdp = malloc(shm_size * sizeof(hipIpcMemHandle_t));
  hipIpcMemHandle_t *vec_ipc_handle_hdp =
      reinterpret_cast<hipIpcMemHandle_t *>(ipc_mem_handle_uncast_hdp);

  /*
   * Call into the hip runtime to get an IPC handle for my symmetric
   * heap and store that IPC handle into the host-side c-array which was
   * just allocated.
   */
  char *base_heap = heap_bases[my_pe];
  char *base_heap_hdp = heap_bases_hdp[my_pe];
  CHECK_HIP(hipIpcGetMemHandle(&vec_ipc_handle[shm_rank], base_heap));
  CHECK_HIP(hipIpcGetMemHandle(&vec_ipc_handle_hdp[shm_rank], base_heap_hdp));

  /*
   * Do an all-to-all exchange with each local processing element to
   * share the symmetric heap IPC handles.
   */
  bootstr->groupAllGather(vec_ipc_handle, sizeof(hipIpcMemHandle_t), shm_ranks);
  bootstr->groupAllGather(vec_ipc_handle_hdp, sizeof(hipIpcMemHandle_t), shm_ranks);

  /*
   * Allocate device-side array to hold the IPC symmetric heap base
   * addresses.
   */
  char **ipc_base;
  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base),
                      shm_size * sizeof(char **)));
  char **ipc_base_hdp;
  CHECK_HIP(hipMalloc(reinterpret_cast<void **>(&ipc_base_hdp),
                      shm_size * sizeof(char **)));

  /*
   * For all local processing elements, initialize the device-side array
   * with the IPC symmetric heap base addresses.
   */
  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      void **ipc_base_uncast = reinterpret_cast<void **>(&ipc_base[i]);
      CHECK_HIP(hipIpcOpenMemHandle(ipc_base_uncast, vec_ipc_handle[i],
                                    hipIpcMemLazyEnablePeerAccess));
      void **ipc_base_uncast_hdp = reinterpret_cast<void **>(&ipc_base_hdp[i]);
      CHECK_HIP(hipIpcOpenMemHandle(ipc_base_uncast_hdp, vec_ipc_handle_hdp[i],
                                    hipIpcMemLazyEnablePeerAccess));
    } else {
      ipc_base[i] = base_heap;
      ipc_base_hdp[i] = base_heap_hdp;
    }
  }

  /*
   * Set member variables used by subsequent method calls.
   */
  ipc_bases = ipc_base;
  ipc_bases_hdp = ipc_base_hdp;

  /*
   * Free the host-side memory used to exchange the symmetric heap base
   * addresses.
   */
  free(vec_ipc_handle);
  free(vec_ipc_handle_hdp);

  if (envvar::ro::disable_ipc || envvar::disable_ipc) {
    if (0 == my_pe) {
      printf("ROCSHMEM_RO_DISABLE_IPC and RO_DISABLE_IPC environment variables have been deprecated.\n"
             "  Please use ROCSHMEM_DISABLE_MIXED_IPC as a replacement.\n");
    }
  }
  auto disable_ipc = envvar::disable_mixed_ipc || envvar::ro::disable_ipc || envvar::disable_ipc;
  if (!disable_ipc) {
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&pes_with_ipc_avail), shm_size * sizeof(int)));
    std::copy(shm_ranks.begin(), shm_ranks.end(), pes_with_ipc_avail);
  }
}

__host__ void IpcOnImpl::ipcHostStop() {
  for (int i = 0; i < shm_size; i++) {
    if (i != shm_rank) {
      if (mnvl_enabled) {
        CHECK_HIP(p2pFreeInterNodeBuffer(ipc_bases[i]));
        if (ipc_bases_hdp != nullptr)
          CHECK_HIP(p2pFreeInterNodeBuffer(ipc_bases_hdp[i]));
      } else {
        CHECK_HIP(hipIpcCloseMemHandle(ipc_bases[i]));
        if (ipc_bases_hdp != nullptr)
          CHECK_HIP(hipIpcCloseMemHandle(ipc_bases_hdp[i]));
      }
    }
  }
  CHECK_HIP(hipFree(ipc_bases));
  if (ipc_bases_hdp != nullptr)
    CHECK_HIP(hipFree(ipc_bases_hdp));

  if (nullptr != pes_with_ipc_avail) {
    CHECK_HIP(hipFree(pes_with_ipc_avail));
  }
}

__device__ void IpcOnImpl::ipcCopy(void *dst, void *src, size_t size) {
  memcpy_lane(dst, src, size);
}

__device__ void IpcOnImpl::ipcCopy_wave(void *dst, void *src, size_t size) {
  memcpy_wave(dst, src, size);
}

__device__ void IpcOnImpl::ipcCopy_wg(void *dst, void *src, size_t size) {
  memcpy_wg(dst, src, size);
}

}  // namespace rocshmem
