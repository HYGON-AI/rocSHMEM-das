// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

/*
 * 与 mlx5/shca 由驱动在 host 内存里分配 WQ/CQ 不同，xscale 适配：
 *   1. CQ / WQ buffer 由我们在 GPU 显存中分配，通过 xscdv_devx_create_cq/qp 的 umem 注册给网卡；
 *   2. 所有 QP 共享一组 UAR doorbell（sq_db / rq_db / cq_db），由 xscdv_devx_alloc_uar 获得，
 *      再 lock 到 GPU 可见地址空间；doorbell 字里携带 qp_id / cq_id 区分目标队列；
 *   3. QP 状态迁移走 xscdv_devx_modify_qp。
 */

#include "gda/backend_gda.hpp"
#include "util.hpp"

#include <unistd.h>  // getpagesize()

#include <cerrno>
#include <cstring>
#include <vector>

namespace rocshmem {

void* GDABackend::xsc_dv_dlopen() {
  void* dv_handle{nullptr};
  dv_handle = dlopen("libxscale.so", RTLD_NOW);
  if (!dv_handle) {
    dv_handle = dlopen("libxscale-rdmav34.so", RTLD_NOW);
  }
  if (!dv_handle) {
    DPRINTF("Could not open libxscale.so. Returning\n");
  }
  return dv_handle;
}

int GDABackend::xsc_dv_dl_init() {
  xscdv_handle_ = xsc_dv_dlopen();
  if (!xscdv_handle_)
    return ROCSHMEM_ERROR;

  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_create_cq);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_destroy_cq);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_create_qp);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_destroy_qp);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_modify_qp);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_alloc_uar);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_free_uar);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, devx_get_device_id);
  DLSYM_HELPER(xscdv, xscdv_, xscdv_handle_, init_obj);
  return ROCSHMEM_SUCCESS;
}

/*
 * 分配 GPU 显存作为 CQ/WQ buffer。
 * 使用 uncached 显存（与 bnxt 一致），保证 GPU 写 WQE / 读 CQE 不经过 L2 缓存，
 * 网卡 DMA 写入的 CQE 对 GPU 立即可见。
 */
static void* xsc_alloc_queue_buf(size_t size) {
  void* buf{nullptr};
  size_t aligned = (size + XSC_GDA_BUF_ALIGN - 1) & ~(XSC_GDA_BUF_ALIGN - 1);
  CHECK_HIP(hipExtMallocWithFlags(&buf, aligned, hipDeviceMallocUncached));
  CHECK_HIP(hipMemset(buf, 0, aligned));
  return buf;
}

static void xsc_fill_umem_in(struct xscdv_devx_umem_in *umem_in, void *addr, size_t size) {
  const size_t host_page_size = getpagesize();
  memset(umem_in, 0, sizeof(*umem_in));
  umem_in->addr        = addr;
  umem_in->size        = size;
  umem_in->access      = IBV_ACCESS_LOCAL_WRITE;
  umem_in->pgsz_bitmap = UINT64_MAX & ~(host_page_size - 1);
  /*
   * TODO(xsc): 厂商在 CUDA 上优先使用 dmabuf (cuMemGetHandleForAddressRange)。
   * DTK 上 GPU 显存走 peer-memory 注册（与 heap ibv_reg_mr 相同路径），
   * 先不使用 dmabuf；如果 xscale 驱动必须 dmabuf，再在这里接入 hsa_amd_portable_export_dmabuf。
   */
  umem_in->comp_mask   = 0;
  umem_in->dmabuf_fd   = -1;
}

/*
 * 所有 QP 共享一组 doorbell：sq_db / rq_db / cq_db 都是 4B MMIO 寄存器（host 虚拟地址）。
 * 把整页 lock 到 GPU 可见地址空间，再加页内偏移得到 GPU 侧指针。
 */
static uintptr_t xsc_db_page(void *host_db) {
  return reinterpret_cast<uintptr_t>(host_db) & ~(static_cast<uintptr_t>(getpagesize()) - 1);
}

static void* xsc_lock_db_page(uintptr_t page, int hip_dev_id) {
  void *gpu_page{nullptr};
  rocm_memory_lock_to_fine_grain(reinterpret_cast<void*>(page), getpagesize(), &gpu_page, hip_dev_id);
  return gpu_page;
}

static uint32_t* xsc_db_gpu_ptr(void *gpu_page, uintptr_t page, void *host_db) {
  return reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(gpu_page) +
                                     (reinterpret_cast<uintptr_t>(host_db) - page));
}

void GDABackend::xsc_map_doorbells() {
  xsc_uar = xscdv.devx_alloc_uar(context, 0);
  CHECK_NNULL(xsc_uar, "xscdv_devx_alloc_uar");

  int hip_dev_id{-1};
  CHECK_HIP(hipGetDevice(&hip_dev_id));

  /* sq_db 和 cq_db 可能在同一个 UAR 页内，同一页只 lock 一次 */
  uintptr_t sq_page = xsc_db_page(xsc_uar->sq_db);
  uintptr_t cq_page = xsc_db_page(xsc_uar->cq_db);
  void *sq_gpu_page = xsc_lock_db_page(sq_page, hip_dev_id);
  void *cq_gpu_page = (cq_page == sq_page) ? sq_gpu_page : xsc_lock_db_page(cq_page, hip_dev_id);

  xsc_sq_db_gpu = xsc_db_gpu_ptr(sq_gpu_page, sq_page, xsc_uar->sq_db);
  xsc_cq_db_gpu = xsc_db_gpu_ptr(cq_gpu_page, cq_page, xsc_uar->cq_db);

  DPRINTF("xsc uar: sq_db=%p(gpu %p) cq_db=%p(gpu %p) rq_db=%p\n",
          (void*)xsc_uar->sq_db, (void*)xsc_sq_db_gpu,
          (void*)xsc_uar->cq_db, (void*)xsc_cq_db_gpu, (void*)xsc_uar->rq_db);
}

/*
 * 创建一个 CQ：buffer 在 GPU 显存，所有 CQE 的 owner bit 初始化为 1。
 * 设备端判断规则：owner == ((cons_idx >> log2(ncqe)) & 1) 表示该 CQE 已由硬件写入。
 */
static void xsc_create_one_cq(xscdv_funcs_t &xscdv, struct ibv_context *context,
                              struct xsc_host_cq *hcq, int ncqes) {
  struct ibv_cq_init_attr_ex cq_attr;
  struct xscdv_devx_umem_in umem_in;

  hcq->ncqe = static_cast<uint32_t>(ncqes);
  hcq->size = static_cast<size_t>(ncqes) * XSC_GDA_CQE_BUF_STRIDE;
  hcq->buf  = xsc_alloc_queue_buf(hcq->size);

  /*
   * owner 初始为 1（等价于厂商 xscdv_set_cqe_owner(cqe, 1)），第一轮(cons >> log2 == 0)
   * 硬件写入的 CQE owner 为 0。这里直接置 owner dword 的 bit31，避免对 libxscale 的链接依赖。
   */
  std::vector<uint8_t> host_buf(hcq->size, 0);
  for (int i = 0; i < ncqes; i++) {
    uint8_t *cqe = host_buf.data() + static_cast<size_t>(i) * XSC_GDA_CQE_SIZE;
    uint32_t owner_dw = 1u << 31;
    memcpy(cqe + XSC_GDA_CQE_OWNER_DW_OFFSET, &owner_dw, sizeof(owner_dw));
  }
  CHECK_HIP(hipMemcpy(hcq->buf, host_buf.data(), hcq->size, hipMemcpyHostToDevice));

  memset(&cq_attr, 0, sizeof(cq_attr));
  cq_attr.cqe       = ncqes;
  cq_attr.wc_flags  = IBV_WC_STANDARD_FLAGS;
  cq_attr.comp_mask = IBV_CQ_INIT_ATTR_MASK_FLAGS;

  xsc_fill_umem_in(&umem_in, hcq->buf, hcq->size);

  hcq->cq = xscdv.devx_create_cq(context, &cq_attr, &umem_in);
  if (hcq->cq == nullptr) {
    return;  // 调用方打印资源 dump 后再报错
  }

  struct xscdv_obj obj;
  struct xscdv_cq cq_out;
  memset(&obj, 0, sizeof(obj));
  obj.cq.in  = hcq->cq;
  obj.cq.out = &cq_out;
  int err = xscdv.init_obj(&obj, XSCDV_OBJ_CQ);
  CHECK_ZERO(err, "xscdv_init_obj(CQ)");
  hcq->cqn = cq_out.cqn;
}

void GDABackend::xsc_create_cqs(int cqe) {
  /* CQ 深度必须是 2 的幂（owner bit 翻转依赖 log2），且不小于 SQ 深度 */
  int ncqes = 1;
  while (ncqes < cqe) ncqes <<= 1;

  for (int i = 0; i < qps.size(); i++) {
    xsc_create_one_cq(xscdv, context, &xsc_scqs[i], ncqes);
    if (xsc_scqs[i].cq == nullptr) {
      xsc_dump_create_fail("xscdv_devx_create_cq (SCQ)", i, ncqes);
    }
    CHECK_NNULL(xsc_scqs[i].cq, "xscdv_devx_create_cq (SCQ)");
    /*
     * RQ 不会被使用（没有 send / write-with-imm 发往本端），但 xscdv_devx_create_qp
     * 需要一个 recv_cq。给一个占满一个 host page 的小 CQ（64 x 64B）。
     * TODO(xsc): 确认驱动对 recv CQ 深度/大小的最小要求；厂商实现与 send CQ 同深度。
     */
    xsc_create_one_cq(xscdv, context, &xsc_rcqs[i], getpagesize() / XSC_GDA_CQE_BUF_STRIDE);
    if (xsc_rcqs[i].cq == nullptr) {
      xsc_dump_create_fail("xscdv_devx_create_cq (RCQ)", i, getpagesize() / XSC_GDA_CQE_BUF_STRIDE);
    }
    CHECK_NNULL(xsc_rcqs[i].cq, "xscdv_devx_create_cq (RCQ)");
    cqs[i] = xsc_scqs[i].cq;
  }
}

/*
 * create_cq / create_qp 失败时打印资源需求和设备上限。
 * EIO 一般是固件资源（QP/CQ/MPT/MTT）分配失败，常见于残留进程未释放或单进程需求过大。
 */
void GDABackend::xsc_dump_create_fail(const char *what, int idx, int depth) {
  int saved_errno = errno;
  const size_t total = qps.size();
  /* 每个 QP：WQ + SCQ + RCQ 三块 umem，均按 XSC_GDA_BUF_ALIGN 对齐 */
  auto aligned = [](size_t s) { return (s + XSC_GDA_BUF_ALIGN - 1) & ~(XSC_GDA_BUF_ALIGN - 1); };
  const size_t wq_bytes  = aligned(static_cast<size_t>(XSC_GDA_MAX_QP_DEPTH) *
                                   (XSC_GDA_RQ_WQE_SIZE + XSC_GDA_SQ_WQE_SIZE));
  const size_t scq_bytes = aligned(static_cast<size_t>(XSC_GDA_MAX_QP_DEPTH) * XSC_GDA_CQE_BUF_STRIDE);
  const size_t rcq_bytes = aligned(static_cast<size_t>(getpagesize()));
  const size_t per_qp    = wq_bytes + scq_bytes + rcq_bytes;
  const size_t pages     = per_qp / getpagesize();

  fprintf(stderr,
          "[XSC create dump] %s failed: errno=%d(%s) dev=%s pe=%d/%d at index %d of %zu (depth=%d)\n"
          "  QPs requested=%zu (%zu per PE x %d PEs), CQs requested=%zu\n"
          "  approx GPU umem=%.1f MB, umem regs=%zu, host pages(MTT)~%zu\n"
          "  device limits: max_qp=%d max_cq=%d max_mr=%d max_qp_wr=%d max_cqe=%d\n"
          "  hint: check `rdma res show` for leaked QP/MR, `dmesg | grep -i xsc`, "
          "or lower QPs (num_sms / ROCSHMEM_MAX_NUM_CONTEXTS)\n",
          what, saved_errno, strerror(saved_errno), ibv.get_device_name(context->device),
          my_pe, num_pes, idx, total,
          depth, total, total_num_qps_per_pe, num_pes, total * 2,
          per_qp * total / 1048576.0, total * 3, pages * total,
          device_attr.max_qp, device_attr.max_cq, device_attr.max_mr,
          device_attr.max_qp_wr, device_attr.max_cqe);
  errno = saved_errno;
}

void GDABackend::xsc_create_qps(int sq_length) {
  struct ibv_qp_init_attr_ex attr;
  struct xscdv_devx_umem_in umem_in;

  /* QP depth 必须是 2 的幂且不超过 1024 */
  uint32_t depth = 1;
  while (depth < static_cast<uint32_t>(sq_length)) depth <<= 1;
  if (depth > XSC_GDA_MAX_QP_DEPTH) depth = XSC_GDA_MAX_QP_DEPTH;

  /* inline 数据只能放一个 DS（16B），超过的走 SGE */
  if (envvar::gda::inline_threshold > inline_threshold) {
    inline_threshold = envvar::gda::inline_threshold;
  }
  inline_threshold = min(inline_threshold, XSC_GDA_MAX_INLINE_SIZE);

  for (int i = 0; i < qps.size(); i++) {
    struct xsc_host_qp *hqp = &xsc_qps[i];
    hqp->depth     = depth;
    hqp->sq_offset = static_cast<size_t>(depth) * XSC_GDA_RQ_WQE_SIZE;   // [RQ][SQ]
    hqp->size      = hqp->sq_offset + static_cast<size_t>(depth) * XSC_GDA_SQ_WQE_SIZE;
    hqp->buf       = xsc_alloc_queue_buf(hqp->size);

    memset(&attr, 0, sizeof(attr));
    attr.comp_mask           = IBV_QP_INIT_ATTR_PD;
    attr.pd                  = pd_orig;
    attr.send_cq             = xsc_scqs[i].cq;
    attr.recv_cq             = xsc_rcqs[i].cq;
    attr.cap.max_send_wr     = depth;
    attr.cap.max_recv_wr     = depth;
    attr.cap.max_send_sge    = 1;
    attr.cap.max_recv_sge    = 1;
    attr.cap.max_inline_data = inline_threshold;
    attr.sq_sig_all          = 0;
    attr.qp_type             = IBV_QPT_RC;

    xsc_fill_umem_in(&umem_in, hqp->buf, hqp->size);

    qps[i] = xscdv.devx_create_qp(context, &attr, &umem_in);
    if (qps[i] == nullptr) {
      xsc_dump_create_fail("xscdv_devx_create_qp", i, depth);
    }
    CHECK_NNULL(qps[i], "xscdv_devx_create_qp");

    hqp->device_id = xscdv.devx_get_device_id(qps[i]);
    DPRINTF("xsc qp[%d]: qpn=%u scqn=%u depth=%u buf=%p size=0x%lx device_id=0x%x\n",
            i, qps[i]->qp_num, xsc_scqs[i].cqn, depth, hqp->buf, hqp->size, hqp->device_id);
  }
}

void GDABackend::xsc_initialize_gpu_qp(QueuePair* gpu_qp, int conn_num) {
  struct xsc_host_qp *hqp = &xsc_qps[conn_num];
  struct xsc_host_cq *hcq = &xsc_scqs[conn_num];

  /* CQ */
  gpu_qp->xsc_cq_buf = reinterpret_cast<uint8_t*>(hcq->buf);
  gpu_qp->cq_cnt     = hcq->ncqe;
  gpu_qp->cq_log_cnt = log2(hcq->ncqe);
  gpu_qp->xsc_cqn    = hcq->cqn;
  gpu_qp->xsc_cq_db  = xsc_cq_db_gpu;

  /* SQ */
  gpu_qp->sq_buf     = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(hqp->buf) + hqp->sq_offset);
  gpu_qp->sq_wqe_cnt = hqp->depth;
  gpu_qp->xsc_sq_db  = xsc_sq_db_gpu;

  /* Keys：xscdv WQE 中的 mkey 是 host 字节序（与 mlx5 的 big-endian 不同） */
  gpu_qp->rkey     = heap_rkey[conn_num % num_pes];
  gpu_qp->lkey     = heap_mr->lkey;
  gpu_qp->rkey_hdp = heap_rkey_hdp[conn_num % num_pes];
  gpu_qp->lkey_hdp = heap_mr_hdp->lkey;

  gpu_qp->qp_num = qps[conn_num]->qp_num;
  gpu_qp->inline_threshold = inline_threshold;
}

void GDABackend::xsc_cleanup_queues() {
  int err;
  for (int i = 0; i < qps.size(); i++) {
    if (qps[i]) {
      err = xscdv.devx_destroy_qp(qps[i]);
      CHECK_ZERO(err, "xscdv_devx_destroy_qp");
      qps[i] = nullptr;
    }
    if (xsc_scqs[i].cq) {
      err = xscdv.devx_destroy_cq(xsc_scqs[i].cq);
      CHECK_ZERO(err, "xscdv_devx_destroy_cq (SCQ)");
      xsc_scqs[i].cq = nullptr;
    }
    if (xsc_rcqs[i].cq) {
      err = xscdv.devx_destroy_cq(xsc_rcqs[i].cq);
      CHECK_ZERO(err, "xscdv_devx_destroy_cq (RCQ)");
      xsc_rcqs[i].cq = nullptr;
    }
    if (xsc_qps[i].buf)  CHECK_HIP(hipFree(xsc_qps[i].buf));
    if (xsc_scqs[i].buf) CHECK_HIP(hipFree(xsc_scqs[i].buf));
    if (xsc_rcqs[i].buf) CHECK_HIP(hipFree(xsc_rcqs[i].buf));
    xsc_qps[i].buf = xsc_scqs[i].buf = xsc_rcqs[i].buf = nullptr;
  }

  if (xsc_uar) {
    /* TODO(xsc): hsa_amd_memory_unlock 对应的 doorbell 页；进程退出时由驱动回收 */
    xscdv.devx_free_uar(xsc_uar);
    xsc_uar = nullptr;
  }
}

}  // namespace rocshmem
