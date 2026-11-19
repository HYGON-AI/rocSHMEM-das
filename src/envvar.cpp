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

#include "envvar.hpp"

#include <algorithm>
#include <cstring>
#include <istream>
#include <list>
#include <mutex>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <unistd.h>

namespace rocshmem {
namespace envvar {

  inline namespace _base {
    const var<bool> uniqueid_with_mpi("UNIQUEID_WITH_MPI",
      "Defines whether rocSHMEM is expected to use MPI internally when using the uniqueId based initialization. 0: Do not use MPI; 1: Use MPI",
      false);
    const var<bool> disable_rccl("DISABLE_RCCL",
      "Disable RCCL host collectives at runtime. 0: Use RCCL when compiled and available; 1: Use the rocSHMEM collective implementation",
      false);
    const var<std::string> rccl_min_size_intra("RCCL_MIN_SIZE_INTRA",
      "Minimum intra-node host collective message size for RCCL (alltoallv excluded). Accepts a byte value for all collectives, "
      "or a comma-separated policy such as default:4M,allreduce:1M,alltoall:2M. Smaller messages use rocSHMEM",
      "default:64K,alltoall:4K,broadcast:16K,fcollect:16K,allreduce:2K,reduce_scatter:8K");
    const var<std::string> rccl_min_size_inter("RCCL_MIN_SIZE_INTER",
      "Minimum inter-node host collective message size for RCCL (alltoallv excluded). Accepts bytes or an interface:size policy",
      "default:1M,alltoall:32K,broadcast:4M,fcollect:64K,allreduce:8K,reduce_scatter:32K");
    const var<bool> rccl_delay_init("RCCL_DELAY_INIT",
      "Delay RCCL communicator initialization until the first eligible host collective. 0: Initialize with the team; 1: Initialize on demand",
      true);
    const var<types::debug_level> debug_level("DEBUG_LEVEL",
      "Debug output level (NONE, ERROR, WARN, ENV, VERSION, INFO, API, TRACE). "
      "Append modifiers: :noversion, :noenv, :noinfo, :nowarn, :notrace to suppress categories; "
      ":env[:all|:full] to enable/control env variable output; "
      ":color (default) or :nocolor for ANSI colors; "
      ":stats to print backend API call counters at finalize (requires -DPROFILE=ON; "
      "output uses LOG_INFO so INFO level must also be active; "
      "not implied by any verbosity level, must be specified explicitly, e.g. info:stats) "
      "(e.g. trace:noversion:nocolor, env:full, info:stats)",
      types::debug_level::ERROR);
  }  // close _base temporarily to define log_flags after debug_level

  // Build log_flags from the parsed debug_level and any :modifiers.
  // Must be defined after debug_level above.
  static types::debug_flags make_debug_flags() {
    using types::debug_level;
    using types::env_print_mode;
    auto lvl = envvar::debug_level.get_value();

    bool error    = (lvl >= debug_level::ERROR);
    bool ver      = (lvl >= debug_level::VERSION);
    bool env      = (lvl >= debug_level::ENV);
    auto env_mode = env_print_mode::MODIFIED;
    bool info     = (lvl >= debug_level::INFO);
    bool api      = (lvl >= debug_level::API);
    bool warn     = (lvl >= debug_level::WARN);
    bool trace    = (lvl >= debug_level::TRACE);
    bool color    = true;
    bool stats    = false;  // opt-in only; never implied by verbosity level

    // Apply :modifier overrides
    const char* envstr = std::getenv("ROCSHMEM_DEBUG_LEVEL");
    if (envstr) {
      std::string val(envstr);
      size_t pos = val.find(':');
      while (pos != std::string::npos) {
        size_t next = val.find(':', pos + 1);
        std::string mod = val.substr(pos + 1, next == std::string::npos ? next : next - pos - 1);
        std::transform(mod.begin(), mod.end(), mod.begin(), ::tolower);
        if      (mod == "noerror")    error = false;
        else if (mod == "noversion")  ver   = false;
        else if (mod == "noenv")      env   = false;
        else if (mod == "noinfo")     info  = false;
        else if (mod == "noapi")      api   = false;
        else if (mod == "nowarn")     warn  = false;
        else if (mod == "notrace")    trace = false;
        else if (mod == "env") {
          // :env as a modifier explicitly enables env output;
          // may be followed by :all, :full, :modified
          env = true;
          env_mode = env_print_mode::MODIFIED;
          if (next != std::string::npos) {
            size_t next2 = val.find(':', next + 1);
            std::string sub = val.substr(next + 1, next2 == std::string::npos ? next2 : next2 - next - 1);
            std::transform(sub.begin(), sub.end(), sub.begin(), ::tolower);
            if      (sub == "all")      { env_mode = env_print_mode::ALL;  next = next2; }
            else if (sub == "full")     { env_mode = env_print_mode::FULL; next = next2; }
            else if (sub == "modified") { next = next2; }
          }
        }
        // :all, :full, :modified as standalone modifiers for the env level
        else if (mod == "all")      env_mode = env_print_mode::ALL;
        else if (mod == "full")     env_mode = env_print_mode::FULL;
        else if (mod == "modified") env_mode = env_print_mode::MODIFIED;
        else if (mod == "color")    color = true;
        else if (mod == "nocolor")  color = false;
        else if (mod == "stats")    stats = true;
        pos = next;
      }
    }
    return {error, ver, env, env_mode, info, api, warn, trace, color, stats};
  }

  const types::debug_flags log_flags = make_debug_flags();

  inline namespace _base {  // reopen _base
    const var<size_t> heap_size("HEAP_SIZE",
      "Defines the size of the rocSHMEM symmetric heap in bytes (per PE). Size in bytes (per PE); Note: the heap is on GPU memory",
      1L << 30);
    const var<std::string> heap_allocator_type("HEAP_ALLOCATOR_TYPE",
      "Selects the allocator type for the symmetric heap. Accepted values: uncached, finegrained, coarsegrained, vmm_posix, vmm_fabric. "
      "Default is finegrained.");
    const var<std::string> backend("BACKEND",
      "When rocSHMEM is compiled for all backends, this environment variable selects which backend to execute. The default value is an empty string and rocSHMEM auto-selects the most appropriate backend. ipc: IPC Backend; ro: Reverse Offload Backend; gda: GPU Direct Async Backend");
    const var<size_t> max_num_contexts("MAX_NUM_CONTEXTS",
      "Defines the number of contexts an application can use.",
      32);
    const var<size_t> max_num_host_contexts("MAX_NUM_HOST_CONTEXTS",
      "Maximum number of host-side communication contexts",
      32);
    const var<size_t> max_num_teams("MAX_NUM_TEAMS",
      "Defines the number of teams an application can use.",
      40);
    const var<std::string> hca_list("HCA_LIST",
      "Comma separated list of NIC names that can be used by rocSHMEM. Unlike ROCSHMEM_USE_IB_HCA, when this variable is set, NIC auto-detection and mapping still executes, but NICs that are not in the list are discarded before auto-detection runs. Prefixing the list with ^ turns the list in an exclude list, NICs that are in the list are discarded before auto-detection runs. The default value is an empty string and rocSHMEM auto-detects the most appropriate NIC. Example value: bnxt_re1,bnxt_re11, ^mlx5_0,mlx5_3");
    const var<std::string> requested_nic("USE_IB_HCA",
      "Forces the NIC that this PE uses. When this value is set NIC auto-detection and mapping is disabled, the NIC specified in the variable will be selected. The default value is an empty string and rocSHMEM auto-detects the most appropriate NIC. Example value: bnxt_re0");
    const var<std::string> net_plane("NET_PLANE",
      "PXN NIC planes: comma-separated NIC names, | between planes. "
      "Example: shca_0,shca_3|shca_1,shca_2 defines two planes. "
      "Unset uses same-name routing; ignored when PXN is disabled",
      "");
    const var<std::string> pxn_route_policy("PXN_ROUTE_POLICY",
      "PXN data routing: auto prefers actual owners; proxy uses proxy round-robin", "auto");
    const var<bool> disable_pxn("DISABLE_PXN",
      "Disable constrained proxy routing for GDA collectives. 0: enable PXN; 1: disable PXN",
      true);
    const var<bool> disable_mixed_ipc("DISABLE_MIXED_IPC",
      "Defines whether to force using the network conduit even when IPC is available. 0: Use IPC when available; 1: Force network conduit",
      false);
    const var<bool> disable_ipc("DISABLE_IPC",
      "DEPRECATED: Synonym for ROCSHMEM_DISABLE_MIXED_IPC. Force using network conduit even when IPC is available",
      false);
    const var<size_t> max_wavefront_buffers("MAX_WF_BUFFERS",
      "Maximum number of wavefront buffer arrays in default context (determines size of status, return, and atomic return buffers)",
      1024);
    const var<bool> align_bw_with_rccl("ALIGN_BW_WITH_RCCL",
      "Enable bandwidth alignment with RCCL for performance comparison. 0: Disabled; 1: Enabled (default)",
      true);
    const var<int> max_num_wgs_on_stream("MAX_NUM_WGS_ON_STREAM",
      "Workgroup limit for on-stream collectives. Select one workgroup per chunk, "
      "up to this value and team/context limits, subject to "
      "the single-workgroup small-message/backend policy",
      32);
    const var<int> num_threads_on_stream("NUM_THREADS_ON_STREAM",
      "Thread limit for single-workgroup on-stream collectives and block size "
      "for multi-workgroup collectives. Must be positive, wavefront-aligned and within kernel/device limits",
      512);
    const var<size_t> max_symm_regions("MAX_SYMM_REGIONS",
      "Maximum number of symmetric user buffers an application can register "
      "with rocshmem_buffer_register_symmetric. The default value is 4",
      4);
    const var<int32_t> ib_gid_index("IB_GID_INDEX",
      "Forces the GID index used by the GDA backend when creating QPs, overriding GID auto-selection. "
      "When unset, rocSHMEM selects the GID index automatically. The value must be a valid index in the "
      "GID table of the port in use. Example value: 1",
      -1);
    const var<bool> disable_hdp_flush("DISABLE_HDP_FLUSH",
      "Defines whether the GDA backend acquires the HDP memory flush control register. "
      "0: Use HDP flush; 1: Do not use HDP flush",
      false);
    const var<std::string> allowed_ibv_devices("ALLOWED_IBV_DEVICES",
      "Comma separated list of NIC names kept during libibverbs device enumeration. This filter runs "
      "before ROCSHMEM_HCA_LIST and before NIC auto-detection, so devices that are not in the list are "
      "never opened nor considered. Prefixing the list with ^ turns the list into an exclude list. The "
      "default value is an empty string and every enumerated device is kept. "
      "Example value: mlx5_0,mlx5_1, ^mlx5_6,mlx5_7");
    const var<std::string> topo_file_force("TOPO_FILE_FORCE",
      "Path to a topology file that forces the GPU to NIC mapping, bypassing automatic topology detection. "
      "The default value is an empty string and rocSHMEM detects the mapping automatically. "
      "Example value: /etc/rocshmem/topo.config");
    const var<bool> disable_autotopo("DISABLE_AUTOTOPO",
      "Defines whether automatic GPU to NIC topology detection is disabled. When disabled, NICs are "
      "assigned by device index instead of by PCIe distance. 0: Auto-detection enabled; 1: Disabled",
      false);
    const var<bool> gdr_disable_xdp("GDR_DISABLE_XDP",
      "Defines whether the finegrained heap allocator may use the XDP memory path when the driver reports "
      "XDP support. 0: Use XDP when available; 1: Never use XDP",
      false);
  }  // inline namespace _base

  namespace bootstrap {
    const var<int64_t> timeout("TIMEOUT",
      "Bootstrap initialization timeout in seconds",
      5);
    const var<std::string> hostid("HOSTID",
      "Override host identifier for bootstrap. Empty string uses hostname.");
    const var<types::socket_family> socket_family("SOCKET_FAMILY",
      "Socket family for bootstrap (AF_UNSPEC, AF_INET, AF_INET6)",
      types::socket_family::UNSPEC);
    const var<std::string> socket_ifname("SOCKET_IFNAME",
      "Chooses the interface to bootstrap rocSHMEM with. Only valid when not using MPI. The default value is an empty string and rocSHMEM auto-detects the most appropriate interface. Example value: eno8303");
  }  // namespace bootstrap

  namespace ro {
    const var<bool> disable_ipc("DISABLE_IPC",
      "DEPRECATED: Synonym for ROCSHMEM_DISABLE_MIXED_IPC. Force using network conduit even when IPC is available",
      false);
    const var<useconds_t> progress_delay("PROGRESS_DELAY",
      "Progress engine delay in microseconds (reduces memory subsystem load for performance)",
      3);
    const var<bool> net_cpu_queue("NET_CPU_QUEUE",
      "Use CPU queue for network operations in Reverse Offload backend",
      false);
  }  // namespace ro

  namespace gda {
    const var<std::string> provider("PROVIDER",
      "When rocSHMEM is compiled with support for multiple NIC vendors, the environment variable selects the desired provider. The default value is an empty string and rocSHMEM auto-detects the most appropriate NIC. bnxt: Broadcom Thor 2; pensando: Pensando Pollara; ionic: Pensando Pollara (alias); mlx5: Mellanox ConnectX-7");
    const var<bool> alternate_qp_ports("ALTERNATE_QP_PORTS",
      "Enables or disables alternating QP mappings across rocSHMEM contexts. 0: Disabled; 1: Enabled. This helps saturate bandwidth on multiport bonded interfaces",
      true);
    const var<uint8_t> traffic_class("TRAFFIC_CLASS",
      "When using an NIC with an Ethernet link layer, this sets the traffic class for the QPs.",
      0);
    const var<bool> pcie_relaxed_ordering("PCIE_RELAXED_ORDERING",
      "Enables PCIe Relaxed Ordering when registering the symmetric heap with the RDMA NICs. 0: Disabled; 1: Enabled",
      false);
    const var<size_t> inline_threshold("RDMA_INLINE_THRESHOLD",
      "Sets the inline threshold for RDMA operations. Default value is 8 bytes.",
      8);
    const var<bool> enable_dmabuf("ENABLE_DMABUF",
      "Enable dmabuf support for memory registration. 0: Disabled; 1: Enabled",
      false);
    const var<bool> override_nic_firmware_check("OVERRIDE_NIC_FIRMWARE_CHECK",
      "This environment variable should be used with caution. It overrides the NIC firmware check if a user wants to use an unsupported NIC firmware. If the firmware check is disabled rocSHMEM is not guaranteed to work. 0: Disabled; 1: Enabled",
      false);
    const var<std::string> alltoallv_wg_algo("ALLTOALLV_WG_ALGO",
      "Selects between two algorithms to use for GDA based alltoallv. The GET algorithm uses an initial round of alltoallv communication to distribute displacements then a second round to get transfer data. This algorithm has a higher latency but has better performance for large messages. The COPY algorithm does an alltoallv communication pattern into a staging buffer then does a copy into the destination buffers. This reduces latency but requires more memory, this algorithm only works for small messages.");
    const var<uint32_t> sq_size("SQ_SIZE",
      "This environment variable sets the length of the SQ for GDA. Maximum number of Work Queue Entries (WQEs) posted on the Send Queue (SQ)",
      1024);
    const var<size_t> num_qps_default_ctx("NUM_QPS_DEFAULT_CTX",
      "Sets the number of Queue Pairs (QPs) to create all PEs for the default context.",
      1);
    const var<size_t> num_qps_per_pe_default_ctx("NUM_QPS_PER_PE_DEFAULT_CTX",
      "Sets the number of Queue Pairs (QPs) to create per PE for the default context.",
      1);
    const var<size_t> num_qps_per_pe_usr_ctx("NUM_QPS_PER_PE_USR_CTX",
      "Sets the number of Queue Pairs (QPs) to create per PE for each user context.",
      1);
    const var<bool> merge_nics("MERGE_NICS",
      "Enable automatic topology-based NIC fusion (multi-NIC). 0: Disabled; 1: Enabled",
      false);
    const var<std::string> net_merge_level("NET_MERGE_LEVEL",
      "Maximum PCIe path type for auto-merge NIC selection (PIX/PXB/PHB/SYS)",
      "PIX");
    const var<std::string> net_force_merge("NET_FORCE_MERGE",
      "Force-merge specific NICs by name. Comma-separated list, semicolon-separated rank groups");
    const var<std::string> nic_policy("NIC_POLICY",
      "NIC-to-QP binding mode. ROUND_ROBIN: QPs within a context spread across NICs; "
      "PER_CONTEXT: all QPs in a context use one NIC, multi-NIC via multiple contexts",
      "ROUND_ROBIN");
    const var<size_t> num_user_buffers("MAX_NUM_USER_BUFFERS",
      "Maximum number of user buffers an application can register with "
      "rocshmem_buffer_register. The default value is 4", 4);
  }  // namespace gda

  namespace sdma {
    const var<bool> enabled("ENABLED", "Enable SDMA transport at runtime", true);
    const var<size_t> threshold("THRESHOLD", "SDMA transfer size threshold in bytes", 256);
    const var<int32_t> num_channels("NUM_CHANNELS", "Number of SDMA channels per destination [1, 8]", 1);
    const var<bool> spread_channels("SPREAD_CHANNELS",
        "Apply wf_id round-robin channel offset for all contexts (default: only for default ctx)",
        false);
  }  // namespace sdma

  namespace _detail {
    std::tuple<var_map_t&, std::mutex&> get_var_map() {
      // construct on first use idiom
      // allocate variable_map on heap to prevent static initialization order fiasco
      static auto variable_map = new var_map_t();
      static std::mutex map_mutex;
      // use std::tie to return a tuple of references
      return std::tie(*variable_map, map_mutex);
    }
  }  // namespace _detail

  namespace types {
    inline namespace _sf {
      std::istream& operator>>(std::istream& is, socket_family& family) {
        std::string family_str;
        is >> family_str;
        if (family_str == "AF_INET" ||
            family_str == "INET") {
          family = socket_family::INET;
        } else if (family_str == "AF_INET6" ||
                   family_str == "INET6") {
          family = socket_family::INET6;
        } else if (family_str == "AF_UNSPEC" ||
                   family_str == "UNSPEC") {
          family = socket_family::UNSPEC;
        } else {
          // all other inputs are invalid
          is.setstate(std::ios_base::failbit);
          family = socket_family::UNSPEC;
        }
        return is;
      }

      std::ostream& operator<<(std::ostream& os, const socket_family& family) {
        switch (family) {
        case socket_family::UNSPEC:
          return os << "AF_UNSPEC";
        case socket_family::INET:
          return os << "AF_INET";
        case socket_family::INET6:
          return os << "AF_INET6";
        }
      }
    }  // inline namespace _sf

    inline namespace _debug {
      std::istream& operator>>(std::istream& is, debug_level& level) {
        std::string level_str;
        is >> level_str;
        // Strip colon-separated modifiers (parsed separately by init_debug_flags)
        auto colon = level_str.find(':');
        if (colon != std::string::npos)
          level_str = level_str.substr(0, colon);
        std::transform(level_str.begin(), level_str.end(), level_str.begin(), ::toupper);
        if (level_str == "NONE") {
          level = debug_level::NONE;
        } else if (level_str == "ERROR") {
          level = debug_level::ERROR;
        } else if (level_str == "VERSION") {
          level = debug_level::VERSION;
        } else if (level_str == "WARN") {
          level = debug_level::WARN;
        } else if (level_str == "ENV") {
          level = debug_level::ENV;
        } else if (level_str == "INFO") {
          level = debug_level::INFO;
        } else if (level_str == "API") {
          level = debug_level::API;
        } else if (level_str == "TRACE") {
          level = debug_level::TRACE;
        } else {
          // all other inputs are invalid
          is.setstate(std::ios_base::failbit);
          level = debug_level::NONE;
        }
        return is;
      }

      std::ostream& operator<<(std::ostream& os, const debug_level& level) {
        switch (level) {
        case debug_level::NONE:
          os << "NONE"; break;
        case debug_level::ERROR:
          os << "ERROR"; break;
        case debug_level::VERSION:
          os << "VERSION"; break;
        case debug_level::WARN:
          os << "WARN"; break;
        case debug_level::ENV:
          os << "ENV"; break;
        case debug_level::INFO:
          os << "INFO"; break;
        case debug_level::API:
          os << "API"; break;
        case debug_level::TRACE:
          os << "TRACE"; break;
        }
        // Append any :modifier suffixes from the env var
        const char* env = std::getenv("ROCSHMEM_DEBUG_LEVEL");
        if (env) {
          const char* colon = std::strchr(env, ':');
          if (colon) os << colon;
        }
        return os;
      }
    }  // inline namespace _debug
  }  // namespace types

  void print_envvars(print_mode mode, std::ostream& os) {
    auto [var_map, map_mutex] = _detail::get_var_map();
    std::lock_guard map_lock(map_mutex);

    // Category names for display
    const std::unordered_map<category::tag, std::string> category_names = {
      {category::tag::ROCSHMEM, "ROCSHMEM"},
      {category::tag::BOOTSTRAP, "BOOTSTRAP"},
      {category::tag::REVERSE_OFFLOAD, "REVERSE_OFFLOAD"},
      {category::tag::GDA, "GDA (GPU Direct Async)"}
    };

    const std::unordered_map<category::tag, std::string> category_descriptions = {
      {category::tag::ROCSHMEM, "Core rocSHMEM configuration variables"},
      {category::tag::BOOTSTRAP, "Bootstrap initialization variables"},
      {category::tag::REVERSE_OFFLOAD, "Reverse Offload backend variables"},
      {category::tag::GDA, "GPU Direct Async backend variables"}
    };

    os << "################################################################################\n";
    os << "#                   rocSHMEM Environment Variables                             #\n";
    os << "################################################################################\n";

    // Iterate through each category
    for (const auto& cat : {category::tag::ROCSHMEM,
                            category::tag::BOOTSTRAP,
                            category::tag::REVERSE_OFFLOAD,
                            category::tag::GDA}) {

      // Skip if category not in map
      if (var_map.find(cat) == var_map.end()) {
        continue;
      }

      const auto& var_list = var_map.at(cat);

      // Print category header only for FULL_DOCUMENTATION mode
      if (mode == print_mode::FULL_DOCUMENTATION) {
        os << "#" << std::string(78, '-') << "#\n";
        os << "# " << category_names.at(cat) << ": "
           << category_descriptions.at(cat) << "\n";
        os << "#" << std::string(78, '-') << "#\n";
      }

      // Iterate through each variable in the category
      for (const auto& var_ref : var_list) {
        // Visit the variant to extract information from the var
        std::visit([&os, mode](const auto& v) {
          // For MODIFIED mode, skip variables using default values
          if (mode == print_mode::MODIFIED && v.get().is_default()) {
            return;
          }

          // Helper lambda to format value
          auto format_value = [](const auto& value) -> std::string {
            using ValueType = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<ValueType, bool>) {
              return value ? "true" : "false";
            } else {
              std::ostringstream oss;
              oss << value;
              return oss.str();
            }
          };

          if (mode == print_mode::MODIFIED || mode == print_mode::ALL_VALUES) {
            // Simple format: NAME=value
            os << "# " << v.get().get_name() << "=" << format_value(v.get().get_value()) << "\n";
          } else {
            // FULL_DOCUMENTATION mode
            os << "# " << v.get().get_name() << "\n";

            // Print documentation if available
            if (!v.get().get_doc().empty()) {
              os << "#   Description:   " << v.get().get_doc() << "\n";
            }

            // Print default value
            os << "#   Default:       " << format_value(v.get().get_default()) << "\n";

            // Print current value and whether it was set
            os << "#   Current:       " << format_value(v.get().get_value());

            if (v.get().is_default()) {
              os << " (using default)";
            } else {
              os << " (set from environment)";
            }
            os << "\n";
          }
        }, var_ref);
      }
    }

    if (mode != print_mode::MODIFIED) {
      os << "#\n";
      os << "#------------------------------------------------------------------------------#\n";
      os << "# For more information, see the rocSHMEM environment variable reference.\n";
      os << "#------------------------------------------------------------------------------#\n";
    }
    os << "################################################################################\n";
  }

}  // namespace envvar
}  // namespace rocshmem
