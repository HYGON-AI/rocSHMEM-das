// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Host-side verification of the actual device routing header.
#include <algorithm>
#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>

#include "constants.hpp"

#include <stdexcept>

#ifndef USE_DAS
#define USE_DAS
#endif
#define ROCSHMEM_BARRIER_SYNC_SIZE 64
// hipcc predefines these annotations; replace them for the Host-side model.
#undef __shared__
#undef __device__
#define __shared__ static
#define __syncthreads() ((void)0)
#define LOGD_ERROR_ABORT(message) throw std::runtime_error(message)
inline bool is_thread_zero_in_block() { return true; }
#define __device__
#undef __forceinline__
#undef __noinline__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
using std::min;
using std::max;

namespace pxn_route_test_model { using namespace ::rocshmem; }

// Isolate model types and instantiated routing functions from the linked library.
#define rocshmem pxn_route_test_model
namespace rocshmem {
struct TeamInfo { int pe_start; int stride; int size; };
struct GDATeam {
  TeamInfo *tinfo_wrt_world;
  int in_team_proxy_ipc_domain_count = 0;
  int in_team_proxy_ipc_domain_first_pes[ROCSHMEM_PROXY_MAX_IPC_DOMAINS]{};
  int in_team_proxy_pes[ROCSHMEM_PROXY_MAX_IPC_DOMAINS]{};
  int num_pes = 16;
  int pool_index_ = 0;
  uint64_t proxy_data_route_sequence = 0;
};
struct {
  bool proxy_route_round_robin = false;
  int num_pes = 16;
  int my_pe = 0;
  int ipc_shm_size = 8;
  int ipc_first_pe = 0;
  int ipc_stride = 1;
  bool pxn_enabled = true;
  bool proxy_network_planes_enabled = false;
  int proxy_nic_plane_ids[ROCSHMEM_PROXY_MAX_NIC_NAMES]{};
  bool world_proxy_sync_available = true;
  bool world_proxy_aligned_data_available = true;
  bool world_proxy_nic_layout_available = true;
  int world_proxy_ipc_domain_count = 2;
  int world_proxy_sync_pes[ROCSHMEM_PROXY_MAX_IPC_DOMAINS] = {0, 8};
  int world_proxy_ipc_domain_first_pes[ROCSHMEM_PROXY_MAX_IPC_DOMAINS] = {0, 8};
  int world_proxy_nic_name_count = 4;
  int world_proxy_pe_nic_name_ids[ROCSHMEM_PROXY_MAX_PES]{};
} constmem;
namespace proxy { struct WorldAlltoallPlan; }
class GDAContext {
 public:
  const int *internal_build_collective_proxy_plan_wg(GDATeam*, uint64_t);
  const int *internal_build_reduction_proxy_plan_wg(GDATeam*, uint64_t, int, int&);
  const proxy::WorldAlltoallPlan *internal_build_alltoall_proxy_plan_wg(GDATeam*, int);
};
}
#include "gda/proxy/route_device.hpp"

namespace rocshmem::proxy {
struct ReferenceAssignment {
  int source_proxy_pe;
  int scratch_batch;
};

// Deliberately recompute earlier targets as an independent batch reference.
ReferenceAssignment ReferenceAlltoallAssignment(int source_first, int target_first, int target,
                                                uint64_t operation = 0) {
  const int source = SelectWorldAlltoallSourceProxy(source_first, target_first, target, operation);
  if (source < 0) {
    return {-1, -1};
  }
  int batch = 0;
  for (int peer = target_first; peer < target; peer++) {
    batch += SelectWorldAlltoallSourceProxy(source_first, target_first, peer, operation) == source;
  }
  return {source, batch};
}
}

#undef rocshmem

TEST(ProxyRouteDevice, HostRoutingModel) {
  using namespace pxn_route_test_model;
  using namespace pxn_route_test_model::proxy;
  constmem = {};

  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = (pe % 8) / 2;
  }

  // Fixed source must preserve generic NIC-group selection and team filtering.
  for (int fixed = 0; fixed < 8; fixed++) {
    for (int stride : {1, 2, 3}) {
      TeamInfo info{0, stride, (15 / stride) + 1};
      GDATeam team{&info};
      for (uint64_t task = 0; task < 32; task++) {
        int expected[8], count = 0;
        for (int pe = 8; pe < 16; pe++) {
          if (pe % stride == 0 && constmem.world_proxy_pe_nic_name_ids[pe] ==
                                    constmem.world_proxy_pe_nic_name_ids[fixed]) expected[count++] = pe;
        }
        const auto route = SelectProxyDataRoute({&team, 0, 8, 8, 16, true, fixed, -1}, task);
        if (fixed % stride != 0 || count == 0) {
          ASSERT_TRUE(route.source_pe == -1 && route.target_pe == -1);
        } else {
          ASSERT_TRUE(route.source_pe == fixed && route.target_pe == expected[task % count]);
        }
      }
    }
  }
  ProxyDataRouteCandidates world{nullptr, 0, 8, 8, 16, true};
  int nic_turns[4]{};
  int pe_turns[8]{};
  for (uint64_t task = 0; task < 32; task++) {
    const auto route = SelectProxyDataRoute(world, task);
    ASSERT_TRUE(route.source_pe >= 0 && route.target_pe >= 8);
    ASSERT_TRUE(constmem.world_proxy_pe_nic_name_ids[route.source_pe] ==
           constmem.world_proxy_pe_nic_name_ids[route.target_pe]);
    nic_turns[constmem.world_proxy_pe_nic_name_ids[route.source_pe]]++;
    pe_turns[route.source_pe]++;
  }
  for (int count : nic_turns) ASSERT_TRUE(count == 8);
  for (int count : pe_turns) ASSERT_TRUE(count == 4);

  TeamInfo info{1, 2, 8};
  GDATeam team{&info};
  for (uint64_t task = 0; task < 16; task++) {
    const auto route = SelectTeamProxyDataRoute(&team, 0, 8, task);
    ASSERT_TRUE(route.source_pe % 2 == 1 && route.target_pe % 2 == 1);
  }

  world.fixed_target = 10;
  for (uint64_t task = 0; task < 8; task++) {
    const auto route = SelectProxyDataRoute(world, task);
    ASSERT_TRUE(route.target_pe == 10);
    ASSERT_TRUE(route.source_pe == 2 + static_cast<int>(task % 2));
  }

  world.fixed_source = 0;
  ASSERT_TRUE(SelectProxyDataRoute(world, 0).source_pe == -1);
  world.require_matching_nic = false;
  ASSERT_TRUE(SelectProxyDataRoute(world, 0).source_pe == 0);
  ASSERT_TRUE(SelectProxyDataRoute(world, 0).target_pe == 10);

  // Unequal candidate counts must not give the larger NIC group more turns.
  constmem.world_proxy_nic_name_count = 2;
  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = pe == 0 || (pe >= 8 && pe < 12) ? 0 : 1;
  }
  world.fixed_source = -1;
  world.fixed_target = -1;
  world.require_matching_nic = true;
  int groups[2]{};
  for (uint64_t task = 0; task < 64; task++) {
    const auto route = SelectProxyDataRoute(world, task);
    groups[constmem.world_proxy_pe_nic_name_ids[route.source_pe]]++;
  }
  ASSERT_TRUE(groups[0] == 32 && groups[1] == 32);

  world.require_matching_nic = false;
  int source_groups[2]{};
  int target_groups[2]{};
  for (uint64_t task = 0; task < 64; task++) {
    const auto route = SelectProxyDataRoute(world, task);
    source_groups[constmem.world_proxy_pe_nic_name_ids[route.source_pe]]++;
    target_groups[constmem.world_proxy_pe_nic_name_ids[route.target_pe]]++;
  }
  ASSERT_TRUE(source_groups[0] == 32 && source_groups[1] == 32);
  ASSERT_TRUE(target_groups[0] == 32 && target_groups[1] == 32);

  constmem.world_proxy_nic_name_count = 4;
  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = (pe % 8) / 2;
  }
  constmem.world_proxy_nic_layout_available = false;
  team.in_team_proxy_ipc_domain_count = 2;
  team.in_team_proxy_ipc_domain_first_pes[0] = 0;
  team.in_team_proxy_ipc_domain_first_pes[1] = 8;
  team.in_team_proxy_pes[0] = 1;
  team.in_team_proxy_pes[1] = 9;
  constmem.world_proxy_sync_pes[0] = 2;
  constmem.world_proxy_sync_pes[1] = 10;
  ASSERT_TRUE(GetValidatedDomainProxy(nullptr, 0) == 2);
  ASSERT_TRUE(GetValidatedDomainProxy(nullptr, 8) == 10);
  constmem.world_proxy_sync_pes[0] = 0;
  constmem.world_proxy_sync_pes[1] = 8;
  ASSERT_TRUE(GetValidatedDomainProxy(&team, 0) == team.in_team_proxy_pes[0]);
  ASSERT_TRUE(GetValidatedDomainProxy(&team, 8) == team.in_team_proxy_pes[1]);
  ASSERT_TRUE(GetValidatedDomainProxy(&team, 7) == -1);
  const auto fallback = SelectTeamProxyDataRoute(&team, 0, 8, 100);
  ASSERT_TRUE(fallback.source_pe == 1 && fallback.target_pe == 9);

  // WORLD has no in-team proxy table. Its fixed route was validated on host.
  TeamInfo world_info{0, 1, 16};
  GDATeam world_team{&world_info};
  const auto world_fallback = SelectTeamProxyDataRoute(&world_team, 0, 8, 100);
  ASSERT_TRUE(world_fallback.source_pe == 0 && world_fallback.target_pe == 8);
  const auto null_team_fallback = SelectTeamProxyDataRoute(nullptr, 0, 8, 100);
  ASSERT_TRUE(null_team_fallback.source_pe == 0 && null_team_fallback.target_pe == 8);
  ASSERT_TRUE(SelectTeamProxyDataRoute(&world_team, 1, 8, 100).source_pe == -1);
  constmem.world_proxy_sync_available = false;
  ASSERT_TRUE(SelectTeamProxyDataRoute(&world_team, 0, 8, 100).source_pe == -1);

  constmem.world_proxy_nic_layout_available = true;
  constmem.world_proxy_nic_name_count = 4;
  constmem.proxy_network_planes_enabled = true;
  constmem.proxy_nic_plane_ids[0] = 0;
  constmem.proxy_nic_plane_ids[1] = 1;
  constmem.proxy_nic_plane_ids[2] = 1;
  constmem.proxy_nic_plane_ids[3] = -1;
  for (int pe = 0; pe < 16; pe++) constmem.world_proxy_pe_nic_name_ids[pe] = pe % 4;
  for (int stride : {1,2,3}) {
    TeamInfo info{0,stride,15/stride+1}; GDATeam partial{&info};
    for (bool match : {false,true}) {
      for (int fs : {-1,0,1,3,7}) for (int ft : {-1,8,9,11,15}) {
        std::vector<std::pair<std::vector<int>,std::vector<int>>> groups;
        for (int sn=0;sn<4;sn++) for(int tn=0;tn<4;tn++) {
          if(match && (constmem.proxy_nic_plane_ids[sn]<0 || constmem.proxy_nic_plane_ids[sn]!=constmem.proxy_nic_plane_ids[tn])) continue;
          std::vector<int> sources,targets;
          for(int pe=0;pe<8;pe++) if(pe%stride==0 && (fs<0||fs==pe) && pe%4==sn) sources.push_back(pe);
          for(int pe=8;pe<16;pe++) if(pe%stride==0 && (ft<0||ft==pe) && pe%4==tn) targets.push_back(pe);
          if(!sources.empty()&&!targets.empty()) groups.push_back({sources,targets});
        }
        for(uint64_t task=0;task<64;task++) {
          auto route=SelectProxyDataRoute({&partial,0,8,8,16,match,fs,ft},task);
          if(groups.empty()) { ASSERT_TRUE(route.source_pe==-1&&route.target_pe==-1); continue; }
          uint64_t index = task;
          if (ft >= 0) {
            for (int pe = 8; pe < ft; pe++) {
              index += pe % stride == 0 &&
                       (!match || (constmem.proxy_nic_plane_ids[pe % 4] >= 0 &&
                                   constmem.proxy_nic_plane_ids[pe % 4] == constmem.proxy_nic_plane_ids[ft % 4]));
            }
          }
          auto &g=groups[index%groups.size()];auto round=index/groups.size();
          ASSERT_TRUE(route.source_pe==g.first[round%g.first.size()] && route.target_pe==g.second[round%g.second.size()]);
        }
      }
    }
  }
  // Check dense batches and scratch isolation with unequal NIC populations.
  const int source_mapping[] = {0,0,0,1,2,2,2,3};
  for (int pe = 0; pe < 8; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = source_mapping[pe];
  }
  for (bool planes : {false, true}) {
    constmem.proxy_network_planes_enabled = planes;
    for (uint64_t operation = 0; operation < 32; operation++) {
      int assigned[8]{};
      for (int target = 8; target < 16; target++) {
        const auto assignment = ReferenceAlltoallAssignment(0, 8, target, operation);
        if (planes && target % 4 == 3) {
          ASSERT_TRUE(assignment.source_proxy_pe == -1);
          continue;
        }

        ASSERT_TRUE(assignment.source_proxy_pe >= 0 && assignment.source_proxy_pe < 8);
        ASSERT_TRUE(AreProxyNicsCompatible(
            constmem.world_proxy_pe_nic_name_ids[assignment.source_proxy_pe],
            constmem.world_proxy_pe_nic_name_ids[target]));
        ASSERT_TRUE(assignment.scratch_batch == assigned[assignment.source_proxy_pe]++);
      }
    }
  }

  // Balanced same-name and singleton-plane mappings need just one batch.
  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = pe % 4;
  }
  for (int nic = 0; nic < 4; nic++) {
    constmem.proxy_nic_plane_ids[nic] = nic;
  }
  for (bool planes : {false, true}) {
    constmem.proxy_network_planes_enabled = planes;
    for (int target = 8; target < 16; target++) {
      ASSERT_TRUE(ReferenceAlltoallAssignment(0, 8, target).scratch_batch == 0);
    }
  }

  constmem.proxy_network_planes_enabled = true;
  constmem.proxy_nic_plane_ids[0] = 0;
  constmem.proxy_nic_plane_ids[1] = 1;
  constmem.proxy_nic_plane_ids[2] = 1;
  constmem.proxy_nic_plane_ids[3] = -1;
  // Parallel lane planning shares NIC compatibility and team membership rules.
  for (bool planes : {false, true}) {
    constmem.proxy_network_planes_enabled = planes;
    for (int stride : {1, 2, 3}) {
      TeamInfo info{0, stride, 15 / stride + 1};
      GDATeam partial{&info};
      for (uint64_t operation = 0; operation < 16; operation++) {
        int sources[8], targets[8];
        const int lanes = BuildProxyDataRouteLanes(
            {&partial, 0, 8, 8, 16, true}, operation, 8, sources, targets);
        ASSERT_TRUE(lanes > 0 && lanes <= 8);
        for (int lane = 0; lane < lanes; lane++) {
          ASSERT_TRUE(IsProxyDataMember(&partial, sources[lane]));
          ASSERT_TRUE(IsProxyDataMember(&partial, targets[lane]));
          ASSERT_TRUE(AreProxyNicsCompatible(
              constmem.world_proxy_pe_nic_name_ids[sources[lane]],
              constmem.world_proxy_pe_nic_name_ids[targets[lane]]));
          for (int prior = 0; prior < lane; prior++) {
            ASSERT_TRUE(sources[prior] != sources[lane] && targets[prior] != targets[lane]);
          }
        }
      }
    }
  }

  constmem.proxy_network_planes_enabled = true;
  // One plane must be selected consistently across all domains of a packed operation.
  constmem.num_pes = 12;
  constmem.world_proxy_ipc_domain_count = 3;
  constmem.world_proxy_ipc_domain_first_pes[0] = 0;
  constmem.world_proxy_ipc_domain_first_pes[1] = 4;
  constmem.world_proxy_ipc_domain_first_pes[2] = 8;
  const int mapping[] = {0,0,1,1, 0,2,2,2, 0,1,2,2};
  for(int pe=0;pe<12;pe++) constmem.world_proxy_pe_nic_name_ids[pe]=mapping[pe];
  TeamInfo whole_info{0,1,12}; GDATeam whole{&whole_info}; whole.num_pes=12;
  GDAContext context;
  for(uint64_t op=0;op<32;op++) {
    auto proxies=context.internal_build_collective_proxy_plan_wg(&whole,op);
    for(int domain=0;domain<3;domain++) {
      ASSERT_TRUE(proxies[domain]>=4*domain && proxies[domain]<4*domain+4);
      ASSERT_TRUE(AreProxyNicsCompatible(mapping[proxies[0]],mapping[proxies[domain]]));
    }
    int lanes=0;
    auto owners=context.internal_build_reduction_proxy_plan_wg(&whole,op,4,lanes);
    ASSERT_TRUE(lanes>0);
    for(int lane=0;lane<lanes;lane++) for(int domain=0;domain<3;domain++) {
      int owner=owners[domain*4+lane];
      ASSERT_TRUE(owner>=domain*4&&owner<domain*4+4);
      ASSERT_TRUE(AreProxyNicsCompatible(mapping[owners[lane]],mapping[owner]));
      for(int prior=0;prior<lane;prior++) ASSERT_TRUE(owner!=owners[domain*4+prior]);
    }
  }
  // Pair and domain planners both exclude endpoints before scheduling.
  constmem.num_pes = 16;
  constmem.world_proxy_ipc_domain_count = 2;
  constmem.world_proxy_ipc_domain_first_pes[0] = 0;
  constmem.world_proxy_ipc_domain_first_pes[1] = 8;
  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = pe % 4;
  }
  for (int mode = 0; mode < 3; mode++) {
    constmem.proxy_network_planes_enabled = mode != 0;
    for (int nic = 0; nic < 4; nic++) {
      constmem.proxy_nic_plane_ids[nic] = mode == 1 ? nic : nic / 2;
    }
    for (bool matching : {false, true}) {
      for (uint64_t operation = 0; operation < 32; operation++) {
        int sources[8], targets[8];
        ProxyDataRouteCandidates candidates{nullptr, 0, 8, 8, 16, matching};
        ASSERT_TRUE(BuildProxyDataRouteLanes(candidates, operation, 8, sources, targets) == 8);
        for (int lane = 0; lane < 8; lane++) {
          const auto expected = SelectProxyDataRoute(
              candidates, operation + lane, sources, targets, lane);
          ASSERT_TRUE(expected.source_pe == sources[lane] && expected.target_pe == targets[lane]);
          if (matching) {
            ASSERT_TRUE(AreProxyNicsCompatible(sources[lane] % 4, targets[lane] % 4));
          }
          for (int prior = 0; prior < lane; prior++) {
            ASSERT_TRUE(sources[prior] != sources[lane] && targets[prior] != targets[lane]);
          }
        }
        ASSERT_TRUE(SelectProxyDataRoute(candidates, operation, sources, targets, 8).source_pe == -1);

        candidates.fixed_target = 8;
        ASSERT_TRUE(BuildProxyDataRouteLanes(candidates, operation, 8, sources, targets) == 1);
        candidates.fixed_target = -1;
        candidates.fixed_source = 0;
        ASSERT_TRUE(BuildProxyDataRouteLanes(candidates, operation, 8, sources, targets) == 1);
      }
    }
  }
  constmem.num_pes = 12;
  constmem.world_proxy_ipc_domain_count = 3;
  constmem.world_proxy_ipc_domain_first_pes[0] = 0;
  constmem.world_proxy_ipc_domain_first_pes[1] = 4;
  constmem.world_proxy_ipc_domain_first_pes[2] = 8;
  for (int pe = 0; pe < 12; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = mapping[pe];
  }

  // Shared group planning must fill all legal lanes without duplicate owners.
  for (int mode = 0; mode < 3; mode++) {
    constmem.proxy_network_planes_enabled = mode != 0;
    for (int nic = 0; nic < 4; nic++) {
      constmem.proxy_nic_plane_ids[nic] = mode == 1 ? nic : (nic == 3 ? -1 : nic / 2);
    }
    for (int stride : {1, 2}) {
      TeamInfo info{0, stride, 12 / stride};
      GDATeam team{&info};
      team.num_pes = info.size;
      team.in_team_proxy_ipc_domain_count = 3;
      for (int domain = 0; domain < 3; domain++) {
        team.in_team_proxy_ipc_domain_first_pes[domain] = 4 * domain;
      }
      const auto view = GetProxyTeamView(&team, 0, stride, info.size);
      int expected = 0;
      for (int group = 0; group < 4; group++) {
        bool representative = true;
        const int key = mode == 0 ? group : constmem.proxy_nic_plane_ids[group];
        if (key < 0) {
          continue;
        }
        for (int prior = 0; prior < group; prior++) {
          representative &= key != (mode == 0 ? prior : constmem.proxy_nic_plane_ids[prior]);
        }
        if (!representative) {
          continue;
        }

        int common_count = 4;
        for (int domain = 0; domain < 3; domain++) {
          int count = 0;
          for (int pe = 4 * domain; pe < 4 * domain + 4; pe++) {
            const int nic = mapping[pe];
            count += pe % stride == 0 && key == (mode == 0 ? nic : constmem.proxy_nic_plane_ids[nic]);
          }
          common_count = min(common_count, count);
        }
        expected += common_count;
      }

      for (uint64_t operation = 0; operation < 32; operation++) {
        int owners[12];
        const int lanes = BuildProxyDomainLanes(view, operation, 4, 4, owners);
        ASSERT_TRUE(lanes == min(4, expected));
        for (int lane = 0; lane < lanes; lane++) {
          for (int domain = 0; domain < 3; domain++) {
            const int owner = owners[domain * 4 + lane];
            ASSERT_TRUE(owner >= domain * 4 && owner < domain * 4 + 4 && owner % stride == 0);
            ASSERT_TRUE(AreProxyNicsCompatible(mapping[owners[lane]], mapping[owner]));
            for (int prior = 0; prior < lane; prior++) {
              ASSERT_TRUE(owner != owners[domain * 4 + prior]);
            }
          }
        }
        if (expected > 0) {
          for (int domain = 0; domain < 3; domain++) {
            const auto group = SelectCommonProxyNicGroup(view, operation);
            const int first = view.domain_first(domain);
            const int owner = SelectProxyEndpointInGroup(
                view.team, first, WorldProxyIpcDomainEnd(first), group);
            ASSERT_TRUE(owner == owners[domain * 4]);
          }
        }
      }
    }
  }
  // Incremental counts must match a fresh scan with unequal NIC populations.
  constmem.num_pes = 16;
  const int unequal[] = {0,1,1,1,1,2,3,3, 0,0,0,1,2,2,3,3};
  for (int pe = 0; pe < 16; pe++) {
    constmem.world_proxy_pe_nic_name_ids[pe] = unequal[pe];
  }
  for (bool planes : {false, true}) {
    constmem.proxy_network_planes_enabled = planes;
    for (int nic = 0; nic < 4; nic++) {
      constmem.proxy_nic_plane_ids[nic] = nic / 2;
    }
    for (int stride : {1, 2, 3}) {
      TeamInfo info{0, stride, 15 / stride + 1};
      GDATeam partial{&info};
      for (bool matching : {false, true}) {
        for (int source : {-1, 0}) {
          for (int target : {-1, 8}) {
            for (uint64_t operation = 0; operation < 16; operation++) {
              ProxyDataRouteCandidates candidates{&partial, 0, 8, 8, 16, matching, source, target};
              int sources[8], targets[8];
              const int lanes = BuildProxyDataRouteLanes(candidates, operation, 8, sources, targets);
              for (int lane = 0; lane < lanes; lane++) {
                const auto expected = SelectProxyDataRoute(
                    candidates, operation + lane, sources, targets, lane);
                ASSERT_TRUE(expected.source_pe == sources[lane] && expected.target_pe == targets[lane]);
              }
              const auto exhausted = SelectProxyDataRoute(
                  candidates, operation + lanes, sources, targets, lanes);
              ASSERT_TRUE(exhausted.source_pe == -1 && exhausted.target_pe == -1);
            }
          }
        }
      }
    }
  }

  // A single alltoall plan must match the exhaustive per-target reference.
  for (int domains : {2, 3}) {
    constmem.num_pes = 4 * domains;
    constmem.world_proxy_ipc_domain_count = domains;
    for (int domain = 0; domain < domains; domain++) {
      constmem.world_proxy_ipc_domain_first_pes[domain] = 4 * domain;
    }
    for (int variant : {0, 1}) {
      for (int pe = 0; pe < constmem.num_pes; pe++) {
        constmem.world_proxy_pe_nic_name_ids[pe] = variant == 0 ? pe % 4 : (pe * 7 + pe / 3) % 4;
      }
      for (int mode = 0; mode < 4; mode++) {
        constmem.proxy_network_planes_enabled = mode != 0;
        for (int nic = 0; nic < 4; nic++) {
          constmem.proxy_nic_plane_ids[nic] = mode == 1 ? nic : (mode == 3 && nic == 3 ? -1 : nic / 2);
        }
        for (uint64_t operation = 0; operation < 16; operation++) {
          bool valid = true;
          int expected_batches[3]{};
          for (int source = 0; source < domains; source++) {
            for (int target = 0; target < domains; target++) {
              if (source == target) continue;
              for (int pe = 4 * target; pe < 4 * target + 4; pe++) {
                const auto assignment = ReferenceAlltoallAssignment(4 * source, 4 * target, pe, operation);
                valid &= assignment.source_proxy_pe >= 0;
                expected_batches[target] = max(expected_batches[target], assignment.scratch_batch + 1);
              }
            }
          }
          for (int local = 0; local < domains; local++) {
            WorldAlltoallPlan plan;
            BuildWorldAlltoallPlan(4 * local, operation, plan);
            ASSERT_TRUE(plan.valid == valid);
            if (!valid) continue;
            ASSERT_TRUE(plan.max_local_pe_count == 4);
            int maximum = 0;
            for (int target = 0; target < domains; target++) {
              ASSERT_TRUE(plan.domain_batches[target] == expected_batches[target]);
              maximum = max(maximum, expected_batches[target]);
              if (target == local) continue;
              for (int pe = 4 * target; pe < 4 * target + 4; pe++) {
                const auto assignment = ReferenceAlltoallAssignment(4 * local, 4 * target, pe, operation);
                ASSERT_TRUE(plan.source_proxies[pe] == assignment.source_proxy_pe);
                ASSERT_TRUE(plan.scratch_batches[pe] == assignment.scratch_batch);
              }
            }
            ASSERT_TRUE(plan.max_batches == maximum);
          }
        }
      }
    }
  }

  // Cached domain plans must match the original per-lane queries exactly.
  constmem.num_pes = 12;
  constmem.world_proxy_ipc_domain_count = 3;
  for (int domain = 0; domain < 3; domain++) {
    constmem.world_proxy_ipc_domain_first_pes[domain] = 4 * domain;
  }
  for (int variant : {0, 1}) {
    for (int pe = 0; pe < 12; pe++) {
      constmem.world_proxy_pe_nic_name_ids[pe] = variant == 0 ? pe % 4 : (pe * 7 + pe / 3) % 4;
    }
    for (int mode = 0; mode < 4; mode++) {
      constmem.proxy_network_planes_enabled = mode != 0;
      for (int nic = 0; nic < 4; nic++) {
        constmem.proxy_nic_plane_ids[nic] = mode == 1 ? nic : (mode == 3 && nic == 3 ? -1 : nic / 2);
      }
      for (int stride : {1, 2, 3}) {
        TeamInfo info{0, stride, 11 / stride + 1};
        GDATeam team{&info};
        team.num_pes = info.size;
        team.in_team_proxy_ipc_domain_count = 3;
        for (int domain = 0; domain < 3; domain++) {
          team.in_team_proxy_ipc_domain_first_pes[domain] = 4 * domain;
        }
        const auto view = GetProxyTeamView(&team, 0, stride, info.size);
        for (uint64_t operation = 0; operation < 32; operation++) {
          int expected[12], actual[12];
          int lanes = 0;
          for (; lanes < 4; lanes++) {
            const auto group = SelectCommonProxyNicGroup(view, operation + lanes, expected, 4, lanes);
            if (group.nic < 0) break;
            for (int domain = 0; domain < 3; domain++) {
              const int first = view.domain_first(domain);
              expected[domain * 4 + lanes] = SelectProxyEndpointInGroup(
                  &team, first, view.domain_end(domain), group, expected + domain * 4, lanes);
            }
          }
          ASSERT_TRUE(BuildProxyDomainLanes(view, operation, 4, 4, actual) == lanes);
          for (int domain = 0; domain < 3; domain++) {
            for (int lane = 0; lane < lanes; lane++) {
              ASSERT_TRUE(actual[domain * 4 + lane] == expected[domain * 4 + lane]);
            }
          }
        }
      }
    }
  }

  // Arithmetic member ranges must match scans, including gaps and empty domains.
  const int firsts[] = {0, 3, 8};
  const int ends[] = {3, 8, 12};
  for (int domain = 0; domain < 3; domain++) {
    constmem.world_proxy_ipc_domain_first_pes[domain] = firsts[domain];
  }
  for (int start = 0; start < 12; start++) {
    for (int stride = 1; stride <= 5; stride++) {
      TeamInfo info{start, stride, (11 - start) / stride + 1};
      GDATeam team{&info};
      team.num_pes = info.size;
      team.in_team_proxy_ipc_domain_count = 3;
      for (int domain = 0; domain < 3; domain++) {
        team.in_team_proxy_ipc_domain_first_pes[domain] = firsts[domain];
      }
      ProxyTeamView view{&team, false, 3};
      for (int domain = 0; domain < 3; domain++) {
        ASSERT_TRUE(view.domain_end(domain) == ends[domain]);
        int expected_first = -1, count = 0;
        for (int rank = 0; rank < info.size; rank++) {
          const int pe = start + rank * stride;
          if (pe >= firsts[domain] && pe < ends[domain]) {
            if (expected_first < 0) expected_first = rank;
            count++;
          }
        }
        const auto members = GetProxyDomainMembers(view, domain);
        ASSERT_TRUE(members.first_rank == expected_first && members.count == count);
      }
    }
  }

  // A topology exceeding the cache budget must retain the general planner.
  constmem.world_proxy_nic_name_count = ROCSHMEM_PROXY_DOMAIN_CACHE_CAPACITY / 3 + 1;
  constmem.proxy_network_planes_enabled = false;
  TeamInfo fallback_info{0, 1, 12};
  GDATeam fallback_team{&fallback_info};
  fallback_team.num_pes = 12;
  ProxyTeamView fallback_view{&fallback_team, true, 3};
  for (uint64_t operation = 0; operation < 16; operation++) {
    int expected[12], actual[12];
    int lanes = 0;
    for (; lanes < 4; lanes++) {
      const auto group = SelectCommonProxyNicGroup(fallback_view, operation + lanes, expected, 4, lanes);
      if (group.nic < 0) break;
      for (int domain = 0; domain < 3; domain++) {
        const int first = fallback_view.domain_first(domain);
        expected[domain * 4 + lanes] = SelectProxyEndpointInGroup(
            &fallback_team, first, fallback_view.domain_end(domain), group, expected + domain * 4, lanes);
      }
    }
    ASSERT_TRUE(BuildProxyDomainLanes(fallback_view, operation, 4, 4, actual) == lanes);
    for (int domain = 0; domain < 3; domain++) {
      for (int lane = 0; lane < lanes; lane++) {
        ASSERT_TRUE(actual[domain * 4 + lane] == expected[domain * 4 + lane]);
      }
    }
  }

  // Real data owners take precedence only when both endpoints are legal.
  constmem.num_pes = 16;
  constmem.world_proxy_ipc_domain_count = 2;
  constmem.world_proxy_ipc_domain_first_pes[0] = 0;
  constmem.world_proxy_ipc_domain_first_pes[1] = 8;
  constmem.world_proxy_nic_name_count = 4;
  constmem.world_proxy_nic_layout_available = true;
  constmem.proxy_network_planes_enabled = false;
  for (int pe = 0; pe < 16; pe++) constmem.world_proxy_pe_nic_name_ids[pe] = (pe % 8) / 2;
  ProxyDataRouteCandidates task{nullptr, 0, 8, 8, 16, true};
  for (uint64_t operation = 0; operation < 16; operation++) {
    auto direct = PlanProxyTransfer(task, 2, 11, operation);
    ASSERT_TRUE(direct.kind == ProxyTransferKind::Rdma);
    ASSERT_TRUE(direct.route.source_pe == 2 && direct.route.target_pe == 11);
    ASSERT_TRUE(!direct.stage_source && !direct.distribute_target);
    auto routed = PlanProxyTransfer(task, 0, 11, operation);
    ASSERT_TRUE(routed.kind == ProxyTransferKind::Proxy);
    ASSERT_TRUE(AreProxyNicsCompatible(constmem.world_proxy_pe_nic_name_ids[routed.route.source_pe],
                                 constmem.world_proxy_pe_nic_name_ids[routed.route.target_pe]));
  }
  // Proxy policy matches the common selector without preferred owners.
  constmem.proxy_route_round_robin = true;
  for (uint64_t operation = 0; operation < 16; operation++) {
    const auto expected = SelectProxyDataRoute(task, operation);
    const auto actual = PlanProxyTransfer(task, 2, 11, operation);
    ASSERT_TRUE(actual.route.source_pe == expected.source_pe);
    ASSERT_TRUE(actual.route.target_pe == expected.target_pe);
  }
  WorldAlltoallPlan proxy_plan;
  BuildWorldAlltoallPlan(0, 3, proxy_plan);
  ASSERT_TRUE(proxy_plan.valid);
  for (int target = 8; target < 16; target++) {
    for (int source = 0; source < 8; source++) {
      ASSERT_TRUE(!IsDirectAlltoallSource(proxy_plan, 0, source, target));
    }
  }
  constmem.proxy_route_round_robin = false;
  ASSERT_TRUE(PlanProxyTransfer(task, -1, 11, 0).kind == ProxyTransferKind::Unavailable);
  ASSERT_TRUE(ClassifyProxyTransfer(0, 7, true) == ProxyTransferKind::Ipc);
  ASSERT_TRUE(ClassifyProxyTransfer(0, 8, false) == ProxyTransferKind::Rdma);
  constmem.proxy_network_planes_enabled = true;
  constmem.proxy_nic_plane_ids[0] = constmem.proxy_nic_plane_ids[3] = 0;
  constmem.proxy_nic_plane_ids[1] = constmem.proxy_nic_plane_ids[2] = 1;
  ASSERT_TRUE(PlanProxyTransfer(task, 0, 15, 0).kind == ProxyTransferKind::Rdma);
  constmem.proxy_nic_plane_ids[0] = -1;
  ASSERT_TRUE(PlanProxyTransfer(task, 0, 8, 0).kind == ProxyTransferKind::Proxy);
  task.preferred_source = 2;
  task.preferred_target = 11;
  int sources[8], targets[8];
  const int lanes = BuildProxyDataRouteLanes(task, 0, 8, sources, targets);
  ASSERT_TRUE(lanes > 1 && sources[0] == 2 && targets[0] == 11);
  for (int i = 0; i < lanes; i++) {
    for (int j = 0; j < i; j++) ASSERT_TRUE(sources[i] != sources[j] && targets[i] != targets[j]);
  }
  constmem.proxy_nic_plane_ids[0] = 0;
  for (bool planes : {false, true}) {
    constmem.proxy_network_planes_enabled = planes;
    WorldAlltoallPlan cached;
    BuildWorldAlltoallPlan(0, 3, cached);
    ASSERT_TRUE(cached.valid);
    for (int target = 8; target < 16; target++) {
      for (int source = 0; source < 8; source++) {
        ASSERT_TRUE(IsDirectAlltoallSource(cached, 0, source, target) ==
               (ClassifyProxyTransfer(source, target, true) == ProxyTransferKind::Rdma));
      }
    }
  }
  constmem.proxy_network_planes_enabled = true;
  TeamInfo odd_info{1, 2, 8};
  GDATeam odd{&odd_info};
  task.team = &odd;
  ASSERT_TRUE(PlanProxyTransfer(task, 2, 11, 0).kind == ProxyTransferKind::Unavailable);
  auto odd_direct = PlanProxyTransfer(task, 3, 11, 0);
  ASSERT_TRUE(odd_direct.kind == ProxyTransferKind::Rdma && odd_direct.route.source_pe == 3);

  // Execute the actual common phase decisions against per-PE symmetric memory.
  // This catches wrong actors, stale staging reads and incorrect receive offsets.
  auto check_execution = [](ProxyDataRoute route, int source_owner, int target_owner,
                            bool receive_is_output, bool in_place, size_t bytes) {
    constexpr size_t length = 31;
    unsigned char addresses[4 * length]{};
    unsigned char memory[16][4 * length]{};
    unsigned char *source = addresses;
    unsigned char *stage = addresses + length;
    unsigned char *output = in_place ? addresses : addresses + 3 * length;
    unsigned char *receive = receive_is_output ? output : addresses + 2 * length;
    for (size_t i = 0; i < length; i++) memory[source_owner][i] = static_cast<unsigned char>(i + 1);
    const auto transfer = MakeProxyTransferTask(route, source_owner, target_owner, output, source,
                                               bytes, stage, receive);
    int writes = 0;
    for (auto phase : {ProxyTransferPhase::Stage, ProxyTransferPhase::Send, ProxyTransferPhase::Distribute}) {
      for (int pe = 0; pe < 16; pe++) {
        const auto step = GetProxyTransferStep(transfer, phase, pe);
        if (step.action == ProxyTransferAction::None) continue;
        const auto destination_offset = static_cast<unsigned char *>(step.destination) - addresses;
        const auto source_offset = static_cast<const unsigned char *>(step.source) - addresses;
        ASSERT_TRUE(destination_offset >= 0 && destination_offset + step.bytes <= sizeof(addresses));
        ASSERT_TRUE(source_offset >= 0 && source_offset + step.bytes <= sizeof(addresses));
        ASSERT_TRUE(step.peer >= 0 && step.peer < 16);
        const int writer = step.action == ProxyTransferAction::Write ? step.peer : pe;
        const int reader = step.action == ProxyTransferAction::Read ? step.peer : pe;
        std::memmove(memory[writer] + destination_offset, memory[reader] + source_offset, step.bytes);
        writes += step.action == ProxyTransferAction::Write;
      }
    }
    ASSERT_TRUE(writes == (bytes != 0 ? 1 : 0));
    for (size_t i = 0; i < bytes; i++) {
      ASSERT_TRUE(memory[target_owner][output - addresses + i] == static_cast<unsigned char>(i + 1));
    }
  };
  for (bool same_output : {false, true}) {
    for (bool in_place : {false, true}) {
      for (size_t bytes : {size_t{0}, size_t{1}, size_t{31}}) {
        check_execution({0, 8}, 0, 8, same_output, in_place, bytes);  // Direct network transfer.
        check_execution({2, 8}, 0, 8, same_output, in_place, bytes);  // Source staging only.
        check_execution({0, 10}, 0, 8, same_output, in_place, bytes); // Target distribution only.
        check_execution({2, 10}, 0, 8, same_output, in_place, bytes); // Both ends routed.
        check_execution({0, 1}, 0, 1, same_output, in_place, bytes);  // IPC transfer.
        check_execution({0, 0}, 0, 0, same_output, in_place, bytes);  // Local copy.
      }
    }
  }
  unsigned char copy_source[4]{}, copy_target[4]{};
  auto capture = MakeProxyReadTask(0, 0, copy_target, copy_source, sizeof(copy_source));
  ASSERT_TRUE(GetProxyTransferStep(capture, ProxyTransferPhase::Distribute, 0).action == ProxyTransferAction::Read);
  ASSERT_TRUE(GetProxyTransferStep(capture, ProxyTransferPhase::Distribute, 1).action == ProxyTransferAction::None);
  auto no_copy = MakeProxyReadTask(0, 0, copy_source, copy_source, sizeof(copy_source));
  ASSERT_TRUE(GetProxyTransferStep(no_copy, ProxyTransferPhase::Distribute, 0).action == ProxyTransferAction::None);

}
