// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstring>

#include "gda/proxy/layout_host.hpp"

TEST(ProxyLayoutHost, NetworkPlanesAndFixedLayouts) {
  {
    rocshmem::proxy::NetworkPlanePolicy planes;
    auto automatic = rocshmem::proxy::PrepareProxyExchange({"nic0"}, nullptr, true, planes, "auto");
    auto proxy = rocshmem::proxy::PrepareProxyExchange({"nic0"}, nullptr, true, planes, "proxy");
    auto invalid = rocshmem::proxy::PrepareProxyExchange({"nic0"}, nullptr, true, planes, "invalid");
    rocshmem::proxy::ValidateProxyExchangeInfo({proxy, proxy}, 0);
    for (auto other : {automatic, invalid}) {
      bool rejected = false;
      try { rocshmem::proxy::ValidateProxyExchangeInfo({proxy, other}, 0); }
      catch (const std::invalid_argument &) { rejected = true; }
      ASSERT_TRUE(rejected);
    }
  }

  using namespace rocshmem::proxy;
  const auto policy = ParseNetworkPlanes(" shca_3,shca_0 | shca_2,shca_1 ");
  ASSERT_TRUE(policy.canonical == "shca_0,shca_3|shca_1,shca_2");
  ASSERT_TRUE(policy.allows("shca_0", "shca_3"));
  ASSERT_TRUE(!policy.allows("shca_0", "shca_1"));
  ASSERT_TRUE(!policy.allows("unknown", "unknown"));
  for (const auto *bad : {"", "|a", "a|", "a,,b", "a|a", "a,a", "a b"}) {
    bool rejected = false;
    try { ParseNetworkPlanes(bad); } catch (const std::invalid_argument&) { rejected = true; }
    ASSERT_TRUE(rejected);
  }
  // Metadata travels with rkeys; discovery itself must use one collective.
  for (const auto &inputs : std::vector<std::pair<std::string, std::string>>{
           {"a,b|c", "c|b,a"}, {"a,b|c", "a,c|b"}, {"a|", "a,b"}}) {
    NetworkPlanePolicy policies[2];
    const std::string values[] = {inputs.first, inputs.second};
    std::vector<ProxyExchangeInfo> metadata;
    for (int pe = 0; pe < 2; pe++) {
      metadata.push_back(PrepareProxyExchange({"a", "b"}, values[pe].c_str(), true, policies[pe]));
    }
    const bool expected = metadata[0].plane_config_size >= 0 &&
                          policies[0].canonical == policies[1].canonical;
    for (int rank = 0; rank < 2; rank++) {
      int calls = 0;
      auto gather = [&](void *buffer, size_t width) {
        calls++;
        char *bytes = static_cast<char *>(buffer);
        std::vector<char> local(bytes + rank * width, bytes + (rank + 1) * width);
        const size_t config_bytes = policies[rank].canonical.size() + 1;
        const size_t wire_bytes = (width - config_bytes) / 2;
        for (int pe = 0; pe < 2; pe++) {
          char *record = bytes + pe * width;
          std::memcpy(record, local.data(), width);
          for (int nic = 0; nic < 2; nic++) {
            std::memcpy(record + nic * wire_bytes, &pe, sizeof(pe));
            std::memcpy(record + nic * wire_bytes + sizeof(int), &pe, sizeof(pe));
          }
          std::memcpy(record + width - config_bytes, policies[pe].canonical.c_str(), config_bytes);
        }
      };
      bool accepted = true;
      try {
        const auto local = BuildLocalNicCandidates({"a", "b"}, rank, rank);
        const auto all = GatherProxyCandidates(local, policies[rank], metadata, rank, gather);
        ASSERT_TRUE(all.size() == 4 && all[0].proxy_pe == 0 && all[2].proxy_pe == 1);
      } catch (const std::invalid_argument &) {
        accepted = false;
      }
      ASSERT_TRUE(accepted == expected);
      if (expected) {
        ASSERT_TRUE(calls == 1);
      }
      if (metadata[0].plane_config_size < 0) {
        ASSERT_TRUE(calls == 0);
      }
    }
  }

  NetworkPlanePolicy disabled;
  const auto off = PrepareProxyExchange({"a"}, "invalid|", false, disabled);
  ASSERT_TRUE(off.plane_config_size == -2 && !disabled.configured);
  ValidateProxyExchangeInfo({off, off}, -2);
  NetworkPlanePolicy unset;
  const auto same_name = PrepareProxyExchange({"a"}, nullptr, true, unset);
  ASSERT_TRUE(same_name.plane_config_size == 0 && !unset.configured);
  bool mismatch = false;
  try {
    ValidateProxyExchangeInfo({off, same_name}, -2);
  } catch (const std::invalid_argument &) {
    mismatch = true;
  }
  ASSERT_TRUE(mismatch);
  std::vector<ProxyNicCandidate> candidates{{0,0,"shca_0",0}, {1,0,"shca_1",0},
                                           {2,2,"shca_3",0}, {3,2,"shca_2",0}};
  const auto sync = BuildFixedDomainProxyLayout(candidates, 0, 1, 4, policy);
  ASSERT_TRUE(BuildWorldProxySyncLayout(candidates, sync, 4, 64, policy));
  ASSERT_TRUE(!BuildWorldProxySyncLayout(candidates, sync, 4, 64));
  auto invalid = sync;
  invalid.proxy_pe_by_ipc_domain_first_pe[0] = 1;
  ASSERT_TRUE(!BuildWorldProxySyncLayout(candidates, invalid, 4, 64, policy));
  invalid = sync;
  invalid.nic_by_ipc_domain_first_pe[2] = "shca_0";
  ASSERT_TRUE(!BuildWorldProxySyncLayout(candidates, invalid, 4, 64, policy));
  ASSERT_TRUE(CanUseAlignedWorldProxyData(candidates, 4, 2, policy));
  auto team = BuildFixedDomainProxyLayout(candidates, 0, 2, 2, policy);
  ASSERT_TRUE(team && team.proxy_pe_by_ipc_domain_first_pe.at(0) == 0 &&
         team.proxy_pe_by_ipc_domain_first_pe.at(2) == 2);
  auto world = BuildFixedDomainProxyLayout(candidates, 0, 1, 4, policy);
  ASSERT_TRUE(world && world.proxy_pe_by_ipc_domain_first_pe.at(0) == 0 &&
         world.proxy_pe_by_ipc_domain_first_pe.at(2) == 2);
  ASSERT_TRUE(!BuildFixedDomainProxyLayout(candidates, 0, 1, 4, {}));
  // WORLD and team layouts may select compatible non-first members.
  const std::vector<ProxyNicCandidate> constrained{{0,0,"a",0},{1,0,"b",0},
                                                 {2,2,"c",0},{3,2,"b",0}};
  auto members = BuildFixedDomainProxyLayout(constrained,0,1,4);
  ASSERT_TRUE(members && members.proxy_pe_by_ipc_domain_first_pe.at(0)==1 &&
         members.proxy_pe_by_ipc_domain_first_pe.at(2)==3);
  const auto mapped_members = BuildWorldProxySyncLayout(constrained, members, 4, 64);
  ASSERT_TRUE(mapped_members && mapped_members.proxy_pes == std::vector<int>({1, 3}));
  std::vector<ProxyNicCandidate> four_nics;
  for (int pe = 0; pe < 8; pe++) {
    four_nics.push_back({pe, pe < 4 ? 0 : 4, "shca_" + std::to_string(pe % 4), 0});
  }
  for (int nic = 0; nic < 4; nic++) {
    auto single = ParseNetworkPlanes("shca_" + std::to_string(nic));
    auto selected = BuildFixedDomainProxyLayout(four_nics, 0, 1, 8, single);
    auto mapped = BuildWorldProxySyncLayout(four_nics, selected, 8, 64, single);
    ASSERT_TRUE(mapped && mapped.ipc_domain_first_pes == std::vector<int>({0, 4}));
    ASSERT_TRUE(mapped.proxy_pes == std::vector<int>({nic, nic + 4}));
  }
}
