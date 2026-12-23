// SPDX-License-Identifier: MIT

#include <cerrno>
#include <cstring>
#include <unistd.h>

#include "gtest/gtest.h"
#include "../../src/bootstrap/bootstrap.hpp"
#include "../../src/bootstrap/socket.hpp"

namespace rocshmem {

TEST(TcpBootstrapTest, ReservesPortsUntilRootTakesOwnership) {
  std::array<rocshmem_uniqueid_t, 8> ids;
  for (auto& id : ids) {
    id = TcpBootstrap::createUniqueId();
  }

  // The UID contains a uint64_t magic followed by the advertised address.
  // A competing bind must fail even before rank 0 begins initialization.
  for (const auto& id : ids) {
    SocketAddress addr;
    std::memcpy(&addr, id.data() + sizeof(uint64_t), sizeof(addr));
    int fd = ::socket(addr.sa.sa_family, SOCK_STREAM, 0);
    ASSERT_GE(fd, 0);
    socklen_t len = addr.sa.sa_family == AF_INET ? sizeof(addr.sin) : sizeof(addr.sin6);
    int ret = ::bind(fd, &addr.sa, len);
    int err = errno;
    ::close(fd);
    EXPECT_EQ(ret, -1);
    EXPECT_EQ(err, EADDRINUSE);
  }

  // The root must claim the matching socket, not the last one created.
  for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
    TcpBootstrap root(0, 1);
    root.initialize(*it);
    EXPECT_EQ(root.getUniqueId(), *it);
  }
}

}  // namespace rocshmem
