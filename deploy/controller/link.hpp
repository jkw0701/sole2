// Exchange with the map maker (deploy/map_node.py), another process on the same computer.
#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "brain.hpp"

namespace sole {

constexpr uint16_t STATE_PORT = 5101, MAP_PORT = 5102;
constexpr uint32_t MAGIC = 0x454C4F53;  // "SOLE"

struct StatePacket {
  uint32_t magic, resets;  // the map's memory is emptied when `resets` changes
  double time, moved[4];
  float quat[4], q[JOINTS], unused;
};
static_assert(sizeof(StatePacket) == 184);

struct MapPacket {
  uint32_t magic, resets;
  double time;  // end of the sweep that the map is from
  float values[MAP];
};
static_assert(sizeof(MapPacket) == 38416);  // one UDP packet holds up to 65,507

class MapLink {
 public:
  MapLink() : socket_(::socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK, 0)) {
    sockaddr_in here = local(MAP_PORT);
    if (socket_ < 0 || ::bind(socket_, reinterpret_cast<sockaddr*>(&here), sizeof here) < 0)
      throw std::runtime_error(std::string("cannot listen for maps: ") + std::strerror(errno));
  }
  ~MapLink() { ::close(socket_); }
  MapLink(const MapLink&) = delete;
  MapLink& operator=(const MapLink&) = delete;

  void send(const Sense& s, const std::array<double, 4>& moved, uint32_t resets) {
    StatePacket p{};
    p.magic = MAGIC;
    p.resets = resets;
    p.time = s.time;
    std::copy(s.quat.begin(), s.quat.end(), p.quat);
    std::copy(s.q.begin(), s.q.end(), p.q);
    std::copy(moved.begin(), moved.end(), p.moved);
    const sockaddr_in there = local(STATE_PORT);
    ::sendto(socket_, &p, sizeof p, 0, reinterpret_cast<const sockaddr*>(&there), sizeof there);
  }

  // Takes the newest map, if one has come since the last call.
  bool receive(MapPacket& map) {
    bool any = false;
    MapPacket p;
    while (::recv(socket_, &p, sizeof p, 0) == static_cast<ssize_t>(sizeof p)) {
      if (p.magic != MAGIC) continue;
      map = p;
      any = true;
    }
    return any;
  }

 private:
  static sockaddr_in local(uint16_t port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
  }

  int socket_;
};

}  // namespace sole
