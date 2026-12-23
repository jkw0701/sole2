// Lets a simulator in Python stand in for the robot: UDP on one side, the robot's own messages
// on the other. With the argument `rival` it only sends motor commands, as a forgotten controller
// would. For tests on a PC (scripts/live_test.py), never on the robot's network.
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "crc.hpp"
#include "dds.hpp"
#include "link.hpp"

using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

struct FromSimulator {
  float quat[4], gyro[3], accel[3], q[sole::JOINTS], dq[sole::JOINTS], tau[sole::JOINTS];
  uint8_t remote[40];
  uint32_t type;
};
static_assert(sizeof(FromSimulator) == 432);
struct ToSimulator {
  uint8_t valid, mode_pr, type, enabled;
  float q[sole::JOINTS], dq[sole::JOINTS], tau[sole::JOINTS], kp[sole::JOINTS], kd[sole::JOINTS];
};
static_assert(sizeof(ToSimulator) == 584);

int rival() {
  sole::join("lo");
  unitree::robot::ChannelPublisher<LowCmd_> command("rt/lowcmd");
  command.InitChannel();
  for (;; ::usleep(2000)) {
    LowCmd_ m;  // all motors off
    m.crc() = sole::crc(m);
    command.Write(m);
  }
}

int main(int argc, char**) {
  if (argc > 1) return rival();
  const auto local = [](uint16_t port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
  };
  const int socket = ::socket(AF_INET, SOCK_DGRAM, 0);
  const sockaddr_in here = local(5201), there = local(5202);
  if (::bind(socket, reinterpret_cast<const sockaddr*>(&here), sizeof here) < 0) return 1;
  sole::join("lo");
  unitree::robot::ChannelPublisher<LowState_> state("rt/lowstate");
  state.InitChannel();
  unitree::robot::ChannelSubscriber<LowCmd_> command("rt/lowcmd");
  command.InitChannel(
      [&](const void* message) {
        const auto& m = *static_cast<const LowCmd_*>(message);
        ToSimulator p{};
        p.valid = m.crc() == sole::crc(m);
        p.mode_pr = m.mode_pr();
        p.type = m.mode_machine();
        for (int j = 0; j < sole::JOINTS; ++j) {
          const auto& c = m.motor_cmd()[j];
          p.enabled += c.mode() == 1;
          p.q[j] = c.q(), p.dq[j] = c.dq(), p.tau[j] = c.tau(), p.kp[j] = c.kp(), p.kd[j] = c.kd();
        }
        ::sendto(socket, &p, sizeof p, 0, reinterpret_cast<const sockaddr*>(&there), sizeof there);
      },
      1);
  FromSimulator p;
  uint32_t tick = 0;
  while (::recv(socket, &p, sizeof p, 0) == static_cast<ssize_t>(sizeof p)) {
    LowState_ m;
    m.tick() = tick++;
    m.mode_machine() = p.type;
    std::copy_n(p.quat, 4, m.imu_state().quaternion().begin());
    std::copy_n(p.gyro, 3, m.imu_state().gyroscope().begin());
    std::copy_n(p.accel, 3, m.imu_state().accelerometer().begin());
    for (int j = 0; j < sole::JOINTS; ++j) {
      auto& s = m.motor_state()[j];
      s.mode() = 1;
      s.q() = p.q[j], s.dq() = p.dq[j], s.tau_est() = p.tau[j];
      s.temperature() = {40, 40};
    }
    std::copy_n(p.remote, 40, m.wireless_remote().begin());
    m.crc() = sole::crc(m);
    state.Write(m);
  }
}
