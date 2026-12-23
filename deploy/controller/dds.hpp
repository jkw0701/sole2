// Joins the robot's message bus.
#pragma once

#include <cstdlib>
#include <string>
#include <unitree/robot/channel/channel_factory.hpp>

namespace sole {

// On the robot, `network` is the port that leads to its motors, such as eth0. On a PC, "lo" keeps
// all messages inside this computer; loopback often lacks multicast, so programs look for each
// other at its address.
inline void join(const std::string& network) {
  if (network != "lo") {
    unitree::robot::ChannelFactory::Instance()->Init(0, network);
    return;
  }
  ::setenv("CYCLONEDDS_URI",
           "<CycloneDDS><Domain Id='any'><General><Interfaces><NetworkInterface name='lo'/>"
           "</Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery>"
           "<ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>30"
           "</MaxAutoParticipantIndex><Peers><Peer address='127.0.0.1'/></Peers></Discovery>"
           "</Domain></CycloneDDS>",
           1);
  unitree::robot::ChannelFactory::Instance()->Init(0);
}

}  // namespace sole
