// Feeds recorded inputs to the control loop, for comparison with the Python version.
// Usage: replay MODEL_DIR INPUTS OUTPUTS, both files of 32-bit floats (tests/test_controller.py).
#include <cstdio>
#include <iostream>

#include "brain.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: replay MODEL_DIR INPUTS OUTPUTS\n";
    return 2;
  }
  sole::Brain brain(argv[1]);
  std::ifstream in(argv[2], std::ios::binary);
  std::ofstream out(argv[3], std::ios::binary);
  const auto read = [&](auto& v) { in.read(reinterpret_cast<char*>(v.data()), sizeof v); };
  const auto write = [&](const auto& v) {
    for (const auto x : v) {
      const float f = static_cast<float>(x);
      out.write(reinterpret_cast<const char*>(&f), sizeof f);
    }
  };
  sole::Sense s;
  std::array<float, 3> command;
  std::array<float, 2> age_and_new_map;
  std::array<float, 3> accel;
  std::array<float, 4> quat;
  while (read(s.quat), in) {
    read(s.gyro), read(s.q), read(s.dq), read(s.tau), read(command), read(age_and_new_map);
    if (age_and_new_map[1] > 0) read(brain.map);
    sole::Push push;
    for (int k = 0; k < 10; ++k) read(accel), read(quat), push.add(accel, quat, 0.002);
    brain.feel(s, push);
    write(brain.act(s, command, age_and_new_map[0]));
    write(brain.moved()), write(brain.loads), write(brain.lookups);
  }
}
