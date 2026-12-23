// The checksum of the G1's low-level messages, as in the maker's SDK examples.
#pragma once

#include <cstdint>
#include <cstring>

namespace sole {

template <typename Message>
uint32_t crc(const Message& m) {
  uint32_t sum = 0xFFFFFFFF;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&m);
  for (size_t i = 0; i + 1 < sizeof(Message) / 4; ++i) {
    uint32_t word;
    std::memcpy(&word, bytes + 4 * i, 4);
    for (uint32_t bit = 1u << 31; bit; bit >>= 1) {
      sum = sum & 0x80000000 ? sum << 1 ^ 0x04c11db7 : sum << 1;
      if (word & bit) sum ^= 0x04c11db7;
    }
  }
  return sum;
}

}  // namespace sole
