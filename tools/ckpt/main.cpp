// unholy-ckpt: inspect a checkpoint.
//
//   unholy-ckpt info <dir>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "model/safetensors.hpp"

using namespace unholy::model;

static int cmd_info(const std::string& dir) {
  auto ck = Checkpoint::open(dir);
  std::map<std::string, std::pair<size_t, uint64_t>> by_dtype;
  for (const auto& t : ck->tensors()) {
    auto& e = by_dtype[dtype_name(t.dtype)];
    e.first++;
    e.second += t.nbytes;
  }
  std::printf("%s: %zu shards, %zu tensors, %.3f GB\n", dir.c_str(), ck->shard_paths().size(),
              ck->tensors().size(), ck->total_bytes() / 1e9);
  for (const auto& [name, e] : by_dtype)
    std::printf("  %-8s %8zu tensors %10.3f GB\n", name.c_str(), e.first, e.second / 1e9);
  return 0;
}

int main(int argc, char** argv) {
  try {
    if (argc >= 3 && !std::strcmp(argv[1], "info")) return cmd_info(argv[2]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "usage: %s info <dir>\n", argv[0]);
  return 2;
}
