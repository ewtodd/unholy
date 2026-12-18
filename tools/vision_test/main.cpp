// unholy-vision-test: image preprocessing as the server does it, for the Python references.
//
//   unholy-vision-test nemochonk IMAGE RGB_OUT PIXELS_OUT
//
// NemoChonk Nano's (vision::decode_image_oriented + nemochonk_preprocess), for tools/ref/nemochonk_vision_compare.py.
// (Hy4 flash's: unholy-hy4-preprocess, tools/ref/hy4_preprocess_check.py.)
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "text/json.hpp"
#include "vision/image.hpp"

using namespace unholy;

int main(int argc, char** argv) {
  if (argc == 5 && std::string(argv[1]) == "nemochonk") {
    // nemochonk IMAGE RGB_OUT PIXELS_OUT: the decoded, oriented RGB (uint8 [h][w][3]) and the normalised pixels
    // (float32 [3][height][width]); prints {"w", "h", "w_tokens", "h_tokens", "width", "height"}.
    try {
      std::ifstream f(argv[2], std::ios::binary);
      if (!f) throw std::runtime_error(std::string("cannot open ") + argv[2]);
      const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      const auto img = vision::decode_image_oriented(bytes);
      const auto p = vision::nemochonk_preprocess(img, vision::NemoChonkVisionConfig{});
      std::ofstream o(argv[3], std::ios::binary);
      o.write(reinterpret_cast<const char*>(img.px.data()), std::streamsize(img.px.size()));
      std::ofstream q(argv[4], std::ios::binary);
      q.write(reinterpret_cast<const char*>(p.pixels.data()), std::streamsize(p.pixels.size() * 4));
      std::printf("{\"w\": %d, \"h\": %d, \"w_tokens\": %d, \"h_tokens\": %d, \"width\": %d, \"height\": %d}\n", img.w,
                  img.h, p.w_tokens, p.h_tokens, p.width, p.height);
    } catch (const std::exception& e) {
      std::printf("{\"error\": \"%s\"}\n", e.what());
      return 1;
    }
    return 0;
  }
  std::fprintf(stderr, "usage: unholy-vision-test nemochonk IMAGE RGB_OUT PIXELS_OUT\n");
  return 2;
}
