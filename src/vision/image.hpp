// Image loading and preprocessing for the vision encoders, bit-exact with each model's reference processor: Hy4
// flash's (transformers HYV4VLImageProcessor) and NemoChonk Nano's (vLLM's image loading + mistral-common's
// ImageEncoder), and their token layouts.
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace unholy::vision {

struct ImageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// 8-bit RGB, rows top to bottom.
struct RgbImage {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // [h][w][3]
};

// JPEG (libjpeg-turbo, the decoder settings PIL uses), PNG (16-bit channels keep their high byte) and WebP -> RGB
// the way PIL's convert("RGB") does it (alpha dropped, palette and grey expanded). Throws ImageError on anything
// else.
RgbImage decode_image(std::span<const uint8_t> bytes);

// Hunyuan Hy4-flash's image processor (transformers HYV4VLImageProcessor, torchvision backend, as configured by the
// checkpoint's processor_config.json): a size aligned to patch * merge pixels within [min_pixels, max_pixels]
// (smart_resize, factor 32); the uint8 image resized with torch's antialiased bicubic kernel; (x - 127.5) / 127.5 in
// float32 (mean = std = 0.5, rescale 1/255 fused) rounded to bf16; patches in plain raster order, each [3][patch][patch].
struct Hy4VisionConfig {
  int patch = 16, merge = 2;
  long min_pixels = 4096, max_pixels = 4194304;
  float mean = 0.5f, stddev = 0.5f;
};

// torchvision resize(uint8 CHW, BICUBIC, antialias=True): per-axis int16 fixed-point weights, horizontal pass then
// vertical with a uint8 intermediate; the input unchanged when the size is equal.
RgbImage resize_bicubic_torch_aa(const RgbImage& in, int w, int h);

// smart_resize (Python round, double math) with vLLM's guards: the aligned (height, width). Throws ImageError for an
// aspect ratio over 200 or a result outside the pixel budget.
std::pair<int, int> hy4_smart_resize(int height, int width, const Hy4VisionConfig& cfg);

// The image as the processor resizes it (hy4_smart_resize + resize_bicubic_torch_aa).
RgbImage hy4_resize(const RgbImage& img, const Hy4VisionConfig& cfg);

struct Hy4Patches {
  int grid_h = 0, grid_w = 0;  // 16-pixel patches
  std::vector<uint16_t> data;  // [grid_h * grid_w][3 * patch * patch] bf16, raster patch order
};
Hy4Patches hy4_preprocess(const RgbImage& img, const Hy4VisionConfig& cfg);

// One image of an Hy4 request: `tokens` image pads from position `start` (rows of cols = grid_w / merge + 1 slots, the
// last of each row being the newline slot), the encoder input, a hash of the image bytes.
struct Hy4ImageInput {
  int start = 0, tokens = 0, rows = 0, cols = 0;
  Hy4Patches patches;
  uint64_t hash = 0;
};
// The chat template writes <image_start><image_pad><image_end> per image; each single `pad_token` of ids becomes its
// image's `tokens` pads (start = index of the first). Throws ImageError when the counts differ.
std::vector<Hy4ImageInput> hy4_expand_images(std::vector<int32_t>& ids, int32_t pad_token,
                                             const std::vector<std::string>& urls, const Hy4VisionConfig& cfg);

// Image bytes from an OpenAI-style URL: "data:<mime>;base64,<payload>" only (http(s) and paths are
// refused). Throws ImageError.
std::vector<uint8_t> image_bytes_from_url(const std::string& url);

// ---- NemoChonk Nano (Pixtral encoder, mistral-common's image encoder) ----------------------------------------------

// The image as vLLM's ImageMediaIO hands it to the processor: decode_image's formats, then the EXIF orientation applied
// (ImageOps.exif_transpose: the Orientation tag of the first JPEG APP1 Exif segment, a PNG eXIf chunk or a WebP EXIF
// chunk, else XMP's tiff:Orientation) and transparency composited onto white (convert_image_mode: RGBA, LA, palette
// or grey / RGB with tRNS, alpha WebP; PIL's paste with the alpha as mask, DIV255 rounding).
RgbImage decode_image_oriented(std::span<const uint8_t> bytes);

// cv2.resize(float32 HWC, (w, h), interpolation=INTER_AREA) for 3-channel images, as OpenCV 4.13 computes it on x86
// (no FMA in these paths): both sides shrinking: area averaging (integer scales: block sums times 1 / area; others:
// computeResizeAreaTab's weights); else the area-flavoured bilinear (cv::hal::resize's area_mode coefficients). The
// same size: a copy. in [h][w][3].
std::vector<float> resize_area_cv(const std::vector<float>& in, int in_w, int in_h, int w, int h);

struct NemoChonkVisionConfig {
  int patch = 14, merge = 2, max_size = 1540;
};
// mistral-common's ImageEncoder: the token grid (the image fitted into max_size with Python's round, then each side
// rounded up to whole patch * merge cells) and the image resized to exactly that grid (resize_area_cv on the pixels as
// float32), x / 255 then (x - mean) / std in float32 with the CLIP mean and std; pixels [3][h][w] float32 (the
// processor's output) and the encoder's input: patches [h / patch * w / patch][3][patch][patch] bf16 (nearest even),
// raster order (pack_image_patches).
struct NemoChonkPixels {
  int w_tokens = 0, h_tokens = 0, width = 0, height = 0, grid_h = 0, grid_w = 0;  // grid: patches
  std::vector<float> pixels;      // [3][height][width]
  std::vector<uint16_t> patches;  // [grid_h * grid_w][3 * patch * patch] bf16
};
NemoChonkPixels nemochonk_preprocess(const RgbImage& img, const NemoChonkVisionConfig& cfg);

// One image of a NemoChonk request: its token block from `start` (h_tokens rows of w_tokens [IMG] and an [IMG_BREAK],
// the last row's break an [IMG_END]: h_tokens * (w_tokens + 1) tokens), the encoder input, a hash of the image bytes.
struct NemoChonkImageInput {
  int start = 0, tokens = 0;
  NemoChonkPixels pixels;
  uint64_t hash = 0;
};
// The chat format writes one `img` token per image; each becomes its image's block (mistral-common's ImageEncoder
// tokens). Throws ImageError when the counts differ.
std::vector<NemoChonkImageInput> nemochonk_expand_images(std::vector<int32_t>& ids, int32_t img, int32_t img_break,
                                                         int32_t img_end, const std::vector<std::string>& urls,
                                                         const NemoChonkVisionConfig& cfg);

}  // namespace unholy::vision
