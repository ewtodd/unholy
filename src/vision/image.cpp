#include "vision/image.hpp"

#include <png.h>
#include <turbojpeg.h>
#include <webp/decode.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <memory>
#include <string_view>
#include <utility>

namespace unholy::vision {

namespace {

// ---- decoding ----------------------------------------------------------------------------------------

RgbImage decode_jpeg(std::span<const uint8_t> b) {
  tjhandle h = tjInitDecompress();
  if (!h) throw ImageError("jpeg: cannot initialise the decoder");
  std::unique_ptr<void, int (*)(tjhandle)> guard(h, tjDestroy);
  int w = 0, ht = 0, subsamp = 0, cs = 0;
  if (tjDecompressHeader3(h, b.data(), static_cast<unsigned long>(b.size()), &w, &ht, &subsamp, &cs) != 0)
    throw ImageError(std::string("jpeg: ") + tjGetErrorStr2(h));
  RgbImage img{w, ht, {}};
  img.px.resize(size_t(w) * ht * 3);
  if (cs == TJCS_CMYK || cs == TJCS_YCCK) {
    // PIL: Adobe CMYK is stored inverted ("CMYK;I"), then convert("RGB") (Convert.c cmyk2rgb).
    std::vector<uint8_t> cmyk(size_t(w) * ht * 4);
    if (tjDecompress2(h, b.data(), static_cast<unsigned long>(b.size()), cmyk.data(), w, 0, ht, TJPF_CMYK, 0) != 0)
      throw ImageError(std::string("jpeg: ") + tjGetErrorStr2(h));
    const auto muldiv255 = [](int a, int c) {
      const int t = a * c + 128;
      return ((t >> 8) + t) >> 8;
    };
    for (size_t i = 0; i < size_t(w) * ht; ++i) {
      const int k = 255 - cmyk[i * 4 + 3], nk = 255 - k;  // inverted storage: k = 255 - stored
      for (int c = 0; c < 3; ++c) {
        const int v = 255 - cmyk[i * 4 + size_t(c)];
        img.px[i * 3 + size_t(c)] = uint8_t(std::clamp(nk - muldiv255(v, nk), 0, 255));
      }
    }
    return img;
  }
  // libjpeg's defaults, as PIL: islow IDCT, fancy upsampling, libjpeg's YCbCr -> RGB (grey replicated).
  if (tjDecompress2(h, b.data(), static_cast<unsigned long>(b.size()), img.px.data(), w, 0, ht, TJPF_RGB, 0) != 0)
    throw ImageError(std::string("jpeg: ") + tjGetErrorStr2(h));
  return img;
}

struct PngRead {
  std::span<const uint8_t> b;
  size_t off = 0;
};

RgbImage decode_png(std::span<const uint8_t> b) {
  png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!p) throw ImageError("png: cannot initialise the decoder");
  png_infop info = png_create_info_struct(p);
  RgbImage img;
  PngRead src{b, 0};
  std::vector<uint8_t> rows;
  bool grey16 = false;
  if (setjmp(png_jmpbuf(p))) {
    png_destroy_read_struct(&p, &info, nullptr);
    throw ImageError("png: corrupt image");
  }
  png_set_read_fn(p, &src, [](png_structp ps, png_bytep out, png_size_t n) {
    auto* s = static_cast<PngRead*>(png_get_io_ptr(ps));
    if (s->off + n > s->b.size()) png_error(ps, "truncated");
    std::memcpy(out, s->b.data() + s->off, n);
    s->off += n;
  });
  png_read_info(p, info);
  const int ct = png_get_color_type(p, info), depth = png_get_bit_depth(p, info);
  img.w = int(png_get_image_width(p, info));
  img.h = int(png_get_image_height(p, info));
  // PIL modes: 16-bit grey opens as I;16 and convert("RGB") clips it to 255 (kept, quirk and all); other
  // 16-bit images keep the high byte; palette and low-depth grey expand; alpha is dropped.
  grey16 = depth == 16 && ct == PNG_COLOR_TYPE_GRAY;
  if (grey16) png_set_swap(p);  // native little-endian 16-bit for the clip below
  else if (depth == 16) png_set_strip_16(p);
  if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(p);
  if (ct == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(p);
  if (ct & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(p);
  png_set_interlace_handling(p);
  png_read_update_info(p, info);
  const size_t stride = png_get_rowbytes(p, info);
  const int ch = png_get_channels(p, info);
  rows.resize(stride * size_t(img.h));
  std::vector<png_bytep> ptrs(size_t(img.h));
  for (int y = 0; y < img.h; ++y) ptrs[size_t(y)] = rows.data() + size_t(y) * stride;
  png_read_image(p, ptrs.data());
  png_read_end(p, nullptr);
  png_destroy_read_struct(&p, &info, nullptr);
  img.px.resize(size_t(img.w) * img.h * 3);
  for (int y = 0; y < img.h; ++y)
    for (int x = 0; x < img.w; ++x) {
      uint8_t* o = &img.px[(size_t(y) * img.w + size_t(x)) * 3];
      const uint8_t* r = rows.data() + size_t(y) * stride;
      if (grey16) {
        uint16_t v;
        std::memcpy(&v, r + size_t(x) * 2, 2);
        o[0] = o[1] = o[2] = uint8_t(std::min<int>(v, 255));
      } else if (ch == 1) {
        o[0] = o[1] = o[2] = r[x];
      } else {
        std::memcpy(o, r + size_t(x) * size_t(ch), 3);
      }
    }
  return img;
}

RgbImage decode_webp(std::span<const uint8_t> b) {
  int w = 0, h = 0;
  uint8_t* rgba = WebPDecodeRGBA(b.data(), b.size(), &w, &h);
  if (!rgba) throw ImageError("webp: cannot decode");
  RgbImage img{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
  for (size_t i = 0; i < size_t(w) * h; ++i) std::memcpy(&img.px[i * 3], rgba + i * 4, 3);
  WebPFree(rgba);
  return img;
}

// ---- PIL resampling: a port of Pillow's libImaging/Resample.c (MIT-CMU License; see README) ----------

constexpr int kPrecisionBits = 32 - 8 - 2;

double bicubic(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;  // [out][2]: xmin, count
  std::vector<int32_t> k;   // [out][ksize], fixed point
};

Coeffs precompute(int in_size, double in0, double in1, int out_size) {
  double filterscale, scale;
  filterscale = scale = (in1 - in0) / out_size;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = 2.0 * filterscale;
  Coeffs c;
  c.ksize = int(std::ceil(support)) * 2 + 1;
  c.bounds.resize(size_t(out_size) * 2);
  std::vector<double> kk(size_t(out_size) * c.ksize, 0.0);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = in0 + (xx + 0.5) * scale;
    double ww = 0.0;
    const double ss = 1.0 / filterscale;
    int xmin = int(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = int(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double* k = &kk[size_t(xx) * c.ksize];
    for (int x = 0; x < xmax; ++x) {
      const double w = bicubic((x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (int x = 0; x < xmax; ++x)
      if (ww != 0.0) k[x] /= ww;
    c.bounds[size_t(xx) * 2] = xmin;
    c.bounds[size_t(xx) * 2 + 1] = xmax;
  }
  c.k.resize(kk.size());
  for (size_t i = 0; i < kk.size(); ++i)
    c.k[i] = kk[i] < 0 ? int32_t(-0.5 + kk[i] * (1 << kPrecisionBits)) : int32_t(0.5 + kk[i] * (1 << kPrecisionBits));
  return c;
}

uint8_t clip8(int32_t v) { return uint8_t(std::clamp(v >> kPrecisionBits, 0, 255)); }

}  // namespace

RgbImage decode_image(std::span<const uint8_t> b) {
  if (b.size() >= 3 && b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff) return decode_jpeg(b);
  if (b.size() >= 8 && std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) == 0) return decode_png(b);
  if (b.size() >= 12 && std::memcmp(b.data(), "RIFF", 4) == 0 && std::memcmp(b.data() + 8, "WEBP", 4) == 0)
    return decode_webp(b);
  throw ImageError("unsupported image format (JPEG, PNG and WebP are)");
}

RgbImage resize_bicubic(const RgbImage& in, int w, int h) {
  if (w == in.w && h == in.h) return in;
  const Coeffs ch = precompute(in.w, 0.0, double(in.w), w), cv = precompute(in.h, 0.0, double(in.h), h);
  const bool need_h = w != in.w, need_v = h != in.h;
  // Horizontal pass over the rows the vertical pass reads, then the vertical pass.
  const int y_first = cv.bounds[0], y_last = cv.bounds[size_t(h) * 2 - 2] + cv.bounds[size_t(h) * 2 - 1];
  RgbImage tmp;
  const RgbImage* src = &in;
  int yoff = 0;
  if (need_h) {
    tmp.w = w;
    tmp.h = y_last - y_first;
    tmp.px.resize(size_t(tmp.w) * tmp.h * 3);
    for (int y = 0; y < tmp.h; ++y)
      for (int x = 0; x < w; ++x) {
        const int xmin = ch.bounds[size_t(x) * 2], n = ch.bounds[size_t(x) * 2 + 1];
        const int32_t* k = &ch.k[size_t(x) * ch.ksize];
        int32_t s[3] = {1 << (kPrecisionBits - 1), 1 << (kPrecisionBits - 1), 1 << (kPrecisionBits - 1)};
        const uint8_t* row = &in.px[(size_t(y + y_first) * in.w) * 3];
        for (int i = 0; i < n; ++i)
          for (int c = 0; c < 3; ++c) s[c] += int32_t(row[size_t(xmin + i) * 3 + size_t(c)]) * k[i];
        for (int c = 0; c < 3; ++c) tmp.px[(size_t(y) * w + size_t(x)) * 3 + size_t(c)] = clip8(s[c]);
      }
    src = &tmp;
    yoff = y_first;
  }
  if (!need_v) return need_h ? tmp : in;
  RgbImage out{src->w, h, std::vector<uint8_t>(size_t(src->w) * h * 3)};
  for (int y = 0; y < h; ++y) {
    const int ymin = cv.bounds[size_t(y) * 2] - yoff, n = cv.bounds[size_t(y) * 2 + 1];
    const int32_t* k = &cv.k[size_t(y) * cv.ksize];
    for (int x = 0; x < src->w; ++x) {
      int32_t s[3] = {1 << (kPrecisionBits - 1), 1 << (kPrecisionBits - 1), 1 << (kPrecisionBits - 1)};
      for (int i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c)
          s[c] += int32_t(src->px[(size_t(ymin + i) * src->w + size_t(x)) * 3 + size_t(c)]) * k[i];
      for (int c = 0; c < 3; ++c) out.px[(size_t(y) * out.w + size_t(x)) * 3 + size_t(c)] = clip8(s[c]);
    }
  }
  return out;
}

namespace {

struct Grid {
  int n_llm_h, n_llm_w, num_tokens;
};

Grid grid_tokens(int best_h, int best_w, int p, int r) {
  const int n_llm_h = (best_h / p + r - 1) / r, n_llm_w = (best_w / p + r - 1) / r;
  int num = n_llm_h * (n_llm_w + 1) + 2;
  if (n_llm_h % 2 == 1) num += n_llm_w + 1;
  num += (n_llm_h + 1) / 2 * (n_llm_w + 1) % 2 * 2;
  return {n_llm_h, n_llm_w, num};
}

struct Fit {
  int n_llm_h, n_llm_w, best_h, best_w, num_tokens;
};

int floor_div(int a, int b) { return int(std::floor(double(a) / double(b))); }

Fit solve_resize_ratio(int height, int width, int p, int r, int max_n) {
  const double ratio = double(height) / width;
  const double max_w_f = std::sqrt((max_n - 2) / ratio + 0.25) - 0.5;
  const double max_h_f = max_w_f * ratio;
  int best_w, best_h;
  if (max_w_f < 1.0) {
    const int max_w = 1;
    int max_h = floor_div(max_n - 2, max_w + 1);
    if (max_h % 2 == 1) max_h -= 1;
    best_w = max_w * p * r;
    best_h = max_h * p * r;
  } else if (max_h_f < 2.0) {
    const int max_h = 2;
    const int max_w = floor_div(max_n - 2, max_h) - 1;
    if (max_w <= 1) throw ImageError("image: no grid fits the token budget");
    best_w = max_w * p * r;
    best_h = max_h * p * r;
  } else {
    const int max_w = int(std::floor(max_w_f));
    int max_h = int(std::floor(max_h_f));
    if (max_h % 2 == 1) max_h -= 1;
    const double beta = std::min(double(max_w * p * r) / width, double(max_h * p * r) / height);
    best_w = int(std::floor(width * beta / p)) * p;
    best_h = int(std::floor(height * beta / p)) * p;
  }
  const Grid g = grid_tokens(best_h, best_w, p, r);
  return {g.n_llm_h, g.n_llm_w, best_h, best_w, g.num_tokens};
}

// Python round(): half to even.
int py_round(double x) {
  const double f = std::floor(x), d = x - f;
  if (d > 0.5) return int(f) + 1;
  if (d < 0.5) return int(f);
  return int(f) % 2 == 0 ? int(f) : int(f) + 1;
}

}  // namespace

Patches preprocess(const RgbImage& img, const VisionConfig& cfg) {
  const int p = cfg.patch, r = cfg.downsample;
  if (img.w <= 0 || img.h <= 0) throw ImageError("image: empty");
  int width = img.w, height = img.h;
  if (cfg.max_wh_ratio > 0 && width > height * cfg.max_wh_ratio) width = height * cfg.max_wh_ratio;
  if (0 < double(width) * height && double(width) * height < cfg.min_pixels) {
    const double ratio = std::pow(double(cfg.min_pixels) / (double(width) * height), 0.5);
    width = int(width * ratio);
    height = int(height * ratio);
  }
  int best_w = int(std::ceil(double(width) / p)) * p, best_h = int(std::ceil(double(height) / p)) * p;
  // safe_resize: shrink the target until the block fits the token budget (minus 3 for alignment).
  const int max_n = cfg.max_tokens - 3;
  Grid g = grid_tokens(best_h, best_w, p, r);
  int n_llm_h = g.n_llm_h, n_llm_w = g.n_llm_w, num = g.num_tokens, budget = max_n;
  while (num > max_n) {
    const Fit f = solve_resize_ratio(height, width, p, r, budget);
    n_llm_h = f.n_llm_h;
    n_llm_w = f.n_llm_w;
    best_h = f.best_h;
    best_w = f.best_w;
    num = f.num_tokens;
    budget -= 1;
  }
  Patches out;
  out.n_vit_h = best_h / p;
  out.n_vit_w = best_w / p;
  out.n_llm_h = n_llm_h;
  out.n_llm_w = n_llm_w;
  RgbImage canvas;
  if (cfg.max_wh_ratio > 0 && img.w >= cfg.max_wh_ratio * img.h) {
    canvas = resize_bicubic(img, best_w, best_h);
  } else {
    // ImageOps.pad: contain() (aspect-preserving resize), centred on grey 127.
    int cw = best_w, chh = best_h;
    const double im_ratio = double(img.w) / img.h, dest_ratio = double(best_w) / best_h;
    if (im_ratio != dest_ratio) {
      if (im_ratio > dest_ratio) {
        const int nh = py_round(double(img.h) / img.w * best_w);
        if (nh != best_h) chh = nh;
      } else {
        const int nw = py_round(double(img.w) / img.h * best_h);
        if (nw != best_w) cw = nw;
      }
    }
    const RgbImage resized = resize_bicubic(img, cw, chh);
    if (cw == best_w && chh == best_h) {
      canvas = resized;
    } else {
      canvas = RgbImage{best_w, best_h, std::vector<uint8_t>(size_t(best_w) * best_h * 3, 127)};
      int ox = 0, oy = 0;
      if (cw != best_w) ox = py_round((best_w - cw) * 0.5);
      else oy = py_round((best_h - chh) * 0.5);
      for (int y = 0; y < chh; ++y) {
        const int ty = y + oy;
        if (ty < 0 || ty >= best_h) continue;
        for (int x = 0; x < cw; ++x) {
          const int tx = x + ox;
          if (tx < 0 || tx >= best_w) continue;
          std::memcpy(&canvas.px[(size_t(ty) * best_w + size_t(tx)) * 3], &resized.px[(size_t(y) * cw + size_t(x)) * 3], 3);
        }
      }
    }
  }
  // x / 255 in fp32, (x - 0.5) / 0.5, to bf16 (nearest even); patch (vh, vw) holds [c][py][px].
  uint16_t lut[256];
  for (int v = 0; v < 256; ++v) {
    const float x = (float(v) / 255.0f - 0.5f) / 0.5f;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    lut[v] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  out.data.resize(size_t(out.n_vit_h) * out.n_vit_w * 3 * p * p);
  size_t o = 0;
  for (int vh = 0; vh < out.n_vit_h; ++vh)
    for (int vw = 0; vw < out.n_vit_w; ++vw)
      for (int c = 0; c < 3; ++c)
        for (int py = 0; py < p; ++py)
          for (int px = 0; px < p; ++px)
            out.data[o++] = lut[canvas.px[(size_t(vh * p + py) * best_w + size_t(vw * p + px)) * 3 + size_t(c)]];
  return out;
}

ImageBlock build_image_block(int n_llm_h, int n_llm_w, int start_pos) {
  const int compress_pad = 3 - start_pos % 4;
  const int pad_h = n_llm_h % 2, rows = n_llm_h + pad_h, row_len = n_llm_w + 1;
  const int pad_last = rows / 2 * row_len % 2 * 2;
  // Grid types row-major ([kImage] * w + [kImageNewLine]) * h, then a padding row when h is odd.
  std::vector<int32_t> grid;
  for (int y = 0; y < n_llm_h; ++y) {
    for (int x = 0; x < n_llm_w; ++x) grid.push_back(kImage);
    grid.push_back(kImageNewLine);
  }
  for (int i = 0; i < row_len * pad_h; ++i) grid.push_back(kImagePad);
  // N-layout: rows in pairs, column by column (row 2i, row 2i + 1) -> 2 x 2 squares per 4 tokens.
  ImageBlock b;
  for (int i = 0; i < compress_pad; ++i) b.types.push_back(kImagePad);
  b.types.push_back(kImageStart);
  for (int pair = 0; pair < rows / 2; ++pair)
    for (int x = 0; x < row_len; ++x)
      for (int dy = 0; dy < 2; ++dy) {
        const int y = pair * 2 + dy, idx = y * row_len + x;
        b.types.push_back(grid[size_t(idx)]);
        if (y < n_llm_h && x < n_llm_w) b.perm.push_back(y * n_llm_w + x);
      }
  for (int i = 0; i < pad_last; ++i) b.types.push_back(kImagePad);
  b.types.push_back(kImageEnd);
  return b;
}

std::vector<uint8_t> image_bytes_from_url(const std::string& url) {
  if (url.rfind("data:", 0) != 0)
    throw ImageError("only data: URLs are supported for images (base64); fetch remote images client-side");
  const size_t comma = url.find(',');
  if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
    throw ImageError("unsupported data URL encoding (base64 is)");
  static const auto table = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t[uint8_t(a[i])] = int8_t(i);
    t[uint8_t('-')] = 62;  // url-safe variants
    t[uint8_t('_')] = 63;
    return t;
  }();
  std::vector<uint8_t> out;
  out.reserve((url.size() - comma) * 3 / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (size_t i = comma + 1; i < url.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(url[i]);
    if (ch == '=') break;
    if (ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t') continue;
    const int v = table[ch];
    if (v < 0) throw ImageError("invalid base64 in data URL");
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(uint8_t((acc >> bits) & 0xff));
    }
  }
  return out;
}

}  // namespace unholy::vision

namespace unholy::vision {

std::vector<ImageInput> expand_images(std::vector<int32_t>& ids, int32_t placeholder, int32_t vocab,
                                      const std::vector<std::string>& urls, const VisionConfig& cfg) {
  const size_t n = size_t(std::count(ids.begin(), ids.end(), placeholder));
  if (n != urls.size())
    throw ImageError("found " + std::to_string(n) + " image tokens but got " + std::to_string(urls.size()) + " images");
  std::vector<ImageInput> out;
  if (n == 0) return out;
  std::vector<int32_t> expanded;
  expanded.reserve(ids.size() + n * size_t(cfg.max_tokens));
  size_t next = 0;
  for (const int32_t t : ids) {
    if (t != placeholder) {
      expanded.push_back(t);
      continue;
    }
    const std::vector<uint8_t> bytes = image_bytes_from_url(urls[next++]);
    ImageInput in;
    uint64_t h = 1469598103934665603ull;
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    in.hash = h;
    in.patches = preprocess(decode_image(bytes), cfg);
    in.start = int(expanded.size());
    in.block = build_image_block(in.patches.n_llm_h, in.patches.n_llm_w, in.start);
    for (const int32_t type : in.block.types) expanded.push_back(vocab + type);
    out.push_back(std::move(in));
  }
  ids = std::move(expanded);
  return out;
}

}  // namespace unholy::vision

namespace unholy::vision {

namespace {

int align_up(double v, int f) { return int(std::ceil(v / f)) * f; }  // math.ceil(value / factor) * factor

// transformers smart_resize with num_frames = temporal_factor: the aligned canvas (height, width).
std::pair<int, int> glm_smart_resize(int height, int width, const GlmVisionConfig& c) {
  const int factor = c.patch * c.merge, frames = c.temporal;
  const double per_token = double(c.temporal) * factor * factor;
  const double min_px = c.min_tokens * per_token, max_px = c.max_tokens * per_token;
  int ah = align_up(height, factor), aw = align_up(width, factor);
  double budget = double(frames) * ah * aw;
  if (budget < min_px) {
    const double scale = std::sqrt(min_px / (double(frames) * height * width));
    ah = align_up(std::max(1.0, std::ceil(height * scale)), factor);
    aw = align_up(std::max(1.0, std::ceil(width * scale)), factor);
    budget = double(frames) * ah * aw;
  }
  if (budget > max_px) {
    if (max_px < double(frames) * factor * factor) throw ImageError("image: token budget below one patch");
    int low = 1, high = height, bh = factor, bw = factor;
    while (low <= high) {
      const int ch = (low + high) / 2;
      const int cw = std::max(1, int(std::floor(double(width) * ch / height)));
      const int th = align_up(ch, factor), tw = align_up(cw, factor);
      if (double(frames) * th * tw <= max_px) {
        bh = th;
        bw = tw;
        low = ch + 1;
      } else {
        high = ch - 1;
      }
    }
    ah = bh;
    aw = bw;
  }
  return {ah, aw};
}

}  // namespace

GlmPatches glm_preprocess(const RgbImage& img, const GlmVisionConfig& c) {
  if (img.w <= 0 || img.h <= 0) throw ImageError("image: empty");
  const auto [th, tw] = glm_smart_resize(img.h, img.w, c);
  const int factor = c.patch * c.merge, P = c.patch, T = c.temporal, m = c.merge;
  double scale = std::min(double(th) / img.h, double(tw) / img.w);
  if (double(c.temporal) * img.h * img.w >= double(c.temporal) * factor * factor * c.min_tokens)
    scale = std::min(1.0, scale);
  const int ch = std::max(1, std::min(th, int(std::floor(img.h * scale))));
  const int cw = std::max(1, std::min(tw, int(std::floor(img.w * scale))));
  const RgbImage content = ch == img.h && cw == img.w ? img : resize_bicubic(img, cw, ch);
  // np.float32(np.float64(v) * (1 / 255)), (x - mean) / std in float32, to bf16 (nearest even); padding is 0.
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  uint16_t lut[3][256];
  for (int k = 0; k < 3; ++k)
    for (int v = 0; v < 256; ++v) {
      const float x = (float(double(v) * (1.0 / 255.0)) - mean[k]) / stdv[k];
      uint32_t u;
      std::memcpy(&u, &x, 4);
      lut[k][v] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
  GlmPatches out;
  out.grid_h = th / P;
  out.grid_w = tw / P;
  out.data.resize(size_t(out.grid_h) * out.grid_w * 3 * T * P * P);
  size_t o = 0;
  for (int bh = 0; bh < out.grid_h / m; ++bh)
    for (int bw = 0; bw < out.grid_w / m; ++bw)
      for (int mh = 0; mh < m; ++mh)
        for (int mw = 0; mw < m; ++mw) {
          const int y0 = (bh * m + mh) * P, x0 = (bw * m + mw) * P;
          for (int k = 0; k < 3; ++k)
            for (int t = 0; t < T; ++t)
              for (int py = 0; py < P; ++py)
                for (int px = 0; px < P; ++px) {
                  const int y = y0 + py, x = x0 + px;
                  const uint8_t v = y < content.h && x < content.w ? content.px[(size_t(y) * content.w + x) * 3 + k] : 0;
                  out.data[o++] = lut[k][v];
                }
        }
  return out;
}

std::vector<GlmImageInput> glm_expand_images(std::vector<int32_t>& ids, int32_t image_token,
                                             const std::vector<std::string>& urls, const GlmVisionConfig& cfg) {
  const size_t n = size_t(std::count(ids.begin(), ids.end(), image_token));
  if (n != urls.size())
    throw ImageError("found " + std::to_string(n) + " image tokens but got " + std::to_string(urls.size()) + " images");
  std::vector<GlmImageInput> out;
  if (n == 0) return out;
  std::vector<int32_t> expanded;
  size_t next = 0;
  for (const int32_t t : ids) {
    if (t != image_token) {
      expanded.push_back(t);
      continue;
    }
    const std::vector<uint8_t> bytes = image_bytes_from_url(urls[next++]);
    GlmImageInput in;
    uint64_t h = 1469598103934665603ull;
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    in.hash = h;
    in.patches = glm_preprocess(decode_image(bytes), cfg);
    in.start = int(expanded.size());
    in.tokens = in.patches.grid_h * in.patches.grid_w / (cfg.merge * cfg.merge);
    expanded.insert(expanded.end(), size_t(in.tokens), image_token);
    out.push_back(std::move(in));
  }
  ids = std::move(expanded);
  return out;
}

}  // namespace unholy::vision

namespace unholy::vision {

namespace {

// One axis of torch's aa kernel (UpSampleKernel.cpp, _compute_index_ranges_int16_weights with bicubic aa_filter, a = -0.5).
struct AxisWeights {
  std::vector<int> start, size;
  std::vector<int16_t> weight;  // [out][max_size]
  int max_size = 0, precision = 0;
};

double cubic_filter(double x) {
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

AxisWeights torch_axis_weights(int in_size, int out_size) {
  const double scale = double(in_size) / double(out_size);
  const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
  const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
  AxisWeights a;
  a.max_size = int(std::ceil(support)) * 2 + 1;
  std::vector<double> w(size_t(out_size) * a.max_size, 0.0);
  a.start.resize(size_t(out_size));
  a.size.resize(size_t(out_size));
  double wt_max = 0.0;
  for (int i = 0; i < out_size; ++i) {
    const double center = scale * (i + 0.5);
    const int xmin = std::max(int(center - support + 0.5), 0);
    const int xsize = std::min(std::min(int(center + support + 0.5), in_size) - xmin, a.max_size);
    double total = 0.0;
    for (int j = 0; j < xsize; ++j) {
      const double v = cubic_filter((j + xmin - center + 0.5) * invscale);
      w[size_t(i) * a.max_size + j] = v;
      total += v;
    }
    if (total != 0.0)
      for (int j = 0; j < xsize; ++j) w[size_t(i) * a.max_size + j] /= total;
    for (int j = 0; j < xsize; ++j) wt_max = std::max(wt_max, w[size_t(i) * a.max_size + j]);
    a.start[size_t(i)] = xmin;
    a.size[size_t(i)] = xsize;
  }
  int p = 0;
  while (p < 22 && int(0.5 + wt_max * double(1 << (p + 1))) < (1 << 15)) ++p;
  a.precision = p;
  a.weight.assign(w.size(), 0);
  const double mult = double(1 << p);
  for (size_t k = 0; k < w.size(); ++k) {
    const double v = w[k] * mult;
    a.weight[k] = int16_t(v < 0 ? int(-0.5 + v) : int(0.5 + v));
  }
  return a;
}

}  // namespace

RgbImage resize_bicubic_torch_aa(const RgbImage& in, int w, int h) {
  if (w == in.w && h == in.h) return in;
  const AxisWeights ax = torch_axis_weights(in.w, w), ay = torch_axis_weights(in.h, h);
  auto clamp8 = [](int v) { return uint8_t(std::min(std::max(v, 0), 255)); };
  RgbImage mid;  // horizontal pass: in.h rows of w pixels
  mid.w = w;
  mid.h = in.h;
  mid.px.resize(size_t(w) * in.h * 3);
  for (int y = 0; y < in.h; ++y)
    for (int x = 0; x < w; ++x) {
      const int16_t* wt = &ax.weight[size_t(x) * ax.max_size];
      const uint8_t* src = &in.px[(size_t(y) * in.w + size_t(ax.start[size_t(x)])) * 3];
      for (int c = 0; c < 3; ++c) {
        int acc = 1 << (ax.precision - 1);
        for (int j = 0; j < ax.size[size_t(x)]; ++j) acc += int(src[j * 3 + c]) * int(wt[j]);
        mid.px[(size_t(y) * w + x) * 3 + size_t(c)] = clamp8(acc >> ax.precision);
      }
    }
  RgbImage out;
  out.w = w;
  out.h = h;
  out.px.resize(size_t(w) * h * 3);
  for (int y = 0; y < h; ++y) {
    const int16_t* wt = &ay.weight[size_t(y) * ay.max_size];
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c) {
        int acc = 1 << (ay.precision - 1);
        for (int j = 0; j < ay.size[size_t(y)]; ++j)
          acc += int(mid.px[(size_t(ay.start[size_t(y)] + j) * w + x) * 3 + size_t(c)]) * int(wt[j]);
        out.px[(size_t(y) * w + x) * 3 + size_t(c)] = clamp8(acc >> ay.precision);
      }
  }
  return out;
}

std::pair<int, int> hy4_smart_resize(int height, int width, const Hy4VisionConfig& cfg) {
  const int factor = cfg.patch * cfg.merge;
  if (height <= 0 || width <= 0) throw ImageError("image: empty");
  if (double(std::max(height, width)) / double(std::min(height, width)) > 200.0)
    throw ImageError("image: aspect ratio above 200");
  // Python round() is half-to-even; nearbyint under the default rounding mode is the same.
  long h_bar = long(std::nearbyint(double(height) / factor)) * factor;
  long w_bar = long(std::nearbyint(double(width) / factor)) * factor;
  if (h_bar * w_bar > cfg.max_pixels) {
    const double beta = std::sqrt(double(height) * double(width) / double(cfg.max_pixels));
    h_bar = std::max<long>(factor, long(std::floor(double(height) / beta / factor)) * factor);
    w_bar = std::max<long>(factor, long(std::floor(double(width) / beta / factor)) * factor);
  } else if (h_bar * w_bar < cfg.min_pixels) {
    const double beta = std::sqrt(double(cfg.min_pixels) / (double(height) * double(width)));
    h_bar = long(std::ceil(double(height) * beta / factor)) * factor;
    w_bar = long(std::ceil(double(width) * beta / factor)) * factor;
  }
  // vLLM's guards after the same branches.
  h_bar = std::max<long>(h_bar, factor);
  w_bar = std::max<long>(w_bar, factor);
  if (h_bar * w_bar > cfg.max_pixels) throw ImageError("image: resized size above max_pixels");
  return {int(h_bar), int(w_bar)};
}

RgbImage hy4_resize(const RgbImage& img, const Hy4VisionConfig& cfg) {
  const auto [h, w] = hy4_smart_resize(img.h, img.w, cfg);
  return resize_bicubic_torch_aa(img, w, h);
}

Hy4Patches hy4_preprocess(const RgbImage& img, const Hy4VisionConfig& cfg) {
  const RgbImage r = hy4_resize(img, cfg);
  const int p = cfg.patch;
  Hy4Patches out;
  out.grid_h = r.h / p;
  out.grid_w = r.w / p;
  // tvF.normalize(x.float(), mean * 255, std * 255): (x - 127.5f) / 127.5f in fp32, to bf16 (nearest even).
  const float mean = cfg.mean * 255.0f, stddev = cfg.stddev * 255.0f;
  uint16_t lut[256];
  for (int v = 0; v < 256; ++v) {
    const float x = (float(v) - mean) / stddev;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    lut[v] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  out.data.resize(size_t(out.grid_h) * out.grid_w * 3 * p * p);
  size_t o = 0;
  for (int gy = 0; gy < out.grid_h; ++gy)
    for (int gx = 0; gx < out.grid_w; ++gx)
      for (int c = 0; c < 3; ++c)
        for (int py = 0; py < p; ++py)
          for (int px = 0; px < p; ++px)
            out.data[o++] = lut[r.px[(size_t(gy * p + py) * r.w + size_t(gx * p + px)) * 3 + size_t(c)]];
  return out;
}

std::vector<Hy4ImageInput> hy4_expand_images(std::vector<int32_t>& ids, int32_t pad_token,
                                             const std::vector<std::string>& urls, const Hy4VisionConfig& cfg) {
  const size_t n = size_t(std::count(ids.begin(), ids.end(), pad_token));
  if (n != urls.size())
    throw ImageError("found " + std::to_string(n) + " image pads but got " + std::to_string(urls.size()) + " images");
  std::vector<Hy4ImageInput> out;
  if (n == 0) return out;
  std::vector<int32_t> expanded;
  size_t next = 0;
  for (const int32_t t : ids) {
    if (t != pad_token) {
      expanded.push_back(t);
      continue;
    }
    const std::vector<uint8_t> bytes = image_bytes_from_url(urls[next++]);
    Hy4ImageInput in;
    uint64_t h = 1469598103934665603ull;
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    in.hash = h;
    in.patches = hy4_preprocess(decode_image(bytes), cfg);
    in.start = int(expanded.size());
    in.rows = in.patches.grid_h / cfg.merge;
    in.cols = in.patches.grid_w / cfg.merge + 1;  // one newline slot per merged row
    in.tokens = in.rows * in.cols;
    expanded.insert(expanded.end(), size_t(in.tokens), pad_token);
    out.push_back(std::move(in));
  }
  ids = std::move(expanded);
  return out;
}

}  // namespace unholy::vision

// ---- NemoChonk Nano ----------------------------------------------------------------------------------------------

namespace unholy::vision {

namespace {

// Orientation (TIFF tag 0x0112 in IFD0) of an EXIF block (with or without its "Exif\0\0" prefix), 0 when absent.
int exif_orientation(std::span<const uint8_t> e) {
  if (e.size() >= 6 && std::memcmp(e.data(), "Exif\0\0", 6) == 0) e = e.subspan(6);
  if (e.size() < 8) return 0;
  const bool le = e[0] == 'I' && e[1] == 'I';
  if (!le && !(e[0] == 'M' && e[1] == 'M')) return 0;
  const auto u16 = [&](size_t o) -> uint32_t {
    return o + 2 > e.size() ? 0u : le ? uint32_t(e[o] | e[o + 1] << 8) : uint32_t(e[o] << 8 | e[o + 1]);
  };
  const auto u32 = [&](size_t o) -> uint32_t {
    return o + 4 > e.size() ? 0u : le ? (u16(o) | u16(o + 2) << 16) : (u16(o) << 16 | u16(o + 2));
  };
  const size_t ifd = u32(4);
  if (ifd + 2 > e.size()) return 0;
  const uint32_t n = u16(ifd);
  for (uint32_t i = 0; i < n; ++i) {
    const size_t at = ifd + 2 + size_t(i) * 12;
    if (at + 12 > e.size()) break;
    if (u16(at) != 0x0112) continue;
    const uint32_t type = u16(at + 2);
    if (type == 3) return int(u16(at + 8));  // SHORT, inline
    if (type == 4) return int(u32(at + 8));  // LONG
    return 0;
  }
  return 0;
}

// Pillow's XMP fallback: tiff:Orientation(="|>)([0-9]).
int xmp_orientation(std::string_view x) {
  for (size_t p = x.find("tiff:Orientation"); p != std::string_view::npos; p = x.find("tiff:Orientation", p + 1)) {
    size_t q = p + 16;
    if (q < x.size() && x[q] == '>') ++q;
    else if (q + 1 < x.size() && x[q] == '=' && x[q + 1] == '"') q += 2;
    else continue;
    if (q < x.size() && x[q] >= '0' && x[q] <= '9') return x[q] - '0';
  }
  return 0;
}

// The orientation Pillow's getexif() reports for these bytes (1 when none).
int image_orientation(std::span<const uint8_t> b) {
  std::span<const uint8_t> exif;
  std::string_view xmp, png_xmp;
  bool have_exif = false;
  if (b.size() >= 4 && b[0] == 0xff && b[1] == 0xd8) {  // JPEG: APPn segments up to SOS
    size_t p = 2;
    while (p + 4 <= b.size()) {
      if (b[p] != 0xff) break;
      const uint8_t m = b[p + 1];
      if (m == 0xff) { ++p; continue; }
      if (m == 0xd8 || m == 0x01 || (m >= 0xd0 && m <= 0xd7)) { p += 2; continue; }
      if (m == 0xda || m == 0xd9) break;
      const size_t len = size_t(b[p + 2]) << 8 | b[p + 3];
      if (len < 2 || p + 2 + len > b.size()) break;
      const std::span<const uint8_t> s = b.subspan(p + 4, len - 2);
      if (m == 0xe1) {
        static constexpr char kXmp[] = "http://ns.adobe.com/xap/1.0/";
        if (s.size() >= 6 && std::memcmp(s.data(), "Exif\0\0", 6) == 0) {
          if (!have_exif) exif = s, have_exif = true;
        } else if (s.size() >= sizeof(kXmp) && std::memcmp(s.data(), kXmp, sizeof(kXmp)) == 0) {
          xmp = std::string_view(reinterpret_cast<const char*>(s.data()) + sizeof(kXmp), s.size() - sizeof(kXmp));
        }
      }
      p += 2 + len;
    }
  } else if (b.size() >= 8 && std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) == 0) {  // PNG chunks
    size_t p = 8;
    while (p + 12 <= b.size()) {
      const size_t len = size_t(b[p]) << 24 | size_t(b[p + 1]) << 16 | size_t(b[p + 2]) << 8 | b[p + 3];
      if (p + 12 + len > b.size()) break;
      const std::string_view type(reinterpret_cast<const char*>(b.data()) + p + 4, 4);
      const std::span<const uint8_t> s = b.subspan(p + 8, len);
      if (type == "eXIf") exif = s, have_exif = true;
      else if (type == "iTXt") {  // keyword \0 flag method lang \0 translated \0 text (uncompressed only)
        const std::string_view t(reinterpret_cast<const char*>(s.data()), s.size());
        const size_t k = t.find('\0');
        if (k != std::string_view::npos && t.substr(0, k) == "XML:com.adobe.xmp" && k + 2 < t.size() && t[k + 1] == 0) {
          const size_t l = t.find('\0', k + 3), tr = l == std::string_view::npos ? l : t.find('\0', l + 1);
          if (tr != std::string_view::npos) png_xmp = t.substr(tr + 1);
        }
      }
      if (type == "IEND") break;
      p += 12 + len;
    }
  } else if (b.size() >= 12 && std::memcmp(b.data(), "RIFF", 4) == 0 && std::memcmp(b.data() + 8, "WEBP", 4) == 0) {
    size_t p = 12;
    while (p + 8 <= b.size()) {
      const size_t len = size_t(b[p + 4]) | size_t(b[p + 5]) << 8 | size_t(b[p + 6]) << 16 | size_t(b[p + 7]) << 24;
      if (p + 8 + len > b.size()) break;
      const std::string_view type(reinterpret_cast<const char*>(b.data()) + p, 4);
      const std::span<const uint8_t> s = b.subspan(p + 8, len);
      if (type == "EXIF") exif = s, have_exif = true;
      else if (type == "XMP ") xmp = std::string_view(reinterpret_cast<const char*>(s.data()), s.size());
      p += 8 + len + (len & 1);
    }
  }
  int o = have_exif ? exif_orientation(exif) : 0;
  if (o == 0) o = !png_xmp.empty() ? xmp_orientation(png_xmp) : !xmp.empty() ? xmp_orientation(xmp) : 0;
  return o == 0 ? 1 : o;
}

// 8-bit RGBA, rows top to bottom; `alpha`: the image carries transparency in PIL's sense.
struct RgbaImage {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // [h][w][4]
  bool alpha = false;
};

RgbaImage rgba_of(const RgbImage& in) {
  RgbaImage o{in.w, in.h, std::vector<uint8_t>(size_t(in.w) * in.h * 4), false};
  for (size_t i = 0; i < size_t(in.w) * in.h; ++i) {
    std::memcpy(&o.px[i * 4], &in.px[i * 3], 3);
    o.px[i * 4 + 3] = 255;
  }
  return o;
}

// PNG with its transparency: alpha channels kept (16-bit: the high byte), palette / grey / RGB tRNS expanded to alpha
// (as PIL's convert("RGBA") of a P / L / RGB image with "transparency"). 16-bit grey without alpha keeps
// decode_png's I;16 clip.
RgbaImage decode_png_rgba(std::span<const uint8_t> b) {
  png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!p) throw ImageError("png: cannot initialise the decoder");
  png_infop info = png_create_info_struct(p);
  RgbaImage img;
  PngRead src{b, 0};
  std::vector<uint8_t> rows;
  if (setjmp(png_jmpbuf(p))) {
    png_destroy_read_struct(&p, &info, nullptr);
    throw ImageError("png: corrupt image");
  }
  png_set_read_fn(p, &src, [](png_structp ps, png_bytep out, png_size_t n) {
    auto* s = static_cast<PngRead*>(png_get_io_ptr(ps));
    if (s->off + n > s->b.size()) png_error(ps, "truncated");
    std::memcpy(out, s->b.data() + s->off, n);
    s->off += n;
  });
  png_read_info(p, info);
  const int ct = png_get_color_type(p, info), depth = png_get_bit_depth(p, info);
  const bool trns = png_get_valid(p, info, PNG_INFO_tRNS) != 0;
  img.w = int(png_get_image_width(p, info));
  img.h = int(png_get_image_height(p, info));
  img.alpha = (ct & PNG_COLOR_MASK_ALPHA) != 0 || trns;
  if (!img.alpha) {
    png_destroy_read_struct(&p, &info, nullptr);
    return rgba_of(decode_png(b));
  }
  if (depth == 16) png_set_strip_16(p);
  if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(p);
  if ((ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) && depth < 8) png_set_expand_gray_1_2_4_to_8(p);
  if (trns) png_set_tRNS_to_alpha(p);
  if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(p);
  png_set_interlace_handling(p);
  png_read_update_info(p, info);
  const size_t stride = png_get_rowbytes(p, info);
  if (png_get_channels(p, info) != 4) {
    png_destroy_read_struct(&p, &info, nullptr);
    throw ImageError("png: unexpected channel layout");
  }
  rows.resize(stride * size_t(img.h));
  std::vector<png_bytep> ptrs(size_t(img.h));
  for (int y = 0; y < img.h; ++y) ptrs[size_t(y)] = rows.data() + size_t(y) * stride;
  png_read_image(p, ptrs.data());
  png_read_end(p, nullptr);
  png_destroy_read_struct(&p, &info, nullptr);
  img.px.resize(size_t(img.w) * img.h * 4);
  for (int y = 0; y < img.h; ++y)
    std::memcpy(&img.px[size_t(y) * img.w * 4], rows.data() + size_t(y) * stride, size_t(img.w) * 4);
  return img;
}

RgbaImage decode_webp_rgba(std::span<const uint8_t> b) {
  WebPBitstreamFeatures f;
  if (WebPGetFeatures(b.data(), b.size(), &f) != VP8_STATUS_OK) throw ImageError("webp: cannot decode");
  int w = 0, h = 0;
  uint8_t* rgba = WebPDecodeRGBA(b.data(), b.size(), &w, &h);
  if (!rgba) throw ImageError("webp: cannot decode");
  RgbaImage img{w, h, std::vector<uint8_t>(rgba, rgba + size_t(w) * h * 4), f.has_alpha != 0};
  WebPFree(rgba);
  return img;
}

// Image.transpose for Pillow's exif_transpose methods.
RgbaImage orient(const RgbaImage& in, int o) {
  if (o < 2 || o > 8) return in;
  const bool swap = o >= 5;
  RgbaImage out{swap ? in.h : in.w, swap ? in.w : in.h, std::vector<uint8_t>(in.px.size()), in.alpha};
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x) {
      int sx = x, sy = y;
      switch (o) {
        case 2: sx = in.w - 1 - x; break;                       // FLIP_LEFT_RIGHT
        case 3: sx = in.w - 1 - x, sy = in.h - 1 - y; break;    // ROTATE_180
        case 4: sy = in.h - 1 - y; break;                       // FLIP_TOP_BOTTOM
        case 5: sx = y, sy = x; break;                          // TRANSPOSE
        case 6: sx = y, sy = in.h - 1 - x; break;               // ROTATE_270 (90 clockwise)
        case 7: sx = in.w - 1 - y, sy = in.h - 1 - x; break;    // TRANSVERSE
        case 8: sx = in.w - 1 - y, sy = x; break;               // ROTATE_90 (counter-clockwise)
      }
      std::memcpy(&out.px[(size_t(y) * out.w + x) * 4], &in.px[(size_t(sy) * in.w + sx) * 4], 4);
    }
  return out;
}

}  // namespace

RgbImage decode_image_oriented(std::span<const uint8_t> b) {
  RgbaImage im;
  if (b.size() >= 3 && b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff) im = rgba_of(decode_jpeg(b));
  else if (b.size() >= 8 && std::memcmp(b.data(), "\x89PNG\r\n\x1a\n", 8) == 0) im = decode_png_rgba(b);
  else if (b.size() >= 12 && std::memcmp(b.data(), "RIFF", 4) == 0 && std::memcmp(b.data() + 8, "WEBP", 4) == 0)
    im = decode_webp_rgba(b);
  else throw ImageError("unsupported image format (JPEG, PNG and WebP are)");
  im = orient(im, image_orientation(b));
  RgbImage out{im.w, im.h, std::vector<uint8_t>(size_t(im.w) * im.h * 3)};
  for (size_t i = 0; i < size_t(im.w) * im.h; ++i)
    for (int c = 0; c < 3; ++c) {
      const uint32_t v = im.px[i * 4 + size_t(c)];
      if (!im.alpha) {
        out.px[i * 3 + size_t(c)] = uint8_t(v);
        continue;
      }
      const uint32_t a = im.px[i * 4 + 3], t = 255u * (255u - a) + v * a + 128u;  // BLEND(a, 255, v): DIV255
      out.px[i * 3 + size_t(c)] = uint8_t(((t >> 8) + t) >> 8);
    }
  return out;
}

std::vector<float> resize_area_cv(const std::vector<float>& in, int sw, int sh, int dw, int dh) {
#pragma clang fp contract(off)
  constexpr int cn = 3;
  if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || in.size() != size_t(sw) * sh * cn)
    throw ImageError("resize: bad sizes");
  if (dw == sw && dh == sh) return in;
  std::vector<float> out(size_t(dw) * dh * cn, 0.0f);
  const double inv_x = double(dw) / sw, inv_y = double(dh) / sh;
  const double scale_x = 1. / inv_x, scale_y = 1. / inv_y;
  const int ix = int(std::nearbyint(scale_x)), iy = int(std::nearbyint(scale_y));
  const bool fast = std::abs(scale_x - ix) < DBL_EPSILON && std::abs(scale_y - iy) < DBL_EPSILON;
  const size_t sstep = size_t(sw) * cn, dstep = size_t(dw) * cn;
  if (scale_x >= 1 && scale_y >= 1 && fast) {  // resizeAreaFast_<float> (no vector path for 3 channels)
    const int area = ix * iy;
    const float scale = 1.f / float(area);
    std::vector<size_t> ofs(static_cast<size_t>(area));
    for (int sy = 0, k = 0; sy < iy; ++sy)
      for (int sx = 0; sx < ix; ++sx) ofs[size_t(k++)] = size_t(sy) * sstep + size_t(sx) * cn;
    const int dwidth1 = (sw / ix) * cn, width = dw * cn;
    for (int dy = 0; dy < dh; ++dy) {
      float* D = &out[size_t(dy) * dstep];
      const int sy0 = dy * iy;
      if (sy0 >= sh) continue;  // zeros
      const int w = sy0 + iy <= sh ? dwidth1 : 0;
      int dx = 0;
      for (; dx < w; ++dx) {
        const float* S = &in[size_t(sy0) * sstep + size_t(ix) * size_t(dx - dx % cn) + size_t(dx % cn)];
        float sum = 0;
        int k = 0;
        for (; k <= area - 4; k += 4) sum += S[ofs[size_t(k)]] + S[ofs[size_t(k) + 1]] + S[ofs[size_t(k) + 2]] + S[ofs[size_t(k) + 3]];
        for (; k < area; ++k) sum += S[ofs[size_t(k)]];
        D[dx] = sum * scale;
      }
      for (; dx < width; ++dx) {
        float sum = 0;
        int count = 0;
        const int sx0 = ix * (dx - dx % cn) + dx % cn;
        for (int sy = 0; sy < iy && sy0 + sy < sh; ++sy) {
          const float* S = &in[size_t(sy0 + sy) * sstep + size_t(sx0)];
          for (int sx = 0; sx < ix * cn && sx0 + sx < sw * cn; sx += cn) sum += S[sx], ++count;
        }
        D[dx] = sum / float(count);
      }
    }
    return out;
  }
  if (scale_x >= 1 && scale_y >= 1) {  // resizeArea_<float, float> with computeResizeAreaTab's weights
    struct Tab {
      int si, di;
      float alpha;
    };
    const auto tab_of = [](int ssize, int dsize, int c, double scale) {
      std::vector<Tab> t;
      for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale, cell = std::min(scale, ssize - fsx1);
        int sx1 = int(std::ceil(fsx1)), sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) t.push_back({(sx1 - 1) * c, dx * c, float((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) t.push_back({sx * c, dx * c, float(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3) t.push_back({sx2 * c, dx * c, float(std::min(std::min(fsx2 - sx2, 1.), cell) / cell)});
      }
      return t;
    };
    const std::vector<Tab> xt = tab_of(sw, dw, cn, scale_x), yt = tab_of(sh, dh, 1, scale_y);
    std::vector<float> buf(dstep), sum(dstep);
    int cur = -1;
    for (const Tab& y : yt) {
      const float* S = &in[size_t(y.si) * sstep];
      std::fill(buf.begin(), buf.end(), 0.0f);
      for (const Tab& x : xt) {
        const float t0 = buf[size_t(x.di)] + S[x.si] * x.alpha;
        const float t1 = buf[size_t(x.di) + 1] + S[x.si + 1] * x.alpha;
        const float t2 = buf[size_t(x.di) + 2] + S[x.si + 2] * x.alpha;
        buf[size_t(x.di)] = t0, buf[size_t(x.di) + 1] = t1, buf[size_t(x.di) + 2] = t2;
      }
      if (y.di != cur) {
        if (cur >= 0) std::copy(sum.begin(), sum.end(), out.begin() + std::ptrdiff_t(size_t(cur) * dstep));
        for (size_t i = 0; i < dstep; ++i) sum[i] = y.alpha * buf[i];
        cur = y.di;
      } else {
        for (size_t i = 0; i < dstep; ++i) sum[i] += y.alpha * buf[i];
      }
    }
    if (cur >= 0) std::copy(sum.begin(), sum.end(), out.begin() + std::ptrdiff_t(size_t(cur) * dstep));
    return out;
  }
  // The area-mode bilinear (cv::hal::resize, interpolation INTER_AREA with a side growing).
  std::vector<int> xofs(static_cast<size_t>(dw)), yofs(static_cast<size_t>(dh));
  std::vector<float> ax(static_cast<size_t>(dw) * 2), by(static_cast<size_t>(dh) * 2);
  int xmax = dw;
  for (int dx = 0; dx < dw; ++dx) {
    int sx = int(std::floor(dx * scale_x));
    float fx = float((dx + 1) - (sx + 1) * inv_x);
    fx = fx <= 0 ? 0.f : fx - std::floor(fx);
    if (sx + 1 >= sw) {
      xmax = std::min(xmax, dx);
      if (sx >= sw - 1) fx = 0, sx = sw - 1;
    }
    xofs[size_t(dx)] = sx;
    ax[size_t(dx) * 2] = 1.f - fx;
    ax[size_t(dx) * 2 + 1] = fx;
  }
  for (int dy = 0; dy < dh; ++dy) {
    const int sy = int(std::floor(dy * scale_y));
    float fy = float((dy + 1) - (sy + 1) * inv_y);
    fy = fy <= 0 ? 0.f : fy - std::floor(fy);
    yofs[size_t(dy)] = sy;
    by[size_t(dy) * 2] = 1.f - fy;
    by[size_t(dy) * 2 + 1] = fy;
  }
  const auto hrow = [&](int sy, std::vector<float>& d) {  // HResizeLinear<float>
    const float* S = &in[size_t(sy) * sstep];
    for (int dx = 0; dx < dw; ++dx)
      for (int c = 0; c < cn; ++c) {
        const size_t e = size_t(dx) * cn + size_t(c), s = size_t(xofs[size_t(dx)]) * cn + size_t(c);
        d[e] = dx < xmax ? S[s] * ax[size_t(dx) * 2] + S[s + cn] * ax[size_t(dx) * 2 + 1] : S[s];
      }
  };
  std::vector<float> r0(dstep), r1(dstep);
  int have0 = -1, have1 = -1;
  for (int dy = 0; dy < dh; ++dy) {
    const int s0 = std::clamp(yofs[size_t(dy)], 0, sh - 1), s1 = std::clamp(yofs[size_t(dy)] + 1, 0, sh - 1);
    if (have0 != s0) {
      if (have1 == s0) r0 = r1;
      else hrow(s0, r0);
      have0 = s0;
    }
    if (have1 != s1) {
      hrow(s1, r1);
      have1 = s1;
    }
    const float b0 = by[size_t(dy) * 2], b1 = by[size_t(dy) * 2 + 1];
    float* D = &out[size_t(dy) * dstep];
    for (size_t x = 0; x < dstep; ++x) D[x] = r0[x] * b0 + r1[x] * b1;
  }
  return out;
}

NemoChonkPixels nemochonk_preprocess(const RgbImage& img, const NemoChonkVisionConfig& cfg) {
#pragma clang fp contract(off)
  if (img.w <= 0 || img.h <= 0) throw ImageError("empty image");
  double w = img.w, h = img.h;
  const double ratio = std::max(h / cfg.max_size, w / cfg.max_size);
  if (ratio > 1) {
    w = std::max(std::nearbyint(w / ratio), 1.0);
    h = std::max(std::nearbyint(h / ratio), 1.0);
  }
  const int cell = cfg.patch * cfg.merge;
  NemoChonkPixels o;
  o.w_tokens = (int(w) - 1) / cell + 1;
  o.h_tokens = (int(h) - 1) / cell + 1;
  o.width = o.w_tokens * cell;
  o.height = o.h_tokens * cell;
  o.grid_w = o.width / cfg.patch;
  o.grid_h = o.height / cfg.patch;
  std::vector<float> f(img.px.size());
  for (size_t i = 0; i < f.size(); ++i) f[i] = float(img.px[i]);
  const std::vector<float> r = resize_area_cv(f, img.w, img.h, o.width, o.height);
  static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  static constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const size_t plane = size_t(o.width) * o.height;
  o.pixels.resize(plane * 3);
  for (size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c) {
      float v = r[i * 3 + size_t(c)] / 255.0f;
      v -= kMean[c];
      v /= kStd[c];
      o.pixels[size_t(c) * plane + i] = v;
    }
  const int P = cfg.patch;
  o.patches.resize(size_t(o.grid_h) * o.grid_w * 3 * P * P);
  for (int gy = 0; gy < o.grid_h; ++gy)
    for (int gx = 0; gx < o.grid_w; ++gx) {
      uint16_t* d = &o.patches[(size_t(gy) * o.grid_w + gx) * 3 * P * P];
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < P; ++i)
          for (int j = 0; j < P; ++j) {
            uint32_t u;
            const float v = o.pixels[size_t(c) * plane + size_t(gy * P + i) * o.width + size_t(gx * P + j)];
            std::memcpy(&u, &v, 4);
            *d++ = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
          }
    }
  return o;
}

std::vector<NemoChonkImageInput> nemochonk_expand_images(std::vector<int32_t>& ids, int32_t img, int32_t img_break,
                                                         int32_t img_end, const std::vector<std::string>& urls,
                                                         const NemoChonkVisionConfig& cfg) {
  const size_t n = size_t(std::count(ids.begin(), ids.end(), img));
  if (n != urls.size())
    throw ImageError("found " + std::to_string(n) + " image tokens but got " + std::to_string(urls.size()) + " images");
  std::vector<NemoChonkImageInput> out;
  if (n == 0) return out;
  std::vector<int32_t> expanded;
  size_t next = 0;
  for (const int32_t t : ids) {
    if (t != img) {
      expanded.push_back(t);
      continue;
    }
    const std::vector<uint8_t> bytes = image_bytes_from_url(urls[next++]);
    NemoChonkImageInput in;
    uint64_t h = 1469598103934665603ull;
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    in.hash = h;
    in.pixels = nemochonk_preprocess(decode_image_oriented(bytes), cfg);
    in.start = int(expanded.size());
    for (int r = 0; r < in.pixels.h_tokens; ++r) {
      expanded.insert(expanded.end(), size_t(in.pixels.w_tokens), img);
      expanded.push_back(r + 1 < in.pixels.h_tokens ? img_break : img_end);
    }
    in.tokens = int(expanded.size()) - in.start;
    out.push_back(std::move(in));
  }
  ids = std::move(expanded);
  return out;
}

}  // namespace unholy::vision
