// Changed by khr0za.
// arch nemochonk's image processor against mistral-common 1.13.1 (cv2.resize, INTER_CUBIC): the grids, the pixels of one image.
#include <cmath>
#include <cstdio>
#include <vector>

#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/kernels/pack.hpp"

using namespace xenithium::arch::nemochonk;

int main() {
  VisionConfig vc;
  vc.hidden = 2048, vc.heads = 16, vc.max_side = 1540;
  int fails = 0;
  constexpr int64_t kAny = int64_t{1540} * 1540;
  constexpr int grids[][4] = {{1, 1, 1, 1}, {28, 28, 1, 1}, {29, 28, 2, 1}, {1280, 800, 46, 29}, {1920, 1200, 55, 35}, {2560, 1440, 55, 31},
                              {1540, 1540, 55, 55}, {1541, 1540, 55, 55}, {800, 3000, 15, 55}, {5, 9000, 1, 55}, {3024, 1964, 55, 36}, {390, 844, 14, 31}};
  for (const auto &c : grids) {
    const ImageGrid g = image_grid(vc, c[0], c[1], kAny);
    if (g.w != c[2] || g.h != c[3]) ++fails, std::printf("[FAIL] %d x %d: %d x %d cells, not %d x %d\n", c[0], c[1], g.w, g.h, c[2], c[3]);
  }
  for (const int64_t cap : {int64_t{262144}, int64_t{1048576}, kAny})
    for (int w = 1; w < 4000; w += 97)
      for (int h = 1; h < 4000; h += 89)
        if (image_grid(vc, w, h, cap).cells() * 4 > max_patches(vc, cap)) ++fails, std::printf("[FAIL] %d x %d is larger than max_patches\n", w, h);

  xenithium::util::Image img;
  img.w = 45, img.h = 30;
  img.rgb.resize(static_cast<size_t>(img.w) * img.h * 3);
  for (int y = 0, i = 0; y < img.h; ++y)
    for (int x = 0; x < img.w; ++x)
      for (int c = 0; c < 3; ++c) img.rgb[static_cast<size_t>(i++)] = static_cast<uint8_t>(x * 37 + y * 91 + c * 53 + x * y);
  const std::vector<uint16_t> p = image_patches(vc, img, image_grid(vc, img.w, img.h, kAny));
  constexpr float want[] = {-1.960900f, -1.019149f, -0.174343f, 0.581490f,  -0.014422f, 1.640303f, 1.071418f,  1.772039f, -0.565373f, 0.643312f, 0.652992f,
                            0.843975f,  0.747271f,  -1.552163f, 1.470000f,  -1.162089f, -1.801794f, 1.144443f, -1.376866f, 0.288171f,  0.169798f, 0.284906f,
                            -0.225401f, 0.228661f,  0.417186f,  0.346346f,  1.017292f,  -0.575652f, 0.383148f, -0.588816f, -0.700882f, 1.102208f, -0.967872f,
                            1.792976f,  -0.301090f, 1.256237f,  -0.792435f, 0.593748f,  -0.528583f, -1.693575f, -0.262809f, 0.090111f};
  if (p.size() != 9408) return std::printf("[FAIL] %zu patch values, not 9408\n", p.size()), 1;
  for (size_t i = 0; i < std::size(want); ++i)
    if (const float got = xenithium::kernels::bf16_value(p[i * 229]); std::fabs(got - want[i]) > 0.0045f) ++fails, std::printf("[FAIL] value %zu: %f, not %f\n", i * 229, got, want[i]);
  std::printf("nemochonk image: %d failed\n", fails);
  return fails ? 1 : 0;
}
