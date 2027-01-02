// nfsmw - deko3d renderer: each draw of the ring. See nfsmw_dk_render.h.
//
// The decisions are the Vulkan backend's (nfsmw_nativo_dibujos.cpp, Dibujar), ported as they are and in the same
// order: what can be skipped, the depth bias, the indices and the vertex ranges, the textures of each sampler, the
// constants, the framing and the specialization bits. The recording is deko3d's own: no pipeline is looked up or
// created. The shaders are bound when they change, each block of state (rasterizer, blending, color mask, depth and
// stencil, vertex input, viewport, scissor) is emitted only when it differs from what this command list last got,
// textures are bound as handles, and the three constant blocks are uniform buffers in the upload ring.
//
// Shaders: one DKSH per (library shader, specialization value masked to the bits it reads, and for a vertex shader
// the interpolators its pixel shader reads), from the DKSH cache (rex/ui/deko3d/cache_dksh.h). A vertex shader variant
// that is not there yet draws with the one that keeps every interpolator, while the exact one compiles on the
// worker; anything else missing is compiled on the spot and added to the cache, which is saved on the SD card.

#include <rex/x360/deko/settings.h>
#include <rex/xenos/register.h>
#include <rex/x360/deko/log.h>
#include <rex/memory/endian.h>

// Inlined (same values as the library): the per-draw keys hash a few dozen bytes each, where an out-of-line call
// costs more than the hash (see geometria.cpp).
#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <format>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <rex/ui/deko3d/compilador.h>
#include <rex/ui/deko3d/glsl.h>
#include <rex/x360/deko/export_cpu.h>
#include <rex/x360/deko/render.h>
#include <rex/x360/shader_entry.h>
#include <rex/x360/xenos.h>

// The rexglue log folder, ending in '/' (switch_crash_hooks.c).
extern "C" const char* RexSwitchLogDir(void);
// The glow's bright pass variants (nfsmw_resplandor_cielo), made from the game's shader by tools/switch/dk_resplandor.py
// and not distributed. Without them the setting keeps the game's shader, as in the Vulkan build.

// Defined in nfsmw_dk_destinos.cpp (the game hooks read them too).

namespace rex::x360 {
namespace {

namespace xenos = rex::xenos;

constexpr uint32_t kSpecInvTamanoTex = uint32_t(1) << 9;
constexpr uint32_t kSpecPcfBarato = uint32_t(1) << 15;
constexpr uint32_t kSpecFuncionAlfaDesplazamiento = 16;
// SPEC_CONSTANT_SIN_DESENFOQUE (shader_common.h): the final composite without its radial blur.
constexpr uint32_t kSpecSinDesenfoque = uint32_t(1) << 19;
// The containers the Vulkan backend singles out by fingerprint: the race's final composite (p_000139) and the
// glow's bright pass (p_000094).
constexpr uint64_t kHuellaComposicion = 0x19C0C358044A29BFull;
constexpr uint64_t kHuellaBrightPass = 0xE849A9F6D3323B87ull;
// Pixel shader variants (ShaderDe's variante_ps, in the DKSH cache key): the GLSL with
// layout(early_fragment_tests) (the Vulkan path's kSpecZTemprana, which patches the SPIR-V), and the bright pass
// replaced by its natural or soft variant.
// nfsmw_nativo_cielo_aplazado: the sky's pixel shader (the only one whose constant table names CloudIntensity and
// SkyAlphaTag), the dome's index count (160 triangles) and the frames the guard watches.
constexpr uint64_t kHuellaCielo = 0x28AA3CDAC6C19705ull;
constexpr uint32_t kIndicesDomoCielo = 480;
constexpr uint64_t kCieloFotogramasPrueba = 90;
// SPEC_CONSTANT_SOMBRA_MINIMO (shader_common.h): tfetch2DSombraMin takes the minimum with its pair (binding 16 + R).
constexpr uint32_t kSpecSombraMinimo = uint32_t(1) << 23;
constexpr uint32_t kLadoSombrasDibujos = 1600;  // a depth-only target this wide is the shadow map
constexpr uint16_t kSwizzleParejaSombra = 0;    // kSwizzleRRRR (nfsmw_dk_texturas.cpp): depth in every channel
constexpr uint32_t kVarianteZTemprana = 1;
// A translated pixel shader that takes the size of its textures from the shared block (UseSentSizes).
constexpr uint32_t kVariantSizes = 1u << 16;
// A translated pixel shader with the game's booleans in the code instead of read for every pixel: the values of those it
// uses, from the lowest, in the bits from kBooleanShift (BakeBooleans). Less code and fewer registers, the same image.
constexpr uint32_t kVariantBooleans = 1u << 17;
constexpr uint32_t kBooleanShift = 18;
constexpr uint32_t kMaxBooleans = 32 - kBooleanShift;
constexpr uint32_t kWithoutBooleans = kVariantBooleans - 1;  // the rest of a variant
constexpr uint32_t kVarianteResplandorNatural = 2;
constexpr uint32_t kVarianteResplandorSuave = 4;
constexpr uint32_t kPalabraInvTamano = 90;
// Words 128-159 (bytes 512-639): per texture slot, the sign mode of each output channel (bits 0-7, two bits each, after
// the fetch constant's swizzle: 1 signed, 2 biased; 0 and gamma read as they are) and the width of the components the
// signed mode reinterprets (bits 8-9: 1 = 8-bit, 2 = 16-bit, 0 = none). The prelude's tfetch applies them. Bits 10-15:
// the fetch constant's exp_adjust, applied by the code GlslDeTraductor adds for the slots that have one.
constexpr uint32_t kPalabraSignos = 128;

// A texture slot's sign word (kPalabraSignos) from its fetch constant.
uint32_t PalabraSignos(const uint32_t* fetch) {
  const uint32_t signos = (fetch[0] >> 2) & 0xFF;  // X, Y, Z, W: 0 unsigned, 1 signed, 2 biased, 3 gamma
  const uint32_t swizzle = (fetch[3] >> 1) & 0xFFF;  // three bits per output channel: 0-3 a component, else 0 or 1
  static const bool con_exponente = rex::x360::GetDekoSettings().exponente_texturas.Get();
  const uint32_t exponente = con_exponente ? ((fetch[3] >> 13) & 0x3F) << 10 : 0;
  uint32_t modos = 0;
  for (uint32_t c = 0; c < 4; ++c) {
    const uint32_t fuente = (swizzle >> (c * 3)) & 0x7;
    if (fuente < 4) {
      const uint32_t modo = (signos >> (fuente * 2)) & 0x3;
      if (modo == 1 || modo == 2) {
        modos |= modo << (c * 2);
      }
    }
  }
  if (!modos) {
    return exponente;
  }
  const uint32_t formato = fetch[1] & 0x3F;
  const uint32_t ancho = (formato >= 27 && formato <= 32) || (formato >= 36 && formato <= 38) || formato == 57
                             ? 0u                                    // floats: nothing to reinterpret
                             : (formato >= 24 && formato <= 26) ? 2u  // 16-bit components
                                                                : 1u; // 8-bit and block formats
  return modos | (ancho << 8) | exponente;
}
// The microcode of Halo 3's vehicle glass: static light in two ways, and its cracks.
constexpr bool EsVidrio(uint64_t microcodigo) {
  return microcodigo == 0xC3D8751E73A9F1DAull || microcodigo == 0xD59EB2B45CF34C96ull || microcodigo == 0x53AEB87ABAB18BFAull;
}
constexpr uint32_t kMaxVerticesPorDibujo = uint32_t(1) << 20;

// The triangles of a patch whose edges have these divisions (1 to 16): three points each, u << 8 | v in 240ths. The patch is
// a regular grid at its largest division; the points on an edge move to that edge's own division, so two patches that
// share an edge put the same points on it. A fine patch is 768 points and a frame of water has hundreds of patches, nearly
// all with divisions seen before: each combination is made once.
const std::vector<uint16_t>& PatchTriangles(const int32_t (&division)[3]) {
  static std::array<std::vector<uint16_t>, 16 * 16 * 16> known;  // the thread that draws only
  std::vector<uint16_t>& triangles = known[size_t((division[0] - 1) * 256 + (division[1] - 1) * 16 + division[2] - 1)];
  if (!triangles.empty()) {
    return triangles;
  }
  const int32_t n = std::max({division[0], division[1], division[2]});
  const auto on_edge = [n](int32_t k, int32_t parts) {  // k of n along an edge, to the nearest of its parts, in 240ths
    const int32_t part = (2 * k * parts + n) / (2 * n);
    return (480 * part + parts) / (2 * parts);
  };
  std::array<uint16_t, 17 * 18 / 2> points;
  uint32_t total = 0;
  for (int32_t i = 0; i <= n; ++i) {
    for (int32_t j = 0; j <= i; ++j) {  // u = i - j, v = j, w = n - i
      int32_t u = (i - j) * 240 / n, v = j * 240 / n;
      if (i == j) {  // u = 0
        u = 0;
        v = on_edge(j, division[1]);
      } else if (j == 0) {  // v = 0
        u = on_edge(i, division[2]);
        v = 0;
      } else if (i == n) {  // w = 0
        v = on_edge(j, division[0]);
        u = 240 - v;
      }
      points[total++] = uint16_t(u << 8 | v);
    }
  }
  const auto point = [&points](int32_t i, int32_t j) { return points[uint32_t(i * (i + 1) / 2 + j)]; };
  // In columns four wide: the GPU keeps about 32 points, and along whole rows of a fine patch it ran the vertex shader
  // again for most of the previous row (16 divisions: 246 runs, 207 this way, for 153 points).
  triangles.reserve(size_t(n) * size_t(n) * 3);
  for (int32_t column = 0; column < n; column += 4) {
    for (int32_t i = column; i < n; ++i) {
      for (int32_t j = column; j <= std::min(i, column + 3); ++j) {
        triangles.insert(triangles.end(), {point(i, j), point(i + 1, j), point(i + 1, j + 1)});
        if (j < i) {
          triangles.insert(triangles.end(), {point(i, j), point(i + 1, j + 1), point(i, j + 1)});
        }
      }
    }
  }
  return triangles;
}

// Adaptive triangle patches as an indexed triangle list. Each patch has three factors, one an edge, in the place of its
// indices (Xenia's adaptive_triangle.hs: factor 1 is the edge u = 0, 2 the edge v = 0, 0 the edge w = 0). An index is
// patch << 16 | u << 8 | v (kSpecParche).
// The patches with a byte of `fuera` set are left out (empty: none).
void IndicesDeParches(const uint8_t* datos, uint32_t parches, xenos::Endian orden, float minimo, float maximo,
                      std::span<const uint8_t> fuera, std::vector<uint32_t>& salida) {
  constexpr size_t kMost = 16 * 16 * 3;  // indices of one patch
  size_t total = 0;
  for (uint32_t parche = 0; parche < parches; ++parche) {
    if (!fuera.empty() && fuera[parche]) {
      continue;
    }
    int32_t division[3];
    for (uint32_t i = 0; i < 3; ++i) {
      uint32_t palabra;
      std::memcpy(&palabra, datos + (parche * 3 + i) * 4, 4);
      const float factor = std::bit_cast<float>(xenos::GPUSwap(palabra, orden));
      // One more than the register's level, as Xenia; a NaN takes the minimum.
      const float nivel = (factor > minimo ? std::min(factor, maximo) : minimo) + 1.0f;
      division[i] = std::clamp(int32_t(nivel + 0.5f), 1, 16);
    }
    const std::vector<uint16_t>& triangles = PatchTriangles(division);
    if (salida.size() < total + kMost) {  // it keeps its size from frame to frame: growing it writes zeros
      salida.resize(std::max(total + kMost, salida.size() * 2));
    }
    uint32_t* const to = salida.data() + total;
    const uint32_t patch = parche << 16;
    for (size_t k = 0; k < triangles.size(); ++k) {
      to[k] = patch | triangles[k];
    }
    total += triangles.size();
  }
  salida.resize(total);
}

// The left, right, bottom and top of the view from c0 to c3, which take a world position to clip space: inside when the
// distance is positive, in world units. False if they make no sense.
bool ViewPlanes(const float* c, float planes[4][4]) {
  for (uint32_t p = 0; p < 4; ++p) {
    for (uint32_t i = 0; i < 4; ++i) {
      planes[p][i] = c[3 * 4 + i] + (p & 1 ? -1.0f : 1.0f) * c[(p >> 1) * 4 + i];
    }
    const float largo = std::sqrt(planes[p][0] * planes[p][0] + planes[p][1] * planes[p][1] + planes[p][2] * planes[p][2]);
    if (!(largo > 1e-6f) || !std::isfinite(largo)) {
      return false;
    }
    for (float& x : planes[p]) {
      x /= largo;
    }
  }
  return true;
}

// Halo 3's water (this vertex shader alone): the patches whose three corners are all past the same side of the screen.
// The game divides them by distance only, so the water behind the camera cost as much as the water in view (the Xenos
// had a tessellator for it): up to 4 ms a frame. `c`: the vertex constants; c0 to c3 take a world position to clip space.
// `corte`: the three vertex indices of a patch, in the high half of each dword; `vertices`: 8 dwords each, position first.
constexpr uint64_t kVsWater = 0xDA5913FB7AD4D987ull;
uint32_t WaterPatchesOffscreen(const float* c, const uint8_t* corte, size_t n_corte, xenos::Endian cut_order, const uint8_t* vertices,
                   size_t n_vertices, xenos::Endian vertex_order, int64_t primero, uint32_t parches,
                   std::vector<uint8_t>& fuera) {
  fuera.assign(parches, 0);
  const auto k = [c](uint32_t registro, uint32_t componente) { return std::abs(c[registro * 4 + componente]); };
  // How far the shader moves a point: three axes, each a wave (half of c136, c128 or c137) at two scales (c12, c129) over
  // the square root of c250.xy, times c16 to c18; and the ripples, c254.z. Twice that and two world units (20 feet) more.
  const float wave = std::max({k(136, 0), k(128, 0), k(137, 0)}) * (k(12, 0) + k(129, 0)) /
                    std::sqrt(k(250, 0) * k(250, 1)) * std::max({1.0f, k(16, 0), k(17, 0), k(18, 0)});
  const float margin = 2.0f + 2.0f * (wave + k(254, 2));
  if (!std::isfinite(margin)) {
    return 0;
  }
  float planes[4][4];
  if (!ViewPlanes(c, planes)) {
    return 0;
  }
  const auto leer = [](const uint8_t* datos, size_t dword, xenos::Endian orden) {
    uint32_t x;
    std::memcpy(&x, datos + dword * 4, 4);
    return xenos::GPUSwap(x, orden);
  };
  uint32_t removed_count = 0;
  for (uint32_t parche = 0; parche < parches; ++parche) {
    const int64_t id = primero + parche;
    if (id < 0 || size_t(id) * 3 + 3 > n_corte) {
      continue;
    }
    uint32_t dentro = 0xF;  // the sides all the corners so far are past
    for (uint32_t i = 0; i < 3 && dentro; ++i) {
      const size_t v = size_t(leer(corte, size_t(id) * 3 + i, cut_order) >> 16) * 8;
      if (v + 3 > n_vertices) {
        dentro = 0;
        break;
      }
      const float x = std::bit_cast<float>(leer(vertices, v, vertex_order)), y = std::bit_cast<float>(leer(vertices, v + 1, vertex_order)),
                  z = std::bit_cast<float>(leer(vertices, v + 2, vertex_order));
      for (uint32_t p = 0; p < 4; ++p) {
        if (!(planes[p][0] * x + planes[p][1] * y + planes[p][2] * z + planes[p][3] < -margin)) {
          dentro &= ~(1u << p);
        }
      }
    }
    fuera[parche] = dentro != 0;
    removed_count += dentro != 0;
  }
  return removed_count;
}
// Halo 3's small plants (three vertex shaders): one draw holds hundreds, c242.x vertices each, which the shader places from
// four dwords a plant (its place, then its turn). The game leaves out whole groups only. `tramos` gets the runs of plants
// to draw, first and count: without those past a side of the view, and those the shader drops for their distance. False:
// all of them. `c`: the vertex constants.
constexpr uint64_t kVsPlants[3] = {0x0689477F3C992DCAull, 0x239B6BF9185EF70Bull, 0xE9FEB7EAAB9180F4ull};
bool PlantsInView(const float* c, bool windy, const uint8_t* datos, size_t n_words, xenos::Endian orden, uint32_t plants,
                     bool pares, std::vector<std::pair<uint32_t, uint32_t>>& tramos) {
  tramos.clear();
  float planes[4][4];
  if (size_t(plants) * 4 > n_words || !ViewPlanes(c, planes)) {
    return false;
  }
  const float* escala = c + 241 * 4;
  const float* origen = c + 240 * 4;
  const float* camera = c + 7 * 4;
  const float fade_scale = c[245 * 4], fade_base = c[245 * 4 + 1], minimo = c[253 * 4];
  // A plant's farthest vertex from its place: 0 to 1 times c12 plus c13, turned (and scaled) by a quaternion of bytes.
  float radius2 = 0.0f;
  for (uint32_t i = 0; i < 3; ++i) {
    const float farthest = std::max(std::abs(c[13 * 4 + i]), std::abs(c[13 * 4 + i] + c[12 * 4 + i]));
    radius2 += farthest * farthest;
  }
  const float radius = std::sqrt(radius2);
  const float slack = windy ? 2.0f : 0.5f;  // the third shader moves them with the wind
  if (!std::isfinite(radius + fade_scale + fade_base + minimo)) {
    return false;
  }
  constexpr uint32_t kGap = 3, kMaxRuns = 24;  // a gap shorter than that is drawn: a draw more costs as much
  uint32_t removed = 0;
  for (uint32_t i = 0; i < plants; ++i) {
    uint32_t w[3];
    std::memcpy(w, datos + size_t(i) * 16, sizeof(w));
    for (uint32_t& x : w) {
      x = xenos::GPUSwap(x, orden);
    }
    const float x = float(w[0] >> 16) * escala[0] + origen[0], y = float(w[0] & 0xFFFF) * escala[1] + origen[1],
                z = float(w[1] >> 16) * escala[2] + origen[2];
    float q2 = 0.0f;
    for (uint32_t k = 0; k < 4; ++k) {
      const float q = float(int8_t(w[2] >> (k * 8))) / 127.0f;
      q2 += q * q;
    }
    const float margin = slack + 2.0f * radius * std::max(1.0f, q2);
    const float dx = x - camera[0], dy = y - camera[1], dz = z - camera[2];
    bool fuera = minimo >= 0.0f && std::sqrt(dx * dx + dy * dy + dz * dz) * fade_scale + fade_base < minimo - 1e-3f;
    for (uint32_t p = 0; p < 4 && !fuera; ++p) {
      fuera = planes[p][0] * x + planes[p][1] * y + planes[p][2] * z + planes[p][3] < -margin;
    }
    if (fuera) {
      ++removed;
      continue;
    }
    // A strip that starts at an odd index has its triangles facing the other way.
    const uint32_t desde = pares ? i : i & ~1u;
    if (!tramos.empty() && (desde <= tramos.back().first + tramos.back().second + kGap || tramos.size() == kMaxRuns)) {
      tramos.back().second = i + 1 - tramos.back().first;
    } else {
      tramos.emplace_back(desde, i + 1 - desde);
    }
  }
  return removed != 0;
}

// The indices of each plant in such a draw, if they are the first one's moved by `vertices` a plant; 0: they are not.
// The last plant may have fewer (the strip's joins).
template <typename T>
uint32_t IndicesPerPlant(const uint8_t* datos, uint32_t cuenta, uint32_t vertices) {
  const auto leer = [datos](uint32_t i) {
    T x;
    std::memcpy(&x, datos + size_t(i) * sizeof(T), sizeof(T));
    return uint32_t(sizeof(T) == 2 ? __builtin_bswap16(uint16_t(x)) : __builtin_bswap32(uint32_t(x)));
  };
  uint32_t cada = 0;
  for (uint32_t i = vertices; i < cuenta && !cada; ++i) {  // the first index, one plant on, with what follows it
    if (leer(i) == leer(0) + vertices && i + vertices <= cuenta) {
      bool sigue = true;
      for (uint32_t k = 1; k < vertices && sigue; ++k) {
        sigue = leer(i + k) == leer(k) + vertices;
      }
      cada = sigue ? i : 0;
    }
  }
  if (!cada) {
    return 0;
  }
  for (uint32_t i = cada; i < cuenta; ++i) {
    if (leer(i) != leer(i - cada) + vertices) {
      return 0;
    }
  }
  return cada;
}
constexpr uint32_t kUboBytesVs = 256 * 16;
constexpr uint32_t kUboBytesPs = 256 * 16;  // NFS reads 224, Halo 3 all 256
constexpr uint32_t kUboBytesCompartidas = 32 * 16;
constexpr uint32_t kTodasLasSalidas = ~0u;

// The 16-byte registers of [desde, hasta) (bytes) that differ from `sombra` are pushed into the block at `bloque` and
// copied to `sombra`; runs of changed registers go in one push. Returns the registers pushed.
uint32_t EmpujarDiferencias(DkCmdBuf cmd, DkGpuAddr bloque, uint32_t tam_bloque, const uint32_t* actual,
                            uint32_t* sombra, uint32_t desde, uint32_t hasta, uint64_t& empujes) {
  auto iguales = [&](uint32_t r) {
    uint64_t a[2], b[2];
    std::memcpy(a, actual + r * 4, 16);
    std::memcpy(b, sombra + r * 4, 16);
    return a[0] == b[0] && a[1] == b[1];
  };
  uint32_t empujados = 0;
  const uint32_t fin = hasta / 16;
  for (uint32_t r = desde / 16; r < fin;) {
#if defined(__aarch64__)
    // Four registers (64 bytes) at a time while they are all equal: most of the block does not change between draws.
    while (r + 4 <= fin) {
      const uint8_t* a = reinterpret_cast<const uint8_t*>(actual + r * 4);
      const uint8_t* b = reinterpret_cast<const uint8_t*>(sombra + r * 4);
      const uint8x16_t d = vorrq_u8(vorrq_u8(veorq_u8(vld1q_u8(a), vld1q_u8(b)), veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16))),
                                    vorrq_u8(veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32)), veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48))));
      if (vmaxvq_u8(d) != 0) {
        break;
      }
      r += 4;
    }
    if (r >= fin) {
      break;
    }
#endif
    if (iguales(r)) {
      ++r;
      continue;
    }
    uint32_t f = r + 1;
    while (f < fin && !iguales(f)) {
      ++f;
    }
    const uint32_t bytes = (f - r) * 16;
    dkCmdBufPushConstants(cmd, bloque, tam_bloque, r * 16, bytes, actual + r * 4);
    std::memcpy(sombra + r * 4, actual + r * 4, bytes);
    empujados += f - r;
    ++empujes;
    r = f;
  }
  return empujados;
}

// The registers whose bit is set in `sucias` (256 of them) and that are below `cubierto` bytes: compared and pushed as
// above. Leaves the bits empty.
uint32_t EmpujarSucias(DkCmdBuf cmd, DkGpuAddr bloque, uint32_t tam_bloque, const uint32_t* actual, uint32_t* sombra,
                       uint64_t* sucias, uint32_t cubierto, uint64_t& empujes) {
  uint32_t empujados = 0, desde = 0, hasta = 0;  // a run of them, in registers
  const auto empujar = [&] {
    const uint32_t fin = std::min(hasta * 16, cubierto);
    if (desde * 16 < fin) {
      empujados += EmpujarDiferencias(cmd, bloque, tam_bloque, actual, sombra, desde * 16, fin, empujes);
    }
  };
  for (uint32_t w = 0; w < 4; ++w) {
    for (uint64_t bits = std::exchange(sucias[w], 0); bits;) {
      const uint32_t primero = uint32_t(std::countr_zero(bits)), n = uint32_t(std::countr_one(bits >> primero));
      if (w * 64 + primero != hasta) {
        empujar();
        desde = w * 64 + primero;
      }
      hasta = w * 64 + primero + n;
      bits = primero + n < 64 ? bits & (~uint64_t(0) << (primero + n)) : 0;
    }
  }
  empujar();
  return empujados;
}

// The per-fetch cache's slot: a multiply-xor mix of the six words of a texture fetch constant (it was an XXH3 call per
// sampler per draw; the slot is checked against the whole words anyway).
inline uint64_t ClaveFetch(const uint32_t* f) {
  uint64_t a, b, c;
  std::memcpy(&a, f, 8);
  std::memcpy(&b, f + 2, 8);
  std::memcpy(&c, f + 4, 8);
  uint64_t h = (a ^ 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 31) ^ b) * 0x94D049BB133111EBull;
  h = (h ^ (h >> 29) ^ c) * 0xBF58476D1CE4E5B9ull;
  return h ^ (h >> 32);
}

// Whether a draw leaves the stencil plane as it is: the test is off, or every outcome keeps the value or writes no bit
// (Halo 3 leaves the test on in nearly every draw of its scene). The test itself may still reject pixels: doing that
// before the shader gives the same image. Bits 11-19 are the front face's outcomes, 23-31 the back's (bit 7: it has its own).
bool EstencilNoEscribe(uint32_t control, uint32_t frente, uint32_t dorso) {
  if (!(control & 0x1)) {
    return true;
  }
  const bool cara_frente = ((control >> 11) & 0x1FF) == 0 || ((frente >> 16) & 0xFF) == 0;
  const bool cara_dorso = !((control >> 7) & 0x1) || ((control >> 23) & 0x1FF) == 0 || ((dorso >> 16) & 0xFF) == 0;
  return cara_frente && cara_dorso;
}

// layout(early_fragment_tests) in the GLSL of a pixel shader: before its first declaration, after every preprocessor
// line (SPIRV-Cross puts an #extension under #version, and no declaration may come before an #extension).
void DeclararZTemprana(std::string& glsl) {
  size_t pos = glsl.find("\nlayout(");
  if (pos == std::string::npos) {
    pos = glsl.find("\nvoid main(");
  }
  glsl.insert(pos == std::string::npos ? glsl.size() : pos + 1, "layout(early_fragment_tests) in;\n");
}

// The 16-bit indices of a draw with NEON, 16 per iteration (the Vulkan backend's IndicesDe16Neon, checked there
// against the plain loop). With kEscribir false only their minimum and maximum (the draw's vertex range, before the
// upload space is known); with true they are also written to `salida`, the store or the ring (CPU-uncached: written
// once, in order).
template <bool kEscribir>
void IndicesDe16(const uint8_t* datos, uint32_t cuenta, uint16_t* salida, bool girar, uint32_t& minimo,
                 uint32_t& maximo) {
  uint32_t i = 0;
  uint32_t mn = 0xFFFF;
  uint32_t mx = 0;
#if defined(__aarch64__)
  if (cuenta >= 16) {
    uint16x8_t min_a = vdupq_n_u16(0xFFFF);
    uint16x8_t min_b = min_a;
    uint16x8_t max_a = vdupq_n_u16(0);
    uint16x8_t max_b = max_a;
    if (girar) {
      for (; i + 16 <= cuenta; i += 16) {
        const uint16x8_t a = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(datos + size_t(i) * 2)));
        const uint16x8_t b = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(datos + size_t(i) * 2 + 16)));
        if constexpr (kEscribir) {
          vst1q_u16(salida + i, a);
          vst1q_u16(salida + i + 8, b);
        }
        min_a = vminq_u16(min_a, a);
        min_b = vminq_u16(min_b, b);
        max_a = vmaxq_u16(max_a, a);
        max_b = vmaxq_u16(max_b, b);
      }
    } else {
      for (; i + 16 <= cuenta; i += 16) {
        const uint16x8_t a = vreinterpretq_u16_u8(vld1q_u8(datos + size_t(i) * 2));
        const uint16x8_t b = vreinterpretq_u16_u8(vld1q_u8(datos + size_t(i) * 2 + 16));
        if constexpr (kEscribir) {
          vst1q_u16(salida + i, a);
          vst1q_u16(salida + i + 8, b);
        }
        min_a = vminq_u16(min_a, a);
        min_b = vminq_u16(min_b, b);
        max_a = vmaxq_u16(max_a, a);
        max_b = vmaxq_u16(max_b, b);
      }
    }
    mn = vminvq_u16(vminq_u16(min_a, min_b));
    mx = vmaxvq_u16(vmaxq_u16(max_a, max_b));
  }
#endif
  for (; i < cuenta; ++i) {
    uint16_t v;
    std::memcpy(&v, datos + size_t(i) * 2, 2);
    if (girar) {
      v = std::byteswap(v);
    }
    if constexpr (kEscribir) {
      salida[i] = v;
    }
    mn = std::min<uint32_t>(mn, v);
    mx = std::max<uint32_t>(mx, v);
  }
  minimo = mn;
  maximo = mx;
}

// The other index cases as 32 bits: 32-bit indices (24 significant bits), any byte order, the restart index (written
// as 0xFFFFFFFF, deko3d's restart value) and the index offset (VGT_INDX_OFFSET). minimo > maximo: restarts only.
template <bool kEscribir>
void IndicesDe32(const uint8_t* datos, uint32_t cuenta, bool indices32, xenos::Endian orden, bool reinicio,
                 uint32_t indice_reinicio, uint32_t desplazamiento, uint32_t* salida, uint32_t& minimo,
                 uint32_t& maximo) {
  uint32_t mn = UINT32_MAX, mx = 0;
  for (uint32_t i = 0; i < cuenta; ++i) {
    uint32_t v;
    if (indices32) {
      uint32_t crudo;
      std::memcpy(&crudo, datos + size_t(i) * 4, 4);
      v = xenos::GPUSwap(crudo, orden) & 0xFFFFFF;
    } else {
      uint16_t crudo;
      std::memcpy(&crudo, datos + size_t(i) * 2, 2);
      v = xenos::GPUSwap(crudo, orden);
    }
    if (reinicio && v == indice_reinicio) {
      if constexpr (kEscribir) {
        salida[i] = UINT32_MAX;
      }
      continue;
    }
    v = (v + desplazamiento) & 0xFFFFFF;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
    if constexpr (kEscribir) {
      salida[i] = v;
    }
  }
  minimo = mn;
  maximo = mx;
}

// The Xbox 360 vertex format as deko3d's attribute size and type (FormatoAtributo in the Vulkan backend). false if
// it is not supported.
bool AtributoDe(uint32_t formato, bool entrada_entera, bool con_signo, bool entero, DkVtxAttribSize& tamano,
                DkVtxAttribType& tipo, bool& r11g11b10) {
  r11g11b10 = false;
  const DkVtxAttribType normal = entrada_entera ? (con_signo ? DkVtxAttribType_Sint : DkVtxAttribType_Uint)
                                 : entero       ? (con_signo ? DkVtxAttribType_Sscaled : DkVtxAttribType_Uscaled)
                                                : (con_signo ? DkVtxAttribType_Snorm : DkVtxAttribType_Unorm);
  const DkVtxAttribType coma = entrada_entera ? DkVtxAttribType_Uint : DkVtxAttribType_Float;
  switch (formato) {
    case 6:  // k_8_8_8_8
      tamano = DkVtxAttribSize_4x8;
      tipo = normal;
      return true;
    case 7:  // k_2_10_10_10
      tamano = DkVtxAttribSize_10_10_10_2;
      tipo = normal;
      return true;
    case 16:  // k_10_11_11: a packed normal the shader decodes itself
      if (!entrada_entera) {
        return false;
      }
      r11g11b10 = true;
      tamano = DkVtxAttribSize_1x32;
      tipo = DkVtxAttribType_Uint;
      return true;
    case 25:  // k_16_16
      tamano = DkVtxAttribSize_2x16;
      tipo = normal;
      return true;
    case 26:  // k_16_16_16_16
      tamano = DkVtxAttribSize_4x16;
      tipo = normal;
      return true;
    case 31:  // k_16_16_FLOAT
    case 32:  // k_16_16_16_16_FLOAT
      if (entrada_entera) {
        return false;
      }
      tamano = formato == 31 ? DkVtxAttribSize_2x16 : DkVtxAttribSize_4x16;
      tipo = DkVtxAttribType_Float;
      return true;
    case 33:  // k_32
    case 34:  // k_32_32
    case 35:  // k_32_32_32_32
      if (!entrada_entera) {
        return false;
      }
      tamano = formato == 33 ? DkVtxAttribSize_1x32 : formato == 34 ? DkVtxAttribSize_2x32 : DkVtxAttribSize_4x32;
      tipo = con_signo ? DkVtxAttribType_Sint : DkVtxAttribType_Uint;
      return true;
    // Floats: a uint4 input reinterprets the bits (asfloat in the shader).
    case 36:  // k_32_FLOAT
      tamano = DkVtxAttribSize_1x32;
      tipo = coma;
      return true;
    case 37:  // k_32_32_FLOAT
      tamano = DkVtxAttribSize_2x32;
      tipo = coma;
      return true;
    case 57:  // k_32_32_32_FLOAT
      tamano = DkVtxAttribSize_3x32;
      tipo = coma;
      return true;
    case 38:  // k_32_32_32_32_FLOAT
      tamano = DkVtxAttribSize_4x32;
      tipo = coma;
      return true;
    default:
      return false;
  }
}

// Xenos blend factor -> deko3d (the Vulkan backend's kFactores).
DkBlendFactor FactorDe(uint32_t f) {
  switch (f) {
    case 1: return DkBlendFactor_One;
    case 4: return DkBlendFactor_SrcColor;
    case 5: return DkBlendFactor_InvSrcColor;
    case 6: return DkBlendFactor_SrcAlpha;
    case 7: return DkBlendFactor_InvSrcAlpha;
    case 8: return DkBlendFactor_DstColor;
    case 9: return DkBlendFactor_InvDstColor;
    case 10: return DkBlendFactor_DstAlpha;
    case 11: return DkBlendFactor_InvDstAlpha;
    case 12: return DkBlendFactor_ConstColor;
    case 13: return DkBlendFactor_InvConstColor;
    case 14: return DkBlendFactor_ConstAlpha;
    case 15: return DkBlendFactor_InvConstAlpha;
    case 16: return DkBlendFactor_SrcAlphaSaturate;
    default: return DkBlendFactor_Zero;
  }
}

// Xenos blend op: 0 add, 1 subtract, 2 min, 3 max, 4 reverse subtract (which deko3d has).
DkBlendOp OperacionDe(uint32_t op) {
  switch (op) {
    case 1: return DkBlendOp_Sub;
    case 2: return DkBlendOp_Min;
    case 3: return DkBlendOp_Max;
    case 4: return DkBlendOp_RevSub;
    default: return DkBlendOp_Add;
  }
}

template <class T>
bool Iguales(const T& a, const T& b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <class T>
T Ceros() {
  T t;
  std::memset(&t, 0, sizeof(t));
  return t;
}

}  // namespace

// True if this draw's stencil writes change nothing and it may test depth first (render.h, FirstPassDraw). Every draw with a
// depth target passes here, in order.
bool RenderDk::MatchFirstPass(const PeticionDibujo& p, uint64_t clave_z, bool can_discard) {
  const uint32_t* r = p.registros;
  const uint32_t d = r[uint32_t(rex::xenos::Register::RB_DEPTHCONTROL)];
  if (first_pass_frame_ != fotograma_) {
    first_pass_frame_ = fotograma_;
    first_pass_draws_.clear();
    depth_stencil_use_.clear();
  }
  DepthStencilUse& de_z = depth_stencil_use_[clave_z];
  const bool prueba_z = (d >> 1) & 0x1, escribe_z = prueba_z && ((d >> 2) & 0x1);
  const uint32_t funcion_z = (d >> 4) & 0x7;
  const uint32_t valor = r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK)] & 0x00FF00FF;
  const bool writes_stencil = (d & 0x1) && !EstencilNoEscribe(d, r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK)],
                                                                r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK_BF)]);
  // One-sided, replaced where the draw passes and kept elsewhere, with a depth test that only lets nearer or equal by.
  const bool replaces = writes_stencil && !((d >> 7) & 0x1) && ((d >> 11) & 0x1FF) == (2u << 3) && prueba_z;
  const bool normal = replaces && (funcion_z == 6 || funcion_z == 4);
  // Which draws keep the others from testing depth first: each pixel shader once.
  const auto note_foreign = [&](const char* why) {
    static std::unordered_map<uint64_t, bool> noted;
    const uint64_t ps = p.ps ? InfoDe(*p.ps).huella : 0;
    if (noted.size() < 24 && noted.emplace(ps, true).second) {
      REXLOG_CAT_INFO(rex::log::deko, "[deko3d] foreign stencil, {}: PS {:016X}, RB_DEPTHCONTROL {:08X}, value {:08X}", why, ps, d, valor);
    }
  };
  if (!normal) {
    if (escribe_z && (funcion_z == 7 || funcion_z == 3 || funcion_z == 1 || funcion_z == 5)) {
      ++de_z.vuelta;  // Halo 3 clears another depth target between its two drawings: only this one starts again
      de_z.foreign = -1;
    } else if (writes_stencil) {
      de_z.foreign = -2;
      note_foreign("another kind of write");
    }
    return false;
  }
  struct {
    uint64_t z;
    uint32_t indices, iniciador, vertices[2], vuelta, textura;
  } malla = {clave_z,
             r[uint32_t(rex::xenos::Register::VGT_DMA_BASE)],
             r[uint32_t(rex::xenos::Register::VGT_DRAW_INITIATOR)],
             {r[kRegFetch + 95 * 2], r[kRegFetch + 95 * 2 + 1]},
             de_z.vuelta,
             0};
  const uint64_t clave = XXH3_64bits(&malla, sizeof(malla));
  malla.textura = (r[kRegFetch + 1] >> 12) | 0x80000000u;
  const uint64_t clave_textura = XXH3_64bits(&malla, sizeof(malla));
  if (escribe_z) {
    for (const uint64_t c : {clave, clave_textura}) {
      FirstPassDraw& g = first_pass_draws_[c];
      g.distinto |= g.dibujos && g.valor != valor;
      g.valor = valor;
      ++g.dibujos;
    }
    return false;
  }
  // A solid mesh needs only the same mesh; one with holes, the same holes.
  const auto it = first_pass_draws_.find(can_discard ? clave_textura : clave);
  const bool primero = it != first_pass_draws_.end() && it->second.dibujos;
  const bool igual = primero && !it->second.distinto && it->second.valor == valor;
  if (primero) {
    --it->second.dibujos;
  }
  if (!igual) {
    de_z.foreign = de_z.foreign == -1 || de_z.foreign == int64_t(valor) ? int64_t(valor) : -2;
    if (de_z.foreign == -2) {
      note_foreign(primero ? "the mesh had another value" : "no first drawing");
    }
    if (can_discard) {
      ++(primero ? match_other_value_ : match_no_first_);
    }
    return false;
  }
  if (!can_discard) {
    return false;  // the GPU already tests depth first
  }
  if (de_z.foreign != -1 && de_z.foreign != int64_t(valor)) {
    ++match_foreign_stencil_;
    return false;
  }
  return true;
}

// ---- Vertex input (the Vulkan backend's EntradaDe, ClaveEntrada and CalcularEntrada)

uint64_t RenderDk::ClaveEntrada(const PeticionDibujo& p) const {
  const EntradaShader& vs = *p.vs;
  const auto& parcheado = p.vs_microcodigo;
  if (parcheado.size() != vs.microcodigo.size() || vs.elementos.size() > 32) {
    return 0;
  }
  std::array<uint32_t, 32 * 6> palabras;
  size_t n = 0;
  for (const ElementoVertice& elemento : vs.elementos) {
    const size_t i = size_t(elemento.instruccion) * 3;
    if (i + 2 >= parcheado.size()) {
      return 0;
    }
    palabras[n++] = (uint32_t(elemento.instruccion) << 16) | (uint32_t(elemento.uso) << 8) | elemento.indice_uso;
    palabras[n++] = vs.microcodigo[i];
    palabras[n++] = vs.microcodigo[i + 1];
    palabras[n++] = parcheado[i];
    palabras[n++] = parcheado[i + 1];
    palabras[n++] = parcheado[i + 2];
  }
  const uint64_t clave = XXH3_64bits_withSeed(palabras.data(), n * sizeof(uint32_t), uint64_t(uintptr_t(p.vs)));
  return clave ? clave : 1;
}

const EntradaVerticesDk* RenderDk::EntradaDe(const PeticionDibujo& p) {
  if (entrada_generacion_ == p.generacion_vs && entrada_vs_ == p.vs) {
    return entrada_actual_;
  }
  entrada_generacion_ = p.generacion_vs;
  entrada_vs_ = p.vs;
  const uint64_t clave = ClaveEntrada(p);
  if (clave) {
    if (const auto it = entradas_.find(clave); it != entradas_.end()) {
      entrada_actual_ = it->second.get();
      return entrada_actual_;
    }
  }
  auto entrada = std::make_unique<EntradaVerticesDk>();
  if (!CalcularEntrada(p, *entrada)) {
    entrada_actual_ = nullptr;
    return nullptr;
  }
  entrada_actual_ = entrada.get();
  if (clave && entradas_.size() < 4096) {
    entradas_.emplace(clave, std::move(entrada));
  } else {
    // Without a key it is kept anyway (the pointer must stay valid while it is the current one).
    entradas_.emplace(uint64_t(uintptr_t(entrada_actual_)) | (uint64_t(1) << 63), std::move(entrada));
  }
  return entrada_actual_;
}

bool RenderDk::CalcularEntrada(const PeticionDibujo& p, EntradaVerticesDk& entrada) {
  const EntradaShader& vs = *p.vs;
  entrada.remapeos.fill(kRemapeoIdentidad);
  const auto& parcheado = p.vs_microcodigo;
  if (parcheado.size() != vs.microcodigo.size()) {
    return Rechazar(20, "el VS del anillo no tiene la longitud del contenedor");
  }
  for (DkVtxAttribState& a : entrada.atributos) {
    a = Ceros<DkVtxAttribState>();
    a.isFixed = 1;  // a location the declaration does not give reads a constant
    a.size = DkVtxAttribSize_4x32;
    a.type = DkVtxAttribType_Float;
  }
  uint32_t ubicaciones_usadas = 0;
  for (const ElementoVertice& elemento : vs.elementos) {
    const uint32_t registro = (vs.microcodigo[size_t(elemento.instruccion) * 3] >> 12) & 0x3F;
    const uint32_t original = vs.microcodigo[size_t(elemento.instruccion) * 3 + 1] & 0xFFF;
    size_t q = SIZE_MAX;
    for (const ElementoVertice& otro : vs.elementos) {
      const size_t i = size_t(otro.instruccion) * 3;
      if (((parcheado[i] >> 12) & 0x3F) != registro || (parcheado[i] & 0x1F) != 0) {
        continue;
      }
      if (q == SIZE_MAX) {
        q = i;
      }
      if (MascaraEscrita(parcheado[i + 1] & 0xFFF) == MascaraEscrita(original)) {
        q = i;  // the one that writes the same components
        break;
      }
    }
    if (q == SIZE_MAX) {
      return Rechazar(21, "fetch de vertices no encontrado en el VS parcheado");
    }
    const uint32_t d0 = parcheado[q], d1 = parcheado[q + 1], d2 = parcheado[q + 2];
    const uint32_t ranura = ((d0 >> 20) & 0x1F) * 3 + ((d0 >> 25) & 0x3);
    const uint32_t formato = (d1 >> 16) & 0x3F;
    const uint32_t zancada = (d2 & 0xFF) * 4;
    const int32_t offset = (int32_t(d2 << 1) >> 9) * 4;
    int32_t ubicacion = -1;
    if (vs.ubicaciones_por_orden) {
      // The translator's rule (HALO3_RECOMP): the position of this (usage, index) among the distinct ones, in
      // element order.
      int32_t distintos = 0;
      for (const ElementoVertice& otro : vs.elementos) {
        if (otro.uso == elemento.uso && otro.indice_uso == elemento.indice_uso) {
          ubicacion = distintos;
          break;
        }
        bool visto = false;
        for (const ElementoVertice& previo : vs.elementos) {
          if (&previo == &otro) break;
          visto |= previo.uso == otro.uso && previo.indice_uso == otro.indice_uso;
        }
        distintos += !visto;
      }
    } else {
      ubicacion = UbicacionDeUso(elemento.uso, elemento.indice_uso);
    }
    if (ubicacion < 0 || ubicacion >= 16 || ((ubicaciones_usadas >> ubicacion) & 0x1)) {
      Avisar(22, "elemento de vertices sin ubicacion libre en el shader: se omite");
      continue;
    }
    DkVtxAttribSize tamano;
    DkVtxAttribType tipo;
    bool r11g11b10 = false;
    if (!AtributoDe(formato, EntradaEntera(elemento.uso), (d1 >> 12) & 0x1, (d1 >> 13) & 0x1, tamano, tipo,
                    r11g11b10)) {
      return Rechazar(300 + formato, "formato de vertice todavia no soportado");
    }
    if (r11g11b10) {
      entrada.especializacion |= 0x1;
    }
    if (offset < 0 || offset >= (1 << 14)) {
      return Rechazar(24, "offset de vertice negativo o demasiado grande");
    }
    uint32_t enlace = 0;
    while (enlace < entrada.enlaces.size() && entrada.enlaces[enlace].ranura != ranura) {
      ++enlace;
    }
    if (enlace == entrada.enlaces.size()) {
      if (enlace >= 16) {
        return Rechazar(9, "demasiados streams de vertices");
      }
      entrada.enlaces.push_back({ranura, zancada});
    } else if (!entrada.enlaces[enlace].zancada) {
      entrada.enlaces[enlace].zancada = zancada;
    }
    DkVtxAttribState& a = entrada.atributos[uint32_t(ubicacion)];
    a = Ceros<DkVtxAttribState>();
    a.bufferId = enlace;
    a.isFixed = 0;
    a.offset = uint32_t(offset);
    a.size = tamano;
    a.type = tipo;
    entrada.n_atributos = std::max(entrada.n_atributos, uint32_t(ubicacion) + 1);
    entrada.remapeos[uint32_t(ubicacion)] = CodigoRemapeo(original, d1 & 0xFFF);
    entrada.lista.push_back({uint32_t(ubicacion), enlace, uint32_t(offset)});
    ubicaciones_usadas |= uint32_t(1) << ubicacion;
  }
  for (size_t b = 0; b < entrada.enlaces.size(); ++b) {
    if (!entrada.enlaces[b].zancada) {
      return Rechazar(25, "stream de vertices sin zancada");
    }
    entrada.estado_bufers[b] = {entrada.enlaces[b].zancada, 0};
  }
  return true;
}

// ---- Records of flat draws, for the log: each draw that samples the front buffer (the first 48: a game that draws its
// last frame into the next one), and one of each pixel shader that draws a textured quad without depth.

void RenderDk::AnotarPlano(const PeticionDibujo& p, const uint32_t* r, const EntradaShader& ps, uint32_t tipo,
                           uint32_t elementos, uint32_t vmin, const uint64_t claves[5], const float viewport[6],
                           const float ndc[4]) {
  // Halo 3's HUD pieces (one vertex shader bends them all to the visor): every draw of one frame in 200, 5 times.
  constexpr uint64_t kVsVisor = 0x5BEDC0482F05959Eull;
  bool visor = false;
  // The visor's outline (its largest pieces): the colours and opacity the game gives it, one frame in 10.
  if (elementos == 384 && fotograma_ % 10 == 0 && fotograma_ != visor_borde_ && visor_bordes_ < 400 &&
      InfoDe(*p.vs).huella == kVsVisor && InfoDe(ps).huella == 0x1A6751E3827FB98Aull) {
    visor_borde_ = fotograma_;
    ++visor_bordes_;
    std::string c;
    for (const uint32_t i : {0u, 24u, 25u, 26u, 27u, 30u, 31u}) {
      const uint32_t* k = r + uint32_t(rex::xenos::Register::SHADER_CONSTANT_256_X) + i * 4;
      c += std::format(" {}({:.4g} {:.4g} {:.4g} {:.4g})", i, Flotante(k[0]), Flotante(k[1]), Flotante(k[2]), Flotante(k[3]));
    }
    REXLOG_CAT_INFO(rex::log::deko, "[deko3d] borde del visor: fotograma {}{}", fotograma_, c);
  }
  if (InfoDe(*p.vs).huella == kVsVisor && visor_fotogramas_ <= 5) {
    if (fotograma_ >= visor_siguiente_) {
      visor_actual_ = fotograma_;
      visor_siguiente_ = fotograma_ + 200;
      ++visor_fotogramas_;
    }
    visor = visor_actual_ == fotograma_ && visor_fotogramas_ <= 5;
  }
  if (!visor && planos_frontal_ >= 48 && firmas_plano_.size() >= 80) {
    return;
  }
  bool frontal = false;
  const uint32_t* textura = nullptr;
  for (const SamplerShader& sampler : ps.samplers) {
    if (sampler.registro >= 32) {
      continue;
    }
    const uint32_t* f = r + kRegFetch + uint32_t(sampler.registro) * 6;
    const bool es_frontal = ultimo_frontal_ && (((f[1] >> 12) << 12) & 0x1FFFFFFF) == ultimo_frontal_;
    if (!textura || es_frontal) {
      textura = f;
    }
    frontal |= es_frontal;
  }
  if (!textura) {
    return;
  }
  if (visor) {
    frontal = false;
  } else if (frontal) {
    if (planos_frontal_ >= 48) {
      return;
    }
    ++planos_frontal_;
  } else if (elementos > 6 || claves[4] || firmas_plano_.size() >= 80 ||
             !firmas_plano_.insert(InfoDe(ps).huella).second) {
    return;
  }
  std::string texto;
  const InfoShader& info = InfoDe(*p.vs);
  for (uint32_t b = 0; b < 16; ++b) {
    if (!((info.buffers >> b) & 0x1) || !info.zancada_vf[b]) {
      continue;
    }
    const uint32_t d0 = r[kRegFetch + info.slots_vf[b] * 2], d1 = r[kRegFetch + info.slots_vf[b] * 2 + 1];
    const uint32_t zancada = info.zancada_vf[b];
    for (uint32_t v = 0; v < std::min(elementos, visor ? 8u : 4u); ++v) {
      const uint64_t direccion = uint64_t(d0 & 0x1FFFFFFC) + uint64_t(vmin + v) * zancada * 4;
      if ((d0 & 0x3) != uint32_t(xenos::FetchConstantType::kVertex) || direccion + zancada * 4 > kMemoriaFisica) {
        break;
      }
      texto += std::format(" | b{} v{}:", b, v);
      for (uint32_t d = 0; d < std::min(zancada, 8u); ++d) {
        uint32_t palabra;
        std::memcpy(&palabra, memoria_.TranslatePhysical(uint32_t(direccion) + d * 4), 4);
        texto += std::format(" {:.5g}", Flotante(xenos::GPUSwap(palabra, static_cast<xenos::Endian>(d1 & 0x3))));
      }
    }
  }
  texto += " | c";
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t* c = r + uint32_t(rex::xenos::Register::SHADER_CONSTANT_256_X) + i * 4;
    texto += std::format(" ({:.4g} {:.4g} {:.4g} {:.4g})", Flotante(c[0]), Flotante(c[1]), Flotante(c[2]), Flotante(c[3]));
  }
  // The vertex shader's constants that are not 0, and once its text and the pixel shader's, to follow the corners.
  if (!frontal || planos_frontal_ <= 4) {
    texto += " | vs";
    for (uint32_t i = visor ? 19 : 0; i < (visor ? 33u : 256u); ++i) {
      const uint32_t* c = r + kRegConstantesVs + i * 4;
      if (c[0] | c[1] | c[2] | c[3]) {
        texto += std::format(" {}({:.5g} {:.5g} {:.5g} {:.5g})", i, Flotante(c[0]), Flotante(c[1]), Flotante(c[2]),
                             Flotante(c[3]));
      }
    }
    for (const EntradaShader* e : {p.vs, &ps}) {
      if (!e->glsl.empty() && firmas_plano_texto_.insert(InfoDe(*e).huella).second) {
        const std::string ruta =
            std::format("{}plano_{}_{:016X}.glsl", RexSwitchLogDir(), e->vertices ? "vs" : "ps", InfoDe(*e).huella);
        if (FILE* f = std::fopen(ruta.c_str(), "wb")) {
          const size_t cuerpo = std::min(e->glsl.find("void main"), e->glsl.size());
          std::fwrite(e->glsl.data() + cuerpo, 1, e->glsl.size() - cuerpo, f);
          std::fclose(f);
        }
      }
    }
  }
  REXLOG_CAT_INFO(rex::log::deko, "[deko3d] plano{}: fotograma {} VS {:016X} PS {:016X} tipo {} x{} | centro {} modo {:08X} VTE {:03X} escala {} "
              "vista {:.6g} {:.6g} {:.6g} {:.6g} ndc {:.5g} {:.5g} {:.5g} {:.5g} | color {:08X} mascara {:X} mezcla {:08X} "
              "control {:08X} | textura {:08X} {:08X} {:08X} {:08X} {:08X} {:08X}{}",
              visor ? " VISOR" : frontal ? " FRONTAL" : "", fotograma_, info.huella, InfoDe(ps).huella, tipo, elementos,
              r[uint32_t(rex::xenos::Register::PA_SU_VTX_CNTL)] & 0x7, r[uint32_t(rex::xenos::Register::PA_SU_SC_MODE_CNTL)],
              r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)] & 0xFFF, pase_escala_, viewport[0], viewport[1], viewport[2], viewport[3],
              ndc[0], ndc[1], ndc[2], ndc[3], r[uint32_t(rex::xenos::Register::RB_COLOR_INFO)], r[uint32_t(rex::xenos::Register::RB_COLOR_MASK)] & 0xF,
              r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)], r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)], textura[0], textura[1], textura[2],
              textura[3], textura[4], textura[5], texto);
}

// ---- Framing (the Vulkan backend's CalcularEncuadre; deko3d receives the same numbers: its clip-space y points
// up like Direct3D's, and the library is compiled without -fvk-invert-y). viewport = {x, y, width, height, near,
// far}; the height may come out negative (a flipped target): the recording turns that into a viewport swizzle.

uint32_t RenderDk::CalcularEncuadre(const uint32_t* r, uint32_t vte, bool sin_recorte, uint32_t modo_sc,
                                    float viewport[6], float ndc[4], DkScissor& tijera) {
  float escala_x = (vte & 0x1) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE)]) : 1.0f;
  float centro_x = (vte & 0x2) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XOFFSET)]) : 0.0f;
  float escala_y = (vte & 0x4) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_YSCALE)]) : 1.0f;
  float centro_y = (vte & 0x8) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_YOFFSET)]) : 0.0f;
  const float escala_z = (vte & 0x10) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_ZSCALE)]) : 1.0f;
  const float centro_z = (vte & 0x20) ? Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_ZOFFSET)]) : 0.0f;
  const uint32_t ventana = r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_OFFSET)];
  const int32_t ventana_x = int32_t((ventana & 0x7FFF) << 17) >> 17;
  const int32_t ventana_y = int32_t(((ventana >> 16) & 0x7FFF) << 17) >> 17;
  if ((modo_sc >> 16) & 0x1) {
    centro_x += float(ventana_x);
    centro_y += float(ventana_y);
  }
  centro_y += float(franja_y_);
  if (pase_escala_ != 1.0f) {
    escala_x *= pase_escala_;
    centro_x *= pase_escala_;
    escala_y *= pase_escala_;
    centro_y *= pase_escala_;
  }
  viewport[0] = centro_x - std::abs(escala_x);
  viewport[2] = 2.0f * std::abs(escala_x);
  // A negative YSCALE (the D3D norm) gives a positive height; a positive one, an inverted height.
  viewport[1] = centro_y + escala_y;
  viewport[3] = -2.0f * escala_y;
  // Depth is ZOFFSET + ZSCALE * z in either clip space (dx_clip_space_def only changes what the Xenos clips; Xenia
  // remaps OpenGL's -w..w and compensates the range, the same depth in the end). z is not remapped here: Direct3D's
  // depth clear (OpenGL space, clipping off, z 0) wrote 0.5 through the remap, as a range can't start below 0, and
  // Halo 3's GREATER_EQUAL scene failed everywhere but close up.
  viewport[4] = std::clamp(centro_z, 0.0f, 1.0f);
  viewport[5] = std::clamp(centro_z + escala_z, 0.0f, 1.0f);
  ndc[0] = 1.0f;
  ndc[1] = 1.0f;
  ndc[2] = 0.0f;
  ndc[3] = 0.0f;
  const uint32_t pase_ancho = g_.pase_ancho, pase_alto = g_.pase_alto;
  if (sin_recorte) {
    const float ancho = float(pase_ancho);
    const float alto = float(pase_alto);
    ndc[0] = escala_x * 2.0f / ancho;
    ndc[2] = (centro_x - ancho * 0.5f) * 2.0f / ancho;
    ndc[1] = -escala_y * 2.0f / alto;
    ndc[3] = -(centro_y - alto * 0.5f) * 2.0f / alto;
    viewport[0] = 0.0f;
    viewport[1] = 0.0f;
    viewport[2] = ancho;
    viewport[3] = alto;
  }
  tijera = DkScissor{};
  if (viewport[2] < 1.0f || std::abs(viewport[3]) < 1.0f) {
    return 1;
  }
  const uint32_t tl = r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_SCISSOR_TL)];
  const uint32_t br = r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_SCISSOR_BR)];
  int32_t x0 = int32_t(tl & 0x3FFF), y0 = int32_t((tl >> 16) & 0x3FFF);
  int32_t x1 = int32_t(br & 0x3FFF), y1 = int32_t((br >> 16) & 0x3FFF);
  if (!((tl >> 31) & 0x1)) {
    x0 += ventana_x;
    y0 += ventana_y;
    x1 += ventana_x;
    y1 += ventana_y;
  }
  if (franja_total_ && y0 == 0 && y1 == int32_t(franja_)) {
    y1 = int32_t(franja_total_);
  }
  y0 += int32_t(franja_y_);
  y1 += int32_t(franja_y_);
  if (pase_escala_ != 1.0f) {
    x0 = int32_t(std::floor(float(x0) * pase_escala_));
    y0 = int32_t(std::floor(float(y0) * pase_escala_));
    x1 = int32_t(std::ceil(float(x1) * pase_escala_));
    y1 = int32_t(std::ceil(float(y1) * pase_escala_));
  }
  x0 = std::clamp(x0, 0, int32_t(pase_ancho));
  x1 = std::clamp(x1, 0, int32_t(pase_ancho));
  y0 = std::clamp(y0, 0, int32_t(pase_alto));
  y1 = std::clamp(y1, 0, int32_t(pase_alto));
  if (x1 <= x0 || y1 <= y0) {
    return 2;
  }
  tijera = DkScissor{uint32_t(x0), uint32_t(y0), uint32_t(x1 - x0), uint32_t(y1 - y0)};
  return 0;
}

// ---- Render targets of a draw. Nothing to close or open: binding others is all a pass change costs.

// The corners, in pixels of the surface, of one rectangle drawn by a shader whose vertices are known, told by its microcode:
// Direct3D's clear (x, y in pixels first of 7 floats) and Halo 3's screen passes (x, y from -1 to 1 first of 5 floats).
bool RenderDk::ScreenRectangle(const PeticionDibujo& p, uint64_t microcodigo, float minimo[2], float maximo[2]) const {
  const uint32_t* r = p.registros;
  const uint32_t iniciador = r[uint32_t(rex::xenos::Register::VGT_DRAW_INITIATOR)];
  const uint32_t vte = r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)] & 0x33F;
  const bool borrado = microcodigo == 0x3764E952B138617Eull && vte == 0x300;
  const bool pantalla = microcodigo == 0x6238ABDF0236B0EBull && vte == 0x03F;
  if ((!borrado && !pantalla) || (iniciador & 0x3F) != uint32_t(xenos::PrimitiveType::kRectangleList) || iniciador >> 16 != 3 ||
      ((iniciador >> 6) & 0x3) != uint32_t(xenos::SourceSelect::kAutoIndex) || r[uint32_t(rex::xenos::Register::VGT_INDX_OFFSET)]) {
    return false;
  }
  const uint32_t ranura = borrado ? 0 : 95, zancada = borrado ? 7 : 5;
  const uint32_t d0 = r[kRegFetch + ranura * 2], d1 = r[kRegFetch + ranura * 2 + 1];
  if ((d0 & 0x3) != uint32_t(xenos::FetchConstantType::kVertex) || ((d1 >> 2) & 0xFFFFFF) < 3 * zancada ||
      uint64_t(d0 & 0x1FFFFFFC) + 3 * zancada * 4 > kMemoriaFisica) {
    return false;
  }
  const uint8_t* datos = memoria_.TranslatePhysical(d0 & 0x1FFFFFFC);
  minimo[0] = minimo[1] = 1e9f;
  maximo[0] = maximo[1] = -1e9f;
  for (uint32_t v = 0; v < 3; ++v) {
    for (uint32_t c = 0; c < 2; ++c) {
      uint32_t crudo;
      std::memcpy(&crudo, datos + (size_t(v) * zancada + c) * 4, 4);
      float f = Flotante(xenos::GPUSwap(crudo, static_cast<xenos::Endian>(d1 & 0x3)));
      if (!std::isfinite(f)) {
        return false;
      }
      if (pantalla) {
        const uint32_t eje = uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE) + c * 2;  // scale, then offset
        f = f * Flotante(r[eje]) + Flotante(r[eje + 1]);
      }
      minimo[c] = std::min(minimo[c], f);
      maximo[c] = std::max(maximo[c], f);
    }
  }
  return true;
}

void RenderDk::FindCoveredArea(const PeticionDibujo& p, const uint64_t claves[5], uint32_t pitch, uint32_t mascaras,
                           bool descarta) {
  covered_width_ = covered_height_ = 0;
  const uint32_t* r = p.registros;
  const uint32_t iniciador = r[uint32_t(rex::xenos::Register::VGT_DRAW_INITIATOR)];
  const uint32_t control_color = r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)];
  const uint32_t tl = r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_SCISSOR_TL)];
  const uint32_t br = r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_SCISSOR_BR)];
  // One rectangle that writes the four channels of one target and nothing else, at one sample, with no blending nor test.
  if (!claves[0] || claves[1] || claves[2] || claves[3] || claves[4] || mascaras != 0xF || descarta ||
      ((claves[0] >> 20) & 0x3) || ((iniciador >> 6) & 0x3) != uint32_t(xenos::SourceSelect::kAutoIndex) ||
      r[uint32_t(rex::xenos::Register::VGT_INDX_OFFSET)] ||
      (r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)] & 0x1FFF1FFF) != 0x00010001 ||
      (((control_color >> 3) & 0x1) && (control_color & 0x7) != 7) || (tl & 0x3FFF3FFF) || p.franja_y ||
      r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_OFFSET)]) {
    return;
  }
  const uint64_t microcodigo = XXH3_64bits(p.vs_microcodigo.data(), p.vs_microcodigo.size_bytes());
  const uint32_t vte = r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)];
  const uint32_t tipo = iniciador & 0x3F, cuenta = iniciador >> 16;
  // Up to 8 pixels short of the edge, whatever its rounding: that much more is carried. Not where the surface ends.
  const auto lado = [](float hasta, uint32_t corte, uint32_t todo) {
    const uint32_t n = std::min(uint32_t(std::min(hasta, 8192.0f)), corte);
    return n >= todo ? todo : n < 64 ? 0 : (n & ~7u) - 8;
  };
  if (microcodigo == 0x02B9A7C2F5BCCB58ull && tipo == uint32_t(xenos::PrimitiveType::kQuadList) && cuenta == 4 && (vte & 0x33F) == 0x03F) {
    // The water's ripple picture: a quad whose corners the shader makes from the vertex number, c254.xy and c255.xyz. Its
    // old content, in another format, was carried over every frame.
    const float* c = reinterpret_cast<const float*>(r + kRegConstantesVs);
    const float a = c[254 * 4], b = c[254 * 4 + 1];
    float x[4], y[4];
    for (uint32_t v = 0; v < 4; ++v) {
      const bool uno = float(v) + c[255 * 4] == 0.0f, dos = float(v) + c[255 * 4 + 1] == 0.0f, tres = float(v) + c[255 * 4 + 2] == 0.0f;
      x[v] = tres ? a : uno || !dos ? b : a;
      y[v] = tres || uno ? b : a;
    }
    bool entero = std::min(a, b) == -1.0f && std::max(a, b) == 1.0f;
    for (uint32_t v = 0; v < 4; ++v) {  // around the edge: each corner differs from the next in one axis
      entero = entero && (x[v] != x[(v + 1) & 3]) != (y[v] != y[(v + 1) & 3]) && (x[v] != x[(v + 2) & 3] && y[v] != y[(v + 2) & 3]);
    }
    const float ex = Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE)]), ox = Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE) + 1]);
    const float ey = Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE) + 2]), oy = Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_XSCALE) + 3]);
    if (entero && ox - std::abs(ex) <= 0.0f && oy - std::abs(ey) <= 0.0f && ox + std::abs(ex) >= 64.0f && oy + std::abs(ey) >= 64.0f) {
      covered_width_ = lado(ox + std::abs(ex), br & 0x3FFF, pitch);
      covered_height_ = lado(oy + std::abs(ey), (br >> 16) & 0x3FFF, UINT32_MAX);
    }
    return;
  }
  if (tipo != uint32_t(xenos::PrimitiveType::kRectangleList) || cuenta != 3) {
    return;
  }
  float minimo[2], maximo[2];
  if (!ScreenRectangle(p, microcodigo, minimo, maximo)) {
    return;
  }
  if (minimo[0] > 0.0f || minimo[1] > 0.0f || maximo[0] < 64.0f || maximo[1] < 64.0f) {
    return;
  }
  covered_width_ = lado(maximo[0], br & 0x3FFF, pitch);
  covered_height_ = lado(maximo[1], (br >> 16) & 0x3FFF, UINT32_MAX);
}

// True if only `plant_runs_` is to be drawn, maybe nothing. `indices`: null for a draw without them.
bool RenderDk::CullPlants(const PeticionDibujo& p, uint32_t cuenta, const uint8_t* indices, bool indices32,
                               xenos::Endian orden) {
  const auto cual = std::find(std::begin(kVsPlants), std::end(kVsPlants), p.vs->huella);
  if (cual == std::end(kVsPlants)) {
    return false;
  }
  const uint32_t* r = p.registros;
  const float* c = reinterpret_cast<const float*>(r + kRegConstantesVs);
  const uint32_t* f94 = r + kRegFetch + 94 * 2;
  const float per_plant = c[242 * 4];
  if (!(per_plant >= 3.0f && per_plant <= 4096.0f) || per_plant != std::floor(per_plant) ||
      (f94[0] & 0x3) != uint32_t(xenos::FetchConstantType::kVertex) ||
      uint64_t(f94[0] & 0x1FFFFFFC) + uint64_t((f94[1] >> 2) & 0xFFFFFF) * 4 > kMemoriaFisica) {
    return false;
  }
  const uint32_t vertices = uint32_t(per_plant);
  uint32_t cada = vertices;
  if (indices) {
    if (orden != (indices32 ? xenos::Endian::k8in32 : xenos::Endian::k8in16)) {
      return false;
    }
    // The whole buffer is read once; then its ends each frame, and all of it again every 128.
    const uint32_t bytes = cuenta * (indices32 ? 4 : 2), extremo = std::min(bytes, 64u);
    const uint64_t clave = (uint64_t(uint32_t(uintptr_t(indices))) << 32) ^ (uint64_t(cuenta) << 13) ^ vertices ^ (uint64_t(indices32) << 31);
    const uint64_t firma = XXH3_64bits_withSeed(indices + bytes - extremo, extremo, XXH3_64bits(indices, extremo));
    PlantIndices& known = plant_indices_[clave];
    if (!known.fotograma || known.firma != firma || fotograma_ >= known.fotograma + 128) {
      known.firma = firma;
      known.fotograma = fotograma_ + 1;
      const uint32_t primero = indices32 ? __builtin_bswap32(*reinterpret_cast<const uint32_t*>(indices))
                                         : __builtin_bswap16(*reinterpret_cast<const uint16_t*>(indices));
      known.cada = primero >= vertices ? 0
                    : indices32         ? IndicesPerPlant<uint32_t>(indices, cuenta, vertices)
                                        : IndicesPerPlant<uint16_t>(indices, cuenta, vertices);
    }
    cada = known.cada;
  }
  if (!cada) {
    return false;
  }
  const uint32_t plants = (cuenta + cada - 1) / cada;
  plants_ += plants;
  if (!PlantsInView(c, cual == kVsPlants + 1, memoria_.TranslatePhysical(f94[0] & 0x1FFFFFFC), (f94[1] >> 2) & 0xFFFFFF,
                       static_cast<xenos::Endian>(f94[1] & 0x3), plants, (cada & 0x1) == 0, plant_runs_)) {
    plants_drawn_ += plants;
    return false;
  }
  for (auto& [desde, n] : plant_runs_) {
    plants_drawn_ += n;
    desde *= cada;
    n = std::min(n * cada, cuenta - desde);
  }
  plant_runs_total_ += plant_runs_.size();
  return true;
}

void RenderDk::LogWaterPatches(const uint8_t* datos, uint32_t parches, xenos::Endian orden, uint32_t base, uint32_t removed_count) {
  if (!rex::x360::GetDekoSettings().perfil_gpu_s.Get() || patch_log_lines_ >= 400) {
    return;
  }
  uint32_t zeros = 0, minimos = 0, raros = 0;
  for (uint32_t i = 0; i < parches * 3; ++i) {
    uint32_t palabra;
    std::memcpy(&palabra, datos + size_t(i) * 4, 4);
    const float f = Flotante(xenos::GPUSwap(palabra, orden));
    zeros += f == 0.0f;
    minimos += f > 0.0f && f <= 1.0f;
    raros += !(f >= 0.0f && f <= 64.0f);
  }
  // A line when the number of patches changes, or those out of view (by 64) or with factors that make no sense; twenty a second at most.
  const std::array<uint32_t, 3> ahora = {parches, zeros, raros * 65536 + removed_count / 64};
  auto& [antes, cuando] = patches_logged_[base];
  if (ahora == antes || fotograma_ < cuando + 2) {
    return;
  }
  antes = ahora;
  cuando = fotograma_;
  ++patch_log_lines_;
  REXLOG_CAT_INFO(rex::log::deko, "[deko3d] patches at {:08X}, frame {}: {}; factors: {} zero, {} up to 1, {} invalid; {} out of view, {} indices", base,
                  fotograma_, parches, zeros, minimos, raros, removed_count, indices_parche_.size());
}

bool RenderDk::EmpezarPase(const uint64_t claves[5], uint32_t pitch) {
  TerminarPase();  // the deferred sky belongs to the pass that ends here
  const bool interfaz = EsPaseInterfaz(claves, pitch);
  std::array<ImagenDk*, 5> imagenes{};
  for (uint32_t i = 0; i < 4; ++i) {
    if (claves[i]) {
      imagenes[i] = DestinoColor(uint32_t(claves[i] >> 24) & 0xFFF, uint32_t(claves[i] >> 16) & 0xF, pitch, false, interfaz);
      if (!imagenes[i]) {
        return Rechazar(40, "no hay destino de color");
      }
    }
  }
  if (claves[4]) {
    imagenes[4] = DestinoProfundidad(uint32_t(claves[4] >> 24) & 0xFFF, uint32_t(claves[4] >> 16) & 0x1, pitch);
    if (!imagenes[4]) {
      return Rechazar(41, "no hay destino de profundidad");
    }
  }
  // A target whose content a resolve without copy gave away gets it back before it is drawn on (the shadow map's car
  // pass, while the shadow minimum applies, gets a pending clear instead).
  for (ImagenDk* imagen : imagenes) {
    if (imagen) {
      AntesDeCambiarDestino(imagen);  // the front buffer still painted from it gets its copy first
      RestaurarContenido(*imagen, false);
      if (!imagen->profundidad) {
        TraerBaldosas(*imagen, imagen->alto);  // the tiles other targets wrote over since it was last drawn on
      }
    }
  }
  // Real 4x MSAA (CompaneraMs): a 4x pass draws into the companions, each packed from sample space first unless a
  // pending clear will cover it (done right after binding, on the companion).
  static const bool msaa_real = rex::x360::GetDekoSettings().msaa_real.Get();
  std::array<ImagenDk*, 5> ms{};
  bool pase_ms = false;
  if (msaa_real && fs_ms_validos_) {
    // Only the large ones (Halo 3's menu G-buffer, 2320 samples wide): where shading every sample cost the most. The
    // small 4x passes of the game (effects, 280-600 pixels) stay in sample space.
    for (uint32_t i = 0; i < 5; ++i) {
      pase_ms |= claves[i] && ((claves[i] >> 20) & 0x3) == 2 && (claves[i] & 0xFFFF) >= 1600 && !imagenes[i]->una_muestra;
    }
    for (uint32_t i = 0; i < 5 && pase_ms; ++i) {
      if (imagenes[i] && !(ms[i] = CompaneraMs(*imagenes[i]))) {
        pase_ms = false;
      }
    }
    if (pase_ms) {
      // The rows a 4x pass can reach: what fits in the EDRAM before the next bound target's base (as Dibujar clips
      // its draws), in sample rows (16 per tile row).
      uint32_t limite = UINT32_MAX;
      for (uint32_t i = 0; i < 5; ++i) {
        if (!claves[i]) {
          continue;
        }
        const uint32_t base = uint32_t(claves[i] >> 24) & 0xFFF, formato = uint32_t(claves[i] >> 16) & 0xF;
        uint32_t fin = 2048;
        for (uint32_t k = 0; k < 5; ++k) {
          const uint32_t otra = uint32_t(claves[k] >> 24) & 0xFFF;
          if (claves[k] && otra > base) {
            fin = std::min(fin, otra);
          }
        }
        const bool doble = i < 4 && (formato == 5 || formato == 7 || formato == 15);
        const uint32_t losas = ((uint32_t(claves[i] & 0xFFFF) + 79) / 80) * (doble ? 2 : 1);
        if (!franja_pase_ && losas && fin > base) {
          limite = std::min(limite, Escalar((fin - base) / losas * 16, imagenes[i] ? imagenes[i]->octavos : 8));
        }
      }
      for (uint32_t i = 0; i < 5; ++i) {
        if (ImagenDk* im = imagenes[i]) {
          if (im->s_nueva) {
            if (!im->borrado_pendiente) {  // a pending clear covers it on the companion
              EmpaquetarMs(*im, *ms[i], std::min(im->alto_usado ? im->alto_usado : im->alto, limite));
            }
            im->s_nueva = false;
          }
          im->ms_nueva = true;
        }
      }
      ++ms_pases_;
    }
  }
  if (!pase_ms) {
    // Drawn in sample space: what a 4x pass left in a companion comes back first, and this image is the newer copy.
    for (ImagenDk* im : imagenes) {
      if (im) {
        const MotivoMs motivo(ms_motivo_, 7);
        LeerMuestras(*im);
        im->s_nueva = true;
        im->s_motivo = 7;
      }
    }
  }
  ++pase_numero_;
  AntesDe3D();
  // Creating a target records its first clear and forgets the emitted state: the binding comes after.
  uint32_t ancho = UINT32_MAX, alto = UINT32_MAX;
  DkImageView vistas[4];
  const DkImageView* colores[4] = {};
  uint32_t n = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    if (!imagenes[i]) {
      // The targets are bound packed: a gap moves the later ones down a slot, away from the shader output that
      // writes them. Not seen yet; reported if it happens.
      for (uint32_t k = i + 1; k < 4; ++k) {
        if (imagenes[k]) {
          Avisar(42, "destinos de color con un hueco: los siguientes se ligan un hueco antes");
          break;
        }
      }
    }
    if (imagenes[i]) {
      dkImageViewDefaults(&vistas[n], &(pase_ms ? ms[i] : imagenes[i])->imagen);
      // k_8_8_8_8_GAMMA: the Xenos writes it gamma-encoded, and a resolve as 8_8_8_8 copies those bytes on (Halo 3's
      // whole frame). Drawn through the image's sRGB view, so the GPU encodes the same way.
      if (((claves[i] >> 16) & 0xF) == 1 && imagenes[i]->formato == DkImageFormat_RGBA8_Unorm) {
        vistas[n].format = DkImageFormat_RGBA8_Unorm_sRGB;
      }
      imagenes[i]->formato_dibujo = uint8_t((claves[i] >> 16) & 0xF);
      colores[n] = &vistas[n];
      ++n;
      ancho = std::min(ancho, (pase_ms ? ms[i] : imagenes[i])->ancho);
      alto = std::min(alto, (pase_ms ? ms[i] : imagenes[i])->alto);
      imagenes[i]->ms_ligada = pase_ms;
    }
  }
  DkImageView vista_z;
  if (imagenes[4]) {
    dkImageViewDefaults(&vista_z, &(pase_ms ? ms[4] : imagenes[4])->imagen);
    ancho = std::min(ancho, (pase_ms ? ms[4] : imagenes[4])->ancho);
    alto = std::min(alto, (pase_ms ? ms[4] : imagenes[4])->alto);
    imagenes[4]->ms_ligada = pase_ms;
  }
  const uint32_t categoria = CategoriaDeDestino(pitch, claves);  // GPU time by pass type (the C2 report)
  categoria_pase_ = categoria;
  const bool borrar_z = imagenes[4] && imagenes[4]->borrado_pendiente;
  MarcarGpu(borrar_z ? kGpuSubBorradoPase : categoria);
  DkCmdBuf cmd = nucleo_.comandos();
  dkCmdBufBindRenderTargets(cmd, colores, n, imagenes[4] ? &vista_z : nullptr);
  if (pase_ms) {
    DkMultisampleState cuatro;
    dkMultisampleStateDefaults(&cuatro);
    cuatro.mode = DkMsMode_4x;
    cuatro.rasterizerMode = DkMsMode_4x;
    const DkSampleLocation sitios[4] = {{0.25f, 0.25f}, {0.75f, 0.25f}, {0.25f, 0.75f}, {0.75f, 0.75f}};
    dkMultisampleStateSetLocations(&cuatro, sitios, 4);  // as DibujarRectanguloMs packs them
    dkCmdBufBindMultisampleState(cmd, &cuatro);
  }
  ms_activo_ = pase_ms;
  // The clears the game asked for when it resolved, done now that the targets are bound (nfsmw_dk_borrado_z_aplazado,
  // nfsmw_dk_borrado_color_aplazado): the depth's ZCULL data starts the pass valid. Only the useful area.
  bool borrado = false;
  for (uint32_t i = 0, indice = 0; i < 4; ++i) {
    if (imagenes[i]) {
      if (imagenes[i]->borrado_pendiente) {
        if (!borrado && !borrar_z) {
          MarcarGpu(kGpuSubBorradoPase);
        }
        imagenes[i]->borrado_pendiente = false;
        BorrarFilas(*imagenes[i], indice, 0, AltoDeBorrado(*imagenes[i]));
        borrado = true;
      }
      ++indice;
    }
  }
  if (borrar_z) {
    ImagenDk& z = *imagenes[4];
    z.borrado_pendiente = false;
    BorrarFilas(z, 0, 0, AltoDeBorrado(z));
    borrado = true;
  }
  if (borrado) {
    MarcarGpu(categoria);
    g_.valido = false;  // the scissor is the clear's: this draw emits all of its state again
  }
  imagenes_pase_ = imagenes;
  // A new pass for the deferred sky's "first draw of the pass" only when the targets change, not when the same ones
  // are bound again after a copy.
  if (borrar_z || std::memcmp(claves_pase_previo_, claves, sizeof(claves_pase_previo_)) != 0) {
    std::copy(claves, claves + 5, claves_pase_previo_);
    dibujos_en_pase_ = 0;
  }
  // nfsmw_nativo_sombra_minimo: if this is the car pass of the shadow map, its draws are checked.
  const bool solo_profundidad = pitch >= kLadoSombrasDibujos && claves[4] && !claves[0] && !claves[1] && !claves[2] &&
                                !claves[3];
  pase_coches_sombra_ = imagenes[4] && PaseDeCochesSombra(imagenes[4], solo_profundidad);
  std::copy(claves, claves + 5, g_.pase);
  g_.pase_valido = true;
  g_.pase_ancho = ancho;
  g_.pase_alto = alto;
  ++serie_imagenes_;  // a new pass: the framing cache keys on it
  g_.pase_serie = serie_imagenes_;
  // A 4x MSAA surface (Dibujar): 2x2 samples a pixel.
  pase_escala_ = 1.0f;
  pase_octavos_ = 8;
  for (uint32_t i = 0; i < 5; ++i) {
    if (!claves[i]) {
      continue;
    }
    if (!pase_ms && ((claves[i] >> 20) & 0x3) == 2) {  // in the companions the pass is at pixel scale
      pase_escala_ = 2.0f;
    }
    pase_octavos_ = imagenes[i]->octavos;  // the same for all: it goes by the pitch
  }
  pase_escala_ *= float(pase_octavos_) * 0.125f;
  return true;
}

// ---- The deferred sky

void RenderDk::EmitirCieloPendiente() {
  if (!cielo_pendiente_) {
    return;
  }
  cielo_pendiente_ = false;
  ++cielo_emitidos_;
  const CieloDk& c = cielo_;
  const Grabado& e = c.estado;
  DkCmdBuf cmd = nucleo_.comandos();
  // Everything it would have emitted in its own place, from what it left in g_; then nothing tracked holds.
  const DkShader* shaders[2] = {e.vs, e.ps};
  dkCmdBufBindShaders(cmd, DkStageFlag_GraphicsMask, shaders, 2);
  dkCmdBufBindRasterizerState(cmd, &e.raster);
  dkCmdBufBindColorState(cmd, &e.color);
  dkCmdBufBindColorWriteState(cmd, &e.mascaras);
  for (uint32_t i = 0; i < 4; ++i) {
    if ((e.color.blendEnableMask >> i) & 0x1) {
      dkCmdBufBindBlendState(cmd, i, &e.mezclas[i]);
    }
  }
  dkCmdBufBindDepthStencilState(cmd, &e.profundidad);
  if (e.profundidad.stencilTestEnable) {
    dkCmdBufSetStencil(cmd, DkFace_Front, uint8_t(e.stencil[0] >> 16), uint8_t(e.stencil[0]), uint8_t(e.stencil[0] >> 8));
    dkCmdBufSetStencil(cmd, DkFace_Back, uint8_t(e.stencil[1] >> 16), uint8_t(e.stencil[1]), uint8_t(e.stencil[1] >> 8));
  }
  dkCmdBufSetBlendConst(cmd, e.mezcla_constante[0], e.mezcla_constante[1], e.mezcla_constante[2],
                        e.mezcla_constante[3]);
  if (e.raster.depthBiasEnableMask) {
    dkCmdBufSetDepthBias(cmd, e.sesgo[0], 0.0f, e.sesgo[1]);
  }
  dkCmdBufSetPrimitiveRestart(cmd, e.reinicio, 0xFFFFFFFFu);
  const DkViewport v = {e.viewport[0], e.viewport[1], e.viewport[2], e.viewport[3], e.viewport[4], e.viewport[5]};
  dkCmdBufSetViewports(cmd, 0, &v, 1);
  const DkViewportSwizzle sw = {DkSwizzle_PositiveX, e.volteado ? DkSwizzle_NegativeY : DkSwizzle_PositiveY,
                                DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
  dkCmdBufSetViewportSwizzles(cmd, 0, &sw, 1);
  dkCmdBufSetScissors(cmd, 0, &e.tijera, 1);
  dkCmdBufBindVtxAttribState(cmd, e.entrada->atributos.data(), e.entrada->n_atributos);
  dkCmdBufBindVtxBufferState(cmd, e.entrada->estado_bufers.data(), uint32_t(e.entrada->enlaces.size()));
  if (e.n_texturas) {
    dkCmdBufBindTextures(cmd, DkStage_Fragment, 0, e.texturas.data(), e.n_texturas);
  }
  dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, e.ubo[0], kUboBytesVs);
  dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 1, e.ubo[1], kUboBytesPs);
  dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 2, e.ubo[2], kUboBytesCompartidas);
  dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 2, e.ubo[2], kUboBytesCompartidas);
  for (uint32_t b = 0; b < c.n_bufers; ++b) {
    dkCmdBufBindVtxBuffers(cmd, b, &c.bufers[b], 1);  // one per call (deko3d 0.5.0, see Dibujar)
  }
  if (c.con_indices) {
    dkCmdBufBindIdxBuffer(cmd, c.indices_de_16 ? DkIdxFormat_Uint16 : DkIdxFormat_Uint32, c.indices);
    dkCmdBufDrawIndexed(cmd, c.primitiva, c.n_indices, 1, 0, -int32_t(c.vmin), 0);
  } else {
    dkCmdBufDraw(cmd, c.primitiva, c.cuenta, 1, 0, 0);
  }
  ++dibujos_en_pase_;
  // The next draw emits all of its own state again; the pass stays bound. What it compares without g_.valido (the
  // shaders and the uniform buffers) is what the sky left bound.
  g_.valido = false;
  g_.vs = e.vs;
  g_.ps = e.ps;
  g_.gs = nullptr;
  std::copy(std::begin(e.ubo), std::end(e.ubo), std::begin(g_.ubo));
}

// Once per frame (Presentar): the guard counts the frames in which the dome appears.
void RenderDk::CerrarFotogramaDeLaGuardiaDelCielo() {
  const uint32_t en_este = cielo_guardia_en_fotograma_;
  cielo_guardia_en_fotograma_ = 0;
  if (cielo_guardia_ != kCieloMirando || en_este == 0) {
    return;  // a frame without the dome (menus, loading) says nothing
  }
  cielo_guardia_max_ = std::max(cielo_guardia_max_, en_este);
  if (en_este == 1) {
    ++cielo_guardia_con_uno_;
  }
  if (++cielo_guardia_fotogramas_ < kCieloFotogramasPrueba) {
    return;
  }
  if (cielo_guardia_max_ == 1 && cielo_guardia_con_uno_ >= kCieloFotogramasPrueba) {
    cielo_guardia_ = kCieloAplazando;
    REXLOG_CAT_INFO(rex::log::deko, "[deko3d] cielo: guardia SUPERADA ({} fotogramas con exactamente un domo, nunca dos); se aplaza el "
                "cielo de la escena a partir de ahora",
                cielo_guardia_con_uno_);
  } else {
    cielo_guardia_ = kCieloDescartado;
    REXLOG_CAT_WARN(rex::log::deko, "[deko3d] cielo: guardia NO superada (maximo {} domos en un fotograma, {} de {} con uno); no se "
                "aplaza nada",
                cielo_guardia_max_, cielo_guardia_con_uno_, cielo_guardia_fotogramas_);
  }
}

// ---- Shaders

// gpu.deko.escena_octavos under 8. A resolved texture is then smaller than the game thinks, and the helpers that work in
// texels (the unnormalized coordinates of Halo 3's lighting passes, the bilinear weights) ask the texture for its size:
// their calls go to versions that take the game's, from the scale in the slot's sign word (bits 16-23, 0 = none). Here and
// not in the prelude, whose hash stamps every cached shader.
static constexpr std::string_view kDenorm = "xeno_denorm2D(s", kPesos = "getWeights2D(s";
static size_t PrincipioDeMain(std::string_view glsl) { return glsl.find("void main()"); }
static bool LeeEnTexeles(std::string_view glsl) {
  const size_t m = PrincipioDeMain(glsl);
  return m != std::string_view::npos &&
         (glsl.find(kDenorm, m) != std::string_view::npos || glsl.find(kPesos, m) != std::string_view::npos);
}
// xeno_denorm2D(s10_Texture2DDescriptorIndex, uv) -> ((uv) * s10_InvTamano), for the slots the shared block has: the size
// is there already, and textureSize is a trip to the texture unit for every pixel. Returns how many; `glsl` may be null
// to only count them.
uint32_t UseSentSizes(std::string_view texto, std::string* glsl) {
  constexpr std::string_view kSuffix = "_Texture2DDescriptorIndex, ";
  uint32_t replaced = 0;
  size_t copied_to = 0;
  std::string salida;
  for (size_t at = PrincipioDeMain(texto); at != std::string_view::npos;) {
    at = texto.find(kDenorm, at);
    if (at == std::string_view::npos) {
      break;
    }
    size_t i = at + kDenorm.size();
    uint32_t ranura = 0;
    const size_t numero = i;
    while (i < texto.size() && texto[i] >= '0' && texto[i] <= '9' && i < numero + 2) {
      ranura = ranura * 10 + uint32_t(texto[i++] - '0');
    }
    if (i == numero || ranura >= 16 || texto.substr(i, kSuffix.size()) != kSuffix) {
      at = i;
      continue;
    }
    i += kSuffix.size();
    const size_t uv = i;
    for (int open_parens = 1; i < texto.size(); ++i) {
      open_parens += texto[i] == '(' ? 1 : texto[i] == ')' ? -1 : 0;
      if (!open_parens) {
        break;
      }
    }
    if (i >= texto.size()) {
      break;
    }
    if (glsl) {
      salida.append(texto.substr(copied_to, at - copied_to)).append("((").append(texto.substr(uv, i - uv));
      salida.append(") * s").append(std::to_string(ranura)).append("_InvTamano)");
      copied_to = i + 1;
    }
    ++replaced;
    at = i + 1;
  }
  if (glsl && replaced) {
    salida.append(texto.substr(copied_to));
    *glsl = std::move(salida);
  }
  return replaced;
}
// The booleans a translated pixel shader uses (bit 16 + N of g_Booleans: g_bN); 0 if it uses them in some other way.
constexpr std::string_view kBooleansName = "g_Booleans", kBooleanUse = "g_Booleans & g_b";
uint32_t UsedBooleans(std::string_view texto) {
  uint32_t usados = 0;
  size_t at = PrincipioDeMain(texto);
  if (at == std::string_view::npos) {
    return 0;
  }
  while ((at = texto.find(kBooleansName, at)) != std::string_view::npos) {
    if (texto.substr(at, kBooleanUse.size()) != kBooleanUse) {
      return 0;
    }
    at += kBooleanUse.size();
    uint32_t n = 0;
    const size_t numero = at;
    while (at < texto.size() && texto[at] >= '0' && texto[at] <= '9' && at < numero + 2) {
      n = n * 10 + uint32_t(texto[at++] - '0');
    }
    if (at == numero || n >= 16) {
      return 0;
    }
    usados |= 1u << (16 + n);
  }
  return usados;
}
// The values of the `usados` booleans, packed from bit 0, and back.
uint32_t PackBooleans(uint32_t valores, uint32_t usados) {
  uint32_t packed_values = 0;
  for (uint32_t k = 0; usados; usados &= usados - 1, ++k) {
    packed_values |= ((valores >> std::countr_zero(usados)) & 0x1) << k;
  }
  return packed_values;
}
void BakeBooleans(std::string& glsl, uint32_t usados, uint32_t packed_values) {
  uint32_t valores = 0;
  for (uint32_t resto = usados, k = 0; resto; resto &= resto - 1, ++k) {
    valores |= ((packed_values >> k) & 0x1) << std::countr_zero(resto);
  }
  const std::string fijo = std::to_string(valores) + "u";
  for (size_t at = PrincipioDeMain(glsl); (at = glsl.find(kBooleansName, at)) != std::string::npos; at += fijo.size()) {
    glsl.replace(at, kBooleansName.size(), fijo);
  }
}
static void TexelesDelJuego(std::string& glsl) {
  const size_t m = PrincipioDeMain(glsl);
  if (m == std::string::npos) {
    return;
  }
  // xeno_denorm2D(s10_Texture2DDescriptorIndex, uv) -> xeno_denorm2D_juego(10, s10_Texture2DDescriptorIndex, uv)
  for (size_t at = glsl.find(kDenorm, m); at != std::string::npos; at = glsl.find(kDenorm, at + 1)) {
    const size_t numero = at + kDenorm.size();
    size_t fin = numero;
    while (fin < glsl.size() && glsl[fin] >= '0' && glsl[fin] <= '9') ++fin;
    glsl.replace(at, kDenorm.size(), "xeno_denorm2D_juego(" + glsl.substr(numero, fin - numero) + ", s");
  }
  for (size_t at = glsl.find(kPesos, m); at != std::string::npos; at = glsl.find(kPesos, at + 1)) {
    glsl.replace(at, kPesos.size(), "getWeights2D_juego(s");
  }
  glsl.insert(m,
              "vec2 xeno_tamano_juego(sampler2D t, int s) {\n"
              "  uint k = (NFSMW_COMPARTIDA_UINT(512 + (s & 31) * 4) >> 16) & 0xFFu;\n"
              "  vec2 v = vec2(textureSize(t, 0));\n"
              "  return k != 0u ? v * (8.0 / float(k)) : v;\n"
              "}\n"
              "vec2 xeno_denorm2D_juego(int s, sampler2D t, vec2 uv) { return uv / xeno_tamano_juego(t, s); }\n"
              "vec4 getWeights2D_juego(sampler2D t, int s, vec2 uv, vec2 offset, vec2 invSize) {\n"
              "  vec2 f = fract(uv * xeno_tamano_juego(t, s) + offset - 0.5);\n"
              "  return vec4(isnan(uv.x) ? 0.0 : f.x, isnan(uv.y) ? 0.0 : f.y, 0.0, 0.0);\n"
              "}\n");
}

// deko_diagnostico_magenta: main becomes xeno_main_original, and a new main runs it and then writes opaque magenta to
// every `layout(location = N) out vec4` the text declares (SPIRV-Cross's and the translator's alike).
static void PintarMagenta(std::string& glsl) {
  const size_t m = glsl.find("void main()");
  if (m == std::string::npos) {
    return;
  }
  std::string salidas;
  for (size_t at = glsl.find("layout(location = "); at != std::string::npos; at = glsl.find("layout(location = ", at + 1)) {
    const size_t fin = glsl.find(';', at);
    const size_t out = glsl.find(") out ", at);
    if (fin == std::string::npos || out == std::string::npos || out > fin) {
      continue;
    }
    const size_t nombre = glsl.rfind(' ', fin) + 1;
    salidas += "  " + glsl.substr(nombre, fin - nombre) + " = vec4(1.0, 0.0, 1.0, 1.0);\n";
  }
  glsl.replace(m, 11, "void xeno_main_original()");
  glsl += "\nvoid main() {\n  xeno_main_original();\n" + salidas + "}\n";
}

RenderDk::InfoShader& RenderDk::InfoDe(const EntradaShader& entrada) {
  if (entrada.renderizador.dueno == &entrada) {
    InfoShader& conocida = *static_cast<InfoShader*>(entrada.renderizador.datos);
    if (conocida.interpoladores_listos) {
      return conocida;
    }
  }
  InfoShader& info = info_shaders_[&entrada];  // it stays where it is
  entrada.renderizador = {&entrada, &info};
  if (!entrada.glsl.empty()) {
    // Translated at run time: the text says what it reads, and its hash is the DKSH cache key.
    if (!info.interpoladores_listos) {
      info.huella = XXH3_64bits(entrada.glsl.data(), entrada.glsl.size());
      info.mascara = deko::MascaraTraductor(entrada.vertices);
      const deko::GlslDeko g = deko::GlslDeTraductor(entrada.glsl, entrada.vertices, 0);
      info.interpoladores = entrada.vertices ? 0 : g.interpoladores;
      info.outputs_written = entrada.vertices ? g.interpoladores : 0;
      info.ubos = g.ubos;
      info.buffers = g.buffers;
      info.slots_vf = g.slots_vf;
      info.zancada_vf = g.zancada_vf;
      info.minimo_vf = g.minimo_vf;
      info.maximo_vf = g.maximo_vf;
      if (!g.atributos_vf.empty() && entrada.elementos.empty()) {
        info.buffers_atributos = g.buffers_atributos;
        info.por_atributos = std::make_unique<EntradaVerticesDk>();
        EntradaVerticesDk& e = *info.por_atributos;
        std::array<uint32_t, 16> enlace_de{};
        for (uint32_t b = 0; b < 16; ++b) {
          if ((g.buffers_atributos >> b) & 0x1) {
            enlace_de[b] = uint32_t(e.enlaces.size());
            e.estado_bufers[e.enlaces.size()] = {g.zancada_vf[b] * 4, 0};
            e.enlaces.push_back({g.slots_vf[b], g.zancada_vf[b] * 4});
          }
        }
        e.n_atributos = uint32_t(g.atributos_vf.size());
        for (uint32_t n = 0; n < e.n_atributos; ++n) {
          const deko::GlslDeko::AtributoVf& a = g.atributos_vf[n];
          DkVtxAttribState& s = e.atributos[n];
          s = Ceros<DkVtxAttribState>();
          s.bufferId = enlace_de[a.enlace];
          s.offset = a.offset;
          bool r11g11b10 = false;
          DkVtxAttribSize tamano;
          DkVtxAttribType tipo;
          if (!a.formato) {
            s.size = a.palabras == 1 ? DkVtxAttribSize_1x32 : a.palabras == 2 ? DkVtxAttribSize_2x32 : DkVtxAttribSize_4x32;
            s.type = DkVtxAttribType_Uint;
          } else if (!AtributoDe(a.formato, false, a.con_signo, a.entero, tamano, tipo, r11g11b10)) {
            info.buffers_atributos = 0;
            info.por_atributos.reset();
            break;
          } else {
            s.size = tamano;
            s.type = tipo;
          }
        }
      }
      info.exporta = entrada.vertices && entrada.glsl.find("xeEscritos |=") != std::string::npos;
      info.exporta_cruda = info.exporta && entrada.glsl.find("xeno_memexport_crudo(") != std::string::npos;
      info.exporta_oculta = entrada.vertices && !info.exporta && EscribeMemoria(entrada.microcodigo);
      info.interpoladores_listos = true;
    }
    return info;
  }
  if (!info.huella) {
    const auto& espirv = entrada.spirv;
    info.huella = deko::HuellaSpirv(espirv);
    info.mascara = deko::MascaraEspecializacion(espirv);
  }
  if (!info.interpoladores_listos) {
    // What the shader reads (a pixel shader's interpolators: the vertex shader variant, as the PC tool does,
    // nfsmw_dksh.cpp), and its UBOs and storage buffers, for both stages.
    const deko::GlslDeko g = deko::SpirvAGlsl(entrada.spirv, 0);
    if (!entrada.vertices) {
      info.interpoladores = g.interpoladores;
    }
    info.ubos = g.ubos;
    info.buffers = g.buffers;
    info.slots_vf = g.slots_vf;
    info.interpoladores_listos = true;
  }
  return info;
}

const DkShader* RenderDk::ShaderDe(const EntradaShader& entrada, uint32_t especializacion, uint32_t salidas,
                                   uint32_t variante_ps, uint64_t firmadas, const uint32_t* signos) {
  InfoShader& info = InfoDe(entrada);
  // The SPIR-V: the library's, or the bright pass replaced by a glow variant (same inputs and constants, so the
  // library shader's mask applies).
  std::span<const uint32_t> espirv(entrada.spirv);
  if (variante_ps && !entrada.glsl.empty()) {
    variante_ps &= kVarianteZTemprana | ~(kVariantSizes - 1);  // the glow variants are SPIR-V (NFS), not text
  }
  if (variante_ps) {
    const std::span<const uint32_t> v = hooks_.SpirvDeVariante(variante_ps);
    if (!v.empty()) {
      espirv = v;
    }
  }
  const uint32_t espec = especializacion & info.mascara;
  if (!(espec & deko::kSpecSinSignos) && !(entrada.vertices && !entrada.glsl.empty())) {
    firmadas = 0;
  }
  if (!uint32_t(firmadas) || entrada.glsl.empty()) {
    signos = nullptr;
  }
  // What tells the sign code of two versions apart: the slots, or the slots with their words.
  uint64_t firma = firmadas;
  if (signos) {
    std::array<uint32_t, 32> palabras{};
    for (uint32_t i = 0; i < 32; ++i) {
      palabras[i] = ((firmadas >> i) & 0x1) ? signos[i] & deko::kSignBits : 0;
    }
    firma = XXH3_64bits_withSeed(palabras.data(), sizeof(palabras), firmadas);
  }
  // The translator's GLSL keeps every vertex shader output (GlslDeTraductor): one variant.
  const bool de_texto = !entrada.glsl.empty();
  const uint32_t variante = entrada.vertices ? (de_texto ? kTodasLasSalidas : salidas) : variante_ps;
  static const bool magenta = rex::x360::GetDekoSettings().diagnostico_magenta.Get();
  // With the scene drawn smaller: the pixel shaders that give coordinates in texels are another code (another key).
  bool en_texeles = false;
  const uint32_t v_ps = entrada.vertices ? 0 : variante_ps;
  auto a_glsl = [&](std::span<const uint32_t> spv, uint32_t v) {
    deko::GlslDeko g =
        !de_texto          ? deko::SpirvAGlsl(spv, espec, v)
        : entrada.vertices ? deko::GlslDeTraductor(entrada.glsl, true, espec, 0, nullptr, ~firmadas)
                           : deko::GlslDeTraductor(entrada.glsl, false, espec, firmadas, signos);
    if (magenta && !entrada.vertices) {
      PintarMagenta(g.glsl);
    }
    if (de_texto && !entrada.vertices && (v_ps & kVariantSizes)) {
      const std::string antes = g.glsl;
      UseSentSizes(antes, &g.glsl);
    }
    if (de_texto && !entrada.vertices && (v_ps & kVariantBooleans)) {
      BakeBooleans(g.glsl, info.booleanos, v_ps >> kBooleanShift);
    }
    if (en_texeles) {
      TexelesDelJuego(g.glsl);
    }
    return g;
  };
  for (const InfoShader::Ultimo& u : info.ultimos) {
    if (u.shader && u.especializacion == espec && u.variante == variante && u.firmadas == firma) {
      return u.shader;
    }
  }
  for (const InfoShader::Ultimo& u : info.stand_ins) {
    if (u.shader && u.arrivals == shader_arrivals_ && u.especializacion == espec && u.variante == variante && u.firmadas == firma) {
      return u.shader;
    }
  }
  // The version that draws for one not compiled yet, remembered until the next compiled shader arrives: finding it took every
  // draw several searches of the cache, 3 to 6 us, and for good where the code memory had no room for the lighter version.
  const auto stand_in = [&](const DkShader* shader) {
    if (shader) {
      info.stand_ins[info.next_stand_in++ % std::size(info.stand_ins)] = {espec, variante, firma, shader, shader_arrivals_};
    }
    return shader;
  };
  const ClaveCargado clave{&entrada, espec, variante, firma};
  if (const auto it = cargados_.find(clave); it != cargados_.end()) {
    if (it->second) {
      info.ultimos[info.siguiente_ultimo++ % std::size(info.ultimos)] = {espec, variante, firma, it->second.get()};
    }
    return it->second.get();
  }
  // Not when the scene starts at its own size: these shaders then keep their entries in a shader pack.
  static const bool escalada = rex::x360::GetDekoSettings().escena_octavos.Get() != 8;
  en_texeles = escalada && !entrada.vertices && de_texto && LeeEnTexeles(entrada.glsl);
  // The magenta diagnostic compiles other code: another key, so the cache never mixes the two.
  const uint64_t huella = (magenta && !entrada.vertices ? info.huella ^ 0xD1A6D1A6D1A6D1A6ull : info.huella) ^
                          (en_texeles ? 0x7E8E17E8E17E8E1Full : 0ull);
  // The slots with sign code are other code too (0, none, changes nothing).
  const deko::CacheDksh::Clave clave_cache{huella ^ (firma * 0x9E3779B97F4A7C15ull), espec, variante};
  char nombre[64];
  std::snprintf(nombre, sizeof(nombre), "%s n%u %08X %08X", entrada.vertices ? "VS" : "PS", entrada.numero, espec,
                variante);
  auto cargar = [&](const std::vector<uint8_t>& dksh) -> const DkShader* {
    auto shader = std::make_unique<DkShader>();
    if (!nucleo_.CargarShader(*shader, dksh, nombre)) {
      shader.reset();
    }
    const DkShader* puntero = shader.get();
    if (puntero) {
      // For the GPU profile: uam's DkshHeader (code_sz at 12, programs_off at 16) and the program header's num_gprs
      // (at 8) and per_warp_scratch_sz (at 20).
      DatosShaderDk datos{info.huella, entrada.numero, espec, variante, entrada.vertices};
      uint32_t cabecera[6] = {};
      if (dksh.size() >= sizeof(cabecera)) {
        std::memcpy(cabecera, dksh.data(), sizeof(cabecera));
        datos.bytes_codigo = cabecera[3];
        uint32_t programa[6] = {};
        if (uint64_t(cabecera[4]) + sizeof(programa) <= dksh.size()) {
          std::memcpy(programa, dksh.data() + cabecera[4], sizeof(programa));
          datos.registros = programa[2];
          datos.scratch = programa[5];
        }
      }
      datos_shaders_[puntero] = datos;
      if (entrada.vertices && (espec & deko::kSpecAtributos)) {
        info.con_atributos.push_back(puntero);
      }
      if (!entrada.vertices) {
        info.inputs_read = (info.inputs_known ? info.inputs_read : 0) | deko::ReadInputs(dksh);
        info.inputs_known = true;
      }
    }
    cargados_.emplace(clave, std::move(shader));
    return puntero;
  };
  if (const std::vector<uint8_t>* dksh = cache_.Buscar(clave_cache)) {
    ++aciertos_cache_;
    cache_sucia_ |= cache_.MarcarUso(clave_cache);  // kept by the file's next writing (FijarSalCache)
    return cargar(*dksh);
  }
  if (std::vector<uint8_t> dksh; cache_.LeerPaquete(clave_cache, dksh)) {
    ++aciertos_cache_;
    return cargar(dksh);
  }
  static const bool en_fondo = rex::x360::GetDekoSettings().compilar_en_fondo.Get();
  if (de_texto && en_fondo) {
    // The lighter versions (outputs cut to what the pixel shader reads, kSpecLean, kSpecPlainTargets): the same image as the
    // ones without, which draw while these compile on the worker, after everything that is missing from the picture.
    const auto ready = [&](uint32_t e, uint64_t f) {
      const deko::CacheDksh::Clave otra{huella ^ (f * 0x9E3779B97F4A7C15ull), e, variante};
      const auto it = cargados_.find({&entrada, e, variante, f});
      return it != cargados_.end() ? it->second != nullptr : cache_.Buscar(otra) || cache_.EnPaquete(otra);
    };
    const auto improve = [&] {
      constexpr uint32_t kCodeForImprovements = 10u * 1024 * 1024;  // of 16: the rest is for what is missing
      if (nucleo_.CodeBytes() >= kCodeForImprovements ||
          !en_fondo_.emplace(XXH3_64bits(&clave_cache, sizeof(clave_cache)), true).second) {
        return;
      }
      deko::GlslDeko g = a_glsl(espirv, kTodasLasSalidas);
      if (g.glsl.empty()) {
        return;
      }
      if (!entrada.vertices && (variante_ps & kVarianteZTemprana)) {
        DeclararZTemprana(g.glsl);
      }
      std::weak_ptr<Bandeja> bandeja = bandeja_;
      compilador_.Encolar(entrada.vertices, std::move(g.glsl), [bandeja, clave_cache](deko::Compilador::Resultado r) {
        if (const auto b = bandeja.lock()) {
          std::lock_guard<std::mutex> cerrojo(b->candado);
          if (r.ok) {
            b->hechas.emplace_back(clave_cache, std::move(r.dksh));
          } else {
            ++b->fallidas;
          }
        }
      }, true);
    };
    constexpr uint32_t kLighter = deko::kSpecLean | deko::kSpecPlainTargets;
    if (entrada.vertices && firma) {
      if (ready(espec, 0) || ready(espec & ~kLighter, 0)) {
        improve();
      }
      return stand_in(ShaderDe(entrada, especializacion, salidas));
    }
    for (const uint32_t sin : {deko::kSpecPlainTargets, deko::kSpecLean, kLighter}) {
      if ((espec & sin) == sin && ready(espec & ~sin, firma)) {
        improve();
        return stand_in(ShaderDe(entrada, especializacion & ~sin, salidas, variante_ps, firmadas, signos));
      }
    }
  }
  if (entrada.vertices && variante != kTodasLasSalidas && en_fondo &&
      cache_.Buscar({info.huella, espec, kTodasLasSalidas})) {
    // The variant with every interpolator draws the same (the pixel shader ignores the rest) while the exact one
    // compiles on the worker; it is not remembered here, so the next draw looks in the cache again.
    const uint64_t h = XXH3_64bits(&clave_cache, sizeof(clave_cache));
    if (en_fondo_.emplace(h, true).second) {
      const deko::GlslDeko g = a_glsl(entrada.spirv, variante);
      if (!g.glsl.empty()) {
        std::weak_ptr<Bandeja> bandeja = bandeja_;
        compilador_.Encolar(true, g.glsl, [bandeja, clave_cache](deko::Compilador::Resultado r) {
          if (const auto b = bandeja.lock()) {
            std::lock_guard<std::mutex> cerrojo(b->candado);
            if (r.ok) {
              b->hechas.emplace_back(clave_cache, std::move(r.dksh));
            } else {
              ++b->fallidas;
            }
          }
        }, true);
      }
    }
    return stand_in(ShaderDe(entrada, especializacion, kTodasLasSalidas));
  }
  if (!entrada.vertices && (variante_ps & kVariantBooleans) && en_fondo) {
    // With the booleans in the code: the version that reads them draws meanwhile, with all the rest it has.
    if (en_fondo_.emplace(XXH3_64bits(&clave_cache, sizeof(clave_cache)), true).second) {
      deko::GlslDeko g = a_glsl(espirv, kTodasLasSalidas);
      if (!g.glsl.empty()) {
        if (variante_ps & kVarianteZTemprana) {
          DeclararZTemprana(g.glsl);
        }
        std::weak_ptr<Bandeja> bandeja = bandeja_;
        compilador_.Encolar(false, std::move(g.glsl), [bandeja, clave_cache](deko::Compilador::Resultado r) {
          if (const auto b = bandeja.lock()) {
            std::lock_guard<std::mutex> cerrojo(b->candado);
            if (r.ok) {
              b->hechas.emplace_back(clave_cache, std::move(r.dksh));
            } else {
              ++b->fallidas;
            }
          }
        }, true);
      }
    }
    return stand_in(ShaderDe(entrada, especializacion, salidas, variante_ps & kWithoutBooleans, firmadas, signos));
  }
  if (signos && en_fondo) {
    // With the sign words in the code: the same image with less of it. Meanwhile the version that reads them draws, if
    // there is one, or the general one.
    if (en_fondo_.emplace(XXH3_64bits(&clave_cache, sizeof(clave_cache)), true).second) {
      deko::GlslDeko g = a_glsl(espirv, kTodasLasSalidas);
      if (!g.glsl.empty()) {
        if (variante_ps & kVarianteZTemprana) {
          DeclararZTemprana(g.glsl);
        }
        std::weak_ptr<Bandeja> bandeja = bandeja_;
        compilador_.Encolar(false, std::move(g.glsl), [bandeja, clave_cache](deko::Compilador::Resultado r) {
          if (const auto b = bandeja.lock()) {
            std::lock_guard<std::mutex> cerrojo(b->candado);
            if (r.ok) {
              b->hechas.emplace_back(clave_cache, std::move(r.dksh));
            } else {
              ++b->fallidas;
            }
          }
        }, true);
      }
    }
    for (const uint32_t v : {variante_ps, variante_ps & ~kVariantSizes, 0u}) {
      const deko::CacheDksh::Clave leida{huella ^ (firmadas * 0x9E3779B97F4A7C15ull), espec, v};
      if (cargados_.contains({&entrada, espec, v, firmadas}) || cache_.Buscar(leida) || cache_.EnPaquete(leida)) {
        return stand_in(ShaderDe(entrada, especializacion, salidas, v, firmadas));
      }
    }
    return stand_in(ShaderDe(entrada, especializacion & ~deko::kSpecSinSignos, salidas));
  }
  if (!entrada.vertices && variante_ps && en_fondo) {
    // A pixel shader variant draws as the library's shader while it compiles on the worker: the same image (early
    // depth only changes speed) or, for the glow, the game's own bright pass for a few frames.
    const uint64_t h = XXH3_64bits(&clave_cache, sizeof(clave_cache));
    if (en_fondo_.emplace(h, true).second) {
      deko::GlslDeko g = a_glsl(espirv, kTodasLasSalidas);
      if (!g.glsl.empty()) {
        if (variante_ps & kVarianteZTemprana) {
          DeclararZTemprana(g.glsl);
        }
        std::weak_ptr<Bandeja> bandeja = bandeja_;
        compilador_.Encolar(false, g.glsl, [bandeja, clave_cache](deko::Compilador::Resultado r) {
          if (const auto b = bandeja.lock()) {
            std::lock_guard<std::mutex> cerrojo(b->candado);
            if (r.ok) {
              b->hechas.emplace_back(clave_cache, std::move(r.dksh));
            } else {
              ++b->fallidas;
            }
          }
        }, true);
      }
    }
    // Early depth alone, if it is there already.
    if (const uint32_t v = variante_ps & ~kVariantSizes; v != variante_ps && v) {
      const deko::CacheDksh::Clave otra{clave_cache.huella, espec, v};
      if (cargados_.contains({&entrada, espec, v, firma}) || cache_.Buscar(otra) || cache_.EnPaquete(otra)) {
        return stand_in(ShaderDe(entrada, especializacion, salidas, v, firmadas));
      }
    }
    return stand_in(ShaderDe(entrada, especializacion, salidas, 0, firmadas));
  }
  if (espec & (deko::kSpecSinSignos | deko::kSpecAtributos) && en_fondo) {
    // The version without the sign code, or with hardware attributes, draws as the general one while it compiles on the
    // worker: the same image.
    constexpr uint32_t kMejoras =
        deko::kSpecSinSignos | deko::kSpecAtributos | deko::kSpecLean | deko::kSpecPlainTargets;
    const uint32_t general = espec & ~kMejoras;
    const deko::CacheDksh::Clave clave_general{huella, general, variante};
    if (cargados_.contains({&entrada, general, variante}) || cache_.Buscar(clave_general) ||
        cache_.EnPaquete(clave_general)) {
      if (en_fondo_.emplace(XXH3_64bits(&clave_cache, sizeof(clave_cache)), true).second) {
        std::weak_ptr<Bandeja> bandeja = bandeja_;
        compilador_.Encolar(entrada.vertices, a_glsl(espirv, kTodasLasSalidas).glsl,
                            [bandeja, clave_cache](deko::Compilador::Resultado r) {
                              if (const auto b = bandeja.lock()) {
                                std::lock_guard<std::mutex> cerrojo(b->candado);
                                if (r.ok) {
                                  b->hechas.emplace_back(clave_cache, std::move(r.dksh));
                                } else {
                                  ++b->fallidas;
                                }
                              }
                            }, true);
      }
      return stand_in(ShaderDe(entrada, especializacion & ~kMejoras, salidas, variante_ps));
    }
  }
  static const bool solo_en_fondo = rex::x360::GetDekoSettings().compilar_solo_en_fondo.Get();
  if ((de_texto || solo_en_fondo) && en_fondo) {
    // Translated at run time (the game's GLSL), or every shader with deko_compilar_solo_en_fondo: compiled on the
    // worker while the draw is skipped, as Xenia does, instead of holding the ring thread (a translated vertex shader
    // takes uam 0.3-2.5 s on the console, and a compile on the spot also waits for the whole queue ahead of it). The
    // next draws find it in the cache once RecogerCompilaciones has added it; one that fails stays skipped.
    const uint64_t h = XXH3_64bits(&clave_cache, sizeof(clave_cache));
    if (en_fondo_.emplace(h, true).second) {
      // Each one with its key: two runs that compile the same shader twice show it (a key that changes between runs).
      static uint32_t anotados = 0;
      if (anotados < 1000) {
        ++anotados;
        REXLOG_CAT_INFO(rex::log::deko, "[deko3d] compilando en segundo plano: {} huella {:016X} microcodigo {:016X}", nombre,
                    clave_cache.huella, entrada.huella);
      }
      deko::GlslDeko g = a_glsl(espirv, entrada.vertices ? variante : kTodasLasSalidas);
      if (!entrada.vertices && (variante_ps & kVarianteZTemprana)) {
        DeclararZTemprana(g.glsl);
      }
      std::weak_ptr<Bandeja> bandeja = bandeja_;
      compilador_.Encolar(entrada.vertices, std::move(g.glsl), [bandeja, clave_cache](deko::Compilador::Resultado r) {
        if (const auto b = bandeja.lock()) {
          std::lock_guard<std::mutex> cerrojo(b->candado);
          if (r.ok) {
            b->hechas.emplace_back(clave_cache, std::move(r.dksh));
          } else {
            ++b->fallidas;
          }
        }
      });
    }
    return nullptr;
  }
  // On the spot (it blocks the ring thread for one compile: ~40-100 ms on the console).
  const uint64_t inicio = deko::AhoraNs();
  deko::GlslDeko g = a_glsl(espirv, entrada.vertices ? variante : kTodasLasSalidas);
  if (g.glsl.empty()) {
    REXLOG_CAT_ERROR(rex::log::deko, "[deko3d] {}: no se pudo pasar a GLSL: {}", nombre, g.error);
    cargados_.emplace(clave, nullptr);
    return nullptr;
  }
  if (!entrada.vertices && (variante_ps & kVarianteZTemprana)) {
    DeclararZTemprana(g.glsl);
  }
  const deko::Compilador::Resultado r = compilador_.Compilar(entrada.vertices, g.glsl);
  if (!r.ok) {
    REXLOG_CAT_ERROR(rex::log::deko, "[deko3d] {}: uam no lo compila: {}", nombre, r.log);
    cargados_.emplace(clave, nullptr);
    return nullptr;
  }
  ++compilados_en_el_acto_;
  if (compilados_en_el_acto_ <= 64) {
    REXLOG_CAT_INFO(rex::log::deko, "[deko3d] {} compilado en el acto en {:.1f} ms ({} bytes de DKSH)", nombre,
                double(deko::AhoraNs() - inicio) / 1e6, r.dksh.size());
  }
  cache_.Anadir(clave_cache, r.dksh);
  ++shader_arrivals_;
  cache_sucia_ = true;
  return cargar(r.dksh);
}

void RenderDk::RecogerCompilaciones() {
  std::vector<std::pair<deko::CacheDksh::Clave, std::vector<uint8_t>>> hechas;
  uint32_t fallidas = 0;
  {
    std::lock_guard<std::mutex> cerrojo(bandeja_->candado);
    hechas.swap(bandeja_->hechas);
    fallidas = bandeja_->fallidas;
    bandeja_->fallidas = 0;
  }
  for (auto& [clave, dksh] : hechas) {
    cache_.Anadir(clave, std::move(dksh));
    ++shader_arrivals_;
    ++compilados_en_fondo_;
    cache_sucia_ = true;
  }
  if (fallidas) {
    REXLOG_CAT_WARN(rex::log::deko, "[deko3d] {} compilaciones en segundo plano fallidas (se sigue con la variante completa)", fallidas);
  }
}

// ---- The draw

bool RenderDk::Dibujar(const PeticionDibujo& p) {
  const uint32_t* r = p.registros;
  if (!r || !p.vs || (p.vs->spirv.empty() && p.vs->glsl.empty())) {
    return false;
  }
  const uint64_t inicio_ns = deko::AhoraNs();
  const uint64_t espera_inicio_ns = nucleo_.NsEsperandoValla();  // waits for the GPU are not recording time
  // Stage times (ns_etapas_), without the waits for the GPU that may happen inside a stage. One draw in kMedirCada, counted
  // that many times: reading the counter a dozen times a draw was itself a cost of every draw.
  constexpr uint32_t kMedirCada = 16;
  const bool medir = dibujos_vistos_++ % kMedirCada == 0;
  uint64_t marca_etapa = inicio_ns, espera_etapa = espera_inicio_ns;
  auto cortar_etapa = [&](uint32_t etapa) {
    if (!medir) return;
    const uint64_t ahora = deko::AhoraNs(), espera = nucleo_.NsEsperandoValla();
    ns_etapas_[etapa] += ((ahora - marca_etapa) - (espera - espera_etapa)) * kMedirCada;
    marca_etapa = ahora;
    espera_etapa = espera;
  };
  franja_pase_ = p.franja_pase;
  // A guest wait for the GPU: the game may rewrite vertex memory it already drew from (DedupeVertices).
  if (const uint32_t sinc = g_sincronizaciones_anillo.load(std::memory_order_relaxed); sinc != dedupe_sinc_vista_) {
    dedupe_sinc_vista_ = sinc;
    dedupe_.Olvidar();
    geometria_.Olvidar();
  }
  // --- Primitive
  const uint32_t modo_edram = r[uint32_t(rex::xenos::Register::RB_MODECONTROL)] & 0x7;
  if (modo_edram != uint32_t(xenos::EDRAMMode::kColorDepth) && modo_edram != 5) {
    return Rechazar(1, "modo EDRAM sin color ni profundidad");
  }
  // Mode 5 (depth only): the Xenos does not run the pixel shader.
  const EntradaShader* ps = modo_edram == uint32_t(xenos::EDRAMMode::kColorDepth) ? p.ps : nullptr;
  if (!ps && modo_edram == uint32_t(xenos::EDRAMMode::kColorDepth)) {
    return false;
  }
  if (ps && ps->spirv.empty() && ps->glsl.empty()) {
    return false;
  }
  const uint32_t iniciador = r[uint32_t(rex::xenos::Register::VGT_DRAW_INITIATOR)];
  const uint32_t tipo = iniciador & 0x3F;
  const uint32_t fuente = (iniciador >> 6) & 0x3;
  const bool indices32 = (iniciador >> 11) & 0x1;
  const uint32_t cuenta = iniciador >> 16;
  if (!cuenta) {
    return true;
  }
  // Direct3D's fast clear: depth-only screen-space rectangles over a colour buffer (BorradoRapidoD3D). The colour part
  // is done there; the depth one waits, or is drawn here if it is not a whole clear (DeferDepthClear).
  if (modo_edram == 5 && tipo == 8 && (r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)] & 0x300) == 0x300) {
    if (BorradoRapidoD3D(r, cuenta) && DeferDepthClear(r, cuenta)) {
      return true;
    }
  }
  DkPrimitive primitiva;
  bool admite_reinicio = false;
  bool rectangulos = false;  // drawn as triangles that gs_rectangulos_ completes
  bool parche = false;       // triangle patches, drawn as the triangles of IndicesDeParches
  switch (tipo) {
    case 1:
      primitiva = DkPrimitive_Points;
      break;
    case 2:
      primitiva = DkPrimitive_Lines;
      break;
    case 3:
      primitiva = DkPrimitive_LineStrip;
      admite_reinicio = true;
      break;
    case 4:
      primitiva = DkPrimitive_Triangles;
      break;
    case 5:
      primitiva = DkPrimitive_TriangleFan;
      admite_reinicio = true;
      break;
    case 6:
      primitiva = DkPrimitive_TriangleStrip;
      admite_reinicio = true;
      break;
    case 8:  // rectangle list: three corners each, the fourth made by the geometry shader
      if (!gs_rectangulos_valido_) {
        return Rechazar(408, "lista de rectangulos sin el geometry shader");
      }
      primitiva = DkPrimitive_Triangles;
      rectangulos = true;
      break;
    case 13:
      primitiva = DkPrimitive_Quads;  // native (the Vulkan backend makes triangle lists of them)
      break;
    default:
      if (tipo >= 16 && tipo <= 18) {  // patches: what each kind asks for, once
        const uint64_t huella_vs = InfoDe(*p.vs).huella;
        const uint32_t estado[] = {iniciador & 0xFFFF, r[uint32_t(rex::xenos::Register::VGT_HOS_CNTL)],
                                   r[uint32_t(rex::xenos::Register::VGT_HOS_MAX_TESS_LEVEL)], r[uint32_t(rex::xenos::Register::VGT_HOS_MIN_TESS_LEVEL)]};
        if (firmas_parche_.size() < 40 &&
            firmas_parche_.insert(XXH3_64bits_withSeed(estado, sizeof(estado), huella_vs)).second) {
          REXLOG_CAT_INFO(rex::log::deko, "[deko3d] clase de parche: tipo {} VS {:016X} PS {:016X} indices {} fuente {} 32 bits {} | HOS {:08X} "
                      "nivel {} a {} | superficie {:08X} color {:08X} Z {:08X}",
                      tipo, huella_vs, ps ? InfoDe(*ps).huella : 0, cuenta, fuente, indices32, estado[1],
                      std::bit_cast<float>(estado[3]), std::bit_cast<float>(estado[2]),
                      r[uint32_t(rex::xenos::Register::RB_SURFACE_INFO)], r[uint32_t(rex::xenos::Register::RB_COLOR_INFO)],
                      r[uint32_t(rex::xenos::Register::RB_DEPTHCONTROL)]);
        }
      }
      const bool con_parches = rex::x360::GetDekoSettings().parches.Get();  // it can change while playing
      if (!con_parches || tipo != uint32_t(xenos::PrimitiveType::kTrianglePatch) || !indices32 || cuenta < 3 ||
          fuente != uint32_t(xenos::SourceSelect::kDMA) ||
          (r[uint32_t(rex::xenos::Register::VGT_HOS_CNTL)] & 0x3) != uint32_t(xenos::TessellationMode::kAdaptive)) {
        return Rechazar(400 + tipo, "tipo de primitiva todavia no soportado");
      }
      primitiva = DkPrimitive_Triangles;
      parche = true;
      break;
  }
  if (fuente == uint32_t(xenos::SourceSelect::kImmediate)) {
    return Rechazar(2, "indices inmediatos");
  }
  const bool sin_recorte = (r[uint32_t(rex::xenos::Register::PA_CL_CLIP_CNTL)] >> 16) & 0x1;
  const uint32_t modo_sc = r[uint32_t(rex::xenos::Register::PA_SU_SC_MODE_CNTL)];
  // A vertex shader that writes memory (memory export: Halo 3's particles): drawn even when it paints nothing.
  InfoShader& info_vs = InfoDe(*p.vs);  // looked up once: a draw asked for it four times
  const bool con_exportacion =
      (info_vs.exporta || info_vs.exporta_oculta) && rex::x360::GetDekoSettings().exportacion_memoria.Get();
  bool exporta = con_exportacion && info_vs.exporta && export_bloque_;
  static const bool export_cpu = rex::x360::GetDekoSettings().export_cpu.Get();
  if (con_exportacion && export_cpu && fuente == uint32_t(xenos::SourceSelect::kAutoIndex)) {
    bool pinta = false;
    if (p.franja_y || ExportarEnCpu(p, r[uint32_t(rex::xenos::Register::VGT_INDX_OFFSET)] & 0xFFFFFF, cuenta, pinta)) {
      if (!pinta) {
        return true;
      }
      exporta = false;  // its exports are done: the GPU only paints
    }
  } else if (con_exportacion && info_vs.exporta_oculta) {
    Avisar(44, "shader que solo exporta en la CPU, dibujado con indices: sus escrituras se pierden");
  }
  if (!exportadas_texturas_.empty()) {
    AvisarTexturasExportadas();
  }
  if (((modo_sc >> 3) & 0x3) == 2 && ((modo_sc >> 5) & 0x7) != 2) {
    return Rechazar(4, "poligonos dibujados como puntos o lineas");
  }
  const EntradaVerticesDk* entrada = EntradaDe(p);
  if (!entrada) {
    return false;
  }

  // --- Render targets and what can be skipped
  uint32_t pitch = r[uint32_t(rex::xenos::Register::RB_SURFACE_INFO)] & 0x3FFF;
  const uint32_t mascara_registro =
      modo_edram == uint32_t(xenos::EDRAMMode::kColorDepth) ? r[uint32_t(rex::xenos::Register::RB_COLOR_MASK)] : 0;
  static constexpr uint32_t kInfoColor[4] = {uint32_t(rex::xenos::Register::RB_COLOR_INFO), uint32_t(rex::xenos::Register::RB_COLOR1_INFO),
                                             uint32_t(rex::xenos::Register::RB_COLOR2_INFO), uint32_t(rex::xenos::Register::RB_COLOR3_INFO)};
  static constexpr uint32_t kMezcla[4] = {uint32_t(rex::xenos::Register::RB_BLENDCONTROL0), uint32_t(rex::xenos::Register::RB_BLENDCONTROL1),
                                          uint32_t(rex::xenos::Register::RB_BLENDCONTROL2), uint32_t(rex::xenos::Register::RB_BLENDCONTROL3)};
  uint64_t claves[5] = {};
  uint32_t mascaras = 0;
  bool hay_destino = false;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t mascara = (mascara_registro >> (i * 4)) & 0xF;
    if (!mascara || !ps || !((ps->salidas >> i) & 0x1)) {
      continue;
    }
    const uint32_t info = r[kInfoColor[i]];
    const uint32_t formato = (info >> 16) & 0xF;
    if (!DestinoComoRgba8(formato)) {
      return Rechazar(200 + formato, "formato de destino de color todavia no soportado");
    }
    // Two targets on one EDRAM base: the lower index is drawn, as in Xenia. One image in two slots is undefined on the
    // GPU. Halo 3's lighting does it (found by halo-3-recomp, https://github.com/george0815/halo-3-recomp, MIT).
    bool repetido = false;
    for (uint32_t j = 0; j < i; ++j) {
      repetido |= claves[j] && (uint32_t(claves[j] >> 24) & 0xFFF) == (info & 0xFFF);
    }
    if (repetido) {
      Avisar(43, "dos destinos de color en la misma base: se dibuja el primero");
      continue;
    }
    claves[i] = (uint64_t(1) << 63) | (uint64_t(info & 0xFFF) << 24) | (uint64_t(formato) << 16) | pitch;
    mascaras |= mascara << (i * 4);
    hay_destino = true;
  }
  const uint32_t control_profundidad = r[uint32_t(rex::xenos::Register::RB_DEPTHCONTROL)];
  // Draws that cannot change a pixel (nfsmw_nativo_saltar_invisibles; the Vulkan backend explains both cases).
  static const bool saltar_invisibles = rex::x360::GetDekoSettings().saltar_invisibles.Get();
  if (saltar_invisibles && mascaras) {
    const uint32_t control_color = r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)];
    const bool alfa_nunca = ((control_color >> 3) & 0x1) && (control_color & 0x7) == 0;
    uint32_t mascaras_utiles = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t mascara_i = (mascaras >> (i * 4)) & 0xF;
      if (!mascara_i) {
        continue;
      }
      const uint32_t m = r[kMezcla[i]] & 0x1FFF1FFF;
      const bool copia_color = (m & 0x1F) == 0 && ((m >> 8) & 0x1F) == 1 && ((m >> 5) & 0x7) == 0;
      const bool copia_alfa = ((m >> 16) & 0x1F) == 0 && ((m >> 24) & 0x1F) == 1 && ((m >> 21) & 0x7) == 0;
      if (((mascara_i & 0x7) != 0 && !copia_color) || ((mascara_i & 0x8) != 0 && !copia_alfa)) {
        mascaras_utiles |= mascara_i << (i * 4);
      }
    }
    if (!mascaras_utiles || alfa_nunca) {
      const bool deja_rastro =
          !alfa_nunca && ((((control_profundidad >> 1) & 0x1) && ((control_profundidad >> 2) & 0x1)) ||
                          (control_profundidad & 0x1));
      if (!deja_rastro && !exporta && !consulta_abierta_) {
        return true;
      }
    }
  }
  // No color to write: the pixel shader only matters if it can discard or writes depth.
  if (!mascaras && ps) {
    const uint32_t control_color = r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)];
    const bool prueba_alfa = ((control_color >> 3) & 0x1) && (control_color & 0x7) != 7;
    static const bool sin_ps_sin_color = rex::x360::GetDekoSettings().sin_ps_sin_color.Get();
    if (!prueba_alfa && !ps->descarta && !(ps->salidas & 0x10)) {
      if (sin_ps_sin_color) {
        ps = nullptr;
      }
    } else if (rex::x360::GetDekoSettings().sombras_sin_vegetacion.Get() && rex::x360::GetDekoSettings().ps_solo_alfa.Get()) {
      // Only the alpha test is left (vegetation in the shadow map): not drawn (nfsmw_sombras_sin_vegetacion).
      return true;
    }
  }
  if (control_profundidad & 0x3) {  // stencil or z
    const uint32_t info = r[uint32_t(rex::xenos::Register::RB_DEPTH_INFO)];
    claves[4] = (uint64_t(1) << 62) | (uint64_t(info & 0xFFF) << 24) | (uint64_t((info >> 16) & 0x1) << 16) | pitch;
    hay_destino = true;
  }
  // 4x MSAA surfaces live in sample space (as the H3Recomp PC port found): a 4x surface's pixel is 2x2 samples of the
  // same EDRAM, so its targets are the images at twice the pitch, drawn with the pass scaled by 2 (EmpezarPase), and
  // its resolves average the samples (Copiar). Direct3D clears a 1x depth buffer through a 4x view half as wide; drawn
  // on an image of its own, the real one kept stale depth (a black box over Halo 3's scene). Halo 3's menu draws its
  // G-buffer at 4x. 2x MSAA (samples one above the other) is not handled.
  if (((r[uint32_t(rex::xenos::Register::RB_SURFACE_INFO)] >> 16) & 0x3) == 2) {
    pitch *= 2;
    for (uint64_t& clave : claves) {
      if (clave) {
        clave = (clave & ~uint64_t(0xFFFF)) | (uint64_t(2) << 20) | pitch;
      }
    }
  }
  // With no target, a memory export runs its vertex shader only: the bound pass stays, nothing is rasterized.
  const bool solo_exportar = exporta && (!hay_destino || !pitch);
  if ((!hay_destino || !pitch) && !solo_exportar) {
    return true;  // writes nothing visible
  }
  const bool destino_sombras = pitch >= 1600 && claves[4] && !claves[0] && !claves[1] && !claves[2] && !claves[3];

  // --- Depth bias (GetPreferredFacePolygonOffset and command_processor.cpp's scale, as the Vulkan backend)
  const uint32_t desplazamiento = r[uint32_t(rex::xenos::Register::VGT_INDX_OFFSET)] & 0xFFFFFF;
  const bool reinicio = admite_reinicio && ((modo_sc >> 21) & 0x1);
  float escala_sesgo = 0.0f, desplazamiento_sesgo = 0.0f;
  if (tipo >= 4) {
    if (((modo_sc >> 11) & 0x1) && !(modo_sc & 0x1)) {
      escala_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE)]);
      desplazamiento_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET)]);
    }
    if (((modo_sc >> 12) & 0x1) && !((modo_sc >> 1) & 0x1) && escala_sesgo == 0.0f && desplazamiento_sesgo == 0.0f) {
      escala_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_BACK_SCALE)]);
      desplazamiento_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_BACK_OFFSET)]);
    }
  } else if ((modo_sc >> 13) & 0x1) {
    escala_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_FRONT_SCALE)]);
    desplazamiento_sesgo = Flotante(r[uint32_t(rex::xenos::Register::PA_SU_POLY_OFFSET_FRONT_OFFSET)]);
  }
  float sesgo[2] = {desplazamiento_sesgo * (((r[uint32_t(rex::xenos::Register::RB_DEPTH_INFO)] >> 16) & 0x1)
                                                ? float(uint32_t(1) << 24)
                                                : float((uint32_t(1) << 24) - 1)),
                    escala_sesgo * (1.0f / 16.0f)};
  if (destino_sombras && tipo >= 4 && sesgo[0] == 0.0f && sesgo[1] == 0.0f) {
    sesgo[0] = float(rex::x360::GetDekoSettings().sombras_sesgo_constante.Get()) * 1000.0f;
    sesgo[1] = float(rex::x360::GetDekoSettings().sombras_sesgo_pendiente.Get()) * 0.1f;
  }
  const bool con_sesgo = sesgo[0] != 0.0f || sesgo[1] != 0.0f;

  // --- Vertex range and indices
  uint32_t vmin = UINT32_MAX;
  uint32_t vmax = 0;
  bool con_indices = false;
  bool indices_de_16 = false;
  uint32_t n_indices = 0;
  // The indices are either in the geometry store already (indices_almacen, with their range), or converted straight
  // into the ring at the upload below, in one pass: here only their range is read (the vertex ranges and the upload
  // space depend on it, and the ring slot may still change before the upload).
  const uint8_t* indices_datos = nullptr;
  xenos::Endian indices_orden = xenos::Endian::kNone;
  uint32_t indice_reinicio = 0;
  deko::AlmacenGeometria::Resultado indices_almacen{};
  if (fuente == uint32_t(xenos::SourceSelect::kDMA)) {
    const uint32_t tamano = r[uint32_t(rex::xenos::Register::VGT_DMA_SIZE)];
    const auto orden = static_cast<xenos::Endian>(tamano >> 30);
    const uint32_t bytes = indices32 ? 4 : 2;
    const uint32_t base = r[uint32_t(rex::xenos::Register::VGT_DMA_BASE)] & ~(bytes - 1);
    if (cuenta > (tamano & 0xFFFFFF) || uint64_t(base & 0x1FFFFFFF) + uint64_t(cuenta) * bytes > kMemoriaFisica) {
      return Rechazar(7, "indices fuera de su bufer");
    }
    const uint8_t* datos = memoria_.TranslatePhysical(base & 0x1FFFFFFF);
    if (parche) {
      if (!entrada->enlaces.empty()) {
        return Rechazar(417, "parches con vertices por atributo");
      }
      patch_offscreen_.clear();
      uint32_t removed_count = 0;
      const uint32_t* f93 = r + kRegFetch + 93 * 2;
      const uint32_t* f95 = r + kRegFetch + 95 * 2;
      if (p.vs->huella == kVsWater && !sin_recorte && !exporta &&
          (f93[0] & 0x3) == uint32_t(xenos::FetchConstantType::kVertex) && (f95[0] & 0x3) == uint32_t(xenos::FetchConstantType::kVertex) &&
          uint64_t(f93[0] & 0x1FFFFFFC) + uint64_t((f93[1] >> 2) & 0xFFFFFF) * 4 <= kMemoriaFisica &&
          uint64_t(f95[0] & 0x1FFFFFFC) + uint64_t((f95[1] >> 2) & 0xFFFFFF) * 4 <= kMemoriaFisica) {
        const float* c = reinterpret_cast<const float*>(r + kRegConstantesVs);
        removed_count = WaterPatchesOffscreen(c, memoria_.TranslatePhysical(f93[0] & 0x1FFFFFFC), (f93[1] >> 2) & 0xFFFFFF,
                             static_cast<xenos::Endian>(f93[1] & 0x3), memoria_.TranslatePhysical(f95[0] & 0x1FFFFFFC),
                             (f95[1] >> 2) & 0xFFFFFF, static_cast<xenos::Endian>(f95[1] & 0x3),
                             int64_t(desplazamiento) + int64_t(std::floor(c[131 * 4])), cuenta / 3, patch_offscreen_);
      }
      IndicesDeParches(datos, cuenta / 3, orden, Flotante(r[uint32_t(rex::xenos::Register::VGT_HOS_MIN_TESS_LEVEL)]),
                       Flotante(r[uint32_t(rex::xenos::Register::VGT_HOS_MAX_TESS_LEVEL)]), patch_offscreen_, indices_parche_);
      LogWaterPatches(datos, cuenta / 3, orden, base, removed_count);
      if (indices_parche_.empty()) {
        return true;  // all of it out of view
      }
    }
    indices_datos = datos;
    indices_orden = orden;
    indice_reinicio = r[uint32_t(rex::xenos::Register::VGT_MULTI_PRIM_IB_RESET_INDX)] & 0xFFFFFF;
    // The usual case: 16 bits without restart or offset, uploaded as 16 bits. The rest as 32 bits.
    indices_de_16 = !indices32 && !reinicio && !desplazamiento &&
                    (orden == xenos::Endian::k8in16 || orden == xenos::Endian::kNone);
    const bool girar = orden == xenos::Endian::k8in16;
    if (geometria_.activo() && !parche) {
      // Everything the conversion depends on (bit 63: indices; the vertex modes are the byte order alone).
      const uint64_t modo = (uint64_t(1) << 63) | uint64_t(indices32) | (uint64_t(orden) << 1) |
                            (uint64_t(reinicio) << 3) | (uint64_t(desplazamiento) << 4) |
                            (uint64_t(reinicio ? indice_reinicio : 0) << 28);
      indices_almacen = geometria_.Buscar(
          datos, cuenta * bytes, modo, cuenta * (indices_de_16 ? 2u : 4u),
          [&](uint8_t* destino, uint32_t& minimo, uint32_t& maximo) {
            if (indices_de_16) {
              IndicesDe16<true>(datos, cuenta, reinterpret_cast<uint16_t*>(destino), girar, minimo, maximo);
            } else {
              IndicesDe32<true>(datos, cuenta, indices32, orden, reinicio, indice_reinicio, desplazamiento,
                                reinterpret_cast<uint32_t*>(destino), minimo, maximo);
            }
          });
    }
    if (parche) {
      vmin = vmax = 0;  // the index names a patch and a point, not a vertex
    } else if (indices_almacen.gpu) {
      vmin = indices_almacen.vmin;
      vmax = indices_almacen.vmax;
    } else if (indices_de_16) {
      IndicesDe16<false>(datos, cuenta, nullptr, girar, vmin, vmax);
    } else {
      IndicesDe32<false>(datos, cuenta, indices32, orden, reinicio, indice_reinicio, desplazamiento, nullptr, vmin,
                         vmax);
    }
    if (vmin > vmax) {
      return true;  // resets only
    }
    con_indices = true;
    n_indices = parche ? uint32_t(indices_parche_.size()) : cuenta;
  } else {
    vmin = desplazamiento;
    vmax = desplazamiento + cuenta - 1;
  }
  if (vmax - vmin >= kMaxVerticesPorDibujo) {
    return Rechazar(8, "rango de vertices demasiado grande");
  }
  const uint32_t vertices = vmax - vmin + 1;
  const bool plants = !parche && !exporta && !sin_recorte && !desplazamiento && !consulta_abierta_ &&
                       (tipo == uint32_t(xenos::PrimitiveType::kTriangleStrip) || tipo == uint32_t(xenos::PrimitiveType::kTriangleList)) &&
                       CullPlants(p, cuenta, indices_datos, indices32, indices_orden);
  if (plants && plant_runs_.empty()) {
    return true;  // none in view
  }

  // Bytes of each vertex binding in guest memory.
  struct Origen {
    const uint8_t* datos;
    xenos::Endian orden;
    uint32_t bytes;
  };
  std::array<Origen, 16> origenes{};
  uint32_t bytes_vertices = 0;
  for (size_t b = 0; b < entrada->enlaces.size(); ++b) {
    const EntradaVerticesDk::Enlace& enlace = entrada->enlaces[b];
    const uint32_t d0 = r[kRegFetch + enlace.ranura * 2];
    const uint32_t d1 = r[kRegFetch + enlace.ranura * 2 + 1];
    if ((d0 & 0x3) != uint32_t(xenos::FetchConstantType::kVertex)) {
      return Rechazar(10, "fetch constant de vertices invalida");
    }
    const uint64_t direccion = uint64_t(d0 & 0x1FFFFFFC);
    const uint64_t disponibles = uint64_t((d1 >> 2) & 0xFFFFFF) * 4;
    const uint64_t inicio = uint64_t(vmin) * enlace.zancada;
    uint64_t necesarios = uint64_t(vertices) * enlace.zancada;
    if (inicio + necesarios > disponibles) {
      Avisar(11, "vertices mas alla del final de su bufer: se recorta");
      necesarios = disponibles > inicio ? (disponibles - inicio) / enlace.zancada * enlace.zancada : 0;
    }
    if (!necesarios || direccion + inicio + necesarios > kMemoriaFisica) {
      return Rechazar(12, "vertices fuera de la memoria");
    }
    OlvidarExportadas(uint32_t(direccion + inicio), uint32_t(direccion + inicio + necesarios));
    origenes[b] = {memoria_.TranslatePhysical(uint32_t(direccion + inicio)), static_cast<xenos::Endian>(d1 & 0x3),
                   uint32_t(necesarios)};
    bytes_vertices += (uint32_t(necesarios) + 15) & ~15u;
  }

  cortar_etapa(0);
  // --- Textures and samplers (they may move on to the next work slot: before anything this draw records)
  AsegurarTrabajo();
  // nfsmw_nativo_sombra_minimo: the texture with the cars, which is sampled paired with the world's (0 = none).
  const uint32_t dir_coches = ps ? DireccionSombraCoches() : 0;
  bool sombra_minimo_dibujo = false;
  uint32_t compartidas[kPalabrasCompartidas] = {};
  std::array<DkResHandle, 32> texturas{};
  uint32_t n_texturas = 0;
  uint32_t tex0_ancho = 0, tex0_alto = 0, tex0_formato = 0, tex0_sampler = 0;  // for the GPU profile
  // The previous draw's answer, when this one has the same pixel shader and the same fetch words for its samplers
  // and nothing about textures changed since (same work, same texture generation, every answer still valid, no
  // read of the cars' shadow texture, whose reads feed the shadow minimum's guard).
  bool texturas_reusadas = false;
  const bool interfaz = EsPaseInterfaz(claves, pitch);
  if (ps && texturas_previas_.ps == ps && texturas_previas_.interfaz == interfaz && texturas_previas_.trabajo == trabajo_ &&
      texturas_previas_.generacion == generacion_texturas_ && fotograma_ <= texturas_previas_.valido_hasta &&
      !texturas_previas_.toca_coches && texturas_previas_.dir_coches == dir_coches) {
    bool iguales = true;
    for (const SamplerShader& sampler : ps->samplers) {
      if (sampler.registro < 32 &&
          std::memcmp(texturas_previas_.fetch.data() + sampler.registro * 6, r + kRegFetch + uint32_t(sampler.registro) * 6,
                      sizeof(uint32_t) * 6) != 0) {
        iguales = false;
        break;
      }
    }
    if (iguales) {
      texturas = texturas_previas_.texturas;
      n_texturas = texturas_previas_.n_texturas;
      std::memcpy(compartidas + kPalabraInvTamano, texturas_previas_.inversos.data(), sizeof(texturas_previas_.inversos));
      std::memcpy(compartidas + kPalabraSignos, texturas_previas_.signos.data(), sizeof(texturas_previas_.signos));
      tex0_ancho = texturas_previas_.tex0[0];
      tex0_alto = texturas_previas_.tex0[1];
      tex0_formato = texturas_previas_.tex0[2];
      tex0_sampler = texturas_previas_.tex0[3];
      texturas_reusadas = true;
      ++texturas_reusadas_;
    }
  }
  const auto prepare_texture = [&](const uint32_t* fetch, uint16_t type) -> CacheFetch& {
    CacheFetch& cache = cache_fetch_[ClaveFetch(fetch) & (cache_fetch_.size() - 1)];
    if (!(fotograma_ <= cache.valido_hasta && std::memcmp(cache.fetch.data(), fetch, sizeof(cache.fetch)) == 0 &&
          SinCambios(cache))) {
      ++texturas_preparadas_;
      bool puntual = false;
      uint32_t ancho = 0, alto = 0;
      uint64_t valido_hasta = fotograma_;
      const uint32_t ranura = PrepararTextura(fetch, type, ancho, alto, puntual, valido_hasta);
      cache.valido_hasta = valido_hasta;
      uint32_t with_levels[6];
      std::memcpy(with_levels, fetch, sizeof(with_levels));
      if (mips_preparados_ != UINT32_MAX) {  // a texture kept whole has its first level too
        with_levels[4] = (with_levels[4] & ~UINT32_C(0x3FC)) | mips_preparados_ << 2;
      }
      cache.sampler = SamplerDe(with_levels, puntual);
      cache.ranura = ranura;
      cache.flotante = flotante_preparada_;
      cache.octavos = octavos_preparados_;
      cache.ancho = ancho;
      cache.alto = alto;
      cache.fotograma = fotograma_;
      cache.generacion = generacion_texturas_;
      cache.inicio = rango_preparado_.first;
      cache.fin = rango_preparado_.second;
      std::memcpy(cache.fetch.data(), fetch, sizeof(cache.fetch));
    }
    return cache;
  };
  uint64_t valido_minimo = UINT64_MAX;
  bool toca_coches = false;
  if (ps && !texturas_reusadas) {
    for (const SamplerShader& sampler : ps->samplers) {
      if (sampler.registro >= 32) {  // NFS uses 0-15; Halo 3 fetches up to slot 31
        continue;
      }
      const uint32_t* fetch = r + kRegFetch + uint32_t(sampler.registro) * 6;
      CacheFetch& cache = prepare_texture(fetch, sampler.tipo);
      valido_minimo = std::min(valido_minimo, cache.valido_hasta);
      uint32_t indice_sampler = cache.sampler;
      if (interfaz && cache.octavos != 8 && (fetch[1] & 0x3F) != uint32_t(xenos::TextureFormat::k_24_8) &&
          (fetch[1] & 0x3F) != uint32_t(xenos::TextureFormat::k_24_8_FLOAT)) {
        // The scene, smaller, read into the picture at the game's size: a texel for a pixel there may well be unfiltered.
        uint32_t lineal[6];
        std::memcpy(lineal, fetch, sizeof(lineal));
        lineal[3] = (lineal[3] & ~(UINT32_C(0xF) << 19)) | (UINT32_C(0x5) << 19);
        indice_sampler = SamplerDe(lineal, false);
      }
      const DkResHandle h = dkMakeTextureHandle(cache.ranura, indice_sampler);
      if (!tex0_ancho) {
        tex0_ancho = cache.ancho;
        tex0_alto = cache.alto;
        tex0_formato = fetch[1] & 0x3F;
        tex0_sampler = cache.sampler;
      }
      texturas[sampler.registro] = h;
      n_texturas = std::max<uint32_t>(n_texturas, sampler.registro + 1u);
      // tfetch2DSombraMin's pair (binding 16 + R): the world's shadow map when the texture with the cars holds the
      // cars only, the texture itself otherwise (the minimum with itself is the same texel).
      const bool capaz = ps->sombra_minimo && sampler.mapa_sombras &&
                         ((fetch[5] >> 9) & 0x3) == uint32_t(xenos::DataDimension::k2DOrStacked);
      DkResHandle pareja_h = h;
      if (dir_coches && (fetch[0] & 0x3) == uint32_t(xenos::FetchConstantType::kTexture) &&
          (((fetch[1] >> 12) << 12) & 0x1FFFFFFF) == dir_coches) {
        toca_coches = true;
        // Every read of it is reported, also from shaders that cannot take the minimum: that is the guard.
        if (const ImagenDk* pareja = CompaneraSombraCoches(capaz, ps->numero); pareja && capaz) {
          pareja_h = dkMakeTextureHandle(VistaDe(*pareja, (fetch[3] >> 1) & 0xFFF, kSwizzleParejaSombra), cache.sampler);
          sombra_minimo_dibujo = true;
        }
      }
      if (capaz) {
        texturas[16 + sampler.registro] = pareja_h;
        n_texturas = std::max<uint32_t>(n_texturas, 16u + sampler.registro + 1u);
      }
      const float inv[2] = {cache.ancho ? 1.0f / float(cache.ancho) : 0.0f,
                            cache.alto ? 1.0f / float(cache.alto) : 0.0f};
      if (sampler.registro < 16) {  // the shared block has 1/size for slots 0-15 (the shaders read 0 past that)
        std::memcpy(compartidas + kPalabraInvTamano + sampler.registro * 2, inv, sizeof(inv));
      }
      if (sampler.registro < 32) {
        // A resolved texture kept as float holds the signed value itself: nothing to reinterpret (bits 8-9).
        compartidas[kPalabraSignos + sampler.registro] = PalabraSignos(fetch) & (cache.flotante ? ~uint32_t(0x300) : ~0u);
        if (cache.octavos != 8) {
          compartidas[kPalabraSignos + sampler.registro] |= cache.octavos << 16;  // for TexelesDelJuego
        }
      }
    }
    texturas_previas_.ps = ps;
    texturas_previas_.interfaz = interfaz;
    texturas_previas_.trabajo = trabajo_;
    texturas_previas_.generacion = generacion_texturas_;
    texturas_previas_.valido_hasta = valido_minimo;
    texturas_previas_.toca_coches = toca_coches || sombra_minimo_dibujo;
    texturas_previas_.dir_coches = dir_coches;
    for (const SamplerShader& sampler : ps->samplers) {  // what the next draw compares
      if (sampler.registro < 32) {
        std::memcpy(texturas_previas_.fetch.data() + sampler.registro * 6, r + kRegFetch + uint32_t(sampler.registro) * 6,
                    sizeof(uint32_t) * 6);
      }
    }
    texturas_previas_.texturas = texturas;
    texturas_previas_.n_texturas = n_texturas;
    std::memcpy(texturas_previas_.inversos.data(), compartidas + kPalabraInvTamano, sizeof(texturas_previas_.inversos));
    std::memcpy(texturas_previas_.signos.data(), compartidas + kPalabraSignos, sizeof(texturas_previas_.signos));
    texturas_previas_.tex0 = {tex0_ancho, tex0_alto, tex0_formato, tex0_sampler};
  }
  // The vertex shader's own textures, bound to its stage below. Few have any (Halo 3's water reads its waves and ripples
  // there: read as zero, they put it half a wave too low, under the bed of a shallow stream).
  std::array<DkResHandle, 32> vertex_textures{};
  uint32_t n_vertex_textures = 0;
  bool vertex_reads_resolved = false;
  for (const SamplerShader& sampler : p.vs->samplers) {
    if (sampler.registro >= 32) {
      continue;
    }
    const uint32_t* fetch = r + kRegFetch + uint32_t(sampler.registro) * 6;
    const CacheFetch& cache = prepare_texture(fetch, sampler.tipo);
    vertex_textures[sampler.registro] = dkMakeTextureHandle(cache.ranura, cache.sampler);
    n_vertex_textures = std::max<uint32_t>(n_vertex_textures, sampler.registro + 1u);
    compartidas[kPalabraSignos + sampler.registro] = PalabraSignos(fetch) & (cache.flotante ? ~uint32_t(0x300) : ~0u);
    if (sampler.registro < 16) {
      const float inverse[2] = {cache.ancho ? 1.0f / float(cache.ancho) : 0.0f, cache.alto ? 1.0f / float(cache.alto) : 0.0f};
      std::memcpy(compartidas + kPalabraInvTamano + sampler.registro * 2, inverse, sizeof(inverse));
    }
    vertex_reads_resolved |= TexturaResuelta(fetch[1] & 0x1FFFF000) != nullptr;
  }
  // nfsmw_dk_diag_combinaciones: each new combination once, to stderr (the buffered log loses its tail when the
  // game is closed). Image slots 0-2 are the empty textures; "R" marks a resolved (render target) texture.
  if (ps && rex::x360::GetDekoSettings().diag_combinaciones.Get()) {
    static std::unordered_map<uint64_t, bool> vistas;
    uint64_t clave = XXH3_64bits(&ps, sizeof(ps)) ^ (XXH3_64bits(&p.vs, sizeof(p.vs)) * 3);
    const uint32_t estado[4] = {r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)], r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)],
                                r[uint32_t(rex::xenos::Register::RB_COLOR_MASK)], r[uint32_t(rex::xenos::Register::RB_DEPTHCONTROL)]};
    clave = XXH3_64bits_withSeed(estado, sizeof(estado), clave);
    std::string texto;
    for (const SamplerShader& sampler : ps->samplers) {
      if (sampler.registro >= 16) {
        continue;
      }
      const uint32_t* fetch = r + kRegFetch + uint32_t(sampler.registro) * 6;
      const uint32_t base = ((fetch[1] >> 12) << 12) & 0x1FFFFFFF;
      const uint32_t formato = fetch[1] & 0x3F;
      const uint32_t ranura = uint32_t(texturas[sampler.registro] & 0xFFFFF);
      const uint32_t marca[3] = {base, formato, ranura < 3 ? 0u : 1u};
      clave = XXH3_64bits_withSeed(marca, sizeof(marca), clave);
      texto += std::format(" t{}={:08X}/f{}/{}x{}/sw{:03X}{}{}", sampler.registro, base, formato,
                           (fetch[2] & 0x1FFF) + 1, ((fetch[2] >> 13) & 0x1FFF) + 1, (fetch[3] >> 1) & 0xFFF,
                           ranura < 3 ? "/VACIA" : "", TexturaResuelta(base) ? "/R" : "");
    }
    if (vistas.size() < 20000 && vistas.emplace(clave, true).second) {
      std::fprintf(stderr, "[combo] f%llu PS n%u VS n%u pase %ux%u mezcla %08X color %08X mascara %08X z %08X%s\n",
                   static_cast<unsigned long long>(fotograma_), ps->numero, p.vs ? p.vs->numero : 0u, g_.pase_ancho,
                   g_.pase_alto, estado[0], estado[1], estado[2], estado[3], texto.c_str());
    }
  }
  // nfsmw_dk_diag_ps: the guest bytes of one shader's large textures, each time they change.
  if (ps && int32_t(ps->numero) == rex::x360::GetDekoSettings().diag_ps.Get()) {
    static std::unordered_map<uint64_t, bool> volcadas;
    for (const SamplerShader& sampler : ps->samplers) {
      if (sampler.registro >= 16 || volcadas.size() >= 12) {
        continue;
      }
      const uint32_t* fetch = r + kRegFetch + uint32_t(sampler.registro) * 6;
      if ((fetch[2] & 0x1FFF) + 1 < 512) {
        continue;
      }
      const uint32_t base = ((fetch[1] >> 12) << 12) & 0x1FFFFFFF;
      constexpr size_t kBytes = 1u << 20;
      const uint8_t* crudo = memoria_.TranslatePhysical(base);
      const uint64_t contenido = XXH3_64bits(crudo, kBytes) ^ base;
      if (!volcadas.emplace(contenido, true).second) {
        continue;
      }
      float c[16];
      std::memcpy(c, r + kRegConstantesPs, sizeof(c));
      std::fprintf(stderr,
                   "[diag_ps] f%llu PS n%u t%u=%08X contenido %016llX fetch %08X %08X %08X %08X %08X %08X colorcontrol "
                   "%08X alpha_ref %g mezcla %08X c0 (%g %g %g %g) c1 (%g %g %g %g) c2 (%g %g %g %g) c3 (%g %g %g %g)\n",
                   static_cast<unsigned long long>(fotograma_), ps->numero, sampler.registro, base,
                   static_cast<unsigned long long>(contenido), fetch[0], fetch[1], fetch[2], fetch[3], fetch[4],
                   fetch[5], r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)], Flotante(r[uint32_t(rex::xenos::Register::RB_ALPHA_REF)]),
                   r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)], c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9],
                   c[10], c[11], c[12], c[13], c[14], c[15]);
      const std::string ruta = std::format("{}diag_tex_{:08X}_f{}.bin", RexSwitchLogDir(), base, fotograma_);
      if (FILE* f = std::fopen(ruta.c_str(), "wb")) {
        std::fwrite(crudo, 1, kBytes, f);
        std::fclose(f);
      }
    }
  }

  cortar_etapa(1);
  // Diagnostic: the state stage split in six (ns_sub_estado_), waits for the GPU included.
  uint64_t marca_sub = medir ? deko::AhoraNs() : 0;
  auto cortar_sub = [&](uint32_t i) {
    if (!medir) return;
    const uint64_t ahora = deko::AhoraNs();
    ns_sub_estado_[i] += (ahora - marca_sub) * kMedirCada;
    marca_sub = ahora;
  };
  // --- The vertex shader first where it may read its vertices as hardware attributes: which one is loaded says how its
  // buffers are bound
  static const bool atributos_activos = rex::x360::GetDekoSettings().vertices_por_atributos.Get();
  static const bool inv_tamano = rex::x360::GetDekoSettings().inv_tamano_tex.Get();
  InfoShader* const info_ps = ps ? &InfoDe(*ps) : nullptr;
  const DkShader* vs = nullptr;
  bool por_atributos = false;
  // Lighter shaders, the same image (glsl.h): kSpecLean for both stages, and the vertex shader without the outputs its pixel
  // shader does not read, known once that one is loaded. Not for rectangles, whose geometry shader passes them all.
  const bool lighter = rex::x360::GetDekoSettings().lighter_shaders.Get();
  const uint32_t lean = lighter ? deko::kSpecLean : 0u;
  const auto unread_outputs = [&]() -> uint64_t {
    if (!lighter || p.vs->glsl.empty() || rectangulos || exporta || (info_ps && !info_ps->inputs_known)) {
      return 0;
    }
    const uint64_t all = deko::OutputPrefixes(deko::kAllOutputs, info_vs.outputs_written);
    return all & ~deko::OutputPrefixes(info_ps ? info_ps->inputs_read : 0, info_vs.outputs_written);
  };
  const uint64_t unread = unread_outputs();
  const uint32_t spec_attributes = (inv_tamano ? kSpecInvTamanoTex : 0u) | deko::kSpecAtributos | lean;
  const auto reads_attributes = [&](const DkShader* s) {
    return std::find(info_vs.con_atributos.begin(), info_vs.con_atributos.end(), s) != info_vs.con_atributos.end();
  };
  if (atributos_activos && info_vs.por_atributos && !parche && !exporta) {
    vs = ShaderDe(*p.vs, spec_attributes, kTodasLasSalidas, 0, unread);
    if (!vs) {
      return Rechazar(60, "shader sin DKSH");
    }
    por_atributos = reads_attributes(vs);
  }
  std::array<DkBufExtents, 16> bufers_atributos{};
  uint32_t n_bufers_atributos = 0;

  // --- Upload space for everything this draw needs from here on, all in one slot
  const uint32_t bytes_indices =
      con_indices && !indices_almacen.gpu ? (indices_de_16 ? n_indices * 2 : n_indices * 4) : 0;
  const uint32_t bytes_vs = std::min<uint32_t>(p.vs->constantes_bytes, kRegistrosConstantes * 4);
  const uint32_t bytes_ps = ps ? std::min<uint32_t>(ps->constantes_bytes, kRegistrosConstantes * 4) : 0;
  // Halo 3: the ranges its vertex fetches with no element read (storage buffers), and its block of booleans and
  // loop constants (UBO 3). NFS's shaders read neither.
  struct BuferVf {
    DkStage etapa;
    uint32_t enlace;
    const uint8_t* datos;
    xenos::Endian orden;
    uint32_t bytes;
    uint32_t inicio;  // bytes of the guest buffer before what is uploaded (bound that much earlier)
  };
  std::array<BuferVf, 32> buferes_vf;
  uint32_t n_buferes_vf = 0, bytes_buferes_vf = 0;
  bool bloque_halo = false;
  for (const EntradaShader* e : {p.vs, ps}) {
    if (!e) {
      continue;
    }
    const InfoShader& info = e == p.vs ? info_vs : *info_ps;
    bloque_halo |= (info.ubos >> 3) & 0x1;
    for (uint32_t quedan = info.buffers & 0xFFFF; quedan; quedan &= quedan - 1) {
      const uint32_t b = uint32_t(std::countr_zero(quedan));
      const uint32_t slot = info.slots_vf[b];
      const uint32_t d0 = r[kRegFetch + slot * 2], d1 = r[kRegFetch + slot * 2 + 1];
      uint32_t bytes = ((d1 >> 2) & 0xFFFFFF) * 4;
      const uint32_t direccion = d0 & 0x1FFFFFFC;
      if ((d0 & 0x3) != uint32_t(xenos::FetchConstantType::kVertex) || uint64_t(direccion) + bytes > kMemoriaFisica) {
        bytes = 0;  // bound as an empty buffer: the loads read zeros
      }
      // A vertex shader reads dwords i * stride + [min, max) for the draw's vertices i = vmin..vmax: only those are
      // uploaded (the whole buffer every draw was 120 MB a frame in Halo 3's menu). From a 256-byte boundary, so the
      // binding that starts that much earlier keeps the shader's absolute indices.
      uint32_t inicio = 0;
      if (bytes && e->vertices && info.zancada_vf[b] && !parche) {  // patches read by patch: the whole buffer
        const int64_t z = info.zancada_vf[b];
        const int64_t desde = (int64_t(vmin) * z + info.minimo_vf[b]) * 4;
        const int64_t hasta = (int64_t(vmax) * z + info.maximo_vf[b]) * 4;
        inicio = uint32_t(std::clamp<int64_t>(desde, 0, bytes)) & ~255u;
        bytes = uint32_t(std::clamp<int64_t>(hasta, inicio, bytes)) - inicio;
      }
      bytes = std::min<uint32_t>(bytes, 4u << 20);
      if (bytes && export_bloque_) {
        SincronizarExportaciones(direccion + inicio, direccion + inicio + bytes, info.huella);  // an earlier frame's exports first
        OlvidarExportadas(direccion + inicio, direccion + inicio + bytes);
      }
      buferes_vf[n_buferes_vf++] = {e->vertices ? DkStage_Vertex : DkStage_Fragment, b,
                                    bytes ? memoria_.TranslatePhysical(direccion + inicio) : nullptr,
                                    static_cast<xenos::Endian>(d1 & 0x3), bytes, inicio};
      bytes_buferes_vf += ((std::max(bytes, 16u) + 255) & ~255u) + DK_UNIFORM_BUF_ALIGNMENT;
    }
  }
  const uint32_t necesarios = bytes_vertices + bytes_indices + 16 + 3 * DK_UNIFORM_BUF_ALIGNMENT +
                              std::max(bytes_vs, kUboBytesVs) + std::max(bytes_ps, kUboBytesPs) + kUboBytesCompartidas +
                              bytes_buferes_vf + (bloque_halo ? 2 * DK_UNIFORM_BUF_ALIGNMENT : 0);
  const uint32_t rebanada = nucleo_.config().mb_subida << 20;
  if (necesarios > rebanada) {
    return Rechazar(13, "dibujo mayor que el anillo de subida");
  }
  if (nucleo_.SubidaLibre() < necesarios) {
    CambiarDeRanura();
  }

  // --- Render targets
  if (!solo_exportar && (!g_.pase_valido || std::memcmp(g_.pase, claves, sizeof(claves)) != 0)) {
    FindCoveredArea(p, claves, pitch, mascaras, ps && ps->descarta);
    const bool started = EmpezarPase(claves, pitch);
    covered_width_ = covered_height_ = 0;
    if (!started) {
      return false;
    }
  }
  DkCmdBuf cmd = nucleo_.comandos();
  cortar_sub(0);

  // --- Halo 3's storage buffers and its booleans and loop constants (their space is in `necesarios`)
  for (uint32_t i = 0; i < n_buferes_vf; ++i) {
    const BuferVf& v = buferes_vf[i];
    const uint32_t tam = (std::max(v.bytes, 16u) + 15) & ~15u;
    // Bound as a storage buffer, or as the vertex buffer of its attributes: from the draw's first vertex, as gl_VertexID
    // (compartidas[122]). They come in the order of the bindings, as EntradaVerticesDk's.
    const auto enlazar = [&](DkGpuAddr gpu) {
      if (!por_atributos || v.etapa != DkStage_Vertex || !((info_vs.buffers_atributos >> v.enlace) & 0x1)) {
        dkCmdBufBindStorageBuffer(cmd, v.etapa, v.enlace, gpu - v.inicio, tam + v.inicio);
        return;
      }
      const uint64_t primero = uint64_t(vmin) * info_vs.zancada_vf[v.enlace] * 4, hasta = uint64_t(v.inicio) + tam;
      bufers_atributos[n_bufers_atributos++] =
          primero < hasta ? DkBufExtents{gpu - v.inicio + primero, uint32_t(hasta - primero)} : DkBufExtents{gpu, 0};
    };
    // Kept from an earlier frame with the same content (the geometry store, as the vertex streams): Halo 3 reads all
    // its vertices this way, and copying and byte-swapping each range every draw was most of the 24-29 MB a frame
    // the ring thread wrote.
    if (v.bytes && geometria_.activo()) {
      const deko::AlmacenGeometria::Resultado en_almacen = geometria_.Buscar(
          v.datos, v.bytes, uint64_t(v.orden), tam, [&](uint8_t* destino, uint32_t&, uint32_t&) {
            CopiarVertices(TrabajoCopia{v.datos, destino, v.bytes / 4, v.orden});
            if (tam > v.bytes) {
              std::memset(destino + v.bytes, 0, tam - v.bytes);
            }
          });
      if (en_almacen.gpu) {
        geometria_.Usar(en_almacen.entrada, trabajo_);
        enlazar(en_almacen.gpu);
        continue;
      }
    }
    // The same range already copied in this work slot: bound again (many particle draws read one whole buffer). Its own
    // key: a vertex stream's copy of the range is only 16-byte aligned.
    const uint64_t direccion_cpu = uint64_t(reinterpret_cast<uintptr_t>(v.datos)) | 1;  // guest data is 4-byte aligned
    const uint32_t clave_orden = uint32_t(v.orden);
    uint64_t ya = 0;
    if (v.bytes && dedupe_.Buscar(direccion_cpu, v.bytes, clave_orden, ya)) {
      enlazar(DkGpuAddr(ya));
      continue;
    }
    const deko::Subida s = nucleo_.Reservar(tam, DK_UNIFORM_BUF_ALIGNMENT);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    if (v.bytes) {
      CopiarVertices(TrabajoCopia{v.datos, s.cpu, v.bytes / 4, v.orden});  // byte-swapped as vertex data
    }
    std::memset(s.cpu + v.bytes, 0, tam - v.bytes);  // only the padding: the ring is CPU-uncached
    if (v.bytes) {
      dedupe_.Anotar(direccion_cpu, v.bytes, clave_orden, uint64_t(s.gpu));
    }
    enlazar(s.gpu);
  }
  if (bloque_halo && g_.booleanos_trabajo == trabajo_ &&
      std::memcmp(booleanos_ligados_.data(), r + kRegBooleanos, sizeof(booleanos_ligados_)) == 0) {
    ++booleanos_reusados_;  // the block bound by an earlier draw holds the same
  } else if (bloque_halo) {
    // 256 booleans (8 words at 0x4900) then the 32 loop constants (0x4908): halo3_shader_common.h's block.
    const deko::Subida s = nucleo_.Reservar(DK_UNIFORM_BUF_ALIGNMENT, DK_UNIFORM_BUF_ALIGNMENT);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    std::memcpy(s.cpu, r + kRegBooleanos, sizeof(booleanos_ligados_));
    std::memcpy(booleanos_ligados_.data(), r + kRegBooleanos, sizeof(booleanos_ligados_));
    g_.booleanos_trabajo = trabajo_;
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 3, s.gpu, DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 3, s.gpu, DK_UNIFORM_BUF_ALIGNMENT);
  }
  cortar_sub(1);

  // --- Framing (cached while generacion_encuadre and the pass do not change)
  const uint32_t vte = r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)];
  float viewport[6];
  float ndc[4];
  DkScissor tijera;
  uint32_t vacio;
  if (encuadre_generacion_ == p.generacion_encuadre && encuadre_pase_serie_ == g_.pase_serie) {
    std::memcpy(viewport, encuadre_viewport_, sizeof(viewport));
    std::memcpy(ndc, encuadre_ndc_, sizeof(ndc));
    tijera = encuadre_tijera_;
    vacio = encuadre_vacio_;
  } else {
    franja_ = p.franja;
    franja_total_ = p.franja_total;
    franja_y_ = p.franja_y;
    vacio = CalcularEncuadre(r, vte, sin_recorte, modo_sc, viewport, ndc, tijera);
    std::memcpy(encuadre_viewport_, viewport, sizeof(viewport));
    std::memcpy(encuadre_ndc_, ndc, sizeof(ndc));
    encuadre_tijera_ = tijera;
    encuadre_vacio_ = vacio;
    encuadre_generacion_ = p.generacion_encuadre;
    encuadre_pase_serie_ = g_.pase_serie;
  }
  // A target holds only the rows that fit in the EDRAM before the next bound target's base (2048 tiles of 80x16
  // samples in all): the console draws nothing below them. Halo 3's 4x menu tiles keep 160 of the pass's rows;
  // drawn whole, each tile shaded the full screen and marked the other targets' tiles as its own. Not for the
  // shadow targets, larger here than on the console.
  if (!vacio && !destino_sombras && !franja_pase_) {
    const uint32_t info = r[uint32_t(rex::xenos::Register::RB_SURFACE_INFO)];
    const uint32_t muestras_4x = ((info >> 16) & 0x3) == 2 ? 2 : 1;
    const uint32_t filas_por_franja = ((info >> 16) & 0x3) ? 8 : 16;
    const uint32_t losas_fila = ((info & 0x3FFF) * muestras_4x + 79) / 80;
    uint32_t filas = UINT32_MAX;
    for (uint32_t i = 0; i < 5; ++i) {
      if (!claves[i]) {
        continue;
      }
      const uint32_t base = uint32_t(claves[i] >> 24) & 0xFFF;
      uint32_t fin = 2048;
      for (uint32_t k = 0; k < 5; ++k) {
        const uint32_t otra = uint32_t(claves[k] >> 24) & 0xFFF;
        if (claves[k] && otra > base) {
          fin = std::min(fin, otra);
        }
      }
      const uint32_t formato = uint32_t(claves[i] >> 16) & 0xF;
      const bool doble = i < 4 && (formato == 5 || formato == 7 || formato == 15);  // 64 bits per sample
      const uint32_t losas = losas_fila * (doble ? 2 : 1);
      if (losas && fin > base) {
        filas = std::min(filas, (fin - base) / losas * filas_por_franja);
      }
    }
    if (filas != UINT32_MAX) {
      const uint32_t limite = uint32_t(float(filas) * pase_escala_);
      if (tijera.y >= limite) {
        vacio = 2;
      } else {
        tijera.height = std::min(tijera.height, limite - tijera.y);
      }
    }
  }
  if (vacio && !solo_exportar) {
    return true;  // empty viewport or scissor
  }
  // The useful area of the bound targets: nothing is drawn below the scissor. If this draw reaches rows the last
  // clear of a target left as they were, they are cleared first (nfsmw_dk_borrar_area_util).
  if (!solo_exportar) {
    uint32_t hasta = (tijera.y + tijera.height) * (ms_activo_ ? 2 : 1);  // rows of the sample-space image
    const auto grows = [&] {
      return std::any_of(std::begin(imagenes_pase_), std::end(imagenes_pase_),
                         [&](const ImagenDk* i) { return i && std::min(hasta, i->alto) > i->alto_usado; });
    };
    if (grows() && !p.franja_y && !p.franja_total && !r[uint32_t(rex::xenos::Register::PA_SC_WINDOW_OFFSET)]) {
      // The scissor is often the whole EDRAM's (880 rows), and rows counted as in use are cleared and carried from one format
      // to another, and keep a clear of the 640 that are from being a whole one. Nothing is drawn past the viewport's edge,
      // where the draw is clipped, nor past a rectangle's corners.
      const float por = ms_activo_ ? 2.0f : 1.0f;
      if (!sin_recorte && tipo != 1) {
        hasta = std::min(hasta, uint32_t(std::ceil(std::max({viewport[1], viewport[1] + viewport[3], 0.0f}) * por)));
      }
      float minimo[2], maximo[2];
      if (tipo == 8 && ScreenRectangle(p, XXH3_64bits(p.vs_microcodigo.data(), p.vs_microcodigo.size_bytes()), minimo, maximo)) {
        hasta = std::min(hasta, uint32_t(std::ceil(std::clamp(maximo[1], 0.0f, 8192.0f) * pase_escala_ * por)));
      }
      static uint32_t logged = 0;
      if (logged < 40 && hasta > 640 && grows()) {
        ++logged;
        REXLOG_CAT_INFO(rex::log::deko, "[deko3d] rows in use up to {}: base {:03X}, PS {:016X}, primitive {}, viewport {:.0f} + {:.0f}, scissor {} + {}",
                        hasta, uint32_t(claves[claves[0] ? 0 : 4] >> 24) & 0xFFF, ps ? InfoDe(*ps).huella : 0, tipo, viewport[1], viewport[3],
                        tijera.y, tijera.height);
      }
    }
    if (ms_activo_) {
      for (ImagenDk* imagen : imagenes_pase_) {
        if (imagen) {
          imagen->ms_filas = std::max(imagen->ms_filas, std::min(hasta, imagen->alto));  // what to unpack later
        }
      }
    }
    for (uint32_t i = 0, indice = 0; i < 4; ++i) {
      if (ImagenDk* imagen = imagenes_pase_[i]) {
        CompletarBanda(*imagen, hasta, true, indice++);
      }
    }
    if (imagenes_pase_[4]) {
      CompletarBanda(*imagenes_pase_[4], hasta, true, 0);
    }
  }
  // The EDRAM tiles this draw writes are its targets' now (TraerBaldosas): marked again only when the pass or the
  // rows its scissor covers grow.
  if (!solo_exportar) {
    const uint32_t por = ms_activo_ ? 2 : 1;  // rows of the sample-space image
    const uint32_t desde = tijera.y * por, hasta = (tijera.y + tijera.height) * por;
    if (marcado_serie_ != pase_numero_ || desde < marcado_desde_ || hasta > marcado_hasta_) {
      if (marcado_serie_ != pase_numero_) {
        marcado_desde_ = desde;
        marcado_hasta_ = hasta;
      } else {
        marcado_desde_ = std::min(marcado_desde_, desde);
        marcado_hasta_ = std::max(marcado_hasta_, hasta);
      }
      marcado_serie_ = pase_numero_;
      for (uint32_t i = 0; i < 4; ++i) {
        if (const ImagenDk* imagen = imagenes_pase_[i]) {
          MarcarBaldosas(*imagen, marcado_desde_, marcado_hasta_);
        }
      }
    }
  }

  cortar_sub(2);
  // --- Specialization and shared constants
  uint32_t especializacion = entrada->especializacion;
  static const bool pcf_barato = rex::x360::GetDekoSettings().pcf_barato.Get();
  if (inv_tamano) {
    especializacion |= kSpecInvTamanoTex;
  }
  if (pcf_barato) {
    especializacion |= kSpecPcfBarato;
  }
  if (sombra_minimo_dibujo) {
    especializacion |= kSpecSombraMinimo;
  }
  // nfsmw_nativo_sombra_minimo: a draw of the shadow map's car pass must leave in depth exactly the minimum of what was
  // there and of its fragments (no stencil and, if it writes Z, a NEVER, LESS or LEQUAL test).
  if (pase_coches_sombra_) {
    const uint32_t control_z = claves[4] ? control_profundidad : 0;
    const bool escribe_z = ((control_z >> 1) & 0x1) && ((control_z >> 2) & 0x1);
    const uint32_t funcion_z = (control_z >> 4) & 0x7;
    DibujoDeCochesSombra(!(control_z & 0x1) && (!escribe_z || funcion_z == 0 || funcion_z == 1 || funcion_z == 3),
                         control_z);
  }
  const uint32_t control_color = r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)];
  float umbral_alfa = 0.0f;
  uint32_t funcion_alfa = 7;  // always
  if (ps && ((control_color >> 3) & 0x1) && (control_color & 0x7) != 7) {
    umbral_alfa = Flotante(r[uint32_t(rex::xenos::Register::RB_ALPHA_REF)]);
    funcion_alfa = control_color & 0x7;
    especializacion |= 0x2 | ((funcion_alfa & 0x7u) << kSpecFuncionAlfaDesplazamiento);
  }
  // nfsmw_nativo_sin_desenfoque: the race's final composite without its radial blur (the Vulkan path's
  // composicion_sin_desenfoque; its texture side only feeds the lazy depth copies, which this backend has not).
  // The game classifies its own passes (sky, bright pass, composite); a game with no effects classifies none.
  const rex::x360::ClasePase clase = ps ? hooks_.Clasificar(*ps) : rex::x360::ClasePase{};
  if (clase.sin_desenfoque) {
    especializacion |= kSpecSinDesenfoque;
  }
  uint64_t firmadas_ps = 0;
  if (ps) {
    uint64_t firmadas = 0;  // the texture slots with a signed or biased channel; high half: those with an exponent
    for (const SamplerShader& sampler : ps->samplers) {
      if (sampler.registro < 32 && (compartidas[kPalabraSignos + sampler.registro] & 0xFF)) {
        firmadas |= 1u << sampler.registro;
      }
      if (sampler.registro < 32 && ((compartidas[kPalabraSignos + sampler.registro] >> 10) & 0x3F)) {
        firmadas |= uint64_t(1) << (32 + sampler.registro);
      }
    }
    if (firmadas) {
      ++dibujos_con_signo_;
      // Each shader and set of slots once, to know which other versions would pay.
      if (info_ps->firmadas_anotadas != firmadas) {
        info_ps->firmadas_anotadas = firmadas;
        static std::unordered_map<uint64_t, bool> vistas;
        if (vistas.size() < 2000 &&
            vistas.emplace(XXH3_64bits_withSeed(&firmadas, sizeof(firmadas), info_ps->huella), true).second) {
          REXLOG_CAT_INFO(rex::log::deko, "[deko3d] texturas con signo o exponente: PS {:016X} ranuras {:016X}", info_ps->huella, firmadas);
        }
      }
    } else {
      ++dibujos_sin_signo_;
    }
    if (rex::x360::GetDekoSettings().sin_codigo_de_signos.Get()) {
      especializacion |= deko::kSpecSinSignos;
      firmadas_ps = firmadas;
    }
  }
  uint32_t variante_ps = clase.variante;
  const bool stencil_already_written =
      claves[4] && !consulta_abierta_ &&
      MatchFirstPass(p, claves[4], ps && ((especializacion & 0x2) || ps->descarta || (ps->salidas & 0x10)));
  // nfsmw_nativo_z_temprana, the Vulkan path's rule: a pixel shader that can discard (alpha test or its own kill)
  // makes the GPU shade before testing depth, which only matters if the draw writes depth or stencil. When it only
  // tests depth, testing first is exact and hidden fragments are not shaded. Not for the bright pass and the
  // composite (full-screen, no depth). Not in an occlusion query: its samples are counted after the discards.
  if (ps && claves[4] && mascaras && !consulta_abierta_ && rex::x360::GetDekoSettings().z_temprana.Get()) {
    const bool prueba_z = (control_profundidad >> 1) & 0x1;
    const bool escribe_z = prueba_z && ((control_profundidad >> 2) & 0x1);
    const bool ps_escribe_z = ps->salidas & 0x10;
    const bool tardio = (especializacion & 0x2) || ps->descarta || ps_escribe_z;
    if (prueba_z && tardio && !escribe_z && !ps_escribe_z && !clase.pantalla_completa_sin_z) {
      if (stencil_already_written) {
        variante_ps |= kVarianteZTemprana;
        ++matched_early_z_draws_;
      } else if (EstencilNoEscribe(control_profundidad, r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK)],
                            r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK_BF)])) {
        variante_ps |= kVarianteZTemprana;
        ++dibujos_z_temprana_;
      } else {
        ++dibujos_z_tardia_estencil_;
      }
    }
  }
  if (ps && !ps->glsl.empty()) {
    InfoShader& info_sizes = InfoDe(*ps);
    if (!info_sizes.sizes_checked) {
      info_sizes.sizes_checked = true;
      info_sizes.asks_sizes = UseSentSizes(ps->glsl, nullptr) != 0;
      info_sizes.booleanos = UsedBooleans(ps->glsl);
      if (std::popcount(info_sizes.booleanos) > int(kMaxBooleans)) {
        info_sizes.booleanos = 0;
      }
    }
    if (info_sizes.asks_sizes) {
      variante_ps |= kVariantSizes;
    }
  }
  if (ps && !ps->glsl.empty()) {
    // The values it is drawn with again and again get their own version, up to a few, while there is room for code.
    InfoShader& info_b = InfoDe(*ps);
    if (info_b.booleanos) {
      const uint32_t packed_values = PackBooleans((r[kRegBooleanos + 4] & 0xFFFF) << 16, info_b.booleanos);
      InfoShader::BooleanValues* valores = nullptr;
      for (InfoShader::BooleanValues& v : info_b.boolean_values) {
        if (!v.dibujos || v.packed_values == packed_values) {
          valores = &v;
          break;
        }
      }
      if (valores) {
        valores->packed_values = packed_values;
        constexpr uint32_t kDrawsBeforeBaking = 120;
        if (valores->dibujos < kDrawsBeforeBaking) {
          ++valores->dibujos;
        } else if (valores->baked || nucleo_.CodeBytes() < 10u * 1024 * 1024) {
          valores->baked = true;
          variante_ps |= kVariantBooleans | (packed_values << kBooleanShift);
          ++baked_boolean_draws_;
        }
      }
    }
  }
  compartidas[64] = (r[kRegBooleanos] & 0xFFFF) | ((r[kRegBooleanos + 4] & 0xFFFF) << 16);
  compartidas[65] = 0;  // g_SwappedTexcoords
  if (!(r[uint32_t(rex::xenos::Register::PA_SU_VTX_CNTL)] & 0x1)) {  // PixelCenter::kD3DZero
    // Half a guest pixel: a whole host pixel when a 4x surface is drawn in sample space.
    const float medio[2] = {pase_escala_ / viewport[2], -pase_escala_ / std::abs(viewport[3])};
    std::memcpy(&compartidas[66], medio, sizeof(medio));
  }
  std::memcpy(&compartidas[68], &umbral_alfa, sizeof(umbral_alfa));
  compartidas[69] = funcion_alfa;
  std::memcpy(&compartidas[70], ndc, sizeof(ndc));
  std::copy(entrada->remapeos.begin(), entrada->remapeos.end(), compartidas + 74);
  // Byte 488: the first vertex of the draw. The draw rebases its indices by -vmin (dkCmdBufDrawIndexed's vertexOffset,
  // or from 0 without indices), so a shader that reads whole buffers by vertex index (Halo 3's translator, r0.x) adds
  // it back to gl_VertexID.
  compartidas[122] = parche ? desplazamiento : vmin;
  // Bytes 644 and 648: this draw's region of the memory export record buffer (its first dword, then how many records
  // fit; 0 = none, and the shader leaves the buffer alone).
  compartidas[161] = 0;
  compartidas[162] = 0;
  if (exporta) {
    ReservarExportacion(r, con_indices ? n_indices : cuenta, info_vs.exporta_cruda, compartidas[161], compartidas[162]);
  }
  // Byte 640: host pixels per guest pixel along each axis (2 on a 4x MSAA target, drawn in sample space): the
  // translated pixel shaders' screen position (param_gen) is the guest pixel's.
  std::memcpy(&compartidas[160], &pase_escala_, sizeof(pase_escala_));
  if (ps) {
    std::memcpy(&drawn_exposure_, r + kRegConstantesVs + 256 * 4, sizeof(float));
    static const bool anotar = rex::x360::GetDekoSettings().anotar_planos.Get();
    if (anotar) AnotarPlano(p, r, *ps, tipo, con_indices ? n_indices : cuenta, vmin, claves, viewport, ndc);
  }
  // Byte 492: the translated vertex shaders remap z from -w..w to 0..w when it is 1.0. Kept at 0: the depth is ZOFFSET +
  // ZSCALE * z in either clip space (CalcularEncuadre).
  const float z_opengl = 0.0f;
  std::memcpy(&compartidas[123], &z_opengl, sizeof(z_opengl));
  // Bytes 496-508: 2^RB_COLOR_INFO color_exp_bias (signed, bits 20-25) per render target, which the translator's pixel
  // shaders multiply their outputs by (the Xenos scales what reaches a target; Halo 3 writes its final image to 7e3
  // with +5 and copies it out with -5, which Copiar applies).
  static constexpr uint32_t kInfoColorSesgo[4] = {uint32_t(rex::xenos::Register::RB_COLOR_INFO), uint32_t(rex::xenos::Register::RB_COLOR1_INFO),
                                                  uint32_t(rex::xenos::Register::RB_COLOR2_INFO), uint32_t(rex::xenos::Register::RB_COLOR3_INFO)};
  for (uint32_t i = 0; i < 4; ++i) {
    const float factor = std::bit_cast<float>(uint32_t(127 + (int32_t(r[kInfoColorSesgo[i]] << 6) >> 26)) << 23);  // 2^-32..2^31
    std::memcpy(&compartidas[124 + i], &factor, sizeof(factor));
  }

  // --- The deferred sky (nfsmw_nativo_cielo_aplazado; the Vulkan path's criteria, explained there). The dome is the
  // sky's pixel shader, opaque, testing depth without writing it, no stencil, 480 indices, the first draw of the
  // scene's pass. It may be moved past a draw that is opaque and writes depth (the depth test then discards the sky
  // exactly where that draw painted); the first draw that is not, a pass change or a copy emits it first.
  bool opaco_en_todos = true;
  for (uint32_t i = 0; i < 4 && opaco_en_todos; ++i) {
    const uint32_t mascara_i = (mascaras >> (i * 4)) & 0xF;
    if (!mascara_i) {
      continue;
    }
    const uint32_t m = r[kMezcla[i]];
    const bool color_directo = (m & 0x1F) == 1 && ((m >> 8) & 0x1F) == 0 && ((m >> 5) & 0x7) == 0;
    const bool alfa_directo = ((m >> 16) & 0x1F) == 1 && ((m >> 24) & 0x1F) == 0 && ((m >> 21) & 0x7) == 0;
    if (((mascara_i & 0x7) && !color_directo) || ((mascara_i & 0x8) && !alfa_directo)) {
      opaco_en_todos = false;
    }
  }
  const bool prueba_z_dibujo = (control_profundidad >> 1) & 0x1;
  const bool escribe_z_dibujo = prueba_z_dibujo && ((control_profundidad >> 2) & 0x1) && claves[4];
  bool es_cielo = false;
  if (clase.cielo && mascaras) {
    const bool es_el_domo = CategoriaDeDestino(pitch, claves) == kGpuEscena && opaco_en_todos && prueba_z_dibujo &&
                            !escribe_z_dibujo && !(control_profundidad & 0x1) && !(ps->salidas & 0x10) &&
                            con_indices && n_indices == kIndicesDomoCielo && dibujos_en_pase_ == 0;
    if (es_el_domo && ++cielo_guardia_en_fotograma_ > 1 && cielo_guardia_ != kCieloDescartado) {
      cielo_guardia_ = kCieloDescartado;
      REXLOG_CAT_WARN(rex::log::deko, "[deko3d] cielo: la guardia ve {} domos en el MISMO fotograma; no se aplaza nada en la sesion",
                  cielo_guardia_en_fotograma_);
    }
    static const bool aplazar_cielo = rex::x360::GetDekoSettings().cielo_aplazado.Get();
    es_cielo = aplazar_cielo && es_el_domo && cielo_guardia_ == kCieloAplazando;
  }
  if (cielo_pendiente_ && (es_cielo || !(opaco_en_todos && escribe_z_dibujo))) {
    EmitirCieloPendiente();  // before this draw binds anything
  }
  AntesDe3D();  // a transfer recorded since the pass began (a cubemap's faces) is finished first
  if (const std::pair now{fotograma_, barreras_fragmentos_}; vertex_reads_resolved && vertex_barrier_ != now) {
    // The Fragments barriers after a copy order fragments only: a vertex shader that reads what was drawn waits for it.
    dkCmdBufBarrier(nucleo_.comandos(), DkBarrier_Primitives, DkInvalidateFlags_Image);
    vertex_barrier_ = now;
  }
  cortar_sub(3);

  // --- Shaders
  especializacion |= lean;
  const uint32_t especializacion_vs = (especializacion & ~deko::kSpecParche) | (parche ? deko::kSpecParche : 0u);
  const bool vs_first = vs != nullptr;  // chosen above, with its vertices' buffers
  if (!vs) {
    vs = ShaderDe(*p.vs, especializacion_vs, ps ? info_ps->interpoladores : 0u, 0, unread);
  }
  if (ps && lighter && pase_escala_ == 1.0f) {
    bool plain = true;
    for (uint32_t i = 0; i < 4; ++i) {
      plain &= !((mascaras >> (i * 4)) & 0xF) || !((r[kInfoColorSesgo[i]] >> 20) & 0x3F);
    }
    especializacion |= plain ? deko::kSpecPlainTargets : 0u;
  }
  const DkShader* fs = ps ? ShaderDe(*ps, especializacion, 0, variante_ps, firmadas_ps, compartidas + kPalabraSignos) : (fs_vacio_valido_ ? &fs_vacio_ : nullptr);
  if (const uint64_t now = vs && fs ? unread_outputs() : unread; unread & ~now) {
    // The pixel shader's version just loaded reads something the ones before it did not: the vertex shader that gives it.
    vs = ShaderDe(*p.vs, vs_first ? spec_attributes : especializacion_vs, vs_first || !ps ? kTodasLasSalidas : info_ps->interpoladores, 0, now);
    if (vs_first && reads_attributes(vs) != por_atributos) {
      return Rechazar(60, "shader sin DKSH");  // its buffers are bound the other way: the next draw has it right
    }
  }
  if (!vs || !fs) {
    return Rechazar(60, "shader sin DKSH");
  }
  nucleo_.InvalidarCodigoSiHaceFalta();  // code copied in the middle of a frame (rex/ui/deko3d/nucleo.h)
  const DkShader* gs = rectangulos ? &gs_rectangulos_ : nullptr;
  if (vs != g_.vs || fs != g_.ps || gs != g_.gs) {
    // A stage in the mask with no shader in the list is unbound: the geometry shader only when it is given.
    const DkShader* shaders[3] = {vs, fs, gs};
    dkCmdBufBindShaders(cmd, DkStageFlag_GraphicsMask, shaders, gs ? 3 : 2);
    g_.vs = vs;
    g_.ps = fs;
    g_.gs = gs;
  }
  cortar_sub(4);

  // --- Fixed state, each block only when it changes
  {
    DkRasterizerState rs = Ceros<DkRasterizerState>();
    dkRasterizerStateDefaults(&rs);
    const bool frente = modo_sc & 0x1, dorso = (modo_sc >> 1) & 0x1;
    rs.cullMode = parche ? DkFace_None : frente && dorso ? DkFace_FrontAndBack : frente ? DkFace_Front : dorso ? DkFace_Back : DkFace_None;
    // PA_SU_SC_MODE_CNTL.face: 1 = clockwise is the front. deko3d decides the facing in framebuffer coordinates
    // (row 0 at the top) like Vulkan, and the window positions are the same with a flipped viewport.
    rs.frontFace = (modo_sc & 0x4) ? DkFrontFace_CW : DkFrontFace_CCW;
    rs.provokingVertex = DkProvokingVertex_First;  // the Vulkan path's
    rs.depthBiasEnableMask = con_sesgo ? DkPolygonFlag_All : 0;
    // PA_CL_CLIP_CNTL clip_disable: the Xenos clips nothing, the host would still clip in depth. Depth clamp keeps
    // such a draw whole (Direct3D's own clears, Halo 3's n2147483649: one triangle over four targets that, clipped,
    // left the loading screen's additive lines to pile up into white).
    rs.depthClampEnable = sin_recorte;
    rs.rasterizerEnable = !solo_exportar;
    if (!g_.valido || !Iguales(rs, g_.raster)) {
      dkCmdBufBindRasterizerState(cmd, &rs);
      g_.raster = rs;
    }
  }
  // For the GPU profile's repeat test: a draw that blends nothing and writes no depth or stencil gives the same
  // image if it is drawn twice.
  bool repetible = true;
  {
    DkColorState cs = Ceros<DkColorState>();
    dkColorStateDefaults(&cs);
    DkColorWriteState cw = Ceros<DkColorWriteState>();
    cw.masks = 0;
    std::array<DkBlendState, 4> mezclas{};
    uint32_t n_colores = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      if (!claves[i]) {
        continue;
      }
      const uint32_t m = r[kMezcla[i]] & 0x1FFF1FFF;
      const uint32_t mascara = (mascaras >> (i * 4)) & 0xF;
      const uint32_t fuente_c = m & 0x1F, op = (m >> 5) & 0x7, destino_c = (m >> 8) & 0x1F;
      const uint32_t fuente_a = (m >> 16) & 0x1F, op_a = (m >> 21) & 0x7, destino_a = (m >> 24) & 0x1F;
      // Blending only where it changes a written channel (the Vulkan backend's criterion).
      const bool color_directo = fuente_c == 1 && destino_c == 0 && op == 0;
      const bool alfa_directo = fuente_a == 1 && destino_a == 0 && op_a == 0;
      const bool mezcla = ((mascara & 0x7) && !color_directo) || ((mascara & 0x8) && !alfa_directo);
      dkColorStateSetBlendEnable(&cs, n_colores, mezcla);
      dkColorWriteStateSetMask(&cw, n_colores, mascara);
      DkBlendState& b = mezclas[n_colores];
      b = Ceros<DkBlendState>();
      if (mezcla) {
        b.colorBlendOp = OperacionDe(op);
        b.srcColorBlendFactor = FactorDe(fuente_c);
        b.dstColorBlendFactor = FactorDe(destino_c);
        b.alphaBlendOp = OperacionDe(op_a);
        b.srcAlphaBlendFactor = FactorDe(fuente_a);
        b.dstAlphaBlendFactor = FactorDe(destino_a);
      }
      ++n_colores;
    }
    repetible = cs.blendEnableMask == 0;
    if (!g_.valido || !Iguales(cs, g_.color)) {
      dkCmdBufBindColorState(cmd, &cs);
      g_.color = cs;
    }
    if (!g_.valido || !Iguales(cw, g_.mascaras)) {
      dkCmdBufBindColorWriteState(cmd, &cw);
      g_.mascaras = cw;
    }
    for (uint32_t i = 0; i < n_colores; ++i) {
      if ((cs.blendEnableMask >> i) & 0x1) {
        if (!g_.valido || !Iguales(mezclas[i], g_.mezclas[i])) {
          dkCmdBufBindBlendState(cmd, i, &mezclas[i]);
          g_.mezclas[i] = mezclas[i];
        }
      }
    }
  }
  {
    DkDepthStencilState ds = Ceros<DkDepthStencilState>();
    ds.depthCompareOp = DkCompareOp_Always;
    ds.stencilFrontFailOp = ds.stencilFrontPassOp = ds.stencilFrontDepthFailOp = DkStencilOp_Keep;
    ds.stencilBackFailOp = ds.stencilBackPassOp = ds.stencilBackDepthFailOp = DkStencilOp_Keep;
    ds.stencilFrontCompareOp = ds.stencilBackCompareOp = DkCompareOp_Always;
    if (claves[4]) {
      const uint32_t d = control_profundidad;
      ds.depthTestEnable = (d >> 1) & 0x1;
      ds.depthWriteEnable = ((d >> 1) & 0x1) && ((d >> 2) & 0x1);
      ds.depthCompareOp = DkCompareOp(((d >> 4) & 0x7) + 1);  // the Xenos functions in deko3d's order, from 1
      // deko_sin_estencil (diagnostic): Halo 3 writes its stencil (a dither pattern) through a colour view of the depth
      // buffer's EDRAM, which is not carried into the depth image yet; without it every stencil test fails.
      static const bool sin_estencil = rex::x360::GetDekoSettings().sin_estencil.Get();
      static const bool sin_profundidad = rex::x360::GetDekoSettings().sin_prueba_profundidad.Get();
      ds.stencilTestEnable = (d & 0x1) && !sin_estencil;
      if (sin_profundidad) {
        ds.depthCompareOp = DkCompareOp_Always;  // deko_sin_prueba_profundidad (diagnostic)
      }
      repetible = repetible && !ds.depthWriteEnable && !ds.stencilTestEnable;
      ds.stencilFrontFailOp = DkStencilOp(((d >> 11) & 0x7) + 1);
      ds.stencilFrontPassOp = DkStencilOp(((d >> 14) & 0x7) + 1);
      ds.stencilFrontDepthFailOp = DkStencilOp(((d >> 17) & 0x7) + 1);
      ds.stencilFrontCompareOp = DkCompareOp(((d >> 8) & 0x7) + 1);
      if ((d >> 7) & 0x1) {
        ds.stencilBackCompareOp = DkCompareOp(((d >> 20) & 0x7) + 1);
        ds.stencilBackFailOp = DkStencilOp(((d >> 23) & 0x7) + 1);
        ds.stencilBackPassOp = DkStencilOp(((d >> 26) & 0x7) + 1);
        ds.stencilBackDepthFailOp = DkStencilOp(((d >> 29) & 0x7) + 1);
      } else {
        ds.stencilBackCompareOp = ds.stencilFrontCompareOp;
        ds.stencilBackFailOp = ds.stencilFrontFailOp;
        ds.stencilBackPassOp = ds.stencilFrontPassOp;
        ds.stencilBackDepthFailOp = ds.stencilFrontDepthFailOp;
      }
      // The write mask goes to 0 when the stencil already holds what this draw writes (MatchFirstPass: one-sided only).
      const uint32_t frente =
          r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK)] & (stencil_already_written ? 0xFF00FFFFu : 0xFFFFFFFFu);
      const uint32_t dorso = ((d >> 7) & 0x1) ? r[uint32_t(rex::xenos::Register::RB_STENCILREFMASK_BF)] : frente;
      if (ds.stencilTestEnable && (!g_.valido || frente != g_.stencil[0] || dorso != g_.stencil[1])) {
        // ref in bits 0-7, compare mask in 8-15, write mask in 16-23
        dkCmdBufSetStencil(cmd, DkFace_Front, uint8_t(frente >> 16), uint8_t(frente), uint8_t(frente >> 8));
        dkCmdBufSetStencil(cmd, DkFace_Back, uint8_t(dorso >> 16), uint8_t(dorso), uint8_t(dorso >> 8));
        g_.stencil[0] = frente;
        g_.stencil[1] = dorso;
      }
    }
    if (!g_.valido || !Iguales(ds, g_.profundidad)) {
      dkCmdBufBindDepthStencilState(cmd, &ds);
      g_.profundidad = ds;
    }
  }
  {
    const float mezcla_constante[4] = {Flotante(r[uint32_t(rex::xenos::Register::RB_BLEND_RED)]),
                                       Flotante(r[uint32_t(rex::xenos::Register::RB_BLEND_GREEN)]),
                                       Flotante(r[uint32_t(rex::xenos::Register::RB_BLEND_BLUE)]),
                                       Flotante(r[uint32_t(rex::xenos::Register::RB_BLEND_ALPHA)])};
    if (!g_.valido || std::memcmp(mezcla_constante, g_.mezcla_constante, sizeof(mezcla_constante)) != 0) {
      dkCmdBufSetBlendConst(cmd, mezcla_constante[0], mezcla_constante[1], mezcla_constante[2], mezcla_constante[3]);
      std::memcpy(g_.mezcla_constante, mezcla_constante, sizeof(mezcla_constante));
    }
    // No clamp, as Mesa programs it (HowToDeko3d.md, section 6, item 8); deko3d doubles the units like nvc0.
    if (con_sesgo && (!g_.valido || std::memcmp(sesgo, g_.sesgo, sizeof(sesgo)) != 0)) {
      dkCmdBufSetDepthBias(cmd, sesgo[0], 0.0f, sesgo[1]);
      std::memcpy(g_.sesgo, sesgo, sizeof(sesgo));
    }
    if (!g_.valido || reinicio != g_.reinicio) {
      dkCmdBufSetPrimitiveRestart(cmd, reinicio, 0xFFFFFFFFu);
      g_.reinicio = reinicio;
    }
  }
  {
    // A negative height (a flipped target) is a positive one with the clip-space y negated: deko3d computes the
    // viewport rectangle unsigned (HowToDeko3d.md, section 6, item 2).
    const bool volteado = viewport[3] < 0.0f;
    float vp[6];
    std::memcpy(vp, viewport, sizeof(vp));
    if (volteado) {
      vp[1] = viewport[1] + viewport[3];
      vp[3] = -viewport[3];
    }
    if (!g_.valido || std::memcmp(vp, g_.viewport, sizeof(vp)) != 0) {
      const DkViewport v = {vp[0], vp[1], vp[2], vp[3], vp[4], vp[5]};
      dkCmdBufSetViewports(cmd, 0, &v, 1);
      std::memcpy(g_.viewport, vp, sizeof(vp));
    }
    if (!g_.valido || volteado != g_.volteado) {
      const DkViewportSwizzle sw = {DkSwizzle_PositiveX, volteado ? DkSwizzle_NegativeY : DkSwizzle_PositiveY,
                                    DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
      dkCmdBufSetViewportSwizzles(cmd, 0, &sw, 1);
      g_.volteado = volteado;
    }
    if (!g_.valido || !Iguales(tijera, g_.tijera)) {
      dkCmdBufSetScissors(cmd, 0, &tijera, 1);
      g_.tijera = tijera;
    }
  }
  const EntradaVerticesDk* const estado_vertices = por_atributos ? info_vs.por_atributos.get() : entrada;
  if (!g_.valido || estado_vertices != g_.entrada) {
    dkCmdBufBindVtxAttribState(cmd, estado_vertices->atributos.data(), estado_vertices->n_atributos);
    dkCmdBufBindVtxBufferState(cmd, estado_vertices->estado_bufers.data(), uint32_t(estado_vertices->enlaces.size()));
    g_.entrada = estado_vertices;
  }
  if (n_texturas && (!g_.valido || n_texturas > g_.n_texturas ||
                     std::memcmp(texturas.data(), g_.texturas.data(), n_texturas * sizeof(DkResHandle)) != 0)) {
    dkCmdBufBindTextures(cmd, DkStage_Fragment, 0, texturas.data(), n_texturas);
    std::copy(texturas.begin(), texturas.begin() + n_texturas, g_.texturas.begin());
    g_.n_texturas = std::max(g_.n_texturas, n_texturas);
  }
  if (n_vertex_textures) {
    dkCmdBufBindTextures(cmd, DkStage_Vertex, 0, vertex_textures.data(), n_vertex_textures);
  }
  g_.valido = true;

  // --- Uploads: vertices, indices and constants (the space was checked above: this slot)
  cortar_sub(5);
  cortar_etapa(2);
  std::array<DkBufExtents, 16> bufers{};
  for (size_t b = 0; b < entrada->enlaces.size(); ++b) {
    const Origen& origen = origenes[b];
    // Kept from an earlier frame with the same content (or kept now, the second time it is seen unchanged).
    if (geometria_.activo()) {
      const deko::AlmacenGeometria::Resultado en_almacen = geometria_.Buscar(
          origen.datos, origen.bytes, uint64_t(origen.orden), origen.bytes, [&](uint8_t* destino, uint32_t&, uint32_t&) {
            CopiarVertices(TrabajoCopia{origen.datos, destino, origen.bytes / 4, origen.orden});
          });
      if (en_almacen.gpu) {
        geometria_.Usar(en_almacen.entrada, trabajo_);
        bufers[b] = {en_almacen.gpu, origen.bytes};
        continue;
      }
    }
    // The same guest range in the same order already copied in this work slot: bound again, not copied.
    const uint64_t direccion = uint64_t(reinterpret_cast<uintptr_t>(origen.datos));
    uint64_t ya = 0;
    if (dedupe_.Buscar(direccion, origen.bytes, uint32_t(origen.orden), ya)) {
      bufers[b] = {DkGpuAddr(ya), origen.bytes};
      continue;
    }
    const deko::Subida s = nucleo_.Reservar(origen.bytes, 16);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    CopiarVertices(TrabajoCopia{origen.datos, s.cpu, origen.bytes / 4, origen.orden});
    dedupe_.Anotar(direccion, origen.bytes, uint32_t(origen.orden), uint64_t(s.gpu));
    bufers[b] = {s.gpu, origen.bytes};
  }
  // One call per buffer. deko3d 0.5.0's dkCmdBufBindVtxBuffers reserves 5 words per buffer and writes 6: with n
  // buffers near the end of a command memory piece, up to n - 1 words land in the next piece, the next command
  // overwrites them and the GPU reads that command's header as data (the console's GPU method error of 2026-10-09,
  // HowToDeko3d.md, section 6, item 17). With one buffer, the 5 reserved words leave room for the sixth.
  for (size_t b = 0; b < entrada->enlaces.size(); ++b) {
    dkCmdBufBindVtxBuffers(cmd, uint32_t(b), &bufers[b], 1);
  }
  for (uint32_t b = 0; b < n_bufers_atributos; ++b) {
    dkCmdBufBindVtxBuffers(cmd, b, &bufers_atributos[b], 1);
  }
  cortar_etapa(3);
  DkGpuAddr dir_indices = 0;
  if (con_indices) {
    if (indices_almacen.gpu) {
      geometria_.Usar(indices_almacen.entrada, trabajo_);
      dir_indices = indices_almacen.gpu;
    } else {
      const deko::Subida s = nucleo_.Reservar(bytes_indices, 16);
      if (!s) {
        return Rechazar(13, "sin sitio en el anillo de subida");
      }
      uint32_t minimo, maximo;
      if (parche) {
        std::memcpy(s.cpu, indices_parche_.data(), bytes_indices);
      } else if (indices_de_16) {
        IndicesDe16<true>(indices_datos, n_indices, reinterpret_cast<uint16_t*>(s.cpu),
                          indices_orden == xenos::Endian::k8in16, minimo, maximo);
      } else {
        IndicesDe32<true>(indices_datos, n_indices, indices32, indices_orden, reinicio, indice_reinicio, desplazamiento,
                          reinterpret_cast<uint32_t*>(s.cpu), minimo, maximo);
      }
      dir_indices = s.gpu;
    }
    dkCmdBufBindIdxBuffer(cmd, indices_de_16 ? DkIdxFormat_Uint16 : DkIdxFormat_Uint32, dir_indices);
  }
  cortar_etapa(4);
  static const bool por_diferencias = rex::x360::GetDekoSettings().constantes_por_diferencias.Get();
  if (por_diferencias && !es_cielo) {
    constexpr uint32_t kBloqueCompartidas = 768;  // dkCmdBufPushConstants wants the block size in 256-byte steps
    if (bloques_trabajo_ != trabajo_) {
      // A new work: the blocks start as the registers are now (the GPU has not started this work: CPU writes).
      const deko::Subida v = nucleo_.Reservar(kUboBytesVs, DK_UNIFORM_BUF_ALIGNMENT);
      const deko::Subida f = nucleo_.Reservar(kUboBytesPs, DK_UNIFORM_BUF_ALIGNMENT);
      const deko::Subida c = nucleo_.Reservar(kBloqueCompartidas, DK_UNIFORM_BUF_ALIGNMENT);
      if (!v || !f || !c) {
        return Rechazar(13, "sin sitio en el anillo de subida");
      }
      std::memcpy(v.cpu, r + kRegConstantesVs, kUboBytesVs);
      std::memcpy(sombra_vs_.data(), r + kRegConstantesVs, kUboBytesVs);
      std::memcpy(f.cpu, r + kRegConstantesPs, kUboBytesPs);
      std::memcpy(sombra_ps_.data(), r + kRegConstantesPs, kUboBytesPs);
      std::memcpy(c.cpu, compartidas, sizeof(compartidas));
      std::memcpy(sombra_compartidas_.data(), compartidas, sizeof(compartidas));
      bloque_vs_ = v.gpu;
      bloque_ps_ = f.gpu;
      bloque_compartidas_ = c.gpu;
      bloques_trabajo_ = trabajo_;
      bloque_vs_generacion_ = p.generacion_constantes_vs;
      bloque_ps_generacion_ = p.generacion_constantes_ps;
      bloque_vs_cubierto_ = kUboBytesVs;
      bloque_ps_cubierto_ = kUboBytesPs;
      if (p.sucio_constantes) {  // everything is in sync now
        std::fill_n(p.sucio_constantes, 8, uint64_t(0));
      }
    } else {
      // What changed since what was pushed, within what this draw's shaders read. With the sink's dirty bits only
      // the registers written since are compared inside what is already pushed (the rest of it still equals the
      // registers); without them, everything the shader reads.
      uint64_t* const sucio = p.sucio_constantes;
      if (bloque_vs_generacion_ != p.generacion_constantes_vs) {
        bloque_vs_generacion_ = p.generacion_constantes_vs;
        if (sucio) {
          registros_empujados_ += EmpujarSucias(cmd, bloque_vs_, kUboBytesVs, r + kRegConstantesVs, sombra_vs_.data(),
                                                sucio, bloque_vs_cubierto_, empujes_);
        } else {
          bloque_vs_cubierto_ = 0;
        }
      }
      if (bytes_vs > bloque_vs_cubierto_) {
        registros_empujados_ += EmpujarDiferencias(cmd, bloque_vs_, kUboBytesVs, r + kRegConstantesVs,
                                                   sombra_vs_.data(), bloque_vs_cubierto_, bytes_vs, empujes_);
        bloque_vs_cubierto_ = bytes_vs;
      }
      if (ps) {
        if (bloque_ps_generacion_ != p.generacion_constantes_ps) {
          bloque_ps_generacion_ = p.generacion_constantes_ps;
          if (sucio) {
            registros_empujados_ += EmpujarSucias(cmd, bloque_ps_, kUboBytesPs, r + kRegConstantesPs, sombra_ps_.data(),
                                                  sucio + 4, bloque_ps_cubierto_, empujes_);
          } else {
            bloque_ps_cubierto_ = 0;
          }
        }
        if (bytes_ps > bloque_ps_cubierto_) {
          registros_empujados_ += EmpujarDiferencias(cmd, bloque_ps_, kUboBytesPs, r + kRegConstantesPs,
                                                     sombra_ps_.data(), bloque_ps_cubierto_, bytes_ps, empujes_);
          bloque_ps_cubierto_ = bytes_ps;
        }
      }
      registros_empujados_ += EmpujarDiferencias(cmd, bloque_compartidas_, kBloqueCompartidas, compartidas,
                                                 sombra_compartidas_.data(), 0, sizeof(compartidas), empujes_);
    }
    if (bloque_vs_ != g_.ubo[0]) {
      dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, bloque_vs_, kUboBytesVs);
      g_.ubo[0] = bloque_vs_;
    }
    if (ps && bloque_ps_ != g_.ubo[1]) {
      dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 1, bloque_ps_, kUboBytesPs);
      g_.ubo[1] = bloque_ps_;
    }
    if (bloque_compartidas_ != g_.ubo[2]) {
      dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 2, bloque_compartidas_, kBloqueCompartidas);
      dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 2, bloque_compartidas_, kBloqueCompartidas);
      g_.ubo[2] = bloque_compartidas_;
    }
  } else {
  // Only the registers each shader reads (EntradaShader::constantes_bytes); the copy is reused while their
  // generation and the slot are the same and it covers what this shader needs. The deferred sky always gets its own
  // copies (they stay as they are until it is replayed).
  if (constantes_trabajo_ != trabajo_ || es_cielo) {
    constantes_trabajo_ = trabajo_;
    constantes_vs_generacion_ = constantes_ps_generacion_ = UINT64_MAX;
  }
  if (constantes_vs_generacion_ != p.generacion_constantes_vs || bytes_vs > constantes_vs_bytes_) {
    const deko::Subida s = nucleo_.Reservar(std::max(bytes_vs, kUboBytesVs), DK_UNIFORM_BUF_ALIGNMENT);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    std::memcpy(s.cpu, r + kRegConstantesVs, bytes_vs);
    constantes_vs_gpu_ = s.gpu;
    constantes_vs_generacion_ = p.generacion_constantes_vs;
    constantes_vs_bytes_ = bytes_vs;
  }
  if (ps && (constantes_ps_generacion_ != p.generacion_constantes_ps || bytes_ps > constantes_ps_bytes_)) {
    const deko::Subida s = nucleo_.Reservar(std::max(bytes_ps, kUboBytesPs), DK_UNIFORM_BUF_ALIGNMENT);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    std::memcpy(s.cpu, r + kRegConstantesPs, bytes_ps);
    constantes_ps_gpu_ = s.gpu;
    constantes_ps_generacion_ = p.generacion_constantes_ps;
    constantes_ps_bytes_ = bytes_ps;
  }
  if (compartidas_trabajo_ != trabajo_ || es_cielo ||
      std::memcmp(compartidas, compartidas_previas_, sizeof(compartidas)) != 0) {
    const deko::Subida s = nucleo_.Reservar(kUboBytesCompartidas, DK_UNIFORM_BUF_ALIGNMENT);
    if (!s) {
      return Rechazar(13, "sin sitio en el anillo de subida");
    }
    std::memcpy(s.cpu, compartidas, sizeof(compartidas));
    std::memcpy(compartidas_previas_, compartidas, sizeof(compartidas));
    compartidas_gpu_ = s.gpu;
    compartidas_trabajo_ = trabajo_;
  }
  if (constantes_vs_gpu_ != g_.ubo[0]) {
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, constantes_vs_gpu_, kUboBytesVs);
    g_.ubo[0] = constantes_vs_gpu_;
  }
  if (ps && constantes_ps_gpu_ != g_.ubo[1]) {
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 1, constantes_ps_gpu_, kUboBytesPs);
    g_.ubo[1] = constantes_ps_gpu_;
  }
  if (compartidas_gpu_ != g_.ubo[2]) {
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 2, compartidas_gpu_, kUboBytesCompartidas);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Fragment, 2, compartidas_gpu_, kUboBytesCompartidas);
    g_.ubo[2] = compartidas_gpu_;
  }
  }

  // --- The draw
  if (es_cielo) {
    // Deferred: its state is what g_ holds now; its buffers stay in this slot's ring until the work is submitted, and
    // the work is not closed with it pending (CerrarTrabajo emits it).
    cielo_.estado = g_;
    cielo_.bufers = bufers;
    cielo_.n_bufers = uint32_t(entrada->enlaces.size());
    cielo_.con_indices = con_indices;
    cielo_.indices_de_16 = indices_de_16;
    cielo_.indices = dir_indices;
    cielo_.primitiva = primitiva;
    cielo_.n_indices = n_indices;
    cielo_.vmin = vmin;
    cielo_.cuenta = cuenta;
    cielo_pendiente_ = true;
    ++cielo_aplazados_;
  } else {
    // A profiled frame (nfsmw_dk_perfil_gpu_s): a timestamp before and after the draw, 32 bytes per draw.
    const bool marcar = perfilando_ && perfil_marcas_.size() < kMarcasPerfil;
    // The repeat test: the first draw of a pass, when drawing it again changes nothing, is drawn and timed twice. A
    // second time much faster than the first means the first paid for something else (a flush, a wait), not for
    // its pixels.
    const bool repetir = marcar && repetible && dibujos_en_pase_ == 0 && perfil_marcas_.size() + 5 < kMarcasPerfil;
    // nfsmw_dk_perfil_variantes: a full-screen textured draw of that kind is also drawn, before its real second copy
    // (the last one decides the image), with sampler 0 (bilinear, clamped, base level) on every texture (2), with the
    // empty 1x1 textures (3), and writing only target 0 (4): which part of its cost is the sampling, the texture
    // reads or the outputs.
    const uint32_t elementos = con_indices ? n_indices : cuenta;
    // Halo 3's vehicle glass (the Warthog's, the Pelican's, and its cracks), which must be added to what is behind: the
    // state of its first draws, and of one every ten seconds or so, goes to the log with every constant it reads.
    const bool es_vidrio = ps && EsVidrio(ps->huella);
    if (es_vidrio) {
      g_vidrio_dibujado.store(true, std::memory_order_relaxed);
    }
    const bool vidrio = es_vidrio && rex::x360::GetDekoSettings().anotar_planos.Get() && vidrios_anotados_ < 60 && (vidrios_anotados_ < 12 || fotograma_ >= vidrio_siguiente_);
    if (volcando_captura_ || vidrio) {
      std::string linea = std::format(
          "  d PS n{} VS n{} pase {}x{} vp {:.0f},{:.0f} {:.0f}x{:.0f} prim {} elem {} mezcla {:08X} color {:08X} ref {:.3f} "
          "mascaras {:04X} z {:08X} mezcla1 {:08X} booleanos {:08X} microcodigo {:016X}",
          ps ? ps->numero : 9999u, p.vs ? p.vs->numero : 9999u, g_.pase_ancho, g_.pase_alto, viewport[0], viewport[1],
          viewport[2], viewport[3], uint32_t(primitiva), elementos, r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)],
          r[uint32_t(rex::xenos::Register::RB_COLORCONTROL)], Flotante(r[uint32_t(rex::xenos::Register::RB_ALPHA_REF)]), mascaras, control_profundidad,
          r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL1)], r[kRegBooleanos + 4], ps ? ps->huella : 0);
      if (ps) {
        for (const SamplerShader& sampler : ps->samplers) {
          if (sampler.registro < 16) {
            const uint32_t* fetch = r + kRegFetch + uint32_t(sampler.registro) * 6;
            const uint32_t base = ((fetch[1] >> 12) << 12) & 0x1FFFFFFF;
            linea += std::format(" t{}={:08X}/f{}/{}x{}{}{}", sampler.registro, base, fetch[1] & 0x3F,
                                 (fetch[2] & 0x1FFF) + 1, ((fetch[2] >> 13) & 0x1FFF) + 1,
                                 (texturas[sampler.registro] & 0xFFFFF) < 3 ? "/VACIA" : "",
                                 TexturaResuelta(base) ? "/R" : "");
            // A 1x1 texture (Halo 3's fade and tint colors): its word as the guest wrote it.
            if (!(fetch[2] & 0x3FFFFFF) && !TexturaResuelta(base)) {
              uint32_t palabra;
              std::memcpy(&palabra, memoria_.TranslatePhysical(base), 4);
              linea += std::format("/v{:08X}", palabra);
            }
          }
        }
      }
      // A few pixel shader constants (lighting scales c0-c2, material tint c98, texture transforms c99-c100, Direct3D's literals c254-c255),
      // to read what an alpha test or a tint does to the draw.
      if (ps) {
        for (const uint32_t c : {0u, 1u, 2u, 98u, 99u, 100u, 254u, 255u}) {
          float v[4];
          std::memcpy(v, r + kRegConstantesPs + c * 4, sizeof(v));
          linea += std::format(" c{}=({:.3g},{:.3g},{:.3g},{:.3g})", c, v[0], v[1], v[2], v[3]);
        }
      }
      // The depth path: PA_CL_VTE_CNTL, ZSCALE/ZOFFSET, PA_CL_CLIP_CNTL, the host depth range; for a draw without a
      // pixel shader (depth-only, Direct3D's clears) the first vertex's z as fetch constant 0 holds it.
      linea += std::format(" vte={:03X} zs={:.4g} zo={:.4g} clip={:08X} rango={:.4g}..{:.4g}",
                           r[uint32_t(rex::xenos::Register::PA_CL_VTE_CNTL)], Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_ZSCALE)]),
                           Flotante(r[uint32_t(rex::xenos::Register::PA_CL_VPORT_ZOFFSET)]), r[uint32_t(rex::xenos::Register::PA_CL_CLIP_CNTL)],
                           viewport[4], viewport[5]);
      if (!ps && (r[kRegFetch] & 0x3) == uint32_t(xenos::FetchConstantType::kVertex)) {
        uint32_t crudo;
        std::memcpy(&crudo, memoria_.TranslatePhysical((r[kRegFetch] & ~0x3u) + 8), 4);
        crudo = xenos::GPUSwap(crudo, static_cast<xenos::Endian>(r[kRegFetch + 1] & 0x3));
        float z;
        std::memcpy(&z, &crudo, 4);
        linea += std::format(" z_vertice={:.4g}", z);
      }
      // Where it draws: each color target's EDRAM base and format, and the depth one.
      for (uint32_t i = 0; i < 5; ++i) {
        if (claves[i]) {
          linea += std::format(" {}{}={:03X}/f{}", i < 4 ? "rt" : "z", i < 4 ? i : 0u,
                               uint32_t(claves[i] >> 24) & 0xFFF, uint32_t(claves[i] >> 16) & 0xF);
          if (i < 4) {
            // Its exponent bias (RB_COLOR_INFO bits 20-25, signed): the shaders scale their output by 2^this.
            static constexpr uint32_t kInfoRt[4] = {uint32_t(rex::xenos::Register::RB_COLOR_INFO), uint32_t(rex::xenos::Register::RB_COLOR1_INFO),
                                                    uint32_t(rex::xenos::Register::RB_COLOR2_INFO), uint32_t(rex::xenos::Register::RB_COLOR3_INFO)};
            const int32_t sesgo_rt = int32_t(r[kInfoRt[i]] << 6) >> 26;
            if (sesgo_rt) {
              linea += std::format("/sesgo{}", sesgo_rt);
            }
          }
        }
      }
      // See-through draws that reflect a cube map, whole: what is needed to run the same shader again elsewhere.
      if (vidrio || (ps && (r[uint32_t(rex::xenos::Register::RB_BLENDCONTROL0)] & 0x1FFF) != 1 &&
                     std::ranges::any_of(ps->samplers, [](const SamplerShader& s) { return s.tipo == 9 || s.tipo == 14; }))) {
        linea += std::format(" tijera={},{},{}x{} enlazado={:X}/{:X}", tijera.x, tijera.y, tijera.width, tijera.height,
                             uint32_t(g_.color.blendEnableMask), uint32_t(g_.mascaras.masks));
        for (const SamplerShader& sampler : ps->samplers) {
          if (sampler.registro < 32) {
            const uint32_t* f = r + kRegFetch + uint32_t(sampler.registro) * 6;
            linea += std::format(" f{}={:08X},{:08X},{:08X},{:08X},{:08X},{:08X}", sampler.registro, f[0], f[1], f[2], f[3], f[4], f[5]);
          }
        }
        for (uint32_t c = 0; c < 256; ++c) {
          float v[4];
          std::memcpy(v, r + kRegConstantesPs + c * 4, sizeof(v));
          if (v[0] != 0.0f || v[1] != 0.0f || v[2] != 0.0f || v[3] != 0.0f) {
            linea += std::format(" k{}={:.5g},{:.5g},{:.5g},{:.5g}", c, v[0], v[1], v[2], v[3]);
          }
        }
      }
      if (vidrio) {
        ++vidrios_anotados_;
        vidrio_siguiente_ = fotograma_ + 250;
        REXLOG_CAT_INFO(rex::log::deko, "[deko3d] vidrio, fotograma {}:{}", fotograma_, linea);
      }
      if (volcando_captura_) {
        volcado_dibujos_.push_back(std::move(linea));
        if (volcado_dibujos_.size() > 2500) {
          volcado_dibujos_.pop_front();
        }
      }
    }
    const bool variantes = repetir && n_texturas && elementos <= 6 && rex::x360::GetDekoSettings().perfil_variantes.Get();
    uint32_t veces[5] = {0, 1};
    uint32_t n_veces = repetir ? 2 : 1;
    if (variantes) {
      n_veces = 0;
      veces[n_veces++] = 0;
      veces[n_veces++] = 2;
      veces[n_veces++] = 3;
      if (mascaras & 0xFFF0) {
        veces[n_veces++] = 4;
      }
      veces[n_veces++] = 1;
    }
    // nfsmw_dk_perfil_barrera: the first draw of each pass (and every copy of the tests) is timed after the GPU has
    // finished everything before it, so no earlier work (a copy, a clear, a wait) is counted as the draw's.
    const bool barrera = marcar && (dibujos_en_pase_ == 0) && rex::x360::GetDekoSettings().perfil_barrera.Get();
    const bool contando = consulta_abierta_ && MarcarOclusion();
    for (uint32_t k = 0; k < n_veces; ++k) {
      const uint32_t vez = veces[k];
      const DkGpuAddr marca_vez = perfil_gpu_ + DkGpuAddr(perfil_marcas_.size()) * 32;
      if (vez == 2 || vez == 3) {
        std::array<DkResHandle, 32> otras = texturas;
        for (uint32_t t = 0; t < n_texturas; ++t) {
          otras[t] = vez == 2 ? (otras[t] & 0xFFFFF) : dkMakeTextureHandle(0, 0);
        }
        if (vez == 3 && ps) {
          for (const SamplerShader& sampler : ps->samplers) {
            if (sampler.registro < 16) {
              otras[sampler.registro] = dkMakeTextureHandle(VaciaDe(sampler.tipo), 0);
            }
          }
        }
        dkCmdBufBindTextures(cmd, DkStage_Fragment, 0, otras.data(), n_texturas);
      } else if (vez == 4) {
        DkColorWriteState solo0 = g_.mascaras;
        dkColorWriteStateSetMask(&solo0, 1, 0);
        dkColorWriteStateSetMask(&solo0, 2, 0);
        dkColorWriteStateSetMask(&solo0, 3, 0);
        dkCmdBufBindColorWriteState(cmd, &solo0);
      }
      if (marcar) {
        if (barrera) {
          dkCmdBufBarrier(cmd, DkBarrier_Full, 0);
        }
        dkCmdBufReportCounter(cmd, DkCounter_Timestamp, marca_vez);
      }
      if (plants) {
        for (const auto& [desde, n] : plant_runs_) {
          if (con_indices) {
            dkCmdBufDrawIndexed(cmd, primitiva, n, 1, desde, -int32_t(vmin), 0);
          } else {
            dkCmdBufDraw(cmd, primitiva, n, 1, desde, 0);
          }
        }
      } else if (con_indices) {
        dkCmdBufDrawIndexed(cmd, primitiva, n_indices, 1, 0, -int32_t(vmin), 0);
      } else {
        dkCmdBufDraw(cmd, primitiva, cuenta, 1, 0, 0);
      }
      if (marcar) {
        dkCmdBufReportCounter(cmd, DkCounter_Timestamp, marca_vez + 16);
        perfil_marcas_.push_back({vs, fs, g_.pase_serie, categoria_pase_, g_.pase_ancho, g_.pase_alto, claves[0],
                                  claves[4], elementos, std::abs(viewport[2]), std::abs(viewport[3]), tijera.width,
                                  tijera.height, mascaras, control_profundidad, tex0_ancho, tex0_alto, tex0_formato,
                                  tex0_sampler, n_texturas, vez});
        perfil_trabajo_ = trabajo_;
      }
      if (vez == 2 || vez == 3) {
        dkCmdBufBindTextures(cmd, DkStage_Fragment, 0, texturas.data(), n_texturas);
      } else if (vez == 4) {
        dkCmdBufBindColorWriteState(cmd, &g_.mascaras);
      }
    }
    if (contando) {
      CerrarMarcaOclusion();
    }
    // The first variant draw of a shader: its pixel constants 0-16 once (the downsample's tap offsets).
    if (variantes && ps && constantes_registradas_.insert(fs).second) {
      std::string c;
      for (uint32_t i = 0; i < 17; ++i) {
        float v[4];
        std::memcpy(v, r + kRegConstantesPs + i * 4, sizeof(v));
        c += std::format(" c{}=({:.5g},{:.5g},{:.5g},{:.5g})", i, v[0], v[1], v[2], v[3]);
      }
      REXLOG_CAT_INFO(rex::log::deko, "[deko3d] perfil GPU: constantes del PS n{} en su primera prueba de variantes:{}", ps->numero, c);
    }
    ++dibujos_en_pase_;
  }
  // Halo 3's stencil, drawn as the red byte of 8_8_8_8 colour at the depth buffer's EDRAM base (an 8x8 dither pattern
  // per tile): carried into the depth image's stencil (RestaurarEstencil), as the console reads that memory as depth.
  if (claves[0] && !claves[1] && !claves[2] && !claves[3] && (mascaras & 0xF) == 0x1 &&
      ((claves[0] >> 16) & 0xF) == 0 &&
      uint32_t((claves[0] >> 24) & 0xFFF) == (r[uint32_t(rex::xenos::Register::RB_DEPTH_INFO)] & 0xFFF) && imagenes_pase_[0]) {
    const uint32_t info_z = r[uint32_t(rex::xenos::Register::RB_DEPTH_INFO)];
    if (ImagenDk* z = DestinoProfundidad(info_z & 0xFFF, (info_z >> 16) & 0x1, pitch)) {
      DkScissor rect = tijera;
      if (ms_activo_) {  // the restore works in sample space (it ends the pass first)
        rect = {rect.x * 2, rect.y * 2, rect.width * 2, rect.height * 2};
      }
      RestaurarEstencil(*imagenes_pase_[0], *z, rect);
    }
  }
  ++dibujados_;
  cortar_etapa(5);
  ns_grabando_ += deko::AhoraNs() - inicio_ns - (nucleo_.NsEsperandoValla() - espera_inicio_ns);
  return true;
}

}  // namespace rex::x360
