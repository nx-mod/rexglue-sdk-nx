// One memory export element as a large shader stores it (xeno_memexport_crudo: the stream constant with the element's
// index, then its four values), packed as xeno_memexport does in halo3-nx's shader_common.glsl. Keep the two the same.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace rex::x360 {

struct ElementoExport {
  uint32_t direccion = 0, dwords = 0;  // guest byte address; 0 dwords: nothing to write
  uint32_t valor[4] = {};              // in guest byte order
};

inline uint32_t FloatAMedio(float f) {  // packHalf2x16's conversion, to the nearest even
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t signo = (b >> 16) & 0x8000, a = b & 0x7FFFFFFF;
  if (a > 0x7F800000) return signo | 0x7E00;
  if (a >= 0x477FF000) return signo | 0x7C00;
  if (a < 0x33000001) return signo;
  uint32_t mantisa = (a & 0x7FFFFF) | 0x800000;
  const int32_t exponente = int32_t(a >> 23) - 112;
  uint32_t corre = 13, base = 0;
  if (exponente <= 0) {
    corre = uint32_t(14 - exponente);
  } else {
    base = uint32_t(exponente - 1) << 10;
  }
  const uint32_t resto = mantisa & ((1u << corre) - 1), mitad = 1u << (corre - 1);
  mantisa >>= corre;
  mantisa += resto > mitad || (resto == mitad && (mantisa & 1));
  return signo | (base + mantisa);
}

inline ElementoExport EmpaquetarExport(const uint32_t* d) {
  ElementoExport e;
  if ((d[0] >> 30) != 1 || (d[1] >> 23) != 0x96 || (d[2] >> 23) != 0x96 || (d[3] >> 23) != 0x96) return e;
  const uint32_t indice = d[1] & 0x7FFFFF, cuenta = d[3] & 0x7FFFFF;
  const uint32_t orden = d[2] & 7, formato = (d[2] >> 8) & 63, numero = (d[2] >> 16) & 7;
  if (indice >= cuenta) return e;
  uint32_t u[4];
  std::memcpy(u, d + 4, sizeof(u));
  if (d[2] & (1u << 19)) std::swap(u[0], u[2]);
  float v[4];
  std::memcpy(v, u, sizeof(v));
  const auto fijo = [&](float x, uint32_t bits) -> uint32_t {
    const float m = float((1u << ((numero & 1) ? bits - 1 : bits)) - 1);
    if (std::isnan(x)) x = 0.0f;
    if (!(numero & 2)) x *= m;
    x = std::clamp(x, (numero & 1) ? -m : 0.0f, m);
    return uint32_t(int32_t(x < 0.0f ? x - 0.5f : x + 0.5f)) & ((1u << bits) - 1);
  };
  uint32_t* const p = e.valor;
  switch (formato) {
    case 6: case 7: {  // k_8_8_8_8, k_2_10_10_10
      const uint32_t b = formato == 6 ? 8 : 10, w = formato == 6 ? 8 : 2;
      p[0] = fijo(v[0], b) | fijo(v[1], b) << b | fijo(v[2], b) << (b * 2) | fijo(v[3], w) << (b * 3);
      e.dwords = 1;
      break;
    }
    case 25: case 26:  // k_16_16, k_16_16_16_16
      p[0] = fijo(v[0], 16) | fijo(v[1], 16) << 16;
      p[1] = fijo(v[2], 16) | fijo(v[3], 16) << 16;
      e.dwords = formato == 26 ? 2 : 1;
      break;
    case 31: case 32:  // the same, float
      p[0] = FloatAMedio(v[0]) | FloatAMedio(v[1]) << 16;
      p[1] = FloatAMedio(v[2]) | FloatAMedio(v[3]) << 16;
      e.dwords = formato == 32 ? 2 : 1;
      break;
    case 36: case 37: case 38:  // 32-bit floats: 1, 2 or 4
      std::memcpy(p, u, sizeof(u));
      e.dwords = formato == 36 ? 1 : formato == 37 ? 2 : 4;
      break;
    default:
      return e;
  }
  const uint32_t modo = orden <= 3 ? orden : 2;
  for (uint32_t k = 0; k < 4; ++k) {
    const uint32_t x = p[k];
    p[k] = modo == 1   ? (x & 0x00FF00FF) << 8 | ((x >> 8) & 0x00FF00FF)
           : modo == 2 ? x << 24 | (x & 0xFF00) << 8 | ((x >> 8) & 0xFF00) | x >> 24
           : modo == 3 ? x << 16 | x >> 16
                       : x;
  }
  if (orden == 4) { std::swap(p[0], p[1]); std::swap(p[2], p[3]); }
  if (orden == 5) { std::swap(p[0], p[3]); std::swap(p[1], p[2]); }
  e.direccion = (d[0] << 2) + indice * e.dwords * 4;
  return e;
}

}  // namespace rex::x360
