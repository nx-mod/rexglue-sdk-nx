// The runner of export_cpu.cpp for N lanes: included once a width, each in a namespace of its own.

// Unrolled, a value of four vectors stays in registers; as a loop each operation writes it to memory and the next reads it.
#define REX_CADA_DESDE(k, primero) _Pragma("GCC unroll 4") for (uint32_t k = primero; k < N / 4; ++k)
#define REX_CADA(k) REX_CADA_DESDE(k, 0)

// N lanes as 128-bit vectors. Not one 64-byte vector_size type: GCC compares those a lane at a time.
template <class T>
struct Carriles {
  typedef T Q __attribute__((vector_size(16)));
  Q q[N / 4];

  Carriles() = default;
  template <class S>
  explicit Carriles(const Carriles<S>& o) {  // the same bits
    REX_CADA(k) q[k] = Q(o.q[k]);
  }
  T& operator[](uint32_t i) { return reinterpret_cast<T*>(q)[i]; }
  T operator[](uint32_t i) const { return reinterpret_cast<const T*>(q)[i]; }

#define REX_OPERADOR(op)                                               \
  friend Carriles operator op(const Carriles& a, const Carriles& b) {  \
    Carriles s;                                                        \
    REX_CADA(k) s.q[k] = a.q[k] op b.q[k];    \
    return s;                                                          \
  }                                                                    \
  friend Carriles operator op(const Carriles& a, T b) {                \
    Carriles s;                                                        \
    REX_CADA(k) s.q[k] = a.q[k] op b;         \
    return s;                                                          \
  }                                                                    \
  friend Carriles operator op(T a, const Carriles& b) {                \
    Carriles s;                                                        \
    REX_CADA(k) s.q[k] = a op b.q[k];         \
    return s;                                                          \
  }
  REX_OPERADOR(+) REX_OPERADOR(-) REX_OPERADOR(*) REX_OPERADOR(/)
  REX_OPERADOR(&) REX_OPERADOR(|) REX_OPERADOR(^) REX_OPERADOR(<<) REX_OPERADOR(>>)
#undef REX_OPERADOR
#define REX_COMPARACION(op)                                                             \
  friend Carriles<int32_t> operator op(const Carriles& a, const Carriles& b) {          \
    Carriles<int32_t> s;                                                                \
    REX_CADA(k) s.q[k] = a.q[k] op b.q[k];                     \
    return s;                                                                           \
  }                                                                                     \
  friend Carriles<int32_t> operator op(const Carriles& a, T b) {                        \
    Carriles<int32_t> s;                                                                \
    REX_CADA(k) s.q[k] = a.q[k] op b;                          \
    return s;                                                                           \
  }
  REX_COMPARACION(==) REX_COMPARACION(!=) REX_COMPARACION(<) REX_COMPARACION(<=) REX_COMPARACION(>) REX_COMPARACION(>=)
#undef REX_COMPARACION
  Carriles operator~() const {
    Carriles s;
    REX_CADA(k) s.q[k] = ~q[k];
    return s;
  }
  Carriles operator-() const {
    Carriles s;
    REX_CADA(k) s.q[k] = -q[k];
    return s;
  }
  Carriles& operator&=(const Carriles& o) { return *this = *this & o; }
  Carriles& operator|=(const Carriles& o) { return *this = *this | o; }
};
typedef Carriles<float> V;
typedef Carriles<int32_t> I;
typedef Carriles<uint32_t> U;

template <class T>
inline V AFloat(const Carriles<T>& a) {
  V s;
  REX_CADA(k) s.q[k] = __builtin_convertvector(a.q[k], V::Q);
  return s;
}
inline V Todos(float f) {
  V s;
  REX_CADA(k) s.q[k] = vdupq_n_f32(f);
  return s;
}
inline V Elige(const I& m, const V& a, const V& b) {
  V s;
  REX_CADA(k) s.q[k] = vbslq_f32(uint32x4_t(m.q[k]), a.q[k], b.q[k]);
  return s;
}
inline bool Alguno(const I& m) {
  I::Q x = m.q[0];
  REX_CADA_DESDE(k, 1) x |= m.q[k];
  return vmaxvq_u32(uint32x4_t(x)) != 0;
}
// f, one lane at a time, where `raros` (what the vector form does not cover); the vector form elsewhere.
template <class F, class G>
inline V CadaQ(const I& activos, const V& a, F vectorial, G f) {
  V s;
  I raros;
  REX_CADA(k) {
    uint32x4_t raro;
    s.q[k] = vectorial(a.q[k], raro);
    raros.q[k] = I::Q(raro);
  }
  raros &= activos;
  if (__builtin_expect(Alguno(raros), 0)) {
    for (uint32_t i = 0; i < N; ++i) {
      if (raros[i]) s[i] = f(a[i]);
    }
  }
  return s;
}
inline V Exp2(const I& m, const V& a) {
  return CadaQ(m, a, Exp2Q, [](float f) { return std::exp2(f); });
}
inline V Log2(const I& m, const V& a) {
  return CadaQ(m, a, Log2Q, [](float f) { return std::log2(f); });
}

// One eM of every lane, packed.
struct ExportCarriles {
  I si;                        // in: the lanes that export
  U direccion;                 // guest byte address
  uint32_t dwords[N];          // 0: nothing to write
  alignas(16) uint32_t valor[N][4];
};

// EmpaquetarExport (export_crudo.h) of all the lanes at once, `n` elements after the index in eA. False, with nothing
// done, when they do not share the stream. Keep the two the same.
bool EmpaquetarCarriles(const V* eA, const V* eM, uint32_t n, uint32_t quarters, ExportCarriles& x) {
  const U d0 = U(eA[0]), d1 = U(eA[1]) + n, d2 = U(eA[2]), d3 = U(eA[3]);
  uint32_t l = 0;
  while (l < N && !x.si[l]) ++l;
  if (l == N) return false;
  const uint32_t base = d0[l], modo = d2[l], cuantos = d3[l];
  if ((base >> 30) != 1 || (modo >> 23) != 0x96 || (cuantos >> 23) != 0x96 ||
      Alguno(x.si & (I(d0 != base) | I(d2 != modo) | I(d3 != cuantos)))) {
    return false;
  }
  const uint32_t orden = modo & 7, formato = (modo >> 8) & 63, numero = (modo >> 16) & 7;
  const uint32_t dwords = formato == 6 || formato == 7 || formato == 25 || formato == 31 || formato == 36 ? 1
                          : formato == 26 || formato == 32 || formato == 37                                ? 2
                          : formato == 38                                                                  ? 4
                                                                                                           : 0;
  if (!dwords) return false;
  const I dentro = x.si & I((d1 >> 23) == 0x96u) & I((d1 & 0x7FFFFFu) < (cuantos & 0x7FFFFF));
  x.direccion = ((d1 & 0x7FFFFFu) << (dwords == 1 ? 2 : dwords == 2 ? 3 : 4)) + (base << 2);
  const bool cambia = (modo >> 19) & 1;
  for (uint32_t k = 0; k < quarters; ++k) {
    const float32x4_t v[4] = {eM[cambia ? 2 : 0].q[k], eM[1].q[k], eM[cambia ? 0 : 2].q[k], eM[3].q[k]};
    uint32x4_t p[4] = {};
    const auto fijo = [&](float32x4_t c, uint32_t bits) {
      const float32x4_t m = vdupq_n_f32(float((1u << ((numero & 1) ? bits - 1 : bits)) - 1));
      c = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c), vceqq_f32(c, c)));  // NaN: 0
      if (!(numero & 2)) c = vmulq_f32(c, m);
      c = vminq_f32(vmaxq_f32(c, (numero & 1) ? vnegq_f32(m) : vdupq_n_f32(0.0f)), m);
      const float32x4_t medio = vbslq_f32(vcltzq_f32(c), vdupq_n_f32(-0.5f), vdupq_n_f32(0.5f));
      return vandq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(vaddq_f32(c, medio))), vdupq_n_u32((1u << bits) - 1));
    };
    const auto medio = [](float32x4_t c) {  // FloatAMedio
      const uint32x4_t h = vmovl_u16(vreinterpret_u16_f16(vcvt_f16_f32(c)));
      const uint32x4_t signo = vandq_u32(vshrq_n_u32(vreinterpretq_u32_f32(c), 16), vdupq_n_u32(0x8000));
      return vbslq_u32(vceqq_f32(c, c), h, vorrq_u32(signo, vdupq_n_u32(0x7E00)));
    };
    switch (formato) {
      case 6:
        p[0] = vorrq_u32(vorrq_u32(fijo(v[0], 8), vshlq_n_u32(fijo(v[1], 8), 8)),
                         vorrq_u32(vshlq_n_u32(fijo(v[2], 8), 16), vshlq_n_u32(fijo(v[3], 8), 24)));
        break;
      case 7:
        p[0] = vorrq_u32(vorrq_u32(fijo(v[0], 10), vshlq_n_u32(fijo(v[1], 10), 10)),
                         vorrq_u32(vshlq_n_u32(fijo(v[2], 10), 20), vshlq_n_u32(fijo(v[3], 2), 30)));
        break;
      case 25: case 26:
        p[1] = vorrq_u32(fijo(v[2], 16), vshlq_n_u32(fijo(v[3], 16), 16));
        p[0] = vorrq_u32(fijo(v[0], 16), vshlq_n_u32(fijo(v[1], 16), 16));
        break;
      case 31: case 32:
        p[1] = vorrq_u32(medio(v[2]), vshlq_n_u32(medio(v[3]), 16));
        p[0] = vorrq_u32(medio(v[0]), vshlq_n_u32(medio(v[1]), 16));
        break;
      default:
        for (uint32_t c = 0; c < 4; ++c) p[c] = vreinterpretq_u32_f32(v[c]);
        break;
    }
    for (uint32_t c = 0; c < 4; ++c) {
      const uint8x16_t b = vreinterpretq_u8_u32(p[c]);
      if (orden == 1) p[c] = vreinterpretq_u32_u8(vrev16q_u8(b));
      if (orden == 2 || orden > 3) p[c] = vreinterpretq_u32_u8(vrev32q_u8(b));
      if (orden == 3) p[c] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(p[c])));
    }
    if (orden == 4) std::swap(p[0], p[1]), std::swap(p[2], p[3]);
    if (orden == 5) std::swap(p[0], p[3]), std::swap(p[1], p[2]);
    const uint32x4x4_t junto = {{p[0], p[1], p[2], p[3]}};
    vst4q_u32(&x.valor[k * 4][0], junto);
  }
  REX_CADA(k) vst1q_u32(&x.dwords[k * 4], uint32x4_t(dentro.q[k]) & vdupq_n_u32(dwords));
  return true;
}

struct Maquina {
  using Q = V::Q;
  const ProgramaExport& p;
  EntornoExport& e;
  std::span<const std::pair<uint32_t, uint32_t>> flujos;
  const uint32_t* r;
  // What the compiled runs read, all within reach of a load's own offset (64 KB): v's constants come after its other slots.
  I m;  // the lanes the micro-operations run in
  uint32_t quarters = N / 4;  // the vectors with a vertex: the compiled runs leave the rest alone
  Q constants[kRanuras - kRanuraConstantes + 1];  // the last, for the components nobody reads; what the compiled runs read instead of v's: a quarter of the memory
  alignas(64) V v[kRanuras];  // a vector of lanes is a cache line
  V (&reg)[64][4] = *reinterpret_cast<V (*)[64][4]>(&v[kRanuraRegistros]);
  I& pred = reinterpret_cast<I&>(v[kRanuraPred]);
  V* const eA = &v[kRanuraEA];
  V* const eM = &v[kRanuraEM];
  V* const posicion = &v[kRanuraPosicion];
  I vivos = {};  // the lanes with a vertex
  I a0 = {}, aL = {};
  int32_t a0_uno = 0, aL_uno = 0;  // the value of all of them, if it is the same (nearly always)
  bool a0_igual = true, aL_igual = true;
  U dir = {};  // the last full vertex fetch's address, in dwords
  U pc = {};
  U vueltas[32] = {};
  I escritos[5] = {};
  bool todos = false;  // m is every lane there is (the ones past the last vertex may be written: nobody reads them)
  uint32_t hay_escritos = 0;  // which of `escritos` have something, a bit each

  Maquina(const ProgramaExport& programa, EntornoExport& entorno,
          std::span<const std::pair<uint32_t, uint32_t>> f, void (*const* runs)(Maquina&))
      : p(programa), e(entorno), flujos(f), r(entorno.registros), compilado(runs) {
    v[kRanuraCero] = V{};
    v[kRanuraUno] = Todos(1.0f);
    std::memset(static_cast<void*>(eA), 0, sizeof(V) * (kRanuraPosicion - kRanuraEA));
    for (const auto& c : p.plain) {
      const float32x4_t x = Plano(vreinterpretq_f32_u32(vld1q_u32(r + c.registro)));
      constants[c.place[0]] = Q(vdupq_laneq_f32(x, 0));
      constants[c.place[1]] = Q(vdupq_laneq_f32(x, 1));
      constants[c.place[2]] = Q(vdupq_laneq_f32(x, 2));
      constants[c.place[3]] = Q(vdupq_laneq_f32(x, 3));
    }
    if (!runs) {
      for (const auto& [ranura, registro] : p.sitios[0]) Spread(ranura);
    }
    for (uint32_t forma = 1; forma < 4; ++forma) {
      const uint32x4_t y = vdupq_n_u32(forma & 1 ? 0x7FFFFFFFu : UINT32_MAX), x = vdupq_n_u32(forma & 2 ? 0x80000000u : 0);
      for (const auto& [ranura, registro] : p.sitios[forma]) {
        const uint32x4_t b = vreinterpretq_u32_f32(Plano(vreinterpretq_f32_u32(vld1q_dup_u32(r + registro))));
        const auto c = V::Q(vreinterpretq_f32_u32(veorq_u32(vandq_u32(b, y), x)));
        constants[ranura - kRanuraConstantes] = c;
        if (!runs) Spread(ranura);
      }
    }
    if (runs) {
      for (const uint16_t ranura : p.spread) Spread(ranura);
    }
  }
  void Spread(uint16_t ranura) {
    V& en = v[ranura];
    REX_CADA(k) en.q[k] = constants[ranura - kRanuraConstantes];
  }

  void (*const* compilado)(Maquina&) = nullptr;  // two functions a run: under the mask, and in every lane

  void Alu(uint32_t desde, uint32_t hasta);

  static I Elige4(I m, I a, I b) { return (a & m) | (b & ~m); }

  bool Iguales(const I& a, int32_t& uno) const {
    uno = a[0];  // the first lane is always a vertex
    return !Alguno((a != uno) & vivos);
  }

  [[gnu::noipa]] void Direccion(const V& x, float mas) {  // one copy, as RelativeVector
    REX_CADA(k) {  // NaN: 0
      const float32x4_t f = vminq_f32(vmaxq_f32(x.q[k], vdupq_n_f32(-256.0f)), vdupq_n_f32(255.0f));
      a0.q[k] = I::Q(vbslq_s32(uint32x4_t(m.q[k]), vcvtq_s32_f32(vrndmq_f32(vaddq_f32(f, vdupq_n_f32(mas)))),
                               int32x4_t(a0.q[k])));
    }
    a0_igual = Iguales(a0, a0_uno);
  }

  static float32x4_t Plano(float32x4_t x) {  // SinDenormales
    const uint32x4_t b = vreinterpretq_u32_f32(x);
    return vreinterpretq_f32_u32(vandq_u32(b, vorrq_u32(vtstq_u32(b, vdupq_n_u32(0x7F800000)), vdupq_n_u32(0x80000000))));
  }

  // Quarter k of a fetch's result into its register.
  void Guarda(const Destinos& a, uint32_t k, uint32x4_t mk, float32x4_t* de) {
    de[4] = vdupq_n_f32(0.0f);
    de[5] = vdupq_n_f32(1.0f);
    for (uint32_t c = 0; c < a.cuantos; ++c) {
      const float32x4_t nuevo = Plano(de[a.de[c]]);
      auto& q = v[a.en[c]].q[k];
      q = todos ? nuevo : vbslq_f32(mk, nuevo, q);
    }
  }

  void Vertice(const Instruccion& i, const I& m) {
    const CargaVertice& f = i.carga;
    const uint32_t d0 = r[kRegFetch + i.fetch * 2], d1 = r[kRegFetch + i.fetch * 2 + 1];
    const uint32_t base = (d0 & 0x1FFFFFFC) >> 2, fin = base + ((d1 >> 2) & 0xFFFFFF);
    if (!i.mini) {
      const V& x = v[f.origen];
      REX_CADA(k) {  // NaN: 0
        float32x4_t t = vrndmq_f32(f.redondea ? vaddq_f32(x.q[k], vdupq_n_f32(0.5f)) : float32x4_t(x.q[k]));
        t = vminq_f32(vmaxq_f32(t, vdupq_n_f32(-2.0e9f)), vdupq_n_f32(2.0e9f));
        const uint32x4_t en = vmlaq_n_u32(vdupq_n_u32(base), vreinterpretq_u32_s32(vcvtq_s32_f32(t)), i.zancada);
        dir.q[k] = U::Q(vbslq_u32(uint32x4_t(m.q[k]), en, uint32x4_t(dir.q[k])));
      }
      // The vertices are anywhere in the pool: all asked for before the first is waited for.
      for (uint32_t l = 0; l < quarters * 4; ++l) {
        const uint8_t* const en = e.memoria + size_t(dir[l]) * 4;
        __builtin_prefetch(en);
        if (i.zancada > 4) __builtin_prefetch(en + i.zancada * 4 - 4);
      }
    }
    const uint32_t techo = e.bytes_memoria >> 2, limite = std::min(fin, techo), orden = d1 & 3;
    const bool valida = (d0 & 3) == uint32_t(xe::FetchConstantType::kVertex);
    const bool cabe = valida && base + 4 <= limite;
    alignas(16) static constexpr uint8_t kOrden[4][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12}, {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}};
    const uint8x16_t gira = vld1q_u8(kOrden[orden]);
    for (uint32_t k = 0; k < quarters; ++k) {
      const uint32x4_t mk = uint32x4_t(m.q[k]);
      const uint32x4_t en = vaddq_u32(uint32x4_t(dir.q[k]), vdupq_n_u32(uint32_t(f.desplazamiento)));
      uint32x4_t d[4] = {};
      // Four dwords a lane at once when they lie inside the buffer; a lane outside m reads its first ones.
      if (cabe && !vmaxvq_u32(vandq_u32(mk, vcgtq_u32(vsubq_u32(en, vdupq_n_u32(base)), vdupq_n_u32(limite - 4 - base))))) {
        alignas(16) uint32_t de[4];
        vst1q_u32(de, vbslq_u32(mk, en, vdupq_n_u32(base)));
        const auto lugar = [&](uint32_t l) { return reinterpret_cast<const uint32_t*>(e.memoria + size_t(de[l]) * 4); };
        if (f.palabras <= 1) {
          uint32x4_t x = vld1q_dup_u32(lugar(0));
          x = vld1q_lane_u32(lugar(1), x, 1);
          x = vld1q_lane_u32(lugar(2), x, 2);
          d[0] = vld1q_lane_u32(lugar(3), x, 3);
        } else {
          const uint32x4_t a = vld1q_u32(lugar(0)), b = vld1q_u32(lugar(1)), c = vld1q_u32(lugar(2)), g = vld1q_u32(lugar(3));
          const uint64x2_t ab0 = vreinterpretq_u64_u32(vtrn1q_u32(a, b)), ab1 = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
          const uint64x2_t cg0 = vreinterpretq_u64_u32(vtrn1q_u32(c, g)), cg1 = vreinterpretq_u64_u32(vtrn2q_u32(c, g));
          d[0] = vreinterpretq_u32_u64(vtrn1q_u64(ab0, cg0));
          d[1] = vreinterpretq_u32_u64(vtrn1q_u64(ab1, cg1));
          d[2] = vreinterpretq_u32_u64(vtrn2q_u64(ab0, cg0));
          d[3] = vreinterpretq_u32_u64(vtrn2q_u64(ab1, cg1));
        }
      } else if (valida) {
        for (uint32_t n = 0; n < 4; ++n) {
          if (!((f.dwords >> n) & 1)) continue;
          alignas(16) uint32_t x[4] = {};
          for (uint32_t l = 0; l < 4; ++l) {
            const uint32_t donde = en[l] + n;
            if (mk[l] && donde >= base && donde < fin && donde < techo) std::memcpy(&x[l], e.memoria + size_t(donde) * 4, 4);
          }
          d[n] = vld1q_u32(x);
        }
      }
      if (orden) {
        for (uint32x4_t& x : d) x = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), gira));
      }
      float32x4_t de[6];
      if (f.plana) {
        for (uint32_t c = 0; c < 4; ++c) de[c] = vreinterpretq_f32_u32(d[c]);
      } else {
        Convierte(f, d, de);
      }
      Guarda(i.destinos, k, mk, de);
    }
  }

  // `count` fetches of the same vertices, one after the other: the lanes' vertices are read once, whole, and each fetch
  // takes its dwords from there. False, with nothing done but the address, when a lane's does not lie in the buffer.
  [[gnu::noinline]] bool Vertices(const Instruccion* i, uint32_t count, const I& m) {
    const Instruccion& first = *i;
    const uint32_t d0 = r[kRegFetch + first.fetch * 2], d1 = r[kRegFetch + first.fetch * 2 + 1], orden = d1 & 3;
    const uint32_t base = (d0 & 0x1FFFFFFC) >> 2;
    const uint32_t limite = std::min(base + ((d1 >> 2) & 0xFFFFFF), e.bytes_memoria >> 2);
    const uint32_t desde = first.group_from, dwords = first.group_dwords;
    if ((d0 & 3) != uint32_t(xe::FetchConstantType::kVertex) || orden != 2 || uint64_t(base) + desde + dwords > limite) return false;
    const V& x = v[first.carga.origen];
    const uint32x4_t mayor = vdupq_n_u32(limite - dwords - desde - base);
    uint32x4_t fuera = vdupq_n_u32(0);
    U lugar = {};
    for (uint32_t k = 0; k < quarters; ++k) {  // as Vertice
      float32x4_t t = vrndmq_f32(first.carga.redondea ? vaddq_f32(x.q[k], vdupq_n_f32(0.5f)) : float32x4_t(x.q[k]));
      t = vminq_f32(vmaxq_f32(t, vdupq_n_f32(-2.0e9f)), vdupq_n_f32(2.0e9f));
      const uint32x4_t en = vmulq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(t)), first.zancada), mk = uint32x4_t(m.q[k]);
      fuera = vorrq_u32(fuera, vandq_u32(mk, vcgtq_u32(en, mayor)));
      lugar.q[k] = U::Q(vandq_u32(mk, en));
      dir.q[k] = U::Q(vbslq_u32(mk, vaddq_u32(en, vdupq_n_u32(base)), uint32x4_t(dir.q[k])));
    }
    if (vmaxvq_u32(fuera)) return false;
    const uint8_t* const memoria = e.memoria + (size_t(base) + desde) * 4;
    for (uint32_t l = 0; l < quarters * 4; ++l) {
      const uint8_t* const en = memoria + size_t(lugar[l]) * 4;
      __builtin_prefetch(en);
      __builtin_prefetch(en + dwords * 4 - 4);
    }
    uint32x4_t d[N / 4][kLongestVertex + 4];  // a format may look past the dwords somebody reads
    for (uint32_t k = 0; k < quarters; ++k) {
      const auto lee = [&](uint32_t l, uint32_t n) {
        return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(memoria + (size_t(lugar[k * 4 + l]) + n) * 4)));
      };
      for (uint32_t n = 0; n < dwords; n += 4) {
        const uint32_t en = std::min(n, dwords - 4);  // the last four may be some of the ones before again
        const uint32x4_t a = lee(0, en), b = lee(1, en), c = lee(2, en), g = lee(3, en);
        const uint64x2_t ab0 = vreinterpretq_u64_u32(vtrn1q_u32(a, b)), ab1 = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
        const uint64x2_t cg0 = vreinterpretq_u64_u32(vtrn1q_u32(c, g)), cg1 = vreinterpretq_u64_u32(vtrn2q_u32(c, g));
        d[k][en] = vreinterpretq_u32_u64(vtrn1q_u64(ab0, cg0));
        d[k][en + 1] = vreinterpretq_u32_u64(vtrn1q_u64(ab1, cg1));
        d[k][en + 2] = vreinterpretq_u32_u64(vtrn2q_u64(ab0, cg0));
        d[k][en + 3] = vreinterpretq_u32_u64(vtrn2q_u64(ab1, cg1));
      }
    }
    for (const Instruccion* const fin = i + count; i != fin; ++i) {
      const CargaVertice& f = i->carga;
      const uint32_t en = uint32_t(f.desplazamiento) - desde;
      for (uint32_t k = 0; k < quarters; ++k) {
        float32x4_t de[6];
        if (f.plana) {
          for (uint32_t c = 0; c < 4; ++c) de[c] = vreinterpretq_f32_u32(c < f.palabras ? d[k][en + c] : vdupq_n_u32(0));
        } else {
          Convierte(f, &d[k][en], de);
        }
        Guarda(i->destinos, k, uint32x4_t(m.q[k]), de);
      }
    }
    return true;
  }

  [[gnu::noinline]] static void Convierte(const CargaVertice& f, const uint32x4_t* d, float32x4_t* s) {
    const auto campo = [&](uint32_t c, uint32x4_t w, uint32_t pos, uint32_t ancho) {
      if (f.signo) {
        const int32x4_t i = vshlq_s32(vreinterpretq_s32_u32(vshlq_u32(w, vdupq_n_s32(int32_t(32 - ancho - pos)))),
                                      vdupq_n_s32(-int32_t(32 - ancho)));
        const float32x4_t x = vcvtq_f32_s32(i), maximo = vdupq_n_f32(float((1u << (ancho - 1)) - 1));
        s[c] = !f.norma     ? x
               : f.sin_cero ? vdivq_f32(vmulq_n_f32(vaddq_f32(x, vdupq_n_f32(0.5f)), 2.0f), vdupq_n_f32(float((1u << ancho) - 1)))
                            : vmaxq_f32(vdivq_f32(x, maximo), vdupq_n_f32(-1.0f));
      } else {
        const float32x4_t x = vcvtq_f32_u32(vandq_u32(vshlq_u32(w, vdupq_n_s32(-int32_t(pos))), vdupq_n_u32((1u << ancho) - 1)));
        s[c] = f.norma ? vdivq_f32(x, vdupq_n_f32(float((1u << ancho) - 1))) : x;
      }
    };
    const auto medio = [&](uint32_t c, uint32x4_t w, uint32_t pos) {
      const uint32x4_t h = vshlq_u32(w, vdupq_n_s32(-int32_t(pos)));  // as HalfToFloat: no infinities, and no denormals
      const uint32x4_t a = vaddq_u32(vshlq_n_u32(vandq_u32(h, vdupq_n_u32(0x7FFF)), 13), vdupq_n_u32(112u << 23));
      s[c] = vreinterpretq_f32_u32(vorrq_u32(vshlq_n_u32(vandq_u32(h, vdupq_n_u32(0x8000)), 16),
                                             vandq_u32(a, vtstq_u32(h, vdupq_n_u32(0x7C00)))));
    };
    using F = xe::VertexFormat;
    switch (f.formato) {
      case F::k_8_8_8_8:
        for (uint32_t c = 0; c < 4; ++c) campo(c, d[0], c * 8, 8);
        break;
      case F::k_2_10_10_10:
        for (uint32_t c = 0; c < 4; ++c) campo(c, d[0], c * 10, c == 3 ? 2 : 10);
        break;
      case F::k_10_11_11: campo(0, d[0], 0, 11); campo(1, d[0], 11, 11); campo(2, d[0], 22, 10); s[3] = vdupq_n_f32(0); break;
      case F::k_11_11_10: campo(0, d[0], 0, 10); campo(1, d[0], 10, 11); campo(2, d[0], 21, 11); s[3] = vdupq_n_f32(0); break;
      case F::k_16_16: s[2] = s[3] = vdupq_n_f32(0); campo(0, d[0], 0, 16); campo(1, d[0], 16, 16); break;
      case F::k_16_16_16_16:
        campo(0, d[0], 0, 16); campo(1, d[0], 16, 16); campo(2, d[1], 0, 16); campo(3, d[1], 16, 16);
        break;
      case F::k_16_16_FLOAT: s[2] = s[3] = vdupq_n_f32(0); medio(0, d[0], 0); medio(1, d[0], 16); break;
      case F::k_16_16_16_16_FLOAT: medio(0, d[0], 0); medio(1, d[0], 16); medio(2, d[1], 0); medio(3, d[1], 16); break;
      case F::k_32:
      case F::k_32_32:
      case F::k_32_32_32_32:
        for (uint32_t c = 0; c < 4; ++c) {
          s[c] = f.signo ? vcvtq_f32_s32(vreinterpretq_s32_u32(d[c])) : vcvtq_f32_u32(d[c]);
          if (f.norma) {
            s[c] = !f.signo     ? vdivq_f32(s[c], vdupq_n_f32(4294967295.0f))
                   : f.sin_cero ? vdivq_f32(vaddq_f32(s[c], vdupq_n_f32(0.5f)), vdupq_n_f32(2147483647.5f))
                                : vdivq_f32(s[c], vdupq_n_f32(2147483647.0f));
          }
        }
        break;
      default:  // 32-bit floats
        for (uint32_t c = 0; c < 4; ++c) s[c] = vreinterpretq_f32_u32(d[c]);
        break;
    }
    if (f.escala != 1.0f) {
      for (uint32_t c = 0; c < 4; ++c) s[c] = vmulq_n_f32(s[c], f.escala);
    }
  }

  void Textura(const Instruccion& i, I m) {
    const uc::TextureFetchInstruction f = reinterpret_cast<const uc::FetchInstruction*>(i.palabras)->GetTextureFetch();
    const uint32_t sw = f.GetSrcSwizzle();
    V v[4] = {};
    for (uint32_t l = 0; l < N; ++l) {
      if (!m[l]) continue;
      float c[4] = {};
      e.textura(i.fetch, reg[f.GetSrcReg()][sw & 3][l], reg[f.GetSrcReg()][(sw >> 2) & 3][l], c);
      for (uint32_t n = 0; n < 4; ++n) v[n][l] = c[n];
    }
    REX_CADA(k) {
      float32x4_t de[6] = {v[0].q[k], v[1].q[k], v[2].q[k], v[3].q[k]};
      Guarda(i.destinos, k, uint32x4_t(m.q[k]), de);
    }
  }

  // What was written to eM0-eM4 since the last alloc, for the lanes in m.
  [[gnu::noinline]] void Descarga(I m) {
    if (!hay_escritos) return;
    // Packed register by register, written vertex by vertex.
    ExportCarriles x[5];
    uint32_t cuales = 0;
    for (uint32_t quedan = hay_escritos; quedan; quedan &= quedan - 1) {
      const uint32_t n = uint32_t(std::countr_zero(quedan));
      x[n].si = escritos[n] & m;
      if (!Alguno(x[n].si)) continue;
      escritos[n] &= ~m;
      if (!Alguno(escritos[n])) hay_escritos &= ~(1u << n);
      cuales |= 1u << n;
      if (EmpaquetarCarriles(eA, eM + n * 4, n, quarters, x[n])) continue;
      for (uint32_t l = 0; l < N; ++l) {
        x[n].dwords[l] = 0;
        if (!x[n].si[l]) continue;
        uint32_t d[8];
        for (uint32_t c = 0; c < 4; ++c) {
          d[c] = std::bit_cast<uint32_t>(float(eA[c][l]));
          d[4 + c] = std::bit_cast<uint32_t>(float(eM[n * 4 + c][l]));
        }
        d[1] += n;
        const ElementoExport uno = EmpaquetarExport(d);
        x[n].dwords[l] = uno.dwords;
        x[n].direccion[l] = uno.direccion;
        std::memcpy(x[n].valor[l], uno.valor, sizeof(uno.valor));
      }
    }
    if (!cuales || (!e.contar && EscribeJuntos(x, cuales))) return;
    uint32_t desde = e.escrito_desde, hasta = e.escrito_hasta, escritos_dw = 0;
    std::pair<uint32_t, uint32_t> flujo = ultimo;  // the stream the last export fell in
    for (uint32_t l = 0; l < N; ++l) {
      for (uint32_t quedan = cuales; quedan; quedan &= quedan - 1) {
        const ExportCarriles& y = x[std::countr_zero(quedan)];
        const uint32_t dwords = y.dwords[l], bytes = dwords * 4, en = y.direccion[l];
        if (!dwords) continue;
        const auto cabe = [&](const std::pair<uint32_t, uint32_t>& f) {
          return en >= f.first && uint64_t(en) + bytes <= uint64_t(f.first) + f.second;
        };
        if (__builtin_expect(!cabe(flujo), 0)) {
          const auto otro = std::find_if(flujos.begin(), flujos.end(), cabe);
          if (otro == flujos.end()) {
            e.fuera += dwords;
            continue;
          }
          flujo = *otro;
        }
        if (uint64_t(en) + bytes > e.bytes_memoria) {
          e.fuera += dwords;
          continue;
        }
        if (__builtin_expect(e.contar, 0) && !std::memcmp(e.memoria + en, y.valor[l], bytes)) e.iguales += dwords;
        if (dwords == 4) {
          std::memcpy(e.memoria + en, y.valor[l], 16);
        } else if (dwords == 2) {
          std::memcpy(e.memoria + en, y.valor[l], 8);
        } else {
          std::memcpy(e.memoria + en, y.valor[l], 4);
        }
        escritos_dw += dwords;
        desde = std::min(desde, en);
        hasta = std::max(hasta, en + bytes);
      }
    }
    ultimo = flujo;
    e.dwords += escritos_dw;
    e.escrito_desde = desde;
    e.escrito_hasta = hasta;
  }
  std::pair<uint32_t, uint32_t> ultimo{};

  // The same when each register's elements all lie inside one stream, checked at once. False, with nothing done, if not.
  bool EscribeJuntos(const ExportCarriles* x, uint32_t cuales) {
    uint32_t desde = e.escrito_desde, hasta = e.escrito_hasta, total = 0;
    std::pair<uint32_t, uint32_t> flujo = ultimo;
    for (uint32_t quedan = cuales; quedan; quedan &= quedan - 1) {
      const ExportCarriles& y = x[std::countr_zero(quedan)];
      uint32x4_t menor = vdupq_n_u32(UINT32_MAX), mayor = vdupq_n_u32(0), suma = vdupq_n_u32(0);
      REX_CADA(k) {
        const uint32x4_t dw = vld1q_u32(&y.dwords[k * 4]), hay = vtstq_u32(dw, dw), en = uint32x4_t(y.direccion.q[k]);
        menor = vminq_u32(menor, vornq_u32(en, hay));
        mayor = vmaxq_u32(mayor, vandq_u32(vaddq_u32(en, vshlq_n_u32(dw, 2)), hay));
        suma = vaddq_u32(suma, dw);
      }
      const uint32_t n = vaddvq_u32(suma);
      if (!n) continue;
      const uint32_t a = vminvq_u32(menor), b = vmaxvq_u32(mayor);
      const auto cabe = [&](const std::pair<uint32_t, uint32_t>& f) {
        return a >= f.first && uint64_t(b) <= uint64_t(f.first) + f.second;
      };
      if (!cabe(flujo)) {
        const auto otro = std::find_if(flujos.begin(), flujos.end(), cabe);
        if (otro == flujos.end()) return false;
        flujo = *otro;
      }
      if (b < a || b > e.bytes_memoria) return false;
      desde = std::min(desde, a);
      hasta = std::max(hasta, b);
      total += n;
    }
    const auto pon = [memoria = e.memoria](const ExportCarriles& y, uint32_t l) {
      uint8_t* const en = memoria + y.direccion[l];
      switch (y.dwords[l]) {
        case 1: std::memcpy(en, y.valor[l], 4); break;
        case 2: std::memcpy(en, y.valor[l], 8); break;
        case 4: std::memcpy(en, y.valor[l], 16); break;
        default: break;
      }
    };
    if (std::has_single_bit(cuales)) {
      const ExportCarriles& y = x[std::countr_zero(cuales)];
      for (uint32_t l = 0; l < quarters * 4; ++l) pon(y, l);
    } else {
      for (uint32_t l = 0; l < quarters * 4; ++l) {
        for (uint32_t quedan = cuales; quedan; quedan &= quedan - 1) pon(x[std::countr_zero(quedan)], l);
      }
    }
    ultimo = flujo;
    e.dwords += total;
    e.escrito_desde = desde;
    e.escrito_hasta = hasta;
    return true;
  }

  // An exec's instructions for the lanes in `si`; `todas`: they are all the lanes there are.
  [[gnu::noinline]] void Tramos(const Flujo& f, const I& si, bool todas) {
    m = si;
    todos = todas;
    for (uint32_t n = f.desde; n < f.hasta; ++n) {
      const Tramo& t = p.tramos[n];
      if (t.predicado) {
        m = t.predicado == 1 ? si & pred : si & ~pred;
        if (!Alguno(m)) continue;
        todos = todas && !Alguno(vivos & ~m);
      } else if (n != f.desde && p.tramos[n - 1].predicado) {
        m = si;
        todos = todas;
      }
      if (t.clase == Instruccion::kAlu) {
        if (compilado) {
          const uint32_t which = n * 2 + (todos ? 1 : 0);
          p.footprint.used[which >> 6] |= UINT64_C(1) << (which & 63);
          compilado[which](*this);
        } else {
          Alu(t.desde, t.hasta);
        }
      } else if (t.clase == Instruccion::kVertice) {
        const Instruccion* const i = &p.codigo[t.desde];
        if (i->group > 1 && Vertices(i, i->group, m)) {
          n += i->group - 1;
        } else {
          Vertice(*i, m);
        }
      } else if (t.clase == Instruccion::kFlush) {
        Descarga(m);
      } else {
        Textura(p.codigo[t.desde], m);
      }
    }
  }

  void Corre(uint32_t primero, uint32_t cuantos) {
    const uint32_t fin = uint32_t(p.flujo.size());
    if (quarters == N / 4) {
      std::memset(static_cast<void*>(reg), 0, sizeof(V) * 4 * p.registros);
    } else {
      for (uint32_t n = 0; n < 4 * p.registros; ++n) {
        for (uint32_t k = 0; k < quarters; ++k) v[kRanuraRegistros + n].q[k] = Q{};
      }
    }
    std::memset(static_cast<void*>(posicion), 0, sizeof(V) * 4);
    I vivas;  // the lanes that have not ended
    for (uint32_t l = 0; l < N; ++l) {
      reg[0][0][l] = float(int32_t(primero + l));
      vivas[l] = l < cuantos ? -1 : 0;
    }
    vivos = vivas;
    bool todas_vivas = true;  // vivas is vivos
    // While the lanes go together their place is `comun`; `pc` holds each one's only after they part, until they meet.
    bool juntas = true;
    uint32_t comun = 0;
    const auto booleano = [&](uint32_t n) { return ((r[kRegBooleanos + (n >> 5)] >> (n & 31)) & 1) != 0; };
    for (uint32_t pasos = 0; pasos < 65536; ++pasos) {
      if (juntas) {  // nearly always, and most of what there is needs no mask of its own
        if (comun >= fin) break;
        const Flujo& f = p.flujo[comun];
        const auto op = uc::ControlFlowOpcode(f.op);
        if (f.condicion != 2) {
          const bool si = f.condicion == 0 || booleano(f.booleano) == f.valor;
          if (op == uc::ControlFlowOpcode::kExec) {
            ++comun;
            if (si) {
              Tramos(f, vivas, todas_vivas);
              if (f.fin) {
                vivas = I{};
                comun = fin;
              }
            }
            continue;
          }
          if (op == uc::ControlFlowOpcode::kCondJmp) {
            comun = si ? f.destino : comun + 1;
            continue;
          }
        }
        if (op == uc::ControlFlowOpcode::kAlloc || op == uc::ControlFlowOpcode::kNop ||
            op == uc::ControlFlowOpcode::kMarkVSFetchDone) {
          if (op == uc::ControlFlowOpcode::kAlloc) Descarga(vivas);
          ++comun;
          continue;
        }
      }
      uint32_t aqui = comun;
      I m = vivas;
      if (!juntas) {
        const auto menor = [](const U& u) {
          uint32x4_t x = u.q[0];
          REX_CADA_DESDE(k, 1) x = vminq_u32(x, u.q[k]);
          return vminvq_u32(x);
        };
        aqui = menor(pc);
        if (aqui < fin) {
          m = I(pc == aqui);
          juntas = !Alguno(vivas & ~m);
        }
      }
      if (aqui >= fin) break;
      const Flujo& f = p.flujo[aqui];
      I si = m;  // the lanes whose condition holds
      if (f.condicion == 1) {
        if (booleano(f.booleano) != f.valor) si = I{};
      } else if (f.condicion == 2) {
        si = m & (f.valor ? pred : ~pred);
      }
      comun = aqui + 1;
      if (!juntas) pc = pc + (U(m) & 1u);
      const auto va = [&](const I& quienes, uint32_t a) {  // of m
        if (juntas) {
          if (!Alguno(quienes)) return;
          if (!Alguno(m & ~quienes)) {
            comun = a;
            return;
          }
          juntas = false;
          pc = (U(m) & comun) | (~U(m) & fin);
        }
        pc = (pc & ~U(quienes)) | (U(quienes) & a);
      };
      switch (uc::ControlFlowOpcode(f.op)) {
        case uc::ControlFlowOpcode::kExec:
          if (Alguno(si)) {
            Tramos(f, si, !Alguno(vivos & ~si));
          }
          if (f.fin) {
            vivas &= ~si;
            todas_vivas = !Alguno(vivos & ~vivas);
            if (!juntas) {
              pc = (pc & ~U(si)) | (U(si) & fin);
            } else if (!Alguno(vivas)) {
              comun = fin;
            }
          }
          break;
        case uc::ControlFlowOpcode::kAlloc:
          Descarga(m);
          break;
        case uc::ControlFlowOpcode::kCondJmp:
          va(si, f.destino);
          break;
        case uc::ControlFlowOpcode::kLoopStart:
          aL = Elige4(m, I{} + int32_t((r[kRegBooleanos + 8 + f.bucle] >> 8) & 0xFF), aL);
          aL_igual = Iguales(aL, aL_uno);
          vueltas[f.bucle] = vueltas[f.bucle] & ~U(m);
          if ((r[kRegBooleanos + 8 + f.bucle] & 0xFF) == 0) va(m, f.destino);
          break;
        case uc::ControlFlowOpcode::kLoopEnd: {
          vueltas[f.bucle] = vueltas[f.bucle] + (U(m) & 1u);
          I otra = m & I(vueltas[f.bucle] < (r[kRegBooleanos + 8 + f.bucle] & 0xFF));
          if (f.condicion == 2) otra &= ~si;  // a predicated break
          va(otra, f.destino);
          aL = Elige4(m, (aL + (int32_t(r[kRegBooleanos + 8 + f.bucle] << 8) >> 24)) & otra, aL);
          aL_igual = Iguales(aL, aL_uno);
          break;
        }
        default:
          break;
      }
    }
    Descarga(vivos);
    // Halo 3 puts these points at the origin with w = 0, or on the clip volume's corner.
    const auto ab = [](V v) { return V(I(v) & 0x7FFFFFFF); };
    e.pinta |= Alguno(vivos & (ab(posicion[0]) < ab(posicion[3])) & (ab(posicion[1]) < ab(posicion[3])));
  }
};

// The micro-operations. Each reads all its operands before it writes, and writes where m, or everywhere (kTodos).
using Q = V::Q;
using QI = I::Q;
inline Q QUno(QI c) { return Q(c & QI(vdupq_n_f32(1.0f))); }
inline Q QElige(QI c, Q a, Q b) { return vbslq_f32(uint32x4_t(c), a, b); }
inline Q QMul(Q a, Q b) {  // 0 by anything is 0
  const uint32x4_t p = vreinterpretq_u32_f32(a * b);
  return vreinterpretq_f32_u32(vbicq_u32(vbicq_u32(p, vceqzq_f32(a)), vceqzq_f32(b)));
}
inline Q QTodos(float f) { return vdupq_n_f32(f); }
inline Q QLimita(Q v, float en_infinito) {
  v = QElige(v == INFINITY, QTodos(en_infinito), v);
  return QElige(v == -INFINITY, QTodos(-en_infinito), v);
}
inline Q QAbs(Q v) { return vabsq_f32(v); }
inline Q QMayor(Q a, Q b) { return QElige(a >= b, a, b); }

typedef void (*Hace)(Maquina&, const Micro*, const Micro*, const void*);

template <bool kTodos, class M>
inline void Escribe(M& q, V& d, const V& s) {
  REX_CADA(k) d.q[k] = kTodos ? s.q[k] : QElige(q.m.q[k], s.q[k], d.q[k]);
}
// f(a, b, c, e) of each quarter
template <bool kTodos, uint32_t kFuentes, class M, class F>
inline void Cuartos(M& q, const Micro& o, F f) {
  // Quarter by quarter: one only reads and writes its own, whatever slots the operands and the result share.
  const V &a = q.v[o.s[0]], &b = q.v[o.s[1]], &c = q.v[o.s[2]], &e = q.v[o.s[3]];
  V& d = q.v[o.d];
  REX_CADA(k) {
    const Q s = f(a.q[k], kFuentes > 1 ? b.q[k] : Q{}, kFuentes > 2 ? c.q[k] : Q{}, kFuentes > 3 ? e.q[k] : Q{});
    d.q[k] = kTodos ? s : QElige(q.m.q[k], s, d.q[k]);
  }
}
// f(operands, condition&) -> result; the condition goes to the predicate
template <bool kTodos, uint32_t kFuentes, class M, class F>
inline void ConPredicado(M& q, const Micro& o, F f) {
  V s, c;
  REX_CADA(k) {
    QI si;
    s.q[k] = f(q.v[o.s[0]].q[k], kFuentes > 1 ? q.v[o.s[1]].q[k] : Q{}, kFuentes > 2 ? q.v[o.s[2]].q[k] : Q{},
               kFuentes > 3 ? q.v[o.s[3]].q[k] : Q{}, si);
    c.q[k] = Q(si);
  }
  Escribe<kTodos>(q, q.v[kRanuraPred], c);
  Escribe<kTodos>(q, q.v[o.d], s);
}

// A constant by a relative address. Never inlined: compiled programs have hundreds of them, which were most of their code,
// and a program that does not fit the instruction cache is read again from memory for every group.
template <bool kTodos, Op kOp>
[[gnu::noinline]] void RelativeConstant(Maquina& q, const Micro& o) {
  const uint32_t* const c = q.r + kRegConstantesVs + (o.s[0] & 3);
  if (kOp == Op::kConstanteA0 ? q.a0_igual : q.aL_igual) {
    const uint32_t n = uint32_t(int32_t(o.s[0] >> 2) + (kOp == Op::kConstanteA0 ? q.a0_uno : q.aL_uno));
    const Q s = Maquina::Plano(vreinterpretq_f32_u32(n < 256 ? vld1q_dup_u32(c + n * 4) : vdupq_n_u32(0)));
    Cuartos<kTodos, 1>(q, o, [&](Q, Q, Q, Q) { return s; });
  } else {
    const I& a_ = kOp == Op::kConstanteA0 ? q.a0 : q.aL;
    V s;
    REX_CADA(k) {
      const uint32x4_t n = vaddq_u32(uint32x4_t(a_.q[k]), vdupq_n_u32(o.s[0] >> 2));
      const uint32x4_t si = vcltq_u32(n, vdupq_n_u32(256));
      alignas(16) uint32_t en[4];
      vst1q_u32(en, vshlq_n_u32(vandq_u32(n, si), 2));
      uint32x4_t x = vld1q_dup_u32(c + en[0]);
      x = vld1q_lane_u32(c + en[1], x, 1);
      x = vld1q_lane_u32(c + en[2], x, 2);
      x = vld1q_lane_u32(c + en[3], x, 3);
      s.q[k] = Maquina::Plano(vreinterpretq_f32_u32(vandq_u32(x, si)));
    }
    Escribe<kTodos>(q, q.v[o.d], s);
  }
}

// The four components of a constant by a relative address, into four slots in a row: what the compiled runs call.
template <bool kLoop>
[[gnu::noipa]] void RelativeVector(Maquina& q, uint32_t slot, uint32_t which) {
  const uint32_t* const c = q.r + kRegConstantesVs;
  V* const d = &q.v[slot];
  const auto read = [c](uint32_t n) { return Maquina::Plano(vreinterpretq_f32_u32(n < 256 ? vld1q_u32(c + n * 4) : vdupq_n_u32(0))); };
  if (kLoop ? q.aL_igual : q.a0_igual) {
    const float32x4_t x = read(which + uint32_t(kLoop ? q.aL_uno : q.a0_uno));
    const Q s[4] = {vdupq_laneq_f32(x, 0), vdupq_laneq_f32(x, 1), vdupq_laneq_f32(x, 2), vdupq_laneq_f32(x, 3)};
    _Pragma("GCC unroll 1") for (uint32_t k = 0; k < q.quarters; ++k) {
      d[0].q[k] = s[0];
      d[1].q[k] = s[1];
      d[2].q[k] = s[2];
      d[3].q[k] = s[3];
      asm volatile("");
    }
    return;
  }
  const I& a = kLoop ? q.aL : q.a0;
  _Pragma("GCC unroll 1") for (uint32_t k = 0; k < q.quarters; ++k) {
    const auto lane = [&](uint32_t l) { return vreinterpretq_f64_f32(read(which + uint32_t(a.q[k][l]))); };
    const float64x2_t x0 = lane(0), x1 = lane(1), x2 = lane(2), x3 = lane(3);
    const float32x4_t a02 = vreinterpretq_f32_f64(vtrn1q_f64(x0, x2)), a13 = vreinterpretq_f32_f64(vtrn1q_f64(x1, x3));
    const float32x4_t b02 = vreinterpretq_f32_f64(vtrn2q_f64(x0, x2)), b13 = vreinterpretq_f32_f64(vtrn2q_f64(x1, x3));
    d[0].q[k] = vtrn1q_f32(a02, a13);
    d[1].q[k] = vtrn2q_f32(a02, a13);
    d[2].q[k] = vtrn1q_f32(b02, b13);
    d[3].q[k] = vtrn2q_f32(b02, b13);
  }
}

// The lanes under the mask have something in eM<which>. The last thing of a compiled run, so a jump and not a call.
[[gnu::noipa]] void Mark(Maquina& q, uint32_t which) {
  q.escritos[which] |= q.m;
  q.hay_escritos |= 1u << which;
}

// The long functions for one vector, in one place: a compiled program has some fifty of them, which inlined were half of
// its code. With the vector calling convention the values around the call stay in registers.
enum class Long { kExp2, kLog2, kSin, kCos };
template <Long kWhich>
[[gnu::noinline, gnu::cold, gnu::aarch64_vector_pcs]] Q LongByLane(Q s, Q a, uint32x4_t rare) {
  for (uint32_t i = 0; i < 4; ++i) {
    if (!rare[i]) continue;
    s[i] = kWhich == Long::kExp2   ? std::exp2(float(a[i]))
           : kWhich == Long::kLog2 ? std::log2(float(a[i]))
           : kWhich == Long::kSin  ? std::sin(float(a[i]))
                                   : std::cos(float(a[i]));
  }
  return s;
}
template <Long kWhich>
[[gnu::noinline, gnu::aarch64_vector_pcs]] Q LongOf(Q a, QI active) {
  uint32x4_t rare;
  const Q s = kWhich == Long::kExp2   ? Exp2Q(a, rare)
              : kWhich == Long::kLog2 ? Log2Q(a, rare)
              : kWhich == Long::kSin  ? SenoQ<false>(a, rare)
                                      : SenoQ<true>(a, rare);
  rare = vandq_u32(rare, uint32x4_t(active));
  return __builtin_expect(vmaxvq_u32(rare) != 0, 0) ? LongByLane<kWhich>(s, a, rare) : s;
}

template <bool kTodos, Op kOp, class M>
[[gnu::always_inline]] inline void HazUna(M& q, const Micro& o) {
  const auto uno = [&](auto f) { Cuartos<kTodos, 1>(q, o, [&](Q a, Q, Q, Q) { return Q(f(a)); }); };
  const auto dos = [&](auto f) { Cuartos<kTodos, 2>(q, o, [&](Q a, Q b, Q, Q) { return Q(f(a, b)); }); };
  const auto tres = [&](auto f) { Cuartos<kTodos, 3>(q, o, [&](Q a, Q b, Q c, Q) { return Q(f(a, b, c)); }); };
  const auto empuja = [&](auto prueba) {
    ConPredicado<kTodos, 4>(q, o, [&](Q aw, Q bw, Q ax, Q bx, QI& si) {
      si = (aw == 0.0f) & prueba(bw);
      return QElige((ax == 0.0f) & prueba(bx), Q{}, ax + 1.0f);
    });
  };
  const auto predicado = [&](auto prueba) {
    ConPredicado<kTodos, 1>(q, o, [&](Q a, Q, Q, Q, QI& si) {
      si = prueba(a);
      return QUno(~si);
    });
  };
  const V& a = q.v[o.s[0]];
  if constexpr (kOp == Op::kMueve) uno([](Q a) { return a; });
  if constexpr (kOp == Op::kModifica) {
    const QI y = QI(vdupq_n_s32(o.extra & 1 ? 0x7FFFFFFF : -1)), x = QI(vdupq_n_s32(o.extra & 2 ? INT32_MIN : 0));
    uno([&](Q a) { return (QI(a) & y) ^ x; });
  }
  if constexpr (kOp == Op::kConstanteA0 || kOp == Op::kConstanteAL) RelativeConstant<kTodos, kOp>(q, o);
  constexpr bool kOneVector = !std::is_same_v<M, Maquina>;  // a compiled run's
  if constexpr (kOp == Op::kSatura) {
    uno([](Q a) {
      a = QElige(a > 0.0f, a, Q{});  // NaN: 0
      return QElige(a < 1.0f, a, QTodos(1.0f));
    });
  }
  if constexpr (kOp == Op::kSuma) dos([](Q a, Q b) { return a + b; });
  if constexpr (kOp == Op::kResta) dos([](Q a, Q b) { return a - b; });
  if constexpr (kOp == Op::kMul) dos([](Q a, Q b) { return QMul(a, b); });
  if constexpr (kOp == Op::kMad) tres([](Q a, Q b, Q c) { return QMul(a, b) + c; });
  if constexpr (kOp == Op::kMax) dos([](Q a, Q b) { return QMayor(a, b); });
  if constexpr (kOp == Op::kMin) dos([](Q a, Q b) { return QElige(a < b, a, b); });
  if constexpr (kOp == Op::kIgual) dos([](Q a, Q b) { return QUno(a == b); });
  if constexpr (kOp == Op::kMayor) dos([](Q a, Q b) { return QUno(a > b); });
  if constexpr (kOp == Op::kMayorIgual) dos([](Q a, Q b) { return QUno(a >= b); });
  if constexpr (kOp == Op::kDistinto) dos([](Q a, Q b) { return QUno(a != b); });
  if constexpr (kOp == Op::kFrc) uno([](Q a) { return a - vrndmq_f32(a); });
  if constexpr (kOp == Op::kTrunc) uno([](Q a) { return vrndq_f32(a); });
  if constexpr (kOp == Op::kFloor) uno([](Q a) { return vrndmq_f32(a); });
  if constexpr (kOp == Op::kCndEq) tres([](Q a, Q b, Q c) { return QElige(a == 0.0f, b, c); });
  if constexpr (kOp == Op::kCndGe) tres([](Q a, Q b, Q c) { return QElige(a >= 0.0f, b, c); });
  if constexpr (kOp == Op::kCndGt) tres([](Q a, Q b, Q c) { return QElige(a > 0.0f, b, c); });
  if constexpr (kOp == Op::kMax4) {
    Cuartos<kTodos, 4>(q, o, [](Q a, Q b, Q c, Q d) {
      return QElige((a >= b) & (a >= c) & (a >= d), a, QElige((b >= c) & (b >= d), b, QMayor(c, d)));
    });
  }
  if constexpr (kOp >= Op::kCubo0 && kOp <= Op::kCubo3) {
    tres([](Q cx, Q cy, Q cz) {
      const QI ez = (QAbs(cz) >= QAbs(cx)) & (QAbs(cz) >= QAbs(cy)), ey = ~ez & (QAbs(cy) >= QAbs(cx));
      if (kOp == Op::kCubo0) return QElige(ey, QElige(cy < 0.0f, -cz, cz), -cy);
      if (kOp == Op::kCubo1) {
        return QElige(ez, QElige(cz < 0.0f, -cx, cx), QElige(ey, cx, QElige(cx < 0.0f, cz, -cz)));
      }
      if (kOp == Op::kCubo2) return QElige(ez, cz, QElige(ey, cy, cx)) * 2.0f;
      return QElige(ez, 4.0f + QUno(cz < 0.0f), QElige(ey, 2.0f + QUno(cy < 0.0f), QUno(cx < 0.0f)));
    });
  }
  if constexpr (kOp == Op::kEmpujaEq) empuja([](Q v) { return v == 0.0f; });
  if constexpr (kOp == Op::kEmpujaNe) empuja([](Q v) { return v != 0.0f; });
  if constexpr (kOp == Op::kEmpujaGt) empuja([](Q v) { return v > 0.0f; });
  if constexpr (kOp == Op::kEmpujaGe) empuja([](Q v) { return v >= 0.0f; });
  if constexpr (kOp == Op::kDireccionRedondeo) q.Direccion(a, 0.5f);
  if constexpr (kOp == Op::kDireccionSuelo) q.Direccion(a, 0.0f);
  if constexpr (kOp == Op::kMulsPrev2) {
    tres([](Q a, Q b, Q ps) {
      const auto finito = [](Q v) { return (QI(v) & 0x7F800000) != 0x7F800000; };
      return QElige((ps != -FLT_MAX) & finito(ps) & finito(b) & (b > 0.0f), QMul(a, ps), QTodos(-FLT_MAX));
    });
  }
  if constexpr (kOneVector) {
    const auto lejos = [&]<Long kWhich>() { uno([&](Q x) { return LongOf<kWhich>(x, q.m.q[0]); }); };
    if constexpr (kOp == Op::kExp) lejos.template operator()<Long::kExp2>();
    if constexpr (kOp == Op::kLog) lejos.template operator()<Long::kLog2>();
    if constexpr (kOp == Op::kSin) lejos.template operator()<Long::kSin>();
    if constexpr (kOp == Op::kCos) lejos.template operator()<Long::kCos>();
    if constexpr (kOp == Op::kLogc) {
      uno([&](Q x) {
        const Q n = LongOf<Long::kLog2>(x, q.m.q[0]);
        return QElige(n == -INFINITY, QTodos(-FLT_MAX), n);
      });
    }
  } else {
    if constexpr (kOp == Op::kExp) Escribe<kTodos>(q, q.v[o.d], Exp2(q.m, a));
    if constexpr (kOp == Op::kLog) Escribe<kTodos>(q, q.v[o.d], Log2(q.m, a));
    if constexpr (kOp == Op::kLogc) {
      const V n = Log2(q.m, a);
      Escribe<kTodos>(q, q.v[o.d], Elige(n == -INFINITY, Todos(-FLT_MAX), n));
    }
    if constexpr (kOp == Op::kSin) {
      Escribe<kTodos>(q, q.v[o.d], CadaQ(q.m, a, SenoQ<false>, [](float f) { return std::sin(f); }));
    }
    if constexpr (kOp == Op::kCos) {
      Escribe<kTodos>(q, q.v[o.d], CadaQ(q.m, a, SenoQ<true>, [](float f) { return std::cos(f); }));
    }
  }
  if constexpr (kOp == Op::kRcpc) uno([](Q a) { return QLimita(1.0f / a, FLT_MAX); });
  if constexpr (kOp == Op::kRcpf) uno([](Q a) { return QLimita(1.0f / a, 0.0f); });
  if constexpr (kOp == Op::kRcp) uno([](Q a) { return 1.0f / a; });
  if constexpr (kOp == Op::kRsqc) uno([](Q a) { return QLimita(1.0f / vsqrtq_f32(a), FLT_MAX); });
  if constexpr (kOp == Op::kRsqf) uno([](Q a) { return QLimita(1.0f / vsqrtq_f32(a), 0.0f); });
  if constexpr (kOp == Op::kRsq) uno([](Q a) { return 1.0f / vsqrtq_f32(a); });
  if constexpr (kOp == Op::kSqrt) uno([](Q a) { return vsqrtq_f32(a); });
  if constexpr (kOp == Op::kPredEq) predicado([](Q a) { return a == 0.0f; });
  if constexpr (kOp == Op::kPredNe) predicado([](Q a) { return a != 0.0f; });
  if constexpr (kOp == Op::kPredGt) predicado([](Q a) { return a > 0.0f; });
  if constexpr (kOp == Op::kPredGe) predicado([](Q a) { return a >= 0.0f; });
  if constexpr (kOp == Op::kPredInv) {
    ConPredicado<kTodos, 1>(q, o, [](Q a, Q, Q, Q, QI& si) {
      si = a == 1.0f;
      return QElige(si, Q{}, QElige(a == 0.0f, QTodos(1.0f), a));
    });
  }
  if constexpr (kOp == Op::kPredPop) {
    ConPredicado<kTodos, 1>(q, o, [](Q a, Q, Q, Q, QI& si) {
      const Q menos = a - 1.0f;
      si = menos <= 0.0f;
      return QElige(si, Q{}, menos);
    });
  }
  if constexpr (kOp == Op::kPredClr) {
    ConPredicado<kTodos, 1>(q, o, [](Q, Q, Q, Q, QI& si) {
      si = QI{};
      return QTodos(FLT_MAX);
    });
  }
  if constexpr (kOp == Op::kPredRstr) {
    ConPredicado<kTodos, 1>(q, o, [](Q a, Q, Q, Q, QI& si) {
      si = a == 0.0f;
      return QElige(si, Q{}, a);
    });
  }
  if constexpr (kOp == Op::kEscrito) {
    q.escritos[o.extra] |= q.m;
    q.hay_escritos |= 1u << o.extra;
  }
}

template <bool kTodos, Op kOp>
void HazVarias(Maquina& q, const Micro* o, const Micro* fin, const void* tabla) {
  const Micro* const hasta = o + o->cuantas;
  do {
    HazUna<kTodos, kOp>(q, *o);
  } while (++o != hasta);
  // Straight to the next one: a jump of its own at the end of each operation is one the CPU can predict.
  if (hasta != fin) return static_cast<const Hace*>(tabla)[size_t(hasta->op)](q, hasta, fin, tabla);
}

template <bool kTodos, size_t... kN>
constexpr std::array<Hace, sizeof...(kN)> TablaDe(std::index_sequence<kN...>) {
  return {&HazVarias<kTodos, Op(kN)>...};
}
constexpr auto kEnTodos = TablaDe<true>(std::make_index_sequence<size_t(Op::kCuantas)>());
constexpr auto kConMascara = TablaDe<false>(std::make_index_sequence<size_t(Op::kCuantas)>());

void Maquina::Alu(uint32_t desde, uint32_t hasta) {
  const Hace* tabla = todos ? kEnTodos.data() : kConMascara.data();
  const Micro* const o = p.micro.data() + desde;
  tabla[size_t(o->op)](*this, o, p.micro.data() + hasta, tabla);
}

#if defined(REX_X360_EXPORT_COMPILADOS) && defined(REX_EXPORT_COMPILED_WIDTH)
#include REX_X360_EXPORT_COMPILADOS

// Where the compiled functions begin, sorted: one ends where the next begins.
const std::vector<const uint8_t*>& CompiledStarts() {
  static const std::vector<const uint8_t*> starts = [] {
    std::vector<const uint8_t*> x;
    for (size_t n = 0; n < std::size(kCompilados); ++n) {
      for (uint32_t k = 0; k < kCompiledSizes[n]; ++k) {
        if (kCompilados[n][k]) x.push_back(reinterpret_cast<const uint8_t*>(kCompilados[n][k]));
      }
    }
    std::sort(x.begin(), x.end());
    return x;
  }();
  return starts;
}

void Ejecuta(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
             std::span<const std::pair<uint32_t, uint32_t>> flujos);

// What the next draws of the program will read, from what the last ones ran.
void UpdateFootprint(const ProgramaExport& p) {
  constexpr size_t kLine = 64;
  constexpr size_t kLongest = 2048;  // past the last function of a group comes something else
  auto& f = p.footprint;
  std::vector<uintptr_t> lines;
  const auto add = [&](const void* from, size_t bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(from);
    for (uintptr_t x = a & ~(kLine - 1); x < a + bytes; x += kLine) lines.push_back(x);
  };
  const auto& starts = CompiledStarts();
  for (uint32_t n = 0; n < kCompiledSizes[p.compilado]; ++n) {
    if (!((f.used[n >> 6] >> (n & 63)) & 1)) continue;
    const auto* const from = reinterpret_cast<const uint8_t*>(kCompilados[p.compilado][n]);
    const auto next = std::upper_bound(starts.begin(), starts.end(), from);
    add(from, next == starts.end() ? kLine : std::min<size_t>(*next - from, kLongest));
  }
  // The runner's own code, about as long as it is.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpmf-conversions"
  add(reinterpret_cast<const void*>(&Maquina::Tramos), 3072);
  add(reinterpret_cast<const void*>(&Maquina::Vertices), 1536);
  add(reinterpret_cast<const void*>(&Maquina::Convierte), 1536);
  add(reinterpret_cast<const void*>(&Maquina::Descarga), 5120);
  add(reinterpret_cast<const void*>(&Maquina::Direccion), 288);
#pragma GCC diagnostic pop
  add(reinterpret_cast<const void*>(&Ejecuta), 4096);
  add(reinterpret_cast<const void*>(&RelativeVector<false>), 192);
  add(reinterpret_cast<const void*>(&RelativeVector<true>), 192);
  add(reinterpret_cast<const void*>(&Mark), 104);
  // The compiled runs go a vector at a time, so they call the ones of that width.
  add(reinterpret_cast<const void*>(&carriles4::LongOf<carriles4::Long::kSin>), 256);
  add(reinterpret_cast<const void*>(&carriles4::LongOf<carriles4::Long::kCos>), 256);
  add(kCompilados[p.compilado], kCompiledSizes[p.compilado] * sizeof(void*));
  add(p.flujo.data(), p.flujo.size() * sizeof(Flujo));
  add(p.plain.data(), p.plain.size() * sizeof(p.plain[0]));
  add(p.tramos.data(), p.tramos.size() * sizeof(Tramo));
  for (const Tramo& t : p.tramos) {
    if (t.clase != Instruccion::kAlu) add(&p.codigo[t.desde], sizeof(Instruccion));
  }
  for (const auto& s : p.sitios) add(s.data(), s.size() * sizeof(s[0]));
  std::sort(lines.begin(), lines.end());
  lines.erase(std::unique(lines.begin(), lines.end()), lines.end());
  f.lines.clear();
  for (size_t n = 0; n < lines.size(); ++n) {
    if (n && lines[n] == lines[n - 1] + kLine) {
      ++f.lines.back().second;
    } else {
      f.lines.push_back({reinterpret_cast<const uint8_t*>(lines[n]), 1});
    }
  }
  std::fill(f.used.begin(), f.used.end(), 0);
}
#endif

void Ejecuta(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
             std::span<const std::pair<uint32_t, uint32_t>> flujos) {
  void (*const* runs)(Maquina&) = nullptr;
#if defined(REX_X360_EXPORT_COMPILADOS) && defined(REX_EXPORT_COMPILED_WIDTH)
  if (programa.compilado >= 0) {
    runs = kCompilados[programa.compilado];
    programa.footprint.used.resize((kCompiledSizes[programa.compilado] + 63) / 64);
  }
#endif
  Maquina m(programa, entorno, flujos, runs);
  const IdleState idle(programa, entorno);
  for (uint32_t i = 0; i < cuenta; i += N) {
    const uint32_t cuantos = std::min(N, cuenta - i);
    if (idle.Quietas(primero + i, cuantos)) {
      ++entorno.saltados;
      continue;
    }
    m.quarters = (cuantos + 3) / 4;
    m.v[kRanuraPs] = V{};
    m.pred = m.a0 = m.aL = I{};
    m.a0_uno = m.aL_uno = 0;
    m.a0_igual = m.aL_igual = true;
    const uint64_t replaced = entorno.dwords - entorno.iguales;
    m.Corre(primero + i, cuantos);
    ++entorno.grupos;
    entorno.quietos += entorno.dwords - entorno.iguales == replaced;
  }
#if defined(REX_X360_EXPORT_COMPILADOS) && defined(REX_EXPORT_COMPILED_WIDTH)
  constexpr uint32_t kDrawsPerUpdate = 128;
  if (runs && programa.footprint.draws++ % kDrawsPerUpdate == 0) UpdateFootprint(programa);
#endif
}

#undef REX_CADA
#undef REX_CADA_DESDE
