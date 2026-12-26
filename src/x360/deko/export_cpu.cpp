// See export_cpu.h.
#include <rex/x360/deko/export_cpu.h>

#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <utility>

#include <rex/xenos/ucode.h>
#include <rex/x360/deko/export_crudo.h>
#include <rex/x360/xenos.h>

// Built with -ffp-contract=off, as the whole SDK: the Xenos multiply-add is not fused.

namespace rex::x360 {
namespace {

namespace uc = rex::xenos::ucode;
namespace xe = rex::xenos;

constexpr uint32_t N = kCarriles;

// N lanes as four 128-bit vectors. Not one 64-byte vector_size type: GCC compares those a lane at a time.
template <class T>
struct Carriles {
  typedef T Q __attribute__((vector_size(16)));
  Q q[N / 4];

  Carriles() = default;
  template <class S>
  explicit Carriles(const Carriles<S>& o) {  // the same bits
    for (uint32_t k = 0; k < N / 4; ++k) q[k] = Q(o.q[k]);
  }
  T& operator[](uint32_t i) { return reinterpret_cast<T*>(q)[i]; }
  T operator[](uint32_t i) const { return reinterpret_cast<const T*>(q)[i]; }

#define REX_OPERADOR(op)                                               \
  friend Carriles operator op(const Carriles& a, const Carriles& b) {  \
    Carriles s;                                                        \
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = a.q[k] op b.q[k];    \
    return s;                                                          \
  }                                                                    \
  friend Carriles operator op(const Carriles& a, T b) {                \
    Carriles s;                                                        \
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = a.q[k] op b;         \
    return s;                                                          \
  }                                                                    \
  friend Carriles operator op(T a, const Carriles& b) {                \
    Carriles s;                                                        \
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = a op b.q[k];         \
    return s;                                                          \
  }
  REX_OPERADOR(+) REX_OPERADOR(-) REX_OPERADOR(*) REX_OPERADOR(/)
  REX_OPERADOR(&) REX_OPERADOR(|) REX_OPERADOR(^) REX_OPERADOR(<<) REX_OPERADOR(>>)
#undef REX_OPERADOR
#define REX_COMPARACION(op)                                                             \
  friend Carriles<int32_t> operator op(const Carriles& a, const Carriles& b) {          \
    Carriles<int32_t> s;                                                                \
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = a.q[k] op b.q[k];                     \
    return s;                                                                           \
  }                                                                                     \
  friend Carriles<int32_t> operator op(const Carriles& a, T b) {                        \
    Carriles<int32_t> s;                                                                \
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = a.q[k] op b;                          \
    return s;                                                                           \
  }
  REX_COMPARACION(==) REX_COMPARACION(!=) REX_COMPARACION(<) REX_COMPARACION(<=) REX_COMPARACION(>) REX_COMPARACION(>=)
#undef REX_COMPARACION
  Carriles operator~() const {
    Carriles s;
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = ~q[k];
    return s;
  }
  Carriles operator-() const {
    Carriles s;
    for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = -q[k];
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
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = __builtin_convertvector(a.q[k], V::Q);
  return s;
}
inline V Todos(float f) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vdupq_n_f32(f);
  return s;
}
inline V Elige(const I& m, const V& a, const V& b) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vbslq_f32(uint32x4_t(m.q[k]), a.q[k], b.q[k]);
  return s;
}
inline bool Alguno(const I& m) {
  return vmaxvq_u32(uint32x4_t(m.q[0] | m.q[1] | m.q[2] | m.q[3])) != 0;
}
inline V SinDenormales(const V& v) {  // to a zero of the same sign
  const I b = I(v);
  return V(b & (((b & 0x7F800000) != 0) | int32_t(0x80000000)));
}
inline V Suelo(const V& a) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vrndmq_f32(a.q[k]);
  return s;
}
// f, one lane at a time, where `raros` (what the vector form does not cover); the vector form elsewhere.
template <class F, class G>
inline V CadaQ(const I& activos, const V& a, F vectorial, G f) {
  V s;
  I raros;
  for (uint32_t k = 0; k < N / 4; ++k) {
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
// Sine, or cosine: x - n * pi/2 in three parts, then the quadrant's polynomial (Cephes sinf, cosf), about 1 ulp.
template <bool kCoseno>
inline float32x4_t SenoQ(float32x4_t x, uint32x4_t& raro) {
  raro = vmvnq_u32(vcaleq_f32(x, vdupq_n_f32(8192.0f)));  // NaN too
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 0.636619772367581f));
  float32x4_t r = vfmsq_n_f32(x, n, 1.5703125f);
  r = vfmsq_n_f32(r, n, 4.837512969970703125e-4f);
  r = vfmsq_n_f32(r, n, 7.549789948768648e-8f);
  const float32x4_t z = vmulq_f32(r, r);
  float32x4_t s = vfmaq_n_f32(vdupq_n_f32(8.3321608736e-3f), z, -1.9515295891e-4f);
  s = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), s, z);
  s = vfmaq_f32(r, vmulq_f32(s, z), r);
  float32x4_t c = vfmaq_n_f32(vdupq_n_f32(-1.388731625493765e-3f), z, 2.443315711809948e-5f);
  c = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), c, z);
  c = vfmaq_f32(vfmsq_n_f32(vdupq_n_f32(1.0f), z, 0.5f), vmulq_f32(c, z), z);
  int32x4_t cuadrante = vcvtq_s32_f32(n);
  if (kCoseno) cuadrante = vaddq_s32(cuadrante, vdupq_n_s32(1));
  const float32x4_t v = vbslq_f32(vtstq_s32(cuadrante, vdupq_n_s32(1)), c, s);
  const uint32x4_t signo = vshlq_n_u32(vreinterpretq_u32_s32(vandq_s32(cuadrante, vdupq_n_s32(2))), 30);
  return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), signo));
}
inline float32x4_t Exp2Q(float32x4_t x, uint32x4_t& raro) {
  raro = vmvnq_u32(vcaleq_f32(x, vdupq_n_f32(125.0f)));
  const float32x4_t n = vrndnq_f32(x), f = vsubq_f32(x, n);
  float32x4_t p = vfmaq_n_f32(vdupq_n_f32(1.339887440266574e-3f), f, 1.535336188319500e-4f);
  p = vfmaq_f32(vdupq_n_f32(9.618437357674640e-3f), p, f);
  p = vfmaq_f32(vdupq_n_f32(5.550332471162809e-2f), p, f);
  p = vfmaq_f32(vdupq_n_f32(2.402264791363012e-1f), p, f);
  p = vfmaq_f32(vdupq_n_f32(6.931472028550421e-1f), p, f);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
inline float32x4_t Log2Q(float32x4_t x, uint32x4_t& raro) {
  const uint32x4_t b = vreinterpretq_u32_f32(x);
  raro = vcgeq_u32(vsubq_u32(b, vdupq_n_u32(0x00800000)), vdupq_n_u32(0x7F000000));  // not a normal positive number
  // m in [sqrt(1/2), sqrt(2))
  const int32x4_t e = vshrq_n_s32(vreinterpretq_s32_u32(vsubq_u32(b, vdupq_n_u32(0x3F3504F3))), 23);
  const float32x4_t f = vsubq_f32(vreinterpretq_f32_u32(vsubq_u32(b, vreinterpretq_u32_s32(vshlq_n_s32(e, 23)))),
                                  vdupq_n_f32(1.0f));
  const float32x4_t z = vmulq_f32(f, f);
  float32x4_t p = vfmaq_n_f32(vdupq_n_f32(-1.1514610310e-1f), f, 7.0376836292e-2f);
  for (const float c : {1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f,
                        -2.4999993993e-1f, 3.3333331174e-1f}) {
    p = vfmaq_f32(vdupq_n_f32(c), p, f);
  }
  p = vfmsq_n_f32(vmulq_f32(vmulq_f32(p, f), z), z, 0.5f);  // ln(m) = f + p
  // log2(e) as 1 + 0.4427, so that the sum with the exponent loses little
  float32x4_t r = vfmaq_n_f32(vmulq_n_f32(p, 0.44269504088896340736f), f, 0.44269504088896340736f);
  r = vaddq_f32(vaddq_f32(r, p), f);
  return vaddq_f32(r, vcvtq_f32_s32(e));
}
inline V Exp2(const I& m, const V& a) {
  return CadaQ(m, a, Exp2Q, [](float f) { return std::exp2(f); });
}
inline V Log2(const I& m, const V& a) {
  return CadaQ(m, a, Log2Q, [](float f) { return std::log2(f); });
}

struct Fuente {
  enum Tipo : uint8_t { kRegistro, kConstante, kConstanteA0, kConstanteAL } tipo = kRegistro;
  bool negada = false, absoluta = false;
  uint8_t indice = 0;  // the register's or the constant's number
  uint8_t comp[4] = {};
};
// The machine's state is an array of vectors: a register's component, a constant in the form an operand wants it...
enum Ranura : uint16_t {
  kRanuraRegistros = 0,  // 64 x 4
  kRanuraCero = 256,
  kRanuraUno,
  kRanuraPs,
  kRanuraPred,         // all ones where true
  kRanuraNada,         // written, never read
  kRanuraTemporal,     // 32
  kRanuraEA = kRanuraTemporal + 32,
  kRanuraEM = kRanuraEA + 4,          // 5 x 4
  kRanuraPosicion = kRanuraEM + 20,
  kRanuraConstantes = kRanuraPosicion + 4,
  kRanuras = kRanuraConstantes + 1024,
};
// One operation on one component of every lane.
enum class Op : uint8_t {
  kMueve, kModifica, kConstanteA0, kConstanteAL, kSatura, kSuma, kResta, kMul, kMad, kMax, kMin, kIgual, kMayor,
  kMayorIgual, kDistinto, kFrc, kTrunc, kFloor, kCndEq, kCndGe, kCndGt, kMax4, kCubo0, kCubo1, kCubo2, kCubo3,
  kEmpujaEq, kEmpujaNe, kEmpujaGt, kEmpujaGe, kDireccionRedondeo, kDireccionSuelo, kMulsPrev2, kExp, kLogc, kLog, kRcpc,
  kRcpf, kRcp, kRsqc, kRsqf, kRsq, kSqrt, kSin, kCos, kPredEq, kPredNe, kPredGt, kPredGe, kPredInv, kPredPop, kPredClr,
  kPredRstr, kEscrito, kCuantas
};
struct Micro {
  Op op;
  uint8_t extra = 0;  // kModifica: 1 absolute, 2 negated; kEscrito: which eM
  uint16_t d = kRanuraNada, s[4] = {kRanuraCero, kRanuraCero, kRanuraCero, kRanuraCero};
};
struct ConstanteUsada {
  uint8_t indice, comp;
  bool absoluta, negada;
};
// Consecutive instructions run under the same mask: ALU micro-operations, or one fetch.
struct Tramo {
  uint8_t clase = 0, predicado = 0;
  uint32_t desde = 0, hasta = 0;  // in ProgramaExport::micro, or `desde` in codigo
};
struct Instruccion {
  enum Clase : uint8_t { kAlu, kVertice, kTextura } clase = kAlu;
  uint8_t predicado = 0;  // 1: where it is true, 2: where it is false
  // ALU
  uc::AluVectorOpcode vop{};
  uc::AluScalarOpcode sop{};
  bool con_vector = false, exporta = false, satura_v = false, satura_s = false;
  uint8_t usados[3] = {}, n_escalar = 0;
  uint8_t masc_v = 0, masc_s = 0, masc_0 = 0, masc_1 = 0, dest_v = 0, dest_s = 0;
  Fuente v[3], s[2];  // s: component 0 of each
  // Fetches
  uint32_t palabras[3] = {};      // the vertex fetch
  uint8_t fetch = 0, zancada = 0;  // the full fetch's constant and stride
  bool mini = false;
};
struct Flujo {
  uint8_t op = 0;
  uint8_t condicion = 0;  // 0 always, 1 a boolean constant, 2 the predicate
  bool valor = false, fin = false;
  uint16_t booleano = 0;
  uint16_t desde = 0, hasta = 0;  // exec: its instructions, then its runs of them (Bajar)
  uint16_t destino = 0;           // jumps and loops
  uint8_t bucle = 0;
};

}  // namespace

struct ProgramaExport {
  std::vector<Flujo> flujo;
  std::vector<Instruccion> codigo;
  std::vector<Tramo> tramos;
  std::vector<Micro> micro;
  std::vector<ConstanteUsada> constantes;  // the float constants read by number, from kRanuraConstantes on
  uint32_t texturas = 0;
  std::array<uint32_t, 3> vertices{};
  uint32_t registros = 1;
};

namespace {
void Bajar(ProgramaExport& p);
}

uint32_t TexturasDe(const ProgramaExport& p) { return p.texturas; }
const std::array<uint32_t, 3>& VerticesDe(const ProgramaExport& p) { return p.vertices; }

std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> mc, const char*& motivo) {
  auto p = std::make_shared<ProgramaExport>();
  const auto no = [&](const char* por) {
    motivo = por;
    return nullptr;
  };
  uint32_t cf_max = UINT32_MAX;
  uc::VertexFetchInstruction completo{};
  bool hay_completo = false;
  const auto registro = [&](uint32_t n) {
    p->registros = std::max(p->registros, n + 1);
    return uint8_t(n);
  };
  bool relativa = false;
  uint32_t fin_bucle = 0;  // the control flow after the loop being read; one inside another is refused
  // Operand n (1-3), swizzle not applied yet. `constante`: it is one whatever the instruction's register bit says.
  const auto fuente = [&](const uc::AluInstruction& i, uint32_t n, bool constante = false) {
    Fuente f;
    const uint32_t reg = i.GetSrcReg(n);
    if (!constante && i.IsSrcTemp(n)) {
      relativa |= uc::AluInstruction::IsSrcTempRelative(reg);
      f.indice = registro(uc::AluInstruction::GetSrcTempReg(reg));
      f.absoluta = uc::AluInstruction::IsSrcTempValueAbsolute(reg);
    } else {
      f.absoluta = i.HasAbsConstants();
      if (i.IsSrcConstAddressed(n)) {
        f.tipo = i.IsConstAddressRegisterRelative() ? Fuente::kConstanteA0 : Fuente::kConstanteAL;
        f.indice = uint8_t(reg);
      } else {
        f.tipo = Fuente::kConstante;
        f.indice = uint8_t(reg);
      }
    }
    f.negada = i.IsSrcNegated(n);
    return f;
  };
  for (uint32_t c = 0; c < cf_max; ++c) {
    const uint32_t par = 3 * (c >> 1);
    if (par + 3 > mc.size()) {
      return no("flujo fuera del microcodigo");
    }
    const uint32_t a = (c & 1) ? (mc[par + 1] >> 16) | (mc[par + 2] << 16) : mc[par];
    const uint32_t b = (c & 1) ? mc[par + 2] >> 16 : mc[par + 1] & 0xFFFF;
    uc::ControlFlowInstruction cf;
    cf.dword_0 = a;
    cf.dword_1 = b;
    Flujo f;
    f.op = uint8_t(cf.GetOpcode());
    switch (cf.GetOpcode()) {
      case uc::ControlFlowOpcode::kNop:
      case uc::ControlFlowOpcode::kMarkVSFetchDone:
      case uc::ControlFlowOpcode::kAlloc:
        break;
      case uc::ControlFlowOpcode::kExec:
      case uc::ControlFlowOpcode::kExecEnd:
      case uc::ControlFlowOpcode::kCondExec:
      case uc::ControlFlowOpcode::kCondExecEnd:
      case uc::ControlFlowOpcode::kCondExecPred:
      case uc::ControlFlowOpcode::kCondExecPredEnd:
      case uc::ControlFlowOpcode::kCondExecPredClean:
      case uc::ControlFlowOpcode::kCondExecPredCleanEnd: {
        const auto& e = *reinterpret_cast<const uc::ControlFlowExecInstruction*>(&cf);
        const auto op = cf.GetOpcode();
        if (op == uc::ControlFlowOpcode::kCondExecPred || op == uc::ControlFlowOpcode::kCondExecPredEnd) {
          f.condicion = 2;
          f.valor = reinterpret_cast<const uc::ControlFlowCondExecPredInstruction*>(&cf)->GetCondition();
        } else if (op != uc::ControlFlowOpcode::kExec && op != uc::ControlFlowOpcode::kExecEnd) {
          const auto& ce = *reinterpret_cast<const uc::ControlFlowCondExecInstruction*>(&cf);
          f.condicion = 1;
          f.valor = ce.GetCondition();
          f.booleano = uint16_t(ce.GetBoolAddress());
        }
        f.op = uint8_t(uc::ControlFlowOpcode::kExec);
        f.fin = uc::IsControlFlowOpcodeEnd(op);
        f.desde = uint16_t(p->codigo.size());
        cf_max = std::min(cf_max, e.GetAddress() * 2);
        for (uint32_t k = 0; k < e.GetCount(); ++k) {
          const uint32_t en = 3 * (e.GetAddress() + k);
          if (en + 3 > mc.size()) {
            return no("instruccion fuera del microcodigo");
          }
          const uint32_t* w = &mc[en];
          Instruccion i;
          std::copy(w, w + 3, i.palabras);
          if ((e.GetSequence() >> (k * 2)) & 1) {
            const auto& fi = *reinterpret_cast<const uc::FetchInstruction*>(w);
            i.predicado = fi.IsPredicated() ? (fi.GetPredicateCondition() ? 1 : 2) : 0;
            relativa |= fi.IsDestRelative();
            registro(fi.GetDest());
            if (fi.GetOpcode() == uc::FetchOpcode::kVertexFetch) {
              const uc::VertexFetchInstruction vf = fi.GetVertexFetch();
              i.clase = Instruccion::kVertice;
              i.mini = vf.IsMiniFetch();
              if (!i.mini) {
                completo = vf;
                hay_completo = true;
                relativa |= vf.IsSrcRelative();
                registro(vf.GetSrcReg());
              } else if (!hay_completo) {
                return no("mini fetch sin el completo");
              }
              i.fetch = uint8_t(completo.GetFetchConstantIndex());
              i.zancada = uint8_t(completo.GetStride());
              if (i.fetch >= 96) {
                return no("constante de vertices que no existe");
              }
              p->vertices[i.fetch >> 5] |= 1u << (i.fetch & 31);
            } else if (fi.GetOpcode() == uc::FetchOpcode::kTextureFetch) {
              const uc::TextureFetchInstruction tf = fi.GetTextureFetch();
              i.clase = Instruccion::kTextura;
              i.fetch = uint8_t(tf.GetFetchConstantIndex());
              if (tf.GetDimension() != xe::FetchOpDimension::k2D || tf.HasUnnormalizedCoordinates()) {
                return no("textura que no es 2D normalizada");
              }
              relativa |= tf.IsSrcRelative();
              registro(tf.GetSrcReg());
              p->texturas |= 1u << i.fetch;
            } else {
              return no("fetch especial");
            }
          } else {
            const auto& al = *reinterpret_cast<const uc::AluInstruction*>(w);
            i.predicado = al.IsPredicated() ? (al.GetPredicateCondition() ? 1 : 2) : 0;
            i.vop = al.GetVectorOpcode();
            i.sop = al.GetScalarOpcode();
            const auto& iv = uc::GetAluVectorOpcodeTraits(i.vop);
            const auto& is = uc::GetAluScalarOpcodeTraits(i.sop);
            i.masc_v = uint8_t(al.GetVectorOpResultWriteMask());
            i.masc_s = uint8_t(al.GetScalarOpResultWriteMask());
            i.masc_0 = uint8_t(al.GetConstant0WriteMask());
            i.masc_1 = uint8_t(al.GetConstant1WriteMask());
            i.exporta = al.IsExport();
            i.satura_v = al.IsVectorClamped();
            i.satura_s = al.IsScalarClamped();
            i.dest_v = uint8_t(al.GetVectorDest());
            i.dest_s = uint8_t(al.GetScalarDest());
            if (!i.exporta) {
              if (i.masc_v) registro(i.dest_v), relativa |= al.IsVectorDestRelative();
              if (i.masc_s) registro(i.dest_s), relativa |= al.IsScalarDestRelative();
            }
            i.con_vector = i.masc_v || iv.changed_state;
            if (i.vop > uc::AluVectorOpcode::kMaxA || i.sop > uc::AluScalarOpcode::kRetainPrev) {
              return no("operacion desconocida");
            }
            if (i.con_vector) {
              for (uint32_t n = 0; n < 3; ++n) {
                i.usados[n] = uint8_t(iv.operand_components_used[n]);
                if (i.usados[n]) {
                  i.v[n] = fuente(al, n + 1);
                  for (uint32_t j = 0; j < 4; ++j) {
                    i.v[n].comp[j] =
                        uint8_t(uc::AluInstruction::GetSwizzledComponentIndex(al.GetSrcSwizzle(n + 1), j));
                  }
                }
              }
            }
            if (is.operand_count == 1) {
              i.n_escalar = is.single_operand_is_two_component ? 2 : 1;
              for (uint32_t n = 0; n < i.n_escalar; ++n) {
                i.s[n] = fuente(al, 3);
                i.s[n].comp[0] =
                    uint8_t(uc::AluInstruction::GetSwizzledComponentIndex(al.GetSrcSwizzle(3), (3 + n) & 3));
              }
            } else if (is.operand_count == 2) {
              // A constant's component and a register's; both take the sign and the absolute value.
              i.n_escalar = 2;
              i.s[0] = fuente(al, 3, true);
              i.s[0].comp[0] = uint8_t(uc::AluInstruction::GetSwizzledComponentIndex(al.GetSrcSwizzle(3), 3));
              i.s[1].indice = registro(al.GetScalarConstRegOpSrcTempReg());
              i.s[1].comp[0] = uint8_t(uc::AluInstruction::GetSwizzledComponentIndex(al.GetSrcSwizzle(3), 0));
              i.s[1].negada = i.s[0].negada;
              i.s[1].absoluta = i.s[0].absoluta;
            }
          }
          p->codigo.push_back(i);
        }
        f.hasta = uint16_t(p->codigo.size());
        break;
      }
      case uc::ControlFlowOpcode::kLoopStart: {
        const auto& l = *reinterpret_cast<const uc::ControlFlowLoopStartInstruction*>(&cf);
        if (l.IsRepeat()) {
          return no("bucle que se repite");
        }
        if (c < fin_bucle) {
          return no("bucle dentro de otro");
        }
        fin_bucle = l.GetAddress();
        f.destino = uint16_t(l.GetAddress());
        f.bucle = uint8_t(l.GetLoopID());
        break;
      }
      case uc::ControlFlowOpcode::kLoopEnd: {
        const auto& l = *reinterpret_cast<const uc::ControlFlowLoopEndInstruction*>(&cf);
        f.destino = uint16_t(l.GetAddress());
        f.bucle = uint8_t(l.GetLoopID());
        f.condicion = l.IsPredicatedBreak() ? 2 : 0;
        f.valor = l.GetCondition();
        break;
      }
      case uc::ControlFlowOpcode::kCondJmp: {
        const auto& j = *reinterpret_cast<const uc::ControlFlowCondJmpInstruction*>(&cf);
        f.destino = uint16_t(j.GetAddress());
        if (!j.IsUnconditional()) {
          f.condicion = j.IsPredicated() ? 2 : 1;
          f.valor = j.GetCondition();
          f.booleano = uint16_t(j.GetBoolAddress());
        }
        break;
      }
      default:
        return no("llamadas");
    }
    p->flujo.push_back(f);
  }
  if (relativa) {
    return no("registros relativos");
  }
  for (const Flujo& f : p->flujo) {
    if (f.destino > p->flujo.size()) {
      return no("salto fuera del flujo");
    }
  }
  if (p->registros > 64) {
    return no("demasiados registros");
  }
  Bajar(*p);
  return p;
}

namespace {

// Turns the instructions into micro-operations: what an operand is, which component goes where and what nobody reads is
// settled here, once a shader, and not every time it runs.
struct Bajador {
  using Vo = uc::AluVectorOpcode;
  using So = uc::AluScalarOpcode;
  ProgramaExport& p;
  uint32_t temporales = 0;

  uint16_t Temporal() { return uint16_t(kRanuraTemporal + temporales++); }
  void Pon(Op op, uint16_t d, uint16_t a = kRanuraCero, uint16_t b = kRanuraCero, uint16_t c = kRanuraCero,
           uint16_t e = kRanuraCero, uint8_t extra = 0) {
    p.micro.push_back({op, extra, d, {a, b, c, e}});
  }
  uint16_t Lee(const Fuente& f, uint32_t comp) {
    if (f.tipo == Fuente::kConstante) {
      for (size_t n = 0; n < p.constantes.size(); ++n) {
        const ConstanteUsada& c = p.constantes[n];
        if (c.indice == f.indice && c.comp == comp && c.absoluta == f.absoluta && c.negada == f.negada) {
          return uint16_t(kRanuraConstantes + n);
        }
      }
      if (p.constantes.size() < kRanuras - kRanuraConstantes) {
        p.constantes.push_back({f.indice, uint8_t(comp), f.absoluta, f.negada});
        return uint16_t(kRanuraConstantes + p.constantes.size() - 1);
      }
    }
    uint16_t de = uint16_t(kRanuraRegistros + f.indice * 4 + comp);
    if (f.tipo != Fuente::kRegistro) {
      const uint16_t t = Temporal();
      Pon(f.tipo == Fuente::kConstanteAL ? Op::kConstanteAL : Op::kConstanteA0, t, uint16_t(f.indice * 4 + comp));
      de = t;
    }
    if (f.absoluta || f.negada) {
      const uint16_t t = Temporal();
      Pon(Op::kModifica, t, de, kRanuraCero, kRanuraCero, kRanuraCero,
          uint8_t((f.absoluta ? 1 : 0) | (f.negada ? 2 : 0)));
      de = t;
    }
    return de;
  }

  // Whether the value `ps` takes in instruction n may be read later.
  bool LeenPs(uint32_t n, uint32_t hasta) const {
    const auto lee = [](const Instruccion& i) {
      return i.clase == Instruccion::kAlu &&
             (i.sop == So::kAddsPrev || i.sop == So::kMulsPrev || i.sop == So::kMulsPrev2 || i.sop == So::kSubsPrev ||
              (i.sop == So::kRetainPrev && i.masc_s));
    };
    for (uint32_t m = n + 1; m < hasta; ++m) {
      const Instruccion& i = p.codigo[m];
      if (lee(i)) return true;
      if (i.clase == Instruccion::kAlu && i.sop != So::kRetainPrev && !i.predicado) return false;
    }
    return std::any_of(p.codigo.begin(), p.codigo.end(), lee);
  }

  void Alu(const Instruccion& i, bool leen_ps) {
    temporales = 0;
    uint16_t o[3][4], x[2] = {kRanuraCero, kRanuraCero};
    std::fill(&o[0][0], &o[0][0] + 12, uint16_t(kRanuraCero));
    if (i.con_vector) {
      for (uint32_t n = 0; n < 3; ++n) {
        for (uint32_t c = 0; c < 4; ++c) {
          if (!((i.usados[n] >> c) & 1)) continue;
          bool hecho = false;  // the same component again
          for (uint32_t q = 0; q < c && !hecho; ++q) {
            if (((i.usados[n] >> q) & 1) && Necesita(i, n, q) && i.v[n].comp[q] == i.v[n].comp[c]) {
              o[n][c] = o[n][q];
              hecho = true;
            }
          }
          if (!hecho && Necesita(i, n, c)) o[n][c] = Lee(i.v[n], i.v[n].comp[c]);
        }
      }
    }
    for (uint32_t n = 0; n < i.n_escalar; ++n) x[n] = Lee(i.s[n], i.s[n].comp[0]);
    // Where each component of the vector result goes.
    const uint16_t destino = i.exporta ? Exporta(i.dest_v) : uint16_t(kRanuraRegistros + i.dest_v * 4);
    uint16_t d[4], luego[4];
    const auto leido_luego = [&](uint16_t r, uint32_t c) {
      if (x[0] == r || x[1] == r) return true;
      for (uint32_t n = 0; n < 3; ++n) {
        for (uint32_t q = c + 1; q < 4; ++q) {
          if (o[n][q] == r) return true;
        }
      }
      return false;
    };
    const bool replica = Replica(i.vop);
    for (uint32_t c = 0; c < 4; ++c) {
      const bool va = (i.masc_v >> c) & 1 && destino != kRanuraNada;
      luego[c] = va ? uint16_t(destino + c) : uint16_t(kRanuraNada);
      d[c] = va && (i.satura_v || replica || leido_luego(luego[c], c)) ? Temporal() : luego[c];
    }
    if (i.con_vector) {
      if (replica) {
        const uint16_t t = Temporal();
        Vectorial(i, o, nullptr, t);
        for (uint32_t c = 0; c < 4; ++c) {
          if (luego[c] != kRanuraNada) d[c] = t;
        }
      } else {
        Vectorial(i, o, d, 0);
      }
    }
    // The scalar operation reads before the vector result is written.
    uint16_t escalar = kRanuraPs;
    const bool suelta = i.sop == So::kRetainPrev;
    if (!suelta) {
      const auto uno = uint16_t(kRanuraRegistros + i.dest_s * 4 + std::countr_zero(uint32_t(i.masc_s)));
      const bool una = std::popcount(uint32_t(i.masc_s)) == 1 && !i.exporta && !i.satura_s && !leen_ps &&
                       !Pendiente(d, luego, uno);
      escalar = una       ? uno
                : leen_ps ? uint16_t(kRanuraPs)
                : i.masc_s ? Temporal()
                           : uint16_t(kRanuraNada);
      Escalar(i, x, escalar);
      if (una) escalar = kRanuraNada;
    }
    for (uint32_t c = 0; c < 4; ++c) {
      if (d[c] != luego[c]) Pon(i.satura_v ? Op::kSatura : Op::kMueve, luego[c], d[c]);
    }
    if (i.masc_s && escalar != kRanuraNada && (!i.exporta || destino != kRanuraNada)) {
      const uint16_t en = i.exporta ? destino : uint16_t(kRanuraRegistros + i.dest_s * 4);
      for (uint32_t c = 0; c < 4; ++c) {
        if (!((i.masc_s >> c) & 1) || (i.exporta && ((i.masc_v >> c) & 1))) continue;
        Pon(i.satura_s ? Op::kSatura : Op::kMueve, uint16_t(en + c), escalar);
      }
    }
    if (i.exporta && destino != kRanuraNada) {
      for (uint32_t c = 0; c < 4; ++c) {
        if (((i.masc_v | i.masc_s) >> c) & 1) continue;
        if (((i.masc_0 | i.masc_1) >> c) & 1) {
          Pon(Op::kMueve, uint16_t(destino + c), (i.masc_1 >> c) & 1 ? kRanuraUno : kRanuraCero);
        }
      }
      if (i.dest_v >= 33 && i.dest_v <= 37 && (i.masc_v | i.masc_s | i.masc_0 | i.masc_1)) {
        Pon(Op::kEscrito, kRanuraNada, kRanuraCero, kRanuraCero, kRanuraCero, kRanuraCero, uint8_t(i.dest_v - 33));
      }
    }
  }

  static bool Pendiente(const uint16_t* d, const uint16_t* luego, uint16_t r) {  // the vector result still goes there
    for (uint32_t c = 0; c < 4; ++c) {
      if (d[c] != luego[c] && luego[c] == r) return true;
    }
    return false;
  }
  static uint16_t Exporta(uint32_t dest) {
    return dest == 62                 ? uint16_t(kRanuraPosicion)
           : dest == 32               ? uint16_t(kRanuraEA)
           : dest >= 33 && dest <= 37 ? uint16_t(kRanuraEM + (dest - 33) * 4)
                                      : uint16_t(kRanuraNada);
  }
  static bool Replica(Vo v) {
    return v == Vo::kDp4 || v == Vo::kDp3 || v == Vo::kDp2Add || v == Vo::kMax4 ||
           (v >= Vo::kSetpEqPush && v <= Vo::kKillNe);
  }
  static bool Necesita(const Instruccion& i, uint32_t n, uint32_t c) {  // whether the operation reads it
    if (i.vop == Vo::kMaxA && n == 0 && c == 3) return true;
    if (Replica(i.vop) || i.vop == Vo::kCube || i.vop == Vo::kDst) return true;
    return (i.masc_v >> c) & 1;
  }

  void Vectorial(const Instruccion& i, const uint16_t (&o)[3][4], const uint16_t* d, uint16_t t) {
    const auto cada = [&](Op op) {
      for (uint32_t c = 0; c < 4; ++c) {
        if (d[c] != kRanuraNada) Pon(op, d[c], o[0][c], o[1][c], o[2][c]);
      }
    };
    const auto productos = [&](uint32_t n) {
      Pon(Op::kMad, t, o[0][0], o[1][0], kRanuraCero);
      for (uint32_t c = 1; c < n; ++c) Pon(Op::kMad, t, o[0][c], o[1][c], t);
    };
    const auto mata = [&](Op op) {
      uint16_t q[4];
      for (uint32_t c = 0; c < 4; ++c) Pon(op, q[c] = Temporal(), o[0][c], o[1][c]);
      Pon(Op::kMax4, t, q[0], q[1], q[2], q[3]);
    };
    switch (i.vop) {
      case Vo::kAdd: cada(Op::kSuma); break;
      case Vo::kMul: cada(Op::kMul); break;
      case Vo::kMaxA:
        Pon(Op::kDireccionRedondeo, kRanuraNada, o[0][3]);
        [[fallthrough]];
      case Vo::kMax: cada(Op::kMax); break;
      case Vo::kMin: cada(Op::kMin); break;
      case Vo::kSeq: cada(Op::kIgual); break;
      case Vo::kSgt: cada(Op::kMayor); break;
      case Vo::kSge: cada(Op::kMayorIgual); break;
      case Vo::kSne: cada(Op::kDistinto); break;
      case Vo::kFrc: cada(Op::kFrc); break;
      case Vo::kTrunc: cada(Op::kTrunc); break;
      case Vo::kFloor: cada(Op::kFloor); break;
      case Vo::kMad: cada(Op::kMad); break;
      case Vo::kCndEq: cada(Op::kCndEq); break;
      case Vo::kCndGe: cada(Op::kCndGe); break;
      case Vo::kCndGt: cada(Op::kCndGt); break;
      case Vo::kDp4: productos(4); break;
      case Vo::kDp3: productos(3); break;
      case Vo::kDp2Add:
        productos(2);
        Pon(Op::kSuma, t, t, o[2][0]);
        break;
      case Vo::kCube: {
        // Its four results read all its operands: none may go to one of them before the last.
        uint16_t q[4];
        for (uint32_t c = 0; c < 4; ++c) q[c] = d[c] == kRanuraNada ? d[c] : Temporal();
        for (uint32_t c = 0; c < 4; ++c) {
          if (q[c] != kRanuraNada) Pon(Op(uint32_t(Op::kCubo0) + c), q[c], o[0][2], o[0][3], o[0][0]);
        }
        for (uint32_t c = 0; c < 4; ++c) {
          if (q[c] != kRanuraNada) Pon(Op::kMueve, d[c], q[c]);
        }
        break;
      }
      case Vo::kMax4: Pon(Op::kMax4, t, o[0][0], o[0][1], o[0][2], o[0][3]); break;
      case Vo::kSetpEqPush: Pon(Op::kEmpujaEq, t, o[0][3], o[1][3], o[0][0], o[1][0]); break;
      case Vo::kSetpNePush: Pon(Op::kEmpujaNe, t, o[0][3], o[1][3], o[0][0], o[1][0]); break;
      case Vo::kSetpGtPush: Pon(Op::kEmpujaGt, t, o[0][3], o[1][3], o[0][0], o[1][0]); break;
      case Vo::kSetpGePush: Pon(Op::kEmpujaGe, t, o[0][3], o[1][3], o[0][0], o[1][0]); break;
      case Vo::kKillEq: mata(Op::kIgual); break;
      case Vo::kKillGt: mata(Op::kMayor); break;
      case Vo::kKillGe: mata(Op::kMayorIgual); break;
      case Vo::kKillNe: mata(Op::kDistinto); break;
      case Vo::kDst:
        if (d[0] != kRanuraNada) Pon(Op::kMueve, d[0], kRanuraUno);
        if (d[1] != kRanuraNada) Pon(Op::kMul, d[1], o[0][1], o[1][1]);
        if (d[2] != kRanuraNada) Pon(Op::kMueve, d[2], o[0][2]);
        if (d[3] != kRanuraNada) Pon(Op::kMueve, d[3], o[1][3]);
        break;
    }
  }

  void Escalar(const Instruccion& i, const uint16_t (&x)[2], uint16_t d) {
    const uint16_t a = x[0], b = x[1], cero = kRanuraCero, ps = kRanuraPs;
    switch (i.sop) {
      case So::kAdds: case So::kAddsc0: case So::kAddsc1: Pon(Op::kSuma, d, a, b); break;
      case So::kAddsPrev: Pon(Op::kSuma, d, a, ps); break;
      case So::kMuls: case So::kMulsc0: case So::kMulsc1: Pon(Op::kMul, d, a, b); break;
      case So::kMulsPrev: Pon(Op::kMul, d, a, ps); break;
      case So::kMulsPrev2: Pon(Op::kMulsPrev2, d, a, b, ps); break;
      case So::kMaxAs: case So::kMaxAsf:
        Pon(i.sop == So::kMaxAs ? Op::kDireccionRedondeo : Op::kDireccionSuelo, kRanuraNada, a);
        [[fallthrough]];
      case So::kMaxs: Pon(a == b ? Op::kMueve : Op::kMax, d, a, b); break;
      case So::kMins: Pon(Op::kMin, d, a, b); break;
      case So::kSeqs: case So::kKillsEq: Pon(Op::kIgual, d, a, cero); break;
      case So::kSgts: case So::kKillsGt: Pon(Op::kMayor, d, a, cero); break;
      case So::kSges: case So::kKillsGe: Pon(Op::kMayorIgual, d, a, cero); break;
      case So::kSnes: case So::kKillsNe: Pon(Op::kDistinto, d, a, cero); break;
      case So::kKillsOne: Pon(Op::kIgual, d, a, kRanuraUno); break;
      case So::kFrcs: Pon(Op::kFrc, d, a); break;
      case So::kTruncs: Pon(Op::kTrunc, d, a); break;
      case So::kFloors: Pon(Op::kFloor, d, a); break;
      case So::kExp: Pon(Op::kExp, d, a); break;
      case So::kLogc: Pon(Op::kLogc, d, a); break;
      case So::kLog: Pon(Op::kLog, d, a); break;
      case So::kRcpc: Pon(Op::kRcpc, d, a); break;
      case So::kRcpf: Pon(Op::kRcpf, d, a); break;
      case So::kRcp: Pon(Op::kRcp, d, a); break;
      case So::kRsqc: Pon(Op::kRsqc, d, a); break;
      case So::kRsqf: Pon(Op::kRsqf, d, a); break;
      case So::kRsq: Pon(Op::kRsq, d, a); break;
      case So::kSubs: case So::kSubsc0: case So::kSubsc1: Pon(Op::kResta, d, a, b); break;
      case So::kSubsPrev: Pon(Op::kResta, d, a, ps); break;
      case So::kSetpEq: Pon(Op::kPredEq, d, a); break;
      case So::kSetpNe: Pon(Op::kPredNe, d, a); break;
      case So::kSetpGt: Pon(Op::kPredGt, d, a); break;
      case So::kSetpGe: Pon(Op::kPredGe, d, a); break;
      case So::kSetpInv: Pon(Op::kPredInv, d, a); break;
      case So::kSetpPop: Pon(Op::kPredPop, d, a); break;
      case So::kSetpClr: Pon(Op::kPredClr, d, a); break;
      case So::kSetpRstr: Pon(Op::kPredRstr, d, a); break;
      case So::kSqrt: Pon(Op::kSqrt, d, a); break;
      case So::kSin: Pon(Op::kSin, d, a); break;
      case So::kCos: Pon(Op::kCos, d, a); break;
      default: Pon(Op::kMueve, d, ps); break;  // kRetainPrev
    }
  }

  static bool CambiaPred(const Instruccion& i) {
    return (i.con_vector && i.vop >= Vo::kSetpEqPush && i.vop <= Vo::kSetpGePush) ||
           (i.sop >= So::kSetpEq && i.sop <= So::kSetpRstr);
  }

  void Todo() {
    for (Flujo& f : p.flujo) {
      if (uc::ControlFlowOpcode(f.op) != uc::ControlFlowOpcode::kExec) continue;
      const uint32_t primero = uint32_t(p.tramos.size());
      bool sigue = false;  // the next instruction may join the last run
      for (uint32_t n = f.desde; n < f.hasta; ++n) {
        const Instruccion& i = p.codigo[n];
        if (i.clase != Instruccion::kAlu) {
          p.tramos.push_back({uint8_t(i.clase), i.predicado, n, n + 1});
          sigue = false;
          continue;
        }
        const uint32_t antes = uint32_t(p.micro.size());
        Alu(i, i.sop != So::kRetainPrev && LeenPs(n, f.hasta));
        const uint32_t hasta = uint32_t(p.micro.size());
        if (hasta == antes) continue;
        if (sigue && p.tramos.back().predicado == i.predicado) {
          p.tramos.back().hasta = hasta;
        } else {
          p.tramos.push_back({uint8_t(Instruccion::kAlu), i.predicado, antes, hasta});
        }
        sigue = !i.predicado || !CambiaPred(i);
      }
      f.desde = uint16_t(primero);
      f.hasta = uint16_t(p.tramos.size());
    }
  }
};

void Bajar(ProgramaExport& p) { Bajador{p}.Todo(); }

// The Xenos has no denormals: with FPCR.FZ every operation takes and gives them as zeros of the same sign, so only what
// comes from memory is flushed by hand (SinDenormales).
struct SinDenormalesEnLaCpu {
  uint64_t antes;
  SinDenormalesEnLaCpu() {
    asm volatile("mrs %0, fpcr" : "=r"(antes));
    asm volatile("msr fpcr, %0" ::"r"(antes | (UINT64_C(1) << 24)));
  }
  ~SinDenormalesEnLaCpu() { asm volatile("msr fpcr, %0" ::"r"(antes)); }
};

// One eM of every lane, packed.
struct ExportCarriles {
  I si;                        // in: the lanes that export
  U direccion;                 // guest byte address
  uint32_t dwords[N];          // 0: nothing to write
  uint32_t valor[N][4];
};

// EmpaquetarExport (export_crudo.h) of all the lanes at once, `n` elements after the index in eA. False, with nothing
// done, when they do not share the stream. Keep the two the same.
bool EmpaquetarCarriles(const V* eA, const V* eM, uint32_t n, ExportCarriles& x) {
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
  for (uint32_t k = 0; k < N / 4; ++k) {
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
  for (l = 0; l < N; ++l) x.dwords[l] = dentro[l] ? dwords : 0;
  return true;
}

struct Maquina {
  const ProgramaExport& p;
  EntornoExport& e;
  std::span<const std::pair<uint32_t, uint32_t>> flujos;
  const uint32_t* r;
  alignas(64) V v[kRanuras];  // a vector of lanes is a cache line
  V (&reg)[64][4] = *reinterpret_cast<V (*)[64][4]>(&v[kRanuraRegistros]);
  I& pred = reinterpret_cast<I&>(v[kRanuraPred]);
  V* const eA = &v[kRanuraEA];
  V* const eM = &v[kRanuraEM];
  V* const posicion = &v[kRanuraPosicion];
  I m;  // the lanes the micro-operations run in
  I a0 = {}, aL = {};
  U dir = {};  // the last full vertex fetch's address, in dwords
  U pc = {};
  U vueltas[32] = {};
  I escritos[5] = {};
  bool todos = false;  // m is every lane there is (the ones past the last vertex may be written: nobody reads them)
  bool hay_escritos = false;  // something in `escritos`

  Maquina(const ProgramaExport& programa, EntornoExport& entorno,
          std::span<const std::pair<uint32_t, uint32_t>> f)
      : p(programa), e(entorno), flujos(f), r(entorno.registros) {
    v[kRanuraCero] = V{};
    v[kRanuraUno] = Todos(1.0f);
    std::memset(static_cast<void*>(eA), 0, sizeof(V) * (kRanuraPosicion - kRanuraEA));
    for (size_t i = 0; i < p.constantes.size(); ++i) {
      const ConstanteUsada c = p.constantes[i];
      uint32_t b = r[kRegConstantesVs + c.indice * 4 + c.comp];
      if (!(b & 0x7F800000)) b &= 0x80000000;  // no denormals
      if (c.absoluta) b &= 0x7FFFFFFF;
      if (c.negada) b ^= 0x80000000;
      v[kRanuraConstantes + i] = Todos(std::bit_cast<float>(b));
    }
  }

  void Alu(uint32_t desde, uint32_t hasta);

  static I Elige4(I m, I a, I b) { return (a & m) | (b & ~m); }

  void Direccion(const V& x, float mas) {
    for (uint32_t i = 0; i < N; ++i) {
      if (m[i]) a0[i] = int32_t(std::floor(std::min(std::max(x[i], -256.0f), 255.0f) + mas));
    }
  }

  void Guarda(uint32_t dest, uint32_t swizzle, I m, const V* v) {
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t w = (swizzle >> (c * 3)) & 7;
      if (w == 7) continue;  // kept
      const V nuevo = w < 4 ? SinDenormales(v[w]) : Todos(w == 5 ? 1.0f : 0.0f);
      reg[dest][c] = todos ? nuevo : Elige(m, nuevo, reg[dest][c]);
    }
  }

  void Vertice(const Instruccion& i, I m) {
    const uc::VertexFetchInstruction f = reinterpret_cast<const uc::FetchInstruction*>(i.palabras)->GetVertexFetch();
    const uint32_t d0 = r[kRegFetch + i.fetch * 2], d1 = r[kRegFetch + i.fetch * 2 + 1];
    const uint32_t base = (d0 & 0x1FFFFFFC) >> 2, fin = base + ((d1 >> 2) & 0xFFFFFF);
    if (!i.mini) {
      const V x = Suelo(reg[f.GetSrcReg()][f.GetSrcSwizzle() & 3] + (f.IsIndexRounded() ? 0.5f : 0.0f));
      for (uint32_t l = 0; l < N; ++l) {
        if (m[l]) dir[l] = uint32_t(int32_t(std::min(std::max(x[l], -2.0e9f), 2.0e9f))) * i.zancada + base;
      }
    }
    uint32_t usados = 0;
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t w = (f.GetDestSwizzle() >> (3 * c)) & 7;
      if (w < 4) usados |= 1u << w;
    }
    V v[4] = {};
    const auto formato = f.GetDataFormat();
    const uint32_t dw = xe::GetVertexFormatNeededWords(formato, usados);
    U d[4] = {};
    const uint32_t techo = e.bytes_memoria >> 2;
    const bool valida = (d0 & 3) == uint32_t(xe::FetchConstantType::kVertex);
    // Four dwords a lane at once when every lane's lie inside the buffer; a lane outside m reads its first ones.
    const uint32_t limite = std::min(fin, techo);
    bool juntos = valida && base + 4 <= limite;
    if (juntos) {
      const U en = (dir + uint32_t(f.GetOffset())) & U(m);
      juntos = !Alguno(m & (I(en < base) | I(en > limite - 4)));
      if (juntos) {
        const U de = en | (~U(m) & base);
        for (uint32_t k = 0; k < N / 4; ++k) {
          const auto carga = [&](uint32_t l) {
            return vreinterpretq_u32_u8(vld1q_u8(e.memoria + size_t(de.q[k][l]) * 4));
          };
          const uint32x4_t a = carga(0), b = carga(1), c = carga(2), g = carga(3);
          const uint64x2_t ab0 = vreinterpretq_u64_u32(vtrn1q_u32(a, b)), ab1 = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
          const uint64x2_t cg0 = vreinterpretq_u64_u32(vtrn1q_u32(c, g)), cg1 = vreinterpretq_u64_u32(vtrn2q_u32(c, g));
          d[0].q[k] = U::Q(vtrn1q_u64(ab0, cg0));
          d[1].q[k] = U::Q(vtrn1q_u64(ab1, cg1));
          d[2].q[k] = U::Q(vtrn2q_u64(ab0, cg0));
          d[3].q[k] = U::Q(vtrn2q_u64(ab1, cg1));
        }
      }
    }
    for (uint32_t n = 0; n < 4 && valida; ++n) {
      if (!((dw >> n) & 1)) continue;
      for (uint32_t l = 0; l < N && !juntos; ++l) {
        const uint32_t en = uint32_t(int32_t(dir[l]) + f.GetOffset()) + n;
        if (m[l] && en >= base && en < fin && en < techo) std::memcpy(&d[n][l], e.memoria + size_t(en) * 4, 4);
      }
      const uint32_t orden = d1 & 3;
      const U x = d[n];
      d[n] = orden == 1   ? ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu)
             : orden == 2 ? (x << 24) | ((x & 0xFF00u) << 8) | ((x >> 8) & 0xFF00u) | (x >> 24)
             : orden == 3 ? (x << 16) | (x >> 16)
                          : x;
    }
    const bool signo = f.IsSigned(), norma = f.IsNormalized();
    const bool sin_cero = f.GetSignedRFMode() == xe::SignedRepeatingFractionMode::kNoZero;
    const auto campo = [&](uint32_t c, const U& w, uint32_t pos, uint32_t ancho) {
      if (signo) {
        const V x = AFloat(I(w << (32 - ancho - pos)) >> int32_t(32 - ancho));
        const float maximo = float((1u << (ancho - 1)) - 1);
        v[c] = !norma     ? x
               : sin_cero ? (x + 0.5f) * 2.0f / float((1u << ancho) - 1)
                          : Elige(x / maximo > -1.0f, x / maximo, Todos(-1.0f));
      } else {
        const V x = AFloat((w >> pos) & ((1u << ancho) - 1));
        v[c] = norma ? x / float((1u << ancho) - 1) : x;
      }
    };
    const auto medio = [&](uint32_t c, const U& w, uint32_t pos) {
      const U h = w >> pos;  // as HalfToFloat: no infinities, and no denormals
      const U a = (h & 0x7FFFu) << 13;
      v[c] = V(((h & 0x8000u) << 16) | ((a + (112u << 23)) & U((h & 0x7C00u) != 0u)));
    };
    using F = xe::VertexFormat;
    switch (formato) {
      case F::k_8_8_8_8:
        for (uint32_t c = 0; c < 4; ++c) campo(c, d[0], c * 8, 8);
        break;
      case F::k_2_10_10_10:
        for (uint32_t c = 0; c < 4; ++c) campo(c, d[0], c * 10, c == 3 ? 2 : 10);
        break;
      case F::k_10_11_11: campo(0, d[0], 0, 11); campo(1, d[0], 11, 11); campo(2, d[0], 22, 10); break;
      case F::k_11_11_10: campo(0, d[0], 0, 10); campo(1, d[0], 10, 11); campo(2, d[0], 21, 11); break;
      case F::k_16_16_16_16: campo(2, d[1], 0, 16); campo(3, d[1], 16, 16); [[fallthrough]];
      case F::k_16_16: campo(0, d[0], 0, 16); campo(1, d[0], 16, 16); break;
      case F::k_16_16_16_16_FLOAT: medio(2, d[1], 0); medio(3, d[1], 16); [[fallthrough]];
      case F::k_16_16_FLOAT: medio(0, d[0], 0); medio(1, d[0], 16); break;
      case F::k_32:
      case F::k_32_32:
      case F::k_32_32_32_32:
        for (uint32_t c = 0; c < 4; ++c) {
          v[c] = signo ? AFloat(I(d[c])) : AFloat(d[c]);
          if (norma) {
            v[c] = !signo ? v[c] / 4294967295.0f : sin_cero ? (v[c] + 0.5f) / 2147483647.5f : v[c] / 2147483647.0f;
          }
        }
        break;
      default:  // 32-bit floats
        for (uint32_t c = 0; c < 4; ++c) v[c] = V(d[c]);
        break;
    }
    if (f.GetExpAdjust()) {
      const float por = std::ldexp(1.0f, f.GetExpAdjust());
      for (V& c : v) c = c * por;
    }
    Guarda(f.GetDest(), f.GetDestSwizzle(), m, v);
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
    Guarda(f.GetDest(), f.GetDestSwizzle(), m, v);
  }

  // What was written to eM0-eM4 since the last alloc, for the lanes in m.
  void Descarga(I m) {
    if (!hay_escritos) return;
    I hay = {};
    for (const I& w : escritos) hay |= w;
    hay &= m;
    if (!Alguno(hay)) return;
    // Packed register by register, written vertex by vertex.
    ExportCarriles x[5];
    uint32_t cuales = 0;
    for (uint32_t n = 0; n < 5; ++n) {
      x[n].si = escritos[n] & m;
      if (!Alguno(x[n].si)) continue;
      escritos[n] &= ~m;
      cuales |= 1u << n;
      if (EmpaquetarCarriles(eA, eM + n * 4, n, x[n])) continue;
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

  void Corre(uint32_t primero, uint32_t cuantos) {
    const uint32_t fin = uint32_t(p.flujo.size());
    std::memset(static_cast<void*>(reg), 0, sizeof(V) * 4 * p.registros);
    std::memset(static_cast<void*>(posicion), 0, sizeof(V) * 4);
    I vivas;  // the lanes that have not ended
    for (uint32_t l = 0; l < N; ++l) {
      reg[0][0][l] = float(int32_t(primero + l));
      vivas[l] = l < cuantos ? -1 : 0;
    }
    const I vivos = vivas;
    // While the lanes go together their place is `comun`; `pc` holds each one's only after they part, until they meet.
    bool juntas = true;
    uint32_t comun = 0;
    const auto booleano = [&](uint32_t n) { return ((r[kRegBooleanos + (n >> 5)] >> (n & 31)) & 1) != 0; };
    for (uint32_t pasos = 0; pasos < 65536; ++pasos) {
      uint32_t aqui = comun;
      I m = vivas;
      if (!juntas) {
        const auto menor = [](const U& u) {
          return vminvq_u32(vminq_u32(vminq_u32(u.q[0], u.q[1]), vminq_u32(u.q[2], u.q[3])));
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
            const bool todas = !Alguno(vivos & ~si);
            for (uint32_t n = f.desde; n < f.hasta; ++n) {
              const Tramo& t = p.tramos[n];
              this->m = si;
              todos = todas;
              if (t.predicado) {
                this->m = t.predicado == 1 ? si & pred : si & ~pred;
                if (!Alguno(this->m)) continue;
                todos = todas && !Alguno(vivos & ~this->m);
              }
              if (t.clase == Instruccion::kAlu) {
                Alu(t.desde, t.hasta);
              } else if (t.clase == Instruccion::kVertice) {
                Vertice(p.codigo[t.desde], this->m);
              } else {
                Textura(p.codigo[t.desde], this->m);
              }
            }
          }
          if (f.fin) {
            vivas &= ~si;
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
          vueltas[f.bucle] = vueltas[f.bucle] & ~U(m);
          if ((r[kRegBooleanos + 8 + f.bucle] & 0xFF) == 0) va(m, f.destino);
          break;
        case uc::ControlFlowOpcode::kLoopEnd: {
          vueltas[f.bucle] = vueltas[f.bucle] + (U(m) & 1u);
          I otra = m & I(vueltas[f.bucle] < (r[kRegBooleanos + 8 + f.bucle] & 0xFF));
          if (f.condicion == 2) otra &= ~si;  // a predicated break
          va(otra, f.destino);
          aL = Elige4(m, (aL + (int32_t(r[kRegBooleanos + 8 + f.bucle] << 8) >> 24)) & otra, aL);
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

}  // namespace

namespace {

// The micro-operations. Each reads all its operands before it writes, and writes where m, or everywhere (kTodos).
using Q = V::Q;
using QI = I::Q;
inline Q QUno(QI c) { return Q(c & QI(vdupq_n_f32(1.0f))); }
inline Q QElige(QI c, Q a, Q b) { return vbslq_f32(uint32x4_t(c), a, b); }
inline Q QMul(Q a, Q b) { return Q(QI(a * b) & (a != 0.0f) & (b != 0.0f)); }
inline Q QTodos(float f) { return vdupq_n_f32(f); }
inline Q QLimita(Q v, float en_infinito) {
  v = QElige(v == INFINITY, QTodos(en_infinito), v);
  return QElige(v == -INFINITY, QTodos(-en_infinito), v);
}
inline Q QAbs(Q v) { return vabsq_f32(v); }
inline Q QMayor(Q a, Q b) { return QElige(a >= b, a, b); }

typedef void (*Hace)(Maquina&, const Micro&);

template <bool kTodos>
inline void Escribe(Maquina& q, V& d, const V& s) {
  for (uint32_t k = 0; k < N / 4; ++k) d.q[k] = kTodos ? s.q[k] : QElige(q.m.q[k], s.q[k], d.q[k]);
}
// f(a, b, c, e) of each quarter
template <bool kTodos, uint32_t kFuentes, class F>
inline void Cuartos(Maquina& q, const Micro& o, F f) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) {
    s.q[k] = f(q.v[o.s[0]].q[k], kFuentes > 1 ? q.v[o.s[1]].q[k] : Q{}, kFuentes > 2 ? q.v[o.s[2]].q[k] : Q{},
               kFuentes > 3 ? q.v[o.s[3]].q[k] : Q{});
  }
  Escribe<kTodos>(q, q.v[o.d], s);
}
// f(operands, condition&) -> result; the condition goes to the predicate
template <bool kTodos, uint32_t kFuentes, class F>
inline void ConPredicado(Maquina& q, const Micro& o, F f) {
  V s, c;
  for (uint32_t k = 0; k < N / 4; ++k) {
    QI si;
    s.q[k] = f(q.v[o.s[0]].q[k], kFuentes > 1 ? q.v[o.s[1]].q[k] : Q{}, kFuentes > 2 ? q.v[o.s[2]].q[k] : Q{},
               kFuentes > 3 ? q.v[o.s[3]].q[k] : Q{}, si);
    c.q[k] = Q(si);
  }
  Escribe<kTodos>(q, q.v[kRanuraPred], c);
  Escribe<kTodos>(q, q.v[o.d], s);
}

template <bool kTodos, Op kOp>
void HazUna(Maquina& q, const Micro& o) {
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
  if constexpr (kOp == Op::kConstanteA0 || kOp == Op::kConstanteAL) {
    V s;
    for (uint32_t i = 0; i < N; ++i) {
      const int32_t n = int32_t(o.s[0] >> 2) + (kOp == Op::kConstanteA0 ? q.a0 : q.aL)[i];
      s[i] = n >= 0 && n < 256 ? std::bit_cast<float>(q.r[kRegConstantesVs + uint32_t(n) * 4 + (o.s[0] & 3)]) : 0.0f;
    }
    Escribe<kTodos>(q, q.v[o.d], SinDenormales(s));
  }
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
    q.hay_escritos = true;
  }
}

template <bool kTodos, size_t... kN>
constexpr std::array<Hace, sizeof...(kN)> TablaDe(std::index_sequence<kN...>) {
  return {&HazUna<kTodos, Op(kN)>...};
}
constexpr auto kEnTodos = TablaDe<true>(std::make_index_sequence<size_t(Op::kCuantas)>());
constexpr auto kConMascara = TablaDe<false>(std::make_index_sequence<size_t(Op::kCuantas)>());

void Maquina::Alu(uint32_t desde, uint32_t hasta) {
  const Hace* tabla = todos ? kEnTodos.data() : kConMascara.data();
  const Micro* const fin = p.micro.data() + hasta;
  for (const Micro* o = p.micro.data() + desde; o != fin; ++o) tabla[size_t(o->op)](*this, *o);
}

}  // namespace

void EjecutarExport(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
                    std::span<const std::pair<uint32_t, uint32_t>> flujos) {
  const SinDenormalesEnLaCpu modo;
  Maquina m(programa, entorno, flujos);
  for (uint32_t i = 0; i < cuenta; i += N) {
    m.v[kRanuraPs] = V{};
    m.pred = m.a0 = m.aL = I{};
    m.Corre(primero + i, std::min(N, cuenta - i));
  }
}

// ---- Texture tables

bool PrepararTexturaCpu(const uint32_t* f, const uint8_t* memoria, uint32_t bytes_memoria, TexturaCpu& t,
                        const char*& motivo) {
  const auto no = [&](const char* por) {
    motivo = por;
    return false;
  };
  if ((f[0] & 0x3) != uint32_t(xe::FetchConstantType::kTexture) ||
      ((f[5] >> 9) & 0x3) != uint32_t(xe::DataDimension::k2DOrStacked) || (f[2] >> 26) || (f[3] & 0x1)) {
    return no("no es una textura 2D normalizada");
  }
  t = {};
  t.formato = f[1] & 0x3F;
  switch (t.formato) {
    case 2: case 8:
      t.bytes = 1;
      break;
    case 10: case 24: case 27: case 30:
      t.bytes = 2;
      break;
    case 6: case 7: case 50: case 54: case 25: case 28: case 31: case 36:
      t.bytes = 4;
      break;
    case 26: case 29: case 32: case 37:
      t.bytes = 8;
      break;
    case 38:
      t.bytes = 16;
      break;
    default:
      return no("formato de textura");
  }
  t.signos = (f[0] >> 2) & 0xFF;
  if (t.signos & (t.signos >> 1) & 0x55) {
    return no("textura con gamma");
  }
  t.ancho = (f[2] & 0x1FFF) + 1;
  t.alto = ((f[2] >> 13) & 0x1FFF) + 1;
  t.mosaico = f[0] >> 31;
  t.pitch = std::max(((f[0] >> 22) & 0x1FF) << 5, (t.ancho + 31) & ~31u);
  t.fila_bytes = (t.pitch * t.bytes + 255) & ~255u;
  t.orden = (f[1] >> 6) & 0x3;
  // A texture of up to 16 texels on a side lives in its packed mip tail.
  if (((f[5] >> 11) & 0x1) && std::min(t.ancho, t.alto) <= 16) {
    DesplazamientoEmpaquetado(t.ancho, t.alto, 1, 0, t.x0, t.y0);
  }
  const uint32_t base = f[1] & 0x1FFFF000;
  const uint32_t filas = (t.y0 + t.alto + 31) & ~31u;
  if (uint64_t(base) + uint64_t(filas) * std::max(t.fila_bytes, t.pitch * t.bytes) + 0x1000 > bytes_memoria) {
    return no("textura fuera de la memoria");
  }
  t.datos = memoria + base;
  t.swizzle = (f[3] >> 1) & 0xFFF;
  t.escala = std::ldexp(1.0f, int32_t(f[3] << 13) >> 26);
  t.lineal = ((f[3] >> 19) & 0x3) == 1;
  t.modo_x = (f[0] >> 10) & 0x7;
  t.modo_y = (f[0] >> 13) & 0x7;
  t.borde = (f[5] & 0x3) == 1 ? 1.0f : 0.0f;
  return true;
}

namespace {

// The texel a coordinate falls on after the clamp mode, or -1 for the border (SamplerDe's modes).
int32_t Direccion1D(int32_t x, int32_t n, uint32_t modo) {
  switch (modo) {
    case 0:
      x %= n;
      return x < 0 ? x + n : x;
    case 1: {
      x %= 2 * n;
      if (x < 0) x += 2 * n;
      return x < n ? x : 2 * n - 1 - x;
    }
    case 2: case 4:
      return std::clamp(x, 0, n - 1);
    case 6:
      return x < 0 || x >= n ? -1 : x;
    default:
      return std::min(x < 0 ? -1 - x : x, n - 1);
  }
}

void Texel(const TexturaCpu& t, int32_t x, int32_t y, float* v) {
  x = Direccion1D(x, int32_t(t.ancho), t.modo_x);
  y = Direccion1D(y, int32_t(t.alto), t.modo_y);
  if (x < 0 || y < 0) {
    v[0] = v[1] = v[2] = v[3] = t.borde;
    return;
  }
  x += int32_t(t.x0);
  y += int32_t(t.y0);
  const uint32_t en = t.mosaico
                          ? uint32_t(DesplazamientoMosaico2D(x, y, t.pitch, uint32_t(std::countr_zero(t.bytes))))
                          : uint32_t(y) * t.fila_bytes + uint32_t(x) * t.bytes;
  uint8_t b[16] = {};
  const uint32_t vuelta = t.orden == 1 ? 1 : t.orden == 2 ? 3 : t.orden == 3 ? 2 : 0;
  for (uint32_t i = 0; i < t.bytes; ++i) b[i] = t.datos[(en + i) ^ vuelta];
  uint32_t n = 0;  // components
  const auto entero = [&](uint32_t bits, uint32_t crudo) {
    const uint32_t signo = (t.signos >> (n * 2)) & 0x3;
    const float maximo = float((1u << bits) - 1);
    v[n++] = signo == 1   ? std::max(float(int32_t(crudo << (32 - bits)) >> (32 - bits)) / float((1u << (bits - 1)) - 1), -1.0f)
             : signo == 2 ? float(crudo) / maximo * 2.0f - 1.0f
                          : float(crudo) / maximo;
  };
  const auto w16 = [&](uint32_t i) { return uint16_t(b[i * 2] | b[i * 2 + 1] << 8); };
  switch (t.formato) {
    case 2: case 8: case 10: case 6: case 50:
      while (n < t.bytes) entero(8, b[n]);
      break;
    case 7: case 54: {
      uint32_t p;
      std::memcpy(&p, b, 4);
      while (n < 3) entero(10, (p >> (n * 10)) & 0x3FF);
      entero(2, p >> 30);
      break;
    }
    case 24: case 25: case 26:
      while (n < t.bytes / 2) entero(16, w16(n));
      break;
    case 36: case 37: case 38:
      n = t.bytes / 4;
      std::memcpy(v, b, t.bytes);
      break;
    default:  // 16-bit floats
      for (; n < t.bytes / 2; ++n) v[n] = rex::xenos::HalfToFloat(w16(n));
      break;
  }
  for (; n < 4; ++n) v[n] = v[n - 1];  // as FormatoDe's host swizzles: RRRR, RGGG
}

}  // namespace

void MuestrearTexturaCpu(const TexturaCpu& t, float u, float v, float* rgba) {
  if (!t.datos) {
    rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0.0f;
    return;
  }
  const auto cerca = [](float f) { return f > -1.0e6f && f < 1.0e6f ? f : 0.0f; };  // NaN too
  const float x = cerca(u * float(t.ancho)), y = cerca(v * float(t.alto));
  float s[4];
  if (t.lineal) {
    const float fx = std::floor(x - 0.5f), fy = std::floor(y - 0.5f), px = x - 0.5f - fx, py = y - 0.5f - fy;
    float q[4][4];
    for (int32_t i = 0; i < 4; ++i) Texel(t, int32_t(fx) + (i & 1), int32_t(fy) + (i >> 1), q[i]);
    for (uint32_t c = 0; c < 4; ++c) {
      const float arriba = q[0][c] + (q[1][c] - q[0][c]) * px, abajo = q[2][c] + (q[3][c] - q[2][c]) * px;
      s[c] = arriba + (abajo - arriba) * py;
    }
  } else {
    Texel(t, int32_t(std::floor(x)), int32_t(std::floor(y)), s);
  }
  for (uint32_t c = 0; c < 4; ++c) {
    const uint32_t w = (t.swizzle >> (c * 3)) & 0x7;
    rgba[c] = w < 4 ? s[w] * t.escala : w == 5 ? 1.0f : 0.0f;
  }
}

}  // namespace rex::x360
