// See export_cpu.h.
#include <rex/x360/deko/export_cpu.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <utility>

#ifndef REX_X360_EXPORT_SOLO_OPERACIONES  // export_compilador.cpp takes only the decoder, on any computer
#include <arm_neon.h>
#endif
#include <xxhash.h>

#include <rex/xenos/ucode.h>
#include <rex/x360/deko/export_crudo.h>
#include <rex/x360/xenos.h>

// Built with -ffp-contract=off, as the whole SDK: the Xenos multiply-add is not fused.

namespace rex::x360 {
namespace {

namespace uc = rex::xenos::ucode;
namespace xe = rex::xenos;

#ifndef REX_X360_EXPORT_SOLO_OPERACIONES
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
#endif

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
struct alignas(16) Micro {
  Op op;
  uint8_t extra = 0;  // kModifica: 1 absolute, 2 negated; kEscrito: which eM
  uint16_t d = kRanuraNada, s[4] = {kRanuraCero, kRanuraCero, kRanuraCero, kRanuraCero};
  uint16_t cuantas = 1;  // this one and the ones after it of the same operation: one jump for all of them
};
constexpr int kCompiledFormat = 4;  // of what export_compilador.cpp writes: raised when a file made before no longer fits
struct ConstanteUsada {
  uint8_t indice, comp;
  bool absoluta, negada;
};
// Consecutive instructions run under the same mask: ALU micro-operations, one fetch, or the exports before an alloc.
struct Tramo {
  uint8_t clase = 0, predicado = 0;
  uint32_t desde = 0, hasta = 0;  // in ProgramaExport::micro, or `desde` in codigo
};
// Where a fetch's result goes: slot `en` takes component `de` (4: zero, 5: one).
struct Destinos {
  uint8_t cuantos = 0, de[4] = {};
  uint16_t en[4] = {};
  Destinos() = default;
  Destinos(uint32_t registro, uint32_t swizzle) {
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t w = (swizzle >> (c * 3)) & 7;
      if (w == 7) continue;  // kept
      de[cuantos] = uint8_t(w < 4 ? w : w == 5 ? 5 : 4);
      en[cuantos++] = uint16_t(kRanuraRegistros + registro * 4 + c);
    }
  }
};
// A vertex fetch, decoded.
struct CargaVertice {
  xe::VertexFormat formato{};
  int32_t desplazamiento = 0;
  float escala = 1.0f;
  uint16_t origen = 0;  // the slot of its index
  uint8_t dwords = 0, palabras = 0;  // the dwords it needs, a bit each, and up to the last of them
  bool plana = false;  // 32-bit floats as they are
  bool redondea = false, signo = false, norma = false, sin_cero = false;
};
struct Instruccion {
  enum Clase : uint8_t { kAlu, kVertice, kTextura, kFlush } clase = kAlu;
  uint8_t predicado = 0;  // 1: where it is true, 2: where it is false
  // ALU
  uc::AluVectorOpcode vop{};
  uc::AluScalarOpcode sop{};
  bool con_vector = false, exporta = false, satura_v = false, satura_s = false;
  uint8_t usados[3] = {}, n_escalar = 0;
  uint8_t masc_v = 0, masc_s = 0, masc_0 = 0, masc_1 = 0, dest_v = 0, dest_s = 0;
  Fuente v[3], s[2];  // s: component 0 of each
  // Fetches
  uint32_t palabras[3] = {};      // the texture fetch
  CargaVertice carga;
  Destinos destinos;
  uint8_t fetch = 0, zancada = 0;  // the full fetch's constant and stride
  // Of the first of several vertex fetches in a row of the same vertex: how many, and the dwords of it they read.
  uint8_t group = 0, group_from = 0, group_dwords = 0;
  bool mini = false;
};
constexpr uint32_t kLongestVertex = 64;  // dwords read by a group of fetches
// A float constant read by number, as it is: where each component goes in Maquina::constants.
struct PlainConstant {
  uint16_t registro = 0, place[4] = {};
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
  std::array<std::vector<std::pair<uint16_t, uint16_t>>, 4> sitios;  // their slots and registers: 1 absolute, 2 negated
  std::vector<PlainConstant> plain;  // sitios[0], a register at a time
  std::vector<uint16_t> spread;  // the constants a compiled program also wants in every lane: see Maquina::constants
  uint32_t texturas = 0;
  std::array<uint32_t, 3> vertices{};
  uint32_t registros = 1;
  uint64_t huella = 0;      // of its operations
  int32_t compilado = -1;  // its place among the compiled ones
  bool ages = false;   // Halo 3's particle step: see IdleState
  // Of a compiled program: which of its functions ran lately (a bit each), and the memory they and its tables take.
  // Only the thread that runs the draws touches it.
  struct Footprint {
    std::vector<uint64_t> used;
    std::vector<std::pair<const uint8_t*, uint32_t>> lines;  // from a cache line, how many
    uint32_t draws = 0;
  };
  mutable Footprint footprint;
};

// del_disco: the vertex fetches have no format yet (the title fills them in); any will do to know the operations.
std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> mc, const char*& motivo, bool del_disco);

namespace {
// Halo 3's particle step, by its microcode: every frame it goes over the whole pool, 32 dwords a particle, adds to the age
// and the position of those with life left (dword 4 above 0) and writes all of them back where they were.
constexpr uint64_t kParticleStep = 0x6A7D5E46BA03F4F9ull;
void Bajar(ProgramaExport& p);
void JoinSteps(ProgramaExport& p);
void GroupFetches(ProgramaExport& p);
uint64_t Huella(const ProgramaExport& p);
int32_t Compilado(uint64_t huella);  // its place among the compiled ones, or -1
}

uint32_t TexturasDe(const ProgramaExport& p) { return p.texturas; }
const std::array<uint32_t, 3>& VerticesDe(const ProgramaExport& p) { return p.vertices; }

bool EscribeMemoria(std::span<const uint32_t> mc) {
  uint32_t cf_max = UINT32_MAX;  // the first instruction ends the control flow
  for (uint32_t c = 0; c < cf_max; ++c) {
    const uint32_t par = 3 * (c >> 1);
    if (par + 3 > mc.size()) {
      return false;
    }
    uc::ControlFlowInstruction cf;
    cf.dword_0 = (c & 1) ? (mc[par + 1] >> 16) | (mc[par + 2] << 16) : mc[par];
    cf.dword_1 = (c & 1) ? mc[par + 2] >> 16 : mc[par + 1] & 0xFFFF;
    if (cf.GetOpcode() == uc::ControlFlowOpcode::kAlloc) {
      if (reinterpret_cast<const uc::ControlFlowAllocInstruction*>(&cf)->GetAllocType() == uc::AllocType::kMemory) {
        return true;
      }
    } else if (uc::IsControlFlowOpcodeExec(cf.GetOpcode())) {
      cf_max = std::min(cf_max, reinterpret_cast<const uc::ControlFlowExecInstruction*>(&cf)->GetAddress() * 2);
    }
  }
  return false;
}

std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> mc, const char*& motivo) {
  return CompilarExport(mc, motivo, false);
}

std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> mc, const char*& motivo, bool del_disco) {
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
              const auto formato = del_disco ? xe::VertexFormat::k_32_32_32_32_FLOAT : vf.GetDataFormat();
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
              if (!xe::GetVertexFormatNeededWords(formato, 0xF)) {
                return no("formato de vertices que no existe");
              }
              CargaVertice& cv = i.carga;
              cv.formato = formato;
              cv.desplazamiento = vf.GetOffset();
              cv.escala = std::ldexp(1.0f, vf.GetExpAdjust());
              cv.origen = uint16_t(kRanuraRegistros + vf.GetSrcReg() * 4 + (vf.GetSrcSwizzle() & 3));
              i.destinos = Destinos(vf.GetDest(), vf.GetDestSwizzle());
              uint32_t usados = 0;
              for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t w = (vf.GetDestSwizzle() >> (3 * c)) & 7;
                if (w < 4) usados |= 1u << w;
              }
              cv.dwords = uint8_t(xe::GetVertexFormatNeededWords(cv.formato, usados));
              cv.palabras = uint8_t(std::bit_width(uint32_t(cv.dwords)));
              cv.plana = cv.escala == 1.0f && (cv.formato == xe::VertexFormat::k_32_FLOAT || cv.formato == xe::VertexFormat::k_32_32_FLOAT ||
                                               cv.formato == xe::VertexFormat::k_32_32_32_FLOAT ||
                                               cv.formato == xe::VertexFormat::k_32_32_32_32_FLOAT);
              cv.redondea = vf.IsIndexRounded();
              cv.signo = vf.IsSigned();
              cv.norma = vf.IsNormalized();
              cv.sin_cero = vf.GetSignedRFMode() == xe::SignedRepeatingFractionMode::kNoZero;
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
              i.destinos = Destinos(tf.GetDest(), tf.GetDestSwizzle());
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
  JoinSteps(*p);
  Bajar(*p);
  p->huella = Huella(*p);
  p->compilado = Compilado(p->huella);
  p->ages = XXH3_64bits(mc.data(), mc.size_bytes()) == kParticleStep;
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

  // Whether the exec n always runs right after the one before it, in the same lanes: no one jumps to it.
  bool Follows(size_t n) const {
    const auto always = [](const Flujo& f) { return uc::ControlFlowOpcode(f.op) == uc::ControlFlowOpcode::kExec && !f.condicion; };
    return n && always(p.flujo[n]) && always(p.flujo[n - 1]) && !p.flujo[n - 1].fin &&
           std::none_of(p.flujo.begin(), p.flujo.end(), [n](const Flujo& f) {
             const auto op = uc::ControlFlowOpcode(f.op);
             return f.destino == n && (op == uc::ControlFlowOpcode::kCondJmp || op == uc::ControlFlowOpcode::kLoopStart ||
                                       op == uc::ControlFlowOpcode::kLoopEnd);
           });
  }

  void Todo() {
    size_t leads = 0;  // the exec that takes the runs of the ones that follow it: an exec has six instructions at most
    bool sigue = false;  // the next instruction may join the last run
    for (size_t k = 0; k < p.flujo.size(); ++k) {
      Flujo& f = p.flujo[k];
      if (uc::ControlFlowOpcode(f.op) != uc::ControlFlowOpcode::kExec) continue;
      const bool follows = Follows(k);
      if (!follows) {
        leads = k;
        sigue = false;
      }
      const uint32_t primero = uint32_t(p.tramos.size());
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
      f.desde = uint16_t(follows ? p.tramos.size() : primero);
      f.hasta = uint16_t(p.tramos.size());
      p.flujo[leads].hasta = f.hasta;
    }
    for (const Tramo& t : p.tramos) {
      if (t.clase != Instruccion::kAlu) continue;
      for (uint32_t n = t.hasta - 1; n > t.desde; --n) {
        if (p.micro[n].op == p.micro[n - 1].op) p.micro[n - 1].cuantas = uint16_t(p.micro[n].cuantas + 1);
      }
    }
    for (const Micro& m : p.micro) {  // the operations on all the lanes together read v (export_compilador.cpp, Aparte)
      if ((m.op == Op::kDireccionRedondeo || m.op == Op::kDireccionSuelo) && m.s[0] >= kRanuraConstantes) {
        p.spread.push_back(m.s[0]);
      }
    }
    for (size_t n = 0; n < p.constantes.size(); ++n) {
      const ConstanteUsada& c = p.constantes[n];
      p.sitios[(c.absoluta ? 1 : 0) | (c.negada ? 2 : 0)].push_back(
          {uint16_t(kRanuraConstantes + n), uint16_t(kRegConstantesVs + c.indice * 4 + c.comp)});
    }
  }
};

void Bajar(ProgramaExport& p) {
  Bajador{p}.Todo();
  for (const auto& [ranura, registro] : p.sitios[0]) {
    const uint16_t de = registro & ~3;
    auto en = std::find_if(p.plain.begin(), p.plain.end(), [&](const PlainConstant& c) { return c.registro == de; });
    if (en == p.plain.end()) {
      constexpr uint16_t kNobody = kRanuras - kRanuraConstantes;
      en = p.plain.insert(en, {de, {kNobody, kNobody, kNobody, kNobody}});
    }
    en->place[registro & 3] = uint16_t(ranura - kRanuraConstantes);
  }
  GroupFetches(p);
}

// Finds the vertex fetches in a row that read the same vertex: Halo 3's particles take their 20 dwords in 11 fetches.
void GroupFetches(ProgramaExport& p) {
  for (const Flujo& step : p.flujo) {
    for (uint32_t n = step.desde; n < step.hasta; ++n) {
      if (p.tramos[n].clase != Instruccion::kVertice) continue;
      Instruccion& first = p.codigo[p.tramos[n].desde];
      if (first.mini) continue;
      int32_t from = INT32_MAX, to = 0;
      bool moved = false;  // the index was written over
      uint32_t count = 0;
      for (uint32_t k = n; k < step.hasta && !moved; ++k) {
        const Tramo& t = p.tramos[k];
        if (t.clase != Instruccion::kVertice || t.predicado != p.tramos[n].predicado || t.desde != p.tramos[n].desde + count) break;
        const Instruccion& i = p.codigo[t.desde];
        if (i.fetch != first.fetch || i.zancada != first.zancada || i.carga.desplazamiento < 0 ||
            (!i.mini && (i.carga.origen != first.carga.origen || i.carga.redondea != first.carga.redondea))) {
          break;
        }
        const int32_t a = std::min(from, i.carga.desplazamiento), b = std::max(to, i.carga.desplazamiento + i.carga.palabras);
        if (b - a > int32_t(kLongestVertex) || a > 255) break;
        from = a, to = b;
        ++count;
        for (uint32_t c = 0; c < i.destinos.cuantos; ++c) moved |= i.destinos.en[c] == first.carga.origen;
      }
      if (count > 1 && to - from >= 4) {
        first.group = uint8_t(count);
        first.group_from = uint8_t(from);
        first.group_dwords = uint8_t(to - from);
      }
      if (count > 1) n += count - 1;
    }
  }
}

// Joins the steps of the control flow that always run one after the other, so that their operations fall in the same few
// runs: a run keeps its values in registers, and every step and every run costs the same for one point as for sixteen.
// Halo 3's particle update has 180 steps and 211 runs, for draws of some 14 points.
void JoinSteps(ProgramaExport& p) {
  using Cf = uc::ControlFlowOpcode;
  const size_t count = p.flujo.size();
  std::vector<bool> target(count + 1);
  for (const Flujo& f : p.flujo) {
    const auto op = Cf(f.op);
    if (op == Cf::kCondJmp || op == Cf::kLoopStart || op == Cf::kLoopEnd) target[f.destino] = true;
  }
  std::vector<Flujo> steps;
  std::vector<Instruccion> code;
  std::vector<uint16_t> place(count + 1);  // where each step went
  bool open = false;  // the last one takes more
  for (size_t n = 0; n < count; ++n) {
    Flujo f = p.flujo[n];
    const auto op = Cf(f.op);
    const bool idle = op == Cf::kNop || op == Cf::kMarkVSFetchDone;
    if (target[n]) open = false;
    if (idle && open) {  // nobody jumps to it
      place[n] = uint16_t(steps.size() - 1);
      continue;
    }
    if (op == Cf::kExec || op == Cf::kAlloc) {
      const uint16_t from = uint16_t(code.size());
      if (op == Cf::kAlloc) {
        Instruccion flush;
        flush.clase = Instruccion::kFlush;
        code.push_back(flush);
        f = Flujo{};
        f.op = uint8_t(Cf::kExec);
      } else {
        // Every instruction asks for the predicate itself, and only lanes that have it can change it.
        const bool repeated = f.condicion == 2 && !f.fin &&
                              std::all_of(p.codigo.begin() + f.desde, p.codigo.begin() + f.hasta,
                                          [&](const Instruccion& i) { return i.predicado == (f.valor ? 1 : 2); });
        if (repeated) f.condicion = 0, f.valor = false;
        code.insert(code.end(), p.codigo.begin() + f.desde, p.codigo.begin() + f.hasta);
      }
      f.desde = from;
      f.hasta = uint16_t(code.size());
      if (open && steps.back().condicion == f.condicion && f.condicion != 2 &&
          (!f.condicion || (steps.back().booleano == f.booleano && steps.back().valor == f.valor))) {
        steps.back().hasta = f.hasta;
        steps.back().fin = f.fin;
        place[n] = uint16_t(steps.size() - 1);
      } else {
        place[n] = uint16_t(steps.size());
        steps.push_back(f);
      }
      open = !f.fin;
      continue;
    }
    place[n] = uint16_t(steps.size());
    steps.push_back(f);
    open = false;
  }
  place[count] = uint16_t(steps.size());
  for (Flujo& f : steps) f.destino = place[f.destino];
  p.flujo = std::move(steps);
  p.codigo = std::move(code);
}

// What the compiled runs depend on: the operations and the runs they are in, not the vertex fetches, which the title's
// D3D fills in with the layout of the vertices.
uint64_t Huella(const ProgramaExport& p) {
  std::vector<uint32_t> x;
  for (const Tramo& t : p.tramos) {
    x.insert(x.end(), {t.clase, t.predicado, t.clase == Instruccion::kAlu ? t.desde : 0, t.clase == Instruccion::kAlu ? t.hasta : 0});
  }
  for (const Micro& m : p.micro) {
    x.insert(x.end(), {uint32_t(m.op), m.extra, m.d, m.s[0], m.s[1], m.s[2], m.s[3]});
  }
  return XXH3_64bits(x.data(), x.size() * sizeof(uint32_t));
}

#ifndef REX_X360_EXPORT_SOLO_OPERACIONES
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

// The pool, when the particle step is set up as the game does: it reads and writes the same buffer, in the same order.
struct IdleState {
  const uint8_t* datos = nullptr;
  uint32_t particulas = 0;

  IdleState(const ProgramaExport& programa, const EntornoExport& e) {
    if (!programa.ages) return;
    const uint32_t* c = e.registros + kRegConstantesVs;
    const auto f = [c](uint32_t n, uint32_t k) { return std::bit_cast<float>(c[n * 4 + k]); };
    const uint32_t d0 = e.registros[kRegFetch + 95 * 2], d1 = e.registros[kRegFetch + 95 * 2 + 1];
    const uint32_t* flujo = c + 130 * 4;  // base in dwords, first element, format, elements
    const uint32_t base = d0 & 0x1FFFFFFC;
    if ((d0 & 3) != uint32_t(xe::FetchConstantType::kVertex) || (d1 & 3) != 2 ||
        flujo[0] != (0x40000000u | base >> 2) || flujo[1] != 0x4B000000u || (flujo[2] & 0x83F07) != (38u << 8 | 2) ||
        f(254, 0) != 0.0f || f(254, 1) != 1.0f || f(254, 3) != 8.0f || f(255, 0) != 1.0f || f(255, 1) != 2.0f ||
        f(255, 2) != 5.0f || f(255, 3) != 3.0f) {
      return;
    }
    datos = e.memoria + base;
    particulas = std::min((d1 >> 2) & 0xFFFFFF, (e.bytes_memoria - std::min(base, e.bytes_memoria)) >> 2) / 32;
  }
  // None of these has life left, their spare dword is 0 already, and the rest are numbers that go through the step's
  // registers unchanged (not denormals, infinities or NaN): it would write back what is there.
  bool Quietas(uint32_t primera, uint32_t cuantas) const {
    if (!datos || uint64_t(primera) + cuantas > particulas) return false;
    for (uint32_t i = primera; i < primera + cuantas; ++i) {
      const uint8_t* p = datos + size_t(i) * 128;
      uint32_t vida, hueco;
      std::memcpy(&vida, p + 16, 4);
      std::memcpy(&hueco, p + 60, 4);
      if (hueco || std::bit_cast<float>(__builtin_bswap32(vida)) > 0.0f) return false;
      uint32x4_t raros = vdupq_n_u32(0);
      for (const uint32_t en : {0u, 16u, 32u, 48u, 80u}) {  // what the step writes
        const uint32x4_t x = vshlq_n_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + en))), 1);  // without the sign
        const uint32x4_t normal = vcltq_u32(vsubq_u32(x, vdupq_n_u32(0x01000000)), vdupq_n_u32(0xFE000000));
        raros = vorrq_u32(raros, vbicq_u32(vtstq_u32(x, x), normal));
      }
      if (vmaxvq_u32(raros)) return false;
    }
    return true;
  }
};

namespace carriles4 {
constexpr uint32_t N = 4;
#include "export_cpu_carriles.inc"
}
namespace carriles8 {
constexpr uint32_t N = 8;
#include "export_cpu_carriles.inc"
}
#ifdef REX_X360_EXPORT_COMPILADOS
// A few slots of one quarter, for the compiled runs: the compiler keeps them in registers.
namespace carriles4 {
template <uint32_t kCuantas>
struct Cuarto {
  struct Ranuras {
    V s[kCuantas], pred;
    V& operator[](uint32_t i) { return i == kRanuraPred ? pred : s[i]; }
  } v;
  I m;
};
}
// One after another with no gaps: what a program takes of the instruction cache matters more than where each begins.
#define REX_EXPORT_RUN(which) [[gnu::section(".text.export_run." which), gnu::aligned(4)]] static
#endif
// The compiled programs run here whatever their points are: this width has the only copy of them.
#define REX_EXPORT_COMPILED_WIDTH
namespace carriles16 {
constexpr uint32_t N = 16;
#include "export_cpu_carriles.inc"
}
#undef REX_EXPORT_COMPILED_WIDTH

int32_t Compilado([[maybe_unused]] uint64_t huella) {
#ifdef REX_X360_EXPORT_COMPILADOS
  const auto& todas = carriles16::kHuellasCompiladas;
  const auto es = std::find(std::begin(todas), std::end(todas), huella);
  if (es != std::end(todas)) return int32_t(es - std::begin(todas));
#endif
  return -1;
}

}  // namespace

void PrefetchExport(const ProgramaExport& programa, const uint32_t* registros) {
  if (programa.compilado < 0) return;
  // Loads, not prefetch instructions: a CPU may drop those when many are waiting, and then the code comes from memory a
  // line at a time. The loads wait together, several at once.
  uint32_t sum = 0;
  const auto touch = [&sum](const void* from, uint32_t lines) {
    for (uint32_t n = 0; n < lines; ++n) sum += *reinterpret_cast<const volatile uint32_t*>(static_cast<const uint8_t*>(from) + n * 64);
  };
  for (const auto& [from, lines] : programa.footprint.lines) touch(from, lines);
  touch(registros + kRegConstantesVs, 64);  // the 256 float constants: most of them are read
  asm volatile("" ::"r"(sum));
}

// Most draws are of a few points: no wider than they need.
void EjecutarExport(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
                    std::span<const std::pair<uint32_t, uint32_t>> flujos) {
  const SinDenormalesEnLaCpu modo;
  (programa.compilado >= 0 ? carriles16::Ejecuta
   : cuenta <= 4           ? carriles4::Ejecuta
   : cuenta <= 8           ? carriles8::Ejecuta
                           : carriles16::Ejecuta)(programa, entorno, primero, cuenta, flujos);
}
#else
int32_t Compilado(uint64_t) { return -1; }
}  // namespace
#endif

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
