// See export_cpu.h.
#include <rex/x360/deko/export_cpu.h>

#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>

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
inline V Uno(const I& m) { return V(m & I(Todos(1.0f))); }  // 1.0 where m
inline V Mul(const V& a, const V& b) {                      // Direct3D 9: 0 * anything = +0
  return V(I(a * b) & (a != 0.0f) & (b != 0.0f));
}
inline bool Alguno(const I& m) {
  return vmaxvq_u32(uint32x4_t(m.q[0] | m.q[1] | m.q[2] | m.q[3])) != 0;
}
inline V SinDenormales(const V& v) {  // to a zero of the same sign
  const I b = I(v);
  return V(b & (((b & 0x7F800000) != 0) | int32_t(0x80000000)));
}
template <class F>
inline V Cada(const I& activos, const V& a, F f) {
  V s = {};
  for (uint32_t i = 0; i < N; ++i) {
    if (activos[i]) s[i] = f(a[i]);
  }
  return s;
}
inline V Suelo(const V& a) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vrndmq_f32(a.q[k]);
  return s;
}
inline V Trunca(const V& a) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vrndq_f32(a.q[k]);
  return s;
}
inline V Raiz(const V& a) {
  V s;
  for (uint32_t k = 0; k < N / 4; ++k) s.q[k] = vsqrtq_f32(a.q[k]);
  return s;
}
inline V Satura(V a) {  // NaN: 0
  a = Elige(a > 0.0f, a, V{});
  return Elige(a < 1.0f, a, Todos(1.0f));
}

struct Fuente {
  enum Tipo : uint8_t { kRegistro, kConstante, kConstanteA0, kConstanteAL } tipo = kRegistro;
  bool negada = false, absoluta = false;
  uint8_t indice = 0;  // the register, or the constant's place in ProgramaExport::constantes; kConstanteA0, AL: its number
  uint8_t comp[4] = {};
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
  uint16_t desde = 0, hasta = 0;  // exec: its instructions
  uint16_t destino = 0;           // jumps and loops
  uint8_t bucle = 0;
};

}  // namespace

struct ProgramaExport {
  std::vector<Flujo> flujo;
  std::vector<Instruccion> codigo;
  std::vector<uint8_t> constantes;  // the float constants read by number
  uint32_t texturas = 0;
  std::array<uint32_t, 3> vertices{};
  uint32_t registros = 1;
};

uint32_t TexturasDe(const ProgramaExport& p) { return p.texturas; }
const std::array<uint32_t, 3>& VerticesDe(const ProgramaExport& p) { return p.vertices; }

std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> mc, const char*& motivo) {
  auto p = std::make_shared<ProgramaExport>();
  std::array<int16_t, 256> donde;
  donde.fill(-1);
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
        if (donde[reg & 0xFF] < 0) {
          donde[reg & 0xFF] = int16_t(p->constantes.size());
          p->constantes.push_back(uint8_t(reg));
        }
        f.indice = uint8_t(donde[reg & 0xFF]);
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
  return p;
}

namespace {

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

struct Maquina {
  const ProgramaExport& p;
  EntornoExport& e;
  std::span<const std::pair<uint32_t, uint32_t>> flujos;
  const uint32_t* r;
  V reg[64][4];
  float k[256][4];  // the constants the program names, denormals flushed
  V ps = {};
  I pred = {}, a0 = {}, aL = {};
  U dir = {};  // the last full vertex fetch's address, in dwords
  U pc = {};
  U vueltas[32] = {};
  V eA[4] = {}, eM[5][4] = {}, posicion[4];
  I escritos[5] = {};
  bool todos = false;  // the instruction runs in every lane

  Maquina(const ProgramaExport& programa, EntornoExport& entorno,
          std::span<const std::pair<uint32_t, uint32_t>> f)
      : p(programa), e(entorno), flujos(f), r(entorno.registros) {
    for (size_t i = 0; i < p.constantes.size(); ++i) {
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t b = r[kRegConstantesVs + p.constantes[i] * 4 + c];
        k[i][c] = std::bit_cast<float>(b & 0x7F800000 ? b : b & 0x80000000);
      }
    }
  }

  // A component of an operand: in place, or in `v` when a sign, an absolute value or a relative address changes it.
  const V& Lee(const Fuente& f, uint32_t comp, V& v) const {
    if (f.tipo == Fuente::kRegistro) {
      const V& donde = reg[f.indice][comp];
      if (!f.absoluta && !f.negada) return donde;
      v = donde;
    } else if (f.tipo == Fuente::kConstante) {
      v = Todos(k[f.indice][comp]);
    } else {
      for (uint32_t i = 0; i < N; ++i) {
        const int32_t n = int32_t(f.indice) + (f.tipo == Fuente::kConstanteA0 ? a0 : aL)[i];
        v[i] = n >= 0 && n < 256 ? std::bit_cast<float>(r[kRegConstantesVs + uint32_t(n) * 4 + comp]) : 0.0f;
      }
      v = SinDenormales(v);
    }
    if (f.absoluta) v = V(I(v) & 0x7FFFFFFF);
    if (f.negada) v = V(I(v) ^ int32_t(0x80000000));
    return v;
  }

  void Alu(const Instruccion& i, I m) {
    using Vo = uc::AluVectorOpcode;
    using So = uc::AluScalarOpcode;
    V copia[3][4], copia_s[2], s[4];
    static const V kCero = {};
    const V* lee[3][4];
    const V* x[2] = {&kCero, &kCero};
    // o[n][c]: component c of vector operand n
    struct Operando {
      const V* const* d;
      const V& operator[](uint32_t c) const { return *d[c]; }
    };
    const Operando o[3] = {{lee[0]}, {lee[1]}, {lee[2]}};
    if (i.con_vector) {
      for (uint32_t n = 0; n < 3; ++n) {
        for (uint32_t c = 0; c < 4; ++c) {
          lee[n][c] = (i.usados[n] >> c) & 1 ? &Lee(i.v[n], i.v[n].comp[c], copia[n][c]) : &kCero;
        }
      }
    }
    for (uint32_t n = 0; n < i.n_escalar; ++n) x[n] = &Lee(i.s[n], i.s[n].comp[0], copia_s[n]);
    if (i.con_vector) {
      bool replica = false;
      const auto cada = [&](auto f) {
        for (uint32_t c = 0; c < 4; ++c) {
          if ((i.masc_v >> c) & 1) s[c] = f(c);
        }
      };
      const auto empuja = [&](auto prueba) {
        pred = Elige4(m, (o[0][3] == 0.0f) & prueba(o[1][3]), pred);
        s[0] = Elige((o[0][0] == 0.0f) & prueba(o[1][0]), V{}, o[0][0] + 1.0f);
        replica = true;
      };
      const auto mata = [&](auto f) {
        s[0] = Uno(f(0) | f(1) | f(2) | f(3));
        replica = true;
      };
      const auto mayor = [](V a, V b) { return Elige(a >= b, a, b); };
      switch (i.vop) {
        case Vo::kAdd: cada([&](uint32_t c) { return o[0][c] + o[1][c]; }); break;
        case Vo::kMul: cada([&](uint32_t c) { return Mul(o[0][c], o[1][c]); }); break;
        case Vo::kMaxA:
          Direccion(m, o[0][3], 0.5f);
          [[fallthrough]];
        case Vo::kMax: cada([&](uint32_t c) { return mayor(o[0][c], o[1][c]); }); break;
        case Vo::kMin: cada([&](uint32_t c) { return Elige(o[0][c] < o[1][c], o[0][c], o[1][c]); }); break;
        case Vo::kSeq: cada([&](uint32_t c) { return Uno(o[0][c] == o[1][c]); }); break;
        case Vo::kSgt: cada([&](uint32_t c) { return Uno(o[0][c] > o[1][c]); }); break;
        case Vo::kSge: cada([&](uint32_t c) { return Uno(o[0][c] >= o[1][c]); }); break;
        case Vo::kSne: cada([&](uint32_t c) { return Uno(o[0][c] != o[1][c]); }); break;
        case Vo::kFrc: cada([&](uint32_t c) { return o[0][c] - Suelo(o[0][c]); }); break;
        case Vo::kTrunc: cada([&](uint32_t c) { return Trunca(o[0][c]); }); break;
        case Vo::kFloor: cada([&](uint32_t c) { return Suelo(o[0][c]); }); break;
        case Vo::kMad: cada([&](uint32_t c) { return Mul(o[0][c], o[1][c]) + o[2][c]; }); break;
        case Vo::kCndEq: cada([&](uint32_t c) { return Elige(o[0][c] == 0.0f, o[1][c], o[2][c]); }); break;
        case Vo::kCndGe: cada([&](uint32_t c) { return Elige(o[0][c] >= 0.0f, o[1][c], o[2][c]); }); break;
        case Vo::kCndGt: cada([&](uint32_t c) { return Elige(o[0][c] > 0.0f, o[1][c], o[2][c]); }); break;
        case Vo::kDp4:
        case Vo::kDp3:
        case Vo::kDp2Add: {
          const uint32_t n = i.vop == Vo::kDp4 ? 4 : i.vop == Vo::kDp3 ? 3 : 2;
          s[0] = V{} + Mul(o[0][0], o[1][0]);
          for (uint32_t c = 1; c < n; ++c) s[0] = s[0] + Mul(o[0][c], o[1][c]);
          if (i.vop == Vo::kDp2Add) s[0] = s[0] + o[2][0];
          replica = true;
          break;
        }
        case Vo::kCube: {
          const V cx = o[0][2], cy = o[0][3], cz = o[0][0];
          const auto ab = [](V v) { return V(I(v) & 0x7FFFFFFF); };
          const I ez = (ab(cz) >= ab(cx)) & (ab(cz) >= ab(cy)), ey = ~ez & (ab(cy) >= ab(cx));
          s[0] = Elige(ey, Elige(cy < 0.0f, -cz, cz), -cy);
          s[1] = Elige(ez, Elige(cz < 0.0f, -cx, cx), Elige(ey, cx, Elige(cx < 0.0f, cz, -cz)));
          s[2] = Elige(ez, cz, Elige(ey, cy, cx)) * 2.0f;
          s[3] = Elige(ez, 4.0f + Uno(cz < 0.0f), Elige(ey, 2.0f + Uno(cy < 0.0f), Uno(cx < 0.0f)));
          break;
        }
        case Vo::kMax4: {
          const V a = o[0][0], b = o[0][1], c = o[0][2], d = o[0][3];
          s[0] = Elige((a >= b) & (a >= c) & (a >= d), a, Elige((b >= c) & (b >= d), b, mayor(c, d)));
          replica = true;
          break;
        }
        case Vo::kSetpEqPush: empuja([](V v) { return I(v == 0.0f); }); break;
        case Vo::kSetpNePush: empuja([](V v) { return I(v != 0.0f); }); break;
        case Vo::kSetpGtPush: empuja([](V v) { return I(v > 0.0f); }); break;
        case Vo::kSetpGePush: empuja([](V v) { return I(v >= 0.0f); }); break;
        case Vo::kKillEq: mata([&](uint32_t c) { return I(o[0][c] == o[1][c]); }); break;
        case Vo::kKillGt: mata([&](uint32_t c) { return I(o[0][c] > o[1][c]); }); break;
        case Vo::kKillGe: mata([&](uint32_t c) { return I(o[0][c] >= o[1][c]); }); break;
        case Vo::kKillNe: mata([&](uint32_t c) { return I(o[0][c] != o[1][c]); }); break;
        case Vo::kDst:
          s[0] = Todos(1.0f);
          s[1] = Mul(o[0][1], o[1][1]);
          s[2] = o[0][2];
          s[3] = o[1][3];
          break;
      }
      if (replica) s[1] = s[2] = s[3] = s[0];
    }
    // The vector result goes to its register after the scalar operation has read its operands.
    if (i.sop == So::kRetainPrev && !i.exporta) {
      Guarda4(i, m, s);
      if (i.masc_s) {
        const V escalar = i.satura_s ? Satura(ps) : ps;
        for (uint32_t c = 0; c < 4; ++c) {
          if ((i.masc_s >> c) & 1) reg[i.dest_s][c] = todos ? escalar : Elige(m, escalar, reg[i.dest_s][c]);
        }
      }
      return;
    }
    V n = ps;
    const V a = *x[0], b = *x[1];
    const auto predicado = [&](I c) {
      pred = Elige4(m, c, pred);
      n = Uno(~c);
    };
    const auto limita = [](V v, float en_infinito) {  // +-infinity to +-en_infinito
      v = Elige(v == INFINITY, Todos(en_infinito), v);
      return Elige(v == -INFINITY, Todos(-en_infinito), v);
    };
    switch (i.sop) {
      case So::kAdds: case So::kAddsc0: case So::kAddsc1: n = a + b; break;
      case So::kAddsPrev: n = a + ps; break;
      case So::kMuls: case So::kMulsc0: case So::kMulsc1: n = Mul(a, b); break;
      case So::kMulsPrev: n = Mul(a, ps); break;
      case So::kMulsPrev2: {
        const auto finito = [](V v) { return I((I(v) & 0x7F800000) != 0x7F800000); };
        n = Elige((ps != -FLT_MAX) & finito(ps) & finito(b) & (b > 0.0f), Mul(a, ps), Todos(-FLT_MAX));
        break;
      }
      case So::kMaxAs: Direccion(m, a, 0.5f); n = Elige(a >= b, a, b); break;
      case So::kMaxAsf: Direccion(m, a, 0.0f); n = Elige(a >= b, a, b); break;
      case So::kMaxs: n = Elige(a >= b, a, b); break;
      case So::kMins: n = Elige(a < b, a, b); break;
      case So::kSeqs: case So::kKillsEq: n = Uno(a == 0.0f); break;
      case So::kSgts: case So::kKillsGt: n = Uno(a > 0.0f); break;
      case So::kSges: case So::kKillsGe: n = Uno(a >= 0.0f); break;
      case So::kSnes: case So::kKillsNe: n = Uno(a != 0.0f); break;
      case So::kKillsOne: n = Uno(a == 1.0f); break;
      case So::kFrcs: n = a - Suelo(a); break;
      case So::kTruncs: n = Trunca(a); break;
      case So::kFloors: n = Suelo(a); break;
      case So::kExp: n = Cada(m, a, [](float f) { return std::exp2(f); }); break;
      case So::kLogc: n = Cada(m, a, [](float f) { return std::max(std::log2(f), -FLT_MAX); }); break;
      case So::kLog: n = Cada(m, a, [](float f) { return std::log2(f); }); break;
      case So::kRcpc: n = limita(1.0f / a, FLT_MAX); break;
      case So::kRcpf: n = limita(1.0f / a, 0.0f); break;
      case So::kRcp: n = 1.0f / a; break;
      case So::kRsqc: n = limita(1.0f / Raiz(a), FLT_MAX); break;
      case So::kRsqf: n = limita(1.0f / Raiz(a), 0.0f); break;
      case So::kRsq: n = 1.0f / Raiz(a); break;
      case So::kSubs: case So::kSubsc0: case So::kSubsc1: n = a - b; break;
      case So::kSubsPrev: n = a - ps; break;
      case So::kSetpEq: predicado(a == 0.0f); break;
      case So::kSetpNe: predicado(a != 0.0f); break;
      case So::kSetpGt: predicado(a > 0.0f); break;
      case So::kSetpGe: predicado(a >= 0.0f); break;
      case So::kSetpInv:
        predicado(a == 1.0f);
        n = Elige(a == 1.0f, V{}, Elige(a == 0.0f, Todos(1.0f), a));
        break;
      case So::kSetpPop: {
        const V menos = a - 1.0f;
        predicado(menos <= 0.0f);
        n = Elige(menos <= 0.0f, V{}, menos);
        break;
      }
      case So::kSetpClr: pred = pred & ~m; n = Todos(FLT_MAX); break;
      case So::kSetpRstr: predicado(a == 0.0f); n = Elige(a == 0.0f, V{}, a); break;
      case So::kSqrt: n = Raiz(a); break;
      case So::kSin: n = Cada(m, a, [](float f) { return std::sin(f); }); break;
      case So::kCos: n = Cada(m, a, [](float f) { return std::cos(f); }); break;
      default: break;  // kRetainPrev
    }
    ps = todos ? n : Elige(m, n, ps);
    const V escalar = i.satura_s ? Satura(ps) : ps;
    if (i.exporta) {
      const uint32_t todo = i.masc_v | i.masc_s | i.masc_0 | i.masc_1;
      V* d = nullptr;
      if (i.dest_v == 62) {
        d = posicion;
      } else if (i.dest_v == 32) {
        d = eA;
      } else if (i.dest_v >= 33 && i.dest_v <= 37) {
        d = eM[i.dest_v - 33];
        if (todo) escritos[i.dest_v - 33] |= m;
      }
      for (uint32_t c = 0; d && c < 4; ++c) {
        const uint32_t bit = 1u << c;
        if (!(todo & bit)) continue;
        const V v = (i.masc_v & bit)   ? (i.satura_v ? Satura(s[c]) : s[c])
                    : (i.masc_s & bit) ? escalar
                                       : Todos((i.masc_1 & bit) ? 1.0f : 0.0f);
        d[c] = todos ? v : Elige(m, v, d[c]);
      }
      return;
    }
    Guarda4(i, m, s);
    for (uint32_t c = 0; c < 4; ++c) {
      if ((i.masc_s >> c) & 1) reg[i.dest_s][c] = todos ? escalar : Elige(m, escalar, reg[i.dest_s][c]);
    }
  }

  void Guarda4(const Instruccion& i, const I& m, V* s) {
    for (uint32_t c = 0; c < 4; ++c) {
      if (!((i.masc_v >> c) & 1)) continue;
      const V& v = i.satura_v ? (s[c] = Satura(s[c])) : s[c];
      reg[i.dest_v][c] = todos ? v : Elige(m, v, reg[i.dest_v][c]);
    }
  }

  static I Elige4(I m, I a, I b) { return (a & m) | (b & ~m); }

  void Direccion(I m, V v, float mas) {
    for (uint32_t i = 0; i < N; ++i) {
      if (m[i]) a0[i] = int32_t(std::floor(std::min(std::max(v[i], -256.0f), 255.0f) + mas));
    }
  }

  void Guarda(uint32_t dest, uint32_t swizzle, I m, const V* v) {
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t w = (swizzle >> (c * 3)) & 7;
      if (w == 7) continue;  // kept
      reg[dest][c] = Elige(m, w < 4 ? SinDenormales(v[w]) : Todos(w == 5 ? 1.0f : 0.0f), reg[dest][c]);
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
    for (uint32_t n = 0; n < 4 && valida; ++n) {
      if (!((dw >> n) & 1)) continue;
      for (uint32_t l = 0; l < N; ++l) {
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
      for (uint32_t l = 0; l < N; ++l) v[c][l] = rex::xenos::HalfToFloat(uint16_t(w[l] >> pos));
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
    I hay = {};
    for (const I& w : escritos) hay |= w;
    hay &= m;
    if (!Alguno(hay)) return;
    for (uint32_t l = 0; l < N; ++l) {
      if (!hay[l]) continue;
      for (uint32_t n = 0; n < 5; ++n) {
        if (!escritos[n][l]) continue;
        escritos[n][l] = 0;
        uint32_t d[8];
        for (uint32_t c = 0; c < 4; ++c) {
          d[c] = std::bit_cast<uint32_t>(float(eA[c][l]));
          d[4 + c] = std::bit_cast<uint32_t>(float(eM[n][c][l]));
        }
        d[1] += n;
        const ElementoExport x = EmpaquetarExport(d);
        const uint32_t bytes = x.dwords * 4;
        if (!bytes) continue;
        bool dentro = false;
        for (const auto& [desde, cuantos] : flujos) {
          dentro |= x.direccion >= desde && uint64_t(x.direccion) + bytes <= uint64_t(desde) + cuantos;
        }
        if (!dentro || uint64_t(x.direccion) + bytes > e.bytes_memoria) {
          e.fuera += x.dwords;
          continue;
        }
        std::memcpy(e.memoria + x.direccion, x.valor, bytes);
        e.dwords += x.dwords;
        e.escrito_desde = std::min(e.escrito_desde, x.direccion);
        e.escrito_hasta = std::max(e.escrito_hasta, x.direccion + bytes);
      }
    }
  }

  void Corre(uint32_t primero, uint32_t cuantos) {
    const uint32_t fin = uint32_t(p.flujo.size());
    std::memset(reg, 0, sizeof(V) * 4 * p.registros);
    std::memset(posicion, 0, sizeof(posicion));
    for (uint32_t l = 0; l < N; ++l) {
      reg[0][0][l] = float(int32_t(primero + l));
      pc[l] = l < cuantos ? 0 : fin;
    }
    const auto booleano = [&](uint32_t n) { return ((r[kRegBooleanos + (n >> 5)] >> (n & 31)) & 1) != 0; };
    for (uint32_t pasos = 0; pasos < 65536; ++pasos) {
      uint32_t aqui = fin;
      for (uint32_t l = 0; l < N; ++l) aqui = std::min<uint32_t>(aqui, pc[l]);
      if (aqui >= fin) break;
      const Flujo& f = p.flujo[aqui];
      const I m = I(pc == aqui);
      I si = m;  // the lanes whose condition holds
      if (f.condicion == 1) {
        if (booleano(f.booleano) != f.valor) si = I{};
      } else if (f.condicion == 2) {
        si = m & (f.valor ? pred : ~pred);
      }
      const auto va = [&](I quienes, uint32_t a) { pc = (pc & ~U(quienes)) | (U(quienes) & a); };
      va(m, aqui + 1);
      switch (uc::ControlFlowOpcode(f.op)) {
        case uc::ControlFlowOpcode::kExec:
          if (Alguno(si)) {
            for (uint32_t n = f.desde; n < f.hasta; ++n) {
              const Instruccion& i = p.codigo[n];
              const I q = i.predicado == 0 ? si : i.predicado == 1 ? si & pred : si & ~pred;
              if (i.predicado && !Alguno(q)) continue;
              todos = !Alguno(~q);
              if (i.clase == Instruccion::kAlu) {
                Alu(i, q);
              } else if (i.clase == Instruccion::kVertice) {
                Vertice(i, q);
              } else {
                Textura(i, q);
              }
            }
          }
          if (f.fin) va(si, fin);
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
    I vivos = {};
    for (uint32_t l = 0; l < std::min(cuantos, N); ++l) vivos[l] = -1;
    Descarga(vivos);
    // Halo 3 puts these points at the origin with w = 0, or on the clip volume's corner.
    const auto ab = [](V v) { return V(I(v) & 0x7FFFFFFF); };
    e.pinta |= Alguno(vivos & (ab(posicion[0]) < ab(posicion[3])) & (ab(posicion[1]) < ab(posicion[3])));
  }
};

}  // namespace

void EjecutarExport(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
                    std::span<const std::pair<uint32_t, uint32_t>> flujos) {
  const SinDenormalesEnLaCpu modo;
  Maquina m(programa, entorno, flujos);
  for (uint32_t i = 0; i < cuenta; i += N) {
    m.ps = V{};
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
