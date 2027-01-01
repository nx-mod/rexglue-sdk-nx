// Compiles the vertex shaders that only export to memory into C++ for export_cpu.cpp, ahead of time. A tool for the
// computer that builds a title, not part of the runtime (tools/codegen.sh of the title runs it).
//
//   export_compilador <out.inc> <file ...>
//
// The files are the title's shaders: Xbox 360 shader containers, or microcode (little-endian dwords). The ones that do
// not export to memory are left out. What it writes is translated from the title's code: keep it out of repositories.
//
// A program's operations (Micro) are split in runs under the same mask (Tramo). Each run becomes a function that goes
// through the lanes a vector at a time, all its operations for one vector before the next, so the values between them
// stay in registers; the runner's table of handlers writes each one to memory. There is one copy of it for any number of
// lanes, and a program's functions lie together (REX_EXPORT_RUN), the ones for every lane apart from the ones under a
// mask: a draw is a few points, so most of its time was waiting for code to come from memory. They are the runner's own operations
// (HazUna), so the results are the same bits. The ones that look at all the lanes together (Aparte) stay as they are.
// The runner finds its programs by Huella(), so a program that is not here runs as before.
#define REX_X360_EXPORT_SOLO_OPERACIONES
#include "export_cpu.cpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>

namespace rex::x360 {
namespace {

constexpr const char* kNombres[] = {
    "kMueve", "kModifica", "kConstanteA0", "kConstanteAL", "kSatura", "kSuma", "kResta", "kMul", "kMad", "kMax", "kMin",
    "kIgual", "kMayor", "kMayorIgual", "kDistinto", "kFrc", "kTrunc", "kFloor", "kCndEq", "kCndGe", "kCndGt", "kMax4",
    "kCubo0", "kCubo1", "kCubo2", "kCubo3", "kEmpujaEq", "kEmpujaNe", "kEmpujaGt", "kEmpujaGe", "kDireccionRedondeo",
    "kDireccionSuelo", "kMulsPrev2", "kExp", "kLogc", "kLog", "kRcpc", "kRcpf", "kRcp", "kRsqc", "kRsqf", "kRsq", "kSqrt",
    "kSin", "kCos", "kPredEq", "kPredNe", "kPredGt", "kPredGe", "kPredInv", "kPredPop", "kPredClr", "kPredRstr", "kEscrito"};
static_assert(std::size(kNombres) == size_t(Op::kCuantas));

// How many of its operands an operation reads.
uint32_t Operandos(Op o) {
  switch (o) {
    case Op::kPredClr:
      return 0;
    case Op::kSuma: case Op::kResta: case Op::kMul: case Op::kMax: case Op::kMin: case Op::kIgual: case Op::kMayor:
    case Op::kMayorIgual: case Op::kDistinto:
      return 2;
    case Op::kMad: case Op::kCndEq: case Op::kCndGe: case Op::kCndGt: case Op::kCubo0: case Op::kCubo1: case Op::kCubo2:
    case Op::kCubo3: case Op::kMulsPrev2:
      return 3;
    case Op::kMax4: case Op::kEmpujaEq: case Op::kEmpujaNe: case Op::kEmpujaGt: case Op::kEmpujaGe:
      return 4;
    default:
      return 1;
  }
}
bool Aparte(Op o) {
  return o == Op::kDireccionRedondeo || o == Op::kDireccionSuelo || o == Op::kConstanteA0 || o == Op::kConstanteAL ||
         o == Op::kEscrito;
}
bool CambiaPredicado(Op o) {
  return (o >= Op::kEmpujaEq && o <= Op::kEmpujaGe) || (o >= Op::kPredEq && o <= Op::kPredRstr);
}
bool EsTemporal(uint32_t ranura) { return ranura >= kRanuraTemporal && ranura < kRanuraEA; }

std::string Operacion(const Micro& o, const char* donde, const char* maquina, const char* en_todos, uint32_t d,
                      const uint32_t (&s)[4]) {
  const std::string op = kNombres[size_t(o.op)];
  std::string x = std::string(donde) + "HazUna<" + en_todos + ", Op::" + op + ">(" + maquina + ", Micro{Op::" + op + ", " +
                  std::to_string(o.extra) + ", " + std::to_string(d) + ", {";
  for (uint32_t n = 0; n < 4; ++n) x += (n ? ", " : "") + std::to_string(s[n]);
  return x + "}});\n";
}

// Operations desde..hasta of the run that ends in `fin`, one vector of lanes at a time.
void Juntas(std::string& sale, const ProgramaExport& p, uint32_t desde, uint32_t hasta, uint32_t fin) {
  std::map<uint32_t, uint32_t> propias;  // slot -> its place among the function's own
  std::set<uint32_t> escritas, leidas;   // leidas: needed from before
  const auto en = [&](uint32_t ranura) { return propias.emplace(ranura, uint32_t(propias.size())).first->second; };
  std::string cuerpo;
  bool predicado = false;
  for (uint32_t n = desde; n < hasta; ++n) {
    const Micro& o = p.micro[n];
    uint32_t s[4] = {};
    for (uint32_t k = 0; k < Operandos(o.op); ++k) {
      if (!escritas.contains(o.s[k])) leidas.insert(o.s[k]);
      s[k] = en(o.s[k]);
    }
    // Nobody reads a temporary where the mask is off.
    const bool libre = EsTemporal(o.d) || o.d == kRanuraNada;
    if (!libre && !escritas.contains(o.d)) leidas.insert(o.d);
    escritas.insert(o.d);
    predicado |= CambiaPredicado(o.op);
    cuerpo += Operacion(o, "    carriles4::", "l", libre && !CambiaPredicado(o.op) ? "true" : "kTodos", en(o.d), s);
  }
  // One loop for the vectors, not a copy each: the code of a large program would not fit the instruction cache.
  sale += "  _Pragma(\"GCC unroll 1\") for (uint32_t k = 0; k < q.quarters; ++k) {\n    carriles4::Cuarto<" +
          std::to_string(propias.size()) + "> l;\n    l.m.q[0] = q.m.q[k];\n";
  if (predicado) sale += "    l.v.pred.q[0] = q.v[kRanuraPred].q[k];\n";
  for (const auto& [ranura, n] : propias) {
    if (ranura == kRanuraNada || !leidas.contains(ranura)) continue;
    sale += "    l.v.s[" + std::to_string(n) + "].q[0] = " +
            (ranura == kRanuraCero         ? std::string("Q{}")
             : ranura >= kRanuraConstantes ? "q.constants[" + std::to_string(ranura - kRanuraConstantes) + "]"
                                           : "q.v[" + std::to_string(ranura) + "].q[k]") + ";\n";
  }
  sale += cuerpo;
  for (const uint32_t ranura : escritas) {
    if (ranura == kRanuraNada) continue;
    if (EsTemporal(ranura) && std::none_of(p.micro.begin() + hasta, p.micro.begin() + fin, [&](const Micro& o) {
          return std::find(std::begin(o.s), std::end(o.s), ranura) != std::end(o.s);
        })) {
      continue;
    }
    sale += "    q.v[" + std::to_string(ranura) + "].q[k] = l.v.s[" + std::to_string(propias[ranura]) + "].q[0];\n";
  }
  if (predicado) sale += "    q.v[kRanuraPred].q[k] = l.v.pred.q[0];\n";
  sale += "  }\n";
}

// The microcode of a shader file; empty if it is not a vertex shader that exports to memory.
std::vector<uint32_t> Microcodigo(const char* ruta) {
  std::ifstream f(ruta, std::ios::binary);
  const std::string b((std::istreambuf_iterator<char>(f)), {});
  std::vector<uint32_t> w(b.size() / 4);
  std::memcpy(w.data(), b.data(), w.size() * 4);
  if (w.size() > 10 && (std::byteswap(w[0]) >> 8) == 0x102A11) {  // a container, big-endian
    for (uint32_t& x : w) x = std::byteswap(x);
    const size_t sombreador = w[6] / 4;
    if (!(w[0] & 1) || sombreador + 1 >= w.size()) return {};
    const size_t en = (size_t(w[1]) + w[sombreador]) / 4, cuantas = w[sombreador + 1] / 4;
    if (en + cuantas > w.size()) return {};
    w = std::vector<uint32_t>(w.begin() + ptrdiff_t(en), w.begin() + ptrdiff_t(en + cuantas));
  }
  return !w.empty() && EscribeMemoria(w) ? w : std::vector<uint32_t>();
}

int Compila(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: export_compilador <out.inc> <shader file ...>\n");
    return 2;
  }
  std::string funciones, tablas, lista, huellas, sizes;
  std::set<uint64_t> vistas;
  for (int a = 2; a < argc; ++a) {
    const std::vector<uint32_t> mc = Microcodigo(argv[a]);
    if (mc.empty()) continue;
    const char* motivo = "";
    const auto p = CompilarExport(mc, motivo, true);
    if (!p) {
      std::printf("%s: left to the GPU (%s)\n", argv[a], motivo);
      continue;
    }
    if (!vistas.insert(p->huella).second) continue;
    const std::string programa = std::to_string(vistas.size() - 1);
    std::string all, masked;
    sizes += std::to_string(p->tramos.size() * 2) + ", ";
    tablas += "constexpr void (*kCompilado" + programa + "[])(Maquina&) = {\n";
    for (size_t t = 0; t < p->tramos.size(); ++t) {
      const Tramo& tramo = p->tramos[t];
      if (tramo.clase != Instruccion::kAlu) {
        tablas += "    nullptr, nullptr,\n";
        continue;
      }
      const std::string nombre = "Tramo" + programa + "_" + std::to_string(t);
      tablas += "    " + nombre + "_masked, " + nombre + "_all,\n";
      std::string body;
      for (uint32_t n = tramo.desde; n < tramo.hasta;) {
        const Micro& o = p->micro[n];
        if (Aparte(o.op)) {
          body += Operacion(o, "  ", "q", EsTemporal(o.d) ? "true" : "kTodos", o.d, {o.s[0], o.s[1], o.s[2], o.s[3]});
          ++n;
          continue;
        }
        uint32_t hasta = n;
        while (hasta < tramo.hasta && !Aparte(p->micro[hasta].op)) ++hasta;
        Juntas(body, *p, n, hasta, tramo.hasta);
        n = hasta;
      }
      masked += "REX_EXPORT_RUN(\"" + programa + ".masked\") void " + nombre + "_masked(Maquina& q) {\n  constexpr bool kTodos = false;\n" + body + "}\n";
      all += "REX_EXPORT_RUN(\"" + programa + ".all\") void " + nombre + "_all(Maquina& q) {\n  constexpr bool kTodos = true;\n" + body + "}\n";
    }
    funciones += all + masked;
    tablas += "};\n";
    lista += "kCompilado" + programa + ", ";
    huellas += std::to_string(p->huella) + "ull, ";
    std::printf("%s: %zu operations\n", argv[a], p->micro.size());
  }
  if (vistas.empty()) {
    std::fprintf(stderr, "no shader that exports to memory: nothing written\n");
    return 1;
  }
  std::ofstream f(argv[1], std::ios::binary);
  f << "// Generated by export_compilador.cpp.\nstatic_assert(kCompiledFormat == " << kCompiledFormat
    << ", \"made by another version of the compiler: generate it again\");\n" << funciones << tablas << "constexpr void (*const* kCompilados[])(Maquina&) = {"
    << lista << "};\nconstexpr uint64_t kHuellasCompiladas[] = {" << huellas << "};\nconstexpr uint32_t kCompiledSizes[] = {" << sizes << "};\n";
  return f.good() ? 0 : 1;
}

}  // namespace
}  // namespace rex::x360

int main(int argc, char** argv) { return rex::x360::Compila(argc, argv); }
