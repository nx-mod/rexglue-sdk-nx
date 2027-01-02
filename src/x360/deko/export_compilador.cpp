// Compiles the vertex shaders that only export to memory into C++ for export_cpu.cpp, ahead of time. A tool for the
// computer that builds a title, not part of the runtime (tools/codegen.sh of the title runs it).
//
//   export_compilador <out.inc> <file ...>
//   export_compilador <out.inc> -            the files' names come from standard input, one a line
//
// All the files go in one run: each run writes the output anew, so a list split by xargs would keep only its last part.
//
// The files are the title's shaders: Xbox 360 shader containers, or microcode (little-endian dwords). The ones that do
// not export to memory are left out. What it writes is translated from the title's code: keep it out of repositories.
//
// A program's operations (Micro) are split in runs under the same mask (Tramo). Each run becomes a function that goes
// through the lanes a vector at a time, all its operations for one vector before the next, so the values between them
// stay in registers; the runner's table of handlers writes each one to memory. There is one copy of it for any number of
// lanes, and a program's functions lie together (REX_EXPORT_RUN), the ones for every lane apart from the ones under a
// mask: a draw is a few points, so most of its time was waiting for code to come from memory. They are the runner's own operations
// (HazUna), so the results are the same bits.
// The runner finds its programs by Huella(), so a program that is not here runs as before.
//
// For the same reason a program's code is kept short: only what is read later is written back to the machine, and the
// operations that nobody reads are left out (Vidas); under a mask, the values are worked out in every lane and the mask is
// applied once, when they are written back; relative constants are read four at a time (Run), and the long functions are
// called, not copied (LongOf). tools/tests/particles_test.sh of the title compares it with the interpreter.
#define REX_X360_EXPORT_SOLO_OPERACIONES
#include "export_cpu.cpp"

#include <array>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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

std::string Operacion(Op que, uint8_t extra, const char* donde, const char* maquina, const char* en_todos, uint32_t d,
                      const uint32_t (&s)[4]) {
  const std::string op = kNombres[size_t(que)];
  std::string x = std::string(donde) + "HazUna<" + en_todos + ", Op::" + op + ">(" + maquina + ", Micro{Op::" + op + ", " +
                  std::to_string(extra) + ", " + std::to_string(d) + ", {";
  for (uint32_t n = 0; n < 4; ++n) x += (n ? ", " : "") + std::to_string(s[n]);
  return x + "}});\n";
}

// Which slots each run leaves that are read later, by any path, and which operations leave something that is.
//
// A lane goes through the control flow on its own, so what no path from here reads before writing it is dead in every
// lane, whatever the others do. A run under the predicate may leave its slots as they were.
struct Vidas {
  static constexpr size_t kSlots = kRanuraConstantes;
  using Slots = std::bitset<kSlots>;
  const ProgramaExport& p;
  std::vector<Slots> after;   // a run's slots that are read later
  std::vector<bool> useful;   // an operation that somebody reads, or that does something else

  explicit Vidas(const ProgramaExport& programa) : p(programa), after(p.tramos.size()), useful(p.micro.size(), true) {
    while (Flow() | Prune()) {
    }
  }

  // The slots an operation reads. A relative constant's operand is its number, not a slot.
  static void Reads(const Micro& o, auto&& f) {
    if (o.op == Op::kConstanteA0 || o.op == Op::kConstanteAL || o.op == Op::kEscrito) return;
    for (uint32_t k = 0; k < Operandos(o.op); ++k) {
      if (o.s[k] < kSlots) f(o.s[k]);
    }
  }
  static void Gone(const Micro& o, Slots& live) {  // what it writes
    if (o.d < kSlots) live.reset(o.d);
    if (CambiaPredicado(o.op)) live.reset(kRanuraPred);
  }
  bool Wanted(const Micro& o, const Slots& live) const {
    return (Aparte(o.op) && o.op != Op::kConstanteA0 && o.op != Op::kConstanteAL) || (o.d < kSlots && live[o.d]) ||
           (CambiaPredicado(o.op) && live[kRanuraPred]);
  }

 private:
  Slots Before(const Tramo& t, Slots live) const {
    const Slots as_it_was = live;
    if (t.clase == Instruccion::kAlu) {
      for (uint32_t n = t.hasta; n-- > t.desde;) {
        if (!useful[n]) continue;
        Gone(p.micro[n], live);
        Reads(p.micro[n], [&](uint16_t slot) { live.set(slot); });
      }
    } else if (t.clase == Instruccion::kFlush) {
      for (uint32_t n = kRanuraEA; n < kRanuraPosicion; ++n) live.set(n);  // what Descarga reads
    } else {
      const Instruccion& i = p.codigo[t.desde];
      for (uint32_t c = 0; c < i.destinos.cuantos; ++c) live.reset(i.destinos.en[c]);
      if (t.clase == Instruccion::kVertice) {
        if (!i.mini) live.set(i.carga.origen);
      } else {
        const auto f = reinterpret_cast<const uc::FetchInstruction*>(i.palabras)->GetTextureFetch();
        for (const uint32_t c : {f.GetSrcSwizzle() & 3, (f.GetSrcSwizzle() >> 2) & 3}) {
          live.set(kRanuraRegistros + f.GetSrcReg() * 4 + c);
        }
      }
    }
    if (t.predicado) {
      live |= as_it_was;
      live.set(kRanuraPred);
    }
    return live;
  }

  bool Flow() {
    Slots exported;  // what Descarga reads
    for (uint32_t n = kRanuraEA; n < kRanuraPosicion; ++n) exported.set(n);
    Slots end = exported;
    for (const uint32_t c : {0u, 1u, 3u}) end.set(kRanuraPosicion + c);
    const size_t cuantos = p.flujo.size();
    std::vector<Slots> before(cuantos + 1);
    const std::vector<Slots> old = after;
    for (Slots& x : after) x.reset();
    before[cuantos] = end;
    for (bool again = true; again;) {
      again = false;
      for (size_t n = cuantos; n-- > 0;) {
        const Flujo& f = p.flujo[n];
        Slots live = before[n + 1];
        switch (uc::ControlFlowOpcode(f.op)) {
          case uc::ControlFlowOpcode::kExec: {
            const Slots skipped = live;
            if (f.fin) live = end;
            for (uint32_t t = f.hasta; t-- > f.desde;) {
              after[t] |= live;
              live = Before(p.tramos[t], after[t]);
            }
            if (f.condicion) live |= skipped;
            break;
          }
          case uc::ControlFlowOpcode::kAlloc: live |= exported; break;
          case uc::ControlFlowOpcode::kCondJmp:
          case uc::ControlFlowOpcode::kLoopStart:
          case uc::ControlFlowOpcode::kLoopEnd: live |= before[std::min<size_t>(f.destino, cuantos)]; break;
          default: break;
        }
        if (f.condicion == 2) live.set(kRanuraPred);
        if (live != before[n]) {
          before[n] = live;
          again = true;
        }
      }
    }
    return after != old;
  }

  bool Prune() {
    bool changed = false;
    for (size_t k = 0; k < p.tramos.size(); ++k) {
      const Tramo& t = p.tramos[k];
      if (t.clase != Instruccion::kAlu) continue;
      Slots live = after[k];
      for (uint32_t n = t.hasta; n-- > t.desde;) {
        const Micro& o = p.micro[n];
        if (!useful[n]) continue;
        if (!Wanted(o, live)) {
          useful[n] = false;
          changed = true;
          continue;
        }
        Gone(o, live);
        Reads(o, [&](uint16_t slot) { live.set(slot); });
      }
    }
    return changed;
  }
};

// A run as its function goes through it. The operations on all the lanes together cut it in stretches, and only setting
// the address has to: a relative constant is read at the start of the stretch its address holds in, a vector of four
// components at a time and once however many operands it is, and the marks of what was exported go last.
struct Run {
  // An operand or a result: a slot, or from kValue on a value of the run's own (what was a temporary).
  static constexpr uint32_t kValue = 0x10000;
  struct Step {
    Op op;
    uint8_t extra;
    uint32_t d, s[4];
  };
  struct Relative {
    bool loop;  // from aL, not a0
    uint32_t vector, value;  // c[a0 + vector], and the first of its four values
  };
  struct Stretch {
    std::vector<Relative> constants;
    std::vector<Step> steps;
    std::vector<Step> address;  // one at most, after the steps
    Vidas::Slots live;          // the slots read after the steps
  };
  std::vector<Stretch> stretches{1};
  std::vector<Step> marks;
  std::map<uint32_t, uint32_t> places;  // the slots of the values that outlive a stretch

  Run(const ProgramaExport& p, const Vidas& vidas, size_t which) {
    const Tramo& t = p.tramos[which];
    std::map<uint32_t, uint32_t> values;  // what each temporary is now
    std::map<std::pair<bool, uint32_t>, uint32_t> read;  // the relative constants at hand
    uint32_t next = kValue;
    for (uint32_t n = t.desde; n < t.hasta; ++n) {
      const Micro& o = p.micro[n];
      if (!vidas.useful[n]) continue;
      if (o.op == Op::kConstanteA0 || o.op == Op::kConstanteAL) {
        const bool loop = o.op == Op::kConstanteAL;
        const auto [at, is_new] = read.emplace(std::pair{loop, uint32_t(o.s[0] >> 2)}, next);
        if (is_new) {
          stretches.back().constants.push_back({loop, at->first.second, next});
          next += 4;
        }
        values[o.d] = at->second + (o.s[0] & 3);
        continue;
      }
      Step x{o.op, o.extra, o.d, {}};
      for (uint32_t k = 0; k < 4; ++k) {
        x.s[k] = k < Operandos(o.op) ? (EsTemporal(o.s[k]) ? values.at(o.s[k]) : o.s[k]) : uint32_t(kRanuraCero);
      }
      if (EsTemporal(o.d)) x.d = values[o.d] = next++;
      if ((x.op == Op::kMax || x.op == Op::kMin) && x.s[0] == x.s[1]) x.op = Op::kMueve;  // how a constant is moved
      if (x.op == Op::kEscrito) {
        marks.push_back(x);
      } else if (Aparte(x.op)) {
        stretches.back().address.push_back(x);
        stretches.emplace_back();
        std::erase_if(read, [](const auto& c) { return !c.first.first; });  // a0 is another from here
      } else {
        stretches.back().steps.push_back(x);
      }
    }
    Vidas::Slots live = vidas.after[which];
    for (size_t n = stretches.size(); n-- > 0;) {
      Stretch& x = stretches[n];
      for (const Step& o : x.address) {
        if (o.s[0] < Vidas::kSlots) live.set(o.s[0]);
      }
      x.live = live;
      for (size_t k = x.steps.size(); k-- > 0;) {
        const Step& o = x.steps[k];
        if (o.d < Vidas::kSlots) live.reset(o.d);
        if (CambiaPredicado(o.op)) live.reset(kRanuraPred);
        for (uint32_t c = 0; c < Operandos(o.op); ++c) {
          if (o.s[c] < Vidas::kSlots) live.set(o.s[c]);
        }
      }
    }
    Place();
  }

 private:
  void Place() {
    std::map<uint32_t, size_t> last;  // the last stretch that reads each value from its slot
    std::map<uint32_t, size_t> made;
    for (size_t n = 0; n < stretches.size(); ++n) {
      for (const Step& o : stretches[n].steps) {
        for (const uint32_t v : o.s) {
          if (v >= kValue && !(made.contains(v) && made[v] == n)) last[v] = n;
        }
        if (o.d >= kValue) made[o.d] = n;
      }
      for (const Step& o : stretches[n].address) {
        if (o.s[0] >= kValue) last[o.s[0]] = std::max(last[o.s[0]], n);
      }
    }
    std::array<size_t, 32> busy_until{};  // a stretch's number plus one
    const auto take = [&](size_t n, uint32_t value, uint32_t count) {
      for (uint32_t at = 0; at + count <= busy_until.size(); at += count) {
        if (std::any_of(&busy_until[at], &busy_until[at] + count, [&](size_t u) { return u > n; })) continue;
        size_t until = n + 1;
        for (uint32_t k = 0; k < count; ++k) {
          if (const auto l = last.find(value + k); l != last.end()) until = std::max(until, l->second + 1);
          places[value + k] = kRanuraTemporal + at + k;
        }
        std::fill_n(&busy_until[at], count, until);
        return;
      }
      std::fprintf(stderr, "no room for what a run keeps between its stretches\n");
      std::exit(1);
    };
    for (size_t n = 0; n < stretches.size(); ++n) {
      for (const Relative& c : stretches[n].constants) take(n, c.value, 4);
      for (const Step& o : stretches[n].steps) {
        if (o.d >= kValue && last.contains(o.d)) take(n, o.d, 1);
      }
    }
  }
};

// A stretch's operations, one vector of lanes at a time.
void Juntas(std::string& sale, const Run& run, const Run::Stretch& stretch) {
  std::map<uint32_t, uint32_t> propias;  // slot or value -> its place among the function's own
  std::set<uint32_t> escritas, leidas;   // leidas: needed from before
  const auto en = [&](uint32_t ranura) { return propias.emplace(ranura, uint32_t(propias.size())).first->second; };
  std::string cuerpo;
  bool predicado = false;
  for (const Run::Step& o : stretch.steps) {
    uint32_t s[4] = {};
    for (uint32_t k = 0; k < Operandos(o.op); ++k) {
      if (!escritas.contains(o.s[k])) leidas.insert(o.s[k]);
      s[k] = en(o.s[k]);
    }
    escritas.insert(o.d);
    predicado |= CambiaPredicado(o.op);
    cuerpo += Operacion(o.op, o.extra, "    carriles4::", "l", "true", en(o.d), s);  // the mask is for the way back
  }
  if (cuerpo.empty()) return;
  // One loop for the vectors, not a copy each: the code of a large program would not fit the instruction cache.
  sale += "  {\n  uint32_t k = 0;\n  _Pragma(\"GCC unroll 1\") do {\n    carriles4::Cuarto<" +
          std::to_string(propias.size()) + "> l;\n    l.m.q[0] = q.m.q[k];\n";
  const auto slot = [&](uint32_t x) {
    return "q.v[" + std::to_string(x >= Run::kValue ? run.places.at(x) : x) + "].q[k]";
  };
  for (const auto& [ranura, n] : propias) {
    if (ranura == kRanuraNada || !leidas.contains(ranura)) continue;
    sale += "    l.v.s[" + std::to_string(n) + "].q[0] = " +
            (ranura == kRanuraCero  ? std::string("Q{}")
             : ranura == kRanuraUno ? std::string("QTodos(1.0f)")
             : ranura >= kRanuraConstantes && ranura < kRanuras
                 ? "q.constants[" + std::to_string(ranura - kRanuraConstantes) + "]"
                 : slot(ranura)) + ";\n";
  }
  sale += cuerpo;
  const auto back = [&](const std::string& where, const std::string& value, bool masked) {
    sale += "    " + where + " = " + (masked ? "kTodos ? " + value + " : QElige(l.m.q[0], " + value + ", " + where + ")" : value) + ";\n";
  };
  for (const uint32_t ranura : escritas) {
    if (ranura >= Run::kValue ? !run.places.contains(ranura) : ranura >= Vidas::kSlots || !stretch.live[ranura]) continue;
    back(slot(ranura), "l.v.s[" + std::to_string(propias[ranura]) + "].q[0]", ranura < Run::kValue);
  }
  if (predicado && stretch.live[kRanuraPred]) back("q.v[kRanuraPred].q[k]", "l.v.pred.q[0]", true);
  sale += "    asm volatile(\"\");\n  } while (++k < q.quarters);\n  }\n";  // or the copies become calls to memcpy
}

// A run's function, without its name.
std::string Cuerpo(const ProgramaExport& p, const Vidas& vidas, size_t cual) {
  const Run run(p, vidas, cual);
  std::string body;
  for (const Run::Stretch& x : run.stretches) {
    for (const Run::Relative& c : x.constants) {
      body += std::string("  RelativeVector<") + (c.loop ? "true" : "false") + ">(q, " + std::to_string(run.places.at(c.value)) + ", " +
              std::to_string(c.vector) + ");\n";
    }
    Juntas(body, run, x);
    for (const Run::Step& o : x.address) {
      const uint32_t s[4] = {o.s[0] >= Run::kValue ? run.places.at(o.s[0]) : o.s[0], kRanuraCero, kRanuraCero, kRanuraCero};
      body += Operacion(o.op, o.extra, "  ", "q", "kTodos", o.d, s);
    }
  }
  for (const Run::Step& o : run.marks) {
    body += "  Mark(q, " + std::to_string(o.extra) + ");\n";
  }
  return body;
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
    std::fprintf(stderr, "usage: export_compilador <out.inc> <shader file ... | ->\n");
    return 2;
  }
  std::string funciones, tablas, lista, huellas, sizes;
  std::set<uint64_t> vistas;
  std::vector<std::string> files(argv + 2, argv + argc);
  if (files.size() == 1 && files[0] == "-") {
    files.clear();
    for (std::string line; std::getline(std::cin, line);) files.push_back(line);
  }
  for (const std::string& file : files) {
    const std::vector<uint32_t> mc = Microcodigo(file.c_str());
    if (mc.empty()) continue;
    const char* motivo = "";
    const auto p = CompilarExport(mc, motivo, true);
    if (!p) {
      std::printf("%s: left to the GPU (%s)\n", file.c_str(), motivo);
      continue;
    }
    if (!vistas.insert(p->huella).second) continue;
    const std::string programa = std::to_string(vistas.size() - 1);
    const Vidas vidas(*p);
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
      const std::string body = Cuerpo(*p, vidas, t);
      masked += "REX_EXPORT_RUN(\"" + programa + ".masked\") void " + nombre + "_masked(Maquina& q) {\n  constexpr bool kTodos = false;\n" + body + "}\n";
      all += "REX_EXPORT_RUN(\"" + programa + ".all\") void " + nombre + "_all(Maquina& q) {\n  constexpr bool kTodos = true;\n" + body + "}\n";
    }
    funciones += all + masked;
    tablas += "};\n";
    lista += "kCompilado" + programa + ", ";
    huellas += std::to_string(p->huella) + "ull, ";
    std::printf("%s: %zu operations, %td of them read\n", file.c_str(), p->micro.size(),
                std::count(vidas.useful.begin(), vidas.useful.end(), true));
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
