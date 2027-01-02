// Vertex shaders that only export to memory, run on the CPU.
//
// Halo 3 sends its particle updates, particle spawns and water tessellation factors as point draws whose vertex shader
// writes guest memory (memory export), about 100 a frame of some 15 points each. On the GPU each one costs far more to
// start than to run, and its results reach guest memory only when the GPU has finished: the draws that read them, in
// the same frame, got the previous ones. Here they run when the draw is processed, in order.
//
// CompilarExport decodes the microcode once into small vector operations over numbered slots (registers, constants,
// predicates, exports), or refuses it (the draw then goes to the GPU as any other). EjecutarExport runs them through a
// table of handlers, 4, 8 or 16 vertices at a time: every register component is a vector of lanes. While all lanes go
// the same way they run without masks; when they part, each has its own place in the control flow and the lowest one
// runs first, which joins them again after a forward jump or a loop. Results match Xenia's ShaderInterpreter (one
// vertex at a time), plus the absolute value of constants, which that one leaves out and XenosRecomp applies.
//
// A title can have its programs compiled ahead of time (export_compilador.cpp, REXGLUE_X360_EXPORT_COMPILADOS in CMake):
// the same operations without the table of handlers, about 1.4 times as fast. A program that is not among them is
// interpreted. A draw is a few points and the code of a large program is some 30 KB, out of the caches by the time it
// runs again: it is kept as short as it can be, and what the last draws used is asked for at the start of each one
// (PrefetchExport).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace rex::x360 {


struct ProgramaExport;  // opaque: export_cpu.cpp

struct EntornoExport {
  const uint32_t* registros = nullptr;  // the GPU register file
  uint8_t* memoria = nullptr;           // guest physical memory
  uint32_t bytes_memoria = 0;
  // A texture fetch of slot `slot` at (u, v), level 0. Only called for the slots of TexturasDe().
  std::function<void(uint32_t slot, float u, float v, float* rgba)> textura;
  // Out: the guest bytes written, from the first to the last (what the caches must forget).
  uint32_t escrito_desde = UINT32_MAX, escrito_hasta = 0;
  uint64_t dwords = 0, fuera = 0;  // written, and refused for lying outside the draw's streams
  // Diagnostic: with `contar`, the dwords written that were there already, and the groups of vertices run together and
  // those that changed nothing.
  bool contar = false;
  uint64_t iguales = 0, grupos = 0, quietos = 0;
  uint64_t saltados = 0;  // groups not run: particles without life, which stay as they are
  bool pinta = false;  // out: a vertex's position lies inside the clip volume's sides, so the draw may also paint
};

// A 2D texture in guest memory, read a texel at a time: what the small tables of these shaders need.
struct TexturaCpu {
  const uint8_t* datos = nullptr;
  uint32_t ancho = 0, alto = 0, formato = 0, orden = 0, pitch = 0, fila_bytes = 0, bytes = 0, x0 = 0, y0 = 0;
  uint32_t signos = 0, swizzle = 0, modo_x = 0, modo_y = 0;
  bool mosaico = false, lineal = false;
  float escala = 1.0f, borde = 0.0f;
};
// From its fetch constant (6 dwords); false, with the reason in `motivo`, for what is not read here.
bool PrepararTexturaCpu(const uint32_t* fetch, const uint8_t* memoria, uint32_t bytes_memoria, TexturaCpu& textura,
                        const char*& motivo);
void MuestrearTexturaCpu(const TexturaCpu& textura, float u, float v, float* rgba);  // level 0; zeros without datos

// Whether a vertex shader's microcode writes guest memory: it has an ALLOC of the memory kind.
bool EscribeMemoria(std::span<const uint32_t> microcodigo);
// The program for a vertex shader's microcode, or null with the reason in `motivo`.
std::shared_ptr<const ProgramaExport> CompilarExport(std::span<const uint32_t> microcodigo, const char*& motivo);
// The texture fetch constants it reads (a bit each).
uint32_t TexturasDe(const ProgramaExport& programa);
// The vertex fetch constants it reads (0-95, a bit each).
const std::array<uint32_t, 3>& VerticesDe(const ProgramaExport& programa);
// Asks the caches for what the next draw of a compiled program will read, its code most of all. Call it as soon as the
// program is known; a no-op for the others.
void PrefetchExport(const ProgramaExport& programa, const uint32_t* registros);
// Runs vertices primero .. primero + cuenta - 1 and writes their exports, inside `flujos` (address, bytes) only.
void EjecutarExport(const ProgramaExport& programa, EntornoExport& entorno, uint32_t primero, uint32_t cuenta,
                    std::span<const std::pair<uint32_t, uint32_t>> flujos);

}  // namespace rex::x360
