// rex::deko3d (from nfsmw-nx): the SPIR-V of the deko3d shader library as GLSL that uam (devkitPro's deko3d shader
// compiler) accepts. docs/HowToDeko3d.md, section 3.
//
// The deko3d library is the same HLSL as the Vulkan one compiled with -DNFSMW_DEKO3D (shader_common.h): no
// descriptor heaps, no push constants, no 64-bit integers, and each Xenos sampler register R as a texture and a
// sampler at binding R. SPIRV-Cross writes it as GLSL 4.60 without Vulkan semantics; this adds what uam needs on
// top: every texture with an explicit binding, and the specialization constant with its value, so one GLSL (and
// one DKSH) per (shader, value).
//
// Pure C++ with SPIRV-Cross: built for the PC (shaders/nfsmw_dksh.cpp, the offline DKSH cache) and the Switch
// (the compile worker), with the same output on both.

#pragma once

#include <cstdint>
#include <span>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace rex::deko3d {

// Raise it when the GLSL this writes changes for the same input: it is part of the DKSH cache id
// (rex/ui/deko3d/cache_dksh.h), and a cache made with another revision must not be loaded.
inline constexpr uint32_t kRevisionGlsl = 1;

// deko3d's limits per stage (uam's README): UBO and texture bindings.
inline constexpr uint32_t kMaxUbos = 16;
inline constexpr uint32_t kMaxTexturas = 32;

struct GlslDeko {
  std::string glsl;  // empty if the conversion failed (see error)
  bool vertices = false;
  uint32_t ubos = 0;      // bit N: the shader reads the UBO at binding N
  uint32_t texturas = 0;  // bit N: it samples or queries the texture at binding N
  uint32_t texturas_3d = 0;    // of those, the 3D ones
  uint32_t texturas_cubo = 0;  // and the cube ones (the rest are 2D)
  // Interpolator locations (TEXCOORDn = n, COLORn = 16 + n): what a pixel shader reads, what a vertex shader
  // still writes after `salidas` (SpirvAGlsl).
  uint32_t interpoladores = 0;
  // Storage buffers (Halo 3's vertex fetches with no vertex element, g_vf<slot> in set 5): bit N = binding N is read,
  // slots_vf[N] = the vertex fetch slot it holds (from the name).
  uint32_t buffers = 0;
  std::array<uint8_t, 16> slots_vf{};
  // What each of those reads around vertex i (the translator's "// xeno_vf" lines): dwords i * stride + [min, max).
  // Stride 0 = unknown or mixed: the whole buffer.
  std::array<uint32_t, 16> zancada_vf{};
  uint32_t vf_calculados = 0;  // bindings read at a computed index: the whole buffer (their stride is 0)
  std::array<int32_t, 16> minimo_vf{}, maximo_vf{};
  // The same reads as hardware vertex attributes (kSpecAtributos): the storage buffers whose every read can be one, and
  // the attributes by location. Filled whatever the specialization; the text changes only with the bit.
  struct AtributoVf {
    uint8_t enlace = 0;     // the storage buffer's binding
    uint8_t formato = 0;    // Xenos vertex format; 0: the raw dwords, `palabras` of them, which the shader decodes
    uint8_t palabras = 0;
    bool con_signo = false, entero = false;
    uint32_t offset = 0;    // bytes
  };
  uint32_t buffers_atributos = 0;
  std::vector<AtributoVf> atributos_vf;
  std::string error;
  // Shapes that compile but that uam is known to get wrong (HowToDeko3d.md, section 6): a dynamic component
  // index into a UBO vector. One line each; the caller logs them.
  std::vector<std::string> avisos;
};

// `espirv` is a deko3d library shader, or the renderer's SPIR-V variant of one (the color-write pruning and the
// early depth test work on SPIR-V, before this). `especializacion` is the value of constant_id 0
// (g_SpecConstants), the pipeline key's especializacion.
//
// `salidas` (vertex shaders): the interpolator locations to keep, normally the pixel shader's `interpoladores`.
// Every library vertex shader writes all 22; NVK drops the ones the pixel shader does not read when it links the
// pipeline, and uam has no linking, so the others are removed here and Mesa's front end drops what only fed them.
// ~0u keeps them all.
GlslDeko SpirvAGlsl(std::span<const uint32_t> espirv, uint32_t especializacion, uint32_t salidas = ~0u);

/*
 * The bits of the specialization value that change this shader's code. The pipeline key has one value for both
 * stages, but a vertex shader reads none of it and a pixel shader at most 7 bits (alpha test and its function,
 * 1/size, cheap PCF, shadow minimum, no blur), so a DKSH is made and looked up for `value & mask` only: one per
 * vertex shader instead of one per pipeline.
 *
 * Every use of the constant in the deko3d library is an OpSpecConstantOp: an AND with a literal (its bits go in
 * the mask), or tfetch2DSombraMin's comparison with NFSMW_MARCA_SOMBRA_MINIMO, which has bits 24-30 set and is
 * never equal to a value the renderer uses (shader_common.h), so it reads nothing. Any other use gives ~0u: no
 * masking, correct and only slower to compile.
 */
uint32_t MascaraEspecializacion(std::span<const uint32_t> espirv);

/*
 * GLSL a game's translator wrote at run time (XenosRecomp's XENOS_GLSL mode, its prelude included, no #version):
 * the same result as SpirvAGlsl, with #version 460 and G_ESPECIALIZACION put in front, and what the shader reads
 * taken from its declarations' text:
 *   layout(location = k) in/out ...                  interpolators (a pixel shader's inputs, a vertex shader's outputs)
 *   layout(binding = N) uniform samplerXX ...        textures
 *   layout(std430, binding = N) readonly buffer XenoVf<slot>   storage buffers (Halo 3's element-less vertex fetches)
 *   layout(std140, binding = N) uniform ...          UBOs
 * `outputs_read` (vertex shaders): the components of each output that the pixel shader reads, 4 bits per location
 * (ReadInputs). The others are not written, nor is what only fed them computed.
 */
constexpr uint64_t kAllOutputs = ~0ull;
GlslDeko GlslDeTraductor(std::string_view texto, bool vertices, uint32_t especializacion, uint64_t firmadas = 0,
                         const uint32_t* signos = nullptr, uint64_t outputs_read = kAllOutputs);

// The specialization bits the translator's GLSL reads (shader_common.glsl): 1/size for both stages, the alpha test
// and its function for pixel shaders.
uint32_t MascaraTraductor(bool vertices);

// A specialization bit of GlslDeTraductor's pixel shaders alone (the prelude does not know it): none of the draw's
// textures has a signed or biased channel but those of the slots in `firmadas`, and only they keep the sign code
// (xeno_signos). It was more than half of the compiled code of Halo 3's dearest pixel shaders.
// The high half of `firmadas` is the slots whose fetch constant scales what it reads (exp_adjust): the exponent is in
// bits 10-15 of the slot's sign word.
// `signos`, if given: the sign words of the 32 slots, written into the code (bits 0-9) instead of read for each pixel. They
// are the same for the whole draw, and choosing among the conversions in the shader was up to half of its code.
constexpr uint32_t kSignBits = 0x3FF;
constexpr uint32_t kSpecSinSignos = 1u << 10;
// Specialization bit of a vertex shader drawn as triangle patches (Halo 3's water): r0.xyz is the point's place in the
// patch and r1.x the patch, unpacked from the index the renderer makes (patch << 16 | u << 8 | v, in 240ths).
constexpr uint32_t kSpecParche = 1u << 11;
// Specialization bit of a vertex shader that reads its vertices as hardware attributes (GlslDeko::atributos_vf) where it
// reads them at the draw's own vertex index: 18-20 % fewer instructions in Halo 3's foliage, and no memory loads.
constexpr uint32_t kSpecAtributos = 1u << 12;
// Specialization bit of both stages: the constants are read without testing the index (the buffer is bound with its exact
// 256 registers, and the hardware gives 0 outside it, which is what the test did), and a vertex shader leaves out the
// change of clip space the renderer never asks for (shared byte 492 is always 0). The same image with fewer
// instructions: every constant read in a light's loop cost four more.
constexpr uint32_t kSpecLean = 1u << 13;
// Specialization bit of a pixel shader drawn on plain targets: no exponent bias (its outputs are not multiplied by 1) and
// one host pixel per guest pixel (its position is not divided by 1).
constexpr uint32_t kSpecPlainTargets = 1u << 14;

// The components a compiled pixel shader (a DKSH) reads of what the vertex shader gives it, 4 bits per location, from
// the program header the hardware itself goes by. kAllOutputs if it is not a pixel shader.
uint64_t ReadInputs(std::span<const uint8_t> dksh);
// `read` as a vertex shader's variant: of the outputs in `written` (one bit per location), whole prefixes (x, xy, xyz or
// xyzw), so that fewer variants are told apart.
uint64_t OutputPrefixes(uint64_t read, uint32_t written);

}  // namespace rex::deko3d

// NFS's renderer code (nfsmw_pal/src/nfsmw_dk_*) still names these nfsmw::deko::..., until it is renamed.
namespace nfsmw::deko {
using namespace ::rex::deko3d;
}  // namespace nfsmw::deko
