// rex::deko3d (from nfsmw-nx): SPIR-V of the deko3d library to GLSL for uam. See rex/ui/deko3d/glsl.h.

#include <rex/ui/deko3d/glsl.h>

#include <spirv_glsl.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>

namespace rex::deko3d {
namespace {

// What the deko3d SPIR-V must not ask for: uam's front end (Mesa 19's GLSL) has none of it. Each would mean that
// something compiled without -DNFSMW_DEKO3D, or that shader_common.h's deko3d branch let a path through.
constexpr const char* kExtensionesProhibidas[] = {
    "GL_EXT_buffer_reference", "GL_ARB_gpu_shader_int64", "GL_EXT_shader_explicit_arithmetic_types",
    "GL_EXT_nonuniform_qualifier", "GL_EXT_samplerless_texture_functions",
};

// The index after `g_UboX.v[...]`, when there is one and it is not an integer literal: a dynamic component of a
// UBO vector, which uam reads as .x every time (HowToDeko3d.md, section 6, item 12). XenosRecomp's constants
// always index with literals; this guards against a new helper or rewrite that does not.
void BuscarComponentesDinamicos(const std::string& glsl, std::vector<std::string>& avisos) {
  for (size_t at = glsl.find("g_Ubo"); at != std::string::npos; at = glsl.find("g_Ubo", at + 1)) {
    size_t i = glsl.find(".v[", at);
    if (i == std::string::npos || i > at + 24) {
      continue;
    }
    // the closing bracket of the vector index, with nested brackets
    i += 3;
    int profundidad = 1;
    while (i < glsl.size() && profundidad) {
      profundidad += glsl[i] == '[' ? 1 : glsl[i] == ']' ? -1 : 0;
      ++i;
    }
    if (i >= glsl.size() || glsl[i] != '[') {
      continue;
    }
    const size_t fin = glsl.find(']', i);
    const std::string indice = glsl.substr(i + 1, fin == std::string::npos ? 0 : fin - i - 1);
    bool literal = !indice.empty();
    for (char c : indice) {
      literal &= std::isdigit(static_cast<unsigned char>(c)) || c == 'u';
    }
    if (!literal) {
      const size_t linea = glsl.rfind('\n', at) + 1;
      avisos.push_back("componente dinamico de un vector de UBO: " +
                       glsl.substr(linea, glsl.find('\n', at) - linea));
    }
  }
}

// Whether word k of a SPIR-V instruction (k = 0 is the opcode word) is a literal rather than an id. Before the first
// OpFunction only OpTypeArray's length, OpSpecConstantComposite's members and OpVariable's initializer can name a
// constant (OpSpecConstantOp is handled by the caller): everything else there is a literal, a type or a variable.
// In functions, the literal operands of the instructions DXC writes; any other position counts as an id.
bool OperandoLiteral(uint32_t op, size_t k, bool en_funciones) {
  if (op == 5 || op == 6 || op == 71 || op == 72 || op == 8) {  // OpName, OpMemberName, OpDecorate, ..., OpLine
    return true;
  }
  if (!en_funciones) {
    switch (op) {
      case 28: return k != 3;  // OpTypeArray: its length
      case 45: return k < 3;   // OpSpecConstantComposite
      case 59: return k != 4;  // OpVariable: its initializer
      default: return true;
    }
  }
  switch (op) {
    case 54: return k == 3;                      // OpFunction: function control
    case 59: return k == 3;                      // OpVariable: storage class
    case 12: return k == 4;                      // OpExtInst: instruction number
    case 61: return k >= 4;                      // OpLoad: memory access
    case 62: case 63: return k >= 3;             // OpStore, OpCopyMemory: memory access
    case 79: return k >= 5;                      // OpVectorShuffle: components
    case 81: return k >= 4;                      // OpCompositeExtract: indexes
    case 82: return k >= 5;                      // OpCompositeInsert: indexes
    case 246: return k >= 3;                     // OpLoopMerge: loop control
    case 247: return k >= 2;                     // OpSelectionMerge: selection control
    case 250: return k >= 4;                     // OpBranchConditional: weights
    case 251: return k >= 3 && (k - 3) % 2 == 0;  // OpSwitch: case values
    // Image instructions: their image operands mask (the ids after it are operands)
    case 87: case 88: case 91: case 92: case 95: case 98: return k == 5;
    case 89: case 90: case 93: case 94: case 96: case 97: return k == 6;
    case 99: return k == 4;  // OpImageWrite
    default: return false;
  }
}

// The vertex shader outputs at the `quitar` locations as plain globals: `layout(location = N) out vec4 x;` becomes
// `vec4 x;`. Nothing reads them, so Mesa's front end in uam drops their writes and everything that only fed them.
// (SPIRV-Cross's mask_stage_output_by_location only acts in its MSL backend.) false if a declaration is not there
// in that form.
bool QuitarSalidas(std::string& glsl, uint32_t quitar, std::string& error) {
  for (uint32_t ubicacion = 0; ubicacion < 32; ++ubicacion) {
    if (!(quitar & (1u << ubicacion))) {
      continue;
    }
    const std::string prefijo = "layout(location = " + std::to_string(ubicacion) + ") out ";
    size_t at = glsl.find("\n" + prefijo);
    if (at == std::string::npos) {
      error = "no se encuentra la salida en la ubicacion " + std::to_string(ubicacion);
      return false;
    }
    ++at;
    const size_t fin = glsl.find(';', at);
    const std::string resto = glsl.substr(at + prefijo.size(), fin - at - prefijo.size());  // "vec4 name"
    if (fin == std::string::npos || resto.find(' ') == std::string::npos || resto.find('(') != std::string::npos ||
        resto.rfind("flat ", 0) == 0 || resto.rfind("noperspective ", 0) == 0) {
      error = "salida con una forma inesperada: " + glsl.substr(at, fin - at);
      return false;
    }
    glsl.replace(at, fin - at, resto);
  }
  return true;
}

}  // namespace

uint32_t MascaraEspecializacion(std::span<const uint32_t> espirv) {
  constexpr uint32_t kOpConstant = 43, kOpSpecConstantOp = 52, kOpFunction = 54, kOpDecorate = 71,
                     kOpIEqual = 170, kOpINotEqual = 171, kOpBitwiseAnd = 199, kDecorationSpecId = 1;
  constexpr uint32_t kTodo = ~0u;
  // Bits a value of the renderer never has (bits 24-30 of shader_common.h): a comparison with a literal that has
  // any of them is always false.
  constexpr uint32_t kBitsNuncaUsados = 0x7F000000u;
  if (espirv.size() < 5 || espirv[0] != 0x07230203u) {
    return kTodo;
  }
  auto recorrer = [&](auto&& hacer) {
    for (size_t i = 5; i < espirv.size();) {
      const uint32_t n = espirv[i] >> 16;
      if (n == 0 || i + n > espirv.size()) {
        return false;
      }
      hacer(espirv[i] & 0xFFFFu, espirv.subspan(i, n));
      i += n;
    }
    return true;
  };
  uint32_t constante = 0;  // the id of constant_id 0
  std::vector<std::pair<uint32_t, uint32_t>> literales;  // OpConstant id, 32-bit value
  if (!recorrer([&](uint32_t op, std::span<const uint32_t> w) {
        if (op == kOpDecorate && w.size() == 4 && w[2] == kDecorationSpecId && w[3] == 0) {
          constante = w[1];
        } else if (op == kOpConstant && w.size() == 4) {
          literales.push_back({w[2], w[3]});
        }
      })) {
    return kTodo;
  }
  if (!constante) {
    return 0;
  }
  auto literal = [&](uint32_t id, uint32_t& valor) {
    for (const auto& [i, v] : literales) {
      if (i == id) {
        valor = v;
        return true;
      }
    }
    return false;
  };
  uint32_t mascara = 0;
  bool desconocido = false;
  bool en_funciones = false;  // past the first OpFunction: the module's global section is over
  recorrer([&](uint32_t op, std::span<const uint32_t> w) {
    en_funciones |= op == kOpFunction;
    if (op == kOpSpecConstantOp && w.size() == 6 && (w[4] == constante || w[5] == constante)) {
      uint32_t valor;
      if (!literal(w[4] == constante ? w[5] : w[4], valor)) {
        desconocido = true;
      } else if (w[3] == kOpBitwiseAnd) {
        mascara |= valor;
      } else if (!((w[3] == kOpIEqual || w[3] == kOpINotEqual) && (valor & kBitsNuncaUsados))) {
        desconocido = true;
      }
      return;
    }
    // Any other operand that is the constant's id: a use this does not understand. Literal operands are skipped
    // where they are known to be (a literal that happens to equal the id, a type width or a switch case, would
    // only cost the masking; an operand wrongly taken as a literal would be a wrong DKSH, so only those listed).
    for (size_t k = 1; k < w.size(); ++k) {
      if (w[k] == constante && !OperandoLiteral(op, k, en_funciones)) {
        desconocido = true;
      }
    }
  });
  return desconocido ? kTodo : mascara;
}

GlslDeko SpirvAGlsl(std::span<const uint32_t> espirv, uint32_t especializacion, uint32_t salidas) {
  GlslDeko r;
  try {
    spirv_cross::CompilerGLSL compilador(espirv.data(), espirv.size());
    r.vertices = compilador.get_execution_model() == spv::ExecutionModelVertex;
    uint32_t quitar = 0;  // interpolator outputs of a vertex shader that become plain globals (QuitarSalidas)
    if (r.vertices) {
      for (const spirv_cross::Resource& s : compilador.get_shader_resources().stage_outputs) {
        const uint32_t ubicacion = compilador.get_decoration(s.id, spv::DecorationLocation);
        if (ubicacion >= 32) {
          continue;
        }
        if (salidas & (1u << ubicacion)) {
          r.interpoladores |= 1u << ubicacion;
        } else {
          quitar |= 1u << ubicacion;
        }
      }
    }

    spirv_cross::CompilerGLSL::Options opciones;
    opciones.version = 460;
    opciones.es = false;
    opciones.vulkan_semantics = false;  // uam's front end is GL's
    compilador.set_common_options(opciones);

    // GLSL without Vulkan semantics has no separate images and samplers. Each register's texture is sampled
    // with its own sampler (the pair of tfetch2DSombraMin with its register's), and a texture that is only asked
    // its size gets a dummy sampler: either way the combination takes the texture's binding, which is the
    // deko3d slot the renderer binds dkMakeTextureHandle(image, sampler) to.
    compilador.build_dummy_sampler_for_combined_images();
    compilador.build_combined_image_samplers();
    for (const spirv_cross::CombinedImageSampler& c : compilador.get_combined_image_samplers()) {
      if (!compilador.has_decoration(c.image_id, spv::DecorationBinding)) {
        r.error = "una textura sin binding: " + compilador.get_name(c.image_id);
        return r;
      }
      const uint32_t enlace = compilador.get_decoration(c.image_id, spv::DecorationBinding);
      if (enlace >= kMaxTexturas) {
        r.error = "textura " + compilador.get_name(c.image_id) + " en el binding " + std::to_string(enlace) +
                  ", fuera de los 32 de deko3d";
        return r;
      }
      compilador.set_decoration(c.combined_id, spv::DecorationBinding, enlace);
      r.texturas |= 1u << enlace;
      const spv::Dim dimension = compilador.get_type_from_variable(c.image_id).image.dim;
      if (dimension == spv::Dim3D) {
        r.texturas_3d |= 1u << enlace;
      } else if (dimension == spv::DimCube) {
        r.texturas_cubo |= 1u << enlace;
      }
    }

    const auto usados = compilador.get_active_interface_variables();
    if (!r.vertices) {
      for (const spirv_cross::Resource& e : compilador.get_shader_resources(usados).stage_inputs) {
        const uint32_t ubicacion = compilador.get_decoration(e.id, spv::DecorationLocation);
        if (ubicacion < 32) {
          r.interpoladores |= 1u << ubicacion;
        }
      }
    }
    for (const spirv_cross::Resource& b : compilador.get_shader_resources(usados).storage_buffers) {
      const uint32_t enlace = compilador.get_decoration(b.id, spv::DecorationBinding);
      unsigned slot = 0;
      if (enlace >= 16 || std::sscanf(compilador.get_name(b.id).c_str(), "g_vf%u", &slot) != 1 || slot > 95) {
        r.error = "bufer de almacenamiento " + compilador.get_name(b.id) + " en el binding " + std::to_string(enlace) +
                  ": se esperaba g_vf<ranura> en 0-15";
        return r;
      }
      r.buffers |= 1u << enlace;
      r.slots_vf[enlace] = uint8_t(slot);
    }
    for (const spirv_cross::Resource& ubo : compilador.get_shader_resources(usados).uniform_buffers) {
      const uint32_t enlace = compilador.get_decoration(ubo.id, spv::DecorationBinding);
      if (enlace >= kMaxUbos) {
        r.error = "UBO " + ubo.name + " en el binding " + std::to_string(enlace) + ", fuera de los 16 de deko3d";
        return r;
      }
      r.ubos |= 1u << enlace;
    }

    // The value is the default of SPIRV_CROSS_CONSTANT_ID_0 in the GLSL, so the text says which variant it is;
    // Mesa's front end folds the branches that depend on it.
    for (const spirv_cross::SpecializationConstant& c : compilador.get_specialization_constants()) {
      if (c.constant_id != 0) {
        r.error = "constante de especializacion inesperada: " + std::to_string(c.constant_id);
        return r;
      }
      compilador.get_constant(c.id).m.c[0].r[0].u32 = especializacion;
    }

    r.glsl = compilador.compile();
    if (quitar && !QuitarSalidas(r.glsl, quitar, r.error)) {
      r.glsl.clear();
      return r;
    }
  } catch (const std::exception& e) {
    r.glsl.clear();
    r.error = std::string("SPIRV-Cross: ") + e.what();
    return r;
  }

  for (const char* extension : kExtensionesProhibidas) {
    if (r.glsl.find(extension) != std::string::npos) {
      r.error = std::string("el GLSL pide ") + extension + ", que uam no tiene";
      r.glsl.clear();
      return r;
    }
  }
  BuscarComponentesDinamicos(r.glsl, r.avisos);
  return r;
}

uint32_t MascaraTraductor(bool vertices) {
  constexpr uint32_t kInvTamano = 1u << 9, kAlfa = (1u << 1) | (7u << 16);  // shader_common.glsl's SPEC_CONSTANT_*
  return kSpecLean | (vertices ? kInvTamano | kSpecParche | kSpecAtributos : kInvTamano | kAlfa | kSpecSinSignos | kSpecPlainTargets);
}

uint64_t ReadInputs(std::span<const uint8_t> dksh) {
  // uam's DkshHeader: magic, header_sz, control_sz... The code section starts at control_sz with the program header
  // at 0x30, whose byte 24 on is the interpolation of each generic input, 2 bits per component (0: not read).
  uint32_t cabecera[3];
  if (dksh.size() < sizeof(cabecera)) return kAllOutputs;
  std::memcpy(cabecera, dksh.data(), sizeof(cabecera));
  const size_t sph = size_t(cabecera[2]) + 0x30;
  constexpr uint32_t kPixel = 2;  // the header's type
  if (sph + 24 + 32 > dksh.size() || (dksh[sph] & 31) != kPixel) return kAllOutputs;
  uint64_t read = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    for (uint32_t c = 0; c < 4; ++c) {
      if ((dksh[sph + 24 + i] >> (2 * c)) & 3) read |= uint64_t(1) << (4 * i + c);
    }
  }
  return read;
}

uint64_t OutputPrefixes(uint64_t read, uint32_t written) {
  uint64_t r = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t n = uint32_t(read >> (4 * i)) & 0xF;
    if ((written >> i) & 0x1) r |= uint64_t((1u << std::bit_width(n)) - 1) << (4 * i);
  }
  return r;
}

// kSpecLean in the text. What does not have the translator's exact form stays as it is.
static void Lean(std::string& glsl) {
  constexpr std::string_view kTest = "(INDEX) select((INDEX) < ";
  for (size_t at = glsl.find(kTest); at != std::string::npos; at = glsl.find(kTest, at + 1)) {
    const size_t fin = glsl.find('\n', at);
    const std::string linea = glsl.substr(at, fin - at);
    unsigned cuantos = 0, primero = 0, ultimo = 0;
    char etapa[8] = {};
    int largo = 0;
    if (std::sscanf(linea.c_str(), "(INDEX) select((INDEX) < %u, g_Ubo%7[A-Za-z].v[%u + min(INDEX, %u)], 0.0)%n", &cuantos, etapa,
                    &primero, &ultimo, &largo) == 4 &&
        largo && size_t(largo) == linea.size() && primero + cuantos == 256 && ultimo + 1 == cuantos) {
      glsl.replace(at, linea.size(),
                   "(INDEX) g_Ubo" + std::string(etapa) + ".v[" + (primero ? std::to_string(primero) + " + " : "") + "(INDEX)]");
    }
  }
  constexpr std::string_view kClip = "\toPos.z = lerp(oPos.z, (oPos.z + oPos.w) * 0.5, NFSMW_COMPARTIDA_FLOAT(492));\n";
  if (const size_t at = glsl.find(kClip); at != std::string::npos) glsl.erase(at, kClip.size());
}

// kSpecPlainTargets in the text: without "oC<n> *= NFSMW_COMPARTIDA_FLOAT(<496 + 4n>);", and with the pixel's scale as 1.
static void PlainTargets(std::string& glsl) {
  for (uint32_t i = 0; i < 4; ++i) {
    const std::string linea = "\toC" + std::to_string(i) + " *= NFSMW_COMPARTIDA_FLOAT(" + std::to_string(496 + 4 * i) + ");\n";
    for (size_t at; (at = glsl.find(linea)) != std::string::npos;) glsl.erase(at, linea.size());
  }
  constexpr std::string_view kScale = "\n#define g_EscalaPixel ";
  if (const size_t at = glsl.find(kScale); at != std::string::npos) {
    const size_t value = at + kScale.size();
    glsl.replace(value, glsl.find('\n', value) - value, "1.0");
  }
}

// A vertex shader's outputs cut down to `read` (prefixes): the translator's variables stay as plain globals, and what is
// read of them is given out at the end. Mesa's front end drops the writes to the rest and everything that only fed them.
static void CutOutputs(std::string& glsl, uint64_t read) {
  constexpr std::string_view kMain = "\nvoid main()", kDentro = "\nvoid xeno_vertex()";
  const size_t m = glsl.find(kMain);
  if (m == std::string::npos) return;
  std::string final_part;
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t n = std::popcount(uint32_t(read >> (4 * i)) & 0xF);
    const std::string prefijo = "\nlayout(location = " + std::to_string(i) + ") out float4 ";
    const size_t at = n == 4 ? std::string::npos : glsl.find(prefijo);
    const size_t fin = at == std::string::npos ? at : glsl.find(';', at);
    if (fin == std::string::npos || at > glsl.find(kMain)) continue;
    const std::string nombre = glsl.substr(at + prefijo.size(), fin - at - prefijo.size());
    std::string nuevo = "\nfloat4 " + nombre;
    if (n) {
      static constexpr const char* kTipo[] = {"", "float", "vec2", "vec3"};
      const std::string salida = "xeOut" + std::to_string(i);
      nuevo = "\nlayout(location = " + std::to_string(i) + ") out " + kTipo[n] + " " + salida + ";" + nuevo;
      final_part += "  " + salida + " = " + nombre + "." + std::string("xyzw", n) + ";\n";
    }
    glsl.replace(at, fin - at, nuevo);
  }
  glsl.replace(glsl.find(kMain), kMain.size(), kDentro);
  glsl += "\nvoid main() {\n  xeno_vertex();\n" + final_part + "}\n";
}

// The storage buffers a vertex shader reads at an index that is not r0.x untouched, one bit per binding.
static uint32_t VfCalculados(std::string_view texto, const GlslDeko& r) {
  size_t at = texto.find("void main()");
  if (at == std::string_view::npos) {
    return 0;
  }
  // Does this line write r0.x? ("r0.<components> = " with x among them; the declaration "float4 r0 =" is not one.)
  const auto escribe_indice = [](std::string_view linea) {
    if (!linea.starts_with("r0.")) return false;
    const size_t fin = linea.find(" = ");
    return fin != std::string_view::npos && linea.substr(3, fin - 3).find('x') != std::string_view::npos;
  };
  uint32_t calculados = 0;
  bool escrito = false, actual = false, bucle = false;
  uint32_t en_bucle = 0;  // read at r0.x inside a loop: computed too if anything writes r0.x later
  while (at < texto.size()) {
    size_t fin = texto.find('\n', at);
    if (fin == std::string_view::npos) fin = texto.size();
    std::string_view linea = texto.substr(at, fin - at);
    at = fin + 1;
    linea.remove_prefix(std::min(linea.find_first_not_of(" \t"), linea.size()));
    bucle |= linea.starts_with("for (") || linea.starts_with("while (");
    if (linea.starts_with("vfIndice = ")) {
      actual = escrito || linea.find("(r0.x)") == std::string_view::npos;
    } else if (const size_t f = linea.find("halo_vfetch_"); f != std::string_view::npos) {
      unsigned slot = 0;
      if (std::sscanf(std::string(linea.substr(f + 12, 8)).c_str(), "%u", &slot) == 1) {
        for (uint32_t b = 0; b < 16; ++b) {
          if (((r.buffers >> b) & 0x1) && r.slots_vf[b] == slot) {
            if (actual) calculados |= 1u << b;
            if (bucle) en_bucle |= 1u << b;
          }
        }
      }
    }
    if (escribe_indice(linea)) {
      escrito = true;
      calculados |= en_bucle;
    }
  }
  return calculados;
}

// One "halo_vfetch_<slot>(vfIndice * <stride> + (<dword>), <format>u, <sign>u, <integer>u, <exponent>)" of the text.
struct LecturaVf {
  size_t desde = 0, hasta = 0;  // its place in the text
  uint32_t enlace = 0, zancada = 0, formato = 0, signo = 0, entero = 0;
  int32_t dword = 0, exponente = 0;
  uint32_t ubicacion = 0;  // the attribute that replaces it
};

// The reads that hardware attributes can do, with their attributes in `r`. A buffer goes over with all its reads or
// with none: the ones that stay keep the storage buffer.
static std::vector<LecturaVf> LecturasPorAtributo(std::string_view texto, GlslDeko& r) {
  std::vector<LecturaVf> lecturas;
  uint32_t no = r.vf_calculados;
  constexpr std::string_view kLlamada = "halo_vfetch_";
  const size_t principal = texto.find("void main()");
  if (principal == std::string_view::npos) return lecturas;
  for (size_t at = texto.find(kLlamada, principal); at != std::string_view::npos; at = texto.find(kLlamada, at + 1)) {
    unsigned slot = 0, zancada = 0, formato = 0, signo = 0, entero = 0;
    int dword = 0, exponente = 0, largo = 0;
    const std::string llamada(texto.substr(at, 96));
    const int leidos = std::sscanf(llamada.c_str(), "halo_vfetch_%u(vfIndice * %u + (%d), %uu, %uu, %uu, %d)%n", &slot,
                                   &zancada, &dword, &formato, &signo, &entero, &exponente, &largo);
    for (uint32_t b = 0; b < 16 && leidos >= 1; ++b) {
      if (!((r.buffers >> b) & 0x1) || r.slots_vf[b] != slot) continue;
      static constexpr uint32_t kFormatos[] = {6, 7, 16, 17, 25, 26, 31, 32, 33, 34, 35, 36, 37, 38, 57};
      if (leidos != 7 || !largo || zancada != r.zancada_vf[b] || !zancada || zancada > 255 || dword < 0 ||
          uint32_t(dword) + 4 > 512 || std::find(std::begin(kFormatos), std::end(kFormatos), formato) == std::end(kFormatos)) {
        no |= 1u << b;
      } else {
        lecturas.push_back({at, at + size_t(largo), b, zancada, formato, signo, entero, dword, exponente});
      }
    }
  }
  for (uint32_t b = 0; b < 16; ++b) {
    if (!((r.buffers >> b) & 0x1) || ((no >> b) & 0x1)) continue;
    std::vector<GlslDeko::AtributoVf> lista = r.atributos_vf;
    bool alguna = false;
    for (LecturaVf& l : lecturas) {
      if (l.enlace != b) continue;
      alguna = true;
      // The formats the hardware decodes as the shader would; the others (packed normals, whole 32-bit integers, the
      // signed fractions without a zero) come as they are.
      const bool decodifica = l.formato != 16 && l.formato != 17 && (l.formato < 33 || l.formato > 35) &&
                              ((l.signo & 3) != 3 || l.entero || l.formato >= 31);
      const bool coma = l.formato == 31 || l.formato == 32 || l.formato >= 36;
      const GlslDeko::AtributoVf a = {uint8_t(b),
                                      uint8_t(decodifica ? l.formato : 0),
                                      uint8_t(l.formato == 34 ? 2 : l.formato == 35 ? 4 : 1),
                                      decodifica && !coma && (l.signo & 1),
                                      decodifica && !coma && l.entero != 0,
                                      uint32_t(l.dword) * 4};
      const auto igual = [&](const GlslDeko::AtributoVf& o) {
        return o.enlace == a.enlace && o.formato == a.formato && o.con_signo == a.con_signo && o.entero == a.entero &&
               o.offset == a.offset && (a.formato || o.palabras == a.palabras);
      };
      const auto it = std::find_if(lista.begin(), lista.end(), igual);
      l.ubicacion = uint32_t(it - lista.begin());
      if (it == lista.end()) lista.push_back(a);
    }
    if (alguna && lista.size() <= 16) {
      r.atributos_vf = std::move(lista);
      r.buffers_atributos |= 1u << b;
    }
  }
  std::erase_if(lecturas, [&](const LecturaVf& l) { return !((r.buffers_atributos >> l.enlace) & 0x1); });
  return lecturas;
}

// `texto` with those reads as attributes.
static std::string ConAtributos(std::string_view texto, const std::vector<LecturaVf>& lecturas, const GlslDeko& r) {
  std::string s;
  s.reserve(texto.size() + 1024);
  size_t hecho = texto.find("void main()");
  s += texto.substr(0, hecho);
  for (size_t n = 0; n < r.atributos_vf.size(); ++n) {
    s += "layout(location = " + std::to_string(n) + ") in " + (r.atributos_vf[n].formato ? "vec4" : "uvec4") + " xeAt" +
         std::to_string(n) + ";\n";
  }
  for (const LecturaVf& l : lecturas) {
    s += texto.substr(hecho, l.desde - hecho);
    const std::string a = "xeAt" + std::to_string(l.ubicacion);
    if (!r.atributos_vf[l.ubicacion].formato) {
      s += "halo_vf_decodificar(" + a + ".x, " + a + ".y, " + a + ".z, " + a + ".w, " + std::to_string(l.formato) + "u, " +
           std::to_string(l.signo) + "u, " + std::to_string(l.entero) + "u, " + std::to_string(l.exponente) + ")";
    } else if (l.exponente) {
      s += "(" + a + " * exp2(float(" + std::to_string(l.exponente) + ")))";
    } else {
      s += a;
    }
    hecho = l.hasta;
  }
  s += texto.substr(hecho);
  return s;
}

GlslDeko GlslDeTraductor(std::string_view texto, bool vertices, uint32_t especializacion, uint64_t firmadas,
                         const uint32_t* signos, uint64_t outputs_read) {
  GlslDeko r;
  r.vertices = vertices;
  // Each `layout(` declaration: its qualifiers, then what follows up to the end of the line.
  for (size_t at = texto.find("layout("); at != std::string_view::npos; at = texto.find("layout(", at + 7)) {
    if (at && texto[at - 1] != '\n') {
      continue;  // only declarations at the start of a line (not text in a comment)
    }
    const size_t cierre = texto.find(')', at);
    const size_t fin_linea = texto.find('\n', at);
    if (cierre == std::string_view::npos || cierre > fin_linea) {
      continue;
    }
    const std::string_view calificadores = texto.substr(at + 7, cierre - at - 7);
    const std::string_view resto = texto.substr(cierre + 1, fin_linea - cierre - 1);
    unsigned numero = 0;
    if (const size_t l = calificadores.find("location ="); l != std::string_view::npos) {
      if (std::sscanf(std::string(calificadores.substr(l + 10)).c_str(), "%u", &numero) != 1 || numero >= 32) {
        continue;
      }
      const bool entrada = resto.starts_with(" in "), salida = resto.starts_with(" out ");
      if ((!vertices && entrada) || (vertices && salida)) {
        r.interpoladores |= 1u << numero;
      }
      continue;
    }
    const size_t b = calificadores.find("binding =");
    if (b == std::string_view::npos ||
        std::sscanf(std::string(calificadores.substr(b + 9)).c_str(), "%u", &numero) != 1) {
      continue;
    }
    if (resto.starts_with(" uniform sampler")) {
      if (numero >= kMaxTexturas) {
        r.error = "textura en el binding " + std::to_string(numero) + ", fuera de los 32 de deko3d";
        return r;
      }
      r.texturas |= 1u << numero;
      if (resto.starts_with(" uniform sampler3D")) {
        r.texturas_3d |= 1u << numero;
      } else if (resto.starts_with(" uniform samplerCube")) {
        r.texturas_cubo |= 1u << numero;
      }
    } else if (resto.starts_with(" readonly buffer XenoVf")) {
      unsigned slot = 0;
      if (numero >= 16 || std::sscanf(std::string(resto.substr(23)).c_str(), "%u", &slot) != 1 || slot > 95) {
        r.error = "bufer de almacenamiento en el binding " + std::to_string(numero) + ": se esperaba XenoVf<ranura> en 0-15";
        return r;
      }
      r.buffers |= 1u << numero;
      r.slots_vf[numero] = uint8_t(slot);
    } else if (resto.starts_with(" uniform ")) {
      if (numero >= kMaxUbos) {
        r.error = "UBO en el binding " + std::to_string(numero) + ", fuera de los 16 de deko3d";
        return r;
      }
      r.ubos |= 1u << numero;
    }
  }
  for (size_t at = texto.find("\n// xeno_vf "); at != std::string_view::npos; at = texto.find("\n// xeno_vf ", at + 1)) {
    unsigned enlace = 0, slot = 0, zancada = 0;
    int minimo = 0, maximo = 0;
    const std::string linea(texto.substr(at + 12, texto.find('\n', at + 1) - at - 12));
    if (std::sscanf(linea.c_str(), "%u %u %u %d %d", &enlace, &slot, &zancada, &minimo, &maximo) == 5 && enlace < 16) {
      r.zancada_vf[enlace] = zancada;
      r.minimo_vf[enlace] = minimo;
      r.maximo_vf[enlace] = maximo;
    }
  }
  // The range above is for fetches at the draw's own vertex index (r0.x as it comes in). A shader that computes the index
  // (Halo 3's particles: 4 vertices share one; meshes read through an index stream) reads anywhere: stride 0, the whole
  // buffer. Found in the text, so no compiled shader changes.
  if (vertices && r.buffers) {
    r.vf_calculados = VfCalculados(texto, r);
    for (uint32_t b = 0; b < 16; ++b) {
      if ((r.vf_calculados >> b) & 0x1) r.zancada_vf[b] = 0;
    }
  }
  std::string con_atributos;
  if (vertices && r.buffers) {
    const std::vector<LecturaVf> lecturas = LecturasPorAtributo(texto, r);
    if ((especializacion & kSpecAtributos) && !lecturas.empty()) {
      con_atributos = ConAtributos(texto, lecturas, r);
      texto = con_atributos;
    }
  }
  char cabecera[96];
  std::snprintf(cabecera, sizeof(cabecera), "#version 460\n#define G_ESPECIALIZACION 0x%08Xu\n", especializacion);
  r.glsl.reserve(texto.size() + 64);
  r.glsl = cabecera;
  r.glsl += texto;
  if (!vertices && (especializacion & kSpecSinSignos)) {
    // Here and not in the prelude: its hash stamps every cached shader (FijarSalCache).
    constexpr std::string_view kFuncion = "vec4 xeno_signos(vec4 v, int s) {";
    if (const size_t f = r.glsl.find(kFuncion); f != std::string::npos) {
      // The slot is a constant in every call: the front end drops the rest of the function for the others.
      const uint32_t con_signo = uint32_t(firmadas), escaladas = uint32_t(firmadas >> 32);
      constexpr std::string_view kPalabra = "uint w = NFSMW_COMPARTIDA_UINT(512 + (s & 31) * 4);";
      if (const size_t w = signos && con_signo ? r.glsl.find(kPalabra, f) : std::string::npos; w != std::string::npos) {
        std::string fixed_words = "uint w = ";
        for (uint32_t i = 0; i < 32; ++i) {
          if ((con_signo >> i) & 0x1) {
            fixed_words += "(s & 31) == " + std::to_string(i) + " ? " + std::to_string(signos[i] & kSignBits) + "u : ";
          }
        }
        r.glsl.replace(w, kPalabra.size(), fixed_words + "0u;");
      }
      r.glsl.insert(f + kFuncion.size(), con_signo ? " if (((" + std::to_string(con_signo) +
                                                         "u >> uint(s & 31)) & 1u) == 0u) return v;"
                                                   : std::string(" return v;"));
      const size_t fin = escaladas ? r.glsl.find("\n}\n", f) : std::string::npos;
      if (fin != std::string::npos) {
        // The scale goes after the signs: a function around the prelude's own.
        r.glsl.insert(fin + 3, "vec4 xeno_signos(vec4 v, int s) {\n  v = xeno_signos_0(v, s);\n  if (((" +
                                   std::to_string(escaladas) +
                                   "u >> uint(s & 31)) & 1u) != 0u) v *= exp2(float(int(NFSMW_COMPARTIDA_UINT(512 + "
                                   "(s & 31) * 4) << 16) >> 26));\n  return v;\n}\n");
        r.glsl.replace(f, std::string_view("vec4 xeno_signos").size(), "vec4 xeno_signos_0");
      }
    }
  }
  if (vertices && (especializacion & kSpecParche)) {
    constexpr std::string_view kR0 = "r0 = float4(float(XENO_INDICE_VERTICE), 0.0, 0.0, 0.0);", kR1 = "r1 = float4(0.0);";
    const size_t r0 = r.glsl.find(kR0);
    const size_t r1 = r0 == std::string::npos ? r0 : r.glsl.find(kR1, r0);
    if (r1 == std::string::npos) {
      r.error = "vertex shader de parches sin r0 y r1";
      r.glsl.clear();
      return r;
    }
    r.glsl.replace(r1, kR1.size(), "r1 = float4(float((gl_VertexID >> 16) + int(NFSMW_COMPARTIDA_UINT(488))), 0.0, 0.0, 0.0);");
    r.glsl.replace(r0, kR0.size(),
                   "r0 = float4(float(240 - ((gl_VertexID >> 8) & 255) - (gl_VertexID & 255)), float(gl_VertexID & 255), "
                   "float((gl_VertexID >> 8) & 255), 0.0) / 240.0;");
  }
  if (especializacion & kSpecLean) Lean(r.glsl);
  if (!vertices && (especializacion & kSpecPlainTargets)) PlainTargets(r.glsl);
  if (vertices && outputs_read != kAllOutputs) CutOutputs(r.glsl, outputs_read);
  BuscarComponentesDinamicos(r.glsl, r.avisos);
  return r;
}

}  // namespace rex::deko3d
