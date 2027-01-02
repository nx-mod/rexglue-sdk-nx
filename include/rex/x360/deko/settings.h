/**
 * @file        x360/deko/settings.h
 * @brief       Settings of the deko3d renderer, in the scope gpu.deko
 */

#pragma once

#include <string>

#include <rex/setting.h>
#include <rex/settings_registry.h>
#include <rex/types.h>

namespace rex::x360 {

class DekoSettings final : public SettingOwner {
 public:
  DekoSettings() : SettingOwner("gpu.deko") {}

  REX_SETTING(
      bool, zcull, true,
      "The GPU's hierarchical depth cull (ZCULL) on the graphics queue. Testing: Halo 3 tests "
      "depth GREATER_EQUAL (reversed depth), which a ZCULL set up for LESS would cull wrongly",
      kInitOnly);
  REX_SETTING(
      bool, bandas_profundidad, false,
      "Testing: depth resolves of predicated-tiling bands into one texture, as the color ones",
      kInitOnly);
  REX_SETTING(
      std::string, ver_resueltas, "",
      "Diagnostic: resolved texture addresses in hex, comma-separated (e.g. 044B0000,04780000); "
      "the screen shows the front buffer and then each of them in turn, 4 s each",
      kInitOnly);
  REX_SETTING(
      bool, edram_baldosas, false,
      "Testing: EDRAM tile ownership (TraerBaldosas): a target copies in the tiles other targets "
      "wrote over it. Costly (many small copies a frame) and not shown to help Halo 3 yet",
      kInitOnly);
  REX_SETTING(i32, volcar_pasos, 0,
              "Diagnostic: how many capture frames (nfsmw_captura_cada_s) of each kind, menu "
              "(under 1000 draws) and game, get every resolve written shrunk to 288x160 as "
              "capturas/paso_*.ppm; 0 = off",
              kInitOnly);
  REX_SETTING(bool, exportacion_memoria, true,
              "Memory export (Halo 3's particles, light visibility tests, water): the vertex "
              "shaders' writes to memory reach guest memory. false = dropped, as before");
  REX_SETTING(bool, msaa_real, true,
              "4x MSAA passes drawn into real 4x images (pixel shaders once a pixel, as the Xenos) "
              "instead of straight into sample space (once a sample); the targets go back to "
              "sample space where the pass ends",
              kInitOnly);
  REX_SETTING(i32, fotogramas_en_vuelo, 1,
              "Frames the game may record ahead of the one the GPU finishes: each one more is a "
              "frame later to the screen and no faster once the GPU is the limit. 0 = only the "
              "work slots limit it",
              Range{0, 3}, kInitOnly);
  REX_SETTING(bool, destinos_flotantes, false,
              "Testing: 64-bit render targets and resolves as RGBA16F instead of RGBA8 (Halo 3's "
              "exposure chain); off = everything RGBA8 as before",
              kInitOnly);
  REX_SETTING(bool, ps_solo_alfa, true,
              "Renderizador nativo: en las pasadas sin destino de color, el pixel shader sin las "
              "escrituras de color (queda la prueba de alfa)");
  REX_SETTING(i32, ps_solo_alfa_alternar_s, 0,
              "Renderizador nativo (prueba): con N > 0 alterna cada N segundos el pixel shader con "
              "y sin las escrituras de color en las pasadas sin color");
  REX_SETTING(bool, sombras_sin_vegetacion, true,
              "No dibujar en el mapa de sombras lo que lleva prueba de alfa: arboles, arbustos y "
              "vallas de alambre. Los arboles dejan de proyectar sombra");
  REX_SETTING(bool, rampa_gamma, true,
              "Renderizador nativo: aplica en la salida la rampa de gamma que carga el juego, como "
              "la pantalla de la Xbox 360 (sin ella, los medios tonos y las sombras salen mas "
              "oscuros). false: la imagen tal cual, como antes de la build 137",
              kInitOnly);
  REX_SETTING(i32, leer_resueltas_texels, 4096,
              "Renderizador nativo: las texturas resueltas de hasta estos texels se copian tambien "
              "a la memoria del invitado, que el juego lee para su exposicion (0 = ninguna; 4096 = "
              "64x64, las que usa la exposicion; 57600 = 320x180)");
  REX_SETTING(bool, saltar_borrados_repetidos, true,
              "Renderizador nativo (20/09 noche): saltarse un borrado cuando el destino ya esta "
              "borrado con ese mismo valor y no se ha dibujado nada desde entonces. No cambia ni "
              "un pixel; 'borrados saltados' en el informe C2 dice cuantos se ahorran");
  REX_SETTING(bool, resolver_sin_copia, true,
              "Renderizador nativo (17/09, build 154; por defecto desde la 161, medido en consola: "
              "-2,36 ms de los 7,41 de copias): al resolver un destino entero a una textura del "
              "mismo tamano y formato, intercambia las imagenes en vez de copiar los pixeles");
  REX_SETTING(bool, intercambiar_sin_borrado, true,
              "Renderizador nativo (20/09): intercambiar la imagen tambien cuando la orden de "
              "resolve no borra el destino. Se lleva por delante la copia de 1600x1600 del segundo "
              "mapa de sombras (2,4 ms reales). Si el juego dibuja encima sin borrar, se restaura");
  REX_SETTING(bool, sombra_minimo, true,
              "Renderizador nativo (25/09, build 184): el mapa de sombras del mundo ya no se "
              "restaura copiando 1600x1600; los coches se dibujan sobre el destino borrado y el "
              "mundo muestrea el minimo de las dos texturas. Misma imagen. Necesita la biblioteca "
              "con tfetch2DSombraMin. Se comprueba sola. false = copiar como antes");
  REX_SETTING(bool, frontal_perezoso, true,
              "Renderizador nativo (25/09, build 184): el Swap pinta el frontal desde su destino "
              "de render en vez de copiarlo antes a la textura. Misma imagen; con FXAA se copia "
              "como siempre. false = copiar siempre");
  // deko3d only.
  REX_SETTING(bool, borrar_area_util, true,
              "deko3d: los borrados solo cubren las filas que el juego usa del destino (la escena "
              "de 1280x720 vive en un destino de 1280x1280); si algo llega mas abajo, esa banda se "
              "borra antes. Misma imagen. false = borrar el destino entero");
  REX_SETTING(
      bool, borrado_color_aplazado, true,
      "deko3d: el borrado de un destino de color se hace al volver a usarlo, como el de "
      "profundidad (y deja pintar el frontal desde el destino). false = se borra en el acto");
  REX_SETTING(bool, borrado_z_aplazado, true,
              "deko3d: el borrado de una profundidad se hace al volver a usarla para dibujar, "
              "justo despues de enlazarla, para que el ZCULL (que deko3d tira al cambiar de "
              "profundidad) empiece el pase valido. false = se borra en el acto");
  REX_SETTING(bool, compresion_profundidad, true,
              "deko3d: los destinos de profundidad (y sus texturas resueltas) con compresion por "
              "hardware: menos ancho de banda en la escena y borrados casi gratis. Sus copias van "
              "por el motor 3D. false = sin comprimir, como antes",
              kInitOnly);
  REX_SETTING(bool, compresion_color, true,
              "deko3d: los destinos de color con compresion por hardware "
              "(DkImageFlags_HwCompression), como SwitchWakerHD. false = sin comprimir",
              kInitOnly);
  REX_SETTING(
      i32, subida_mb, 32,
      "deko3d: MB del anillo de subida por ranura de trabajo (vertices, indices, constantes y "
      "texturas). Si un fotograma no cabe se envia y sigue en la siguiente ranura",
      Range{8, 128}, kInitOnly);
  REX_SETTING(bool, anotar_planos, false,
              "Diagnostic: the flat draws in the log, their shaders' text in logs/rex, and the state of the "
              "frame every 300 in rex_stderr.log. Each one is a write to the SD card from the drawing "
              "thread, a hitch of 0.1 to 0.2 s",
              kInitOnly);
  REX_SETTING(i32, perfil_gpu_s, 20,
              "deko3d: cada cuantos segundos se mide un fotograma dibujo a dibujo en la GPU (una "
              "marca de tiempo antes y despues de cada dibujo; ese fotograma va algo mas lento) "
              "para el informe de pases y shaders mas caros. 0 = nunca");
  REX_SETTING(bool, perfil_barrera, true,
              "deko3d: en el fotograma medido, el primer dibujo de cada pase se mide despues de "
              "que la GPU acabe todo lo anterior (una barrera completa), para no contarle trabajo "
              "ajeno (copias, borrados, esperas)");
  REX_SETTING(bool, perfil_variantes, true,
              "deko3d: en el fotograma medido, los dibujos a pantalla completa con texturas que se "
              "pueden repetir se dibujan ademas con el sampler 0, con texturas vacias de 1x1 y "
              "escribiendo solo el destino 0, antes de su copia real: que parte de su coste es el "
              "muestreo, la lectura o la salida");
  REX_SETTING(i32, geometria_mb, 64,
              "deko3d: MB para los vertices e indices que se repiten entre fotogramas "
              "(nfsmw_dk_geometria.h): un rango visto dos veces con el mismo contenido (XXH3) se "
              "queda y los dibujos siguientes lo usan sin copiarlo ni convertirlo. 0 = apagado, "
              "todo al anillo como antes",
              Range{0, 256}, kInitOnly);
  REX_SETTING(
      bool, geometria_muestreo, true,
      "deko3d: los rangos guardados se recomprueban leyendo 1 de cada 8 lineas de 64 bytes "
      "(rotando, asi cada linea se lee al menos cada 8 fotogramas) mas la primera y la ultima, en "
      "vez de todo. Las 20000 primeras comprobaciones hacen tambien la huella completa: con un "
      "solo desacuerdo se apaga solo. false = huella completa cada fotograma",
      kInitOnly);
  REX_SETTING(bool, sin_prueba_profundidad, false,
              "Diagnostic: every depth test passes (writes stay as the game asks)", kInitOnly);
  REX_SETTING(bool, sin_estencil, false,
              "Diagnostic: stencil tests off (Halo 3's stencil is written through a colour view, "
              "not carried over yet)",
              kInitOnly);
  REX_SETTING(
      bool, inv_tamano_tex, true,
      "Renderizador nativo (18/09, build 164): los shaders toman 1/tamano de textura de las "
      "constantes en vez de preguntarselo a la textura en cada muestreo con desplazamiento",
      kInitOnly);
  REX_SETTING(bool, pcf_barato, true,
              "Renderizador nativo (20/09): un solo muestreo del mapa de sombras en vez del patron "
              "3x3 a medio texel",
              kInitOnly);
  REX_SETTING(i32, sombras_sesgo_pendiente, 20,
              "Renderizador nativo (25/09, build 181): desplazamiento de profundidad por pendiente "
              "en el mapa de sombras, en decimas (20 = 2,0). Quita el acne. Se cambia en marcha",
              Range{0, 200});
  REX_SETTING(i32, sombras_sesgo_constante, 0,
              "Renderizador nativo (25/09, build 181): desplazamiento de profundidad constante en "
              "el mapa de sombras, en miles de unidades de 24 bits (1 = 1000). 0 = sin constante. "
              "Se cambia en marcha",
              Range{0, 1000});
  REX_SETTING(
      bool, diag_combinaciones, false,
      "Diagnostico: una linea en stderr (logs/rex/rex_stderr.log, sobrevive al cierre) por cada "
      "combinacion nueva de shaders, mezcla y texturas de un dibujo. Para encontrar el dibujo de "
      "un fallo que se ve un momento (el cristal roto del final de la introduccion)",
      kInitOnly);
  REX_SETTING(i32, diag_ps, -1,
              "Diagnostico: para los dibujos de este pixel shader (su numero n de la biblioteca) "
              "con una textura de 512 o mas de ancho, vuelca 1 MB de la memoria de esa textura a "
              "logs/rex/ cada vez que su contenido cambia (12 como mucho) y escribe en stderr su "
              "umbral y funcion de alfa y sus constantes c0-c3. -1 = apagado",
              kInitOnly);
  REX_SETTING(bool, saltar_invisibles, true,
              "Renderizador nativo (20/09): saltarse los dibujos que no pueden cambiar ni un pixel "
              "(mezcla que copia el destino, o prueba de alfa con la funcion NUNCA)");
  REX_SETTING(
      bool, sin_desenfoque, true,
      "Quitar el desenfoque radial de la composicion final. Son 7 de los 12 muestreos del unico "
      "cuadrilatero a pantalla completa del posproceso (1,5-2,0 ms reales). Se pierde el "
      "difuminado de los bordes al acelerar y con el NOS: la imagen queda mas nitida");
  REX_SETTING(
      bool, z_temprana, true,
      "Renderizador nativo (20/09): en los dibujos que prueban la profundidad pero NO la escriben "
      "(humo, particulas, cristales, calcomanias), declarar EarlyFragmentTests en el pixel shader "
      "para que la GPU pruebe la profundidad ANTES de sombrear en vez de despues");
  REX_SETTING(
      bool, cielo_aplazado, true,
      "Renderizador nativo (22/09): aplazar el dibujo del cielo hasta despues de los opacos del "
      "mismo pase, en vez de dibujarlo el primero sobre un Z-buffer vacio. Es un solo dibujo opaco "
      "que prueba la profundidad y no la escribe, asi que la imagen es identica");
  REX_SETTING(bool, vertices_por_atributos, true,
              "deko3d: a translated vertex shader reads its vertices through the GPU's vertex "
              "attributes where it can, instead of loading and decoding them in its code",
              kInitOnly);
  REX_SETTING(bool, constantes_por_diferencias, true,
              "deko3d: las constantes de los shaders se mandan por diferencias (solo los registros "
              "que cambiaron, dentro de la lista de comandos) en vez de copiar el bloque entero en "
              "cada dibujo. false = copiar",
              kInitOnly);
  REX_SETTING(bool, sin_ps_sin_color, true,
              "Renderizador nativo (17/09, build 157): en los dibujos que no escriben ningun "
              "color, sin etapa de fragmentos si el pixel shader no puede descartar pixeles");
  // deko3d only.
  REX_SETTING(bool, diagnostico_magenta, false,
              "Testing: every pixel shader writes opaque magenta to all its outputs, to see where "
              "the geometry lands whatever the shading does",
              kInitOnly);
  REX_SETTING(bool, compilar_solo_en_fondo, false,
              "deko3d: no shader is compiled on the spot; a draw whose shader is not in the DKSH "
              "cache is skipped while the worker compiles it (Halo 3, with no offline cache)",
              kInitOnly);
  REX_SETTING(bool, compilar_en_fondo, true,
              "deko3d: la variante exacta de un vertex shader que no esta en la cache se compila "
              "en segundo plano; mientras, dibuja la que conserva todos los interpoladores. false "
              "= se compila en el acto",
              kInitOnly);
  REX_SETTING(bool, mipmaps, true,
              "Renderizador nativo: sube los niveles de mip que trae el juego (como en la Xbox "
              "360). false: solo el nivel base, como antes de la build 136",
              kInitOnly);
  REX_SETTING(bool, keep_whole_textures, true,
              "A texture the game draws from its second level on for a while, to save memory, keeps its first one, "
              "instead of turning blurred and back");
  REX_SETTING(i32, anisotropico, 0,
              "Renderizador nativo (25/09, build 179): filtrado anisotropico de las texturas del "
              "mundo (samplers lineales con mips). 0 = como la Xbox 360 (trilineal, borroso de "
              "lado y a lo lejos); 2, 4, 8 o 16 = mas nitido de lado, algo mas de GPU",
              Range{0, 16}, kInitOnly);
  REX_SETTING(i32, texturas_mb_max, 512,
              "Renderizador nativo: MB de la cache de texturas antes de soltar las que no se usan "
              "desde hace 120 fotogramas (hasta quedar en el 75 %)",
              Range{64, 2048});
  // The Vulkan path's texture checks, same names and defaults (nfsmw_nativo_dibujos.cpp is not in
  // the deko3d build).
  REX_SETTING(
      i32, huellas_muestreo, 8,
      "Renderizador nativo: las texturas ESTABLES se recomprueban con la huella de una muestra "
      "(primer y ultimo bloque de 4 KB y 1 de cada 8, base y mips) en vez de con todos sus bytes; "
      "si la muestra cambia se sigue por el camino completo. N = 1 de cada N recomprobaciones de "
      "cada textura sigue siendo completa, y las 3000 primeras hacen las dos huellas: con un solo "
      "desacuerdo se apaga solo. 0 = siempre la huella completa",
      Range{0, 64});
  REX_SETTING(
      i32, huellas_kb_fotograma, 6144,
      "Renderizador nativo: KB de memoria del invitado que las comprobaciones de texturas estables "
      "pueden leer en un fotograma; las que no caben esperan 1-2 fotogramas (8 veces seguidas como "
      "mucho). Reparte las comprobaciones que coincidian en el mismo fotograma. 0 = sin limite");
  REX_SETTING(bool, export_esperar, false,
              "Diagnostic: a draw that reads what an earlier frame's memory export writes waits for "
              "the GPU to finish that frame, instead of reading the state before it. Slow",
              kInitOnly);
  REX_SETTING(bool, frontal_10_bits, true,
              "The 2_10_10_10 front buffer in 10 bits a channel, as on the Xbox 360, instead of 8: a "
              "game that draws its last frame into the next one adds up the rounding",
              kInitOnly);
  REX_SETTING(bool, export_cpu, true,
              "Draws whose vertex shader writes guest memory (Halo 3's particles and water detail) "
              "run on the CPU, so the draws after them read what they wrote. false = on the GPU, a "
              "few frames late",
              kInitOnly);
  REX_SETTING(bool, contar_oclusion, true,
              "The game's occlusion queries (Halo 3 fades its light glows by them) are answered with the "
              "samples the GPU counted, a few frames late. false = everything is visible, also "
              "through walls");
  REX_SETTING(bool, parches, true,
              "Triangle patches with adaptive tessellation (Halo 3's water). false = not drawn");
  REX_SETTING(bool, exponente_texturas, true,
              "The power of two by which a texture's fetch constant scales what is read "
              "(exp_adjust), as on the Xbox 360. Needs sin_codigo_de_signos",
              kInitOnly);
  REX_SETTING(bool, sin_codigo_de_signos, true,
              "Pixel shaders with the signed-texture code only for the draw's textures that have "
              "signs: the same image, less code. false = the general version always");
  REX_SETTING(bool, lighter_shaders, true,
              "Shaders without the work that changes nothing: vertex outputs the pixel shader does not read, the test of each "
              "constant's index, factors that are 1. The same image, less code. false = the general versions");
  REX_SETTING(bool, muestras_4x, false,
              "The scene's 4x MSAA surfaces (Halo 3's main menu, 2320 samples wide) with their four samples a pixel. "
              "false: one, a quarter of the pixels to blend, clear and copy, without the smooth edges",
              kInitOnly);
  REX_SETTING(i32, escena_octavos, 8,
              "The size the game's scene is drawn at, in eighths of its own on each side: 8 = as the Xbox 360 (1152x640 "
              "in Halo 3), 6 = 864x480. What it reads back or draws small keeps its size. 0 = automatic: 8 down to 6 as the "
              "GPU keeps up",
              Range{0, 8});
  REX_SETTING(bool, anisotropico_del_juego, true,
              "The anisotropic filtering the game asks for in each texture, as on the Xbox 360. "
              "false = trilinear");
};

/** The settings of the process. The driver module registers them. */
DekoSettings& GetDekoSettings();

/** Lets a config file written for the earlier SDK keep its names, such as deko_zcull. */
void AddOldSettingNames(ISettingsRegistry& registry);

}  // namespace rex::x360
