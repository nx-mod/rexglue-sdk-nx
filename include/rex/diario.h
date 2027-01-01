/**
 * @file        rex/diario.h
 * @brief       The slowdown log: when the frame rate falls, what the frames before and during it were made of
 *
 * Off unless `perf.registro_ralentizaciones` is set (it can change while playing). The renderer notes one line of numbers per
 * frame; a detector finds the falls and the hitches; the console's profiler thread (ui/switch_perf.cpp) adds which
 * thread was busy and where, and writes logs/rex/ralentissements.log. Averages over ten seconds hide exactly this.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

#include <rex/platform.h>

namespace rex::diario {

// Bytes read from the title's files since the program started: whether the game is loading, and how fast. Always counted.
REX_API void ContarLeidos(uint64_t bytes);
REX_API uint64_t Leidos();

// One presented frame.
struct Fotograma {
  uint64_t fin_ns = 0;  // when it was presented (AhoraNs)
  float ms = 0;         // since the one before
  float gpu_ms = 0;     // GPU time that finished being measured in it
  float espera_gpu_ms = 0;  // the drawing thread waiting for the GPU
  float grabar_ms = 0;      // the drawing thread preparing draws
  float espera_juego_ms = 0;     // the drawing thread with nothing to do: the game has not sent it yet
  float espera_pantalla_ms = 0;  // the drawing thread held by the game until the screen refreshes
  uint32_t dibujos = 0, copias = 0, texturas = 0;
  uint32_t subidos_kb = 0;
  uint32_t compilados_acto = 0, compilados_fondo = 0;  // shaders: blocking the drawing thread, and not
  uint32_t sd_kb = 0;
  float sd_ms = 0;
  bool corte = false;  // the frame before was not noted: nothing to compare with
};

REX_API uint64_t AhoraNs();

// ---- Who notes
REX_API bool Encendido();             // the setting
REX_API bool PerfilCpu();             // perf.perfil_cpu: the 1 ms sampler of switch_perf.cpp
REX_API bool Toca();                  // ask before Apuntar, on every frame: false while off or paused
REX_API void Apuntar(Fotograma f);    // the drawing thread only. fin_ns, sd_*, corte and the two waits are filled in here
REX_API void EsperaJuego(uint64_t ns);
REX_API void EsperaPantalla(uint64_t ns);
REX_API void Lectura(uint64_t bytes, uint64_t ns);
REX_API void Fichero(std::string_view ruta);  // a game file was opened: a .map says where the player is
REX_API void Pausar(bool si);         // while the menu covers the game
REX_API void Marcar();                // "note this moment"
REX_API uint32_t Anotados();          // entries written since the start

// ---- Who reads (one thread)
bool Siguiente(Fotograma& f);
REX_API bool TomarMarca();
void SumarAnotado();
std::string Mapa();

struct Resumen {
  uint32_t fotogramas = 0;
  double segundos = 0, fps = 0, ms = 0, peor_ms = 0;  // ms and the rest: per frame
  double gpu_ms = 0, espera_gpu_ms = 0, grabar_ms = 0, espera_juego_ms = 0, espera_pantalla_ms = 0, dibujos = 0, copias = 0, texturas = 0, subidos_mb = 0;
  uint32_t compilados_acto = 0, compilados_fondo = 0;  // in all
  double sd_mb = 0, sd_ms = 0;                         // in all
};

enum class Tipo { kNormal, kBajada, kTiron, kMarca };

struct Suceso {
  Tipo tipo = Tipo::kNormal;
  uint64_t antes_ns = 0, desde_ns = 0, hasta_ns = 0;  // before: [antes, desde); during: [desde, hasta]
  bool sigue = false;       // it was still slow when it was written down
  uint32_t callados = 0;    // hitches since the last one written, too close to it
};

class Detector {
 public:
  void Nuevo(const Fotograma& f);
  bool Tomar(Suceso& s);
  bool Marca(Suceso& s) const;  // the last seconds, whatever happened in them
  // Frames that ended in (desde, hasta].
  Resumen Resumir(uint64_t desde_ns, uint64_t hasta_ns) const;
  std::vector<float> Duraciones(uint64_t desde_ns, uint64_t hasta_ns, size_t maximo) const;
  double ReferenciaMs() const { return referencia_ms_; }

 private:
  void Empezar(uint64_t ns);

  std::deque<Fotograma> historia_;
  std::deque<Suceso> listos_;
  uint64_t escena_ns_ = 0;  // since when there is a scene to compare within
  uint64_t bajada_ns_ = 0;  // the fall being followed, 0 = none
  uint64_t ultimo_tiron_ns_ = 0, ultimo_normal_ns_ = 0, ultima_referencia_ns_ = 0;
  uint32_t callados_ = 0;
  double referencia_ms_ = 0;
};

// The console's state, and a thread's share of one core. 0 = not known.
struct Consola {
  int cpu_mhz = 0, gpu_mhz = 0;
  double grados = 0;
  bool sobremesa = false;
};
struct Hilo {
  std::string nombre;
  double cpu_antes = -1, cpu = -1;  // % of a core, -1 = not known
};

// The likely cause, in words for the player.
std::string Causa(Tipo tipo, const Resumen& antes, const Resumen& durante, const Consola& c_antes,
                  const Consola& c_durante, const std::vector<Hilo>& hilos);
// The whole entry but the stacks. inicio_ns: when the game started.
std::string Texto(uint32_t numero, const Suceso& s, const Detector& d, const Consola& c_antes, const Consola& c_durante,
                  const std::vector<Hilo>& hilos, uint64_t inicio_ns);

}  // namespace rex::diario
