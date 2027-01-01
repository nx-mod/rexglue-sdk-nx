/**
 * @file        base/diario.cpp
 * @brief       The slowdown log (see rex/diario.h)
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/diario.h>

#include "core_settings.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <mutex>


#if defined(__SWITCH__)
extern "C" {
#include <switch/arm/counter.h>
}
#endif


namespace rex::diario {
namespace {

constexpr uint64_t kSegundo = 1'000'000'000ull;
constexpr uint64_t kHistoria = 40 * kSegundo;
constexpr uint64_t kAntes = 10 * kSegundo;        // what a fall is compared with
constexpr uint64_t kMinimoReferencia = 3 * kSegundo;
constexpr uint64_t kBajadaMaxima = 8 * kSegundo;  // longer than this is the new normal
constexpr uint64_t kEntreTirones = 2 * kSegundo;
constexpr uint64_t kEntreNormales = 60 * kSegundo;
constexpr uint64_t kMarca = 8 * kSegundo;
constexpr double kEntra = 0.75, kSale = 0.87;     // of the usual frame rate
constexpr double kTironMs = 100.0, kTironVeces = 3.0;
constexpr double kDibujosDeEscena = 100.0;        // fewer: a loading screen or a movie
constexpr float kSuspensionMs = 5000.0f;          // the console slept, or the game was in the background

// One writer (the drawing thread) and one reader (the profiler's).
constexpr size_t kAnillo = 1024;
std::array<Fotograma, kAnillo> g_anillo;
std::atomic<uint64_t> g_escritos{0};
uint64_t g_leidos = 0;

std::atomic<uint64_t> g_sd_bytes{0}, g_sd_ns{0};
std::atomic<uint64_t> g_juego_ns{0}, g_pantalla_ns{0};
std::atomic<int> g_pausas{0};
std::atomic<bool> g_marca{false};
std::atomic<uint32_t> g_anotados{0};
bool g_corte = true;  // the drawing thread's

std::mutex g_mapa_mutex;
std::string g_mapa;

__attribute__((format(printf, 2, 3))) void Anadir(std::string& s, const char* formato, ...) {
  char linea[512];
  va_list ap;
  va_start(ap, formato);
  const int n = std::vsnprintf(linea, sizeof(linea), formato, ap);
  va_end(ap);
  if (n > 0) {
    s.append(linea, std::min(size_t(n), sizeof(linea) - 1));
  }
}

}  // namespace

uint64_t AhoraNs() {
#if defined(__SWITCH__)
  return armTicksToNs(armGetSystemTick());
#else
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
#endif
}

namespace {
std::atomic<uint64_t> g_total_leidos{0};
}  // namespace
void ContarLeidos(uint64_t bytes) { g_total_leidos.fetch_add(bytes, std::memory_order_relaxed); }
uint64_t Leidos() { return g_total_leidos.load(std::memory_order_relaxed); }

bool Encendido() { return GetPerfSettings().registro_ralentizaciones.Get(); }
bool PerfilCpu() { return GetPerfSettings().perfil_cpu.Get(); }

bool Toca() {
  if (Encendido() && g_pausas.load(std::memory_order_relaxed) <= 0) {
    return true;
  }
  g_corte = true;
  return false;
}

void Apuntar(Fotograma f) {
  f.fin_ns = AhoraNs();
  f.sd_kb = uint32_t(g_sd_bytes.exchange(0, std::memory_order_relaxed) >> 10);
  f.sd_ms = float(double(g_sd_ns.exchange(0, std::memory_order_relaxed)) / 1e6);
  f.espera_juego_ms = float(double(g_juego_ns.exchange(0, std::memory_order_relaxed)) / 1e6);
  f.espera_pantalla_ms = float(double(g_pantalla_ns.exchange(0, std::memory_order_relaxed)) / 1e6);
  f.corte = g_corte;
  g_corte = false;
  const uint64_t i = g_escritos.load(std::memory_order_relaxed);
  g_anillo[i % kAnillo] = f;
  g_escritos.store(i + 1, std::memory_order_release);
}

void EsperaJuego(uint64_t ns) { g_juego_ns.fetch_add(ns, std::memory_order_relaxed); }
void EsperaPantalla(uint64_t ns) { g_pantalla_ns.fetch_add(ns, std::memory_order_relaxed); }

void Lectura(uint64_t bytes, uint64_t ns) {
  g_sd_bytes.fetch_add(bytes, std::memory_order_relaxed);
  g_sd_ns.fetch_add(ns, std::memory_order_relaxed);
}

void Fichero(std::string_view ruta) {
  if (!ruta.ends_with(".map")) {
    return;
  }
  const size_t barra = ruta.find_last_of("/\\");
  const std::string_view nombre = barra == std::string_view::npos ? ruta : ruta.substr(barra + 1);
  if (nombre == "shared.map" || nombre == "campaign.map") {
    return;  // what every level shares
  }
  std::lock_guard<std::mutex> cerrojo(g_mapa_mutex);
  g_mapa = nombre;
}

void Pausar(bool si) { g_pausas.fetch_add(si ? 1 : -1, std::memory_order_relaxed); }
void Marcar() { g_marca.store(true, std::memory_order_relaxed); }
uint32_t Anotados() { return g_anotados.load(std::memory_order_relaxed); }

bool Siguiente(Fotograma& f) {
  const uint64_t escritos = g_escritos.load(std::memory_order_acquire);
  if (g_leidos == escritos) {
    return false;
  }
  if (escritos - g_leidos > kAnillo / 2) {  // too far behind: the writer may be on top of it
    g_leidos = escritos - 1;
    f = g_anillo[g_leidos++ % kAnillo];
    f.corte = true;
    return true;
  }
  f = g_anillo[g_leidos++ % kAnillo];
  return true;
}

bool TomarMarca() { return g_marca.exchange(false, std::memory_order_relaxed); }
void SumarAnotado() { g_anotados.fetch_add(1, std::memory_order_relaxed); }

std::string Mapa() {
  std::lock_guard<std::mutex> cerrojo(g_mapa_mutex);
  return g_mapa;
}

// ---- The detector

void Detector::Empezar(uint64_t ns) {
  escena_ns_ = ns;
  bajada_ns_ = 0;
  referencia_ms_ = 0;
  callados_ = 0;
}

void Detector::Nuevo(const Fotograma& f) {
  if (f.corte || f.ms > kSuspensionMs || !escena_ns_) {
    Empezar(f.fin_ns);
    return;
  }
  historia_.push_back(f);
  while (historia_.front().fin_ns + kHistoria < f.fin_ns) {
    historia_.pop_front();
  }

  // The last second, without its hitches: one long frame is a hitch, not a lower frame rate.
  const double tiron_ms = referencia_ms_ > 0 ? std::max(kTironMs, kTironVeces * referencia_ms_) : 1e9;
  double ms = 0, dibujos = 0;
  uint32_t n = 0, todos = 0;
  for (auto it = historia_.rbegin(); it != historia_.rend() && it->fin_ns + kSegundo > f.fin_ns; ++it) {
    dibujos += it->dibujos;
    ++todos;
    if (it->ms < tiron_ms) {
      ms += it->ms;
      ++n;
    }
  }
  if (!todos || dibujos / todos < kDibujosDeEscena) {
    Empezar(f.fin_ns);
    return;
  }

  // The usual frame: the median of the ten seconds before this one, in this scene. Not while it is falling.
  if (!bajada_ns_ && f.fin_ns - ultima_referencia_ns_ >= kSegundo / 4) {
    ultima_referencia_ns_ = f.fin_ns;
    const uint64_t desde = std::max(escena_ns_, f.fin_ns > kAntes + kSegundo ? f.fin_ns - kAntes - kSegundo : 0);
    std::vector<float> v;
    double cubierto = 0;
    for (const Fotograma& h : historia_) {
      if (h.fin_ns > desde && h.fin_ns + kSegundo <= f.fin_ns) {
        v.push_back(h.ms);
        cubierto += h.ms;
      }
    }
    if (cubierto * 1e6 >= double(kMinimoReferencia)) {
      std::nth_element(v.begin(), v.begin() + ptrdiff_t(v.size() / 2), v.end());
      referencia_ms_ = v[v.size() / 2];
    }
  }
  if (referencia_ms_ <= 0) {
    return;
  }
  const uint64_t antes = std::max(escena_ns_, f.fin_ns > kAntes ? f.fin_ns - kAntes : 0);

  // A long frame that draws next to nothing is a loading screen coming up.
  if (f.ms >= tiron_ms && !bajada_ns_ && f.dibujos < kDibujosDeEscena) {
    return;
  }
  if (f.ms >= tiron_ms && !bajada_ns_) {
    if (f.fin_ns - ultimo_tiron_ns_ >= kEntreTirones) {
      const uint64_t desde = f.fin_ns - uint64_t(double(f.ms) * 1e6);
      listos_.push_back({Tipo::kTiron, std::min(antes, desde), desde, f.fin_ns, false, callados_});
      ultimo_tiron_ns_ = f.fin_ns;
      callados_ = 0;
    } else {
      ++callados_;
    }
    return;
  }

  const double media = n ? ms / n : f.ms;  // kept in ms: fps would count the hitches' time
  if (!bajada_ns_) {
    if (n >= 4 && media * kEntra > referencia_ms_) {
      // It starts at the first slow frame of the second that gave it away.
      bajada_ns_ = f.fin_ns;
      for (auto it = historia_.rbegin(); it != historia_.rend() && it->fin_ns + kSegundo > f.fin_ns; ++it) {
        if (it->ms * kSale > referencia_ms_) {
          bajada_ns_ = it->fin_ns - uint64_t(double(it->ms) * 1e6);
        }
      }
    } else if (f.fin_ns - escena_ns_ >= kAntes && f.fin_ns - ultimo_normal_ns_ >= kEntreNormales) {
      listos_.push_back({Tipo::kNormal, f.fin_ns - kAntes, f.fin_ns - kAntes, f.fin_ns, false, 0});
      ultimo_normal_ns_ = f.fin_ns;
    }
    return;
  }
  const bool recuperado = media * kSale <= referencia_ms_;
  if (recuperado || f.fin_ns - bajada_ns_ >= kBajadaMaxima) {
    const uint64_t a = std::max(escena_ns_, bajada_ns_ > kAntes ? bajada_ns_ - kAntes : 0);
    uint64_t fin = f.fin_ns;
    if (recuperado) {  // it was over at the last slow frame: the second's average only shows it now
      for (auto it = historia_.rbegin(); it != historia_.rend() && it->fin_ns > bajada_ns_; ++it) {
        if (it->ms * kSale > referencia_ms_) {
          fin = it->fin_ns;
          break;
        }
      }
    }
    listos_.push_back({Tipo::kBajada, std::min(a, bajada_ns_), bajada_ns_, fin, !recuperado, callados_});
    callados_ = 0;
    bajada_ns_ = 0;
    if (!recuperado) {
      Empezar(f.fin_ns);
    }
  }
}

bool Detector::Tomar(Suceso& s) {
  if (listos_.empty()) {
    return false;
  }
  s = listos_.front();
  listos_.pop_front();
  return true;
}

bool Detector::Marca(Suceso& s) const {
  if (historia_.empty()) {
    return false;
  }
  const uint64_t fin = historia_.back().fin_ns, primero = historia_.front().fin_ns;
  s = {};
  s.tipo = Tipo::kMarca;
  s.hasta_ns = fin;
  s.desde_ns = std::max(primero, fin > kMarca ? fin - kMarca : 0);
  s.antes_ns = std::max(primero, s.desde_ns > kAntes ? s.desde_ns - kAntes : 0);
  return true;
}

Resumen Detector::Resumir(uint64_t desde_ns, uint64_t hasta_ns) const {
  Resumen r;
  double ms = 0;
  for (const Fotograma& f : historia_) {
    if (f.fin_ns <= desde_ns || f.fin_ns > hasta_ns) {
      continue;
    }
    ++r.fotogramas;
    ms += f.ms;
    r.peor_ms = std::max(r.peor_ms, double(f.ms));
    r.gpu_ms += f.gpu_ms;
    r.espera_gpu_ms += f.espera_gpu_ms;
    r.grabar_ms += f.grabar_ms;
    r.espera_juego_ms += f.espera_juego_ms;
    r.espera_pantalla_ms += f.espera_pantalla_ms;
    r.dibujos += f.dibujos;
    r.copias += f.copias;
    r.texturas += f.texturas;
    r.subidos_mb += f.subidos_kb / 1024.0;
    r.compilados_acto += f.compilados_acto;
    r.compilados_fondo += f.compilados_fondo;
    r.sd_mb += f.sd_kb / 1024.0;
    r.sd_ms += f.sd_ms;
  }
  if (r.fotogramas) {
    const double n = r.fotogramas;
    for (double* v : {&r.gpu_ms, &r.espera_gpu_ms, &r.grabar_ms, &r.espera_juego_ms, &r.espera_pantalla_ms, &r.dibujos, &r.copias, &r.texturas, &r.subidos_mb}) {
      *v /= n;
    }
    r.ms = ms / n;
    r.segundos = ms / 1000.0;
    r.fps = ms > 0 ? n * 1000.0 / ms : 0;
  }
  return r;
}

std::vector<float> Detector::Duraciones(uint64_t desde_ns, uint64_t hasta_ns, size_t maximo) const {
  std::vector<float> v;
  for (const Fotograma& f : historia_) {
    if (f.fin_ns > desde_ns && f.fin_ns <= hasta_ns && v.size() < maximo) {
      v.push_back(f.ms);
    }
  }
  return v;
}

// ---- The words

std::string Causa(Tipo tipo, const Resumen& a, const Resumen& d, const Consola& ca, const Consola& cd,
                  const std::vector<Hilo>& hilos) {
  std::string s;
  const auto y = [&s] { s += s.empty() ? "" : " ; "; };
  const bool comparar = tipo != Tipo::kNormal && a.fotogramas > 0;
  if (d.compilados_acto) {
    y();
    Anadir(s, "%u shader(s) compile(s) pendant le jeu, qui attend", d.compilados_acto);
  }
  if (ca.cpu_mhz && cd.cpu_mhz && cd.cpu_mhz < ca.cpu_mhz * 0.9) {
    y();
    Anadir(s, "la console a ralenti le processeur (%d -> %d MHz)", ca.cpu_mhz, cd.cpu_mhz);
  }
  if (ca.gpu_mhz && cd.gpu_mhz && cd.gpu_mhz < ca.gpu_mhz * 0.9) {
    y();
    Anadir(s, "la console a ralenti la puce graphique (%d -> %d MHz)", ca.gpu_mhz, cd.gpu_mhz);
  }
  const bool gpu = tipo != Tipo::kTiron && d.ms > 0 && d.gpu_ms >= 0.85 * d.ms;
  if (gpu) {
    y();
    Anadir(s, "la puce graphique est a fond (%.0f ms sur %.0f par image)", d.gpu_ms, d.ms);
  }
  const Hilo* lleno = nullptr;
  for (const Hilo& h : hilos) {
    if (h.cpu >= 88 && (!lleno || h.cpu > lleno->cpu)) {
      lleno = &h;
    }
  }
  if (lleno) {
    y();
    Anadir(s, "le processeur : le fil \"%s\" occupe un coeur entier (%.0f %%)", lleno->nombre.c_str(), lleno->cpu);
  }
  if (d.segundos > 0 && d.sd_ms > 300.0 * d.segundos && (!comparar || a.segundos <= 0 ||
                                                         d.sd_ms / d.segundos > 1.5 * a.sd_ms / a.segundos)) {
    y();
    Anadir(s, "beaucoup de lectures de la carte SD (%.0f Mo, %.0f ms)", d.sd_mb, d.sd_ms);
  }
  if (comparar && a.dibujos > 0 && d.dibujos > 1.3 * a.dibujos) {
    y();
    Anadir(s, "la scene demande plus de dessins (%.0f -> %.0f)", a.dibujos, d.dibujos);
  }
  return s.empty() ? "pas evidente : personne n'est a fond, voir les piles" : s;
}

std::string Texto(uint32_t numero, const Suceso& s, const Detector& det, const Consola& ca, const Consola& cd,
                  const std::vector<Hilo>& hilos, uint64_t inicio_ns) {
  const Resumen a = det.Resumir(s.antes_ns, s.desde_ns), d = det.Resumir(s.desde_ns, s.hasta_ns);
  const bool comparar = s.tipo != Tipo::kNormal && a.fotogramas > 0;
  const uint64_t t = s.desde_ns > inicio_ns ? (s.desde_ns - inicio_ns) / kSegundo : 0;
  const std::string mapa = Mapa();
  std::string r;
  static constexpr const char* kTipos[] = {"ETAT HABITUEL", "BAISSE", "A-COUP", "MOMENT NOTE"};
  Anadir(r, "#%u %s a %u min %02u s | niveau %s | ", numero, kTipos[size_t(s.tipo)], unsigned(t / 60), unsigned(t % 60),
         mapa.empty() ? "?" : mapa.c_str());
  if (s.tipo == Tipo::kTiron) {
    Anadir(r, "une image de %.0f ms, au lieu de %.0f", d.peor_ms, a.ms);
  } else if (comparar) {
    Anadir(r, "%.1f -> %.1f images/s pendant %.1f s%s, pire image %.0f ms", a.fps, d.fps, d.segundos,
           s.sigue ? " (et ca continue)" : "", d.peor_ms);
  } else {
    Anadir(r, "%.1f images/s, pire image %.0f ms", d.fps, d.peor_ms);
  }
  if (s.callados) {
    Anadir(r, " | %u autre(s) a-coup(s) depuis le precedent", s.callados);
  }
  Anadir(r, "\n   cause probable : %s\n", Causa(s.tipo, a, d, ca, cd, hilos).c_str());
  Anadir(r, "   par image                   %8s %8s\n", comparar ? "avant" : "", "ici");
  const auto fila = [&](const char* nombre, double x, double z, int decimales) {
    if (comparar) {
      Anadir(r, "     %-25s %8.*f %8.*f\n", nombre, decimales, x, decimales, z);
    } else {
      Anadir(r, "     %-25s %8s %8.*f\n", nombre, "", decimales, z);
    }
  };
  fila("duree (ms)", a.ms, d.ms, 1);
  fila("puce graphique (ms)", a.gpu_ms, d.gpu_ms, 1);
  fila("attente du GPU (ms)", a.espera_gpu_ms, d.espera_gpu_ms, 1);
  fila("preparer les dessins (ms)", a.grabar_ms, d.grabar_ms, 1);
  fila("attente du jeu (ms)", a.espera_juego_ms, d.espera_juego_ms, 1);
  fila("attente de l'ecran (ms)", a.espera_pantalla_ms, d.espera_pantalla_ms, 1);
  fila("dessins", a.dibujos, d.dibujos, 0);
  fila("copies d'ecran", a.copias, d.copias, 1);
  fila("textures envoyees", a.texturas, d.texturas, 1);
  fila("Mo de textures", a.subidos_mb, d.subidos_mb, 2);
  Anadir(r, "   en tout : %u shader(s) compile(s) en attendant, %u en fond ; carte SD %.1f Mo en %.0f ms\n",
         d.compilados_acto, d.compilados_fondo, d.sd_mb, d.sd_ms);
  Anadir(r, "   console : %s, processeur %d MHz, puce graphique %d MHz, %.0f C", cd.sobremesa ? "sur la tele" : "portable",
         cd.cpu_mhz, cd.gpu_mhz, cd.grados);
  if (comparar && ca.cpu_mhz) {
    Anadir(r, " (avant : %d, %d, %.0f C)", ca.cpu_mhz, ca.gpu_mhz, ca.grados);
  }
  r += "\n   images (ms) :";
  for (float ms : det.Duraciones(s.desde_ns, s.hasta_ns, 90)) {
    Anadir(r, " %.0f", double(ms));
  }
  r += "\n";
  return r;
}

}  // namespace rex::diario
