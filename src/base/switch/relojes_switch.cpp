// See rex/ui/relojes_consola.h.

#include <rex/platform.h>
#include <rex/ui/relojes_consola.h>

#include "../core_settings.h"


#if REX_PLATFORM_SWITCH

#include <switch.h>

#include <cstdio>
#include <mutex>

namespace rex::ui::relojes_consola {
namespace {

std::mutex g_puerta;
int g_fallos = 0;
constexpr int kMaxFallos = 3;            // refused three times in a row: not asked again
constexpr u64 kRespiroNs = 2'000'000;    // pcv takes a closed connection back when it gets to it

struct Guardado {
  u64 ns = 0;
  uint32_t hz = 0;
};
Guardado g_guardado[3];
u64 g_grados_ns = 0;
bool g_con_placa = false;
float g_soc = 0, g_placa = 0;

u64 Ahora() {
  return armTicksToNs(armGetSystemTick());
}

bool Reciente(u64 ns, uint32_t edad_ms) {
  return edad_ms && ns && Ahora() - ns < u64(edad_ms) * 1'000'000u;
}

template <typename F>
bool ConSesion(Modulo modulo, F&& hacer) {
  static constexpr PcvModuleId kIds[3] = {PcvModuleId_CpuBus, PcvModuleId_GPU, PcvModuleId_EMC};
  if (!GetPerfSettings().relojes_consola.Get() || g_fallos >= kMaxFallos) {
    return false;
  }
  bool ok = false;
  ::Result r = clkrstInitialize();
  if (R_SUCCEEDED(r)) {
    ClkrstSession sesion{};
    r = clkrstOpenSession(&sesion, kIds[int(modulo)], 3);
    if (R_SUCCEEDED(r)) {
      ok = hacer(sesion);
      clkrstCloseSession(&sesion);
    }
    clkrstExit();
    svcSleepThread(kRespiroNs);
  }
  if (R_SUCCEEDED(r)) {
    g_fallos = 0;
  } else if (++g_fallos == kMaxFallos) {
    std::fprintf(stderr, "[relojes] the system refuses its clocks (0x%X): not asked again\n", r);
  }
  return ok;
}

}  // namespace

bool Leer(Modulo modulo, uint32_t& hz, uint32_t edad_ms) {
  std::lock_guard<std::mutex> cierre(g_puerta);
  Guardado& g = g_guardado[int(modulo)];
  if (Reciente(g.ns, edad_ms)) {
    hz = g.hz;
    return true;
  }
  u32 leido = 0;
  if (!ConSesion(modulo, [&](ClkrstSession& s) { return R_SUCCEEDED(clkrstGetClockRate(&s, &leido)); })) {
    hz = 0;
    return false;
  }
  g = {Ahora(), leido};
  hz = leido;
  return true;
}

bool Fijar(Modulo modulo, uint32_t hz) {
  std::lock_guard<std::mutex> cierre(g_puerta);
  g_guardado[int(modulo)].ns = 0;
  return ConSesion(modulo, [&](ClkrstSession& s) { return R_SUCCEEDED(clkrstSetClockRate(&s, hz)); });
}

bool Temperatura(float& soc, float* placa, uint32_t edad_ms) {
  std::lock_guard<std::mutex> cierre(g_puerta);
  if (!(Reciente(g_grados_ns, edad_ms) && (g_con_placa || !placa))) {
    const auto leer = [](TsDeviceCode donde, float& grados) {
      TsSession s{};
      if (R_FAILED(tsOpenSession(&s, donde))) {
        return false;
      }
      const bool ok = R_SUCCEEDED(tsSessionGetTemperature(&s, &grados));
      tsSessionClose(&s);
      return ok;
    };
    if (!GetPerfSettings().relojes_consola.Get() || R_FAILED(tsInitialize())) {
      return false;
    }
    const bool ok = leer(TsDeviceCode_LocationExternal, g_soc) &&
                    (!placa || leer(TsDeviceCode_LocationInternal, g_placa));
    tsExit();
    if (!ok) {
      return false;
    }
    g_grados_ns = Ahora();
    g_con_placa = placa != nullptr;
  }
  soc = g_soc;
  if (placa) {
    *placa = g_placa;
  }
  return true;
}

}  // namespace rex::ui::relojes_consola

#endif  // REX_PLATFORM_SWITCH
