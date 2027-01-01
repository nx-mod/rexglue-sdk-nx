// The console's clocks and temperatures, through one door. Switch only.
//
// pcv, the system module that owns the clocks, has a small fixed number of connections for everybody. Asking for one
// too many does not fail: pcv aborts (2011-0102) and the whole console restarts. That happened with the profiler, the
// slowdown log and the game's own clock thread each keeping its own open. So nobody else calls clkrst or ts: here
// there is one connection at a time, closed at once, and none while nobody asks.
#pragma once

#include <cstdint>

namespace rex::ui::relojes_consola {

enum class Modulo { kCpu, kGpu, kMemoria };

// The clock in Hz. A value read less than `edad_ms` ago is given again without asking. false: not available.
bool Leer(Modulo modulo, uint32_t& hz, uint32_t edad_ms = 0);
bool Fijar(Modulo modulo, uint32_t hz);

// Degrees of the SoC and, if asked for, of the board.
bool Temperatura(float& soc, float* placa, uint32_t edad_ms = 0);

}  // namespace rex::ui::relojes_consola
