// The slowdown log's detector (rex/diario.h), on made-up frames.

#include <catch2/catch_test_macros.hpp>

#include <random>
#include <vector>

#include <rex/diario.h>

using namespace rex::diario;

namespace {

struct Partida {
  Detector d;
  uint64_t ns = 1'000'000'000'000ull;
  std::vector<Suceso> sucesos;
  std::mt19937 azar{7};

  void Uno(double ms, uint32_t dibujos = 900, double gpu = 20, uint32_t acto = 0, bool corte = false) {
    ns += uint64_t(ms * 1e6);
    Fotograma f;
    f.fin_ns = ns;
    f.ms = float(ms);
    f.gpu_ms = float(gpu);
    f.dibujos = dibujos;
    f.compilados_acto = acto;
    f.corte = corte;
    d.Nuevo(f);
    for (Suceso s; d.Tomar(s);) sucesos.push_back(s);
  }
  // With the console's jitter: frames last whole refreshes, so 30 fps is a mix of 33 and 50 ms.
  void Tramo(double segundos, double ms, uint32_t dibujos = 900, double gpu = 20) {
    std::uniform_real_distribution<double> ruido(0.85, 1.15);
    for (double t = 0; t < segundos * 1000;) {
      const double x = ms * ruido(azar);
      Uno(x, dibujos, gpu);
      t += x;
    }
  }
  size_t Cuantos(Tipo t) const {
    size_t n = 0;
    for (const Suceso& s : sucesos) n += s.tipo == t;
    return n;
  }
  const Suceso& Primero(Tipo t) const {
    for (const Suceso& s : sucesos)
      if (s.tipo == t) return s;
    return sucesos.front();
  }
};

}  // namespace

TEST_CASE("diario: a steady game is noted once a minute and nothing else", "[diario]") {
  Partida p;
  p.Tramo(125, 40);
  CHECK(p.Cuantos(Tipo::kBajada) == 0);
  CHECK(p.Cuantos(Tipo::kTiron) == 0);
  CHECK(p.Cuantos(Tipo::kNormal) == 2);
}

TEST_CASE("diario: a fall is one entry, from its first slow frame to the recovery", "[diario]") {
  Partida p;
  p.Tramo(15, 33);
  const uint64_t empieza = p.ns;
  p.Tramo(3, 60, 1500, 58);
  const uint64_t acaba = p.ns;
  p.Tramo(5, 33);
  REQUIRE(p.Cuantos(Tipo::kBajada) == 1);
  const Suceso s = p.Primero(Tipo::kBajada);
  CHECK(s.desde_ns + 100'000'000 >= empieza);
  CHECK(s.desde_ns <= empieza + 300'000'000);
  CHECK(s.hasta_ns >= acaba);
  CHECK(s.hasta_ns <= acaba + 200'000'000);
  CHECK_FALSE(s.sigue);
  const Resumen a = p.d.Resumir(s.antes_ns, s.desde_ns), d = p.d.Resumir(s.desde_ns, s.hasta_ns);
  CHECK(a.fps > 28);
  CHECK(a.fps < 32);
  CHECK(d.fps < 21);
  CHECK(Causa(s.tipo, a, d, {}, {}, {}).find("dessins") != std::string::npos);
}

TEST_CASE("diario: slow for good is noted once and becomes the usual", "[diario]") {
  Partida p;
  p.Tramo(15, 33);
  p.Tramo(40, 66);
  REQUIRE(p.Cuantos(Tipo::kBajada) == 1);
  CHECK(p.Primero(Tipo::kBajada).sigue);
}

TEST_CASE("diario: one long frame is a hitch, not a fall", "[diario]") {
  Partida p;
  p.Tramo(15, 33);
  p.Uno(420, 900, 20, 3);
  p.Tramo(0.5, 33);
  p.Uno(180);  // too close to the first: only counted
  p.Tramo(6, 33);
  p.Uno(200);
  p.Tramo(5, 33);
  CHECK(p.Cuantos(Tipo::kBajada) == 0);
  REQUIRE(p.Cuantos(Tipo::kTiron) == 2);
  const Suceso s = p.Primero(Tipo::kTiron);
  const Resumen d = p.d.Resumir(s.desde_ns, s.hasta_ns);
  CHECK(d.fotogramas == 1);
  CHECK(Causa(s.tipo, p.d.Resumir(s.antes_ns, s.desde_ns), d, {}, {}, {}).find("3 shader") != std::string::npos);
  CHECK(p.sucesos.back().callados == 1);
}

TEST_CASE("diario: loading, movies, sleep and the menu are not slowdowns", "[diario]") {
  Partida p;
  p.Tramo(15, 33);
  p.Tramo(20, 90, 5);  // a loading screen
  p.Tramo(12, 40);
  p.Uno(60000);  // the console slept
  p.Tramo(12, 33);
  p.Uno(4000, 900, 20, 0, true);  // the menu was open
  p.Tramo(12, 45);
  CHECK(p.Cuantos(Tipo::kBajada) == 0);
  CHECK(p.Cuantos(Tipo::kTiron) == 0);
}

TEST_CASE("diario: the likely cause", "[diario]") {
  Resumen a, d;
  a.fotogramas = d.fotogramas = 30;
  a.ms = 33, a.segundos = 1, a.dibujos = d.dibujos = 900;
  d.ms = 60, d.segundos = 2;
  d.gpu_ms = 57;
  CHECK(Causa(Tipo::kBajada, a, d, {}, {}, {}).find("puce graphique est a fond") != std::string::npos);
  d.gpu_ms = 20;
  CHECK(Causa(Tipo::kBajada, a, d, {}, {}, {{"GPU ring", 40, 97}, {"x", 5, 90}}).find("GPU ring") != std::string::npos);
  CHECK(Causa(Tipo::kBajada, a, d, {1224, 460, 50}, {1020, 460, 70}, {}).find("1224 -> 1020") != std::string::npos);
  d.sd_ms = 1500, d.sd_mb = 90;
  CHECK(Causa(Tipo::kBajada, a, d, {}, {}, {}).find("carte SD") != std::string::npos);
  d.sd_ms = 0;
  CHECK(Causa(Tipo::kBajada, a, d, {}, {}, {}).find("pas evidente") != std::string::npos);
}

TEST_CASE("diario: a marked moment is the last eight seconds", "[diario]") {
  Partida p;
  Suceso s;
  CHECK_FALSE(p.d.Marca(s));
  p.Tramo(30, 40);
  REQUIRE(p.d.Marca(s));
  CHECK(s.hasta_ns == p.ns);
  CHECK(p.d.Resumir(s.desde_ns, s.hasta_ns).segundos > 7.5);
  Fichero("maps\\010_jungle.map");
  Fichero("maps\\shared.map");
  const std::string t = Texto(4, s, p.d, {1020, 307, 48}, {1020, 307, 48}, {{"GPU ring", 50, 60}}, p.ns - 90'000'000'000ull);
  CHECK(t.find("#4 MOMENT NOTE a 1 min 22 s | niveau 010_jungle.map") != std::string::npos);
}
