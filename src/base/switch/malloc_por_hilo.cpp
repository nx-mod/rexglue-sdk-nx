// A small cache of freed blocks per thread in front of newlib's malloc, which has one lock for the whole process. While
// a shader compiled in the background (uam frees and asks for millions of small blocks), the thread that draws and the
// game's own waited for that lock in the kernel: a fifth of the drawing thread's samples during the hitches the slowdown
// log recorded. Linked with --wrap=malloc,free,calloc,realloc (cmake/rexglue_switch.cmake).
//
// Blocks are newlib's own chunks, unchanged: one from here can go to realloc or to the real free, and one made elsewhere
// (posix_memalign, strdup) can end up here. A chunk's usable size is 16 * n + 8, and the cache keeps one list per n, so
// a block taken from a list is exactly the size malloc would have given.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <malloc.h>

#if defined(__SWITCH__)
#include <switch.h>
#endif

extern "C" {
void* __real_malloc(size_t bytes);
void __real_free(void* bloque);
void* __real_calloc(size_t n, size_t bytes);
void* __real_realloc(void* bloque, size_t bytes);
}

#include "heap_compilador.h"

namespace {

constexpr size_t kListas = 65;          // up to 1032 usable bytes
constexpr size_t kMayor = 16 * (kListas - 1) + 8;
constexpr uint32_t kPorLista = 64;      // blocks kept in each list
constexpr size_t kBytesHilo = 128u << 10;  // and in all of a thread's

struct Nodo {
  Nodo* siguiente;
};

struct Cache {
  Nodo* lista[kListas];
  uint8_t cuantos[kListas];
  size_t bytes;
  bool registrada, cerrada;
  uint32_t compilando;  // between uam_heap_enter and uam_heap_leave: heap_compilador.h
};
constinit thread_local Cache t_cache{};
constinit std::atomic<const Cache*> g_compilador{nullptr};  // the compiling thread's

void Vaciar(Cache& c) {
  for (size_t n = 0; n < kListas; ++n) {
    while (Nodo* p = c.lista[n]) {
      c.lista[n] = p->siguiente;
      __real_free(p);
    }
    c.cuantos[n] = 0;
  }
  c.bytes = 0;
}

void AlSalir(void* c) {
  static_cast<Cache*>(c)->cerrada = true;  // what other destructors free goes straight back
  Vaciar(*static_cast<Cache*>(c));
}

// The thread's blocks go back when it ends. False: the cache is not used by this thread.
bool Registrar(Cache& c) {
  if (c.cerrada) {
    return false;
  }
#if defined(__SWITCH__)
  static const s32 ranura = threadTlsAlloc(&AlSalir);
  if (ranura < 0) {
    c.cerrada = true;
    return false;
  }
  threadTlsSet(ranura, &c);
#else
  struct Fin {
    Cache* c = nullptr;
    ~Fin() { if (c) AlSalir(c); }
  };
  static thread_local Fin fin;
  fin.c = &c;
#endif
  c.registrada = true;
  return true;
}

inline void* Tomar(size_t bytes) {
  const size_t n = bytes <= 24 ? 1 : (bytes + 7) >> 4;
  Cache& c = t_cache;
  Nodo* const p = c.lista[n];
  if (!p) {
    return nullptr;
  }
  c.lista[n] = p->siguiente;
  --c.cuantos[n];
  c.bytes -= 16 * n + 8;
  return p;
}

}  // namespace

extern "C" {

void __wrap_free(void* bloque);

// The shader compiler's thread, around each compile.
void uam_heap_enter() {
  g_compilador.store(&t_cache, std::memory_order_relaxed);
  ++t_cache.compilando;
}
void uam_heap_leave() {
  if (--t_cache.compilando == 0) {
    compilador::Gather(true);
  }
}
size_t uam_heap_reserved() { return compilador::g_reserved; }

void* __wrap_malloc(size_t bytes) {
  if (t_cache.compilando && bytes <= compilador::kLargest) {
    return compilador::Take(bytes);
  }
  if (bytes <= kMayor) {
    if (void* const p = Tomar(bytes)) {
      return p;
    }
  }
  return __real_malloc(bytes);
}

void* __wrap_calloc(size_t n, size_t bytes) {
  size_t total;
  const bool cabe = !__builtin_mul_overflow(n, bytes, &total);
  if (cabe && t_cache.compilando && total <= compilador::kLargest) {
    void* const p = compilador::Take(total);
    return p ? std::memset(p, 0, total) : nullptr;
  }
  if (cabe && total <= kMayor) {
    if (void* const p = Tomar(total)) {
      return std::memset(p, 0, total);
    }
  }
  return __real_calloc(n, bytes);
}

void __wrap_free(void* bloque) {
  if (!bloque) {
    return;
  }
  if (compilador::Ours(bloque)) {
    if (g_compilador.load(std::memory_order_relaxed) == &t_cache) {  // another thread's: lost, not a broken list
      compilador::Give(bloque);
    }
    return;
  }
  const size_t utiles = malloc_usable_size(bloque);
  if (utiles <= kMayor && (utiles & 15) == 8 && utiles >= 24) {
    Cache& c = t_cache;
    const size_t n = utiles >> 4;
    if ((c.registrada && !c.cerrada) || Registrar(c)) {
      if (c.cuantos[n] < kPorLista && c.bytes + utiles <= kBytesHilo) {
        Nodo* const p = static_cast<Nodo*>(bloque);
        p->siguiente = c.lista[n];
        c.lista[n] = p;
        ++c.cuantos[n];
        c.bytes += utiles;
        return;
      }
    }
  }
  __real_free(bloque);
}

void* __wrap_realloc(void* bloque, size_t bytes) {
  if (!bloque) {
    return __wrap_malloc(bytes);
  }
  if (!compilador::Ours(bloque)) {
    return __real_realloc(bloque, bytes);
  }
  const size_t habia = compilador::BlockSize(bloque);
  if (bytes && bytes <= habia && (bytes > habia / 2 || habia <= 64)) {
    return bloque;
  }
  void* const nuevo = bytes ? __wrap_malloc(bytes) : nullptr;
  if (nuevo) {
    std::memcpy(nuevo, bloque, bytes < habia ? bytes : habia);
  }
  if (nuevo || !bytes) {
    __wrap_free(bloque);
  }
  return nuevo;
}

}  // extern "C"
