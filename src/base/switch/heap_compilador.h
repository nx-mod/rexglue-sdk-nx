// The memory of the shader compiler's thread while it compiles (uam_heap_enter to uam_heap_leave, thirdparty/uam/uam_api.cpp):
// size classes over 64 KB pages of 2 MB chunks, no locks. A compile is millions of small blocks, more than malloc_por_hilo's
// per-thread lists hold, and newlib's one lock took a quarter of its time and stopped the game's threads. A block goes back
// to its class's list. Between compiles the empty pages are gathered, in address order, and the chunks past kKept with
// nothing in them go back to the system; anything over kLargest never came from here. One thread only, and what it hands
// out has to be freed by that thread. Only malloc_por_hilo.cpp includes this.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace compilador {


constexpr unsigned kChunkLog2 = 21, kPageLog2 = 16;
constexpr size_t kChunk = size_t(1) << kChunkLog2, kPage = size_t(1) << kPageLog2;
constexpr size_t kLargest = 8192;
constexpr size_t kKept = 8; // chunks
#ifdef __SWITCH__
constexpr unsigned kAddressBits = 39;
#else
constexpr unsigned kAddressBits = 47;
#endif

// Classes: every 16 bytes up to 512, then four to each doubling.
constexpr unsigned kClasses = 32 + 4 * 4;

inline unsigned ClassOf(size_t size) {
   if (size <= 512)
      return size ? unsigned((size - 1) >> 4) : 0;
   const unsigned top = 63 - __builtin_clzll(size - 1); // 512 < size <= 8192: 9 to 12
   return 32 + (top - 9) * 4 + unsigned(((size - 1) >> (top - 2)) & 3);
}

inline size_t SizeOf(unsigned c) {
   if (c < 32)
      return size_t(c + 1) << 4;
   const unsigned top = 9 + (c - 32) / 4;
   return (size_t(1) << top) + (size_t((c - 32) % 4 + 1) << (top - 2));
}

struct Free {
   Free *next;
};

constexpr unsigned kPages = kChunk >> kPageLog2;
constexpr uint8_t kNoClass = 255;

struct Chunk { // in its first page
   uint8_t page_class[kPages];
   uint16_t live[kPages]; // blocks in use
   Chunk *next;
};

// Whether an address is in one of the chunks: read by every thread's delete, so a flag for each 2 MB of the space.
std::atomic<uint8_t> g_chunks[size_t(1) << (kAddressBits - kChunkLog2)];

Free *g_free[kClasses];
Chunk *g_first = nullptr; // every chunk
Chunk *g_at = nullptr;    // where the search for a page without a class goes on
unsigned g_at_page = 1;
size_t g_reserved = 0;
size_t g_empty = 0; // pages that have a class and nothing in use

inline bool Ours(const void *p) {
   const uintptr_t c = uintptr_t(p) >> kChunkLog2;
   return c < sizeof(g_chunks) && g_chunks[c].load(std::memory_order_relaxed);
}

inline Chunk *ChunkOf(const void *p) { return reinterpret_cast<Chunk *>(uintptr_t(p) & ~(kChunk - 1)); }
inline unsigned PageOf(const void *p) { return unsigned((uintptr_t(p) & (kChunk - 1)) >> kPageLog2); }

inline size_t BlockSize(const void *p) {
   return SizeOf(ChunkOf(p)->page_class[PageOf(p)]);
}

Chunk *NewChunk() {
   void *p = nullptr;
#ifdef __SWITCH__
   p = aligned_alloc(kChunk, kChunk);
#else
   if (posix_memalign(&p, kChunk, kChunk) != 0)
      p = nullptr;
#endif
   if (!p || (uintptr_t(p) >> kChunkLog2) >= sizeof(g_chunks)) {
      __real_free(p);
      return nullptr;
   }
   Chunk *chunk = static_cast<Chunk *>(p);
   memset(chunk->page_class, kNoClass, sizeof(chunk->page_class));
   memset(chunk->live, 0, sizeof(chunk->live));
   chunk->next = nullptr;
   g_chunks[uintptr_t(p) >> kChunkLog2].store(1, std::memory_order_relaxed);
   g_reserved += kChunk;
   return chunk;
}

void Gather(bool give_back);

// A page for a class: its blocks become the class's list, which is empty.
bool Refill(unsigned c) {
   for (bool gathered = false;;) {
      if (!g_at) {
         if (!(g_first = g_at = NewChunk()))
            return false;
         g_at_page = 1;
      }
      while (g_at_page < kPages && g_at->page_class[g_at_page] != kNoClass)
         ++g_at_page;
      if (g_at_page < kPages)
         break;
      // The front end's blocks are not the back end's sizes: the pages it left empty before any more memory.
      if (!g_at->next && !gathered && g_empty * kPage * 8 >= g_reserved) {
         Gather(false);
         gathered = true;
         continue;
      }
      if (!g_at->next && !(g_at->next = NewChunk()))
         return false;
      g_at = g_at->next;
      g_at_page = 1;
   }
   g_at->page_class[g_at_page] = uint8_t(c);
   char *page = reinterpret_cast<char *>(g_at) + g_at_page * kPage;
   const size_t size = SizeOf(c);
   Free **last = &g_free[c];
   for (char *b = page; b + size <= page + kPage; b += size) {
      Free *f = reinterpret_cast<Free *>(b);
      *last = f;
      last = &f->next;
   }
   *last = nullptr;
   ++g_empty;
   return true;
}

inline void *Take(size_t size) {
   const unsigned c = ClassOf(size);
   if (!g_free[c] && !Refill(c))
      return __real_malloc(size);
   Free *f = g_free[c];
   g_free[c] = f->next;
   if (ChunkOf(f)->live[PageOf(f)]++ == 0)
      --g_empty;
   return f;
}

inline void Give(void *p) {
   Chunk *chunk = ChunkOf(p);
   const unsigned page = PageOf(p);
   if (--chunk->live[page] == 0)
      ++g_empty;
   Free *f = static_cast<Free *>(p);
   Free *&list = g_free[chunk->page_class[page]];
   f->next = list;
   list = f;
}

// The pages with nothing in use lose their class. After a compile that is nearly all of them, and the lists that jumped
// all over the chunks start in order again.
void Gather(bool give_back) {
   for (Free *&list : g_free) {
      Free **last = &list;
      for (Free *f = list; f; f = f->next) {
         if (ChunkOf(f)->live[PageOf(f)]) {
            *last = f;
            last = &f->next;
         }
      }
      *last = nullptr;
   }
   size_t kept = 0;
   for (Chunk **at = &g_first; *at;) {
      Chunk *chunk = *at;
      bool empty = true;
      for (unsigned page = 1; page < kPages; ++page) {
         if (chunk->live[page])
            empty = false;
         else
            chunk->page_class[page] = kNoClass;
      }
      if (empty && give_back && kept >= kKept) {
         *at = chunk->next;
         g_chunks[uintptr_t(chunk) >> kChunkLog2].store(0, std::memory_order_relaxed);
         __real_free(chunk);
         g_reserved -= kChunk;
         continue;
      }
      ++kept;
      at = &chunk->next;
   }
   g_at = g_first;
   g_at_page = 1;
   g_empty = 0;
}

}  // namespace compilador
