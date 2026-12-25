/**
 * @file        ppc/seh_switch.cpp
 * @brief       Structured exception handling for Horizon
 *
 * The exception handler of the process (exception_handler_switch.cpp) asks here before it gives a
 * fault up. When recompiled code faulted inside a REX_SEH_TRY scope, the thread resumes in
 * SEHResumeFault, which jumps back to the scope on the same stack.
 */

#include <rex/platform.h>
#include <rex/ppc/recompiled_code.h>
#include <rex/ppc/seh.h>

static_assert(REX_PLATFORM_SWITCH, "This file is Nintendo Switch-only");

#include <cstdlib>

#include <switch.h>

namespace rex::platform {

static thread_local SEHThreadState g_seh_state;

SEHThreadState& GetSEHThreadState() {
  return g_seh_state;
}

int SEHFilter(::rex::u32, void*) {
  return 0;
}

[[noreturn]] void SEHRethrow() {
  if (SEHScope* scope = g_seh_state.top; scope && scope->host_depth == g_seh_state.host_depth) {
    g_seh_state.top = scope->outer;
    siglongjmp(scope->env, 1);
  }
  std::abort();
}

void SEHInitialize() {}

}  // namespace rex::platform

/** Runs on the faulting thread after the exception handler returned. */
[[noreturn]] static void SEHResumeFault() {
  rex::platform::SEHRethrow();
}

/** Points the dump at the innermost scope. Returns false when no scope takes the fault. */
extern "C" bool RexSwitchSehHandleFault(ThreadExceptionDump* ctx) {
  if (!ctx) {
    return false;
  }
  rex::platform::SEHThreadState& state = rex::platform::GetSEHThreadState();
  const rex::platform::SEHScope* scope = state.top;
  if (!scope || scope->host_depth != state.host_depth || !rex::ppc::IsRecompiledCode(ctx->pc.x)) {
    return false;
  }
  constexpr uint32_t kDataAbort = 0b100100;
  const bool data_abort = ((ctx->esr >> 26) & 0b111110) == kDataAbort;
  state.code = data_abort ? rex::SEHException::kAccessViolation
                          : rex::SEHException::kIllegalInstruction;
  state.info[0] = 0;
  state.info[1] = static_cast<uintptr_t>(ctx->far.x);
  ctx->pc.x = reinterpret_cast<uintptr_t>(&SEHResumeFault);
  return true;
}
