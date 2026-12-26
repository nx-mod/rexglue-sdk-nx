/**
 * @file        app/exit_switch.cpp
 * @brief       End of the process on the Nintendo Switch
 */

#include <cstdio>

#include <rex/app/app.h>
#include <rex/logging/log_category.h>

extern "C" {
#include <switch/types.h>
extern u32 __nx_applet_exit_mode;
NX_NORETURN void __libnx_exit(int rc);
}

namespace rex::app::detail {

void ExitToSystem(int code) {
  rex::log::Flush();
  std::fflush(nullptr);
  // With mode 1 libnx asks the system to close the application, after it closed the services.
  // Ending the process directly shows "the software was closed because an error occurred".
  __nx_applet_exit_mode = 1;
  __libnx_exit(code);
}

}  // namespace rex::app::detail
