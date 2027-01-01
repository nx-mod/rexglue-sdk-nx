/**
 * @file        rex/platform/switch_console.h
 * @brief       libnx's text console, for a question or a message before the title has the screen
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#if defined(__SWITCH__)

#include <sys/iosupport.h>

#include <switch.h>

namespace rex::platform {

/**
 * The console while the object lives. consoleInit sends stdout to the console, only the first time it is called, and
 * consoleExit leaves it there: the next line of the log was drawn on a closed screen and the program stopped. Here
 * stdout goes to the console at every start and back to where it was at the end.
 */
class SwitchConsole {
 public:
  SwitchConsole() : before_(devoptab_list[STD_OUT]) {
    consoleInit(nullptr);
    if (devoptab_list[STD_OUT] != before_) {
      console_ = devoptab_list[STD_OUT];
    } else if (console_) {
      devoptab_list[STD_OUT] = console_;
    }
  }
  ~SwitchConsole() {
    devoptab_list[STD_OUT] = before_;
    consoleExit(nullptr);
  }
  SwitchConsole(const SwitchConsole&) = delete;
  SwitchConsole& operator=(const SwitchConsole&) = delete;

 private:
  static inline const devoptab_t* console_ = nullptr;
  const devoptab_t* before_;
};

}  // namespace rex::platform

#endif
