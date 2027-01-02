/**
 * @file        xam/switch_keyboard.cpp
 * @brief       The console's own keyboard, for XamShowKeyboardUI
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "xam/switch_keyboard.h"

#include <rex/platform.h>

#if REX_PLATFORM_SWITCH
#include <vector>

#include "xam/categories.h"

#include <switch.h>

namespace rex::xam {

std::optional<std::string> ShowSwitchKeyboard(const std::string& title, const std::string& description,
                                              const std::string& text, uint32_t max_length) {
  SwkbdConfig keyboard;
  if (const ::Result rc = swkbdCreate(&keyboard, 0); R_FAILED(rc)) {
    REXXAM_WARN("the console's keyboard could not be made ({:08X})", rc);
    return std::nullopt;
  }
  swkbdConfigMakePresetDefault(&keyboard);
  swkbdConfigSetReturnButtonFlag(&keyboard, 0);  // one line
  swkbdConfigSetStringLenMax(&keyboard, max_length);
  swkbdConfigSetHeaderText(&keyboard, title.c_str());
  swkbdConfigSetSubText(&keyboard, description.c_str());
  swkbdConfigSetInitialText(&keyboard, text.c_str());

  std::vector<char> typed(size_t(max_length) * 4 + 1);  // UTF-8
  const ::Result rc = swkbdShow(&keyboard, typed.data(), typed.size());
  swkbdClose(&keyboard);

  // The button that closed it would be a press in the title too.
  PadState pad;
  padInitializeAny(&pad);
  for (int i = 0; i < 60; ++i) {
    padUpdate(&pad);
    if (!padGetButtons(&pad)) break;
    svcSleepThread(16'000'000);
  }
  if (R_FAILED(rc)) {
    REXXAM_INFO("the console's keyboard: cancelled or not shown ({:08X})", rc);
    return std::nullopt;
  }
  typed.back() = 0;
  return std::string(typed.data());
}

}  // namespace rex::xam
#endif
