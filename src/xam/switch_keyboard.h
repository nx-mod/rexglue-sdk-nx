/**
 * @file        xam/switch_keyboard.h
 * @brief       The console's own keyboard, for XamShowKeyboardUI
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace rex::xam {

/** Shows the keyboard over the title and waits for the player. Nothing: cancelled, or it could not be shown. */
std::optional<std::string> ShowSwitchKeyboard(const std::string& title, const std::string& description,
                                              const std::string& text, uint32_t max_length);

}  // namespace rex::xam
