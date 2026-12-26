// Universal Xbox 360 PM4 decode helpers: turn the GPU register mirror a game's ring reader keeps into the structs
// the renderer consumes. Game-independent (the Xbox 360 GPU is the same for every title); a game's ring reader
// (NFS's nfsmw_nativo_sistema.cpp, Halo's halo3_gpu.cpp) passes its register array and calls these.
#pragma once

#include <cstdint>

#include <rex/xenos/register.h>
#include <rex/x360/destinos.h>

namespace rex::x360 {

// A draw with RB_MODECONTROL in copy mode is a resolve (and/or a clear), not geometry.
inline bool EsCopia(const uint32_t* registros) {
  using g = rex::xenos::Register;
  return (registros[uint32_t(g::RB_MODECONTROL)] & 0x7u) == uint32_t(rex::xenos::EDRAMMode::kCopy);
}

// The registers a resolve/clear needs, read from the mirror (matches the emulated path, vulkan command_processor).
inline RegistrosCopia LeerRegistrosCopia(const uint32_t* r) {
  using g = rex::xenos::Register;
  RegistrosCopia c;
  c.rb_surface_info = r[uint32_t(g::RB_SURFACE_INFO)];
  c.rb_color_info[0] = r[uint32_t(g::RB_COLOR_INFO)];
  c.rb_color_info[1] = r[uint32_t(g::RB_COLOR1_INFO)];
  c.rb_color_info[2] = r[uint32_t(g::RB_COLOR2_INFO)];
  c.rb_color_info[3] = r[uint32_t(g::RB_COLOR3_INFO)];
  c.rb_depth_info = r[uint32_t(g::RB_DEPTH_INFO)];
  c.rb_copy_control = r[uint32_t(g::RB_COPY_CONTROL)];
  c.rb_copy_dest_base = r[uint32_t(g::RB_COPY_DEST_BASE)];
  c.rb_copy_dest_pitch = r[uint32_t(g::RB_COPY_DEST_PITCH)];
  c.rb_copy_dest_info = r[uint32_t(g::RB_COPY_DEST_INFO)];
  c.rb_color_clear = r[uint32_t(g::RB_COLOR_CLEAR)];
  c.rb_color_clear_lo = r[uint32_t(g::RB_COLOR_CLEAR_LO)];
  c.rb_depth_clear = r[uint32_t(g::RB_DEPTH_CLEAR)];
  c.pa_sc_window_offset = r[uint32_t(g::PA_SC_WINDOW_OFFSET)];
  c.pa_sc_window_scissor_tl = r[uint32_t(g::PA_SC_WINDOW_SCISSOR_TL)];
  c.pa_sc_window_scissor_br = r[uint32_t(g::PA_SC_WINDOW_SCISSOR_BR)];
  c.pa_su_sc_mode_cntl = r[uint32_t(g::PA_SU_SC_MODE_CNTL)];
  c.pa_su_vtx_cntl = r[uint32_t(g::PA_SU_VTX_CNTL)];
  c.fetch_vertices[0] = r[uint32_t(g::SHADER_CONSTANT_FETCH_00_0)];
  c.fetch_vertices[1] = r[uint32_t(g::SHADER_CONSTANT_FETCH_00_1)];
  return c;
}

}  // namespace rex::x360
