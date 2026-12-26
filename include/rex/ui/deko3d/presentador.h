// rex::deko3d (from nfsmw-nx): the SDK's presentation interfaces on deko3d (docs/HowToDeko3d.md, P1). Switch only.
//
// The Xenos graphics driver presents through rex::gpu::GraphicsProvider, Presenter and OverlayDrawer:
//   ProveedorDeko3d     owns the device and its queue (Dispositivo) and the shader compile worker (Compilador);
//   PresentadorDeko3d   the guest output mailbox images, the swapchain on the window's NWindow, and painting: the
//                       guest output scaled with letterboxing (GetGuestOutputPaintFlow), then the UI drawers;
//   DibujanteDeko3d     Dear ImGui's draw lists (the Debug Menu, the F3 overlay) on top.
//
// The game's renderer refreshes the guest output from the ring thread (Presenter::RefreshGuestOutput): its
// refresher gets a ContextoSalidaDeko3d with the image to draw into, records into its own Nucleo and submits
// before returning. The presenter paints from the UI thread with its own Nucleo; both submit to the one queue, so
// the refresh is on the GPU before the paint that samples it. Each side puts a fragment barrier before touching
// the image (the GPU overlaps consecutive submissions).

#pragma once

#include "gpu/xenos/host/graphics_provider.h"
#include "gpu/xenos/host/immediate_drawer.h"
#include "gpu/xenos/host/presenter.h"

#include <deko3d.h>

#include <array>
#include <memory>
#include <mutex>
#include <vector>

#include <rex/ui/deko3d/compilador.h>
#include <rex/ui/deko3d/nucleo.h>

namespace rex::deko3d {

// The guest output images: RGB10A2 like the Vulkan presenter's, so the gamma ramp and the post-processing keep
// their precision.
inline constexpr DkImageFormat kFormatoSalida = DkImageFormat_RGB10A2_Unorm;

class ContextoSalidaDeko3d final : public rex::gpu::Presenter::GuestOutputRefreshContext {
 public:
  ContextoSalidaDeko3d(bool& is_8bpc_out_ref, DkImage& imagen, uint32_t ancho, uint32_t alto, uint64_t version)
      : GuestOutputRefreshContext(is_8bpc_out_ref), imagen_(imagen), ancho_(ancho), alto_(alto), version_(version) {}
  // A render target of kFormatoSalida. Write it with a fragment barrier before (the presenter may still be
  // sampling it from an earlier paint) and submit before the refresher returns.
  DkImage& imagen() const { return imagen_; }
  uint32_t ancho() const { return ancho_; }
  uint32_t alto() const { return alto_; }
  // Changes when the image is created again (another size): the renderer's views of it must be made again.
  uint64_t version() const { return version_; }

 private:
  DkImage& imagen_;
  uint32_t ancho_, alto_;
  uint64_t version_;
};

class ProveedorDeko3d final : public rex::gpu::GraphicsProvider {
 public:
  // The device, the queue and the compile worker. A deko3d failure ends the process (rex/ui/deko3d/nucleo.h).
  static std::unique_ptr<ProveedorDeko3d> Crear();
  ~ProveedorDeko3d() override;

  Dispositivo& dispositivo() { return dispositivo_; }
  Compilador& compilador() { return *compilador_; }

  std::unique_ptr<rex::gpu::Presenter> CreatePresenter(
      const rex::gpu::XenosGraphicsDriverBase& driver,
      rex::gpu::Presenter::HostGPULossCallback host_gpu_loss_callback) override;
  std::unique_ptr<rex::gpu::OverlayDrawer> CreateImmediateDrawer() override;

 private:
  ProveedorDeko3d() = default;
  Dispositivo dispositivo_;
  std::unique_ptr<Compilador> compilador_;
};

// The latest guest output as R8 G8 B8 X8 rows without padding, for the PNG captures. Any thread may call it.
struct ImagenCapturada {
  uint32_t ancho = 0, alto = 0;
  std::vector<uint8_t> datos;
};
bool CapturarSalida(rex::gpu::Presenter& presentador, ImagenCapturada& imagen);

}  // namespace rex::deko3d
