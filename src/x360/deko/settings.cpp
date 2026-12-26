/**
 * @file        x360/deko/settings.cpp
 * @brief       Settings of the deko3d renderer
 */

#include <rex/x360/deko/settings.h>

namespace rex::x360 {

DekoSettings& GetDekoSettings() {
  static DekoSettings settings;
  return settings;
}

void AddOldSettingNames(ISettingsRegistry& registry) {
  registry.AddAlias("deko_zcull", "gpu.deko.zcull");
  registry.AddAlias("deko_bandas_profundidad", "gpu.deko.bandas_profundidad");
  registry.AddAlias("deko_ver_resueltas", "gpu.deko.ver_resueltas");
  registry.AddAlias("deko_edram_baldosas", "gpu.deko.edram_baldosas");
  registry.AddAlias("deko_volcar_pasos", "gpu.deko.volcar_pasos");
  registry.AddAlias("deko_exportacion_memoria", "gpu.deko.exportacion_memoria");
  registry.AddAlias("deko_msaa_real", "gpu.deko.msaa_real");
  registry.AddAlias("deko_fotogramas_en_vuelo", "gpu.deko.fotogramas_en_vuelo");
  registry.AddAlias("deko_destinos_flotantes", "gpu.deko.destinos_flotantes");
  registry.AddAlias("nfsmw_nativo_ps_solo_alfa", "gpu.deko.ps_solo_alfa");
  registry.AddAlias("nfsmw_nativo_ps_solo_alfa_alternar_s", "gpu.deko.ps_solo_alfa_alternar_s");
  registry.AddAlias("nfsmw_sombras_sin_vegetacion", "gpu.deko.sombras_sin_vegetacion");
  registry.AddAlias("nfsmw_nativo_rampa_gamma", "gpu.deko.rampa_gamma");
  registry.AddAlias("nfsmw_nativo_leer_resueltas_texels", "gpu.deko.leer_resueltas_texels");
  registry.AddAlias("nfsmw_nativo_saltar_borrados_repetidos", "gpu.deko.saltar_borrados_repetidos");
  registry.AddAlias("nfsmw_nativo_resolver_sin_copia", "gpu.deko.resolver_sin_copia");
  registry.AddAlias("nfsmw_nativo_intercambiar_sin_borrado", "gpu.deko.intercambiar_sin_borrado");
  registry.AddAlias("nfsmw_nativo_sombra_minimo", "gpu.deko.sombra_minimo");
  registry.AddAlias("nfsmw_nativo_frontal_perezoso", "gpu.deko.frontal_perezoso");
  registry.AddAlias("nfsmw_dk_borrar_area_util", "gpu.deko.borrar_area_util");
  registry.AddAlias("nfsmw_dk_borrado_color_aplazado", "gpu.deko.borrado_color_aplazado");
  registry.AddAlias("nfsmw_dk_borrado_z_aplazado", "gpu.deko.borrado_z_aplazado");
  registry.AddAlias("nfsmw_dk_compresion_profundidad", "gpu.deko.compresion_profundidad");
  registry.AddAlias("nfsmw_dk_compresion_color", "gpu.deko.compresion_color");
  registry.AddAlias("nfsmw_dk_subida_mb", "gpu.deko.subida_mb");
  registry.AddAlias("nfsmw_dk_perfil_gpu_s", "gpu.deko.perfil_gpu_s");
  registry.AddAlias("nfsmw_dk_perfil_barrera", "gpu.deko.perfil_barrera");
  registry.AddAlias("nfsmw_dk_perfil_variantes", "gpu.deko.perfil_variantes");
  registry.AddAlias("nfsmw_dk_geometria_mb", "gpu.deko.geometria_mb");
  registry.AddAlias("nfsmw_dk_geometria_muestreo", "gpu.deko.geometria_muestreo");
  registry.AddAlias("deko_sin_prueba_profundidad", "gpu.deko.sin_prueba_profundidad");
  registry.AddAlias("deko_sin_estencil", "gpu.deko.sin_estencil");
  registry.AddAlias("nfsmw_nativo_inv_tamano_tex", "gpu.deko.inv_tamano_tex");
  registry.AddAlias("nfsmw_nativo_pcf_barato", "gpu.deko.pcf_barato");
  registry.AddAlias("nfsmw_nativo_sombras_sesgo_pendiente", "gpu.deko.sombras_sesgo_pendiente");
  registry.AddAlias("nfsmw_nativo_sombras_sesgo_constante", "gpu.deko.sombras_sesgo_constante");
  registry.AddAlias("nfsmw_dk_diag_combinaciones", "gpu.deko.diag_combinaciones");
  registry.AddAlias("nfsmw_dk_diag_ps", "gpu.deko.diag_ps");
  registry.AddAlias("nfsmw_nativo_saltar_invisibles", "gpu.deko.saltar_invisibles");
  registry.AddAlias("nfsmw_nativo_sin_desenfoque", "gpu.deko.sin_desenfoque");
  registry.AddAlias("nfsmw_nativo_z_temprana", "gpu.deko.z_temprana");
  registry.AddAlias("nfsmw_nativo_cielo_aplazado", "gpu.deko.cielo_aplazado");
  registry.AddAlias("nfsmw_dk_constantes_por_diferencias", "gpu.deko.constantes_por_diferencias");
  registry.AddAlias("nfsmw_nativo_sin_ps_sin_color", "gpu.deko.sin_ps_sin_color");
  registry.AddAlias("deko_diagnostico_magenta", "gpu.deko.diagnostico_magenta");
  registry.AddAlias("deko_compilar_solo_en_fondo", "gpu.deko.compilar_solo_en_fondo");
  registry.AddAlias("nfsmw_dk_compilar_en_fondo", "gpu.deko.compilar_en_fondo");
  registry.AddAlias("deko_export_esperar", "gpu.deko.export_esperar");
  registry.AddAlias("deko_frontal_10_bits", "gpu.deko.frontal_10_bits");
  registry.AddAlias("deko_export_cpu", "gpu.deko.export_cpu");
  registry.AddAlias("deko_parches", "gpu.deko.parches");
  registry.AddAlias("deko_exponente_texturas", "gpu.deko.exponente_texturas");
  registry.AddAlias("deko_sin_codigo_de_signos", "gpu.deko.sin_codigo_de_signos");
  registry.AddAlias("deko_anisotropico_del_juego", "gpu.deko.anisotropico_del_juego");
  registry.AddAlias("nfsmw_nativo_mipmaps", "gpu.deko.mipmaps");
  registry.AddAlias("nfsmw_nativo_anisotropico", "gpu.deko.anisotropico");
  registry.AddAlias("nfsmw_nativo_texturas_mb_max", "gpu.deko.texturas_mb_max");
  registry.AddAlias("nfsmw_nativo_huellas_muestreo", "gpu.deko.huellas_muestreo");
  registry.AddAlias("nfsmw_nativo_huellas_kb_fotograma", "gpu.deko.huellas_kb_fotograma");
}

}  // namespace rex::x360
