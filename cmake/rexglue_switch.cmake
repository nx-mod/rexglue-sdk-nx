#==========================================================
# rexglue_switch.cmake - Nintendo Switch (devkitA64 + libnx)
#
#   rexglue_switch_configure_target(<target>)
#       what rexglue_configure_target does on Switch: every SDK library in one program
#   rexglue_switch_link_module(<module target> HOST <target>)
#       a guest DLL module, linked into the program
#   rexglue_switch_add_nro(<target> [NAME ..] [AUTHOR ..] [VERSION ..] [ICON ..])
#       packages <target>.nro next to the executable
#
# Requires the switch-devkitA64.cmake toolchain (DEVKITPRO, compiler, specs) and deko3d
# (devkitPro's package). The title brings its graphics driver, on rexgpu-xenos-deko3d.
#==========================================================
include_guard(GLOBAL)

option(REXGLUE_SWITCH_DEKO3D_DEBUG
    "Link deko3d's debug library (libdeko3dd: every call checked, readable errors)" OFF)

get_filename_component(_REXGLUE_SWITCH_SDK_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# Startup objects every title needs, built here, in the SDK's scope, where C is enabled: a title
# project may declare CXX only, and CMake cannot compile a C source added to a target of that
# directory. As an OBJECT library they reach the executable directly, never through an archive:
#   runtime_switch.cpp    libnx startup constants (applet type, heap); they override weak symbols
#   switch_crash_hooks.c  abort()/exit() reports and stderr to the SD; abort must be defined before
#                         libc.a is searched
#   switch_dk_libc.cpp    posix_memalign for FFmpeg
#   switch_perf.cpp       the profiler
#   switch_saltynx.cpp    FPS and resolution for the console overlays (SaltyNX)
#   switch_sysclk.cpp, switch_apm.cpp   what the overclocking tools set, for the profiler's report
function(rexglue_switch_add_startup)
    if(TARGET rexglue_switch_startup)
        return()
    endif()
    set(_ui "${_REXGLUE_SWITCH_SDK_ROOT}/src/ui")
    add_library(rexglue_switch_startup OBJECT
        "${_ui}/runtime_switch.cpp" "${_ui}/switch_dk_libc.cpp" "${_ui}/switch_crash_hooks.c"
        "${_ui}/switch_perf.cpp" "${_ui}/switch_saltynx.cpp" "${_ui}/switch_sysclk.cpp"
        "${_ui}/switch_apm.cpp" "${_REXGLUE_SWITCH_SDK_ROOT}/src/base/switch/malloc_por_hilo.cpp")
    target_include_directories(rexglue_switch_startup PRIVATE "${_REXGLUE_SWITCH_SDK_ROOT}/include")
    # switch_perf.cpp registers every thread (the profiler needs their handles)
    # by wrapping libnx's threadCreate/threadClose, which pthread goes through.
    # It also counts the libnx calls that cost IPC or walk memory (fences,
    # submissions, NvMap, GPU addresses and mappings, armDCacheClean, the window
    # queue and svcSleepThread) and the time the calling threads spend inside.
    target_link_options(rexglue_switch_startup INTERFACE
        "LINKER:--wrap=threadCreate,--wrap=threadClose"
        "LINKER:--wrap=nvFenceWait,--wrap=nvGpuChannelKickoff,--wrap=nvMapCreate"
        "LINKER:--wrap=nvAddressSpaceAllocFixed,--wrap=nvioctlNvhostAsGpu_MapBufferEx"
        "LINKER:--wrap=armDCacheClean,--wrap=nwindowQueueBuffer,--wrap=bqDequeueBuffer"
        "LINKER:--wrap=svcSleepThread"
        # A cache of small blocks per thread in front of newlib's malloc and its single lock.
        "LINKER:--wrap=malloc,--wrap=free,--wrap=calloc,--wrap=realloc")
endfunction()

function(rexglue_switch_configure_target target_name)
    # Every object of these goes into the title. From an archive the linker only pulls members that
    # resolve an undefined symbol, and several only register themselves from a static constructor
    # (the modules, REX_DECLARE_MODULE) or override a weak libnx symbol (__libnx_exception_handler,
    # which the guest memory needs).
    set(_libs rexbase rexppc rexfilesystem rexkernel rexxam rexxbdm rexapp rexgpu rexapu
        rexapu-switch rexhid rexhid-switch rexui rexui-switch)
    set(_whole)
    foreach(_lib IN LISTS _libs)
        list(APPEND _whole "$<TARGET_FILE:${_lib}>")
    endforeach()
    string(JOIN "," _whole_csv ${_whole})
    target_link_options(${target_name} PRIVATE
        "LINKER:--whole-archive,${_whole_csv},--no-whole-archive")
    set_property(TARGET ${target_name} APPEND PROPERTY LINK_DEPENDS ${_whole})
    if(REXGLUE_SWITCH_DEKO3D_DEBUG)
        set(_deko3d deko3dd)
    else()
        set(_deko3d deko3d)
    endif()
    target_link_directories(${target_name} PRIVATE "${DEVKITPRO}/libnx/lib")
    # The same libraries again, for the build order and what they depend on.
    target_link_libraries(${target_name} PRIVATE rexglue_switch_startup rexgpu-xenos-deko3d ${_libs}
        ${_deko3d} nx stdc++ m)
    target_link_options(${target_name} PRIVATE -pthread)
endfunction()

#----------------------------------------------------------
# rexglue_switch_link_module(<module target> HOST <title target>)
#
# A guest DLL module is a shared library elsewhere: module_registry.cpp loads it by
# name with DynamicLibrary and enters it through ReXRegisterModule and
# ReXGetModuleImage. An NRO has no dlopen, so the module (a static archive
# here, REXGLUE_MODULE_LIBRARY_TYPE) is linked into the title. Every module exports
# the same two names:
#   1. ld -r merges the module's objects into one relocatable object, with
#      --force-group-allocation: COMDAT groups (inline functions) become plain
#      sections resolved inside the module, or the final link could keep the
#      title's copy of a group whose symbols step 2 made local (from fc3-nx);
#   2. objcopy makes its hidden symbols local (modules build with hidden
#      visibility, as on the PC), so modules and title cannot clash on sub_* or
#      helper names, and renames the two entry points after the module;
#   3. a generated source registers them with rex::platform::RegisterStaticLibrary
#      under the module's name, which is the name module_registry.cpp loads.
#----------------------------------------------------------
function(rexglue_switch_link_module target_name)
    cmake_parse_arguments(ARG "" "HOST" "" ${ARGN})
    if(NOT ARG_HOST)
        message(FATAL_ERROR "rexglue_switch_link_module: ${target_name} needs HOST (the title target)")
    endif()
    find_program(REXGLUE_SWITCH_LD aarch64-none-elf-ld
        HINTS "${DEVKITPRO}/devkitA64/bin" NO_DEFAULT_PATH REQUIRED)
    find_program(REXGLUE_SWITCH_OBJCOPY aarch64-none-elf-objcopy
        HINTS "${DEVKITPRO}/devkitA64/bin" NO_DEFAULT_PATH REQUIRED)

    string(MAKE_C_IDENTIFIER "${target_name}" _id)
    set(_dir "${CMAKE_CURRENT_BINARY_DIR}/rexglue_modules")
    set(_merged "${_dir}/${target_name}.merged.o")
    set(_object "${_dir}/${target_name}.o")
    set(_register "${_dir}/${target_name}_register.cpp")
    file(MAKE_DIRECTORY "${_dir}")

    add_custom_command(OUTPUT "${_object}"
        COMMAND "${REXGLUE_SWITCH_LD}" -r --force-group-allocation
            --whole-archive "$<TARGET_FILE:${target_name}>" --no-whole-archive -o "${_merged}"
        COMMAND "${REXGLUE_SWITCH_OBJCOPY}" --localize-hidden
            --redefine-sym "ReXRegisterModule=ReXRegisterModule_${_id}"
            --redefine-sym "ReXGetModuleImage=ReXGetModuleImage_${_id}"
            "${_merged}" "${_object}"
        DEPENDS ${target_name}
        COMMENT "Linking guest module ${target_name} into the title"
        VERBATIM)

    file(CONFIGURE OUTPUT "${_register}" @ONLY CONTENT [=[
// Generated by rexglue_switch_link_module: guest module @target_name@, linked into the NRO.
#include <rex/platform/dynlib.h>

// Renamed by objcopy from ReXRegisterModule and ReXGetModuleImage. Only
// their addresses are taken here; module_registry.cpp casts them to the real types.
extern "C" void ReXRegisterModule_@_id@();
extern "C" void ReXGetModuleImage_@_id@();

namespace {
const rex::platform::StaticLibrarySymbol kSymbols[] = {
    {"ReXRegisterModule", reinterpret_cast<void*>(&ReXRegisterModule_@_id@)},
    {"ReXGetModuleImage", reinterpret_cast<void*>(&ReXGetModuleImage_@_id@)},
};
const bool kRegistered =
    (rex::platform::RegisterStaticLibrary("@target_name@", kSymbols, 2), true);
}  // namespace
]=])

    # The title may be declared after its modules (dll_targets.cmake comes first).
    set_source_files_properties("${_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    cmake_language(EVAL CODE
        "cmake_language(DEFER CALL target_sources ${ARG_HOST} PRIVATE \"${_object}\" \"${_register}\")")
endfunction()

function(rexglue_switch_add_nro target_name)
    cmake_parse_arguments(ARG "" "NAME;AUTHOR;VERSION;ICON" "" ${ARGN})
    if(NOT ARG_NAME)
        set(ARG_NAME "${target_name}")
    endif()
    if(NOT ARG_AUTHOR)
        set(ARG_AUTHOR "ReXGlue")
    endif()
    if(NOT ARG_VERSION)
        set(ARG_VERSION "${PROJECT_VERSION}")
        if(NOT ARG_VERSION)
            set(ARG_VERSION "1.0.0")
        endif()
    endif()
    if(NOT ARG_ICON)
        set(ARG_ICON "${DEVKITPRO}/libnx/default_icon.jpg")
    endif()

    find_program(REXGLUE_NACPTOOL nacptool HINTS "${DEVKITPRO}/tools/bin" NO_DEFAULT_PATH REQUIRED)
    find_program(REXGLUE_ELF2NRO elf2nro HINTS "${DEVKITPRO}/tools/bin" NO_DEFAULT_PATH REQUIRED)

    set(_dir "$<TARGET_FILE_DIR:${target_name}>")
    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND "${REXGLUE_NACPTOOL}" --create "${ARG_NAME}" "${ARG_AUTHOR}" "${ARG_VERSION}"
            "${_dir}/${target_name}.nacp"
        COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:${target_name}>"
            "${_dir}/${target_name}.stripped.elf"
        COMMAND "${CMAKE_STRIP}" --strip-all "${_dir}/${target_name}.stripped.elf"
        COMMAND "${REXGLUE_ELF2NRO}" "${_dir}/${target_name}.stripped.elf"
            "${_dir}/${target_name}.nro" "--nacp=${_dir}/${target_name}.nacp" "--icon=${ARG_ICON}"
        COMMENT "Packaging ${target_name}.nro"
        VERBATIM)
endfunction()
