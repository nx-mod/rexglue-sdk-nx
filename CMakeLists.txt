# ReXGlue SDK Recompilation Toolkit
cmake_minimum_required(VERSION 3.25)

if (APPLE)
  set(REXGLUE_LANGUAGES C CXX OBJC OBJCXX)
  set(CMAKE_OSX_DEPLOYMENT_TARGET
      "13.3"
      CACHE STRING "Minimum macOS version to build for"
  )
else ()
  set(REXGLUE_LANGUAGES C CXX)
endif ()

# Selects the GCC install whose libstdc++ clang compiles and links against. Without it clang uses
# the newest GCC it finds, so the library release depends on the machine. The flag goes into the
# compiler flags before project() so that the third party subprojects, the try_compile checks and
# the link line all get it.
set(REXGLUE_GCC_INSTALL_DIR
    ""
    CACHE PATH "Linux: GCC install directory for clang, such as /usr/lib/gcc/x86_64-linux-gnu/13"
)
if (REXGLUE_GCC_INSTALL_DIR)
  if (NOT IS_DIRECTORY "${REXGLUE_GCC_INSTALL_DIR}")
    message(FATAL_ERROR "REXGLUE_GCC_INSTALL_DIR is not a directory: ${REXGLUE_GCC_INSTALL_DIR}")
  endif ()
  string(APPEND CMAKE_C_FLAGS " --gcc-install-dir=${REXGLUE_GCC_INSTALL_DIR}")
  string(APPEND CMAKE_CXX_FLAGS " --gcc-install-dir=${REXGLUE_GCC_INSTALL_DIR}")
endif ()

project(
  ReXGlue
  VERSION 0.16.0
  LANGUAGES ${REXGLUE_LANGUAGES}
  DESCRIPTION "Xbox 360 Recompilation SDK"
)
# Floor only. Bump MAJOR.MINOR for API changes. Patch is derived from git tags
# in cmake/rex_version.cmake. See docs/RELEASING.md.

# Build Options
# Group targets into folders in IDEs. A consumer that adds the SDK as a subdirectory keeps its own
# setting.
if (PROJECT_IS_TOP_LEVEL)
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)
endif ()
set(CMAKE_FOLDER "sdk")

option(REXGLUE_BUILD_TESTS "Build unit tests" ${PROJECT_IS_TOP_LEVEL})
option(REXGLUE_BUILD_PPC_TESTS "Build PPC instruction tests" OFF)
option(REXGLUE_ENABLE_SANITIZERS "Enable UndefinedBehaviorSanitizer" OFF)
option(REXGLUE_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(REXGLUE_ENABLE_TRACY "Enable Tracy profiler integration" ON)
option(REXGLUE_ENABLE_PERF_COUNTERS "Enable lightweight perf counter registry and overlay" ON)
option(REXGLUE_VERIFY_HEADERS "Create the CMake targets that compile each public header alone" OFF)

option(REXGLUE_TOOLS_ONLY "Build the recompiler and what it needs, no graphics, audio or input drivers" OFF)
option(REXGLUE_PLATFORM_SWITCH
       "Build for Nintendo Switch (devkitA64 and libnx, set by the toolchain file)" OFF
)

# A Switch program is one file with no dynamic loader, so the SDK libraries are static there and
# the modules register themselves (REX_DECLARE_MODULE in rex/module.h, with REX_STATIC_MODULES from rexbase).
if (REXGLUE_PLATFORM_SWITCH)
  set(REXGLUE_LIBRARY_TYPE STATIC)
  set(REXGLUE_ENABLE_TRACY OFF)
else ()
  set(REXGLUE_LIBRARY_TYPE SHARED)
endif ()

if (WIN32)
  set(REXGLUE_GPU_D3D12 ON)
else ()
  set(REXGLUE_GPU_D3D12 OFF)
endif ()

# Root of the SDK source tree
set(REXGLUE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

# SDK install support
include(GNUInstallDirs)
# A relative install prefix is relative to the same folder for both, so the result does not change.
cmake_path(
  ABSOLUTE_PATH CMAKE_INSTALL_FULL_BINDIR BASE_DIRECTORY "${CMAKE_BINARY_DIR}" OUTPUT_VARIABLE
  REXGLUE_BINDIR_ABSOLUTE
)
cmake_path(
  ABSOLUTE_PATH CMAKE_INSTALL_FULL_LIBDIR BASE_DIRECTORY "${CMAKE_BINARY_DIR}" OUTPUT_VARIABLE
  REXGLUE_LIBDIR_ABSOLUTE
)
file(RELATIVE_PATH REXGLUE_LIBDIR_FROM_BINDIR "${REXGLUE_BINDIR_ABSOLUTE}"
     "${REXGLUE_LIBDIR_ABSOLUTE}"
)
include(CMakePackageConfigHelpers)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_target.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_module.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_metadata.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_init_audit.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_stdlib.cmake)

# The C++ standard library the SDK libraries are built against. The package records it.
set(REXGLUE_STDLIB "")
set(REXGLUE_LIBSTDCXX_RELEASE "")
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
  rexglue_detect_stdlib(REXGLUE_STDLIB REXGLUE_LIBSTDCXX_RELEASE)
  message(STATUS "C++ standard library: ${REXGLUE_STDLIB} ${REXGLUE_LIBSTDCXX_RELEASE}")
endif ()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_physical_offset.cmake)

if (UNIX AND NOT APPLE)
  # Keep installed binaries self-contained by resolving shared libs relative
  # to the install prefix (for example, bin -> ../lib).
  set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
  list(APPEND CMAKE_INSTALL_RPATH "$ORIGIN" "$ORIGIN/${REXGLUE_LIBDIR_FROM_BINDIR}")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
elseif (APPLE)
  # Use loader-relative install names on macOS so installed binaries remain
  # self-contained within the install prefix.
  list(APPEND CMAKE_INSTALL_RPATH "@loader_path" "@loader_path/${REXGLUE_LIBDIR_FROM_BINDIR}")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
endif ()

# Enforce a Clang toolchain (LLVM Clang or Apple's Clang). devkitA64 has only GCC.
if (REXGLUE_PLATFORM_SWITCH)
  if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "The Nintendo Switch build uses the GCC of devkitA64 (toolchain file)")
  endif ()
elseif (NOT CMAKE_CXX_COMPILER_ID MATCHES "^(Apple)?Clang$")
  message(FATAL_ERROR "ReXGlue requires the Clang compiler (LLVM Clang or AppleClang). "
                      "Please set CMAKE_CXX_COMPILER to clang++"
  )
endif ()

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if (WIN32)
    set(_min_clang 22)
    set(_min_clang_system " on Windows")
  else ()
    if (REXGLUE_TOOLS_ONLY)
      set(_min_clang 19)
    else ()
      set(_min_clang 20)
    endif ()
    set(_min_clang_system "")
  endif ()
  if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS "${_min_clang}.0")
    message(FATAL_ERROR "ReXGlue requires Clang ${_min_clang} or newer${_min_clang_system} "
                        "(found ${CMAKE_CXX_COMPILER_VERSION})"
    )
  endif ()
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS "17.0")
    message(FATAL_ERROR "ReXGlue requires AppleClang 17 or newer / Xcode 26+ for C++23 support "
                        "(found ${CMAKE_CXX_COMPILER_VERSION})"
    )
  endif ()
endif ()

# Require a 64 bit architecture
if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "ReXGlue only supports 64-bit architectures (x86_64 or ARM64)")
endif ()

# Set C++23 standard
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_DEBUG_POSTFIX d)
set(CMAKE_RELWITHDEBINFO_POSTFIX rd)

# CMAKE_<CONFIG>_POSTFIX applies to libraries only, so without this every config of an
# executable installs over the last one.
function (rex_config_postfix target)
  set_target_properties(
    ${target} PROPERTIES DEBUG_POSTFIX "${CMAKE_DEBUG_POSTFIX}" RELWITHDEBINFO_POSTFIX
                                                                "${CMAKE_RELWITHDEBINFO_POSTFIX}"
  )
endfunction ()

if (NOT WIN32)
  # Position-independent code for all targets
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif ()

# Global compile options
add_compile_options(
  -fno-strict-aliasing
  # GCC has no -ffp-model. -ffp-contract=off stops the fused multiply-adds that differ from PPC.
  $<IF:$<CXX_COMPILER_ID:GNU>,-ffp-contract=off,-ffp-model=strict>
  $<$<CONFIG:DEBUG>:-g>
  $<$<CONFIG:DEBUG>:-O0>
  $<$<CONFIG:RELEASE>:-O3>
  $<$<CONFIG:RELEASE>:-DNDEBUG>
  -fno-char8_t
)

rexglue_cpu_flags(REXGLUE_CPU_FLAGS)
add_compile_options(${REXGLUE_CPU_FLAGS})
rexglue_link_flags(REXGLUE_LINK_FLAGS)
add_link_options(${REXGLUE_LINK_FLAGS})

# Platform detection (supports AMD64 and ARM64)
set(REX_TARGET_PROCESSOR "${CMAKE_SYSTEM_PROCESSOR}")
if (APPLE AND CMAKE_OSX_ARCHITECTURES)
  list(LENGTH CMAKE_OSX_ARCHITECTURES REX_OSX_ARCH_COUNT)
  if (REX_OSX_ARCH_COUNT GREATER 1)
    message(FATAL_ERROR "ReXGlue macOS presets expect a single CMAKE_OSX_ARCHITECTURES value")
  endif ()
  list(GET CMAKE_OSX_ARCHITECTURES 0 REX_TARGET_PROCESSOR)
endif ()

if (REXGLUE_PLATFORM_SWITCH)
  # CMAKE_SYSTEM_NAME is Generic, so neither WIN32 nor UNIX is set.
  set(REX_PLATFORM "switch-arm64")
  include_directories(BEFORE SYSTEM ${CMAKE_CURRENT_SOURCE_DIR}/switch_compat)
elseif (WIN32)
  if (REX_TARGET_PROCESSOR MATCHES "AMD64|x86_64")
    set(REX_PLATFORM "win-amd64")
  elseif (REX_TARGET_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(REX_PLATFORM "win-arm64")
  else ()
    message(FATAL_ERROR "Unsupported Windows architecture: ${REX_TARGET_PROCESSOR}")
  endif ()
elseif (ANDROID)
  if (REX_TARGET_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(REX_PLATFORM "android-arm64")
  else ()
    message(FATAL_ERROR "Unsupported Android architecture: ${REX_TARGET_PROCESSOR}")
  endif ()
elseif (UNIX AND NOT APPLE)
  if (REX_TARGET_PROCESSOR MATCHES "AMD64|x86_64")
    set(REX_PLATFORM "linux-amd64")
  elseif (REX_TARGET_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(REX_PLATFORM "linux-arm64")
  else ()
    set(REX_PLATFORM "linux-${REX_TARGET_PROCESSOR}")
  endif ()
elseif (APPLE)
  if (REX_TARGET_PROCESSOR MATCHES "AMD64|x86_64")
    set(REX_PLATFORM "mac-amd64")
  elseif (REX_TARGET_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(REX_PLATFORM "mac-arm64")
  else ()
    set(REX_PLATFORM "mac-${REX_TARGET_PROCESSOR}")
  endif ()
else ()
  message(FATAL_ERROR "Unsupported platform. ReXGlue supports Windows, Linux, and macOS only.")
endif ()

# Build config as compile definition (multi-config generators don't know config at configure time)
add_compile_definitions(REXGLUE_BUILD_CONFIG="$<CONFIG>")

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rex_pch.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rex_header_set.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_folders.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_shaders.cmake)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rex_version.cmake)
rex_resolve_version(
  REXGLUE_FULL_VERSION
  FLOOR_MAJOR
  ${PROJECT_VERSION_MAJOR}
  FLOOR_MINOR
  ${PROJECT_VERSION_MINOR}
  SOURCE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strip the -id trailer (if any) for the numeric-only version.
string(REGEX REPLACE "-.*$" "" REXGLUE_NUMERIC_VERSION "${REXGLUE_FULL_VERSION}")

# Parse up to 4 numeric components for consumers that want integer access.
string(REGEX MATCH "^([0-9]+)\\.([0-9]+)(\\.([0-9]+))?(\\.([0-9]+))?" _
             "${REXGLUE_NUMERIC_VERSION}"
)
set(REXGLUE_DERIVED_MAJOR "${CMAKE_MATCH_1}")
set(REXGLUE_DERIVED_MINOR "${CMAKE_MATCH_2}")
if (CMAKE_MATCH_4)
  set(REXGLUE_DERIVED_PATCH "${CMAKE_MATCH_4}")
else ()
  set(REXGLUE_DERIVED_PATCH "0")
endif ()
if (CMAKE_MATCH_6)
  set(REXGLUE_DERIVED_TWEAK "${CMAKE_MATCH_6}")
else ()
  set(REXGLUE_DERIVED_TWEAK "0")
endif ()

set(REXGLUE_FLOOR_VERSION
    "${REXGLUE_DERIVED_MAJOR}.${REXGLUE_DERIVED_MINOR}.${REXGLUE_DERIVED_PATCH}"
)

rex_version_channel(REXGLUE_VERSION_CHANNEL VERSION "${REXGLUE_FULL_VERSION}")

# Generate version header. Must run after REX_PLATFORM is set. Modules report the build identity,
# the full version, and the loader logs it.
set(REXGLUE_BUILD_IDENTITY "${REXGLUE_FULL_VERSION}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/include/rex/version.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/rex/version.h @ONLY
)

# The timestamp is set in one source of rexbase, so a reconfigure recompiles that file only.
string(TIMESTAMP REXGLUE_BUILD_TIMESTAMP "%Y%m%d_%H%M")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/src/base/build_stamp.cpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/base/build_stamp.cpp @ONLY
)

# Output directories (multi-config appends /<Config>/ automatically)
set(REX_OUTPUT_DIR "${REXGLUE_ROOT}/out/${REX_PLATFORM}")
if (REXGLUE_ENABLE_TSAN)
  string(APPEND REX_OUTPUT_DIR "-tsan")
endif ()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${REX_OUTPUT_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${REX_OUTPUT_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${REX_OUTPUT_DIR}")

# Sanitizer support for debugging memory corruption and undefined behavior
if (REXGLUE_ENABLE_SANITIZERS)
  message(
    STATUS
      "Enabling UndefinedBehaviorSanitizer (UBSan only - ASan conflicts with custom memory mapping)"
  )
  # ASan does not work with the custom mmap at 0x100000000, so only UBSan is used
  add_compile_options(-fsanitize=undefined -fno-sanitize=vptr -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=undefined -fno-sanitize=vptr)
endif ()

if (REXGLUE_BUILD_TESTS)
  list(APPEND CMAKE_MODULE_PATH "${REXGLUE_ROOT}/cmake")
  list(APPEND CMAKE_MODULE_PATH "${REXGLUE_ROOT}/thirdparty/catch2/extras")
endif ()

# Third party dependencies (vendored sources only)
add_subdirectory(thirdparty)

# ThreadSanitizer covers SDK targets only, vendored shared libraries do not link its runtime
if (REXGLUE_ENABLE_TSAN)
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=thread)
endif ()

# Enable warnings after thirdparty
if (REXGLUE_PLATFORM_SWITCH)
  add_compile_options(-Wall -Wno-psabi)
else ()
  # A compiler newer than the ones this was written with can have warnings of its own.
  option(REXGLUE_WARNINGS_AS_ERRORS "Stop at compiler warnings" ON)
  add_compile_options(
    -Wall -Wextra -Wshadow -Wshadow-field -Wshadow-field-in-constructor-modified
    $<$<BOOL:${REXGLUE_WARNINGS_AS_ERRORS}>:-Werror>
  )
endif ()

add_subdirectory(src/base)
add_subdirectory(src/xenos)
add_subdirectory(src/ppc)
add_subdirectory(src/filesystem)
# The recompiler starts every system module to load a title, but no driver.
add_subdirectory(src/gpu)
if (NOT REXGLUE_TOOLS_ONLY)
  add_subdirectory(src/gpu/xenos)
endif ()
add_subdirectory(src/apu)
add_subdirectory(src/hid)
add_subdirectory(src/ui)
add_subdirectory(src/kernel)
add_subdirectory(src/xam)
add_subdirectory(src/xbdm)
add_subdirectory(src/app)
if (NOT REXGLUE_PLATFORM_SWITCH)
  # The recompiler runs on the computer that builds the game.
  add_subdirectory(src/codegen)
  add_subdirectory(src/shadergen)
  add_subdirectory(src/rexglue)
endif ()
rexglue_group_object_libraries()
if (REXGLUE_TOOLS_ONLY)
  return()
endif ()
include(cmake/rexglue_sdk.cmake)
if (REXGLUE_PLATFORM_SWITCH)
  enable_language(C)
  include(cmake/rexglue_switch.cmake)
  rexglue_switch_add_startup()
endif ()

# Add tests subdirectory if tests are enabled. EXCLUDE_FROM_ALL keeps the test targets out of the
# default target and out of install, and the rexglue_tests target builds them.
if (REXGLUE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests EXCLUDE_FROM_ALL)
endif ()

if (NOT REXGLUE_PLATFORM_SWITCH)
  include(cmake/rexglue_link_audit.cmake)
endif ()
include(cmake/rexglue_third_party.cmake)

# Print configuration summary
message(STATUS "===========================================")
message(STATUS "ReXGlue Configuration Summary:")
message(STATUS "  Version: ${REXGLUE_FULL_VERSION} (${REXGLUE_VERSION_CHANNEL})")
message(STATUS "  Platform: ${REX_PLATFORM}")
message(STATUS "  Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  Configurations: ${CMAKE_CONFIGURATION_TYPES}")
message(STATUS "  Output Dir: ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "  C++ Standard: C++${CMAKE_CXX_STANDARD}")
message(STATUS "  GPU: D3D12=${REXGLUE_GPU_D3D12} Vulkan=ON")
message(STATUS "  Tracy: ${REXGLUE_ENABLE_TRACY}")
message(STATUS "  Perf Counters: ${REXGLUE_ENABLE_PERF_COUNTERS}")
message(STATUS "===========================================")

include(cmake/rexglue_export_targets.cmake)

# SDK install/export rules (skipped when consumed as a subdirectory
# or for the Switch, whose games build the SDK with them).
if (REXGLUE_PLATFORM_SWITCH AND PROJECT_IS_TOP_LEVEL)
  # Nothing to install: this only checks that the SDK builds.
elseif (PROJECT_IS_TOP_LEVEL)
  include(cmake/rexglue_install.cmake)
else ()
  # When consumed via add_subdirectory(), provide the same interface as find_package().
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_target.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_module.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_metadata.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/rexglue_project.cmake)
  foreach (target IN LISTS REXGLUE_INSTALL_TARGETS)
    get_target_property(_export_name ${target} EXPORT_NAME)
    if (NOT _export_name)
      set(_export_name ${target})
    endif ()
    if (NOT TARGET rex::${_export_name})
      add_library(rex::${_export_name} ALIAS ${target})
    endif ()
  endforeach ()
endif ()
