cmake_minimum_required(VERSION 3.24)
project(foo_clap_radio LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# static CRT everywhere: foo_clap_radio.dll must not depend on the VC++ redistributable
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "x64 only")
endif()

set(TP ${CMAKE_SOURCE_DIR}/third_party)
set(ORT_DIR ${TP}/onnxruntime-dml)
set(DML_DIR ${TP}/directml)

add_compile_definitions(UNICODE _UNICODE NOMINMAX _CRT_SECURE_NO_WARNINGS)

# SQLite amalgamation, statically linked
add_library(sqlite3 STATIC ${TP}/sqlite/sqlite3.c)
target_include_directories(sqlite3 PUBLIC ${TP}/sqlite)
target_compile_definitions(sqlite3 PRIVATE SQLITE_THREADSAFE=1 SQLITE_DQS=0 SQLITE_OMIT_LOAD_EXTENSION)

add_library(clap_core STATIC
  core/frontend.cpp core/tokenizer.cpp core/inference.cpp core/audio_io.cpp
  core/vecmath.cpp core/store.cpp core/index.cpp core/playlist.cpp core/model.cpp core/pipeline.cpp)
target_compile_options(clap_core PUBLIC /utf-8 /W3 /permissive- /arch:AVX2)
target_include_directories(clap_core PUBLIC
  ${ORT_DIR}/build/native/include ${TP}/nlohmann/include ${TP}/dr_libs ${TP}/r8brain core)
# ONNX Runtime is never linked: it is loaded by full path at run time
target_compile_definitions(clap_core PUBLIC ORT_API_MANUAL_INIT)
target_link_libraries(clap_core PUBLIC sqlite3 psapi version)

add_executable(clap-radio-cli cli/main.cpp)
target_link_libraries(clap-radio-cli PRIVATE clap_core shell32)

add_library(catch2 STATIC ${TP}/catch2/catch_amalgamated.cpp)
target_include_directories(catch2 PUBLIC ${TP}/catch2)
target_compile_options(catch2 PRIVATE /utf-8)

add_executable(clap-radio-tests
  tests/test_main.cpp tests/test_frontend.cpp tests/test_tokenizer.cpp tests/test_inference.cpp
  tests/test_store.cpp tests/test_index.cpp tests/test_playlist.cpp)
target_link_libraries(clap-radio-tests PRIVATE clap_core catch2)
target_compile_definitions(clap-radio-tests PRIVATE CLAP_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# runtime DLLs go to <bin>/ort, not next to the exe, so only the explicit full-path load can find them
foreach(t clap-radio-cli clap-radio-tests)
  add_custom_command(TARGET ${t} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:${t}>/ort
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${ORT_DIR}/runtimes/win-x64/native/onnxruntime.dll
      ${ORT_DIR}/runtimes/win-x64/native/onnxruntime_providers_shared.dll
      ${DML_DIR}/bin/x64-win/DirectML.dll
      $<TARGET_FILE_DIR:${t}>/ort)
endforeach()

# ---------------------------------------------------------------------------------------------- foobar2000 component
set(SDK ${TP}/foobar2000_sdk)
include(${TP}/foobar2000_sdk_sources.cmake)
foreach(lib fb2k_pfc fb2k_sdk fb2k_component_client)
  add_library(${lib} STATIC ${${lib}_SOURCES})
  target_include_directories(${lib} PUBLIC ${SDK} ${SDK}/foobar2000)
  target_compile_options(${lib} PRIVATE /utf-8 /W0 /MP)
endforeach()
target_link_libraries(fb2k_sdk PUBLIC fb2k_pfc)

add_library(foo_clap_radio SHARED component/main.cpp component/common.cpp component/model_fetch.cpp
  component/analyzer.cpp component/progress_window.cpp component/settings.cpp component/features.cpp
  component/prefs.cpp)
target_link_libraries(foo_clap_radio PRIVATE clap_core fb2k_sdk fb2k_component_client fb2k_pfc
  ${SDK}/foobar2000/shared/shared-x64.lib shlwapi)
target_compile_options(foo_clap_radio PRIVATE /W3 /utf-8)
target_include_directories(foo_clap_radio PRIVATE component)

# component folder layout = .fb2k-component contents: foo_clap_radio.dll + runtime DLLs side by side
add_custom_command(TARGET foo_clap_radio POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/package
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:foo_clap_radio>
    ${ORT_DIR}/runtimes/win-x64/native/onnxruntime.dll
    ${DML_DIR}/bin/x64-win/DirectML.dll
    ${CMAKE_BINARY_DIR}/package
  COMMAND ${CMAKE_COMMAND} -E chdir ${CMAKE_BINARY_DIR}/package
    ${CMAKE_COMMAND} -E tar cf ${CMAKE_BINARY_DIR}/foo_clap_radio.fb2k-component --format=zip
    foo_clap_radio.dll onnxruntime.dll DirectML.dll)