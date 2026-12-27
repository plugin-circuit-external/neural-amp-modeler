# Neural Amp Modeler as a WCLAP. See docs/iplug2.md in circuit-forge.
cmake_minimum_required(VERSION 3.25)
project(neural-amp-modeler VERSION 0.8.2 LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CIRCUIT_FORGE "${CMAKE_CURRENT_LIST_DIR}/../../circuit-forge" CACHE PATH "circuit-forge checkout")

set(ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(PLUGIN "${ROOT}/NeuralAmpModeler")
set(NAM "${ROOT}/NeuralAmpModelerCore/NAM")
set(DSP "${ROOT}/AudioDSPTools/dsp")
set(CIRCUIT_FORGE_IPLUG "${ROOT}/iPlug2")
include("${CIRCUIT_FORGE}/cmake/circuit-forge-iplug.cmake")

# The files of projects/NeuralAmpModeler-macOS.xcodeproj
set(sources "${PLUGIN}/NeuralAmpModeler.cpp" "${PLUGIN}/ToneStack.cpp" "${DSP}/dsp.cpp" "${DSP}/NoiseGate.cpp" "${DSP}/RecursiveLinearFilter.cpp")
foreach(name activations container get_dsp linear lstm nam_file ring_buffer sequential util wav
        wavenet/a2_fast wavenet/model)
    list(APPEND sources "${NAM}/${name}.cpp")
endforeach()
# Changed for this port, see NOTES.md
set(CHANGED_NAM "${CMAKE_CURRENT_LIST_DIR}/NAM")
list(APPEND sources "${CHANGED_NAM}/conv1d.cpp" "${CHANGED_NAM}/convnet.cpp" "${CHANGED_NAM}/dsp.cpp" "${CHANGED_NAM}/wavenet/slimmable.cpp")

add_executable(nam ${sources})
set(BUNDLE "${CMAKE_BINARY_DIR}/neural-amp-modeler.wclap")
if(EMSCRIPTEN)
    file(GLOB resources "${PLUGIN}/resources/fonts/*.ttf" "${PLUGIN}/resources/img/*")
    circuit_forge_iplug_editor(nam BUNDLE "${BUNDLE}" INFO "${PLUGIN}"
        RESOURCES ${resources} "${PLUGIN}/installer/ThirdPartyNotices.txt")
    target_compile_definitions(nam PRIVATE GRAYED_ALPHA=0.5f)
else()
    circuit_forge_iplug_module(nam BUNDLE "${BUNDLE}" INFO "${PLUGIN}")
    target_compile_definitions(nam PRIVATE CLAP_DESCRIPTION="Plays neural models of amplifiers, pedals and cabinets")
endif()
target_include_directories(nam PRIVATE "${ROOT}/eigen" "${ROOT}/NeuralAmpModelerCore" "${ROOT}/NeuralAmpModelerCore/Dependencies/nlohmann" "${ROOT}/AudioDSPTools")
target_compile_definitions(nam PRIVATE NAM_ENABLE_A2_FAST)
