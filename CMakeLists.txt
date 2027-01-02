cmake_minimum_required(VERSION 4.5)
project(ImageUtils26 VERSION 0.1.0 LANGUAGES CXX)

# CMake fails to detect libstdc++ on some setups and then disables import std.
execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.modules.json
    OUTPUT_VARIABLE CMAKE_CXX_STDLIB_MODULES_JSON
    OUTPUT_STRIP_TRAILING_WHITESPACE)
set(CMAKE_CXX_COMPILER_IMPORT_STD_ERROR_MESSAGE "")

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)   # needs Ninja
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
add_compile_options(-freflection)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|armv8)$")
    set(is_arm ON)
    set(is_x86 OFF)
else()
    set(is_arm OFF)
    set(is_x86 ON)
endif()

option(IMAGEUTILS26_BUILD_EXAMPLES "Build the examples and tests" ${PROJECT_IS_TOP_LEVEL})
option(IMAGEUTILS26_WITH_CUDA "Build NvUtils26 (needs the CUDA toolkit with NPP)" ON)
option(IMAGEUTILS26_WITH_IPP "Build IppUtils26 (x86 only, needs Intel IPP)" ${is_x86})
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(MetaUtils26 0.1 CONFIG REQUIRED)

set(targets "")
function(add_module_library name)
    add_library(${name} STATIC)
    add_library(ImageUtils26::${name} ALIAS ${name})
    set_target_properties(${name} PROPERTIES EXPORT_NAME ${name})
    target_sources(${name} PUBLIC
        FILE_SET CXX_MODULES BASE_DIRS src FILES ${ARGN})
    target_compile_features(${name} PUBLIC cxx_std_26)
    target_compile_options(${name} PUBLIC -freflection)
    set(targets ${targets} ${name} PARENT_SCOPE)
endfunction()

add_module_library(ImageUtils26
        src/ImageUtils26/Abbreviated.cppm
        src/ImageUtils26/BufferAdaptor.cppm
        src/ImageUtils26/BufferBase.cppm
        src/ImageUtils26/ColorConversion.cppm
        src/ImageUtils26/CoreAbbreviated.cppm
        src/ImageUtils26/Geometry.cppm
        src/ImageUtils26/ImageTraits.cppm
        src/ImageUtils26/ImageUtils26.cppm
        src/ImageUtils26/Planar.cppm
        src/ImageUtils26/Present.cppm
        src/ImageUtils26/Stitch.cppm
        src/ImageUtils26/Transforms.cppm
        src/ImageUtils26/TypedValues.cppm)
target_link_libraries(ImageUtils26 PUBLIC MetaUtils26::MetaUtils26)

if(IMAGEUTILS26_WITH_CUDA)
    find_package(CUDAToolkit 13.5 REQUIRED)
    add_module_library(NvUtils26
        src/NvUtils26/Allocator.cppm
        src/NvUtils26/AssignColor.cppm
        src/NvUtils26/AssignGeometry.cppm
        src/NvUtils26/DevicePlanarImageBuffer.cppm
        src/NvUtils26/PlaneScratch.cppm
        src/NvUtils26/Stitch.cppm
        src/NvUtils26/Nppi.cppm
        src/NvUtils26/BufferForward.cppm
        src/NvUtils26/Completion.cppm
        src/NvUtils26/DataType.cppm
        src/NvUtils26/DeviceBuffer.cppm
        src/NvUtils26/DeviceImageBuffer.cppm
        src/NvUtils26/DeviceStridedDataBuffer.cppm
        src/NvUtils26/Error.cppm
        src/NvUtils26/Filtering.cppm
        src/NvUtils26/Handles.cppm
        src/NvUtils26/HostImageBuffer.cppm
        src/NvUtils26/HostStridedDataBuffer.cppm
        src/NvUtils26/ImageTraits.cppm
        src/NvUtils26/Labeling.cppm
        src/NvUtils26/NppError.cppm
        src/NvUtils26/NvUtils26.cppm
        src/NvUtils26/Reflect.cppm
        src/NvUtils26/StreamContext.cppm)
    target_link_libraries(NvUtils26 PUBLIC
        ImageUtils26
        CUDA::cuda_driver
        CUDA::cudart
        CUDA::nppc
        CUDA::nppial
        CUDA::nppicc
        CUDA::nppidei
        CUDA::nppif
        CUDA::nppig
        CUDA::nppim
        CUDA::nppist
        CUDA::nppisu
        CUDA::nppitc
        CUDA::npps)
endif()

# COLOR_LIBRARY is whichever of the two has rgbaToBgr for this processor.
set(COLOR_LIBRARY "")
if(is_arm)
    add_module_library(ArmUtils26
        src/ArmUtils26/ArmUtils26.cppm)
    target_link_libraries(ArmUtils26 PUBLIC ImageUtils26)
    set(COLOR_LIBRARY ArmUtils26)
elseif(IMAGEUTILS26_WITH_IPP)
    if(NOT IPP_DIR)
        set(IPP_DIR /opt/intel/oneapi/ipp/latest/lib/cmake/ipp)
    endif()
    set(IPP_SHARED OFF)              # static; ON for shared
    find_package(IPP CONFIG REQUIRED)  # uppercase IPP
    add_module_library(IppUtils26
        src/IppUtils26/AssignColor.cppm
        src/IppUtils26/AssignGeometry.cppm
        src/IppUtils26/PlaneScratch.cppm
        src/IppUtils26/ColorConversion.cppm
        src/IppUtils26/Ippcc.cppm
        src/IppUtils26/DataType.cppm
        src/IppUtils26/Filtering.cppm
        src/IppUtils26/IppError.cppm
        src/IppUtils26/IppUtils26.cppm
        src/IppUtils26/Ippcv.cppm
        src/IppUtils26/Ippi.cppm
        src/IppUtils26/Reflect.cppm
        src/IppUtils26/Voronoi.cppm)
    target_link_libraries(IppUtils26 PUBLIC
        ImageUtils26
        IPP::ippcv IPP::ippcc IPP::ippi IPP::ipps IPP::ippvm IPP::ippcore)
    set(COLOR_LIBRARY IppUtils26)
endif()

if(IMAGEUTILS26_BUILD_EXAMPLES)
    enable_testing()
    add_executable(GeometryTests test/GeometryTests.cpp)
    target_link_libraries(GeometryTests PRIVATE ImageUtils26)
    add_test(NAME Geometry COMMAND GeometryTests)
    add_executable(PresentTests test/PresentTests.cpp)
    target_link_libraries(PresentTests PRIVATE ImageUtils26)
    add_test(NAME Present COMMAND PresentTests)

    if(COLOR_LIBRARY)
        add_executable(ColorConversionTests test/ColorConversionTests.cpp)
        target_link_libraries(ColorConversionTests PRIVATE ${COLOR_LIBRARY})
        add_test(NAME ColorConversion COMMAND ColorConversionTests)
    endif()

    if(TARGET IppUtils26)
        add_executable(ColorAssignmentTests test/ColorAssignmentTests.cpp)
        target_link_libraries(ColorAssignmentTests PRIVATE IppUtils26)
        add_test(NAME ColorAssignment COMMAND ColorAssignmentTests)
    endif()

    if(TARGET IppUtils26)
        add_executable(GeometryAssignmentTests test/GeometryAssignmentTests.cpp)
        target_link_libraries(GeometryAssignmentTests PRIVATE IppUtils26)
        add_test(NAME GeometryAssignment COMMAND GeometryAssignmentTests)
    endif()

    if(TARGET IppUtils26)
        add_executable(RuntimeSourceTests test/RuntimeSourceTests.cpp)
        target_link_libraries(RuntimeSourceTests PRIVATE IppUtils26)
        add_test(NAME RuntimeSource COMMAND RuntimeSourceTests)
    endif()

    if(TARGET IppUtils26)
        add_executable(SuperResizeTests test/SuperResizeTests.cpp)
        target_link_libraries(SuperResizeTests PRIVATE IppUtils26)
        add_test(NAME SuperResize COMMAND SuperResizeTests)
    endif()

    if(TARGET IppUtils26)
        add_executable(PlanarTests test/PlanarTests.cpp)
        target_link_libraries(PlanarTests PRIVATE IppUtils26)
        add_test(NAME Planar COMMAND PlanarTests)
    endif()

    if(TARGET NvUtils26)
        # Needs a CUDA device
        add_executable(StitchTests test/StitchTests.cpp)
        target_link_libraries(StitchTests PRIVATE NvUtils26)
        add_test(NAME Stitch COMMAND StitchTests)
        add_executable(ColorAndScaleTests test/ColorAndScaleTests.cpp)
        target_link_libraries(ColorAndScaleTests PRIVATE NvUtils26)
        add_test(NAME ColorAndScale COMMAND ColorAndScaleTests)
        add_executable(CompletionTests test/CompletionTests.cpp)
        target_link_libraries(CompletionTests PRIVATE NvUtils26)
        add_test(NAME Completion COMMAND CompletionTests)
        add_executable(LabelingTests test/LabelingTests.cpp)
        target_link_libraries(LabelingTests PRIVATE NvUtils26)
        add_test(NAME Labeling COMMAND LabelingTests)
    endif()

    # The examples read ../images/*.raw, so are not tests.
    if(TARGET IppUtils26)
        add_executable(IPPDistanceTransform examples/IPPDistanceTransform.cpp)
        target_link_libraries(IPPDistanceTransform PRIVATE IppUtils26)
    endif()

    # Needs a GPU to run.
    if(TARGET NvUtils26)
        add_executable(NPPDistanceTransform examples/NPPDistanceTransform.cpp)
        target_link_libraries(NPPDistanceTransform PRIVATE NvUtils26)
        add_executable(NPPLabelMarkers examples/NPPLabelMarkers.cpp)
        target_link_libraries(NPPLabelMarkers PRIVATE NvUtils26)
    endif()
endif()

install(TARGETS ${targets} EXPORT ImageUtils26Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    FILE_SET CXX_MODULES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ImageUtils26)

set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/ImageUtils26)
install(EXPORT ImageUtils26Targets NAMESPACE ImageUtils26::
    DESTINATION ${config_dir} CXX_MODULES_DIRECTORY modules)
configure_package_config_file(cmake/ImageUtils26Config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ImageUtils26Config.cmake INSTALL_DESTINATION ${config_dir})
write_basic_package_version_file(ImageUtils26ConfigVersion.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/ImageUtils26Config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/ImageUtils26ConfigVersion.cmake
    DESTINATION ${config_dir})
install(FILES LICENSE DESTINATION licenses)

# Tutorials, to be read in order. Not tests.
add_executable(Tutorial_01_buffers examples/tutorial/01_buffers.cpp)
target_link_libraries(Tutorial_01_buffers PRIVATE ImageUtils26)
if(TARGET NvUtils26)
    target_link_libraries(Tutorial_01_buffers PRIVATE NvUtils26)
    target_compile_definitions(Tutorial_01_buffers PRIVATE TUTORIAL_HAS_CUDA)
endif()
if(TARGET IppUtils26)
    foreach(name 02_colour 03_geometry 04_planar 05_runtime)
        add_executable(Tutorial_${name} examples/tutorial/${name}.cpp)
        target_link_libraries(Tutorial_${name} PRIVATE IppUtils26)
    endforeach()
endif()
if(TARGET NvUtils26)
    add_executable(Tutorial_06_device examples/tutorial/06_device.cpp)
    target_link_libraries(Tutorial_06_device PRIVATE NvUtils26)
endif()
