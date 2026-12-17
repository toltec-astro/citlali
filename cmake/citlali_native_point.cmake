# The main executable owns the same controller as the standalone loop tests.
target_sources(citlali_cli PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/cli/beam_v3.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/cli/point_native.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/cli/point_native_loop.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/feedback.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/pointing_table.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/final_measurement.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/final_noise.cpp")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
        "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/final_measurement.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/final_noise.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../src/citlali/core/point/feedback.cpp"
        PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()
