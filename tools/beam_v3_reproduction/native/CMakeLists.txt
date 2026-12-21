cmake_minimum_required(VERSION 3.25)
project(neptune_v3_packets LANGUAGES C CXX)
find_package(TulaCMake 3 CONFIG REQUIRED)
find_package(tula 3.1 CONFIG REQUIRED COMPONENTS core logging yaml ecsv eigen)
find_package(netCDF CONFIG REQUIRED)
add_executable(v3-packets v3_qa_pair_packets.cpp kidscpp/src/kids/reduce/acquisition.cpp
  kidscpp/src/kids/reduce/sweep.cpp kidscpp/src/kids/reduce/timestream.cpp
  kidscpp/src/kids/reduce/joint.cpp kidscpp/src/kids/io/reader.cpp)
target_compile_features(v3-packets PRIVATE cxx_std_23)
target_include_directories(v3-packets BEFORE PRIVATE kidscpp/include tula/include .)
target_link_libraries(v3-packets PRIVATE tula::core tula::logging tula::yaml tula::ecsv tula::eigen netCDF::netcdf)
