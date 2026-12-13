cmake_minimum_required(VERSION 3.25)

# The out-of-tree consumer probe: configure it against an installed prefix
# (cmake -DCMAKE_PREFIX_PATH=<prefix>) and it must find, link and run the
# installed package. It is deliberately separate from the library's own
# build so that only the installed artefacts are on its include and link
# paths.
project(procrustics-consumer LANGUAGES CXX)

find_package(procrustics 0.1 REQUIRED)

add_executable(procrustics-consumer main.cpp)
target_link_libraries(procrustics-consumer PRIVATE procrustics::procrustics)
target_compile_features(procrustics-consumer PRIVATE cxx_std_23)
