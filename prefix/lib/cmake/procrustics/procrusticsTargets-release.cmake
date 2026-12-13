#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "procrustics::procrustics" for configuration "Release"
set_property(TARGET procrustics::procrustics APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(procrustics::procrustics PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "CXX"
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/procrustics.lib"
  )

list(APPEND _cmake_import_check_targets procrustics::procrustics )
list(APPEND _cmake_import_check_files_for_procrustics::procrustics "${_IMPORT_PREFIX}/lib/procrustics.lib" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
