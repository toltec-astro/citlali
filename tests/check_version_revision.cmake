# Checks the line `<git describe> (<version>)` of `citlali --version` against
# the sources as they are when the test runs.
#
#   cmake -DPROGRAM=<citlali> -DSOURCE_DIR=<dir> -DGIT_EXECUTABLE=<git> -DVERSION=<version> -P check_version_revision.cmake

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CitlaliGitVersion.cmake")
citlali_git_describe(expected "${SOURCE_DIR}" "${GIT_EXECUTABLE}")
execute_process(
    COMMAND "${PROGRAM}" --version
    RESULT_VARIABLE program_result
    OUTPUT_VARIABLE program_output
    ERROR_VARIABLE program_error
)
string(FIND "${program_output}${program_error}" "\n${expected} (${VERSION})\n" position)
if(NOT program_result EQUAL 0 OR position EQUAL -1)
    message(
        FATAL_ERROR
        "Expected the line '${expected} (${VERSION})' (exit ${program_result}):\n"
        "${program_output}${program_error}"
    )
endif()
