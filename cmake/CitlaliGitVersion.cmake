# The first word of `citlali --version`: `git describe` of the Citlali
# sources (tolteca v1 reads it as a revision of Citlali's repository), or
# "unknown" without Git or a checkout, as gw_dev printed it.
#
# Script mode, run by the citlali_git_version build step before the CLI
# compiles, so the word names the built sources also when CMake does not
# configure again (after a commit, a checkout or an edit):
#
#   cmake -DSOURCE_DIR=<dir> -DGIT_EXECUTABLE=<git> -DOUTPUT=<header> -P CitlaliGitVersion.cmake
#
# The header is written only when its content changes, so nothing compiles
# again when the sources did not move. tests/check_version_revision.cmake
# includes this file for citlali_git_describe().

function(citlali_git_describe output_var source_dir git_executable)
    set(value "unknown")
    if(git_executable)
        # Without optional locks: a build must not block the user's Git commands.
        execute_process(
            COMMAND
                "${git_executable}" --no-optional-locks
                describe --tags --always --broken
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE git_result
            OUTPUT_VARIABLE git_output
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(git_result EQUAL 0)
            set(value "${git_output}")
        endif()
    endif()
    set(${output_var} "${value}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
    citlali_git_describe(git_version "${SOURCE_DIR}" "${GIT_EXECUTABLE}")
    set(content "#pragma once

#define CITLALI_GIT_VERSION \"${git_version}\"
")
    if(EXISTS "${OUTPUT}")
        file(READ "${OUTPUT}" existing_content)
    endif()
    if(NOT existing_content STREQUAL content)
        file(WRITE "${OUTPUT}" "${content}")
    endif()
endif()
