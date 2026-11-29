# Converts a binary file into a C++ header containing a byte array.
#
# Usage:
#   cmake -DINPUT=<binary> -DOUTPUT=<header> -DSYMBOL=<name> -P embed_metallib.cmake

if(NOT INPUT OR NOT OUTPUT OR NOT SYMBOL)
    message(FATAL_ERROR "INPUT, OUTPUT, and SYMBOL are required")
endif()

file(READ "${INPUT}" _hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _bytes "${_hex}")

file(WRITE "${OUTPUT}" "// Generated from ${INPUT}. Do not edit.\n")
file(APPEND "${OUTPUT}" "static const unsigned char ${SYMBOL}[] = {${_bytes}};\n")
file(APPEND "${OUTPUT}" "static const unsigned long ${SYMBOL}_size = sizeof(${SYMBOL});\n")
