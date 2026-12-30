include(sources.cmake)

add_library(ttnn_op_experimental_gated_delta_decode ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::GatedDeltaDecode ALIAS ttnn_op_experimental_gated_delta_decode)

tt_reuse_precompile_headers(ttnn_op_experimental_gated_delta_decode TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_gated_delta_decode)

set_target_properties(
    ttnn_op_experimental_gated_delta_decode
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

target_sources(
    ttnn_op_experimental_gated_delta_decode
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_GATED_DELTA_DECODE_API_HEADERS}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_GATED_DELTA_DECODE_SRCS}
)

target_link_libraries(
    ttnn_op_experimental_gated_delta_decode
    PRIVATE
        TT::Metalium
        TTNN::Ops::Matmul
        TTNN::Ops::Eltwise::Binary
    PUBLIC
        TTNN::Core
)

install(TARGETS ttnn_op_experimental_gated_delta_decode FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_GATED_DELTA_DECODE_NANOBIND_SRCS})
endif()
