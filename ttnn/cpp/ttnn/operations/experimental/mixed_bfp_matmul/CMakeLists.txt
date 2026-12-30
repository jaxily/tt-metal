include(sources.cmake)

add_library(ttnn_op_experimental_mixed_bfp_matmul ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::MixedBfpMatmul ALIAS ttnn_op_experimental_mixed_bfp_matmul)

tt_reuse_precompile_headers(ttnn_op_experimental_mixed_bfp_matmul TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_mixed_bfp_matmul)

set_target_properties(
    ttnn_op_experimental_mixed_bfp_matmul
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    device/kernels/*.cpp
    device/kernels/*.h
    device/kernels/*.hpp
)

target_sources(
    ttnn_op_experimental_mixed_bfp_matmul
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_SRCS}
)

target_link_libraries(ttnn_op_experimental_mixed_bfp_matmul PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_experimental_mixed_bfp_matmul
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/mixed_bfp_matmul
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_experimental_mixed_bfp_matmul FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_NANOBIND_SRCS})
endif()
