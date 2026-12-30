# Source files for ttnn_op_experimental_mixed_bfp_matmul.

set(TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_API_HEADERS mixed_bfp_matmul.hpp)

set(TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_SRCS
    mixed_bfp_matmul.cpp
    device/mixed_bfp_matmul_device_operation.cpp
    device/mixed_bfp_matmul_program_factory.cpp
)

set(TTNN_OP_EXPERIMENTAL_MIXED_BFP_MATMUL_NANOBIND_SRCS mixed_bfp_matmul_nanobind.cpp)
