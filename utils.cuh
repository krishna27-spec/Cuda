#ifndef UTILS_CUH
#define UTILS_CUH

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <string>
#include <stdexcept>

#define CUDA_CHECK(call)                                          \
    do {                                                          \
        cudaError_t err = (call);                                 \
        if (err != cudaSuccess) {                                 \
            throw std::runtime_error(                             \
                std::string(__FILE__) + ":" +                     \
                std::to_string(__LINE__) +                        \
                " CUDA Error: " +                                 \
                cudaGetErrorString(err));                         \
        }                                                         \
    } while (0)

#define CUBLAS_CHECK(call)                                        \
    do {                                                          \
        cublasStatus_t status = (call);                           \
        if (status != CUBLAS_STATUS_SUCCESS) {                    \
            throw std::runtime_error(                             \
                std::string(__FILE__) + ":" +                     \
                std::to_string(__LINE__) +                        \
                " cuBLAS Error: " +                               \
                std::to_string(static_cast<int>(status)));        \
        }                                                         \
    } while (0)

#endif