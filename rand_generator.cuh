#ifndef RAND_GENERATOR_CUH
#define RAND_GENERATOR_CUH

#include <cuda_runtime.h>
#include <curand_kernel.h>

class GPURandomGenerator {
private:
    curandState* d_prng_states;
    int h_batch_size;

public:
    GPURandomGenerator(int batch_size, unsigned long long seed);
    ~GPURandomGenerator();

    curandState* get_states_ptr() const { return d_prng_states; }

    // Generates random uniformly distributed discrete indices entirely on-chip
    void generate_indices(int* d_indices, const int* d_current_size, cudaStream_t stream);
};

#endif