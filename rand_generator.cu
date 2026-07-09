#include "rand_generator.cuh"
#include "utils.cuh"

// Initialise random states across independent seed sequences once at boot
__global__ void setup_rand_kernel(curandState* states, unsigned long long seed, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        // Each thread gets the same seed but distinct sequence numbers to guarantee zero cross-correlation
        curand_init(seed, idx, 0, &states[idx]);
    }
}

// Graph-compatible uniform sampling kernel
__global__ void generate_indices_kernel(curandState* states, int* d_indices, const int* d_current_size, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        curandState local_state = states[idx];
        int current_size = *d_current_size;
        
        if (current_size > 0) {
            // curand_uniform outputs a floating value in the range (0.0f, 1.0f]
            float r = curand_uniform(&local_state);
            if (r >= 1.0f) r = 0.0f; // Defensively wrap boundary to [0.0f, 1.0f)
            
            // Map the float smoothly to discrete memory spaces
            d_indices[idx] = static_cast<int>(r * current_size);
        } else {
            d_indices[idx] = 0;
        }
        
        // Write the updated PRNG state back to global memory for the next loop execution
        states[idx] = local_state;
    }
}

GPURandomGenerator::GPURandomGenerator(int batch_size, unsigned long long seed)
    : h_batch_size(batch_size) 
{
    CUDA_CHECK(cudaMalloc(&d_prng_states, h_batch_size * sizeof(curandState)));
    
    int threads = 256;
    int blocks = (h_batch_size + threads - 1) / threads;
    
    setup_rand_kernel<<<blocks, threads>>>(d_prng_states, seed, h_batch_size);
    CUDA_CHECK(cudaDeviceSynchronize()); // Synchronize once at initialization
}

GPURandomGenerator::~GPURandomGenerator() {
    cudaFree(d_prng_states);
}

void GPURandomGenerator::generate_indices(int* d_indices, const int* d_current_size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (h_batch_size + threads - 1) / threads;
    
    generate_indices_kernel<<<blocks, threads, 0, stream>>>(d_prng_states, d_indices, d_current_size, h_batch_size);
}