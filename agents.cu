#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <string>
#include "buffer.cuh"
#include "utils.cuh"
#include "agent.cuh"

// --- GLOBAL SHARED KERNELS ---
__global__ void increment_step_kernel(int* d_step_count) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        (*d_step_count)++;
    }
}

__global__ void soft_update_kernel(float* d_target, const float* d_online, float tau, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        d_target[idx] = tau * d_online[idx] + (1.0f - tau) * d_target[idx];
    }
}

// Helper kernel to populate the persistent vector of ones with float values
__global__ void init_ones_vector(float* d_ones, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) d_ones[idx] = 1.0f;
}

// Element-wise routing to assemble state-action configurations for the Critics
__global__ void concat_states_actions_kernel(
    const float* __restrict__ d_state_batch, 
    const float* __restrict__ d_action_batch, 
    float* __restrict__ d_input_conc, 
    int state_size, 
    int action_size, 
    int total_elements) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int combined_size = state_size + action_size;
    int row = idx / combined_size; 
    int col = idx % combined_size; 

    if (col < state_size) {
        int state_idx = row * state_size + col;
        d_input_conc[idx] = d_state_batch[state_idx];
    } 
    else {
        int action_col = col - state_size;
        int action_idx = row * action_size + action_col;
        d_input_conc[idx] = d_action_batch[action_idx];
    }
}

// Fused bias addition and ReLU activation
__global__ void fusion_activation_layer(float* input_weight, float* input_bias, int layer_size, int total_size, bool apply_relu){
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total_size) return;

    if (apply_relu) {
        input_weight[idx] = fmaxf(input_weight[idx] + input_bias[idx % layer_size], 0.0f);
    }
    else {
         input_weight[idx] = input_weight[idx] + input_bias[idx % layer_size];
    }
}

// Fused bias addition, Tanh scaling, and boundary mapping for the Actor output
__global__ void actor_fused_tanh_kernel(
    float* d_out, 
    const float* d_bias, 
    int action_dims, 
    int total_elements, 
    float max_action) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int feature_idx = idx % action_dims;
    float val = d_out[idx] + d_bias[feature_idx];
    d_out[idx] = tanhf(val) * max_action;
}


// Delta filtering kernel using the derivative of the ReLU function
__global__ void relu_backward_kernel(float *grad, float *x, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        grad[idx] *= (x[idx] > 0.0f ? 1.0f : 0.0f);
    }
}

__global__ void actor_tanh_backward_kernel(float* d_grad_out3, const float* d_action_batch_out, const float* d_action_grad, float max_action, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    float tanh_z = d_action_batch_out[idx] / max_action;
    float dtanh = max_action * (1.0f - tanh_z * tanh_z);
    d_grad_out3[idx] = d_action_grad[idx] * dtanh;
}

__global__ void fused_adam_kernel(
    float* d_weights, 
    const float* d_gradients, 
    float* d_m, 
    float* d_v, 
    float lr_max,                    // Passed by value (Graph static)
    float lr_min,                    // Passed by value (Graph static)
    int t_max,                       // Passed by value (Graph static)
    float beta1, 
    float beta2, 
    float epsilon, 
    const int* d_step_count,         // The ONLY pointer needed for timeline state
    int total_elements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        // Read the true live step timeline value from VRAM
        int step = *d_step_count;

        // Safeguard: Cap current step at t_max so learning rate doesn't climb back up
        float cur_step = fminf(static_cast<float>(step), static_cast<float>(t_max));
        
        // Compute Cosine Annealing entirely on-chip using hardware SFU units
        float pi = 3.141592653589793f;
        float lr = lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf((pi * cur_step) / static_cast<float>(t_max)));

        // Compute Adam time-step scalars natively
        float bias_correction1 = 1.0f - powf(beta1, static_cast<float>(step));
        float bias_correction2 = 1.0f - powf(beta2, static_cast<float>(step));

        // Compute updated moving averages
        float new_m = beta1 * d_m[idx] + (1.0f - beta1) * d_gradients[idx];
        float new_v = beta2 * d_v[idx] + (1.0f - beta2) * d_gradients[idx] * d_gradients[idx];
        
        // Apply bias corrections
        float _new_m = new_m / bias_correction1;
        float _new_v = new_v / bias_correction2;
        
        // Update parameter weights in-place
        d_weights[idx] -= (lr * _new_m) / (sqrtf(_new_v) + epsilon);
        
        // Write tracking states back to persistent memory
        d_m[idx] = new_m;
        d_v[idx] = new_v;
    }         
}
// --- TWIN CRITIC METHODS ---

TwinCritic::TwinCritic(int state_dims, int action_dims, int fc1_dims, int fc2_dims, int batch_size, std::string model_name,
        float lr_max,
    float lr_min,
    int t_max)
: h_state_dims(state_dims), h_action_dims(action_dims), h_fc1_dims(fc1_dims), h_fc2_dims(fc2_dims), name(model_name), h_batch_size(batch_size),
h_lr_max(lr_max), h_lr_min(lr_min), h_t_max(t_max)
{   // Allocate and initialize persistent optimization step timeline in VRAM
    CUDA_CHECK(cudaMalloc(&d_step_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_step_count, 0, sizeof(int)));
    // Allocate and initialize persistent vector of ones for bias reduction matrix math
    CUDA_CHECK(cudaMalloc(&d_ones, h_batch_size * sizeof(float)));
    int ones_blocks = (h_batch_size + 256 - 1) / 256;
    init_ones_vector<<<ones_blocks, 256>>>(d_ones, h_batch_size);

    CUBLAS_CHECK(cublasCreate(&cublas_handle_q1));
    CUBLAS_CHECK(cublasCreate(&cublas_handle_q2));
    
    // Allocate Forward Pass Workspace Buffers
    CUDA_CHECK(cudaMalloc(&d_input_conc, h_batch_size * (h_action_dims + h_state_dims) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_w1, (h_action_dims + h_state_dims) * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_w1, (h_action_dims + h_state_dims) * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_w2, h_fc1_dims * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_w2, h_fc1_dims * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_b1, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b1, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_b2, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b2, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_w3, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_w3, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_b3, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b3, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_out1, h_batch_size * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_out1, h_batch_size * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_out2, h_batch_size * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_out2, h_batch_size * h_fc2_dims * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_q1_b1, 0, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q1_b2, 0, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q1_b3, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b1, 0, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b2, 0, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b3, 0, sizeof(float)));

    // Allocate Backward Pass Workspace Buffers

    // --- ALLOCATE AND INITIALIZE ADAM STATES ---
    int input_dims = h_state_dims + h_action_dims;

    // Layer 1 Size Definitions
    size_t l1_w_bytes = input_dims * h_fc1_dims * sizeof(float);
    size_t l1_b_bytes = h_fc1_dims * sizeof(float);

    // Layer 2 Size Definitions
    size_t l2_w_bytes = h_fc1_dims * h_fc2_dims * sizeof(float);
    size_t l2_b_bytes = h_fc2_dims * sizeof(float);

    // Layer 3 Size Definitions
    size_t l3_w_bytes = h_fc2_dims * 1 * sizeof(float);
    size_t l3_b_bytes = 1 * sizeof(float);

    // Allocating and Zeroing Critic 1 (Q1) Moments
    CUDA_CHECK(cudaMalloc(&d_q1_w1_m, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w1_m, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_w1_v, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w1_v, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b1_m, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b1_m, 0, l1_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b1_v, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b1_v, 0, l1_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_q1_w2_m, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w2_m, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_w2_v, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w2_v, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b2_m, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b2_m, 0, l2_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b2_v, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b2_v, 0, l2_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_q1_w3_m, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w3_m, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_w3_v, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_q1_w3_v, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b3_m, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b3_m, 0, l3_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_b3_v, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_q1_b3_v, 0, l3_b_bytes));

    // Allocating and Zeroing Critic 2 (Q2) Moments
    CUDA_CHECK(cudaMalloc(&d_q2_w1_m, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w1_m, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_w1_v, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w1_v, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b1_m, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b1_m, 0, l1_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b1_v, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b1_v, 0, l1_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_q2_w2_m, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w2_m, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_w2_v, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w2_v, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b2_m, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b2_m, 0, l2_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b2_v, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b2_v, 0, l2_b_bytes));

    // Output dimension is 1
    CUDA_CHECK(cudaMalloc(&d_q2_w3_m, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w3_m, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_w3_v, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_q2_w3_v, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b3_m, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b3_m, 0, l3_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q2_b3_v, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_q2_b3_v, 0, l3_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_q1_w1_grad, input_dims * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_w1_grad, input_dims * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_w2_grad, h_fc1_dims * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_w2_grad, h_fc1_dims * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_w3_grad, h_fc2_dims * 1 * sizeof(float))); 
    CUDA_CHECK(cudaMalloc(&d_q2_w3_grad, h_fc2_dims * 1 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_q1_b1_grad, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b1_grad, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_b2_grad, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b2_grad, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_b3_grad, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_b3_grad, 1 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_q1_grad_out2, h_batch_size * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_grad_out2, h_batch_size * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q1_grad_out1, h_batch_size * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q2_grad_out1, h_batch_size * h_fc1_dims * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_q1_b1_grad, 0, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b1_grad, 0, h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q1_b2_grad, 0, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b2_grad, 0, h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q1_b3_grad, 0, 1 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_q2_b3_grad, 0, 1 * sizeof(float)));

    CUDA_CHECK(cudaEventCreateWithFlags(&concat_ready, cudaEventDisableTiming));
}

TwinCritic::~TwinCritic() {
    if (cublas_handle_q1) cublasDestroy(cublas_handle_q1);
    if (cublas_handle_q2) cublasDestroy(cublas_handle_q2);
    cudaFree(d_step_count);

    cudaEventDestroy(concat_ready);

    cudaFree(d_input_conc);
    cudaFree(d_ones);

    cudaFree(d_q1_w1);  cudaFree(d_q2_w1);
    cudaFree(d_q1_w2);  cudaFree(d_q2_w2);
    cudaFree(d_q1_w3);  cudaFree(d_q2_w3);

    cudaFree(d_q1_b1);  cudaFree(d_q2_b1);
    cudaFree(d_q1_b2);  cudaFree(d_q2_b2);
    cudaFree(d_q1_b3);  cudaFree(d_q2_b3);

    cudaFree(d_q1_out1); cudaFree(d_q2_out1);
    cudaFree(d_q1_out2); cudaFree(d_q2_out2);


    cudaFree(d_q1_w1_grad); cudaFree(d_q2_w1_grad);
    cudaFree(d_q1_w2_grad); cudaFree(d_q2_w2_grad);
    cudaFree(d_q1_w3_grad); cudaFree(d_q2_w3_grad);

    cudaFree(d_q1_b1_grad); cudaFree(d_q2_b1_grad);
    cudaFree(d_q1_b2_grad); cudaFree(d_q2_b2_grad);
    cudaFree(d_q1_b3_grad); cudaFree(d_q2_b3_grad);

    cudaFree(d_q1_grad_out1); cudaFree(d_q2_grad_out1);
    cudaFree(d_q1_grad_out2); cudaFree(d_q2_grad_out2);
    cudaFree(d_q1_w1_m); cudaFree(d_q1_w1_v); cudaFree(d_q2_w1_m); cudaFree(d_q2_w1_v);
    cudaFree(d_q1_b1_m); cudaFree(d_q1_b1_v); cudaFree(d_q2_b1_m); cudaFree(d_q2_b1_v);
    cudaFree(d_q1_w2_m); cudaFree(d_q1_w2_v); cudaFree(d_q2_w2_m); cudaFree(d_q2_w2_v);
    cudaFree(d_q1_b2_m); cudaFree(d_q1_b2_v); cudaFree(d_q2_b2_m); cudaFree(d_q2_b2_v);
    cudaFree(d_q1_w3_m); cudaFree(d_q1_w3_v); cudaFree(d_q2_w3_m); cudaFree(d_q2_w3_v);
    cudaFree(d_q1_b3_m); cudaFree(d_q1_b3_v); cudaFree(d_q2_b3_m); cudaFree(d_q2_b3_v);
}

void TwinCritic::weight_initialise(
            float* h_q1_w1, float* h_q1_w2, float* h_q1_w3,
            float* h_q2_w1, float* h_q2_w2, float* h_q2_w3)
{
    CUDA_CHECK(cudaMemcpy(d_q1_w1, h_q1_w1, (h_state_dims + h_action_dims) * h_fc1_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q1_w2, h_q1_w2, h_fc1_dims * h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q1_w3, h_q1_w3, h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_q2_w1, h_q2_w1, (h_state_dims + h_action_dims) * h_fc1_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q2_w2, h_q2_w2, h_fc1_dims * h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q2_w3, h_q2_w3, h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));
}

void TwinCritic::forward(int batch_size, float* d_state_batch, float* d_action_batch, float* d_q1_batch_out, float* d_q2_batch_out, cudaStream_t stream1, cudaStream_t stream2){
    int combined_size = h_state_dims + h_action_dims;
    int total_elements = batch_size * combined_size;
    
    int threads_per_block = 256;
    int blocks_per_grid = (total_elements + threads_per_block - 1) / threads_per_block;

    concat_states_actions_kernel<<<blocks_per_grid, threads_per_block, 0, stream1>>>(
        d_state_batch, d_action_batch, d_input_conc, h_state_dims, h_action_dims, total_elements
    );

    cudaEventRecord(concat_ready, stream1);
    cudaStreamWaitEvent(stream2, concat_ready, 0);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    int input_dims = h_state_dims + h_action_dims;

    CUBLAS_CHECK(cublasSetStream(cublas_handle_q1, stream1));
    CUBLAS_CHECK(cublasSetStream(cublas_handle_q2, stream2));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_N,
        h_fc1_dims, batch_size, input_dims,
        &alpha, d_q1_w1, h_fc1_dims,
        d_input_conc, input_dims, &beta,
        d_q1_out1, h_fc1_dims
    ));
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_N,
        h_fc1_dims, batch_size, input_dims,
        &alpha, d_q2_w1, h_fc1_dims,
        d_input_conc, input_dims, &beta,
        d_q2_out1, h_fc1_dims
    ));

    int layer_1_size = batch_size * h_fc1_dims;
    int layer_1_block = (layer_1_size + threads_per_block - 1) / threads_per_block;

    fusion_activation_layer<<<layer_1_block, threads_per_block, 0, stream1>>>(d_q1_out1, d_q1_b1, h_fc1_dims, layer_1_size, true);
    fusion_activation_layer<<<layer_1_block, threads_per_block, 0, stream2>>>(d_q2_out1, d_q2_b1, h_fc1_dims, layer_1_size, true);

    CUBLAS_CHECK(cublasSgemm(cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_N,
                               h_fc2_dims, batch_size, h_fc1_dims,
                               &alpha, d_q1_w2, h_fc2_dims,
                               d_q1_out1, h_fc1_dims, &beta,
                               d_q1_out2, h_fc2_dims));
    
    CUBLAS_CHECK(cublasSgemm(cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_N,
                               h_fc2_dims, batch_size, h_fc1_dims,
                               &alpha, d_q2_w2, h_fc2_dims,
                               d_q2_out1, h_fc1_dims, &beta,
                               d_q2_out2, h_fc2_dims));

    int layer2_elements = batch_size * h_fc2_dims;
    int layer2_blocks = (layer2_elements + threads_per_block - 1) / threads_per_block;

    fusion_activation_layer<<<layer2_blocks, threads_per_block, 0, stream1>>>(d_q1_out2, d_q1_b2, h_fc2_dims, layer2_elements, true);
    fusion_activation_layer<<<layer2_blocks, threads_per_block, 0, stream2>>>(d_q2_out2, d_q2_b2, h_fc2_dims, layer2_elements, true);

    CUBLAS_CHECK(cublasSgemm(cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_N,
                               1, batch_size, h_fc2_dims,
                               &alpha, d_q1_w3, 1,
                               d_q1_out2, h_fc2_dims, &beta,
                               d_q1_batch_out, 1));

    CUBLAS_CHECK(cublasSgemm(cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_N,
                               1, batch_size, h_fc2_dims,
                               &alpha, d_q2_w3, 1,
                               d_q2_out2, h_fc2_dims, &beta,
                               d_q2_batch_out, 1));

    int output_elements = batch_size * 1;
    int output_blocks = (output_elements + threads_per_block - 1) / threads_per_block;

    fusion_activation_layer<<<output_blocks, threads_per_block, 0, stream1>>>(d_q1_batch_out, d_q1_b3, 1, output_elements, false);
    fusion_activation_layer<<<output_blocks, threads_per_block, 0, stream2>>>(d_q2_batch_out, d_q2_b3, 1, output_elements, false);
}

void TwinCritic::backward(int batch_size, float* d_action_grad_out, float* d_q1_batch_out, float* d_q2_batch_out, cudaStream_t stream, cudaStream_t stream2){    
    const int thread_per_block = 256;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUBLAS_CHECK(cublasSetStream(cublas_handle_q1, stream));
    CUBLAS_CHECK(cublasSetStream(cublas_handle_q2, stream2));

    // --- LAYER 3 PARAMETER GRADIENTS (W3 & B3) ---
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_T,
        1, h_fc2_dims, batch_size,
        &alpha, d_q1_batch_out, 1,
        d_q1_out2, h_fc2_dims, &beta,
        d_q1_w3_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_T,
        1, h_fc2_dims, batch_size,
        &alpha, d_q2_batch_out, 1,
        d_q2_out2, h_fc2_dims, &beta,
        d_q2_w3_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q1, CUBLAS_OP_N,
        1, batch_size,
        &alpha, d_q1_batch_out, 1,
        d_ones, 1, &beta,
        d_q1_b3_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q2, CUBLAS_OP_N,
        1, batch_size,
        &alpha, d_q2_batch_out, 1,
        d_ones, 1, &beta,
        d_q2_b3_grad, 1
    ));

    // --- STEP INTO LAYER 2: ACTIVATION GRADIENTS (X2 GRAD) ---
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc2_dims, batch_size, 1,
        &alpha, d_q1_w3, 1,
        d_q1_batch_out, 1, &beta,
        d_q1_grad_out2, h_fc2_dims
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc2_dims, batch_size, 1,
        &alpha, d_q2_w3, 1,
        d_q2_batch_out, 1, &beta,
        d_q2_grad_out2, h_fc2_dims
    ));

    // --- APPLY LAYER 2 RELU BACKWARD GATE ---
    int total_elements_l2 = batch_size * h_fc2_dims;
    int blocks_l2 = (total_elements_l2 + thread_per_block - 1) / thread_per_block;

    relu_backward_kernel<<<blocks_l2, thread_per_block, 0, stream>>>(d_q1_grad_out2, d_q1_out2, total_elements_l2);
    relu_backward_kernel<<<blocks_l2, thread_per_block, 0, stream2>>>(d_q2_grad_out2, d_q2_out2, total_elements_l2);

    // --- LAYER 2 PARAMETER GRADIENTS (W2 & B2) ---
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc2_dims, h_fc1_dims, batch_size,
        &alpha, d_q1_grad_out2, h_fc2_dims,
        d_q1_out1, h_fc1_dims, &beta,
        d_q1_w2_grad, h_fc2_dims
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc2_dims, h_fc1_dims, batch_size,
        &alpha, d_q2_grad_out2, h_fc2_dims,
        d_q2_out1, h_fc1_dims, &beta,
        d_q2_w2_grad, h_fc2_dims
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q1, CUBLAS_OP_N,
        h_fc2_dims, batch_size,
        &alpha, d_q1_grad_out2, h_fc2_dims,
        d_ones, 1, &beta,
        d_q1_b2_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q2, CUBLAS_OP_N,
        h_fc2_dims, batch_size,
        &alpha, d_q2_grad_out2, h_fc2_dims,
        d_ones, 1, &beta,
        d_q2_b2_grad, 1
    ));

    // --- STEP INTO LAYER 1: ACTIVATION GRADIENTS (X1 GRAD) ---
    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc1_dims, batch_size, h_fc2_dims,
        &alpha, d_q1_w2, h_fc2_dims,
        d_q1_grad_out2, h_fc2_dims, &beta,
        d_q1_grad_out1, h_fc1_dims
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc1_dims, batch_size, h_fc2_dims,
        &alpha, d_q2_w2, h_fc2_dims,
        d_q2_grad_out2, h_fc2_dims, &beta,
        d_q2_grad_out1, h_fc1_dims
    ));

    // --- APPLY LAYER 1 RELU BACKWARD GATE ---
    int total_elements_l1 = batch_size * h_fc1_dims;
    int blocks_l1 = (total_elements_l1 + thread_per_block - 1) / thread_per_block;

    relu_backward_kernel<<<blocks_l1, thread_per_block, 0, stream>>>(d_q1_grad_out1, d_q1_out1, total_elements_l1);
    relu_backward_kernel<<<blocks_l1, thread_per_block, 0, stream2>>>(d_q2_grad_out1, d_q2_out1, total_elements_l1);

    // --- LAYER 1 PARAMETER GRADIENTS (W1 & B1) ---
    int input_dims = h_state_dims + h_action_dims;

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q1, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc1_dims, input_dims, batch_size,
        &alpha, d_q1_grad_out1, h_fc1_dims,
        d_input_conc, input_dims, &beta,
        d_q1_w1_grad, h_fc1_dims
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle_q2, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc1_dims, input_dims, batch_size,
        &alpha, d_q2_grad_out1, h_fc1_dims,
        d_input_conc, input_dims, &beta,
        d_q2_w1_grad, h_fc1_dims
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q1, CUBLAS_OP_N,
        h_fc1_dims, batch_size,
        &alpha, d_q1_grad_out1, h_fc1_dims,
        d_ones, 1, &beta,
        d_q1_b1_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle_q2, CUBLAS_OP_N,
        h_fc1_dims, batch_size,
        &alpha, d_q2_grad_out1, h_fc1_dims,
        d_ones, 1, &beta,
        d_q2_b1_grad, 1
    ));

    // --- EXTRACT POLICY GRADIENT FOR ACTOR (CRITIC 1 ONLY) ---
// --- EXTRACT POLICY GRADIENT FOR ACTOR (CRITIC 1 ONLY) ---
    if (d_action_grad_out != nullptr) {
        // Reuse your pre-allocated concatenation buffer as zero-overhead workspace
        CUBLAS_CHECK(cublasSgemm(
            cublas_handle_q1, CUBLAS_OP_T, CUBLAS_OP_N,
            input_dims, batch_size, h_fc1_dims,
            &alpha, d_q1_w1, h_fc1_dims,
            d_q1_grad_out1, h_fc1_dims, &beta,
            d_input_conc, input_dims  // Saved directly to reusable VRAM
        ));

        // Strip away the state columns; copy only the action columns contiguously
        CUDA_CHECK(cudaMemcpy2DAsync(
            d_action_grad_out, h_action_dims * sizeof(float),
            d_input_conc + h_state_dims, input_dims * sizeof(float),
            h_action_dims * sizeof(float), batch_size,
            cudaMemcpyDeviceToDevice, stream
        ));
    }
}

void TwinCritic::soft_update(const TwinCritic* online, float tau, cudaStream_t stream1, cudaStream_t stream2) {
    const int threads = 256;
    int input_dims = h_state_dims + h_action_dims;
    
    int w1_elements = input_dims * h_fc1_dims;
    int b1_elements = h_fc1_dims;
    int w2_elements = h_fc1_dims * h_fc2_dims;
    int b2_elements = h_fc2_dims;
    int w3_elements = h_fc2_dims * 1;
    int b3_elements = 1;
    
    soft_update_kernel<<<(w1_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_w1, online->d_q1_w1, tau, w1_elements);
    soft_update_kernel<<<(b1_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_b1, online->d_q1_b1, tau, b1_elements);
    soft_update_kernel<<<(w2_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_w2, online->d_q1_w2, tau, w2_elements);
    soft_update_kernel<<<(b2_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_b2, online->d_q1_b2, tau, b2_elements);
    soft_update_kernel<<<(w3_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_w3, online->d_q1_w3, tau, w3_elements);
    soft_update_kernel<<<(b3_elements + threads - 1) / threads, threads, 0, stream1>>>(d_q1_b3, online->d_q1_b3, tau, b3_elements);
    
    soft_update_kernel<<<(w1_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_w1, online->d_q2_w1, tau, w1_elements);
    soft_update_kernel<<<(b1_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_b1, online->d_q2_b1, tau, b1_elements);
    soft_update_kernel<<<(w2_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_w2, online->d_q2_w2, tau, w2_elements);
    soft_update_kernel<<<(b2_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_b2, online->d_q2_b2, tau, b2_elements);
    soft_update_kernel<<<(w3_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_w3, online->d_q2_w3, tau, w3_elements);
    soft_update_kernel<<<(b3_elements + threads - 1) / threads, threads, 0, stream2>>>(d_q2_b3, online->d_q2_b3, tau, b3_elements);
}

void TwinCritic::update_weights(cudaStream_t stream, cudaStream_t stream2) {
    float lr_min = h_lr_min;
    float lr_max = h_lr_max;
    int t_max = h_t_max;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float epsilon = 1e-8f;

    const int threads = 256;
    int input_dims = h_state_dims + h_action_dims;

    int l1_w_elements = h_fc1_dims * input_dims;
    int l1_b_elements = h_fc1_dims;
    int l2_w_elements = h_fc2_dims * h_fc1_dims;
    int l2_b_elements = h_fc2_dims;
    int l3_w_elements = 1 * h_fc2_dims;
    int l3_b_elements = 1;

    // 1. Advance the global timeline exactly once on the primary stream
    increment_step_kernel<<<1, 1, 0, stream>>>(d_step_count);
    // Cross-stream sync anchor
    CUDA_CHECK(cudaEventRecord(concat_ready, stream));
    CUDA_CHECK(cudaStreamWaitEvent(stream2, concat_ready, 0));
    // =================================================================
    // --- CRITIC 1 (Q1) OPTIMIZER UPDATE LANES (stream) ---
    // =================================================================
    fused_adam_kernel<<<(l1_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_w1, d_q1_w1_grad, d_q1_w1_m, d_q1_w1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_w_elements
    );
    fused_adam_kernel<<<(l1_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_b1, d_q1_b1_grad, d_q1_b1_m, d_q1_b1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_b_elements
    );
    fused_adam_kernel<<<(l2_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_w2, d_q1_w2_grad, d_q1_w2_m, d_q1_w2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_w_elements
    );
    fused_adam_kernel<<<(l2_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_b2, d_q1_b2_grad, d_q1_b2_m, d_q1_b2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_b_elements
    );
    fused_adam_kernel<<<(l3_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_w3, d_q1_w3_grad, d_q1_w3_m, d_q1_w3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_w_elements
    );
    fused_adam_kernel<<<(l3_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_q1_b3, d_q1_b3_grad, d_q1_b3_m, d_q1_b3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_b_elements
    );

    // =================================================================
    // --- CRITIC 2 (Q2) OPTIMIZER UPDATE LANES (stream2) ---
    // =================================================================
    fused_adam_kernel<<<(l1_w_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_w1, d_q2_w1_grad, d_q2_w1_m, d_q2_w1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_w_elements
    );
    fused_adam_kernel<<<(l1_b_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_b1, d_q2_b1_grad, d_q2_b1_m, d_q2_b1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_b_elements
    );
    fused_adam_kernel<<<(l2_w_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_w2, d_q2_w2_grad, d_q2_w2_m, d_q2_w2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_w_elements
    );
    fused_adam_kernel<<<(l2_b_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_b2, d_q2_b2_grad, d_q2_b2_m, d_q2_b2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_b_elements
    );
    fused_adam_kernel<<<(l3_w_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_w3, d_q2_w3_grad, d_q2_w3_m, d_q2_w3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_w_elements
    );
    fused_adam_kernel<<<(l3_b_elements + threads - 1) / threads, threads, 0, stream2>>>(
        d_q2_b3, d_q2_b3_grad, d_q2_b3_m, d_q2_b3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_b_elements
    );
}
void TwinCritic::copy_weights_to_host(float* h_weights, cudaStream_t stream) {
    size_t offset = 0;
    int input_dims = h_state_dims + h_action_dims;

    // --- CRITIC 1 (Q1) MAPPING ---
    int q1_w1_count = input_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_w1, q1_w1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_w1_count;

    int q1_b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_b1, q1_b1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_b1_count;

    int q1_w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_w2, q1_w2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_w2_count;

    int q1_b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_b2, q1_b2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_b2_count;

    int q1_w3_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_w3, q1_w3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_w3_count;

    int q1_b3_count = 1;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q1_b3, q1_b3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q1_b3_count;

    // --- CRITIC 2 (Q2) MAPPING ---
    int q2_w1_count = input_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_w1, q2_w1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_w1_count;

    int q2_b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_b1, q2_b1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_b1_count;

    int q2_w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_w2, q2_w2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_w2_count;

    int q2_b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_b2, q2_b2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_b2_count;

    int q2_w3_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_w3, q2_w3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_w3_count;

    int q2_b3_count = 1;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_q2_b3, q2_b3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += q2_b3_count;
}
void TwinCritic::load_weights_from_host(const float* h_weights, cudaStream_t stream) {
    size_t offset = 0;
    int input_dims = h_state_dims + h_action_dims;

    int q1_w1_count = input_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_w1, h_weights + offset, q1_w1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_w1_count;

    int q1_b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_b1, h_weights + offset, q1_b1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_b1_count;

    int q1_w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_w2, h_weights + offset, q1_w2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_w2_count;

    int q1_b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_b2, h_weights + offset, q1_b2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_b2_count;

    int q1_w3_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_w3, h_weights + offset, q1_w3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_w3_count;

    int q1_b3_count = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_q1_b3, h_weights + offset, q1_b3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q1_b3_count;

    int q2_w1_count = input_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_w1, h_weights + offset, q2_w1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_w1_count;

    int q2_b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_b1, h_weights + offset, q2_b1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_b1_count;

    int q2_w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_w2, h_weights + offset, q2_w2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_w2_count;

    int q2_b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_b2, h_weights + offset, q2_b2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_b2_count;

    int q2_w3_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_w3, h_weights + offset, q2_w3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_w3_count;

    int q2_b3_count = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_q2_b3, h_weights + offset, q2_b3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += q2_b3_count;
}

// --- ACTOR METHODS ---

Actor::Actor(int state_dims, int action_dims, int fc1_dims, int fc2_dims, int batch_size, float max_act, std::string model_name,
    float lr_max,
    float lr_min,
    int t_max)
    : h_state_dims(state_dims), h_action_dims(action_dims), h_fc1_dims(fc1_dims), h_fc2_dims(fc2_dims), h_batch_size(batch_size), max_action(max_act), name(model_name),
    h_lr_max(lr_max), h_lr_min(lr_min),  h_t_max(t_max)
{
    CUDA_CHECK(cudaMalloc(&d_ones, h_batch_size * sizeof(float)));
    int ones_blocks = (h_batch_size + 256 - 1) / 256;
    init_ones_vector<<<ones_blocks, 256>>>(d_ones, h_batch_size);

    CUBLAS_CHECK(cublasCreate(&cublas_handle));

    size_t l1_w_bytes = h_state_dims * h_fc1_dims * sizeof(float);
    size_t l1_b_bytes = h_fc1_dims * sizeof(float);
    size_t l2_w_bytes = h_fc1_dims * h_fc2_dims * sizeof(float);
    size_t l2_b_bytes = h_fc2_dims * sizeof(float);
    size_t l3_w_bytes = h_fc2_dims * h_action_dims * sizeof(float);
    size_t l3_b_bytes = h_action_dims * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_step_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_step_count, 0, sizeof(int)));

    CUDA_CHECK(cudaMalloc(&d_w1, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_b1, l1_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b2, l2_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b3, l3_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_out1, h_batch_size * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2, h_batch_size * h_fc2_dims * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_b1, 0, l1_b_bytes));
    CUDA_CHECK(cudaMemset(d_b2, 0, l2_b_bytes));
    CUDA_CHECK(cudaMemset(d_b3, 0, l3_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_w1_grad, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_grad, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3_grad, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_b1_grad, l1_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b2_grad, l2_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b3_grad, l3_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_grad_out1, h_batch_size * h_fc1_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_out2, h_batch_size * h_fc2_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_out3, h_batch_size * h_action_dims * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_w1_m, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_w1_m, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1_v, l1_w_bytes)); CUDA_CHECK(cudaMemset(d_w1_v, 0, l1_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_b1_m, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_b1_m, 0, l1_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b1_v, l1_b_bytes)); CUDA_CHECK(cudaMemset(d_b1_v, 0, l1_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_w2_m, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_w2_m, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_v, l2_w_bytes)); CUDA_CHECK(cudaMemset(d_w2_v, 0, l2_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_b2_m, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_b2_m, 0, l2_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b2_v, l2_b_bytes)); CUDA_CHECK(cudaMemset(d_b2_v, 0, l2_b_bytes));

    CUDA_CHECK(cudaMalloc(&d_w3_m, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_w3_m, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_w3_v, l3_w_bytes)); CUDA_CHECK(cudaMemset(d_w3_v, 0, l3_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_b3_m, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_b3_m, 0, l3_b_bytes));
    CUDA_CHECK(cudaMalloc(&d_b3_v, l3_b_bytes)); CUDA_CHECK(cudaMemset(d_b3_v, 0, l3_b_bytes));
}

Actor::~Actor() {
    cublasDestroy(cublas_handle);
    cudaFree(d_step_count);
    cudaFree(d_ones);
    cudaFree(d_w1); cudaFree(d_w2); cudaFree(d_w3);
    cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_b3);
    cudaFree(d_out1); cudaFree(d_out2);

    cudaFree(d_w1_grad); cudaFree(d_w2_grad); cudaFree(d_w3_grad);
    cudaFree(d_b1_grad); cudaFree(d_b2_grad); cudaFree(d_b3_grad);
    cudaFree(d_grad_out1); cudaFree(d_grad_out2); cudaFree(d_grad_out3);

    cudaFree(d_w1_m); cudaFree(d_w1_v); cudaFree(d_b1_m); cudaFree(d_b1_v);
    cudaFree(d_w2_m); cudaFree(d_w2_v); cudaFree(d_b2_m); cudaFree(d_b2_v);
    cudaFree(d_w3_m); cudaFree(d_w3_v); cudaFree(d_b3_m); cudaFree(d_b3_v);
}

void Actor::weight_initialise(float* h_w1, float* h_w2, float* h_w3, float* h_b1, float* h_b2, float* h_b3) {
    CUDA_CHECK(cudaMemcpy(d_w1, h_w1, h_state_dims * h_fc1_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2, h_w2, h_fc1_dims * h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w3, h_w3, h_fc2_dims * h_action_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, h_fc1_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, h_fc2_dims * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b3, h_b3, h_action_dims * sizeof(float), cudaMemcpyHostToDevice));
}

void Actor::forward(int batch_size, const float* d_state_batch, float* d_action_batch_out, cudaStream_t stream) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    int threads_per_block = 256;

    CUBLAS_CHECK(cublasSetStream(cublas_handle, stream));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
        h_fc1_dims, batch_size, h_state_dims,
        &alpha, d_w1, h_fc1_dims,
        d_state_batch, h_state_dims, &beta,
        d_out1, h_fc1_dims
    ));
    int layer1_elements = batch_size * h_fc1_dims;
    fusion_activation_layer<<<(layer1_elements + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(d_out1, d_b1, h_fc1_dims, layer1_elements, true);

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
        h_fc2_dims, batch_size, h_fc1_dims,
        &alpha, d_w2, h_fc2_dims,
        d_out1, h_fc1_dims, &beta,
        d_out2, h_fc2_dims
    ));
    int layer2_elements = batch_size * h_fc2_dims;
    fusion_activation_layer<<<(layer2_elements + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(d_out2, d_b2, h_fc2_dims, layer2_elements, true);

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
        h_action_dims, batch_size, h_fc2_dims,
        &alpha, d_w3, h_action_dims,
        d_out2, h_fc2_dims, &beta,
        d_action_batch_out, h_action_dims
    ));
    int output_elements = batch_size * h_action_dims;
    actor_fused_tanh_kernel<<<(output_elements + threads_per_block - 1) / threads_per_block, threads_per_block, 0, stream>>>(d_action_batch_out, d_b3, h_action_dims, output_elements, max_action);
}

void Actor::backward(int batch_size, const float* d_state_batch, const float* d_action_batch_out, const float* d_action_grad, cudaStream_t stream) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int threads = 256;

    CUBLAS_CHECK(cublasSetStream(cublas_handle, stream));

    int output_elements = batch_size * h_action_dims;
    actor_tanh_backward_kernel<<<(output_elements + threads - 1) / threads, threads, 0, stream>>>(d_grad_out3, d_action_batch_out, d_action_grad, max_action, output_elements);

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        h_action_dims, h_fc2_dims, batch_size,
        &alpha, d_grad_out3, h_action_dims,
        d_out2, h_fc2_dims, &beta,
        d_w3_grad, h_action_dims
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle, CUBLAS_OP_N,
        h_action_dims, batch_size,
        &alpha, d_grad_out3, h_action_dims,
        d_ones, 1, &beta,
        d_b3_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc2_dims, batch_size, h_action_dims,
        &alpha, d_w3, h_action_dims,
        d_grad_out3, h_action_dims, &beta,
        d_grad_out2, h_fc2_dims
    ));

    int layer2_elements = batch_size * h_fc2_dims;
    relu_backward_kernel<<<(layer2_elements + threads - 1) / threads, threads, 0, stream>>>(d_grad_out2, d_out2, layer2_elements);

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc2_dims, h_fc1_dims, batch_size,
        &alpha, d_grad_out2, h_fc2_dims,
        d_out1, h_fc1_dims, &beta,
        d_w2_grad, h_fc2_dims
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle, CUBLAS_OP_N,
        h_fc2_dims, batch_size,
        &alpha, d_grad_out2, h_fc2_dims,
        d_ones, 1, &beta,
        d_b2_grad, 1
    ));

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
        h_fc1_dims, batch_size, h_fc2_dims,
        &alpha, d_w2, h_fc2_dims,
        d_grad_out2, h_fc2_dims, &beta,
        d_grad_out1, h_fc1_dims
    ));

    int layer1_elements = batch_size * h_fc1_dims;
    relu_backward_kernel<<<(layer1_elements + threads - 1) / threads, threads, 0, stream>>>(d_grad_out1, d_out1, layer1_elements);

    CUBLAS_CHECK(cublasSgemm(
        cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
        h_fc1_dims, h_state_dims, batch_size,
        &alpha, d_grad_out1, h_fc1_dims,
        d_state_batch, h_state_dims, &beta,
        d_w1_grad, h_fc1_dims
    ));

    CUBLAS_CHECK(cublasSgemv(
        cublas_handle, CUBLAS_OP_N,
        h_fc1_dims, batch_size,
        &alpha, d_grad_out1, h_fc1_dims,
        d_ones, 1, &beta,
        d_b1_grad, 1
    ));
}

void Actor::update_weights(cudaStream_t stream) {
    float lr_min = h_lr_min;
    float lr_max = h_lr_max;
    int t_max = h_t_max;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float epsilon = 1e-8f;

    const int threads = 256;

    int l1_w_elements = h_fc1_dims * h_state_dims;
    int l1_b_elements = h_fc1_dims;
    int l2_w_elements = h_fc2_dims * h_fc1_dims;
    int l2_b_elements = h_fc2_dims;
    int l3_w_elements = h_action_dims * h_fc2_dims;
    int l3_b_elements = h_action_dims;

    // 1. Advance the Actor's policy optimization timeline natively in VRAM
    increment_step_kernel<<<1, 1, 0, stream>>>(d_step_count);

    // 2. Launch fully autonomous updates using hardware SFU math logic
    fused_adam_kernel<<<(l1_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_w1, d_w1_grad, d_w1_m, d_w1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_w_elements
    );
    fused_adam_kernel<<<(l1_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_b1, d_b1_grad, d_b1_m, d_b1_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l1_b_elements
    );

    fused_adam_kernel<<<(l2_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_w2, d_w2_grad, d_w2_m, d_w2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_w_elements
    );
    fused_adam_kernel<<<(l2_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_b2, d_b2_grad, d_b2_m, d_b2_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l2_b_elements
    );

    fused_adam_kernel<<<(l3_w_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_w3, d_w3_grad, d_w3_m, d_w3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_w_elements
    );
    fused_adam_kernel<<<(l3_b_elements + threads - 1) / threads, threads, 0, stream>>>(
        d_b3, d_b3_grad, d_b3_m, d_b3_v,
        lr_max, lr_min, t_max, beta1, beta2, epsilon, d_step_count, l3_b_elements
    );
}
void Actor::copy_weights_to_host(float* h_weights, cudaStream_t stream) {
    size_t offset = 0;

    int w1_count = h_state_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_w1, w1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += w1_count;

    int b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_b1, b1_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += b1_count;

    int w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_w2, w2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += w2_count;

    int b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_b2, b2_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += b2_count;

    int w3_count = h_fc2_dims * h_action_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_w3, w3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += w3_count;

    int b3_count = h_action_dims;
    CUDA_CHECK(cudaMemcpyAsync(h_weights + offset, d_b3, b3_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    offset += b3_count;
}

void Actor::load_weights_from_host(const float* h_weights, cudaStream_t stream) {
    size_t offset = 0;

    int w1_count = h_state_dims * h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_w1, h_weights + offset, w1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += w1_count;

    int b1_count = h_fc1_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_b1, h_weights + offset, b1_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += b1_count;

    int w2_count = h_fc1_dims * h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_w2, h_weights + offset, w2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += w2_count;

    int b2_count = h_fc2_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_b2, h_weights + offset, b2_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += b2_count;

    int w3_count = h_fc2_dims * h_action_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_w3, h_weights + offset, w3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += w3_count;

    int b3_count = h_action_dims;
    CUDA_CHECK(cudaMemcpyAsync(d_b3, h_weights + offset, b3_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    offset += b3_count;
}

void Actor::soft_update(const Actor* online, float tau, cudaStream_t stream) {
    const int threads = 256;
    
    int w1_elements = h_state_dims * h_fc1_dims;
    soft_update_kernel<<<(w1_elements + threads - 1) / threads, threads, 0, stream>>>(d_w1, online->d_w1, tau, w1_elements);
    
    int b1_elements = h_fc1_dims;
    soft_update_kernel<<<(b1_elements + threads - 1) / threads, threads, 0, stream>>>(d_b1, online->d_b1, tau, b1_elements);
    
    int w2_elements = h_fc1_dims * h_fc2_dims;
    soft_update_kernel<<<(w2_elements + threads - 1) / threads, threads, 0, stream>>>(d_w2, online->d_w2, tau, w2_elements);
    
    int b2_elements = h_fc2_dims;
    soft_update_kernel<<<(b2_elements + threads - 1) / threads, threads, 0, stream>>>(d_b2, online->d_b2, tau, b2_elements);
    
    int w3_elements = h_fc2_dims * h_action_dims;
    soft_update_kernel<<<(w3_elements + threads - 1) / threads, threads, 0, stream>>>(d_w3, online->d_w3, tau, w3_elements);
    
    int b3_elements = h_action_dims;
    soft_update_kernel<<<(b3_elements + threads - 1) / threads, threads, 0, stream>>>(d_b3, online->d_b3, tau, b3_elements);
}