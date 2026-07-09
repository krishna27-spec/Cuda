#include <cuda_runtime.h>
#include <stdio.h>
#include "buffer.cuh"
#include "utils.cuh"
#include <iostream>

__global__ void gather_kernel_coalesced(
    int batch_size,
    int input_shape,
    int n_actions,
    const int* d_indices,
    const float* d_state_memory,
    const float* d_action_memory,
    const float* d_reward_memory,
    const float* d_next_state_memory,
    const float* d_terminal_memory,
    float* d_state_batch,
    float* d_action_batch,
    float* d_reward_batch,
    float* d_next_state_batch,
    float* d_done_batch)
{
    int sample_idx = blockIdx.y; 
    int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (sample_idx >= batch_size) return;
    
    int history_index = d_indices[sample_idx];

    if (feature_idx == 0) {
        d_reward_batch[sample_idx] = d_reward_memory[history_index];
        d_done_batch[sample_idx]   = d_terminal_memory[history_index];
    }

    if (feature_idx < input_shape) {
        int src_offset  = (history_index * input_shape) + feature_idx;
        int dest_offset = (sample_idx * input_shape) + feature_idx;
        d_state_batch[dest_offset] = d_state_memory[src_offset];
        d_next_state_batch[dest_offset] = d_next_state_memory[src_offset];
    }

    if (feature_idx < n_actions) {
        int src_offset  = (history_index * n_actions) + feature_idx;
        int dest_offset = (sample_idx * n_actions) + feature_idx;
        d_action_batch[dest_offset] = d_action_memory[src_offset];
    }
}

__global__ void scatter_kernel_coalesced(
    int batch_size,
    int input_shape,
    int n_actions,
    int max_size,
    int start_index,
    const float* d_state_batch,
    const float* d_action_batch,
    const float* d_reward_batch,
    const float* d_next_state_batch,
    const float* d_done_batch,
    float* d_state_memory,
    float* d_action_memory,
    float* d_reward_memory,
    float* d_next_state_memory,
    float* d_terminal_memory)
{
    int sample_idx = blockIdx.y; 
    int feature_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (sample_idx >= batch_size) return;
    
    int history_index = (start_index + sample_idx) % max_size;

    if (feature_idx == 0) {
        d_reward_memory[history_index]   = d_reward_batch[sample_idx];
        d_terminal_memory[history_index] = d_done_batch[sample_idx];
    }

    if (feature_idx < input_shape) {
        int src_offset  = (sample_idx * input_shape) + feature_idx;
        int dest_offset = (history_index * input_shape) + feature_idx;
        d_state_memory[dest_offset]      = d_state_batch[src_offset];
        d_next_state_memory[dest_offset] = d_next_state_batch[src_offset];
    }

    if (feature_idx < n_actions) {
        int src_offset  = (sample_idx * n_actions) + feature_idx;
        int dest_offset = (history_index * n_actions) + feature_idx;
        d_action_memory[dest_offset]     = d_action_batch[src_offset];
    }
}

ReplayBuffer::ReplayBuffer(int max_size, int input_shape, int n_actions)
    : h_input_shape(input_shape), h_n_actions(n_actions), h_mem_size(max_size), mem_ctr(0)
{
    CUDA_CHECK(cudaMalloc(&d_current_size, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_current_size, 0, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_state_memory, h_mem_size * input_shape * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_next_state_memory, h_mem_size * input_shape * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_action_memory, h_mem_size * n_actions * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_reward_memory, h_mem_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_terminal_memory, h_mem_size * sizeof(float)));

    int num_envs = 1;
    CUDA_CHECK(cudaMalloc(&d_stage_state,      num_envs * input_shape * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage_next_state, num_envs * input_shape * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage_action,     num_envs * n_actions * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage_reward,     num_envs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stage_done,       num_envs * sizeof(float)));
}

ReplayBuffer::~ReplayBuffer(){
    // Bypass CUDA_CHECK to prevent throwing inside an implicit noexcept block
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "[❌ CUDA Error in ReplayBuffer Destructor]: " 
                  << cudaGetErrorString(err) << " (cudaDeviceSynchronize failed)\n";
    }

    // Safely free all VRAM workspaces without letting errors crash the teardown loop
    cudaFree(d_current_size);
    cudaFree(d_state_memory);
    cudaFree(d_next_state_memory);
    cudaFree(d_action_memory);
    cudaFree(d_reward_memory);
    cudaFree(d_terminal_memory);
    
    cudaFree(d_stage_state);
    cudaFree(d_stage_next_state);
    cudaFree(d_stage_action);
    cudaFree(d_stage_reward);
    cudaFree(d_stage_done);
}

void ReplayBuffer::store_transition(float* state, float* action, float* reward, float* next_state, float* done, cudaStream_t stream){
    size_t raw_count = mem_ctr.fetch_add(1);
    int index = raw_count % h_mem_size;
    
    CUDA_CHECK(cudaMemcpyAsync(d_state_memory + index * h_input_shape, state, h_input_shape * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_next_state_memory + index * h_input_shape, next_state, h_input_shape * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_action_memory + index * h_n_actions, action, h_n_actions * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_reward_memory + index, reward, sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_terminal_memory + index, done, sizeof(float), cudaMemcpyHostToDevice, stream));
}

void ReplayBuffer::store_transitions_batched(
    int num_envs, 
    const float* h_states, 
    const float* h_actions, 
    const float* h_rewards, 
    const float* h_next_states, 
    const float* h_dones, 
    cudaStream_t stream)
{
    size_t start_raw_count = mem_ctr.fetch_add(num_envs);
    int start_index = start_raw_count % h_mem_size;

    CUDA_CHECK(cudaMemcpyAsync(d_stage_state,      h_states,      num_envs * h_input_shape * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_next_state, h_next_states, num_envs * h_input_shape * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_action,     h_actions,     num_envs * h_n_actions * sizeof(float),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_reward,     h_rewards,     num_envs * sizeof(float),                 cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_done,       h_dones,       num_envs * sizeof(float),                 cudaMemcpyHostToDevice, stream));

    int max_features = h_input_shape > h_n_actions ? h_input_shape : h_n_actions;
    dim3 threads_per_block(256, 1);
    dim3 blocks_per_grid((max_features + 256 - 1) / 256, num_envs);

    scatter_kernel_coalesced<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        num_envs, h_input_shape, h_n_actions, h_mem_size, start_index,
        d_stage_state, d_stage_action, d_stage_reward, d_stage_next_state, d_stage_done,
        d_state_memory, d_action_memory, d_reward_memory, d_next_state_memory, d_terminal_memory
    );
}

void ReplayBuffer::sample_buffer(
    int batch_size, int* d_indices,
    float* d_state_batch, float* d_action_batch, float* d_reward_batch,
    float* d_next_state_batch, float* d_done_batch, cudaStream_t stream)
{
    int max_features = h_input_shape > h_n_actions ? h_input_shape : h_n_actions;
    
    dim3 threads_per_block(256, 1);
    dim3 blocks_per_grid((max_features + 256 - 1) / 256, batch_size);

    gather_kernel_coalesced<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        batch_size, h_input_shape, h_n_actions, d_indices,
        d_state_memory, d_action_memory, d_reward_memory, d_next_state_memory, d_terminal_memory,
        d_state_batch, d_action_batch, d_reward_batch, d_next_state_batch, d_done_batch
    );

    CUDA_CHECK(cudaGetLastError());
}