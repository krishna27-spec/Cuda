#ifndef BUFFER_CUH
#define BUFFER_CUH
#include <cuda_runtime.h>
#include <stdio.h>
#include <atomic>

class ReplayBuffer{
    private:
        int h_n_actions;
        int h_input_shape;
        int h_mem_size;
        std::atomic<size_t> mem_ctr;
        float* d_state_memory;
        float* d_next_state_memory;
        float* d_action_memory;
        float* d_reward_memory;
        float* d_terminal_memory;
        int* d_current_size;
        
        float* d_stage_state;
        float* d_stage_next_state;
        float* d_stage_action;
        float* d_stage_reward;
        float* d_stage_done;
        
    public:
        ReplayBuffer(int max_size, int input_shape, int n_actions);
        ~ReplayBuffer();
        int* get_device_size_ptr() const { return d_current_size; }
        int get_current_size_host() const {
            size_t count = mem_ctr.load();
            return count > h_mem_size ? h_mem_size : count;
        }
        void store_transition(float* state, float* action, float* reward, float* next_state, float* done, cudaStream_t stream = 0); 
        
        void store_transitions_batched(int num_envs, const float* h_states, const float* h_actions, const float* h_rewards, const float* h_next_states, const float* h_dones, cudaStream_t stream = 0);
        
        void sample_buffer(int batch_size, int* d_indices, float* d_state_batch, float* d_action_batch, float* d_reward_batch, float* d_next_state_batch, float* d_done_batch, cudaStream_t stream = 0);        
        ReplayBuffer(const ReplayBuffer&) = delete;
        ReplayBuffer& operator=(const ReplayBuffer&) = delete;
};
#endif