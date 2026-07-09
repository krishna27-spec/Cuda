#include <cuda_runtime.h>
#include <time.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <atomic>
#include "utils.cuh"
#include "buffer.cuh"
#include "agent.cuh"
#include "rand_generator.cuh"

class Agent
{
private:
    // Hyperparameters

    float a_gamma;
    int a_input_dims;
    int a_layer1_size;
    int a_layer2_size;
    float a_tau;
    float a_max_action;
    float a_min_action;
    float a_noise;
    float a_actor_lr_max;
    float a_actor_lr_min;
    float a_critic_lr_max;
    float a_critic_lr_min;
    int a_t_max;

    // Replay Buffer
    ReplayBuffer* memory;

    // Training Parameters
    int a_batch_size;
    int learn_ct_step;
    std::atomic<int> time_step;
    int a_warm_up;
    int a_n_actions;
    int update_actor_iter;

    // Networks
    Actor* actor;
    TwinCritic* critic;

    Actor* target_actor;
    TwinCritic* target_critic;

    // Random Generator
    GPURandomGenerator* random;

    // Streams
    cudaStream_t stream_main;
    cudaStream_t stream_side;
    cudaEvent_t critic_sync;

    // Environment Step Buffers
    float* cur_state;
    float* next_cur_state;
    float* cur_reward;
    float* cur_done;
    float* cur_actions;

    // Training Buffers
    float* target_actions;
    float* critic1_q;
    float* critic2_q;
    float* target;

    // Action Selection
    float* action_out;

    // Replay Sampling
    int* random_numbers;

    int* h_current_buffer_size;

    // Add these lines inside the private member variables block of class Agent
    cudaGraph_t critic_graph = nullptr;
    cudaGraphExec_t critic_graph_exec = nullptr;
    bool critic_graph_captured = false;

    // Pathway B: Full Update Graph (Executed on even steps)
    cudaGraph_t full_graph = nullptr;
    cudaGraphExec_t full_graph_exec = nullptr;
    bool full_graph_captured = false;
    


public:
    Agent(
        float alpha, float beta, int input_dims, float tau, 
        float max_action, float min_action, int learn_ct_step, int time_step, 
        int layer1_size, int layer2_size,
        float gamma = 0.99f, int update_actor = 2, int batch_size = 128, 
        int max_size = 1000000, int warm_up = 1000, int n_actions = 2, float noise = 0.1f,
        float actor_lr_min = 1e-6f, float critic_lr_min = 1e-5f, int t_max = 1000000 // Added scheduler defaults
    );

void choose_action(
        int a_input_dims, 
        int batch_size, 
        float* observations,
        float* h_action_out, 
        bool validation);


// Change this line inside your Agent class public section:
    void remember(int num_envs, float* state, float* action, float* reward, float* next_state, float* done);

    void learn();

    void update_parameters(float tau);

    void save_models();

    void load_models();

    ~Agent();

    Agent(const Agent&) = delete;
    Agent& operator=(const Agent&) = delete;
};