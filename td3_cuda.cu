#include <cuda_runtime.h>
#include <time.h>
#include <iostream>
#include "utils.cuh"
#include "buffer.cuh"
#include "agent.cuh"
#include "td3_cuda.cuh"
#include <cublas_v2.h>
#include <stdio.h>
#include <random>
#include <algorithm>
#include<vector>
#include <fstream>
#include <filesystem>


__global__ void compute_targets_kernel(int batch_size, float gamma, float* reward, float* critic1_q1, float* crtitic2_q2, float* done, float* target) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float min_q = (critic1_q1[idx] < crtitic2_q2[idx]) ? critic1_q1[idx] : crtitic2_q2[idx];
        float done1 = done[idx];
        target[idx] = reward[idx] + gamma * (1.0f - done1) * min_q;
    }
}

__global__ void loss_compute(const float* target, float* critic1, float* critic2, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float tgt = target[idx];
        float scale = 1.0f / static_cast<float>(batch_size);
        critic1[idx] = (critic1[idx] - tgt) * scale;
        critic2[idx] = (critic2[idx] - tgt) * scale;
    }
}

__global__ void target_policy_smoothing_kernel(
    float* d_target_actions,
    curandState* states,
    int batch_size,
    int n_actions,
    float noise_std,
    float noise_clip,
    float min_action,
    float max_action)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        curandState local_state = states[idx];
        for (int a = 0; a < n_actions; ++a) {
            float noise = curand_normal(&local_state) * noise_std;
            noise = fmaxf(-noise_clip, fminf(noise, noise_clip));
            int action_idx = idx * n_actions + a;
            float action = d_target_actions[action_idx] + noise;
            d_target_actions[action_idx] = fmaxf(min_action, fminf(action, max_action));
        }
        states[idx] = local_state;
    }
}

__global__ void actor_loss_grad_init_kernel(float* critic1_grad, float* critic2_grad, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        critic1_grad[idx] = -1.0f / static_cast<float>(batch_size);
        critic2_grad[idx] = 0.0f;
    }
}

Agent::Agent(
    float alpha, float beta, int input_dims, float tau, 
    float max_action, float min_action, int learn_ct_step, int time_step, 
    int layer1_size, int layer2_size,
    float gamma, int update_actor, int batch_size, 
    int max_size, int warm_up, int n_actions, float noise,
    float actor_lr_min, float critic_lr_min, int t_max)
    : a_gamma(gamma), a_tau(tau), a_noise(noise), learn_ct_step(learn_ct_step),
      a_batch_size(batch_size), time_step(time_step), a_warm_up(warm_up), 
      a_max_action(max_action), a_min_action(min_action), a_n_actions(n_actions), 
      update_actor_iter(update_actor),a_input_dims(input_dims), a_layer1_size(layer1_size), 
      a_layer2_size(layer2_size), a_actor_lr_max(alpha),   a_actor_lr_min(actor_lr_min),
      a_critic_lr_max(beta),   a_critic_lr_min(critic_lr_min), a_t_max(t_max)
{
    CUDA_CHECK(cudaStreamCreate(&stream_main));
    CUDA_CHECK(cudaStreamCreate(&stream_side));
    CUDA_CHECK(cudaEventCreateWithFlags(&critic_sync, cudaEventDisableTiming));

    memory        = new ReplayBuffer(max_size, input_dims, a_n_actions);
    random        = new GPURandomGenerator(a_batch_size, (unsigned long long)time(NULL));
    
    actor         = new Actor(input_dims, a_n_actions, layer1_size, layer2_size, a_batch_size, a_max_action, "actor", a_actor_lr_max, a_actor_lr_min, a_t_max);
    target_actor  = new Actor(input_dims, a_n_actions, layer1_size, layer2_size, a_batch_size, a_max_action, "target_actor", a_actor_lr_max, a_actor_lr_min, a_t_max);
    
    critic        = new TwinCritic(input_dims, a_n_actions, layer1_size, layer2_size, a_batch_size, "critic", a_critic_lr_max, a_critic_lr_min, a_t_max);
    target_critic = new TwinCritic(input_dims, a_n_actions, layer1_size, layer2_size, a_batch_size, "target_critic", a_critic_lr_max, a_critic_lr_min, a_t_max);

    // =================================================================
    // --- HOST-SIDE XAVIER/GLOROT WEIGHT INITIALIZATION ROUTINE ---
    // =================================================================
    std::mt19937 rng(1337); // Seeded host generator

    // 1. Initialize Actor Parameters
    int act_w1_sz = input_dims * layer1_size;
    int act_w2_sz = layer1_size * layer2_size;
    int act_w3_sz = layer2_size * a_n_actions;

    std::vector<float> h_act_w1(act_w1_sz), h_act_w2(act_w2_sz), h_act_w3(act_w3_sz);
    std::vector<float> h_act_b1(layer1_size, 0.0f), h_act_b2(layer2_size, 0.0f), h_act_b3(a_n_actions, 0.0f);

    float limit_a1 = sqrtf(6.0f / (input_dims + layer1_size));
    float limit_a2 = sqrtf(6.0f / (layer1_size + layer2_size));
    float limit_a3 = sqrtf(6.0f / (layer2_size + a_n_actions));

    std::uniform_real_distribution<float> dist_a1(-limit_a1, limit_a1);
    std::uniform_real_distribution<float> dist_a2(-limit_a2, limit_a2);
    std::uniform_real_distribution<float> dist_a3(-limit_a3, limit_a3);

    for (int i = 0; i < act_w1_sz; ++i) h_act_w1[i] = dist_a1(rng);
    for (int i = 0; i < act_w2_sz; ++i) h_act_w2[i] = dist_a2(rng);
    for (int i = 0; i < act_w3_sz; ++i) h_act_w3[i] = dist_a3(rng);

    actor->weight_initialise(h_act_w1.data(), h_act_w2.data(), h_act_w3.data(), h_act_b1.data(), h_act_b2.data(), h_act_b3.data());

    // 2. Initialize Twin Critic Parameters (Q1 and Q2)
    int crit_input_dims = input_dims + a_n_actions;
    int crit_w1_sz = crit_input_dims * layer1_size;
    int crit_w2_sz = layer1_size * layer2_size;
    int crit_w3_sz = layer2_size * 1;

    std::vector<float> h_q1_w1(crit_w1_sz), h_q1_w2(crit_w2_sz), h_q1_w3(crit_w3_sz);
    std::vector<float> h_q2_w1(crit_w1_sz), h_q2_w2(crit_w2_sz), h_q2_w3(crit_w3_sz);

    float limit_c1 = sqrtf(6.0f / (crit_input_dims + layer1_size));
    float limit_c2 = sqrtf(6.0f / (layer1_size + layer2_size));
    float limit_c3 = sqrtf(6.0f / (layer2_size + 1));

    std::uniform_real_distribution<float> dist_c1(-limit_c1, limit_c1);
    std::uniform_real_distribution<float> dist_c2(-limit_c2, limit_c2);
    std::uniform_real_distribution<float> dist_c3(-limit_c3, limit_c3);

    for (int i = 0; i < crit_w1_sz; ++i) { h_q1_w1[i] = dist_c1(rng); h_q2_w1[i] = dist_c1(rng); }
    for (int i = 0; i < crit_w2_sz; ++i) { h_q1_w2[i] = dist_c2(rng); h_q2_w2[i] = dist_c2(rng); }
    for (int i = 0; i < crit_w3_sz; ++i) { h_q1_w3[i] = dist_c3(rng); h_q2_w3[i] = dist_c3(rng); }

    critic->weight_initialise(h_q1_w1.data(), h_q1_w2.data(), h_q1_w3.data(), h_q2_w1.data(), h_q2_w2.data(), h_q2_w3.data());
    // =================================================================

    // 3. Allocate Persistent Training Batch Workspaces (CUDA Graph Static)
    CUDA_CHECK(cudaMalloc(&cur_state,      a_batch_size * input_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&next_cur_state, a_batch_size * input_dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&cur_reward,     a_batch_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&cur_done,       a_batch_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&cur_actions,    a_batch_size * a_n_actions * sizeof(float)));

    // 4. Allocate Intermediate Mathematical Operational Pools
    CUDA_CHECK(cudaMalloc(&target_actions, a_batch_size * a_n_actions * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&critic1_q,      a_batch_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&critic2_q,      a_batch_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&target,         a_batch_size * sizeof(float)));

    // 5. Allocate Single-Inference Output and Index Arrays
    CUDA_CHECK(cudaMalloc(&action_out,     a_batch_size * a_n_actions * sizeof(float))); 
    CUDA_CHECK(cudaMalloc(&random_numbers, a_batch_size * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_current_buffer_size, sizeof(int)));
    critic_graph = nullptr;
    critic_graph_exec = nullptr;
    critic_graph_captured = false;

    full_graph = nullptr;
    full_graph_exec = nullptr;
    full_graph_captured = false;
    

    // Hard copy propagates clean initialized weights straight to targets
    update_parameters(1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
}

Agent::~Agent() {
    // 1. Synchronize before tearing down graphs
    cudaDeviceSynchronize();

    // 2. 🎯 SAFE CLEANUP: Bypass CUDA_CHECK to prevent throwing inside a noexcept destructor
    if (critic_graph_exec != nullptr) {
        cudaError_t err = cudaGraphExecDestroy(critic_graph_exec);
        if (err != cudaSuccess) {
            std::cerr << "[❌ CUDA Destructor Error] critic_graph_exec failed: " << cudaGetErrorString(err) << "\n";
        }
    }
    if (critic_graph != nullptr) {
        cudaError_t err = cudaGraphDestroy(critic_graph);
        if (err != cudaSuccess) {
            std::cerr << "[❌ CUDA Destructor Error] critic_graph failed: " << cudaGetErrorString(err) << "\n";
        }
    }
    if (full_graph_exec != nullptr) {
        cudaError_t err = cudaGraphExecDestroy(full_graph_exec);
        if (err != cudaSuccess) {
            std::cerr << "[❌ CUDA Destructor Error] full_graph_exec failed: " << cudaGetErrorString(err) << "\n";
        }
    }
    if (full_graph != nullptr) {
        cudaError_t err = cudaGraphDestroy(full_graph);
        if (err != cudaSuccess) {
            std::cerr << "[❌ CUDA Destructor Error] full_graph failed: " << cudaGetErrorString(err) << "\n";
        }
    }

    // 3. Keep your remaining destructor logic exactly as it was
    cudaEventDestroy(critic_sync);
    cudaFreeHost(h_current_buffer_size);

    cudaFree(cur_state);
    cudaFree(next_cur_state);
    cudaFree(cur_reward);
    cudaFree(cur_done);
    cudaFree(cur_actions);

    cudaFree(target_actions);
    cudaFree(critic1_q);
    cudaFree(critic2_q);
    cudaFree(target);

    cudaFree(action_out);
    cudaFree(random_numbers);

    delete memory;        
    delete random;        
    delete actor;         
    delete target_actor;  
    delete critic;       
    delete target_critic; 

    cudaStreamDestroy(stream_main);
    cudaStreamDestroy(stream_side);
}

void Agent::choose_action(int a_input_dims, int batch_size, float* observations, float* h_action_out, bool validation) {
    std::random_device rd;
    static std::mt19937 gen(rd());
    static std::normal_distribution<float> noise_dist(0.0f, a_noise);

    if (time_step < a_warm_up && !validation) {
        std::uniform_real_distribution<float> dist(a_min_action, a_max_action);
        for (int i = 0; i < batch_size * a_n_actions; i++) {
            h_action_out[i] = dist(gen);
        }
    }
    else {
        CUDA_CHECK(cudaMemcpyAsync(cur_state, observations, batch_size * a_input_dims * sizeof(float), cudaMemcpyHostToDevice, stream_main));
        actor->forward(batch_size, cur_state, action_out, stream_main);
        CUDA_CHECK(cudaMemcpyAsync(h_action_out, action_out, batch_size * a_n_actions * sizeof(float), cudaMemcpyDeviceToHost, stream_main));
        CUDA_CHECK(cudaStreamSynchronize(stream_main));
   
        if (!validation) {
            for (int i = 0; i < batch_size * a_n_actions; i++) {
                float eps = noise_dist(gen);
                h_action_out[i] = std::clamp(h_action_out[i] + eps, a_min_action, a_max_action);
            }
        }
    }
    time_step.fetch_add(batch_size);
}

void Agent::remember(int num_envs, float* state, float* action, float* reward, float* next_state, float* done) {
    memory->store_transitions_batched(num_envs, state, action, reward, next_state, done, stream_main);
}

void Agent::update_parameters(float tau) {
    target_actor->soft_update(actor, tau, stream_main);
    target_critic->soft_update(critic, tau, stream_main, stream_side);
}

void Agent::learn() {
    // 1. Guard rail check to guarantee replay buffer baseline density
    if (memory->get_current_size_host() < 10 * a_batch_size) {
        return;
    }
    
    // 2. Refresh the host pinned buffer size metric
    *h_current_buffer_size = memory->get_current_size_host();    
    
    // 3. Evaluate the TD3 delayed policy update branching path ahead of execution
    bool update_actor_now = ((learn_ct_step + 1) % update_actor_iter == 0);

    if (!update_actor_now) {
        // =================================================================
        // PATHWAY A: CRITIC-ONLY GRAPH ENVELOPE (Odd Training Steps)
        // =================================================================
        if (!critic_graph_captured) {
            // Start stream capture using global mode to intercept cross-stream synchronization anchors
            CUDA_CHECK(cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeGlobal));

            // --- BEGIN BLUEPRINT RECORDING ---
            CUDA_CHECK(cudaMemcpyAsync(memory->get_device_size_ptr(), h_current_buffer_size, sizeof(int), cudaMemcpyHostToDevice, stream_main));
            random->generate_indices(random_numbers, memory->get_device_size_ptr(), stream_main);    
            memory->sample_buffer(a_batch_size, random_numbers, cur_state, cur_actions, cur_reward, next_cur_state, cur_done, stream_main);

            target_actor->forward(a_batch_size, next_cur_state, target_actions, stream_main);

            int smooth_threads = 256;
            int smooth_blocks = (a_batch_size + smooth_threads - 1) / smooth_threads;
            target_policy_smoothing_kernel<<<smooth_blocks, smooth_threads, 0, stream_main>>>(
                target_actions, random->get_states_ptr(), a_batch_size, a_n_actions,
                0.2f, 0.5f, a_min_action, a_max_action
            );

            target_critic->forward(a_batch_size, next_cur_state, target_actions, critic1_q, critic2_q, stream_main, stream_side);
            
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            
            int threads_per_block = 256;
            int blocks_per_grid = (a_batch_size + threads_per_block - 1) / threads_per_block;
            compute_targets_kernel<<<blocks_per_grid, threads_per_block, 0, stream_main>>>(
                a_batch_size, a_gamma, cur_reward, critic1_q, critic2_q, cur_done, target
            );
            
            critic->forward(a_batch_size, cur_state, cur_actions, critic1_q, critic2_q, stream_main, stream_side);
            
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            
            loss_compute<<<blocks_per_grid, threads_per_block, 0, stream_main>>>(
                target, critic1_q, critic2_q, a_batch_size
            );
            
            critic->backward(a_batch_size, nullptr, critic1_q, critic2_q, stream_main, stream_side);
            critic->update_weights(stream_main, stream_side);

            // ⚠️ CRITICAL PRO-LEVEL SYNC ANCHOR:
            // Force stream_main to fully wait for stream_side before closing capture.
            // This guarantees that the trailing Adam updates on the side stream are safely bound into the graph.
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            // --- END BLUEPRINT RECORDING ---

            // Compile the graph layout into a reusable GPU execution instance
            CUDA_CHECK(cudaStreamEndCapture(stream_main, &critic_graph));
            CUDA_CHECK(cudaGraphInstantiate(&critic_graph_exec, critic_graph, nullptr, nullptr, 0));
            critic_graph_captured = true;
            std::cout << "[⚡ CUDA Graph] Critic-Only execution blueprint successfully cached in VRAM.\n";
        }

        // Execution: Run the entire compiled sequence instantly via a single hardware command
        CUDA_CHECK(cudaGraphLaunch(critic_graph_exec, stream_main));
    }
    else {
        // =================================================================
        // PATHWAY B: FULL UPDATE GRAPH ENVELOPE (Even Training Steps)
        // =================================================================
        if (!full_graph_captured) {
            CUDA_CHECK(cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeGlobal));

            // --- BEGIN BLUEPRINT RECORDING ---
            CUDA_CHECK(cudaMemcpyAsync(memory->get_device_size_ptr(), h_current_buffer_size, sizeof(int), cudaMemcpyHostToDevice, stream_main));
            random->generate_indices(random_numbers, memory->get_device_size_ptr(), stream_main);    
            memory->sample_buffer(a_batch_size, random_numbers, cur_state, cur_actions, cur_reward, next_cur_state, cur_done, stream_main);

            target_actor->forward(a_batch_size, next_cur_state, target_actions, stream_main);

            int smooth_threads = 256;
            int smooth_blocks = (a_batch_size + smooth_threads - 1) / smooth_threads;
            target_policy_smoothing_kernel<<<smooth_blocks, smooth_threads, 0, stream_main>>>(
                target_actions, random->get_states_ptr(), a_batch_size, a_n_actions,
                0.2f, 0.5f, a_min_action, a_max_action
            );

            target_critic->forward(a_batch_size, next_cur_state, target_actions, critic1_q, critic2_q, stream_main, stream_side);
            
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            
            int threads_per_block = 256;
            int blocks_per_grid = (a_batch_size + threads_per_block - 1) / threads_per_block;
            compute_targets_kernel<<<blocks_per_grid, threads_per_block, 0, stream_main>>>(
                a_batch_size, a_gamma, cur_reward, critic1_q, critic2_q, cur_done, target
            );
            
            critic->forward(a_batch_size, cur_state, cur_actions, critic1_q, critic2_q, stream_main, stream_side);
            
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            
            loss_compute<<<blocks_per_grid, threads_per_block, 0, stream_main>>>(
                target, critic1_q, critic2_q, a_batch_size
            );
            
            critic->backward(a_batch_size, nullptr, critic1_q, critic2_q, stream_main, stream_side);
            critic->update_weights(stream_main, stream_side);

            // Delayed Actor policy update sequence
            actor->forward(a_batch_size, cur_state, target_actions, stream_main);
            critic->forward(a_batch_size, cur_state, target_actions, critic1_q, critic2_q, stream_main, stream_side);

            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));

            actor_loss_grad_init_kernel<<<blocks_per_grid, threads_per_block, 0, stream_main>>>(critic1_q, critic2_q, a_batch_size);

            critic->backward(a_batch_size, action_out, critic1_q, critic2_q, stream_main, stream_side);
            actor->backward(a_batch_size, cur_state, target_actions, action_out, stream_main);
            actor->update_weights(stream_main);

            update_parameters(a_tau);

            // Tail sync anchor to merge side streams safely
            CUDA_CHECK(cudaEventRecord(critic_sync, stream_side));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main, critic_sync, 0));
            // --- END BLUEPRINT RECORDING ---

            CUDA_CHECK(cudaStreamEndCapture(stream_main, &full_graph));
            CUDA_CHECK(cudaGraphInstantiate(&full_graph_exec, full_graph, nullptr, nullptr, 0));            full_graph_captured = true;
            std::cout << "[⚡ CUDA Graph] Full Update execution blueprint successfully cached in VRAM.\n";
        }

        CUDA_CHECK(cudaGraphLaunch(full_graph_exec, stream_main));
    }

    // Advance the training iteration tracker out of the graph envelope
    learn_ct_step++;
}

void Agent::save_models() {
    int actor_matrix_size = a_input_dims*a_layer1_size + 
                            a_layer1_size + a_layer1_size*a_layer2_size + 
                            a_layer2_size + a_layer2_size*a_n_actions + a_n_actions;

    int critic_matrix_size = 2*((a_input_dims+a_n_actions)*a_layer1_size + 
                            a_layer1_size + a_layer1_size*a_layer2_size + 
                            a_layer2_size + a_layer2_size*1 + 1);

    float* critic_parameters;

    CUDA_CHECK(cudaMallocHost(&critic_parameters,critic_matrix_size*sizeof(float) ));
    actor->copy_weights_to_host(critic_parameters, stream_main);
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
    // code to copy this to the disk
    std::ofstream actor_file("actor.bin", std::ios::binary);
    if (!actor_file.is_open()) {
        throw std::runtime_error("Failed to open actor.bin");
    }
        actor_file.write(
        reinterpret_cast<const char*>(critic_parameters),
        actor_matrix_size * sizeof(float)
    );

    // Optional safety check
    if (!actor_file) {
        throw std::runtime_error("Failed while writing actor.bin");
    }

    // 3. Flush and close
    actor_file.close();

    critic->copy_weights_to_host(critic_parameters,stream_main);
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
     // code to copy this to the disk
        std::ofstream critic_file("critics.bin", std::ios::binary);
    if (!critic_file.is_open()) {
        throw std::runtime_error("Failed to open critics.bin");
    }
        critic_file.write(
        reinterpret_cast<const char*>(critic_parameters),
        critic_matrix_size * sizeof(float)
    );

    // Optional safety check
    if (!critic_file) {
        throw std::runtime_error("Failed while writing critics.bin");
    }

    // 3. Flush and close
    critic_file.close();
    cudaFreeHost(critic_parameters);
}

void Agent::load_models() {
    int actor_matrix_size = a_input_dims*a_layer1_size + 
                            a_layer1_size + a_layer1_size*a_layer2_size + 
                            a_layer2_size + a_layer2_size*a_n_actions + a_n_actions;

    int critic_matrix_size = 2*((a_input_dims+a_n_actions)*a_layer1_size + 
                            a_layer1_size + a_layer1_size*a_layer2_size + 
                            a_layer2_size + a_layer2_size*1 + 1);

    float* critic_parameters;

    CUDA_CHECK(cudaMallocHost(&critic_parameters,critic_matrix_size*sizeof(float) ));
    if (std::filesystem::exists("actor.bin"))
    {
        std::ifstream actor_file("actor.bin", std::ios::binary);

        if (actor_file.is_open()){

        actor_file.read(reinterpret_cast<char*>(critic_parameters), actor_matrix_size * sizeof(float));   
        actor->load_weights_from_host(critic_parameters,stream_main);
        target_actor->load_weights_from_host(critic_parameters,stream_side);
        }
    }
    else
    {
        std::cout << "actor.bin not found\n";
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
    CUDA_CHECK(cudaStreamSynchronize(stream_side));
    if (std::filesystem::exists("critics.bin"))
    {
        std::ifstream critic_file("critics.bin", std::ios::binary);

        if (critic_file.is_open()){

        critic_file.read(reinterpret_cast<char*>(critic_parameters), critic_matrix_size * sizeof(float));        
        critic->load_weights_from_host(critic_parameters,stream_main);
        target_critic->load_weights_from_host(critic_parameters,stream_side);
        }
    }
    else
    {
        std::cout << "critics.bin not found\n";
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_main));
    CUDA_CHECK(cudaStreamSynchronize(stream_side));
    cudaFreeHost(critic_parameters);

}