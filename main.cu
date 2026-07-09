#include <iostream>
#include <csignal>
#include <algorithm>
#include <string>
#include <cstring> // For high-speed std::memcpy snapshotting
#include <fstream> // 🎯 Added for CSV performance matrix exporting
#include <chrono>  // 🎯 Added for high-precision benchmarking clocks
#include <cuda_runtime.h>

// Include your custom synchronized infrastructure headers
#include "engine.cuh"
#include "agent.cuh" 
#include "td3_cuda.cuh"

// ============================================================================
// GLOBAL TRAINING CONFIGURATIONS & HYPERPARAMETERS
// ============================================================================
const int NUM_ENVS         = 1;         // Strictly matched to your batched buffer tracking widths
const int INPUT_DIMS        = 64;       // Dimension size matching your specific Robosuite features
const int ACTION_DIMS       = 8;        // Dimension size matching your specific Robosuite joint space
const int MAX_STEPS         = 1000000;  // Total execution steps threshold

// ============================================================================
// LINUX SIGNAL HANDLING (Intercepts breaks to trigger safe destructor lines)
// ============================================================================
// Volatile tracking flag modified asynchronously by the kernel interceptor
volatile sig_atomic_t run_training = 1;

// Triggered natively by the operating system the moment you hit Ctrl+C
void ctrl_c_signal_handler(int signum) {
    std::cout << "\n[⚠️ INTERRUPT] Intercepted Ctrl+C signal. Exiting execution loop cleanly...\n";
    run_training = 0; 
}

// ============================================================================
// MAIN APPLICATION ORCHESTRATOR
// ============================================================================
int main() {
    // 1. Hook the signal capture line to protect your WSL virtual machine state on termination
    std::signal(SIGINT, ctrl_c_signal_handler);
    std::cout << "[⚙️ Master] Linux Signal Interceptor registered successfully.\n";

    try {
        // 2. Initialize the Multiprocess Environment Manager
        // Carves out named shared RAM sheets and forks your independent Python workers
        std::cout << "[⚙️ Master] Launching Environment Manager...\n";
        EnvironmentManager env_manager(NUM_ENVS, INPUT_DIMS, ACTION_DIMS);
        std::cout << "[⚙️ Master] All background Python simulators are active and synchronized.\n";

        // 3. Instantiate the Native High-Performance CUDA Agent
        // Parametric allocations perfectly matching your td3_cuda.cu initialization signatures
        std::cout << "[⚙️ Master] Instantiating CUDA Agent on GPU hardware targets...\n";
        Agent agent(
            1e-4f,       // alpha (Actor Maximum Adam Learning Rate)
            1e-3f,       // beta (Critic Maximum Adam Learning Rate)
            INPUT_DIMS,  // input_dims profile length
            0.005f,      // tau (Target Network Exponential Polyak Moving Average Rate)
            1.0f,        // max_action threshold limit
            -1.0f,       // min_action threshold limit
            0,           // learn_ct_step parameter tracker initialization
            0,           // time_step tracking register initialization
            256,         // layer1_size neuron topology width
            128,         // layer2_size neuron topology width
            0.99f,       // gamma (Bellman discounting scale factor)
            2,           // update_actor delay iteration factor
            128,         // batch_size mini-batch width
            1000000,     // max_size replay memory layout bounds
            5000,        // warm_up phase uniform discovery boundary steps (Warmup Cap)
            ACTION_DIMS, // n_actions dimensions
            0.1f,        // noise exploration standard deviation multiplier
            1e-6f,       // actor_lr_min bounds for scheduling tracking
            1e-5f,       // critic_lr_min bounds for scheduling tracking
            1000000      // t_max maximum steps capacity for Cosine Schedulers
        );
        std::cout << "[⚙️ Master] CUDA Agent weight allocations and Glorot initializations complete.\n";

        // 4. Extract Direct Memory Addresses to the Canvas Whiteboard
        float* states_canvas  = env_manager.get_states_ptr();
        float* actions_canvas = env_manager.get_actions_ptr();
        float* rewards_canvas = env_manager.get_rewards_ptr();
        float* dones_canvas   = env_manager.get_dones_ptr();

        // 5. Allocate Host CPU Memory Snapshot Scratchpad Space
        // Crucial feature protecting your current observations (S_t) from being lost during steps
        float* host_states_old = new float[NUM_ENVS * INPUT_DIMS];

        // ====================================================================
        // 📊 BENCHMARK CONFIGURATION & DATA STORAGE INITIALIZATION
        // ====================================================================
        std::ofstream csv_file("training_metrics.csv");
        if (csv_file.is_open()) {
            csv_file << "Step,AvgReward,SPS,Phase\n"; // Write standard header format
        }

        int current_step = 0;
        int last_logged_step = -1;
        auto checkpoint_start_time = std::chrono::high_resolution_clock::now();

        std::cout << "[🚀 START] Entering master vectorized training loop...\n";

        // ====================================================================
        // THE CENTRAL MACHINE LEARNING LOOP
        // ====================================================================
        while (run_training && current_step < MAX_STEPS) {

            // STEP A - POLICY INFERENCE / ACTION SELECTION
            agent.choose_action(INPUT_DIMS, NUM_ENVS, states_canvas, actions_canvas, false);

            // STEP B - ALGORITHMIC PROTECTION GATEWAY: SNAPSHOT CURRENT STATE (S_t)
            std::memcpy(host_states_old, states_canvas, NUM_ENVS * INPUT_DIMS * sizeof(float));

            // STEP C - SIMULATION STEP HANDSHAKE
            env_manager.step();

            // STEP D - VECTORIZED REPLAY MEMORY INGESTION
            agent.remember(NUM_ENVS, host_states_old, actions_canvas, rewards_canvas, states_canvas, dones_canvas);
            // STEP E - ASYNCHRONOUS BACKPROPAGATION OPTIMIZATION
            agent.learn();

            // STEP F - PROGRESS TICK 
            current_step += NUM_ENVS;
            
            // 📈 HIGH-PRECISION EFFICIENCY TRACKING BLOCK
            // Evaluates execution performance over standard 1,200 loop intervals
            if (current_step % 1200 == 0 && current_step != last_logged_step) {
                auto current_time = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double> elapsed = current_time - checkpoint_start_time;
                double elapsed_seconds = elapsed.count();
                
                // Throughput Calculation: Steps Per Second (SPS)
                double sps = (elapsed_seconds > 0.0) ? (1200.0 / elapsed_seconds) : 0.0;
                
                // Identify phase based on the agent's 5000 warmup step initialization
                std::string phase = (current_step <= 5000) ? "Warmup" : "Training";

                // Read rewards values straight from host shared memory
                float loop_reward_sum = 0.0f;
                for (int i = 0; i < NUM_ENVS; ++i) {
                    loop_reward_sum += rewards_canvas[i];
                }
                float avg_loop_reward = loop_reward_sum / NUM_ENVS;

                // 1. Output metrics to active stdout terminal
                std::cout << "[📈 Progress Log] Step: " << current_step 
                          << " | Phase: " << phase
                          << " | Avg Reward: " << avg_loop_reward 
                          << " | Efficiency: " << sps << " Steps/Sec (SPS)" << std::endl;

                // 2. Export logs straight to CSV spreadsheet tracking table
                if (csv_file.is_open()) {
                    csv_file << current_step << "," << avg_loop_reward << "," << sps << "," << phase << "\n";
                    csv_file.flush(); // Hard flush updates metrics directly on the storage disk
                }

                // Reset checkpoint tracking loops
                checkpoint_start_time = current_time;
                last_logged_step = current_step;
            }
        }

        // ====================================================================
        // THE TEARDOWN & SAVE SEQUENCE
        // ====================================================================
        if (csv_file.is_open()) {
            csv_file.close(); // Safeguard and seal the data stream cleanly
        }

        std::cout << "\n[💾 SERIALIZATION] Halting training loop. Exporting trained parameter sets...\n";
        agent.save_models();
        std::cout << "[💾 SERIALIZATION] Checkpoint export successful. Weights written to binaries.\n";

        // Release temporary tracking allocations cleanly from CPU heap memory
        delete[] host_states_old;

    } 
    catch (const std::exception& e) {
        std::cerr << "[💥 CRITICAL EXCEPTION] Abrupt execution fault: " << e.what() << "\n";
    }

    std::cout << "[💤 SHUTDOWN] Terminating infrastructure and releasing allocations. App close clear.\n";
    return 0;
}