#ifndef NETWORKS_CUH
#define NETWORKS_CUH

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <string>

class TwinCritic {
    private:
        // Hardware handles
        cublasHandle_t cublas_handle_q1;
        cublasHandle_t cublas_handle_q2;


        // Metadata dimensions
        int h_batch_size;
        int h_state_dims;
        int h_action_dims;
        int h_fc1_dims;
        int h_fc2_dims;
        std::string name;

        float h_lr_max;
        float h_lr_min;
        int h_t_max;

        float* d_ones;
        int* d_step_count;

        // Critic 1 (Q1) Parameters
        float* d_q1_w1; float* d_q1_b1;
        float* d_q1_w2; float* d_q1_b2;
        float* d_q1_w3; float* d_q1_b3;

        // Critic 2 (Q2) Parameters
        float* d_q2_w1; float* d_q2_b1;
        float* d_q2_w2; float* d_q2_b2;
        float* d_q2_w3; float* d_q2_b3;

        // Intermediate Workspace Buffers (Allocated for batch_size)
        float* d_q1_out1; float* d_q2_out1;
        float* d_q1_out2; float* d_q2_out2;

        // --- BACKWARD PASS GRADIENT WORKSPACES ---
    

    // Weight Parameter Gradients (Persistent for Optimizer updates)
        float* d_q1_w1_grad;
        float* d_q2_w1_grad;
        float* d_q1_w2_grad;
        float* d_q2_w2_grad;
        float* d_q1_w3_grad;
        float* d_q2_w3_grad;

        // Bias Parameter Gradients (Persistent for Optimizer updates)
        float* d_q1_b1_grad;
        float* d_q2_b1_grad;
        float* d_q1_b2_grad;
        float* d_q2_b2_grad;
        float* d_q1_b3_grad;
        float* d_q2_b3_grad;

        // Intermediate Activation Layer Gradients (Chain rule deltas passing backward)
        float* d_q1_grad_out2; // Dimensions: batch_size * h_fc2_dims
        float* d_q2_grad_out2; // Dimensions: batch_size * h_fc2_dims
        float* d_q1_grad_out1; // Dimensions: batch_size * h_fc1_dims
        float* d_q2_grad_out1; // Dimensions: batch_size * h_fc1_dims

        float* d_input_conc;
        // --- ADAM OPTIMIZER TRACKING FIELDS ---
        
        // Critic 1 (Q1) First Moments (m)
        float* d_q1_w1_m;
        float* d_q1_w2_m;
        float* d_q1_w3_m;
        float* d_q1_b1_m;
        float* d_q1_b2_m;
        float* d_q1_b3_m;

        // Critic 1 (Q1) Second Moments (v)
        float* d_q1_w1_v;
        float* d_q1_w2_v;
        float* d_q1_w3_v;
        float* d_q1_b1_v;
        float* d_q1_b2_v;
        float* d_q1_b3_v;

        // Critic 2 (Q2) First Moments (m)
        float* d_q2_w1_m;
        float* d_q2_w2_m;
        float* d_q2_w3_m;
        float* d_q2_b1_m;
        float* d_q2_b2_m;
        float* d_q2_b3_m;

        // Critic 2 (Q2) Second Moments (v)
        float* d_q2_w1_v;
        float* d_q2_w2_v;
        float* d_q2_w3_v;
        float* d_q2_b1_v;
        float* d_q2_b2_v;
        float* d_q2_b3_v;

                // Inside class TwinCritic private variables:
        
        cudaEvent_t concat_ready; // Add this line right here

    public:
        TwinCritic(int state_dims, int action_dims, int fc1_dims, int fc2_dims, int batch_size, std::string model_name,
        float lr_max,
        float lr_min,
        int t_max);
        ~TwinCritic();

        void weight_initialise(
            float* h_q1_w1,
            float* h_q1_w2,
            float* h_q1_w3,

            float* h_q2_w1,
            float* h_q2_w2,
            float* h_q2_w3

        );

        void forward(int batch_size, float* d_state_batch, float* d_action_batch, float* d_q1_batch_out, float* d_q2_batch_out, cudaStream_t stream,cudaStream_t stream2 );
        void soft_update(const TwinCritic* online, float tau, cudaStream_t stream1, cudaStream_t stream2);
        void backward(int batch_size, float* d_action_grad_out, float* d_q1_batch_out, float* d_q2_batch_out, cudaStream_t stream, cudaStream_t stream2);

        void update_weights(cudaStream_t stream,cudaStream_t stream2);
        void copy_weights_to_host(float*h_weights, cudaStream_t stream);
        void load_weights_from_host(const float* h_weights, cudaStream_t stream);

        // Prevent resource copying leaks
        TwinCritic(const TwinCritic&) = delete;
        TwinCritic& operator=(const TwinCritic&) = delete;
};

class Actor {
public:
    Actor(int state_dims, int action_dims, int fc1_dims, int fc2_dims, int batch_size, float max_act, std::string model_name,
    float lr_max,
    float lr_min,
    int t_max);
    ~Actor();

    void weight_initialise(
        float* h_w1, float* h_w2, float* h_w3,
        float* h_b1, float* h_b2, float* h_b3
    );

    void forward(
        int batch_size, 
        const float* d_state_batch, 
        float* d_action_batch_out, 
        cudaStream_t stream
    );

    void backward(
        int batch_size, 
        const float* d_state_batch, 
        const float* d_action_batch_out, 
        const float* d_action_grad, 
        cudaStream_t stream
    );
    void soft_update(const Actor* online, float tau, cudaStream_t stream);
    void update_weights(cudaStream_t stream);
    void copy_weights_to_host(float* h_weights, cudaStream_t stream);
    void load_weights_from_host(const float* h_weights, cudaStream_t stream);

private:
    int h_state_dims;
    int h_action_dims;
    int h_fc1_dims;
    int h_fc2_dims;
    int h_batch_size;
    float max_action;
    std::string name;

    float h_lr_max;
    float h_lr_min;
    int h_t_max;
    
    cublasHandle_t cublas_handle;
    float* d_ones;
    int* d_step_count;

    // Parameters
    float* d_w1; float* d_w2; float* d_w3;
    float* d_b1; float* d_b2; float* d_b3;

    // Forward Passthrough Workspaces
    float* d_out1;
    float* d_out2;

    // Backward Error Trackers
    float* d_w1_grad;   float* d_w2_grad;   float* d_w3_grad;
    float* d_b1_grad;   float* d_b2_grad;   float* d_b3_grad;
    float* d_grad_out1; float* d_grad_out2; float* d_grad_out3;

    // Adam Momentum Vectors (m)
    float* d_w1_m; float* d_w2_m; float* d_w3_m;
    float* d_b1_m; float* d_b2_m; float* d_b3_m;

    // Adam Variance Vectors (v)
    float* d_w1_v; float* d_w2_v; float* d_w3_v;
    float* d_b1_v; float* d_b2_v; float* d_b3_v;
};

#endif