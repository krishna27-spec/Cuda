#ifndef ENGINE_CUH
#define ENGINE_CUH

#include <iostream>
#include <string>
#include <vector>
#include <fcntl.h>        // For O_CREAT, O_RDWR constants
#include <sys/mman.h>     // For shm_open, mmap, PROT_READ, PROT_WRITE
#include <semaphore.h>    // For sem_t, sem_open, sem_wait, sem_post
#include <unistd.h>       // For fork, close
#include <sys/wait.h>     // For waitpid

class EnvironmentManager {
public:
    // Constructor and Destructor
    EnvironmentManager(int num_envs, int input_dims, int action_dims);
    ~EnvironmentManager();

    // Core execution function to trigger parallel environment steps
    void step();

    // High-performance direct pointer getters for main.cu to read/write data
    float* get_states_ptr()   { return shared_states; }
    float* get_actions_ptr()  { return shared_actions; }
    float* get_rewards_ptr()  { return shared_rewards; }
    float* get_dones_ptr()    { return shared_dones; }

private:
    // Core structural dimensions
    int e_num_envs;
    int e_input_dims;
    int e_action_dims;

    // Shared memory tracking variables
    int shm_fd;
    size_t shm_size;
    void* shm_base_ptr;

    // Sub-pointers dividing our shared memory canvas into clean sections
    float* shared_states;
    float* shared_actions;
    float* shared_rewards;
    float* shared_dones;

    // Arrays of semaphores (traffic lights) for each independent environment
    sem_t** sem_c2p;  // C++ to Python semaphores (size: e_num_envs)
    sem_t** sem_p2c;  // Python to C++ semaphores (size: e_num_envs)

    // Array to track Python Child Process IDs so we can clean them up at the end
    pid_t* child_pids;

    // Internal helper methods to organize startup logic
    void init_shared_memory();
    void init_semaphores();
    void spawn_workers();
};

#endif // ENGINE_CUH