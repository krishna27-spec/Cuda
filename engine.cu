#include "engine.cuh"
#include <cstring> // For strerror
#include <cerrno>  // For errno
#include <signal.h> // For SIGTERM signal constant

// --- CONSTRUCTOR ---
// --- CONSTRUCTOR ---
EnvironmentManager::EnvironmentManager(int num_envs, int input_dims, int action_dims)
    : e_num_envs(num_envs), e_input_dims(input_dims), e_action_dims(action_dims),
      shm_fd(-1), shm_size(0), shm_base_ptr(nullptr),
      shared_states(nullptr), shared_actions(nullptr), 
      shared_rewards(nullptr), shared_dones(nullptr),
      sem_c2p(nullptr), sem_p2c(nullptr), child_pids(nullptr) 
{
    // Allocate tracking arrays on the host CPU heap
    sem_c2p = new sem_t*[e_num_envs];
    sem_p2c = new sem_t*[e_num_envs];
    child_pids = new pid_t[e_num_envs];

    // Trigger our private helper initialization pipelines sequentially
    init_shared_memory();
    init_semaphores();  
    spawn_workers();   
}

// --- PRIVATE HELPER: INITIALIZE SHARED MEMORY ---
void EnvironmentManager::init_shared_memory() {
    // 1. Calculate the size requirements for each data region (in floats)
    size_t states_count  = e_num_envs * e_input_dims;
    size_t actions_count = e_num_envs * e_action_dims;
    size_t rewards_count = e_num_envs;
    size_t dones_count   = e_num_envs;

    // 2. Calculate the total footprint in bytes
    shm_size = (states_count + actions_count + rewards_count + dones_count) * sizeof(float);

    // 3. Create/Open the shared memory object handle in the Linux kernel
    shm_fd = shm_open("/td3_shared_memory", O_CREAT | O_RDWR, 0666);
    if (shm_fd == -1) {
        throw std::runtime_error("Failed shm_open: " + std::string(strerror(errno)));
    }

    // 4. Force the operating system to resize the shared block from 0 bytes to our exact target size
    if (ftruncate(shm_fd, shm_size) == -1) {
        close(shm_fd);
        shm_unlink("/td3_shared_memory");
        throw std::runtime_error("Failed ftruncate: " + std::string(strerror(errno)));
    }

    // 5. Map the shared memory handle directly into our program's active virtual pointer space
    shm_base_ptr = mmap(
        nullptr,                   // Let the OS pick the exact memory address alignment
        shm_size,                  // Total bytes to map
        PROT_READ | PROT_WRITE,    // Allow both read and write permissions
        MAP_SHARED,                // Make modifications instantly visible to other processes
        shm_fd,                    // Our open shared memory handle
        0                          // Start mapping from byte offset 0
    );

    if (shm_base_ptr == MAP_FAILED) {
        close(shm_fd);
        shm_unlink("/td3_shared_memory");
        throw std::runtime_error("Failed mmap: " + std::string(strerror(errno)));
    }


    // 6. Slice the unified flat memory block into dedicated, un-strided row pointers
    float* float_base = reinterpret_cast<float*>(shm_base_ptr);

    shared_states  = float_base;                                 // Starts at index 0
    shared_actions = shared_states  + states_count;              // Shifts past states
    shared_rewards = shared_actions + actions_count;             // Shifts past actions
    shared_dones   = shared_rewards + rewards_count;             // Shifts past rewards
}

// --- PRIVATE HELPER: INITIALIZE SEMAPHORES ---
void EnvironmentManager::init_semaphores() {
    for (int i = 0; i < e_num_envs; ++i) {
        // Create unique, trackable names for each traffic light in the OS kernel
        // Example: "/sem_td3_c2p_0", "/sem_td3_c2p_1", etc.
        std::string c2p_name = "/sem_td3_c2p_" + std::to_string(i);
        std::string p2c_name = "/sem_td3_p2c_" + std::to_string(i);

        // 1. Initialize the C++ to Python traffic light
        sem_c2p[i] = sem_open(c2p_name.c_str(), O_CREAT, 0666, 0);
        if (sem_c2p[i] == SEM_FAILED) {
            throw std::runtime_error("Failed sem_open c2p for env " + std::to_string(i) + ": " + std::string(strerror(errno)));
        }

        // 2. Initialize the Python to C++ traffic light
        sem_p2c[i] = sem_open(p2c_name.c_str(), O_CREAT, 0666, 0);
        if (sem_p2c[i] == SEM_FAILED) {
            throw std::runtime_error("Failed sem_open p2c for env " + std::to_string(i) + ": " + std::string(strerror(errno)));
        }
    }
}

// --- PRIVATE HELPER: SPAWN PYTHON WORKER PROCESSES ---
void EnvironmentManager::spawn_workers() {
    for (int i = 0; i < e_num_envs; ++i) {
        // 1. Split the current process into a Parent and a Child
        pid_t pid = fork();

        if (pid == -1) {
            throw std::runtime_error("Failed to fork worker process " + std::to_string(i) + ": " + std::string(strerror(errno)));
        }

        if (pid == 0) {
            // =================================================================
            // 👶 THIS IS THE CHILD PROCESS BLOCK
            // =================================================================
            
            // Prepare the environment ID as a string argument to pass to Python
            std::string env_id_str = std::to_string(i);

            // Construct the argument list for executing the Python interpreter.
            // The list must be an array of raw char pointers, ending with a nullptr.
            char* const python_args[] = {
                (char*)"python3",          // The executable command
                (char*)"worker.py",        // The Python script to run
                (char*)env_id_str.c_str(), // Argument 1: The designated Environment ID (0-5)
                nullptr                    // Strict POSIX requirement: list terminator
            };

            // Replace this child's entire C++ memory space with Python!
            // execvp search path for "python3" and loads "worker.py" with our arguments.
            execvp("python3", python_args);

            // CRITICAL: execvp completely replaces the process. 
            // If the code ever reaches this next line, it means the operating system 
            // failed to launch Python (e.g., script not found, python3 not installed).
            std::cerr << "[❌ ERROR] Child process " << i << " failed to execute execvp: " << strerror(errno) << "\n";
            
            // Forcefully terminate the broken child immediately so it doesn't loop 
            // back into your master C++ training loops.
            _exit(1); 
        } 
        else {
            // =================================================================
            // 🏛️ THIS IS THE PARENT PROCESS (C++) BLOCK
            // =================================================================
            
            // Store the child's true operating system Process ID (PID)
            // We need this so we can monitor, manage, and cleanly close them down later.
            child_pids[i] = pid;
        }
    }
}

// --- CORE EXECUTION: PARALLEL ENVIRONMENT STEPPING ---
void EnvironmentManager::step() {
    // 1. SIGNAL ALL PYTHON WORKERS (Turn C++-to-Python lights GREEN)
    // We do this in its own isolated loop so that ALL 6 workers wake up 
    // and start calculating their physics steps at the exact same microsecond.
    for (int i = 0; i < e_num_envs; ++i) {
        // sem_post increments the semaphore value from 0 to 1.
        // This instantly wakes up the background Python thread assigned to env 'i'.
        if (sem_post(sem_c2p[i]) == -1) {
            throw std::runtime_error("Failed sem_post c2p for env " + std::to_string(i) + ": " + std::string(strerror(errno)));
        }
    }

    // 2. WAIT FOR ALL PYTHON WORKERS (Block C++ until Python-to-C++ lights turn GREEN)
    // We loop through and wait for every worker to finish.
    for (int i = 0; i < e_num_envs; ++i) {
        // sem_wait checks the semaphore. If it's 0 (RED), it pauses the C++ master thread
        // and puts it to sleep. It will only wake up when Python worker 'i' finishes 
        // its environment step and calls sem_post on its side.
        if (sem_wait(sem_p2c[i]) == -1) {
            throw std::runtime_error("Failed sem_wait p2c for env " + std::to_string(i) + ": " + std::string(strerror(errno)));
        }
    }
    
    // Once this line is reached, all 6 Python workers have successfully finished 
    // their steps and written their new observations, rewards, and done flags 
    // contiguously back into the shared memory whiteboard!
}

#include <signal.h> // For SIGTERM signal constant

// --- DESTRUCTOR: GRACEFUL OPERATING SYSTEM CLEANUP ---
EnvironmentManager::~EnvironmentManager() {
    // 1. TERMINATE ALL CHILD PROCESSES CLEANLY
    if (child_pids != nullptr) {
        for (int i = 0; i < e_num_envs; ++i) {
            if (child_pids[i] > 0) {
                // Send a standard Termination Signal (SIGTERM) to tell Python to exit
                kill(child_pids[i], SIGTERM);
                
                // Wait for the operating system to completely bury the dead process.
                // This prevents the worker from becoming a "zombie" process.
                waitpid(child_pids[i], nullptr, 0);
            }
        }
        delete[] child_pids;
    }

    // 2. CLEAN UP AND UNLINK ALL TRAFFIC LIGHT SEMAPHORES
    if (sem_c2p != nullptr && sem_p2c != nullptr) {
        for (int i = 0; i < e_num_envs; ++i) {
            std::string c2p_name = "/sem_td3_c2p_" + std::to_string(i);
            std::string p2c_name = "/sem_td3_p2c_" + std::to_string(i);

            // Close our active process handles to the traffic lights
            if (sem_c2p[i] != nullptr) sem_close(sem_c2p[i]);
            if (sem_p2c[i] != nullptr) sem_close(sem_p2c[i]);

            // Wipe the semaphore identity files out of the Linux kernel entirely
            sem_unlink(c2p_name.c_str());
            sem_unlink(p2c_name.c_str());
        }
        delete[] sem_c2p;
        delete[] sem_p2c;
    }

    // 3. UNMAP AND UNLINK THE SHARED MEMORY WHITEBOARD
    if (shm_base_ptr != nullptr && shm_base_ptr != MAP_FAILED) {
        // Disconnect our virtual pointer address lines from the shared block
        munmap(shm_base_ptr, shm_size);
    }
    
    if (shm_fd != -1) {
        // Close the raw file descriptor tracking handle
        close(shm_fd);
        
        // Remove the named memory handle from /dev/shm completely
        shm_unlink("/td3_shared_memory");
    }
}