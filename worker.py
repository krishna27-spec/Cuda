import sys
import os
import mmap
import posix_ipc
import numpy as np

# Import your Robosuite setup from your benchmark file
import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper
from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config
)
from robosuite.controllers.parts.generic.joint_vel import JointVelocityController

# Apply the Robosuite hot-patch to ensure velocity control stability
JointVelocityController.torque_compensation = property(
    fget=lambda self: getattr(self, "_torque_compensation", True),
    fset=lambda self, value: setattr(self, "_torque_compensation", value),
)

def make_env():
    robot_name = "Panda"
    arm_controller_config = suite.load_part_controller_config(default_controller="JOINT_VELOCITY")
    config = refactor_composite_controller_config(arm_controller_config, robot_name, ["right"])
    
    env = suite.make(
        env_name="Door",
        robots=[robot_name],
        controller_configs=config,
        has_renderer=False,
        use_camera_obs=False,
        horizon=300,
        reward_shaping=True,
        control_freq=20,
    )
    return GymWrapper(env)

def main():
    # 1. Parse our unique Environment ID passed from C++ execvp
    if len(sys.argv) < 2:
        print("[❌ Python] Missing Environment ID argument.")
        sys.exit(1)
        
    env_id = int(sys.argv[1])
    
    # 2. Hardcode or match your strict network structural sizes
    NUM_ENVS = 1
    INPUT_DIMS = 64     # 🎯 Aligned to match main.cu shapes
    ACTION_DIMS = 8     # 🎯 Aligned to match main.cu shapes

    # Pre-declare view names as None so they can be safely cleared in the finally block
    state_view = None
    action_view = None
    reward_view = None
    done_view = None

    # 3. Connect to the exact same named IPC assets initialized by C++
    try:
        shm_obj = posix_ipc.SharedMemory("/td3_shared_memory")
        sem_c2p = posix_ipc.Semaphore(f"/sem_td3_c2p_{env_id}")
        sem_p2c = posix_ipc.Semaphore(f"/sem_td3_p2c_{env_id}")
    except posix_ipc.ExistentialError as e:
        print(f"[❌ Python Env {env_id}] Failed to bind to C++ IPC structures: {e}")
        sys.exit(1)

    # 4. Memory map the shared memory descriptor into a Python-accessible buffer
    shm_map = mmap.mmap(shm_obj.fd, shm_obj.size)
    
    # 5. Calculate precise float pointer offsets matching engine.cu
    states_floats  = NUM_ENVS * INPUT_DIMS
    actions_floats = NUM_ENVS * ACTION_DIMS
    rewards_floats = NUM_ENVS
    
    FLOAT_SIZE = 4
    
    states_byte_offset  = 0
    actions_byte_offset = states_floats * FLOAT_SIZE
    rewards_byte_offset = (states_floats + actions_floats) * FLOAT_SIZE
    dones_byte_offset   = (states_floats + actions_floats + rewards_floats) * FLOAT_SIZE

    # 6. Instantiate the local isolated simulator environment
    env = make_env()
    obs, info = env.reset()

    # Write the initial state out immediately so C++ can read it at startup
    state_view = np.frombuffer(shm_map, dtype=np.float32, count=INPUT_DIMS, offset=states_byte_offset + (env_id * INPUT_DIMS * FLOAT_SIZE))
    state_view[:] = obs

    print(f"[🚀 Python Env {env_id}] Environment fully initialized and linked to C++.")

    # 7. Enter the Infinite Execution Step Loop
    try:
        while True:
            # A. Wait for C++ to turn our specific light GREEN (Actions are ready)
            # 🎯 CHANGED: .wait() becomes .acquire() in Python posix_ipc
            sem_c2p.acquire()
            
            # B. Read the chosen action directly from the shared memory canvas
            action_view = np.frombuffer(shm_map, dtype=np.float32, count=ACTION_DIMS, offset=actions_byte_offset + (env_id * ACTION_DIMS * FLOAT_SIZE))
            
            # Create a clean, independent copy of the action array to give to Robosuite
            action = np.array(action_view, copy=True)
            
            # C. Step the physical world simulator tracks
            obs, reward, terminated, truncated, info = env.step(action)
            done = 1.0 if (terminated or truncated) else 0.0
            
            if terminated or truncated:
                obs, info = env.reset()

            # D. Write our execution outputs back to our assigned slots on the whiteboard
            state_view[:] = obs
            
            reward_view = np.frombuffer(shm_map, dtype=np.float32, count=1, offset=rewards_byte_offset + (env_id * FLOAT_SIZE))
            reward_view[0] = float(reward)
            
            done_view = np.frombuffer(shm_map, dtype=np.float32, count=1, offset=dones_byte_offset + (env_id * FLOAT_SIZE))
            done_view[0] = float(done)

            # E. Turn the Python-to-C++ light GREEN to alert the master training engine
            # 🎯 CHANGED: .post() becomes .release() in Python posix_ipc
            sem_p2c.release()

    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        # 🎯 FIX: Release array references to None to avoid BufferError on close
        state_view = None
        action_view = None
        reward_view = None
        done_view = None
        
        # Clean up process resources upon termination signal safely
        shm_map.close()
        shm_obj.close()
        env.close()
        print(f"[💤 Python Env {env_id}] Cleanly closed down environment process.")

if __name__ == "__main__":
    main()