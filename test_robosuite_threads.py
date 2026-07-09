import time
import multiprocessing

import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper

from robosuite.controllers.composite.composite_controller_factory import (
    refactor_composite_controller_config
)

# ----- Robosuite Patch -----
from robosuite.controllers.parts.generic.joint_vel import JointVelocityController

JointVelocityController.torque_compensation = property(
    fget=lambda self: getattr(self, "_torque_compensation", True),
    fset=lambda self, value: setattr(self, "_torque_compensation", value),
)
# ---------------------------

NUM_ENVS = 5
STEPS_PER_PROCESS = 200


def make_env():
    robot_name = "Panda"

    arm_controller_config = suite.load_part_controller_config(
        default_controller="JOINT_VELOCITY"
    )

    config = refactor_composite_controller_config(
        arm_controller_config,
        robot_name,
        ["right"]
    )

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


def process_worker(env_id, steps):
    """
    Executed inside an entirely isolated operating system process.
    Has its own independent Python interpreter instance and GIL.
    """
    # Instantiate the environment completely inside the child process memory space
    env = make_env()
    obs, info = env.reset()

    start = time.perf_counter()

    for i in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset()

    elapsed = time.perf_counter() - start
    print(
        f"Process {env_id}: "
        f"{steps} steps in "
        f"{elapsed:.3f} sec "
        f"({steps / elapsed:.2f} steps/sec)"
    )


def single_process_test():
    env = make_env()
    obs, info = env.reset()

    total_steps = NUM_ENVS * STEPS_PER_PROCESS

    print("\nStarting SINGLE PROCESS baseline benchmark...\n")
    start = time.perf_counter()

    for i in range(total_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset()

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("SINGLE PROCESS BASELINE RESULTS")
    print("=" * 60)
    print(f"Total Steps     : {total_steps}")
    print(f"Elapsed Time    : {elapsed:.3f} sec")
    print(f"Throughput      : {total_steps / elapsed:.2f} steps/sec")
    print("=" * 60 + "\n")

    return elapsed


def multi_process_test():
    processes = []

    print("\nStarting MULTI PROCESS benchmark (Parallel Interpreters)...\n")
    start = time.perf_counter()

    # Launch 6 entirely isolated OS processes
    for i in range(NUM_ENVS):
        p = multiprocessing.Process(
            target=process_worker,
            args=(i, STEPS_PER_PROCESS)
        )
        p.start()
        processes.append(p)

    # Wait for all 6 processes to finish their calculations
    for p in processes:
        p.join()

    elapsed = time.perf_counter() - start
    total_steps = NUM_ENVS * STEPS_PER_PROCESS

    print("\n" + "=" * 60)
    print("MULTI PROCESS RESULTS")
    print("=" * 60)
    print(f"Processes       : {NUM_ENVS}")
    print(f"Total Steps     : {total_steps}")
    print(f"Elapsed Time    : {elapsed:.3f} sec")
    print(f"Throughput      : {total_steps / elapsed:.2f} steps/sec")
    print("=" * 60 + "\n")

    return elapsed


if __name__ == "__main__":
   
    multiprocessing.set_start_method('spawn', force=True)
    
    multiprocessing.freeze_support()
    
    print("\n" + "#" * 60)
    print("ROBOSUITE MULTIPROCESSING SCALING BENCHMARK")
    print("#" * 60)

    single_time = single_process_test()
    multi_time = multi_process_test()

    speedup = single_time / multi_time

    print("\n" + "#" * 60)
    print("FINAL COMPARISON")
    print("#" * 60)
    print(f"Single Process Time : {single_time:.3f} sec")
    print(f"Multi Process Time  : {multi_time:.3f} sec")
    print(f"Real Speedup        : {speedup:.2f}x")
    print("#" * 60 + "\n")