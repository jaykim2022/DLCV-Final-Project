import time
import numpy as np
from PIL import Image
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

channel = EngineConfigurationChannel()
env = UnityEnvironment(file_name=None, side_channels=[channel])
channel.set_configuration_parameters(time_scale=20.0, quality_level=0, target_frame_rate=-1)

try:
    env.reset()
    name = list(env.behavior_specs)[0]
    spec = env.behavior_specs[name]
    print(name, spec.action_spec)

    N = 500
    prev_img, prev_vec = None, None
    img_moved, vec_moved, compared, terminals = 0, 0, 0, 0

    t0 = time.time()
    for i in range(N):
        decision, terminal = env.get_steps(name)
        terminals += len(terminal)

        if len(decision) > 0:
            imgs = [o for o in decision.obs if o.ndim == 4]
            vecs = [o for o in decision.obs if o.ndim == 2]
            img = imgs[0][0] if imgs else None
            vec = vecs[0][0]

            if i == 0:
                print("obs shapes:", [o.shape for o in decision.obs])
                if img is None:
                    print("NO CAMERA OBSERVATION: check the Camera Sensor Component in Unity")

            if prev_vec is not None:
                compared += 1
                vdiff = float(np.abs(vec - prev_vec).max())
                if vdiff > 1e-6:
                    vec_moved += 1
                if img is not None and prev_img is not None:
                    idiff = float(np.abs(img - prev_img).mean())
                    if idiff > 1e-4:
                        img_moved += 1
                    if i % 25 == 0:
                        print(f"step {i}: img diff {idiff:.5f}, vec diff {vdiff:.5f}")

            if i % 50 == 0:
                print(f"step {i}: vector obs {np.round(vec, 3)}")
                if img is not None:
                    Image.fromarray((img.transpose(1, 2, 0) * 255).astype(np.uint8)).save(f"frame_{i:04d}.png")

            prev_img, prev_vec = img, vec

        env.set_actions(name, spec.action_spec.random_action(len(decision)))
        env.step()

    elapsed = time.time() - t0
    print("steps/sec:", N / elapsed)
    print(f"compared {compared} step pairs: vector changed in {vec_moved}, image changed in {img_moved}")
    print("episode terminations seen:", terminals)
finally:
    env.close()