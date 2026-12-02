from mlagents_envs.environment import UnityEnvironment

print("Waiting for Unity... press Play in the editor now")
env = UnityEnvironment(file_name=None)   # connects to the editor
env.reset()
name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
print(name)
print(spec)
for _ in range(200):
    decision, terminal = env.get_steps(name)
    env.set_actions(name, spec.action_spec.random_action(len(decision)))
    env.step()
print("200 steps done")
env.close()