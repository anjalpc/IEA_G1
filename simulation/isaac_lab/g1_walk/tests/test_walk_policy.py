import pytest
import torch

from simulation.isaac_lab.g1_stairs.footsteps.symmetry import (
    JOINT_PERMUTATION, TEACHER_WIDTH, mirror_actions, mirror_teacher_obs,
)
from simulation.isaac_lab.g1_walk import policy as walk

rsl_rl = pytest.importorskip("rsl_rl")
from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.modules import ActorCritic  # noqa: E402
from tensordict import TensorDict  # noqa: E402

CRITIC_WIDTH = 505


def observations(n):
    return TensorDict({"policy": torch.randn(n, walk.POLICY_WIDTH), "critic": torch.randn(n, CRITIC_WIDTH)},
                      batch_size=[n])


def network():
    torch.manual_seed(0)
    return ActorCritic(observations(1), {"policy": ["policy"], "critic": ["critic"]}, 29,
                       actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32], activation="elu", init_noise_std=0.2)


def test_mirror_is_its_own_inverse_and_flips_the_clock():
    obs = torch.randn(4, walk.POLICY_WIDTH)
    assert torch.allclose(walk.mirror_obs(walk.mirror_obs(obs)), obs)
    assert torch.equal(walk.mirror_obs(obs)[:, TEACHER_WIDTH:], -obs[:, TEACHER_WIDTH:])


def test_mirrored_situation_gives_mirrored_action():
    net, obs = network(), observations(8)
    walk.make_symmetric(net)
    mirrored = obs.clone()
    mirrored["policy"] = walk.mirror_obs(obs["policy"])
    assert torch.allclose(net.act_inference(mirrored), mirror_actions(net.act_inference(obs)), atol=1e-5)


def test_without_clock_weights_it_is_the_averaged_unitree_policy():
    net, obs = network(), observations(8)
    with torch.no_grad():
        net.actor[0].weight[:, TEACHER_WIDTH:] = 0.0
    prefix = lambda x: torch.nn.functional.pad(x, (0, walk.CLOCK_WIDTH))  # noqa: E731
    x = obs["policy"][:, :TEACHER_WIDTH]
    averaged = 0.5 * (net.actor(prefix(x)) + mirror_actions(net.actor(prefix(mirror_teacher_obs(x)))))
    walk.make_symmetric(net)
    assert torch.allclose(net.act_inference(obs), averaged, atol=1e-5)


def rollout_and_update(alg):
    obs = observations(16)
    with torch.inference_mode():
        for _ in range(8):
            alg.act(obs)
            obs = observations(16)
            alg.process_env_step(obs, torch.randn(16), torch.zeros(16), {})
        alg.compute_returns(obs)
    alg.update()


def test_warm_up_trains_only_the_critic_then_everything():
    net = network()
    walk.make_symmetric(net)
    alg = PPO(net, num_learning_epochs=2, num_mini_batches=2, schedule="adaptive", desired_kl=0.01,
              learning_rate=1e-3)
    alg.init_storage("rl", 16, 8, observations(16), [29])
    walk.CriticWarmUp(alg, iterations=2)
    actor = [p.detach().clone() for p in (*net.actor.parameters(), net.std)]
    critic = net.critic[0].weight.detach().clone()
    for _ in range(2):
        rollout_and_update(alg)
    assert all(torch.equal(a, b) for a, b in zip(actor, (*net.actor.parameters(), net.std)))
    assert not torch.equal(critic, net.critic[0].weight)
    assert alg.schedule == "adaptive" and alg.learning_rate == 1e-4
    rollout_and_update(alg)
    assert not torch.equal(actor[0], net.actor[0].weight)
    assert torch.allclose(net.std, net.std[list(JOINT_PERMUTATION)])


def test_exported_file_matches_the_policy(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    net, obs = network(), observations(1)
    walk.make_symmetric(net)
    walk.export_onnx(net, tmp_path / "policy.onnx")
    session = ort.InferenceSession(str(tmp_path / "policy.onnx"))
    out = session.run(None, {"obs": obs["policy"].numpy()})[0]
    assert abs(out - net.act_inference(obs).detach().numpy()).max() < 1e-5
    far = session.run(None, {"obs": 1e4 * obs["policy"].numpy()})[0]
    assert abs(far).max() == walk.ACTION_LIMIT
