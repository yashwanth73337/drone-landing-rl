"""v7 A7 (6 Dec 2026): the Student with the filter inputs (PadKF, v7/envs/pad_kf_v7.py).

StudentV7(size, kf_dim):
  kf_dim = 0   exactly the V6 Student (same layers, same numbers): every old checkpoint loads
               and flies as before.
  kf_dim = 10  the env's "state" is the old 11 numbers + 10 filter numbers (pad_kf_v7.features).
               The filter numbers go through a small new net kf_net (10 -> 64 -> size) whose output
               is ADDED to the picture features before the memory (LSTM). The last layer of kf_net
               starts at ZERO, so a student widened from an old checkpoint first flies EXACTLY like
               it; PPO then learns to use the new inputs. The output is multiplied by KF_GAIN = 10
               so the new layer learns ~10 x faster than the old weights at the same Adam step
               (the PPO learning rate is small, 1e-5).
ActorCriticV7: the V6 ActorCritic with unroll() going through StudentV7.encode().
load_student(ck): builds the right StudentV7 from a checkpoint (kf_dim read from the weights).
"""
import torch
import torch.nn as nn

from v6_drop.learn import ppo as PPO
from v6_drop.learn.student import STATE_DIM, Student

KF_GAIN = 10.0


class StudentV7(Student):
    def __init__(self, size=256, kf_dim=0):
        super().__init__(size)
        self.kf_dim = int(kf_dim)
        if self.kf_dim:
            self.kf_net = nn.Sequential(nn.Linear(self.kf_dim, 64), nn.ELU(), nn.Linear(64, size))
            nn.init.zeros_(self.kf_net[-1].weight)
            nn.init.zeros_(self.kf_net[-1].bias)

    def encode(self, image, state):
        """image (T, B, H, W) uint8, state (T, B, 11 + kf_dim) -> LSTM input (T, B, size + 11)."""
        T, B = image.shape[:2]
        assert state.shape[-1] == STATE_DIM + self.kf_dim, (state.shape, self.kf_dim)
        z = self.eyes(image.reshape(T * B, *image.shape[2:])).reshape(T, B, -1)
        if self.kf_dim:
            z = z + KF_GAIN * self.kf_net(state[..., STATE_DIM:])
        return torch.cat([z, state[..., :STATE_DIM]], dim=-1)

    def forward(self, image, state, hc=None):
        feats, hc = self.memory(self.encode(image, state), hc)
        return self.move_head(feats), self.drop_head(feats).squeeze(-1), feats, hc

    def kf_parameters(self):
        return list(self.kf_net.parameters()) if self.kf_dim else []

    def base_parameters(self):
        ids = {id(p) for p in self.kf_parameters()}
        return [p for p in self.parameters() if id(p) not in ids]


class ActorCriticV7(PPO.ActorCritic):
    def unroll(self, image, state, hc, starts):
        T, B = image.shape[:2]
        x = self.student.encode(image, state)
        h, c = hc
        outs = []
        for t in range(T):
            keep = (1.0 - starts[t]).view(1, B, 1)
            h, c = h * keep, c * keep
            o, (h, c) = self.student.memory(x[t:t + 1], (h, c))
            outs.append(o)
        return torch.cat(outs, 0), (h, c)


def kf_dim_of(sd):
    w = sd.get("kf_net.0.weight")
    return 0 if w is None else int(w.shape[1])


def student_from_state(sd, size, kf_dim=None):
    """StudentV7 with kf_dim (default: from the weights); an old (no kf_net) state dict loads
    into a kf student with kf_net at its zero start."""
    have = kf_dim_of(sd)
    kf_dim = have if kf_dim is None else int(kf_dim)
    assert have in (0, kf_dim), f"checkpoint has kf_dim {have}, asked {kf_dim}"
    m = StudentV7(size, kf_dim)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith("kf_net.") for k in missing) and (not missing or have == 0), missing
    return m


def load_student(ckpt, device="cpu"):
    """Like v6 eval_student.load, for old and A7 checkpoints. Returns (model, ck)."""
    ck = torch.load(ckpt, map_location=device, weights_only=False) if isinstance(ckpt, str) else ckpt
    m = student_from_state(ck["model"], ck["size"]).to(device)
    m.eval()
    return m, ck
