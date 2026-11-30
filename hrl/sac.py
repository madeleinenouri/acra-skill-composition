"""SAC exploration noise and optimizer gradient clipping."""

import numpy as np
from stable_baselines3.common.noise import ActionNoise
from torch.nn.utils import clip_grad_norm_


def apply_grad_clip_to_sac(model, max_norm=0.5):
    optimizers = [
        ("actor", model.actor.optimizer),
        ("critic", model.critic.optimizer),
    ]
    # ent_coef_optimizer only exists when ent_coef="auto"
    if model.ent_coef_optimizer is not None:
        optimizers.append(("ent", model.ent_coef_optimizer))

    for name, opt in optimizers:
        original_step = opt.step

        def make_patched(optimizer=opt, orig=original_step):
            def patched(*args, **kwargs):
                clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]],
                    max_norm=max_norm,
                )
                return orig(*args, **kwargs)
            return patched
        opt.step = make_patched()
        print(f"  [grad_clip] patched {name} optimizer (max_norm={max_norm})")


class PinkActionNoise(ActionNoise):
    """
    Temporally correlated (1/f) noise for exploration.
    From: "Pink Noise Is All You Need" (Eberhard et al., 2023)
    """
    def __init__(self, mean, sigma, seq_len=200, exponent=1.0):
        super().__init__()
        self._mu = np.array(mean)
        self._sigma = np.array(sigma)
        self._seq_len = int(seq_len)
        self._exponent = float(exponent)
        self._dim = len(mean)
        self._idx = 0
        self._noise_seq = self._generate_sequence()

    def _generate_sequence(self):
        """Generate a batch of 1/f^beta noise via spectral method."""
        samples = np.random.randn(self._seq_len, self._dim)
        freqs = np.fft.rfftfreq(self._seq_len, d=1.0)
        freqs[0] = 1.0  # avoid division by zero
        power = 1.0 / (freqs ** (self._exponent / 2.0))
        power = power[:, None]  # broadcast over dims

        fft = np.fft.rfft(samples, axis=0)
        fft *= power
        colored = np.fft.irfft(fft, n=self._seq_len, axis=0)

        # Normalize to unit variance per dim
        std = colored.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        colored = colored / std
        return colored

    def __call__(self):
        if self._idx >= self._seq_len:
            self._noise_seq = self._generate_sequence()
            self._idx = 0
        noise = self._mu + self._sigma * self._noise_seq[self._idx]
        self._idx += 1
        return noise.astype(np.float32)

    def reset(self):
        self._idx = 0
        self._noise_seq = self._generate_sequence()
# ----------------------------
