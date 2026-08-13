import unittest

import numpy as np
import torch

from diffusers import FlowMatchEulerDiscreteScheduler


class FlowMatchEulerDiscreteSchedulerSetTimestepsTest(unittest.TestCase):
    """
    Tests for the `set_timesteps` contract of `FlowMatchEulerDiscreteScheduler`, in particular how
    explicitly passed `timesteps` are handled (see issue #14461):

    - when `timesteps` and `sigmas` are passed together (the CogView4 / CogView4-Control / GLM-Image
      calling pattern, where integer-cast timesteps are the transformer conditioning labels and the
      paired sigmas define the ODE grid), the explicit timesteps must be preserved;
    - when only `timesteps` is passed, sigmas are derived from them and shifted, and the timesteps
      are recomputed from the shifted sigmas so the conditioning labels match the actual noise
      levels (the behavior introduced in #14011 for #14013).
    """

    scheduler_class = FlowMatchEulerDiscreteScheduler

    def get_cogview4_config(self):
        # THUDM/CogView4-6B scheduler_config.json
        return {
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "use_dynamic_shifting": True,
            "base_shift": 0.25,
            "max_shift": 0.75,
            "base_image_seq_len": 256,
            "max_image_seq_len": 4096,
            "time_shift_type": "linear",
        }

    def test_explicit_timesteps_with_sigmas_preserved_dynamic_shifting(self):
        # Mirrors pipeline_cogview4.py: integer-cast timesteps + paired sigmas + resolution mu.
        scheduler = self.scheduler_class(**self.get_cogview4_config())

        num_inference_steps = 10
        timesteps = np.linspace(1000, 1.0, num_inference_steps).astype(np.int64).astype(np.float32)
        sigmas = timesteps / 1000
        mu = 3.25  # calculate_shift() output at 1024x1024

        scheduler.set_timesteps(num_inference_steps, sigmas=sigmas.tolist(), timesteps=timesteps.tolist(), mu=mu)

        torch.testing.assert_close(scheduler.timesteps, torch.from_numpy(timesteps))
        # The paired sigmas still go through the mu shift (they define the ODE grid), so they must
        # not simply be the preserved timesteps divided by num_train_timesteps.
        self.assertEqual(scheduler.sigmas.shape, (num_inference_steps + 1,))
        self.assertEqual(scheduler.sigmas[-1].item(), 0.0)
        self.assertFalse(torch.allclose(scheduler.sigmas[:-1] * 1000, scheduler.timesteps))

    def test_explicit_timesteps_with_sigmas_preserved_static_shift(self):
        scheduler = self.scheduler_class(num_train_timesteps=1000, shift=3.0)

        timesteps = [1000.0, 750.0, 500.0, 250.0, 1.0]
        sigmas = [t / 1000 for t in timesteps]

        scheduler.set_timesteps(sigmas=sigmas, timesteps=timesteps)

        torch.testing.assert_close(scheduler.timesteps, torch.tensor(timesteps, dtype=torch.float32))

    def test_timesteps_only_recomputed_from_shifted_sigmas(self):
        # The #14013 scenario: passing only `timesteps` must produce the same schedule as the
        # automatic path, so the conditioning labels stay consistent with the shifted sigmas.
        scheduler_manual = self.scheduler_class(num_train_timesteps=1000, shift=3.0)
        scheduler_auto = self.scheduler_class(num_train_timesteps=1000, shift=3.0)

        scheduler_manual.set_timesteps(timesteps=[1000.0, 2.99401209])
        scheduler_auto.set_timesteps(num_inference_steps=2)

        torch.testing.assert_close(scheduler_manual.timesteps, scheduler_auto.timesteps)
        torch.testing.assert_close(scheduler_manual.sigmas, scheduler_auto.sigmas)

    def test_default_path_derives_timesteps_from_shifted_sigmas(self):
        scheduler = self.scheduler_class(num_train_timesteps=1000, shift=3.0)

        scheduler.set_timesteps(num_inference_steps=10)

        torch.testing.assert_close(scheduler.timesteps, scheduler.sigmas[:-1] * scheduler.config.num_train_timesteps)
