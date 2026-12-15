import sys

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model
from openpi.models import pi0_config
from openpi.training import config as training_config


def test_bar_100_augmentation_defaults(monkeypatch):
    argv = ["train.py", "pi05_isaaclab_bar_100_lora", "--exp-name=test"]
    monkeypatch.setattr(sys, "argv", argv)
    model_config = training_config.cli().model
    assert not model_config.color_augmentation
    assert not model_config.geometric_augmentation
    monkeypatch.setattr(sys, "argv", [*argv, "--model.color-augmentation"])
    assert training_config.cli().model.color_augmentation


def test_bar_geometric_augmentation_cli(monkeypatch):
    assert pi0_config.Pi0Config().geometric_augmentation
    for name in training_config.ISAACLAB_BAR_CONFIG_NAMES:
        assert not training_config.get_config(name).model.geometric_augmentation
        argv = ["train.py", name, "--exp-name=test"]
        monkeypatch.setattr(sys, "argv", [*argv, "--model.geometric-augmentation"])
        assert training_config.cli().model.geometric_augmentation
        monkeypatch.setattr(sys, "argv", [*argv, "--model.no-geometric-augmentation"])
        assert not training_config.cli().model.geometric_augmentation


def test_isaaclab_stereo_augmentation_is_synchronized():
    image = jnp.linspace(-1.0, 1.0, 224 * 224 * 3).reshape(1, 224, 224, 3)
    images = dict.fromkeys(model.IMAGE_KEYS, image)
    observation = model.Observation(
        images=images,
        image_masks={key: jnp.ones((1,), dtype=jnp.bool_) for key in images},
        state=jnp.zeros((1, 32)),
    )
    key = jax.random.key(0)
    extra_keys = training_config.get_config("pi05_isaaclab_bar_lora").model.extra_geometric_augmentation_keys
    assert extra_keys == ("left_wrist_0_rgb",)
    assert (
        training_config.get_config("pi05_isaaclab_bar_lora_center_crop").model.extra_geometric_augmentation_keys
        == extra_keys
    )
    assert pi0_config.Pi0Config().extra_geometric_augmentation_keys == ()

    augmented = model.preprocess_observation(key, observation, train=True, extra_geometric_augmentation_keys=extra_keys)
    np.testing.assert_allclose(augmented.images["base_0_rgb"], augmented.images["left_wrist_0_rgb"])
    assert not np.allclose(augmented.images["base_0_rgb"], augmented.images["right_wrist_0_rgb"])

    color_only = model.preprocess_observation(
        key, observation, train=True, geometric_augmentation=False, extra_geometric_augmentation_keys=extra_keys
    )
    for view in ("base_0_rgb", "left_wrist_0_rgb"):
        np.testing.assert_allclose(color_only.images[view], augmented.images["right_wrist_0_rgb"])
        assert not np.allclose(color_only.images[view], image)

    inference = model.preprocess_observation(
        None, observation, train=False, extra_geometric_augmentation_keys=extra_keys
    )
    np.testing.assert_array_equal(inference.images["base_0_rgb"], image)
    np.testing.assert_array_equal(inference.images["left_wrist_0_rgb"], image)


def test_color_controls():
    key = jax.random.key(0)
    image = jnp.broadcast_to(jnp.array([0.6, -0.2, -0.6]), (1, 8, 8, 3))
    obs = model.Observation(
        images=dict.fromkeys(model.IMAGE_KEYS, image),
        image_masks={k: jnp.ones((1,), dtype=bool) for k in model.IMAGE_KEYS},
        state=jnp.zeros((1, 32)),
    )

    def apply(color):
        return model.preprocess_observation(
            key, obs, train=True, image_resolution=(8, 8), geometric_augmentation=False, color=color
        ).images["base_0_rgb"]

    np.testing.assert_array_equal(apply(None), image)
    np.testing.assert_array_equal(apply(model.ColorJitterConfig(probability=0.0)), image)
    for field in ("brightness", "contrast", "saturation", "hue"):
        strengths = dict.fromkeys(("brightness", "contrast", "saturation", "hue"), 0.0)
        strengths[field] = 0.3
        assert not np.allclose(apply(model.ColorJitterConfig(**strengths, probability=1.0)), image)
