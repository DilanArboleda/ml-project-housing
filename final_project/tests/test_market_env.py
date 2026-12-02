
"""Functional tests for the multi-agent market environment."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.environment.market_env import MedicalMarketEnv
from src.utils.config import MarketConfig


POOL_PATH = Path("data/property_pool.npz")


class MarketEnvironmentTests(unittest.TestCase):

    def make_env(self, **overrides):
        """Create an environment with controlled configuration."""
        config = replace(MarketConfig(), **overrides)
        return MedicalMarketEnv(config)

    def test_base_observation_shape(self):
        env = self.make_env()
        obs, _ = env.reset(seed=42)

        self.assertEqual(obs.shape, (14,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))

    def test_reset_reproducibility(self):
        env = self.make_env()

        obs1, _ = env.reset(seed=42)
        value1 = env.true_value
        reservation1 = env.reservation_price

        obs2, _ = env.reset(seed=42)

        np.testing.assert_array_equal(obs1, obs2)
        self.assertEqual(value1, env.true_value)
        self.assertEqual(reservation1, env.reservation_price)

    def test_buyer_bid_levels(self):
        env = self.make_env()
        fractions = (0.0, 0.65, 0.75, 0.85)

        for action, fraction in enumerate(fractions):
            with self.subTest(action=action):
                env.reset(seed=42)
                listing = env.listing_price

                env.step_buyer(action)

                self.assertAlmostEqual(
                    env.offered_bid,
                    fraction * listing,
                )
                self.assertAlmostEqual(
                    env.current_bid,
                    env.offered_bid,
                )

    def test_seller_concession(self):
        env = self.make_env()
        env.reset(seed=42)

        initial_listing = env.listing_price
        env.step_buyer(2)
        bid = env.current_bid

        _, rewards, terminated, truncated, info = (
            env.step_seller(2)
        )

        self.assertAlmostEqual(
            env.listing_price,
            0.5 * (initial_listing + bid),
        )
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["deal"])
        self.assertEqual(
            env.time_remaining,
            env.config.max_steps_per_episode - 1,
        )
        self.assertAlmostEqual(
            rewards[0],
            -env.config.step_cost,
        )

    def test_deal_rewards_without_broker(self):
        env = self.make_env()
        env.reset(seed=42)

        env.step_buyer(3)

        price = env.current_bid
        value = env.true_value
        reservation = env.reservation_price
        remediation = env._remediation_cost()
        scale = env.config.reward_scale

        _, rewards, terminated, truncated, info = (
            env.step_seller(1)
        )

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["deal"])

        expected_buyer = (
            value - price - remediation
        ) / scale

        expected_seller = (
            price - reservation
        ) / scale

        self.assertAlmostEqual(
            rewards[0], expected_buyer
        )
        self.assertAlmostEqual(
            rewards[1], expected_seller
        )
        self.assertAlmostEqual(rewards[2], 0.0)

    def test_broker_commission(self):
        env = self.make_env(use_broker=True)
        env.reset(seed=42)

        env.step_buyer(3)
        env.step_broker(2)

        self.assertAlmostEqual(
            env.commission_rate, 0.04
        )

        price = env.current_bid
        fee = price * 0.04
        reservation = env.reservation_price
        scale = env.config.reward_scale

        _, rewards, terminated, _, info = (
            env.step_seller(1)
        )

        self.assertTrue(terminated)
        self.assertTrue(info["deal"])
        self.assertAlmostEqual(info["fee"], fee)

        self.assertAlmostEqual(
            rewards[1],
            (price - fee - reservation) / scale,
        )

        self.assertAlmostEqual(
            rewards[2],
            fee / scale,
        )

    def test_broker_blocks_bid(self):
        env = self.make_env(use_broker=True)
        env.reset(seed=42)

        env.step_buyer(3)
        env.step_broker(0)

        self.assertGreater(env.offered_bid, 0)
        self.assertEqual(env.current_bid, 0.0)

        _, _, terminated, _, info = env.step_seller(1)

        self.assertTrue(info["blocked"])
        self.assertFalse(info["deal"])
        self.assertFalse(terminated)

    def test_expiry_penalty(self):
        env = self.make_env(
            max_steps_per_episode=3
        )
        env.reset(seed=42)

        total_buyer_reward = 0.0
        total_seller_reward = 0.0

        for _ in range(3):
            env.step_buyer(0)

            _, rewards, terminated, _, info = (
                env.step_seller(0)
            )

            total_buyer_reward += rewards[0]
            total_seller_reward += rewards[1]

        expected = (
            -3 * env.config.step_cost
            - env.config.expiry_penalty
        )

        self.assertTrue(terminated)
        self.assertTrue(info["expired"])
        self.assertFalse(info["deal"])

        self.assertAlmostEqual(
            total_buyer_reward, expected
        )
        self.assertAlmostEqual(
            total_seller_reward, expected
        )

    def test_withdrawal_penalty(self):
        env = self.make_env()
        env.reset(seed=42)

        remaining = env.time_remaining
        env.step_buyer(2)

        _, rewards, terminated, _, info = (
            env.step_seller(3)
        )

        expected = -(
            env.config.expiry_penalty
            + env.config.step_cost * remaining
        )

        self.assertTrue(terminated)
        self.assertTrue(info["withdrew"])

        self.assertAlmostEqual(rewards[0], expected)
        self.assertAlmostEqual(rewards[1], expected)

    def test_social_surplus_conservation(self):
        env = self.make_env(use_broker=True)
        env.reset(seed=42)

        value = env.true_value
        reservation = env.reservation_price
        remediation = env._remediation_cost()

        env.step_buyer(3)
        env.step_broker(3)

        _, rewards, _, _, _ = env.step_seller(1)

        expected = (
            value - reservation - remediation
        ) / env.config.reward_scale

        self.assertAlmostEqual(sum(rewards), expected)

    def test_compliance_remediation(self):
        env = self.make_env()
        env.reset(seed=42)

        env.current_property[3] = 0.0
        self.assertAlmostEqual(
            env.compliance_score(env.current_property),
            0.5,
        )

        expected = (
            env.config.compliance_remediation_rate
            * 0.2
            * env.true_value
        )

        self.assertAlmostEqual(
            env._remediation_cost(),
            expected,
        )

        env.current_property[3] = 1.0

        self.assertEqual(
            env._remediation_cost(),
            0.0,
        )

    @unittest.skipUnless(
        POOL_PATH.exists(),
        "Property pool not available.",
    )
    def test_latent_observation_space(self):
        env = self.make_env(
            pool_path=str(POOL_PATH),
            use_latent=True,
            latent_dim=64,
            use_broker=True,
        )

        for seed in range(42, 142):
            with self.subTest(seed=seed):
                obs_b, _ = env.reset(seed=seed)
                obs_k = env.step_buyer(3)
                obs_s = env.step_broker(2)

                for obs in (obs_b, obs_k, obs_s):
                    self.assertEqual(obs.shape, (78,))
                    self.assertTrue(
                        np.isfinite(obs).all()
                    )
                    self.assertTrue(
                        env.observation_space.contains(obs)
                    )

    @unittest.skipUnless(
        POOL_PATH.exists(),
        "Property pool not available.",
    )
    def test_combined_workshop_configuration(self):
        env = self.make_env(
            pool_path=str(POOL_PATH),
            pool_split="val",
            use_mlp_estimate=True,
            use_latent=True,
            use_synth=True,
            use_broker=True,
        )

        self.assertEqual(env.pool_n, 2440)
        self.assertIn("estimate", env.pool)
        self.assertIn("latent", env.pool)

        obs, _ = env.reset(seed=42)

        self.assertEqual(obs.shape, (78,))
        self.assertTrue(
            env.observation_space.contains(obs)
        )

        env.step_buyer(3)
        env.step_broker(2)

        _, rewards, _, _, _ = env.step_seller(1)

        self.assertTrue(np.isfinite(rewards).all())

    @unittest.skipUnless(
        POOL_PATH.exists(),
        "Property pool not available.",
    )
    def test_synthetic_exclusion_from_evaluation(self):
        env = self.make_env(
            pool_path=str(POOL_PATH),
            pool_split="test",
            use_synth=True,
            use_latent=True,
        )

        self.assertEqual(env.pool_n, 440)


if __name__ == "__main__":
    unittest.main(verbosity=2)
