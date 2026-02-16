"""Tests for quaternion math utilities."""

import numpy as np
import pytest

from pyrognc import quaternion as quat


class TestNormalize:
    def test_unit_quaternion_unchanged(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat.normalize(q)
        np.testing.assert_allclose(result, q)

    def test_normalizes_non_unit(self):
        q = np.array([2.0, 0.0, 0.0, 0.0])
        result = quat.normalize(q)
        assert abs(np.linalg.norm(result) - 1.0) < 1e-10

    def test_zero_quaternion_returns_identity(self):
        q = np.zeros(4)
        result = quat.normalize(q)
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 0.0])


class TestMultiply:
    def test_identity_multiplication(self):
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        q = np.array([0.7071, 0.7071, 0.0, 0.0])
        result = quat.multiply(identity, q)
        np.testing.assert_allclose(result, q, atol=1e-10)

    def test_inverse_gives_identity(self):
        q = quat.normalize(np.array([1.0, 1.0, 1.0, 1.0]))
        q_inv = quat.conjugate(q)
        result = quat.multiply(q, q_inv)
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 0.0], atol=1e-10)


class TestRotationMatrix:
    def test_identity_quaternion_gives_identity_matrix(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        R = quat.to_rotation_matrix(q)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_rotation_preserves_vector_length(self):
        q = quat.from_euler(0.3, 0.5, -0.2)
        v = np.array([1.0, 2.0, 3.0])
        v_rotated = quat.rotate_vector(q, v)
        assert abs(np.linalg.norm(v_rotated) - np.linalg.norm(v)) < 1e-10

    def test_90_degree_rotation(self):
        # 90 degrees around z-axis: x -> y
        q = quat.from_euler(0, 0, np.pi / 2)
        v = np.array([1.0, 0.0, 0.0])
        v_rot = quat.rotate_vector(q, v)
        np.testing.assert_allclose(v_rot, [0.0, 1.0, 0.0], atol=1e-10)


class TestEulerConversion:
    def test_roundtrip(self):
        roll, pitch, yaw = 0.1, -0.2, 0.3
        q = quat.from_euler(roll, pitch, yaw)
        euler = quat.to_euler(q)
        np.testing.assert_allclose(euler, [roll, pitch, yaw], atol=1e-10)

    def test_zero_euler_gives_identity(self):
        q = quat.from_euler(0, 0, 0)
        np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-10)


class TestAngularVelocity:
    def test_zero_omega_gives_zero_qdot(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        omega = np.zeros(3)
        qdot = quat.angular_velocity_to_qdot(q, omega)
        np.testing.assert_allclose(qdot, np.zeros(4), atol=1e-10)
