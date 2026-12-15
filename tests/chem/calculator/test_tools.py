# mlchem - cheminformatics library
# Copyright © 2025 as Unilever Global IP Limited

# Redistribution and use in source and binary forms, with or without modification,
# are permitted under the terms of the BSD-3 License, provided that the following conditions are met:

#     1. Redistributions of source code must retain the above copyright
#        notice, this list of conditions and the following disclaimer.
#
#     2. Redistributions in binary form must reproduce the above copyright
#        notice, this list of conditions and the following disclaimer in
#        the documentation and/or other materials provided with the distribution.
#
#     3. Neither the name of the copyright holder nor the names of its
#        contributors may be used to endorse or promote products derived
#        from this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS”
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
# BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
# GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
# STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
# IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# You should have received a copy of the BSD-3 License along with mlchem.
# If not, see https://interoperable-europe.ec.europa.eu/licence/bsd-3-clause-new-or-revised-license .
# It is the responsibility of mlchem users to familiarise themselves with all dependencies and their associated licenses.

import pytest
import numpy as np
import math
from mlchem.chem.calculator.tools import (
    shannon_entropy,
    bernoulli,
    logit_to_proba,
    pairwise_euclidean_distance,
    calc_logD_HH,
    calc_centroid,
    calc_gyration_tensor,
    calc_shape_descriptors_from_gyration_tensor,
    boltzmann_probability
)


def test_shannon_entropy():
    vector = np.array([1, 1, 2, 2, 3, 3])
    result = shannon_entropy(vector)
    assert isinstance(result, float)
    assert result > 0


def test_bernoulli():
    n, k, p = 10, 3, 0.5
    result = bernoulli(n, k, p)
    assert isinstance(result, float)
    assert 0 <= result <= 1


def test_logit_to_proba():
    logit = 0.5
    result = logit_to_proba(logit)
    assert isinstance(result, float)
    assert 0 <= result <= 1


def test_logit_to_proba_extreme_values_finite():
    assert np.isfinite(logit_to_proba(1000.0))
    assert np.isfinite(logit_to_proba(-1000.0))


def test_pairwise_euclidean_distance():
    matrix = np.array([[0, 0], [3, 4], [6, 8]])
    result = pairwise_euclidean_distance(matrix)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 3)
    assert np.allclose(result[0, 1], 5.0)


def test_calc_logD_HH_acid():
    pH, logP, pKa = 7.4, 1.0, 4.75
    behaviour = 'acid'
    result = calc_logD_HH(pH, logP, pKa, behaviour)
    ionised_to_neutral_ratio = 10 ** (pH - pKa)
    expected_fraction = ionised_to_neutral_ratio / (1 + ionised_to_neutral_ratio)
    expected_logD = logP - math.log10(1 + ionised_to_neutral_ratio)

    assert result == pytest.approx(
        (ionised_to_neutral_ratio, expected_fraction, expected_logD)
    )


def test_calc_logD_HH_base():
    pH, logP, pKa = 7.4, 1.0, 9.25
    behaviour = 'base'
    result = calc_logD_HH(pH, logP, pKa, behaviour)
    ionised_to_neutral_ratio = 10 ** (pKa - pH)
    expected_fraction = ionised_to_neutral_ratio / (1 + ionised_to_neutral_ratio)
    expected_logD = logP - math.log10(1 + ionised_to_neutral_ratio)

    assert result == pytest.approx(
        (ionised_to_neutral_ratio, expected_fraction, expected_logD)
    )


def test_calc_logD_HH_rejects_unknown_behaviour():
    with pytest.raises(ValueError, match="'behaviour' must be either 'acid' or 'base'"):
        calc_logD_HH(7.4, 1.0, 4.75, 'typo')  # type: ignore[arg-type]


def test_calc_centroid():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    result = calc_centroid(coordinates)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    assert np.allclose(result, [1, 1])


def test_calc_centroid_with_masses():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    masses = [1, 2, 3]
    result = calc_centroid(coordinates, masses)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2,)
    assert np.allclose(result, [1.33333333, 1.33333333])


def test_calc_centroid_zero_total_mass_raises():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    masses = [0, 0, 0]
    with pytest.raises(ValueError):
        calc_centroid(coordinates, masses)


def test_calc_centroid_nan_mass_input():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    masses = [1, np.nan, 3]
    result = calc_centroid(coordinates, masses)
    assert np.isnan(result).all()


def test_calc_gyration_tensor():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    result = calc_gyration_tensor(coordinates)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)


def test_calc_gyration_tensor_with_masses():
    coordinates = np.array([[0, 0], [1, 1], [2, 2]])
    masses = [1, 2, 3]
    result = calc_gyration_tensor(coordinates, masses)
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)


def test_calc_shape_descriptors_from_gyration_tensor():
    gyration_tensor = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    result = calc_shape_descriptors_from_gyration_tensor(gyration_tensor)
    assert isinstance(result, dict)
    assert 'moments_of_inertia' in result
    assert 'principal_axes' in result


def test_boltzmann_probability():
    energy_levels = [0, 1, 2]
    temperature = 300
    result = boltzmann_probability(energy_levels, temperature)
    assert isinstance(result, list)
    assert len(result) == 3
    assert all(isinstance(p, float) for p in result)
    assert np.isclose(sum(result), 1)


def test_boltzmann_probability_invalid_temperature():
    energy_levels = [0, 1, 2]
    temperature = 0
    with pytest.raises(ValueError):
        boltzmann_probability(energy_levels, temperature)


def test_boltzmann_probability_negative_temperature():
    energy_levels = [0, 1, 2]
    with pytest.raises(ValueError):
        boltzmann_probability(energy_levels, -1)


def test_boltzmann_probability_extreme_energy_gap_stays_finite():
    # Previously, a large absolute energy offset (not just a large gap)
    # underflowed math.exp() and spuriously raised 'partition function is
    # zero'. The log-sum-exp stabilisation keeps this well-behaved.
    energy_levels = [1e6, 1e6 + 1]
    result = boltzmann_probability(energy_levels, 1)
    assert all(math.isfinite(p) for p in result)
    assert np.isclose(sum(result), 1)


def test_boltzmann_probability_empty_energy_levels_raises():
    with pytest.raises(ValueError):
        boltzmann_probability([], 300)


if __name__ == "__main__":
    pytest.main()