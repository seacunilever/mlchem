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

from typing import Literal, Iterable, Optional
import numpy as np

# STATISTICS & MATH #


def shannon_entropy(vector: np.ndarray) -> float:
    """
Calculate Shannon entropy of a vector.

This function computes the entropy based on the frequency of unique
elements in the input array.

Parameters
----------
vector : np.ndarray
    Input array for which Shannon entropy is calculated.

Returns
-------
float
    Shannon entropy of the input vector.

Examples
--------
>>> shannon_entropy(np.array([1, 1, 2, 2, 3, 3]))
"""

    from scipy.stats import entropy

    values, counts = np.unique(vector, return_counts=True)
    probabilities = counts / len(vector)
    return entropy(probabilities, base=2)


def bernoulli(n: int, k: int, p: float) -> float:
    """
Calculate the Bernoulli probability of k successes in n trials.

This uses the binomial distribution formula.

Parameters
----------
n : int
    Number of trials.
k : int
    Number of successes.
p : float
    Probability of success on a single trial.

Returns
-------
float
    Bernoulli probability of k successes in n trials.

Examples
--------
>>> bernoulli(10, 3, 0.5)
"""

    import math

    q = 1 - p
    combinations = math.comb(n, k)
    probabilities = (p ** k) * (q ** (n - k))
    return combinations * probabilities


def logit_to_proba(logit: float) -> float:
    """
Convert a logit value to probability.

This applies the logistic (sigmoid) function.

Parameters
----------
logit : float
    Logit value to be converted.

Returns
-------
float
    Corresponding probability.

Examples
--------
>>> logit_to_proba(0)
0.5
"""

    # Numerically stable sigmoid for extreme positive/negative logits.
    if logit >= 0:
        z = np.exp(-logit)
        return 1 / (1 + z)

    z = np.exp(logit)
    return z / (1 + z)


def pairwise_euclidean_distance(matrix: np.ndarray) -> np.ndarray:
    """
Calculate the pairwise Euclidean distances between rows of a matrix.

Uses SciPy's `pdist` and `squareform` functions.

Parameters
----------
matrix : np.ndarray
    Input 2D array of shape (N, D) where N is the number of points.

Returns
-------
np.ndarray
    2D array of pairwise Euclidean distances.

Examples
--------
>>> pairwise_euclidean_distance(np.array([[0, 0], [1, 0], [0, 1]]))
"""

    from scipy.spatial.distance import pdist, squareform

    return squareform(pdist(matrix, 'euclidean'))


# CHEMISTRY & PHYSICS #


def calc_logD_HH(pH: float, logP: float, pKa: float,
                 behaviour: Literal['acid', 'base']
                 ) -> tuple[float, float, float]:
    """
Calculate the distribution coefficient (logD) at a given pH using
the Henderson-Hasselbalch equation.

Parameters
----------
pH : float
    The pH at which to calculate the distribution coefficient.
logP : float
    The logarithm of the partition coefficient.
pKa : float
    The acid dissociation constant.
behaviour : {'acid', 'base'}
    The behaviour of the molecule.

Returns
-------
tuple[float, float, float]
    A tuple of ``(ionised_to_neutral_ratio, ionised_fraction, logD)``.
    ``ionised_fraction`` ranges from 0 to 1.

Raises
------
ValueError
    If ``behaviour`` is neither ``'acid'`` nor ``'base'``.

Examples
--------
>>> calc_logD_HH(7.4, 3.0, 4.5, 'acid')
"""
    # TODO: move from acid/base dichotomy and use
    # protonated/deprotonated forms instead
    import math

    if behaviour == 'acid':
        ionised_to_neutral_ratio = 10 ** (pH - pKa)
    elif behaviour == 'base':
        ionised_to_neutral_ratio = 10 ** (pKa - pH)
    else:
        raise ValueError(
            "'behaviour' must be either 'acid' or 'base'; "
            f"got {behaviour!r}."
        )

    ionised_fraction = ionised_to_neutral_ratio / (
        ionised_to_neutral_ratio + 1
    )
    logD = logP - math.log10(ionised_to_neutral_ratio + 1)

    return ionised_to_neutral_ratio, ionised_fraction, logD


def calc_centroid(coordinates: np.ndarray,
                  masses: Optional[Iterable] = None) -> np.ndarray:
    """
Calculate the centroid of a set of points, optionally weighted by masses.

Parameters
----------
coordinates : np.ndarray
    A 2D array of shape (N, D) where N is the number of points.
masses : Iterable, optional
    An iterable of length N representing the masses of each point.

Returns
-------
np.ndarray
    The coordinates of the centroid.

Raises
------
ValueError
    If masses are provided and their sum is zero.

Examples
--------
>>> calc_centroid(np.array([[0, 0], [2, 0], [1, 2]]))
"""

    coordinates = np.array(coordinates)
    if masses is None:
        centroid = coordinates.mean(axis=0)
    else:
        masses = np.array(masses)
        total_mass = np.sum(masses)
        if total_mass == 0:
            raise ValueError("Total mass must be non-zero.")
        centroid = np.sum(coordinates.T * masses, axis=1) / total_mass
    return centroid


def calc_gyration_tensor(coordinates: np.ndarray,
                         masses: Optional[Iterable] = None) -> np.ndarray:
    """
Calculate the gyration tensor of a set of coordinates.

Parameters
----------
coordinates : np.ndarray
    A 2D array of shape (N, 3) representing spatial coordinates.
masses : Iterable, optional
    An iterable of length N representing the masses of each point.

Returns
-------
np.ndarray
    The 3x3 gyration tensor.

Examples
--------
>>> calc_gyration_tensor(np.random.rand(5, 3))
"""

    coordinates = np.array(coordinates)

    if masses is None:
        center = coordinates.mean(axis=0)
        normed_points = coordinates - center
        gyration_tensor = np.einsum('ij,ik->jk', normed_points, normed_points)
        gyration_tensor /= len(coordinates)

    else:
        masses = np.array(masses)
        total_mass = np.sum(masses)
        center_of_mass = np.sum(coordinates.T * masses, axis=1) / total_mass
        shifted_coordinates = coordinates - center_of_mass
        gyration_tensor = np.einsum('ij,i,ik->jk', shifted_coordinates,
                                    masses, shifted_coordinates)
        gyration_tensor /= total_mass

    return gyration_tensor


def calc_shape_descriptors_from_gyration_tensor(
        gyration_tensor: np.ndarray) -> dict:
    """
Calculate shape descriptors from a 3x3 gyration tensor.

Parameters
----------
gyration_tensor : np.ndarray
    A 3x3 gyration tensor.

Returns
-------
dict
    Dictionary containing the calculated shape descriptors.

    ``moments_of_inertia`` : numpy.ndarray
        Principal moments of inertia.
    ``principal_axes`` : numpy.ndarray
        Principal axes associated with the moments of inertia.
    ``asphericity`` : float
        Asphericity descriptor.
    ``acylindricity`` : float
        Acylindricity descriptor.
    ``relative_shape_anisotropy`` : float
        Relative shape anisotropy descriptor.

Examples
--------
>>> tensor = calc_gyration_tensor(np.random.rand(5, 3))
>>> calc_shape_descriptors_from_gyration_tensor(tensor)
"""

    if gyration_tensor.shape != (3, 3):
        raise ValueError("Gyration tensor must be a 3x3 matrix.")

    moments, principal_axes = np.linalg.eigh(gyration_tensor)
    total_moments = np.sum(moments)

    asphericity = ((moments[2] - 0.5 * (moments[0] + moments[1])) /
                   total_moments)
    acylindricity = (moments[1] - moments[0]) / total_moments
    relative_shape_anisotropy = (1.5 * (np.sum(moments ** 2) /
                                        (total_moments ** 2)) - 0.5)

    return {
        'moments_of_inertia': moments,
        'principal_axes': principal_axes,
        'asphericity': asphericity,
        'acylindricity': acylindricity,
        'relative_shape_anisotropy': relative_shape_anisotropy,
    }


def boltzmann_probability(energy_levels: Iterable[float],
                          temperature: int | float,
                          energy_unit: Literal[
                              'eV', 'J', 'cal', 'kJ',
                              'kcal', 'kJ/mol', 'kcal/mol',
                              ] = 'kcal/mol') -> list[float]:
    """
Calculate the Boltzmann probability for a set of energy levels
at a given temperature.

Parameters
----------
energy_levels : Iterable[float]
    A list or array of energy levels.
temperature : float or int
    Temperature in Kelvin.
energy_unit : str, optional
    Unit of energy levels. Default is 'kcal/mol'.
    Supported units: 'eV', 'J', 'cal', 'kJ', 'kcal', 'kJ/mol', 'kcal/mol'.

Returns
-------
list[float]
    Boltzmann probabilities for the given energy levels.

Examples
--------
>>> boltzmann_probability([0, 1, 2], 298, 'kcal/mol')

Notes
-----
Exponents are shifted by their maximum (log-sum-exp trick) before calling
`math.exp`, so large absolute energy values cannot overflow/underflow the
computation - only the relative energy gaps affect the result.
"""

    import math

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    energy_levels = list(energy_levels)
    if not energy_levels:
        raise ValueError("'energy_levels' must contain at least one value.")

    # Boltzmann constant in different units
    k_B_values = {
        'eV': 8.617333262145e-5,     # eV/K
        'J': 1.380649e-23,     # J/K
        'cal': 3.2976230e-24,     # cal/K
        'kJ': 1.380649e-26,     # kJ/K
        'kcal': 3.2976230e-27,     # kcal/K
        'kJ/mol': 8.31446261815324e-3,     # kJ/(mol*K)
        'kcal/mol': 1.98720425864083e-3     # kcal/(mol*K)
    }

    # Ensure the provided energy unit is supported
    if energy_unit not in k_B_values:
        raise ValueError(
            f"Unsupported energy unit: {energy_unit}. "
            f"Supported units are: {', '.join(k_B_values.keys())}")

    k_B = k_B_values[energy_unit]

    # Shift exponents by their maximum before exponentiating (log-sum-exp
    # trick) so neither very large nor very negative energies can overflow
    # or underflow math.exp().
    exponents = [-E / (k_B * temperature) for E in energy_levels]
    max_exponent = max(exponents)
    weights = [math.exp(e - max_exponent) for e in exponents]
    partition_function = sum(weights)

    if partition_function == 0:
        raise ValueError(
            "Partition function is zero, check the energy levels and temperature."
        )

    return [w / partition_function for w in weights]
