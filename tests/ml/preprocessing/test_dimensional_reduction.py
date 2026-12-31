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
import pandas as pd
import numpy as np
from mlchem.ml.preprocessing.dimensional_reduction import Compressor

@pytest.fixture
def sample_dataframe():
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.random((30, 6)),
        columns=[f'feature_{i}' for i in range(6)],
    )

@pytest.fixture
def compressor(sample_dataframe):
    return Compressor(dataframe=sample_dataframe)

def test_compress_PCA_variance(compressor):
    compressor.compress_PCA(n_components_or_variance=0.8)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] <= 10

def test_compress_PCA_components(compressor):
    compressor.compress_PCA(n_components_or_variance=3)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 3

def test_compress_TSNE(compressor):
    compressor.compress_TSNE(n_components=2, neighbours_number_or_fraction=5)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2

def test_compress_SE(compressor):
    compressor.compress_SE(n_components=2, neighbours_number_or_fraction=5)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2

def test_compress_UMAP(compressor):
    compressor.compress_UMAP(n_components=2, neighbours_number_or_fraction=5)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2

def test_compress_MDS(compressor):
    compressor.compress_MDS(n_components=2)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2

def test_compress_LLE(compressor):
    compressor.compress_LLE(n_components=2, neighbours_number_or_fraction=5)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2

def test_compress_ISOMAP(compressor):
    compressor.compress_ISOMAP(n_components=2, neighbours_number_or_fraction=5)
    assert hasattr(compressor, 'X_compressed')
    assert hasattr(compressor, 'dataframe_compressed')
    assert compressor.dataframe_compressed.shape[1] == 2


def test_compress_tsne_invalid_float_neighbours_raises(compressor):
    with pytest.raises(ValueError, match='must be between 0 and 1'):
        compressor.compress_TSNE(n_components=2, neighbours_number_or_fraction=1.2)


def test_compress_tsne_invalid_integer_neighbours_raises(compressor):
    with pytest.raises(ValueError, match='must be less than the number of samples'):
        compressor.compress_TSNE(
            n_components=2,
            neighbours_number_or_fraction=len(compressor.dataframe)
        )


def test_compress_se_float_neighbours_path(compressor):
    compressor.compress_SE(n_components=2, neighbours_number_or_fraction=0.3)
    assert compressor.dataframe_compressed.shape[1] == 2


def test_compress_se_uses_override_dataframe_for_fractional_neighbours(sample_dataframe):
    compressor = Compressor(dataframe=sample_dataframe)
    override_df = sample_dataframe.iloc[:10].copy()

    compressor.compress_SE(
        n_components=2,
        neighbours_number_or_fraction=0.3,
        dataframe=override_df,
    )

    assert compressor.n_neighbours == round(0.3 * len(override_df))
    assert compressor.dataframe_compressed.shape[0] == len(override_df)


def test_compress_umap_dict_params_and_custom_dataframe(sample_dataframe):
    compressor = Compressor(dataframe=sample_dataframe.iloc[:20])
    compressor.compress_UMAP(
        dataframe=sample_dataframe,
        dict_params={
            'n_components': 2,
            'n_neighbors': 5,
            'random_state': 1,
            'n_jobs': 1,
        },
    )
    assert compressor.dataframe_compressed.shape == (len(sample_dataframe), 2)


def test_compress_mds_dict_params_path(compressor):
    compressor.compress_MDS(
        dict_params={'n_components': 2, 'random_state': 1, 'init': 'random'}
    )
    assert compressor.dataframe_compressed.shape[1] == 2


@pytest.mark.parametrize(
    ('method_name', 'dict_params'),
    [
        (
            'compress_SE',
            {'n_components': 2, 'n_neighbors': 5, 'n_jobs': 1, 'random_state': 1},
        ),
        (
            'compress_LLE',
            {'n_components': 2, 'n_neighbors': 5, 'n_jobs': 1},
        ),
        (
            'compress_ISOMAP',
            {'n_components': 2, 'n_neighbors': 5, 'n_jobs': 1},
        ),
    ],
)
def test_compressors_accept_dict_params_without_regular_arguments(
    compressor, method_name, dict_params
):
    getattr(compressor, method_name)(dict_params=dict_params)
    assert compressor.dataframe_compressed.shape[1] == 2


@pytest.mark.parametrize(
    'method_name',
    ['compress_SE', 'compress_UMAP', 'compress_MDS', 'compress_LLE', 'compress_ISOMAP'],
)
def test_compressors_require_regular_arguments_without_dict_params(
    compressor, method_name
):
    with pytest.raises(
        ValueError, match='required when dict_params is not provided'
    ):
        getattr(compressor, method_name)()


def test_compress_lle_invalid_float_neighbours_raises(compressor):
    with pytest.raises(ValueError, match='must be between 0 and 1'):
        compressor.compress_LLE(n_components=2, neighbours_number_or_fraction=1.5)


def test_compress_isomap_invalid_float_neighbours_raises(compressor):
    with pytest.raises(ValueError, match='must be an int or float|must be between 0'):
        compressor.compress_ISOMAP(n_components=2, neighbours_number_or_fraction=1.5)


def test_compress_se_invalid_neighbour_type_raises_typeerror(compressor):
    with pytest.raises(TypeError, match='must be an int or float'):
        compressor.compress_SE(n_components=2, neighbours_number_or_fraction='invalid')

if __name__ == "__main__":
    pytest.main()