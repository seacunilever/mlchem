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
from unittest.mock import patch, MagicMock
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from mlchem.ml.modelling.model_interpretation import ShapExplainer
from mlchem.ml.modelling.model_interpretation import DescriptorExplainer
from mlchem.metrics import get_rmse
from sklearn.datasets import make_classification

@pytest.fixture(scope='module')
def sample_data():
    n_features = 10
    X, y = make_classification(60, n_features, n_informative=4, random_state=1)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    return X, y

@pytest.fixture
def shap_explainer_tree(sample_data):
    X, y = sample_data
    estimator = RandomForestClassifier(n_estimators=20, random_state=1)
    estimator.fit(X, y)
    explainer = ShapExplainer(estimator=estimator, data=X, y=y, is_tree=True)
    explainer.explain()
    return explainer

@pytest.fixture
def shap_explainer_notree(sample_data):
    X, y = sample_data
    estimator = LogisticRegression(max_iter=250, random_state=1)
    estimator.fit(X, y)
    explainer = ShapExplainer(estimator=estimator, data=X, y=y, is_tree=False)
    explainer.explain()
    return explainer


def test_shap_explainer_explain_tree(shap_explainer_tree):
    assert hasattr(shap_explainer_tree, 'explainer')
    assert hasattr(shap_explainer_tree, 'base_values')
    assert hasattr(shap_explainer_tree, 'shap_values')

def test_shap_explainer_explain_notree(shap_explainer_notree):
    assert hasattr(shap_explainer_notree, 'explainer')
    assert hasattr(shap_explainer_notree, 'base_values')
    assert hasattr(shap_explainer_notree, 'shap_values')

def test_shap_explainer_notree_separates_background_and_foreground(sample_data):
    X, y = sample_data
    estimator = LogisticRegression(max_iter=250, random_state=1)
    estimator.fit(X, y)
    background = X.iloc[:20]
    foreground = X.iloc[20:30]

    explainer = ShapExplainer(
        estimator=estimator,
        data=foreground,
        y=y[20:30],
        background_data=background,
    )
    explainer.explain()

    assert explainer.data.index.equals(foreground.index)
    assert np.array_equal(explainer.explainer.masker.data, background.to_numpy())
    assert explainer.shap_values.shape[0] == len(foreground)

def test_shap_explainer_tree_separates_background_and_foreground(sample_data):
    X, y = sample_data
    estimator = RandomForestClassifier(n_estimators=20, random_state=1)
    estimator.fit(X, y)
    background = X.iloc[:20]
    foreground = X.iloc[20:30]

    explainer = ShapExplainer(
        estimator=estimator,
        data=foreground,
        y=y[20:30],
        is_tree=True,
        background_data=background,
    )
    explainer.explain()

    assert explainer.data.index.equals(foreground.index)
    assert np.array_equal(explainer.explainer.data, background.to_numpy())
    assert explainer.shap_values.shape[0] == len(foreground)


@pytest.mark.parametrize(
    ('is_tree', 'max_samples', 'expected_rows'),
    [
        (False, 5, 5),
        (True, 5, 5),
        (False, None, 12),
        (True, None, 12),
    ],
)
def test_shap_explainer_caps_effective_background_rows(
    is_tree,
    max_samples,
    expected_rows,
):
    X = pd.DataFrame({
        'feature_0': np.linspace(-2, 2, 20),
        'feature_1': np.cos(np.linspace(-2, 2, 20)),
    })
    y = np.array([0, 1] * 10)
    if is_tree:
        estimator = RandomForestClassifier(n_estimators=3, random_state=0)
    else:
        estimator = LogisticRegression(max_iter=250, random_state=0)
    estimator.fit(X, y)

    explainer = ShapExplainer(
        estimator=estimator,
        data=X.iloc[12:16],
        y=y[12:16],
        is_tree=is_tree,
        max_samples=max_samples,
        background_data=X.iloc[:12],
    )
    explainer.explain()

    masker = explainer.explainer.masker
    assert masker.data.shape[0] == expected_rows
    assert masker.max_samples == expected_rows
    assert explainer.explainer_type == (
        'TreeExplainer' if is_tree else 'PermutationExplainer'
    )
    assert explainer.output_scale == (
        'raw_model_output'
        if is_tree
        else 'positive_class_probability'
    )
    if is_tree:
        assert explainer.explainer.data.shape[0] == expected_rows


@pytest.mark.parametrize('is_tree', [False, True])
def test_shap_explainer_background_sampling_is_deterministic(is_tree):
    X = pd.DataFrame({
        'feature_0': np.linspace(-2, 2, 20),
        'feature_1': np.sin(np.linspace(-2, 2, 20)),
    })
    y = np.array([0, 1] * 10)
    if is_tree:
        estimator = RandomForestClassifier(n_estimators=3, random_state=0)
    else:
        estimator = LogisticRegression(max_iter=250, random_state=0)
    estimator.fit(X, y)
    explainers = [
        ShapExplainer(
            estimator=estimator,
            data=X.iloc[12:16],
            y=y[12:16],
            is_tree=is_tree,
            max_samples=5,
            background_data=X.iloc[:12],
        )
        for _ in range(2)
    ]

    for explainer in explainers:
        explainer.explain()

    assert np.array_equal(
        explainers[0].explainer.masker.data,
        explainers[1].explainer.masker.data,
    )


@pytest.mark.parametrize('max_samples', [0, -1, 1.5, True])
def test_shap_explainer_rejects_invalid_max_samples(max_samples):
    X = pd.DataFrame({'feature_0': [0.0, 1.0]})

    with pytest.raises(ValueError, match='positive integer or None'):
        ShapExplainer(
            estimator=object(),
            data=X,
            y=[0, 1],
            max_samples=max_samples,
        )


def test_shap_explainer_falls_back_for_shap_categorical_error(
    monkeypatch,
):
    import shap

    X = pd.DataFrame({
        'feature_0': np.linspace(-2, 2, 20),
        'feature_1': np.cos(np.linspace(-2, 2, 20)),
    })
    y = np.array([0, 1] * 10)
    estimator = RandomForestClassifier(n_estimators=3, random_state=0)
    estimator.fit(X, y)
    explainer = ShapExplainer(
        estimator=estimator,
        data=X.iloc[12:16],
        y=y[12:16],
        is_tree=True,
        max_samples=5,
        background_data=X.iloc[:12],
    )

    def unsupported_categorical_splits(*args, **kwargs):
        raise NotImplementedError(
            'Categorical split is not yet supported. You can still use '
            'TreeExplainer with `feature_perturbation=tree_path_dependent`.'
        )

    monkeypatch.setattr(
        shap,
        'TreeExplainer',
        unsupported_categorical_splits,
    )
    with pytest.warns(UserWarning, match='categorical splits.*PermutationExplainer'):
        explainer.explain()

    assert explainer.is_tree is True
    assert explainer.explainer_type == 'PermutationExplainer'
    assert explainer.output_scale == 'positive_class_probability'
    assert explainer.explainer.masker.data.shape[0] == 5

    with patch('shap.initjs'), patch('shap.decision_plot') as mock_decision_plot:
        explainer.decision_plot(0.0, 1.0)
    assert mock_decision_plot.call_args.kwargs['link'] == 'identity'


def test_shap_explainer_reraises_unrelated_tree_errors(monkeypatch):
    import shap

    X = pd.DataFrame({
        'feature_0': np.linspace(-2, 2, 20),
        'feature_1': np.cos(np.linspace(-2, 2, 20)),
    })
    y = np.array([0, 1] * 10)
    estimator = RandomForestClassifier(n_estimators=3, random_state=0)
    estimator.fit(X, y)
    explainer = ShapExplainer(
        estimator=estimator,
        data=X.iloc[12:16],
        y=y[12:16],
        is_tree=True,
        background_data=X.iloc[:12],
    )

    def unrelated_tree_error(*args, **kwargs):
        raise TypeError('unrelated tree explainer error')

    monkeypatch.setattr(shap, 'TreeExplainer', unrelated_tree_error)
    with pytest.raises(TypeError, match='unrelated tree explainer error'):
        explainer.explain()


def test_shap_explainer_falls_back_for_native_categorical_xgboost():
    from xgboost import XGBClassifier

    X = pd.DataFrame({
        'color': pd.Categorical(
            ['red', 'blue'] * 12,
            categories=['blue', 'red'],
        ),
        'size': np.tile([0.0, 1.0], 12),
    })
    y = (X['color'] == 'red').astype(int).to_numpy()
    estimator = XGBClassifier(
        enable_categorical=True,
        tree_method='hist',
        n_estimators=3,
        max_depth=3,
        n_jobs=1,
        eval_metric='logloss',
        random_state=0,
    )
    estimator.fit(X, y)
    background = X.iloc[:8]
    foreground = X.iloc[8:12]
    explainer = ShapExplainer(
        estimator=estimator,
        data=foreground,
        y=y[8:12],
        is_tree=True,
        max_samples=4,
        background_data=background,
    )

    with pytest.warns(UserWarning, match='categorical splits.*PermutationExplainer'):
        explainer.explain()

    assert explainer.is_tree is True
    assert explainer.explainer_type == 'PermutationExplainer'
    assert explainer.output_scale == 'positive_class_probability'
    assert explainer.explainer.masker.data.shape[0] == 4
    assert explainer.shap_values.shape == (len(foreground), X.shape[1])
    assert np.array_equal(
        explainer.shap_explanation_object.data,
        foreground.to_numpy(),
    )
    with patch('shap.initjs'), patch('shap.waterfall_plot') as mock_waterfall:
        explainer.waterfall_plot(0)
    mock_waterfall.assert_called_once()
    plotted_explanation = mock_waterfall.call_args.args[0]
    assert np.array_equal(
        plotted_explanation.data,
        explainer.shap_explanation_object[0].data,
    )


def test_shap_explainer_tree_load(shap_explainer_tree):
    rng = np.random.default_rng(0)
    base_values = rng.random(100)
    shap_values = rng.random((100, 10))
    shap_explainer_tree.load(base_values, shap_values)
    assert np.array_equal(shap_explainer_tree.base_values, base_values)
    assert np.array_equal(shap_explainer_tree.shap_values, shap_values)

def test_shap_explainer_notree_load(shap_explainer_notree):
    rng = np.random.default_rng(1)
    base_values = rng.random(100)
    shap_values = rng.random((100, 10))
    shap_explainer_notree.load(base_values, shap_values)
    assert np.array_equal(shap_explainer_notree.base_values, base_values)
    assert np.array_equal(shap_explainer_notree.shap_values, shap_values)

@patch('joblib.dump')
def test_shap_tree_explainer_save(mock_dump, shap_explainer_tree, tmp_path):
    output_dir = tmp_path / 'tree'
    shap_explainer_tree.save(path=str(output_dir), filename='test_filename')
    assert output_dir.is_dir()
    assert mock_dump.call_count == 2

@patch('joblib.dump')
def test_shap_notree_explainer_save(mock_dump, shap_explainer_notree, tmp_path):
    output_dir = tmp_path / 'notree'
    shap_explainer_notree.save(path=str(output_dir), filename='test_filename')
    assert output_dir.is_dir()
    assert mock_dump.call_count == 2

@patch('shap.initjs')
@patch('shap.force_plot')
def test_shap_explainer_treeforce_plot(mock_force_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.force_plot()
    mock_initjs.assert_called_once()
    mock_force_plot.assert_called()

@patch('shap.initjs')
@patch('shap.force_plot')
def test_shap_explainer_notree_force_plot(mock_force_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.force_plot()
    mock_initjs.assert_called_once()
    mock_force_plot.assert_called()

@patch('shap.initjs')
@patch('shap.force_plot')
def test_shap_explainer_tree_force_plot_single(mock_force_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.force_plot_single(i=0)
    mock_initjs.assert_called_once()
    mock_force_plot.assert_called()

@patch('shap.initjs')
@patch('shap.force_plot')
def test_shap_explainer_notree_force_plot_single(mock_force_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.force_plot_single(i=0)
    mock_initjs.assert_called_once()
    mock_force_plot.assert_called()

@patch('shap.initjs')
@patch('shap.dependence_plot')
def test_shap_explainer_tree_dependence_plot(mock_dependence_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.dependence_plot(column=0)
    mock_initjs.assert_called_once()
    mock_dependence_plot.assert_called()

@patch('shap.initjs')
@patch('shap.dependence_plot')
def test_shap_explainer_notree_dependence_plot(mock_dependence_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.dependence_plot(column=0)
    mock_initjs.assert_called_once()
    mock_dependence_plot.assert_called()

@patch('shap.initjs')
@patch('shap.summary_plot')
def test_shap_explainer_tree_summary_plot(mock_summary_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.summary_plot(plot_type='dot')
    mock_initjs.assert_called_once()
    mock_summary_plot.assert_called()


@patch('shap.initjs')
def test_shap_explainer_tree_summary_plot_rejects_invalid_layout(mock_initjs, sample_data):
    X, y = sample_data
    estimator = RandomForestClassifier(n_estimators=20, random_state=1)
    estimator.fit(X, y)

    explainer = ShapExplainer(estimator=estimator, data=X, y=y, is_tree=True)
    explainer.shap_values = np.array([1.0, 2.0, 3.0])  # 1D unsupported layout

    with pytest.raises(TypeError, match='Unsupported SHAP layout'):
        explainer.summary_plot(plot_type='dot')
    mock_initjs.assert_called_once()

@patch('shap.initjs')
@patch('shap.summary_plot')
def test_shap_explainer_notree_summary_plot(mock_summary_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.summary_plot(plot_type='dot')
    mock_initjs.assert_called_once()
    mock_summary_plot.assert_called()

@patch('shap.initjs')
@patch('shap.waterfall_plot')
def test_shap_explainer_tree_waterfall_plot(mock_waterfall_plot, mock_initjs, shap_explainer_tree):
    with pytest.raises(ValueError, match='Waterfall plot not available for TreeExplainer results.'):
        shap_explainer_tree.waterfall_plot(i=0)

@patch('shap.initjs')
@patch('shap.waterfall_plot')
def test_shap_explainer_notree_waterfall_plot(mock_waterfall_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.waterfall_plot(i=0)
    mock_initjs.assert_called_once()
    mock_waterfall_plot.assert_called()

@patch('shap.initjs')
@patch('shap.summary_plot')
def test_shap_explainer_tree_bar_plot(mock_summary_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.bar_plot()
    mock_initjs.assert_called_once()
    mock_summary_plot.assert_called()

@patch('shap.initjs')
@patch('shap.plots.bar')
def test_shap_explainer_notree_bar_plot(mock_bar_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.bar_plot()
    mock_initjs.assert_called_once()
    mock_bar_plot.assert_called()

@patch('shap.initjs')
@patch('shap.plots.heatmap')
def test_shap_explainer_tree_heatmap(mock_heatmap, mock_initjs, shap_explainer_tree):
    with pytest.raises(ValueError, match='Heatmap plot not available for TreeExplainer results.'):
        shap_explainer_tree.heatmap()

@patch('shap.initjs')
@patch('shap.plots.heatmap')
def test_shap_explainer_notree_heatmap(mock_heatmap, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.heatmap()
    mock_initjs.assert_called_once()
    mock_heatmap.assert_called()


@patch('shap.initjs')
@patch('matplotlib.pyplot.show')
def test_shap_explainer_tree_feature_importance(mock_show, mock_initjs, shap_explainer_tree):
    if str(shap_explainer_tree.estimator).startswith('XGB'):
        feature_importance_df = shap_explainer_tree.feature_importance()
        mock_initjs.assert_called_once()
        mock_show.assert_called()
        assert isinstance(feature_importance_df, pd.DataFrame)
        assert 'W' in feature_importance_df.columns
        assert 'correlation' in feature_importance_df.columns
        assert 'overall_impact' in feature_importance_df.columns
        assert len(feature_importance_df) == shap_explainer_tree.data.shape[1]
    else:
        with pytest.raises(
            ValueError):
            shap_explainer_tree.feature_importance()
            mock_initjs.assert_called_once()
            mock_show.assert_called()

@patch('shap.initjs')
@patch('matplotlib.pyplot.show')
def test_shap_explainer_notree_feature_importance(mock_show, mock_initjs, shap_explainer_notree):
    feature_importance_df = shap_explainer_notree.feature_importance()
    mock_initjs.assert_called_once()
    mock_show.assert_called()
    assert isinstance(feature_importance_df, pd.DataFrame)
    assert 'W' in feature_importance_df.columns
    assert 'correlation' in feature_importance_df.columns
    assert 'overall_impact' in feature_importance_df.columns
    assert len(feature_importance_df) == shap_explainer_notree.data.shape[1]


@patch('shap.initjs')
@patch('shap.decision_plot')
def test_shap_explainer_tree_decision_plot(mock_decision_plot, mock_initjs, shap_explainer_tree):
    shap_explainer_tree.decision_plot(interval_lower=0.2, interval_upper=0.8)
    mock_initjs.assert_called_once()
    mock_decision_plot.assert_called()

@patch('shap.initjs')
@patch('shap.decision_plot')
def test_shap_explainer_notree_decision_plot(mock_decision_plot, mock_initjs, shap_explainer_notree):
    shap_explainer_notree.decision_plot(interval_lower=0.2, interval_upper=0.8)
    mock_initjs.assert_called_once()
    mock_decision_plot.assert_called()


@patch('shap.initjs')
def test_shap_explainer_decision_plot_warns_when_interval_has_no_samples(mock_initjs, sample_data):
    X, y = sample_data
    estimator = LogisticRegression(max_iter=250, random_state=1)
    estimator.fit(X, y)

    explainer = ShapExplainer(estimator=estimator, data=X, y=y, is_tree=False)
    explainer.base_values = np.zeros(len(X))
    explainer.shap_values = np.zeros((len(X), X.shape[1]))

    with pytest.warns(RuntimeWarning, match='No samples found in interval'):
        result = explainer.decision_plot(interval_lower=2.0, interval_upper=3.0)
    assert result is None
    mock_initjs.assert_called_once()


@patch('shap.initjs')
def test_shap_explainer_decision_plot_raises_runtime_error_without_predict_proba(mock_initjs, sample_data):
    X, y = sample_data

    class BadEstimator:
        def predict(self, data):
            return np.zeros(len(data), dtype=int)

    explainer = ShapExplainer(estimator=BadEstimator(), data=X, y=y, is_tree=False)
    explainer.base_values = np.zeros(len(X))
    explainer.shap_values = np.zeros((len(X), X.shape[1]))

    with pytest.raises(RuntimeError, match='Could not compute predictions for decision_plot'):
        explainer.decision_plot(interval_lower=0.2, interval_upper=0.8)
    mock_initjs.assert_called_once()


@patch('shap.initjs')
@patch('shap.decision_plot')
def test_shap_explainer_decision_plot_accepts_3d_shap_layout(mock_decision_plot, mock_initjs, sample_data):
    X, y = sample_data
    estimator = LogisticRegression(max_iter=250, random_state=1)
    estimator.fit(X, y)

    explainer = ShapExplainer(estimator=estimator, data=X, y=y, is_tree=False)
    n_samples, n_features = X.shape
    explainer.base_values = np.array([0.1, 0.2])
    explainer.shap_values = np.random.default_rng(2).random(
        (n_samples, n_features, 2)
    )

    explainer.decision_plot(interval_lower=0.2, interval_upper=0.8)
    mock_initjs.assert_called_once()
    mock_decision_plot.assert_called_once()


@pytest.fixture
def sample_data_descriptor_explainer():
    rng = np.random.default_rng(1)
    columns = [f'feature_{i}' for i in range(6)]
    X_train = pd.DataFrame(rng.normal(size=(40, 6)), columns=columns)
    X_test = pd.DataFrame(rng.normal(size=(20, 6)), columns=columns)
    y_train = pd.DataFrame(
        3 * X_train['feature_0'] - 2 * X_train['feature_1']
        + rng.normal(scale=0.2, size=len(X_train)),
        columns=['target'],
    )
    y_test = pd.DataFrame(
        3 * X_test['feature_0'] - 2 * X_test['feature_1']
        + rng.normal(scale=0.2, size=len(X_test)),
        columns=['target'],
    )
    return X_train, y_train, X_test, y_test

@pytest.fixture
def descriptor_explainer(sample_data_descriptor_explainer):
    X_train, y_train, X_test, y_test = sample_data_descriptor_explainer
    estimator = LinearRegression()
    metric = get_rmse
    return DescriptorExplainer(df_train=X_train, df_test=X_test, target_train=y_train,
                               target_test=y_test, estimator=estimator, metric=metric,
                               logic='lower')

@pytest.fixture
def stage_1_fitted_explainer(descriptor_explainer):
    descriptor_explainer.fit_stage_1(cv_iter=2)
    return descriptor_explainer


def test_descriptor_explainer_fit_stage_1(stage_1_fitted_explainer):
    assert hasattr(stage_1_fitted_explainer, 'df_results_stage_1')
    assert not stage_1_fitted_explainer.df_results_stage_1.empty, "Stage 1 results are empty"

def test_descriptor_explainer_fit_stage_2(stage_1_fitted_explainer):
    assert not stage_1_fitted_explainer.df_results_stage_1.empty, "Stage 1 results are empty"
    stage_1_fitted_explainer.fit_stage_2(top_n_subsets=4, cv_iter=2)
    assert hasattr(stage_1_fitted_explainer, 'df_results_stage_2')
    assert not stage_1_fitted_explainer.df_results_stage_2.empty, "Stage 2 results are empty"

@patch('matplotlib.pyplot.show')
def test_descriptor_explainer_display(mock_show, stage_1_fitted_explainer):
    assert not stage_1_fitted_explainer.df_results_stage_1.empty, "Stage 1 results are empty"
    stage_1_fitted_explainer.fit_stage_2(top_n_subsets=4, cv_iter=2)
    assert not stage_1_fitted_explainer.df_results_stage_2.empty, "Stage 2 results are empty"
    # Ensure the best_features attribute is set correctly
    subset_index = 0
    stage_1_fitted_explainer.best_features = list(stage_1_fitted_explainer.df_results_stage_2.feature_subsets)[subset_index]
    # Mock the estimator's predict method to return a numpy array
    mock_predict = MagicMock(
        return_value=np.random.default_rng(3).random(
            len(stage_1_fitted_explainer.target_train)
        )
    )
    stage_1_fitted_explainer.estimator.predict = mock_predict
    
    # Call the display method and check for the plot call
    stage_1_fitted_explainer.display(subset_index=subset_index)
    
    mock_show.assert_called_once()