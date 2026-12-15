import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.stats as stats
from statsmodels.nonparametric.smoothers_lowess import lowess as statsmodels_lowess
from pandas.core.frame import DataFrame
from pytest import approx

sys.path.append(str(Path(__file__).parent.resolve()))

from daspi import Specification, SpecLimits, load_dataset
from daspi.constants import DEFAULT, DIST
from daspi.statistics.estimation import *

source = Path(__file__).parent/'data'
KW_READ: dict[str, Any] = dict(sep=';', index_col=0)

df_dist10: DataFrame = pd.read_csv(
    source/'dists_10-samples.csv', skiprows=1, nrows=10, **KW_READ)
df_valid10: DataFrame = pd.read_csv(
    source/'dists_10-samples.csv', skiprows=14, **KW_READ)
df_dist25: DataFrame = pd.read_csv(
    source/'dists_25-samples.csv', skiprows=1, nrows=25, **KW_READ)
df_valid25: DataFrame = pd.read_csv(
    source/'dists_25-samples.csv', skiprows=29, **KW_READ)


class TestMeasurementUncertainty:
    """Test the MeasurementUncertainty class."""
    
    def test_initialization_with_standard(self) -> None:
        """Test initialization with standard uncertainty."""
        uncertainty = MeasurementUncertainty(standard=0.05)
        assert uncertainty.standard == 0.05
        assert uncertainty.expanded == 0.1  # Default k=2
        assert uncertainty.error_limit == approx(0.086602, rel=1e-5)  # √3 * standard

    def test_initialization_with_error_limit(self) -> None:
        """Test initialization with error limit."""
        uncertainty = MeasurementUncertainty(error_limit=0.1)
        assert uncertainty.standard == approx(0.057735, rel=1e-5)  # √3 ≈ 1.732
        assert uncertainty.expanded == approx(0.11547, rel=1e-5)  # Default k=2
        assert uncertainty.k == 2

    def test_initialization_with_expanded(self) -> None:
        """Test initialization with expanded uncertainty."""
        uncertainty = MeasurementUncertainty(expanded=0.2)
        assert uncertainty.standard == approx(0.1, rel=1e-5) # Default k=2
        assert uncertainty.expanded == 0.2
        assert uncertainty.error_limit == approx(0.173205, rel=1e-5)  # √3 * standard

    def test_initialization_with_invalid_distribution(self) -> None:
        """Test initialization with invalid distribution."""
        with pytest.raises(AssertionError):
            MeasurementUncertainty(distribution='invalid') # type: ignore

    def test_initialization_with_confidence_level(self) -> None:
        """Test initialization with confidence level."""
        uncertainty = MeasurementUncertainty(standard=0.05, confidence_level=0.99)
        assert uncertainty.confidence_level == 0.99
    
    def test_with_zero_standard(self) -> None:
        """Test initialization with zero standard uncertainty."""
        u_0 = MeasurementUncertainty(standard=0.0)
        u_1 = MeasurementUncertainty(standard=0.1)
        assert u_0.standard == 0
        assert u_0.expanded == 0
        assert u_0.error_limit == 0

        u_tot = u_0.combine_with(u_1)
        assert u_tot.standard == u_1.standard
        assert u_tot.expanded == u_1.expanded
        assert u_tot.error_limit == u_1.error_limit

    def test_relative_uncertainty(self) -> None:
        """Test calculation of relative uncertainty."""
        uncertainty = MeasurementUncertainty(standard=0.1)
        relative = uncertainty.relative(1.0)
        assert relative == 10.0

    def test_combine_with_rss(self) -> None:
        """Test combining uncertainties using root sum of squares."""
        u1 = MeasurementUncertainty(standard=0.1)
        u2 = MeasurementUncertainty(standard=0.2)
        combined = u1.combine_with(u2)
        assert combined.standard == approx(0.223607, rel=1e-5)  # √(0.1² + 0.2²)

    def test_combine_with_linear(self) -> None:
        """Test combining uncertainties using linear addition."""
        u1 = MeasurementUncertainty(standard=0.1)
        u2 = MeasurementUncertainty(standard=0.2)
        combined = u1.combine_with(u2, method='linear')
        assert combined.standard == approx(0.3)

    def test_multiplication(self) -> None:
        """Test multiplication of uncertainty."""
        uncertainty = MeasurementUncertainty(standard=0.1)
        result = uncertainty * 2
        assert result.standard == 0.2

    def test_equality(self) -> None:
        """Test equality comparison."""
        u1 = MeasurementUncertainty(standard=0.1)
        u2 = MeasurementUncertainty(standard=0.1)
        u3 = MeasurementUncertainty(standard=0.2)
        assert u1 == u2
        assert u1 != u3
        assert u2 <= u1
        assert u1 >= u2
        assert u3 > u1
        assert u2 < u3
        assert not u3 < u2
        assert not u1 > u3

    def test_summary(self) -> None:
        """Test summary method."""
        uncertainty = MeasurementUncertainty(standard=0.1)
        summary = uncertainty.summary()
        assert summary['standard'] == 0.1
        assert summary['expanded'] == 0.2  # Default k=2
        assert summary['error_limit'] == approx(0.173205, rel=1e-5)  # √3 * standard
        assert summary['distribution'] == 'rectangular'


class TestDistributionEstimator:

    # source data contains 8 decimal places
    rel_curve: float = 1e-7
    estimate: DistributionEstimator = DistributionEstimator(df_dist10['rayleigh'])
    
    @pytest.fixture
    def sample_estimator(self) -> DistributionEstimator:
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        return DistributionEstimator(data)
    
    def test_data_filtered(self) -> None:
        N = 10
        N_nan = 2
        data = np.concatenate((np.random.randn(N-2), N_nan*[np.nan], [.1, -.1]))
        estimate = DistributionEstimator(data)
        assert len(estimate.samples) == N + N_nan
        assert estimate._filtered.empty
        assert len(estimate.filtered) == N
        assert not estimate._filtered.empty
        assert not any(np.isnan(estimate.filtered))

    def test_excess(self) -> None:
        rel = self.rel_curve

        for dist in df_dist10.columns:
            estimate = DistributionEstimator(df_dist10[dist])
            excess = estimate.excess
            assert excess == approx(df_valid10[dist]['excess'], rel=rel)
        
        for dist in df_dist10.columns:
            estimate = DistributionEstimator(df_dist25[dist])
            excess = estimate.excess
            assert excess == approx(df_valid25[dist]['excess'], rel=rel)

    def test_skew(self) -> None:
        rel = self.rel_curve

        for dist in df_dist10.columns:
            estimate = DistributionEstimator(df_dist10[dist])
            skew = estimate.skew
            assert skew == approx(df_valid10[dist]['skew'], rel=rel)
        
        for dist in df_dist10.columns:
            estimate = DistributionEstimator(df_dist25[dist])
            skew = estimate.skew
            assert skew == approx(df_valid25[dist]['skew'], rel=rel)

    def test_follows_norm_curve(self) -> None:
        estimate = DistributionEstimator(df_dist25['norm'])
        assert estimate.follows_norm_curve()
        
        estimate = DistributionEstimator(df_dist25['chi2'])
        assert not estimate.follows_norm_curve()
        
        estimate = DistributionEstimator(df_dist25['foldnorm'])
        assert not estimate.follows_norm_curve()
        
        estimate = DistributionEstimator(df_dist25['weibull_min'])
        assert not estimate.follows_norm_curve()
        
        estimate = DistributionEstimator(df_dist25['gamma'])
        assert not estimate.follows_norm_curve()
        
        estimate = DistributionEstimator(df_dist25['wald'])
        assert not estimate.follows_norm_curve()

        estimate = DistributionEstimator(df_dist25['expon'])
        assert not estimate.follows_norm_curve()

    def test_stable_variance(self) -> None:
        assert self.estimate.stable_variance()

        data = list(df_dist25['logistic']) + list(df_dist25['expon'])
        estimate = DistributionEstimator(data)
        assert not estimate.stable_variance(n_sections=2)

    def test_fit_distribution(self) -> None:
        estimate = DistributionEstimator(df_dist25['expon'])
        assert estimate._dist is None
        assert estimate._shape_params is None
        assert estimate._p_ks is None
       
        estimate.distribution()
        assert estimate.dist.name != 'norm'
        assert estimate.p_ks > 0.005
        assert estimate.shape_params is not None
        
        estimate = DistributionEstimator(df_dist25['norm'])
        estimate.distribution()
        assert estimate.p_ks > 0.005
        assert estimate.dist.name != 'expon'

    def test_describe_basic(self, sample_estimator: DistributionEstimator) -> None:
        result = sample_estimator.describe()
        assert 'n_samples' in result.index
        assert 'n_missing' in result.index
        assert 'dist_name' in result.index
        assert 'p_ks' in result.index
        assert 'p_ad' in result.index
        assert 'excess' in result.index
        assert 'p_excess' in result.index
        assert 'skew' in result.index
        assert 'p_skew' in result.index
        assert 'ss' in result.index
        assert 'aic' in result.index
        assert 'bic' in result.index

    def test_describe_with_exclude(self, sample_estimator: DistributionEstimator) -> None:
        result = sample_estimator.describe(exclude=('ss', 'aic', 'bic'))
        assert 'n_samples' in result.index
        assert 'n_missing' in result.index
        assert 'dist_name' in result.index
        assert 'p_ks' in result.index
        assert 'p_ad' in result.index
        assert 'excess' in result.index
        assert 'p_excess' in result.index
        assert 'skew' in result.index
        assert 'p_skew' in result.index
        assert 'ss' not in result.index
        assert 'aic' not in result.index
        assert 'bic' not in result.index

    def test_describe_with_empty_exclude(self, sample_estimator: DistributionEstimator) -> None:
        result = sample_estimator.describe(exclude=())
        attrs = sample_estimator.attrs_describe
        assert all(a in result.index for a in attrs)

    def test_describe_with_nan_values(self) -> None:
        data = [1.0, np.nan, 3.0, 4.0, np.nan]
        estimator = DistributionEstimator(data)
        result = estimator.describe()
        assert estimator.n_missing == 2
        assert estimator.n_samples == 5
        assert estimator.n_filtered == 3
        assert not any(pd.isna(result.loc[['excess', 'skew']]))
        assert len(result) == len(estimator.attrs_describe)

    def test_nan_policy_warn(self) -> None:
        data = [1.0, np.nan, 3.0, 4.0, np.nan]
        with pytest.warns(UserWarning):
            estimator = DistributionEstimator(data)
        assert estimator.nan_policy == 'omit'

        with pytest.warns(UserWarning):
            estimator = DistributionEstimator(data, nan_policy='propagate')
        assert estimator.nan_policy == 'propagate'

    def test_nan_policy_raise(self) -> None:
        data = [1.0, np.nan, 3.0, 4.0, np.nan]
        with pytest.raises(ValueError):
            DistributionEstimator(data, nan_policy='raise')


class TestLocationDispersionEstimator:

    # source data contains 8 decimal places
    rel_curve: float = 1e-7
    estimate: LocationDispersionEstimator = LocationDispersionEstimator(df_dist10['rayleigh'])
    
    @pytest.fixture
    def sample_estimator(self) -> LocationDispersionEstimator:
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        return LocationDispersionEstimator(data)
    
    def test_data_filtered(self) -> None:
        N = 10
        N_nan = 2
        data = np.concatenate((np.random.randn(N-2), N_nan*[np.nan], [.1, -.1]))
        estimate = LocationDispersionEstimator(data)
        assert len(estimate.samples) == N + N_nan
        assert estimate._filtered.empty
        assert len(estimate.filtered) == N
        assert not estimate._filtered.empty
        assert not any(np.isnan(estimate.filtered))

    def test_min(self) -> None:
        assert self.estimate._min is None
        assert self.estimate.min == approx(np.min(self.estimate.filtered))
        assert self.estimate._min is not None

    def test_max(self) -> None:
        assert self.estimate._max is None
        assert self.estimate.max == approx(np.max(self.estimate.filtered))
        assert self.estimate._max is not None

    def test_mean(self) -> None:
        assert self.estimate._mean is None
        assert self.estimate.mean == approx(np.mean(self.estimate.filtered))
        assert self.estimate._mean is not None

    def test_median(self) -> None:
        assert self.estimate._median is None
        assert self.estimate.median == approx(np.median(self.estimate.filtered))
        assert self.estimate._median is not None

    def test_std(self) -> None:
        assert self.estimate._std is None
         # do not remove ddof=1, numpy uses ddof=0 as default!
        assert self.estimate.std == approx(np.std(self.estimate.filtered, ddof=1))
        assert self.estimate._std is not None

    def test_describe_basic(self, sample_estimator: LocationDispersionEstimator) -> None:
        result = sample_estimator.describe()
        assert 'min' in result.index
        assert 'max' in result.index
        assert 'mean' in result.index
        assert 'median' in result.index
        assert 'std' in result.index

    def test_describe_with_exclude(self, sample_estimator: LocationDispersionEstimator) -> None:
        result = sample_estimator.describe(exclude=('mean', 'median'))
        assert 'mean' not in result.index
        assert 'median' not in result.index
        assert 'min' in result.index
        assert 'max' in result.index

    def test_full_range(self) -> None:
        data = np.random.normal(size=10_000)

        estimator = LocationDispersionEstimator(data, strategy='data', agreement=1.0)
        assert estimator.agreement == float('inf')
        assert estimator._k == float('inf')
        assert estimator.lcl == estimator.min
        assert estimator.ucl == estimator.max
        
        estimator = LocationDispersionEstimator(data, strategy='data', agreement=float('inf'))
        assert estimator.agreement == float('inf')
        assert estimator._k == float('inf')
        assert estimator.lcl == estimator.min
        assert estimator.ucl == estimator.max
        
        estimator = LocationDispersionEstimator(data, strategy='norm', agreement=1.0)
        assert estimator.agreement == float('inf')
        assert estimator._k == float('inf')
        assert estimator.lcl == float('-inf')
        assert estimator.ucl == float('inf')

        estimator = LocationDispersionEstimator(data, strategy='data', agreement=1)
        assert estimator.agreement == 1
        assert estimator._k == 0.5
        assert estimator.lcl != estimator.min
        assert estimator.ucl != estimator.max


class TestLoess:
    @pytest.fixture
    def sample_data(self) -> DataFrame:
        np.random.seed(42)
        x = np.linspace(0, 10, 100)
        y = 2 * x + np.random.normal(0, 1, 100)
        df = pd.DataFrame({'x': x, 'y': y})
        return df

    def test_init(self, sample_data: DataFrame) -> None:
        loess = Loess(sample_data, target='y', feature='x')
        assert isinstance(loess.source, pd.DataFrame)
        assert loess.target == 'y'
        assert loess.feature == 'x'
        assert len(loess.x) == len(sample_data)

    def test_empty_data(self):
        empty_df = pd.DataFrame({'x': [], 'y': []})
        with pytest.raises(AssertionError, match='No data after removing missing values'):
            Loess(empty_df, target='y', feature='x')

    def test_available_kernels(self) -> None:
        loess = Loess(pd.DataFrame({'x': [1], 'y': [1]}), 'y', 'x', fit_at_init=False)
        kernels = loess.available_kernels
        assert 'tricube' in kernels
        assert 'gaussian' in kernels
        assert 'epanechnikov' in kernels

    def test_fit_predict(self, sample_data: DataFrame) -> None:
        loess = Loess(sample_data, target='y', feature='x')
        assert hasattr(loess, 'smoothed')
        assert len(loess.smoothed) == len(sample_data)
        
        # Test prediction
        pred = loess.predict(5.0)
        assert isinstance(pred, np.ndarray)
        assert len(pred) == 1

    def test_fitted_line(self, sample_data: DataFrame) -> None:
        loess = Loess(sample_data, target='y', feature='x')
        
        # Without confidence intervals
        seq, pred = loess.fitted_line(confidence_level=None, n_points=50)
        assert len(seq) == 50
        assert len(pred) == 50
        
        # With confidence intervals
        seq, pred, lower, upper = loess.fitted_line(confidence_level=0.95, n_points=50)
        assert len(seq) == 50
        assert len(pred) == 50
        assert len(lower) == 50
        assert len(upper) == 50
        assert all(lower <= upper)

    def test_invalid_kernel(self) -> None:
        loess = Loess(pd.DataFrame({'x': [1], 'y': [1]}), 'y', 'x', fit_at_init=False)
        with pytest.raises(ValueError):
            loess.fit(fraction=0.3, kernel='invalid_kernel') # type: ignore

    def test_predict_before_fit(self, sample_data: DataFrame) -> None:
        loess = Loess(sample_data, target='y', feature='x', fit_at_init=False)
        with pytest.raises(AssertionError):
            loess.predict(5.0)

    def test_residuals(self, sample_data: DataFrame) -> None:
        loess = Loess(sample_data, target='y', feature='x')
        loess.fit(fraction=0.3)
        residuals = loess.residuals
        assert len(residuals) == len(sample_data)
        assert isinstance(residuals, pd.Series)

    def test_fraction_uses_nearest_neighbor_span(self) -> None:
        x = np.array([0, 1, 2, 4, 7, 11, 16, 22], dtype=float)
        data = pd.DataFrame({'x': x, 'y': x**2})
        loess = Loess(data, 'y', 'x', fit_at_init=False)
        loess.fit(fraction=0.25, order=1)

        width = loess.bandwidth(0.25, x_i=7)
        distances = np.abs(x - 7)
        assert np.count_nonzero(distances <= width) >= 4
        assert width == pytest.approx(5)

    def test_centered_quadratic_fit_handles_large_feature_values(self) -> None:
        x = 1e9 + np.linspace(0, 10, 30)
        scaled_x = x - 1e9
        y = 2 + 3 * scaled_x + 0.5 * scaled_x**2
        loess = Loess(pd.DataFrame({'x': x, 'y': y}), 'y', 'x')
        expected = 2 + 3 * scaled_x + 0.5 * scaled_x**2

        assert np.allclose(loess.smoothed, expected, atol=1e-8)


class TestLowess:
    def test_matches_statsmodels_robust_lowess_reference(self) -> None:
        x = np.arange(30, dtype=float)
        y = np.sin(x / 5)
        y[15] += 20
        data = pd.DataFrame({'x': x, 'y': y})

        lowess = Lowess(data, 'y', 'x', fit_at_init=False)
        lowess.fit(fraction=0.4, iterations=3)
        expected = statsmodels_lowess(y, x, frac=0.4, it=3, return_sorted=False)

        assert np.allclose(lowess.smoothed, expected, atol=1e-8)
        assert lowess.order == 1

    def test_requires_local_linear_order(self) -> None:
        data = pd.DataFrame({'x': np.arange(6), 'y': np.arange(6)})
        lowess = Lowess(data, 'y', 'x', fit_at_init=False)

        with pytest.raises(ValueError, match='order must be 1'):
            lowess.fit(order=2)


class TestProcessEstimator:

    @pytest.fixture
    def sample_data(self) -> DataFrame:
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        return pd.DataFrame({'values': data})

    @pytest.fixture
    def sample_estimator(self) -> ProcessEstimator:
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        return ProcessEstimator(data, SpecLimits(upper=2))
    
    @pytest.fixture
    def estimator_norm(self) -> ProcessEstimator:
        return ProcessEstimator(df_dist25['norm'], SpecLimits(lower=0))
    
    def test_init_with_series(self, sample_data: DataFrame) -> None:
        estimator = ProcessEstimator(sample_data['values'], SpecLimits())
        assert len(estimator.samples) == 100
        assert estimator._filtered.empty
        assert len(estimator.filtered) == 100

    def test_init_with_nan_values(self) -> None:
        data = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
        estimator = ProcessEstimator(data, SpecLimits())
        assert len(estimator.samples) == 5
        assert len(estimator.filtered) == 3
        assert list(estimator.filtered) == [1.0, 3.0, 5.0]

    def test_inheritance_methods(self, sample_data: DataFrame) -> None:
        estimator = ProcessEstimator(sample_data['values'], SpecLimits())
        assert hasattr(estimator, 'mean')
        assert hasattr(estimator, 'median')
        assert hasattr(estimator, 'std')
        assert hasattr(estimator, 'skew')
        assert hasattr(estimator, 'excess')

    def test_process_specific_methods(self, sample_data: DataFrame) -> None:
        estimator = ProcessEstimator(sample_data['values'], SpecLimits())
        assert hasattr(estimator, 'describe')
        assert callable(estimator.describe)

    def test_describe_output(self, sample_data: DataFrame) -> None:
        estimator = ProcessEstimator(sample_data['values'], SpecLimits())
        description = estimator.describe()
        expected_keys = (
            'lsl', 'usl', 'n_ok', 'n_nok', 'n_errors', 'cp', 'cpk', 'Z', 'Z_lt')
        assert all(key in description.index for key in expected_keys)

    def test_with_all_identical_values(self) -> None:
        data = pd.Series([1.0] * 10)
        estimator = ProcessEstimator(data, SpecLimits())
        assert estimator.std == 0
        assert np.isnan(estimator.skew)
        assert np.isnan(estimator.excess)

    def test_with_extreme_values(self) -> None:
        data = pd.Series([1e10, 1e-10, 1e5, 1e-5])
        estimator = ProcessEstimator(data, SpecLimits())
        assert not np.isnan(estimator.mean)
        assert not np.isnan(estimator.std)
        assert not np.isnan(estimator.skew)
        assert not np.isnan(estimator.excess)

    def test_describe_basic(self, sample_estimator: ProcessEstimator) -> None:
        result = sample_estimator.describe()
        assert 'n_ok' in result.index
        assert 'n_nok' in result.index
        assert 'n_errors' in result.index
        assert 'ok' in result.index
        assert 'nok' in result.index
        assert 'min' in result.index
        assert 'max' in result.index
        assert 'mean' in result.index
        assert 'median' in result.index
        assert 'std' in result.index
        assert 'dist_name' in result.index
        assert 'lcl' in result.index
        assert 'ucl' in result.index
        assert 'strategy' in result.index
        assert 'Z' in result.index
        assert 'Z_lt' in result.index

    def test_describe_with_exclude(self, sample_estimator: ProcessEstimator) -> None:
        result = sample_estimator.describe(exclude=('dist_name', 'strategy'))
        assert 'dist_name' not in result.index
        assert 'strategy' not in result.index
        assert 'lcl' in result.index
        assert 'ucl' in result.index

    def test_describe_with_empty_exclude(self, sample_estimator: ProcessEstimator) -> None:
        result = sample_estimator.describe(exclude=())
        expected_attrs = sample_estimator.attrs_describe
        assert all(attr in result.index for attr in expected_attrs)

    def test_describe_with_nan_values(self) -> None:
        data = [1.0, np.nan, 3.0, 4.0, np.nan]
        estimator = ProcessEstimator(
            data, SpecLimits(lower=1.5, upper=3.5), strategy='norm')
        result = estimator.describe()
        assert not np.isnan(result.loc['mean'][0])
        assert not np.isnan(result.loc['std'][0])
        assert len(result) == len(estimator.attrs_describe)
    
    def test_n_nok(self, estimator_norm: ProcessEstimator) -> None:
        assert estimator_norm._n_nok is None
        result = estimator_norm.n_nok
        assert isinstance(result, int)
        assert isinstance(estimator_norm._n_nok, int)
        assert 0 < estimator_norm._n_nok < estimator_norm.n_samples

    def test_nok_norm(self, estimator_norm: ProcessEstimator) -> None:
        assert estimator_norm._nok_norm is None
        result = estimator_norm.nok_norm
        assert isinstance(result, str)
        assert isinstance(estimator_norm._nok_norm, float)
        assert 0 < estimator_norm._nok_norm < 1
        assert f'{100 * estimator_norm._nok_norm:.2f}' in result
        _ = estimator_norm.nok
        assert estimator_norm._nok_norm > estimator_norm._nok

    def test_nok_fit(self, estimator_norm: ProcessEstimator) -> None:
        assert estimator_norm._nok_fit is None
        result = estimator_norm.nok_fit
        assert isinstance(result, str)
        assert isinstance(estimator_norm._nok_fit, float)
        assert 0 < estimator_norm._nok_fit < 1
        assert f'{100 * estimator_norm._nok_fit:.2f}' in result
        _ = estimator_norm.nok
        _ = estimator_norm.nok_norm
        assert estimator_norm._nok_fit < estimator_norm._nok
        assert estimator_norm._nok_fit < estimator_norm._nok_norm
    
    def test_cp_with_both_limits(self) -> None:
        """Test cp calculation with both upper and lower spec limits."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5, upper=15))
        
        # cp = (USL - LSL) / (agreement * std)
        # With default agreement=6: cp = (15 - 5) / (6 * std)
        expected_cp = 10 / (6 * estimator.std)
        assert estimator.cp == pytest.approx(expected_cp, rel=1e-6)
        assert isinstance(estimator.cp, float)
    
    def test_cp_with_only_upper_limit(self) -> None:
        """Test cp returns None when only upper spec limit is provided."""
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(upper=15))
        assert estimator.cp is None
    
    def test_cp_with_only_lower_limit(self) -> None:
        """Test cp returns None when only lower spec limit is provided."""
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5))
        assert estimator.cp is None
    
    def test_cp_with_no_limits(self) -> None:
        """Test cp returns None when no spec limits are provided."""
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits())
        assert estimator.cp is None
    
    def test_cpk_with_both_limits(self) -> None:
        """Test cpk calculation with both upper and lower spec limits."""
        # Create data centered between limits
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5, upper=15))
        
        # cpk should be min(cpu, cpl)
        assert estimator.cpk == pytest.approx(min(estimator.cpu, estimator.cpl))
        assert isinstance(estimator.cpk, float)
    
    def test_cpk_with_only_upper_limit(self) -> None:
        """Test cpk calculation with only upper spec limit."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(upper=15))
        
        # With only upper limit, cpl should be inf, so cpk = cpu
        assert estimator.cpk == pytest.approx(estimator.cpu)
        assert np.isinf(estimator.cpl)
    
    def test_cpk_with_only_lower_limit(self) -> None:
        """Test cpk calculation with only lower spec limit."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5))
        
        # With only lower limit, cpu should be inf, so cpk = cpl
        assert estimator.cpk == pytest.approx(estimator.cpl)
        assert np.isinf(estimator.cpu)
    
    def test_cpk_with_no_limits(self) -> None:
        """Test cpk returns None when no spec limits are provided."""
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits())
        assert estimator.cpk is None
    
    def test_cpl_calculation(self) -> None:
        """Test cpl (lower capability index) calculation."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5, upper=15))
        
        # cpl = (mean - lsl) / (mean - lcl)
        expected_cpl = (estimator.mean - 5) / (estimator.mean - estimator.lcl)
        assert estimator.cpl == pytest.approx(expected_cpl, rel=1e-6)
    
    def test_cpu_calculation(self) -> None:
        """Test cpu (upper capability index) calculation."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5, upper=15))
        
        # cpu = (usl - mean) / (ucl - mean)
        expected_cpu = (15 - estimator.mean) / (estimator.ucl - estimator.mean)
        assert estimator.cpu == pytest.approx(expected_cpu, rel=1e-6)
    
    def test_cp_cpk_relationship_centered(self) -> None:
        """Test cp and cpk relationship for a well-centered process."""
        # Create data centered between limits
        np.random.seed(42)
        data = np.random.normal(10, 0.5, 200)
        estimator = ProcessEstimator(data, SpecLimits(lower=7, upper=13))
        
        # For a centered process, cpk should be close to cp
        # but cpk <= cp always (cpk accounts for centering)
        assert estimator.cpk is not None
        assert estimator.cp is not None
        assert estimator.cpk <= estimator.cp + 0.01  # Small tolerance for rounding
    
    def test_cp_cpk_relationship_off_center(self) -> None:
        """Test cp and cpk relationship for an off-center process."""
        # Create data off-center (closer to upper limit)
        np.random.seed(42)
        data = np.random.normal(12, 0.5, 200)
        estimator = ProcessEstimator(data, SpecLimits(lower=7, upper=13))
        
        # For off-center process, cpk should be notably less than cp
        assert estimator.cpk is not None
        assert estimator.cp is not None
        assert estimator.cpk < estimator.cp
    
    def test_cp_cpk_caching(self) -> None:
        """Test that cp value is cached after first calculation."""
        np.random.seed(42)
        data = np.random.normal(10, 1, 100)
        estimator = ProcessEstimator(data, SpecLimits(lower=5, upper=15))
        
        # First access should compute and cache for cp
        assert estimator._cp is None
        
        cp_value = estimator.cp
        
        # Cached value should now exist for cp
        assert estimator._cp is not None
        
        # Second access should return same cached value
        assert estimator.cp == cp_value
        
        # cpk is computed on-the-fly (not cached)
        cpk_value = estimator.cpk
        assert estimator.cpk == cpk_value


class TestGageEstimator:
    df = load_dataset('grnr_layer_thickness')

    @pytest.fixture
    def estimator_gage(self) -> GageEstimator:
        estimator = GageEstimator(
            self.df['result_gage'].dropna(),
            reference=0.101,
            u_cal=0.0002,
            tolerance=Specification(limits=(0.085, 0.115)),
            resolution=0.001)
        return estimator

    def test_specification_values(self, estimator_gage: GageEstimator) -> None:
        assert estimator_gage.nominal == pytest.approx(0.101)
        assert estimator_gage.tolerance == pytest.approx(0.03)
        assert estimator_gage.lower == pytest.approx(0.0980)
        assert estimator_gage.upper == pytest.approx(0.1040)
        assert estimator_gage.tolerance_adj == pytest.approx(0.006)

    def test_measured_values(self, estimator_gage: GageEstimator) -> None:
        assert estimator_gage.min == pytest.approx(0.0990)
        assert estimator_gage.max == pytest.approx(0.1020)
        assert estimator_gage.R == pytest.approx(0.0030)
        assert estimator_gage.n_samples == 50
    
    def test_statistic_values(self, estimator_gage: GageEstimator) -> None:
        assert estimator_gage.mean == pytest.approx(0.10066000, abs=1e-8)
        assert estimator_gage.std == pytest.approx(0.00068839, abs=1e-8)
        assert estimator_gage.lcl == pytest.approx(0.09928322, abs=1e-8)
        assert estimator_gage.ucl == pytest.approx(0.10203677, abs=1e-8)
        assert estimator_gage.bias == pytest.approx(-0.00034000, abs=1e-8)
    
    def test_capable_values(self, estimator_gage: GageEstimator) -> None:
        assert estimator_gage.cg == pytest.approx(2.17900482, abs=1e-8)
        assert estimator_gage.cgk == pytest.approx(1.93205094, abs=1e-8)
        assert estimator_gage.resolution_ratio == pytest.approx(1/30)
        assert estimator_gage.T_min_cg == pytest.approx(0.01831111, abs=1e-8)
        assert estimator_gage.T_min_cgk == pytest.approx(0.02171111, abs=1e-8)
        assert estimator_gage.T_min_res == pytest.approx(0.02000000, abs=1e-8)

    def test_check(self, estimator_gage: GageEstimator) -> None:
        assert estimator_gage.check() == {
            'U_cal': True,
            'resolution': True,
            'cg': True,
            'cgk': True,}

    def test_estimate_resolution(self) -> None:
        specification=SpecLimits(lower=20.15, upper=20.45)
        estimator = GageEstimator(
            self.df['result_gage'],
            reference=0.101,
            u_cal=0.0002,
            tolerance=specification,
            resolution=None)
        assert estimator.resolution == 0.001

        estimator = GageEstimator(
            [1.0, 1.01, 1.002, 1.0003],
            reference=0.101,
            u_cal=0.0002,
            tolerance=specification,
            resolution=None)
        assert estimator.resolution == 0.0001

        estimator = GageEstimator(
            [1, 20, 300, 4000],
            reference=0.101,
            u_cal=0.0002,
            tolerance=specification,
            resolution=None)
        assert estimator.resolution == 1

    def test_uncertainties(self) -> None:
        pass


class TestEstimateProbabilityDensity:

    @pytest.fixture
    def norm_data(self) -> np.ndarray:
        np.random.seed(42)
        return np.random.normal(loc=10, scale=2, size=200)

    def test_pdf_shape_and_range(self, norm_data: np.ndarray) -> None:
        n_points = 50
        sequence, estimation = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, n_points=n_points)
        assert len(sequence) == n_points
        assert len(estimation) == n_points
        mean = norm_data.mean()
        std = norm_data.std(ddof=1)
        assert sequence.min() == approx(mean - 3*std, rel=1e-6)
        assert sequence.max() == approx(mean + 3*std, rel=1e-6)
        assert np.all(estimation >= 0)

    def test_pdf_matches_normal_distribution(self, norm_data: np.ndarray) -> None:
        sequence, estimation = estimate_probability_density(
            norm_data, strategy='norm', agreement=6)
        # scipy's MLE fit for norm uses ddof=0 (population std)
        expected = stats.norm.pdf(
            sequence, loc=norm_data.mean(), scale=norm_data.std(ddof=0))
        assert estimation == approx(expected, rel=1e-6)

    def test_pdf_height_normalizes_peak(self, norm_data: np.ndarray) -> None:
        height = 5.0
        _, estimation = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, height=height, base=0)
        assert estimation.max() == approx(height, rel=1e-6)

    def test_pdf_stretch_scales_linearly(self, norm_data: np.ndarray) -> None:
        _, estimation_1 = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, stretch=1)
        _, estimation_2 = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, stretch=2)
        assert estimation_2 == approx(2*estimation_1, rel=1e-6)

    def test_pdf_base_shifts_curve(self, norm_data: np.ndarray) -> None:
        base = 3.0
        _, estimation_0 = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, base=0)
        _, estimation_base = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, base=base)
        assert estimation_base == approx(estimation_0 + base, rel=1e-6)

    def test_cumulative_is_monotonic_and_bounded(self, norm_data: np.ndarray) -> None:
        _, estimation = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, cumulative=True, base=0)
        assert np.all(np.diff(estimation) >= 0)
        assert estimation.min() >= 0
        assert estimation.max() <= 1

    def test_cumulative_height_scales_to_full_range(
            self, norm_data: np.ndarray) -> None:
        height = 2.0
        sequence, estimation = estimate_probability_density(
            norm_data, strategy='norm', agreement=6, cumulative=True,
            height=height, base=0)
        # scipy's MLE fit for norm uses ddof=0 (population std)
        expected = height * stats.norm.cdf(
            sequence, loc=norm_data.mean(), scale=norm_data.std(ddof=0))
        assert estimation == approx(expected, rel=1e-6)

    def test_strategy_fit_uses_best_fit_distribution(self) -> None:
        np.random.seed(1)
        data = np.random.weibull(a=1.5, size=200)
        sequence, estimation = estimate_probability_density(
            data, strategy='fit', agreement=6, possible_dists=DIST.COMMON)
        assert len(sequence) == DEFAULT.KD_SEQUENCE_LEN
        assert np.all(estimation >= 0)

    def test_n_points_customizable(self, norm_data: np.ndarray) -> None:
        sequence, estimation = estimate_probability_density(
            norm_data, strategy='norm', n_points=25)
        assert len(sequence) == 25
        assert len(estimation) == 25

    def test_agreement_widens_range(self, norm_data: np.ndarray) -> None:
        sequence_narrow, _ = estimate_probability_density(
            norm_data, strategy='norm', agreement=2)
        sequence_wide, _ = estimate_probability_density(
            norm_data, strategy='norm', agreement=6)
        assert sequence_wide.max() - sequence_wide.min() \
            > sequence_narrow.max() - sequence_narrow.min()

    def test_strategy_data_uses_kernel_density_not_fitted_dist(
            self, norm_data: np.ndarray) -> None:
        # 'data' strategy must not fit any distribution: it should
        # match a plain Gaussian KDE evaluated over the same range.
        sequence, estimation = estimate_probability_density(
            norm_data, strategy='data', agreement=6)
        kde = stats.gaussian_kde(norm_data, bw_method='scott')
        expected = kde(sequence)
        assert estimation == approx(expected, rel=1e-6)

    def test_strategy_data_cumulative_matches_integrated_kde(
            self, norm_data: np.ndarray) -> None:
        _, estimation = estimate_probability_density(
            norm_data, strategy='data', agreement=6, cumulative=True)
        assert estimation[0] == approx(0.0, abs=1e-6)
        assert estimation[-1] == approx(1.0, abs=1e-6)
        assert np.all(np.diff(estimation) >= -1e-9)