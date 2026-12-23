"""Linear model classes for ANOVA, DOE analysis, and measurement system
studies.

This module is the centrepiece of the ``anova`` package. It provides
three concrete model classes, all built on a common base that renders
rich HTML tables in Jupyter notebooks and exposes a consistent API for
fitting, simplifying, and inspecting OLS-based linear models.

Class hierarchy
---------------
`BaseHTMLReprModel`
    Abstract base — handles HTML / ``repr`` rendering and caches
    the formatted output tables.

`LinearModel` *(extends BaseHTMLReprModel)*
    General-purpose linear model for ANOVA and DOE response analysis.
    Accepts both categorical and continuous variables together with an
    optional list of *covariates* (logged, uncontrolled variables).
    Key capabilities:

    - Automatically builds the full model formula (main effects +
      all two-way and higher-order interactions up to the specified
      ``order``).
    - Encodes the design matrix via *patsy* and fits an OLS model
      through *statsmodels*.
    - Iteratively removes the least significant term until all
      remaining terms are significant (backward elimination).
    - Reports Type I / Type II / Type III ANOVA tables, parameter
      statistics, variance inflation factors (VIF), goodness-of-fit
      metrics (R², adjusted R², AIC, BIC, predicted R²), and
      residual data.
    - Supports optimal-factor-level prediction via ``predict()`` and
      constrained response optimisation via ``optimize()``.

`GageStudyModel` *(extends LinearModel)*
    MSA Type-1 Gage study for a single operator / single instrument.
    Fits a linear model of measured values against reference parts and
    computes the full GUM-compliant measurement uncertainty budget:

    - Component uncertainties: calibration (CAL), resolution (RE),
      bias (BI), linearity (LIN), equipment variation on reference
      (EVR), and any additional known uncertainty (REST).
    - Combined / expanded measurement system uncertainty (U_MS).
    - Capability indices Cg, Cgk and quality indicator Q_MS with
      configurable acceptance limits.
    - Convenience factory ``GageStudyModel.from_gage_estimators()``
      for building a model from pre-computed ``GageEstimator``
      instances.

`GageRnRModel` *(extends LinearModel)*
    Gage Repeatability & Reproducibility (Gage R&R) study. Fits a
    crossed or nested ANOVA model over operators and parts and derives
    the standard Gage R&R variance components (equipment variation EV,
    appraiser variation AV, part-to-part PV, gauge R&R GRR, and total
    variation TV).

Typical workflow
----------------
1. Load or generate a long-format DataFrame.
2. Instantiate the appropriate model class.
3. Call ``simplify()`` on a ``LinearModel`` to drop insignificant
   terms, or let ``GageStudyModel`` / ``GageRnRModel`` handle their
   own fitting logic.
4. Inspect the results via ``anova()``, ``gof_metrics()``,
   ``parameter_statistics()``, or display the model object directly
   in a Jupyter notebook for an HTML summary.

Dependencies
------------
The module relies on *statsmodels* for OLS fitting and ANOVA
calculations, *patsy* for formula encoding of the design matrix, and
the :mod:`daspi.statistics` package for capability indices and
measurement uncertainty propagation.
"""
import itertools
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Generator
from functools import lru_cache
from typing import Any, Literal, LiteralString, Self, overload

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from numpy.linalg import LinAlgError
from pandas.core.frame import DataFrame
from pandas.core.series import Series
from patsy.desc import ModelDesc
from patsy.design_info import DesignInfo
from scipy import stats
from statsmodels.iolib.summary import Summary, forg, summary_params_frame
from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.tableformatting import fmt_base
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ..constants import ANOVA, RE
from ..statistics.estimation import GageEstimator, MeasurementUncertainty
from ..statistics.montecarlo import Specification, SpecLimits
from ..strings import STR
from .convert import frames_to_html, get_term_name
from .tables import (
    anova_table,
    terms_effect,
    terms_probability,
    variance_inflation_factor,
)

__all__ = [
    'GageRnRModel',
    'GageStudyModel',
    'GeneralizedLinearModel',
    'LinearModel',
    'hierarchical',
    'interaction_order',
    'is_main_parameter',
]


@overload
def _drop_intercept(data: DataFrame) -> DataFrame: ...
@overload
def _drop_intercept(data: Series) -> Series: ...
def _drop_intercept(data: DataFrame | Series) -> DataFrame | Series:
    """Drop the intercept index from a DataFrame or Series if it exists.

    Parameters
    ----------
    data : DataFrame or Series
        The input data from which to drop the intercept.

    Returns
    -------
    DataFrame or Series
        The input data with the intercept dropped, if it was present.
    """
    mask = ~data.index.str.contains(ANOVA.INTERCEPT, regex=False)
    if isinstance(data, Series):
        data = data[mask]
    else:
        data = data.loc[mask, :]
    return data.copy()

def is_main_parameter(parameter: str) -> bool:
    """Check if given parameter is a main parameter (intercept is 
    excluded)."""
    return parameter != ANOVA.INTERCEPT and ANOVA.SEP not in parameter

def interaction_order(parameter: str) -> int:
    """Get the order of a parameter (i.e., how many interactions it
    contains).
    
    Parameters
    ----------
    parameter : str
        The parameter name to check.
        
    Returns
    -------
    int
        The interaction order of the parameter.
        
    Examples
    --------
    ```python
    interaction_order('x1')  # Returns 1
    interaction_order('x1:x2')  # Returns 2
    ```"""
    return parameter.count(ANOVA.SEP) + 1

def hierarchical(parameters: list[str]) -> list[str]:
    """Get all parameters such that all lower interactions and main 
    effects are present with the same parameters that appear in the 
    higher interactions

    Parameters
    ----------
    parameters : list of str
        Columns of exogene variables
    
    Returns
    -------
    h_parameters : list of str
        Sorted factors for hierarchical model"""
    return list(_hierarchical_cached(tuple(parameters)))

@lru_cache(maxsize=128)
def _hierarchical_cached(parameters: tuple[str, ...]) -> tuple[str, ...]:
    """Cached implementation of `hierarchical`. Repeated calls with the
    same (unchanged) set of terms, e.g. from `is_hierarchical` during a
    single fit, are then resolved without recomputing all interaction
    subsets."""
    h_parameters = set(parameters)
    for parameter in parameters:
        split = parameter.split(ANOVA.SEP)
        _order = len(split)
        h_parameters.update(split)
        if _order <= ANOVA.SMALLEST_INTERACTION_ORDER:
            continue

        h_parameters.update(
            ANOVA.SEP.join(combo)
            for i in range(ANOVA.SMALLEST_INTERACTION_ORDER, _order)
            for combo in itertools.combinations(split, i))

    return tuple(sorted(h_parameters, key=lambda p: (interaction_order(p), p)))


class BaseHTMLReprModel(ABC):
    """Base class for HTML representation of models.
    
    This class provides a base implementation for generating HTML 
    representations of models. Those classes that inherit from this 
    class have an HTML representation that can be used for displaying 
    the model in a jupyter notebook or other HTML-based environment.
    """
    __slots__ = (
        '_captions', 'print_formula')
    _captions: tuple[str, ...]
    target: str
    """The name of the target variable for the model."""
    print_formula: bool
    """Whether to print the formula in the HTML representation."""
    
    @property
    def captions(self) -> tuple[str, ...]:
        """Get the captions for the tables used for html output
        (read-only)."""
        return self._captions
    
    @abstractmethod
    def _reset_tables_(self) -> None:
        """Reset the tables used for html output."""
        ...
    
    @abstractmethod
    def _dfs_repr_(self) -> list[DataFrame]:
        """Returns a list of DataFrames to be used for html output."""
        ...
    
    @abstractmethod
    def parameter_statistics(self) -> DataFrame:
        """Get the parameter statistics of the model.
        
        This method should return a DataFrame containing the parameter 
        statistics, such as coefficients, standard errors, t-values, 
        p-values, and confidence intervals for each parameter in the 
        model.
        
        Returns
        -------
        DataFrame:
            A DataFrame containing the parameter statistics.
        """
        ...

    def _repr_html_(self) -> str:
        """Generates an HTML representation of the model's 
        tables and its corresponding captions.
        
        Returns
        -------
        str:
            An HTML-formatted string containing the model's diagnostic 
            information.
        """
        html = frames_to_html(
            self._dfs_repr_(),
            captions=self.captions)
        if self.print_formula:
            html = f'<b>{STR["formula"]}:</b></br>{self}</br></br>{html}'
        return html

    def __html__(self) -> str:
        """This method exists to inform other HTML-using modules (e.g. 
        Markupsafe, htmltag, etc) that this object is HTML and does not 
        need things like special characters (<>&) escaped."""
        return self._repr_html_()
    
    def __repr__(self) -> str:
        """Generates an string representation of the model's 
        diagnostic information.
        
        Returns
        -------
        str:
            A string containing the model's diagnostic information.
        """
        spacing = 2*'\n'
        _repr = spacing.join(
            f'{c}:\n{df}' for df, c in zip(self._dfs_repr_(), self.captions))
        if self.print_formula:
           _repr = f'{STR["formula"]}:\n{self!s}{spacing}{_repr}'
        return _repr
    
    def __str__(self) -> str:
        """Generates a string representation of the linear regression 
        model's formula.
        
        The formula is constructed by iterating over the parameter 
        statistics and adding each parameter name and coefficient to the
        formula string. The target variable is included at the start of 
        the formula."""
        formula = f'{self.target} ~'
        param_stats = self.parameter_statistics()
        for name in param_stats.index:
            coef = float(param_stats.loc[name, 'coef']) # type: ignore
            if name == param_stats.index[0]:
                sign = '-' if coef < 0 else ''
            else:
                sign = '- ' if coef < 0 else '+ '
            _name = '' if name == ANOVA.INTERCEPT else f'*{name}'
            formula += f' {sign}{abs(coef):.4f}{_name}'
        return formula


class LinearModel(BaseHTMLReprModel):
    """This class is used to create and simplify linear models so that 
    only significant factors describe the model.
    
    Balanced models (DOEs or EVOPs) including continuous can be 
    analyzed. With this class, you can create an encoded design matrix
    with all factor levels, including their interactions. All
    non-significant factors can then be automatically eliminated.
    Furthermore, this class allows the examination of main effects, 
    the sum of squares (explained variation), and the ANOVA table in 
    more detail.
    
    Parameters
    ----------
    source : pandas DataFrame
        Pandas DataFrame as tabular data in a long format used for the
        model.
    target : str
        Column name of the endogenous variable.
    factors : list[str]
        Column names of the exogenous variables that can be actively 
        changed (factor levels for DOE or EVOP). Interactions are also 
        created for these variables if the order is set > 1.
    covariates : list[str], optional
        Column names for exogenous variables that are logged but cannot 
        be influenced. No interactions are created for these variables.
        Default is None, which means no covariates are used.
    alpha : float, optional
        Significance threshold for automatic elimination. A p-value
        greater than alpha for a term eligible for removal can trigger
        another elimination step. Default is 0.05.
    skip_intercept_as_least : bool, optional
        If True, the intercept is not removed as a least significant 
        term when using recursive factor elimination. Also if True, the
        intercept does not appear when calling the `least_parameter` method,
        by default True.
    encode_factors : bool, optional
        If True, all of the provided factor variables are encoded using
        one-hot encoding by changing the data type to category. 
        Otherwise they are interpreted as continuous variables when 
        possible, by default True.
    fit_at_init : bool, optional
        If True, the model is fitted at initialization. Otherwise, the
        model is fitted after calling the `fit` method. Default is True.
    
    Examples
    --------
    Do some ANOVA and statistics on a dataset. Run the example below in 
    a Jupyther Notebook to see the results.


    ```python
    import daspi as dsp
    
    df = dsp.load_dataset('painkillers-dissolution')
    model = dsp.LinearModel(
        source=df,
        target='dissolution',
        factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
        covariates=['temperature', 'preparation'],
        order=2,)

    # Store and visualize goodnes of fit values for each elimination step
    df_gof = pd.concat(model.recursive_elimination())
    dsp.GoodnessOfFitCharts(df_gof, model).plot().stripes().label(info=True)

    # Plot residual and parameter relevance analysis
    dsp.ResidualsCharts(model).plot().stripes().label(info=True)
    dsp.ParameterRelevanceCharts(model).plot().stripes().label(info=True)

    # Get HTML output
    model
    ```

    Notes
    -----
    Always be careful when removing the intercept. If the intercept is 
    missing, Patsy will automatically add all one-hot encoded levels for
    a categorical variable to compensate for this missing term. This 
    will result in extremely high VIFs. That means that the parameters
    are not linearly independent.

    Terminology
    -----------
    - factor: 
      The original name as it appears in the provided data.
    - term:
      The name of the term as it appears in the design matrix. All 
      factor names are converted to "xi" where i is an ascending 
      number. The name of the first factor becomes "x0", the second 
      becomes "x1",... The covariate variables are also converted in 
      the same way, but instead of the letter "x" the letter "e" is 
      used.
    - parameter:
      The variable names in connection with a coefficient, but in the
      composition with the original factor names.
    """
    __slots__ = (
        '_alpha',
        '_anova',
        '_effects',
        '_initial_terms',
        '_model',
        '_p_values',
        '_vif',
        'covariates',
        'data',
        'excluded',
        'factors',
        'feature_map',
        'generalized_vif',
        'main_term_map',
        'skip_intercept_as_least',
        'target',
        'target_map',)
    
    _alpha: float
    """The significance threshold used during automatic elimination."""
    _anova: DataFrame
    """The `_anova` attribute is a Pandas DataFrame that stores the 
    ANOVA table for the fitted linear regression model. This attribute 
    is an implementation detail and is not part of the public API.
    Get a ANOVA-table by calling the `anova()` method."""
    _effects: Series
    """The `_effects` attribute is a Pandas Series that stores the 
    effects (coefficients) of the factors in the linear regression 
    model. This attribute is an implementation detail and is not part 
    of the public API."""
    _initial_terms: list[LiteralString]
    """The list of initial terms used in the linear model. These terms 
    include the encoded names of covariates and the factors with all 
    interactions up to the specified interaction order."""
    _model: RegressionResultsWrapper | None
    """The regression results of the fitted model. This property raises 
    an AssertionError if no model has been fitted yet."""
    _p_values: 'Series[float]'
    """The `_p_values` attribute is a Pandas Series that stores the 
    p-values for the factors in the linear regression model. This 
    attribute is an implementation detail and is not part of the public 
    API."""
    _vif: DataFrame
    """The `_vif` attribute is a Pandas DataFrame that stores the 
    Variance Inflation Factors (VIFs), the Generalized Variance
    Inflation Factors (GVIFs) and its threshold for the factors in the 
    linear regression model. This attribute is an implementation detail 
    and is not part of the public API. Get a VIF-table by calling
    the `variance_inflation_factor()` method."""
    covariates: list[str]
    """The list of covariates variables used in the linear 
    model."""
    data: DataFrame
    """The Pandas DataFrame containing the data for the linear model."""
    excluded: set[str]
    """A set of factor names that should be excluded from the model."""
    factors: list[str]
    """The list of factors used in the linear model."""
    feature_map: dict[str, str]
    """A dictionary that maps the original factor names to the encoded 
    names (term) used in the model."""
    generalized_vif: bool
    """If True, the generalized VIF is calculated when possible.
    Otherwise, only the straightforward VIF (via R2) is calculated."""
    main_term_map: dict[str, str]
    """A dictionary that maps the main term names (no interactions) back 
    to the original factor names used in the model."""
    skip_intercept_as_least: bool
    """If True, the intercept is not treated as a least significant term"""
    target: str
    """The name of the target variable for the linear model."""
    target_map: dict[str, str]
    """A dictionary that maps the original factor names to the encoded 
    factor names used in the model."""

    def __init__(
            self,
            source: DataFrame,
            target: str,
            factors: list[str],
            covariates: list[str] | None = None,
            alpha: float = 0.05,
            order: int = 1,
            skip_intercept_as_least: bool = True,
            generalized_vif: bool = True,
            encode_factors: bool = True,
            fit_at_init: bool = True
            ) -> None:
        assert order > 0 and isinstance(order, int), (
            'Interaction order must be a positive integer')
        
        self.covariates = covariates or []
        for column in factors + self.covariates:
            assert column in source, f'Column {column} not found in source!'

        self._captions = (
                STR['lm_table_caption_summary'],
                STR['lm_table_caption_statistics'],
                STR['lm_table_caption_anova'],
                STR['lm_table_caption_vif'])
        
        self.target = target
        self.factors = factors
        self.target_map = {target: 'y'}
        f_main_terms = [f'x{i}' for i in range(len(self.factors))]
        d_main_terms = [f'e{i}' for i in range(len(self.covariates))]
        self.feature_map = (
            {f: _f for f, _f in zip(self.factors, f_main_terms)}
            | {c: _c for c, _c in zip(self.covariates, d_main_terms)})
        self.main_term_map = {v: k for k, v in self.feature_map.items()}
        self.alpha = alpha
        self.skip_intercept_as_least = skip_intercept_as_least
        self.generalized_vif = generalized_vif
        self.excluded = set()
        self._model = None
        self.data = (source
            .rename(columns=self.feature_map | self.target_map)
            [list(self.feature_map.values()) + list(self.target_map.values())]
            .copy())
        
        if encode_factors:
            self.data[f_main_terms] = self.data[f_main_terms].astype('category')
        model_desc = ModelDesc.from_formula(
            f'{self.target_map[self.target]}~'
            + ('*'.join(f_main_terms))
            + ('+'.join(['', *d_main_terms]) if d_main_terms else ''))
        terms = model_desc.describe().split(' ~ ')[1].split(' + ')
        self._initial_terms = [
            t for t in terms if t.count(ANOVA.SEP) < order]
        self._reset_tables_()
        
        if fit_at_init:
            self.fit()
        self.print_formula = True
    
    @property
    def fitted(self) -> bool:
        """Whether the model is fitted (read-only)."""
        return self._model is not None
        
    @property
    def model(self) -> RegressionResultsWrapper:
        """Get regression results of fitted model. Calls `fit` method
        if no model is fitted yet (read-only)."""
        if not self.fitted:
            warnings.warn('Model not fitted yet, calling `fit` method.')
            self.fit()
        return self._model # type: ignore

    @property
    def initial_formula(self) -> str:
        """Get the initial formula for the ANOVA model (read-only).
        
        The initial formula is constructed from the target variable and 
        the initial terms, which are the terms with an interaction order 
        less than or equal to the specified order.
        """
        initial_formula = (
            f'{self.target_map[self.target]} ~ '
            + ' + '.join(self._initial_terms))
        return initial_formula
    
    @property
    def uncertainty(self) -> float:
        """Get uncertainty of the model as square root of MS_Residual
        (read-only)."""
        if self._anova.empty or 'MS' not in self._anova:
            warnings.warn(
                'Could not calculate uncertainty from ANOVA table. '
                'ANOVA table is empty or MS_Residual not found.',
                UserWarning)
            return np.nan
        else:
            return self._anova['MS']['Residual']**0.5

    @property
    def alpha(self) -> float:
        """Alpha risk as significance threshold for p-value of exegenous
        factors."""
        return self._alpha
    @alpha.setter
    def alpha(self, alpha: float) -> None:
        assert 0 < alpha < 1, 'Alpha risk must be between 0 and 1'
        self._alpha = alpha
    
    @property
    def design_info(self) -> DesignInfo:
        """Get the DesignInfo instance of current fitted model
        (read-only)."""
        return self.model.model.data.design_info
    
    @property
    def terms(self) -> list[str]:
        """Get the encoded names of all variables for the current 
        fitted model (read-only)."""
        return self.model.model.data.design_info.term_names
    
    @property
    def parameters(self) -> list[str]:
        """Get the names of all variables for the current fitted 
        model in the composition using the original factor and 
        covariates names (read-only)."""
        return list(map(self._convert_term_name_, self.terms))

    @property
    def term_map(self) -> dict[str, str]:
        """Get the names of all internal used and original terms 
        variables for the current fitted model as dict (read-only)"""
        return {n: self._convert_term_name_(n) for n in self.terms}
    
    @property
    def main_parameters(self) -> list[str]:
        """Get all main parameters of current model excluding intercept
        (read-only)."""
        main_parameters = [
            self.main_term_map[n] for n in self.terms if is_main_parameter(n)]
        return main_parameters
    
    @property
    def formula(self) -> str:
        """Get the formula used for the linear model, excluding any
        factors specified in the `exclude` attribute. The formula is
        constructed based on the excluded factors. If the intercept is
        excluded, the formula will include '-1' as the first term.
        Otherwise, the formula will include the original terms
        (excluding the excluded factors) separated by '+' (read-only)."""
        if self._model is None:
            return self.initial_formula

        return self._formula_with_exclusions_(self.excluded)

    def _formula_with_exclusions_(self, excluded: set[str]) -> str:
        ignore = excluded | {ANOVA.INTERCEPT}
        terms = [t for t in self._initial_terms if t not in ignore]
        if ANOVA.INTERCEPT in excluded:
            terms = ['-1'] + terms
        return f'{self.target_map[self.target]} ~ {" + ".join(terms) or "1"}'
    
    @property
    def effect_threshold(self) -> float:
        """Calculates the threshold for the effect of adding a term to
        the model. The threshold is calculated as the inverse survival 
        function (inverse of sf) at the given alpha (read-only)."""
        return float(stats.t.isf(self.alpha, self.model.df_resid))
    
    @property
    def design_matrix(self) -> DataFrame:
        """Get the design matrix of the current fitted model
        (read-only)."""
        dm = pd.DataFrame(
            self.model.model.data.exog,
            columns=self.model.model.data.xnames)
        dm[self.model.model.data.ynames] = self.model.model.data.endog
        return dm
    
    def _reset_tables_(self) -> None:
        """Reset the anova table, the p_values and the effects."""
        self._anova = pd.DataFrame()
        self._effects = pd.Series(dtype='float64')
        self._p_values = pd.Series(dtype='float64')
        self._vif = pd.DataFrame()
    
    def _convert_single_term_name_(self, term_name: str) -> str:
        """Convert the single term name using the original names stored
        in `term_map`.

        Parameters
        ----------
        term_name : str
            The term name (no interaction).

        Returns
        -------
        str
            The converted term name.
        """
        sep = '[T.' if '[T.' in term_name else '['
        split = term_name.split(sep)
        if len(split) > 2:
            split = [sep.join(split[:-1]), split[-1]]
        split[0] = self.main_term_map.get(split[0], split[0])
        return sep.join(split)

    def _convert_term_name_(self, term_name: str) -> str:
        """Convert the term name using the categorical or continuous 
        names provided when initializing.

        Parameters
        ----------
        term_name : str
            The term name of the design info.

        Returns
        -------
        str
            The converted term name.
        """
        if term_name == ANOVA.INTERCEPT:
            return term_name

        converted_name = ANOVA.SEP.join(map(
            self._convert_single_term_name_,
            term_name.split(ANOVA.SEP)))
        return converted_name
    
    def is_hierarchical(self) -> bool:
        """Check if current fitted model is hierarchical."""
        return all(term in self.terms for term in hierarchical(self.terms))
    
    def effects(self, include_intercept: bool = True) -> Series:
        """Calculates the impact of each term on the target. The
        effects are described as absolute number of the parameter 
        coefficients devided by its standard error.
        
        Parameters
        ----------
        include_intercept : bool, optional
            If False, the intercept is dropped from the returned
            Series, by default True.

        Returns
        -------
        Series
            A Pandas Series containing the effects of each term on the 
            target variable. The index of the Series corresponds to the 
            term names, and the values represent the calculated effects.
        """
        if self._effects.empty:
            self._effects = terms_effect(self.model)
        effects = self._effects.copy().rename(index=self.term_map)
        if not include_intercept:
            effects = _drop_intercept(effects)
        return effects

    def p_values(self, include_intercept: bool = True) -> 'Series[float]':
        """Get P-value for significance of adding model terms using 
        anova typ III table for current model.
        
        Parameters
        ----------
        include_intercept : bool, optional
            If False, the intercept is dropped from the returned
            Series, by default True.
        
        Returns
        -------
        Series
            A Pandas Series containing the p-values of each term on the 
            target variable. The index of the Series corresponds to the 
            term names, and the values represent the calculated 
            p-values.
        """
        if self._p_values.empty:
            self._p_values = terms_probability(self.model)
        p_values = self._p_values.copy().rename(index=self.term_map)
        if not include_intercept:
            p_values = _drop_intercept(p_values)
        return p_values

    def least_parameter(self) -> str:
        """Get the parameter name with the least effect or the least 
        p-value coming from a ANOVA typ III table of current fitted 
        model.

        Returns
        -------
        str
            The parameter name with the least p_value if possible
            or the parameter name with the least effect.

        Notes
        -----
        This method checks if any p-values are missing (NaN). If there
        are missing p-values, it returns the term name that has the 
        smallest effect on the target variable. Otherwise, it returns
        the term name with the least p-value for the F-stats coming from
        current ANOVA table.
        """
        include_intercept = not self.skip_intercept_as_least
        p_values = self.p_values(include_intercept)
        if p_values.empty:
            raise ValueError('The fitted model has no terms eligible for elimination.')
        if any(p_values.isna()):
            effects = self.effects(include_intercept).copy()
            effect_mask = effects.isna()
            if not any(effect_mask):
                effect_mask = effects == effects.min()
            least = max(effects[effect_mask].index, key=interaction_order )
        else:
            least = p_values.iloc[::-1].idxmax()
        return str(least)
    
    def fit(self, **kwds) -> Self:
        """Create and fit a ordinary least squares model using current 
        formula. To fit with a user-defined formula, use the 
        `formula` keyword argument.
        
        Parameters
        ----------
        **kwds
            Pass formula and other keyword arguments to `ols` function
            of `statsmodels.formula.api`.
        """
        self._reset_tables_()
        formula = kwds.pop('formula', self.formula)
        self._model = smf.ols(formula, self.data, **kwds).fit()
        return self
    
    def r2_pred(self) -> float | None:
        """Calculate the predicted R-squared (R2_pred) for the fitted 
        model.
        
        Returns
        -------
        float
            The predicted R-squared value for the fitted model.
        
        Notes
        -----
        The predicted R-squared is a measure of how well the model would 
        predict new observations. It is calculated as:
        
        R2_pred = 1 - (Sum of Squared Prediction Errors / Total Sum of Squares)
        
        Where the prediction errors are calculated as the residuals 
        divided by (1 - leverage), where leverage is the diagonal 
        elements of the projection matrix P = X(X'X)^(-1)X'.

        References
        ----------
        Calculations are made according to:
        https://support.minitab.com/de-de/minitab/help-and-how-to/statistical-modeling/doe/how-to/factorial/analyze-factorial-design/methods-and-formulas/goodness-of-fit-statistics/#press
        
        Further information about projection matrix (influence matrix or
        hat matrix) can be found in:
        https://en.wikipedia.org/wiki/Projection_matrix
        """
        X = self.model.model.data.exog
        y = self.model.model.data.endog
        try:
            P = X @ np.linalg.inv(X.T @ X) @ X.T
        except LinAlgError as linalg_err:
            warnings.warn(
                f'Linear algebra error encountered: {linalg_err}. '
                'Unable to compute R2_pred.',
                RuntimeWarning)
            return None
        except MemoryError as mem_err:
            warnings.warn(
                f'Memory error encountered: {mem_err}. '
                'Unable to compute R2_pred.',
                RuntimeWarning)
            return None
        
        ss_pred = np.sum(np.square(self.model.resid / (1 - np.diag(P))))
        ss_tot = np.sum(np.square(y - np.mean(y)))
        return 1 - ss_pred / ss_tot
    
    def gof_metrics(self, index: int | str = 0) -> DataFrame:
        """Get different goodness-of-fit metrics (read-only).

        Parameters
        ----------
        index : int | str
            Value is set as index. When using the method 
            recursive_elimination, the current step is passed as
            index
        
        Returns
        -------
        DataFrame
            The goodness-of-fit metrics table as DataFrame containing
            the following columns:
            - 'epoch' = the given `index`, i.e. the step at which a term
            was added or removed during recursive elimination
            - 'formula' = current formula, can be used to refit the
            model at this step, see `formula_at_epoch` and 
            `refit_at_epoch`
            - 's' = Uncertainty of the model as square root of MS_Residual
            - 'aic' = Akaike's information criteria
            - 'r2' = R-squared of the model
            - 'r2_adj' = adjusted R-squared
            - 'least_parameter' = the least significant eligible term,
            or None when no term is eligible.
            - 'p_least' = The largest available Type-III ANOVA p-value
            among terms eligible for elimination.
            - 'hierarchical' = True if model is hierarchical
        """
        self.anova(typ='III', vif=False)
        p_values = self.p_values(
            include_intercept=not self.skip_intercept_as_least)
        data = {
            ANOVA.EPOCH: index + 1 if isinstance(index, int) else index,
            ANOVA.FORMULA: self.formula,
            ANOVA.HIERARCHICAL: self.is_hierarchical(),
            ANOVA.LEAST_PARAMETER: (
                None if p_values.empty else self.least_parameter()),
            ANOVA.P_LEAST: p_values.max(),
            's': self.uncertainty,
            ANOVA.AIC: self.model.aic,
            ANOVA.R2: self.model.rsquared,
            ANOVA.R2_ADJ: self.model.rsquared_adj,
            ANOVA.R2_PRED: self.r2_pred()}
        return pd.DataFrame(data, index=[index])
    
    @staticmethod
    def formula_at_epoch(df_gof: DataFrame, epoch: int) -> str:
        """Extract the model formula recorded at a given elimination
        step from a goodness-of-fit table.

        Parameters
        ----------
        df_gof : DataFrame
            The goodness-of-fit table collected during recursive
            elimination, i.e. the concatenated result of 
            `recursive_elimination`. Must contain the columns 'epoch' 
            and 'formula', see `gof_metrics`.
        epoch : int
            The elimination step whose formula should be extracted.

        Returns
        -------
        str
            The model formula used at the given `epoch`.

        Examples
        --------
        ```python
        import pandas as pd
        import daspi as dsp

        df = dsp.load_dataset('painkillers-dissolution')
        lm = dsp.LinearModel(
            source=df,
            target='dissolution',
            factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
            covariates=['temperature', 'preparation'],
            order=2)
        df_gof = pd.concat(lm.recursive_elimination())
        dsp.LinearModel.formula_at_epoch(df_gof, epoch=5)
        ```
        """
        rows = df_gof[df_gof[ANOVA.EPOCH] == epoch]
        assert not rows.empty, (
            f'No entry found for epoch={epoch} in df_gof, got epochs '
            f'{sorted(df_gof[ANOVA.EPOCH].unique())}')
        return str(rows[ANOVA.FORMULA].iloc[0])
    
    def refit_at_epoch(self, df_gof: DataFrame, epoch: int, **kwds) -> Self:
        """Refit this model using the formula recorded at a given
        elimination step of a goodness-of-fit table.

        This is a convenience method combining `formula_at_epoch` and
        `fit`, allowing you to go back to any intermediate step of a
        previously run `recursive_elimination` once you have picked a
        preferred epoch, e.g. by inspecting a
        `daspi.GoodnessOfFitCharts` plot.

        Parameters
        ----------
        df_gof : DataFrame
            The goodness-of-fit table collected during recursive
            elimination, i.e. the concatenated result of 
            `recursive_elimination`. Must contain the columns 'epoch' 
            and 'formula', see `gof_metrics`.
        epoch : int
            The elimination step whose formula should be used to refit
            the model.
        **kwds
            Additional keyword arguments for `ols` function of 
            `statsmodels.formula.api`, passed to `fit`.

        Returns
        -------
        Self
            The current instance of the model, refitted with the
            formula of the given `epoch`, for method chaining.

        Notes
        -----
        This also resyncs the `excluded` attribute so that the
        `formula` property and methods relying on it (`eliminate`, 
        `include`, `recursive_elimination`) stay consistent with the
        formula used for refitting.

        Examples
        --------
        ```python
        import pandas as pd
        import daspi as dsp

        df = dsp.load_dataset('painkillers-dissolution')
        lm = dsp.LinearModel(
            source=df,
            target='dissolution',
            factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
            covariates=['temperature', 'preparation'],
            order=2)
        df_gof = pd.concat(lm.recursive_elimination())
        lm.refit_at_epoch(df_gof, epoch=5)
        dsp.ParameterRelevanceCharts(lm).plot().stripes().label()
        ```
        """
        formula = self.formula_at_epoch(df_gof, epoch)
        terms = [t.strip() for t in formula.split('~', 1)[1].split('+')]
        drop_intercept = '-1' in terms
        terms = [t for t in terms if t != '-1']
        self.excluded = {t for t in self._initial_terms if t not in terms}
        if drop_intercept:
            self.excluded.add(ANOVA.INTERCEPT)
        else:
            self.excluded.discard(ANOVA.INTERCEPT)
        return self.fit(**kwds)
    
    def summary(
            self, 
            anova_typ: Literal['', 'I', 'II', 'III'] | None = None,
            vif: bool = True,
            **kwds
            ) -> Summary:
        """Generate a summary of the fitted model.

        Parameters
        ----------
        anova_typ: Literal['', 'I', 'II', 'III', None] , optional
            If not None, add an ANOVA table of provided type to the 
            summary, by default None.
        vif : bool, optional
            If True, variance inflation factors (VIF) are added to the 
            anova table. Will only be considered if anova_typ is not 
            None, by default True
        **kwds
            Additional keyword arguments to be passed to the `summary` 
            method of
            `statsmodels.regression.linear_model.RegressionResults` 
            class.

        Returns
        -------
        Summary
            A summary object containing information about the fitted 
            model.
        """
        _kwds = {
            'yname': self.target,
            'xname': list(map(self._convert_term_name_, self.model.params.index))
            } | kwds
        summary: Summary = self.model.summary(**_kwds)
        summary.tables = [summary.tables[i] for i in [0, 2, 1]]
   
        if isinstance(anova_typ, str):
            anova = self.anova(typ=anova_typ, vif=vif).map(forg)
            anova['DF'] = anova['DF'].astype(float).astype(int).astype(str)
            table = SimpleTable(
                data=anova.values,
                headers=anova.columns.to_list(),
                stubs=anova.index.to_list(),
                txt_fmt=fmt_base)
            summary.tables[0].title = (
                f'{summary.tables[0].title} (ANOVA {anova.columns.name})')
            summary.tables.append(table)
        return summary
    
    def eliminate(self, parameter: str) -> Self:
        """Removes the given parameter from the model by adding it to t
        he `exclude` set. Call `fit` to refit the model.
        
        Parameters
        ----------
        parameter : str
            The factor name, the covariates name or the interaction 
            of multiple factors to be removed from the model.
        
        Returns
        -------
        Self
            The current instance of the model for more method chaining.
        
        Examples
        --------
        Prepare a LinearModel instance, fit the model and plot the 
        relevance of the parameters. If you run the following code in
        a Jupyter Notebook, the plot and the html representation of the
        model will be displayed.

        ```python
        import pandas as pd
        import daspi as dsp

        df = dsp.load_dataset('painkillers-dissolution')
        lm = dsp.LinearModel(
                source=df,
                target='dissolution',
                factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
                covariates=['temperature', 'preparation'],
                alpha=0.05,
                order=3,
                encode_categoricals=False
            )
        dsp.ParameterRelevanceCharts(lm).plot().stripes().label()
        lm
        ```
        Now remove the least significant term from the model and refit.
        Repeat the process until the model contains only significant
        terms.
        
        ```python
        lm.eliminate('stirrer:brand:catalyst')
        dsp.ParameterRelevanceCharts(lm).plot().stripes().label()
        lm
        ```

        To add again a factor to the model, use the `include` method.
        For an automatic elimination of insignificant terms, use the
        'recursive_elimination' method.

        Notes
        -----
        Always be careful when removing the intercept. If the intercept is 
        missing, Patsy will automatically add all one-hot encoded levels for
        a categorical variable to compensate for this missing term. This 
        will result in extremely high VIFs.

        Raises
        ------
        AssertionError: 
            If the given term is not in the model.
        """ 
        term = ANOVA.SEP.join(
            get_term_name(self.feature_map.get(x, x))
            for x in parameter.split(ANOVA.SEP))
        assert term in self.terms, (
            f'Given term {term} (or "{parameter}") is not in model, '
            f'got: {self.terms}')
        
        self.excluded.add(term)
        return self

    def include(self, parameter: str) -> Self:
        """Adds the given factor to the model by removing it from the
        `excluded` set. Call `fit` to refit the model.

        Parameters
        ----------
        parameter : str
            The factor name, the covariates name or the interaction 
            of multiple factors to be added to the model.
        
        Returns
        -------
        Self
            The current instance of the model for more method chaining.
        
        Examples
        --------
        See `eliminate` method. After removing a term from the model,
        you can add it again by using the `include` method.

        ```python
        lm.include('C').fit()
        dsp.ParameterRelevanceCharts(lm).plot().stripes().label()
        lm
        ```
        """
        term = ANOVA.SEP.join(
            get_term_name(self.feature_map.get(x, x))
            for x in parameter.split(ANOVA.SEP))
        if term not in self.excluded:
            warnings.warn(
                f'Given parameter {parameter} was not excluded from model',
                UserWarning)
        self.excluded.discard(term)
        return self

    def best_subset(
            self,
            rsquared_max: float = 0.99,
            max_models: int = 1024) -> Self:
        """Fit the hierarchical subset with the lowest corrected AIC (AICc).

        Compare all hierarchical subsets of the original terms, regardless
        of current exclusions. The intercept is always retained and the
        intercept-only model is a candidate. Each candidate uses the same
        complete cases for the response and all original predictors.
        Rank-deficient models and models without finite R^2 or AICc are
        ineligible. AICc counts the residual variance as a parameter.
        Ties in AICc favor fewer terms.

        Parameters
        ----------
        rsquared_max : float, optional
            Hard upper bound on in-sample R^2, inclusive. Use 1.0 to
            impose no additional restriction. Default is 0.99.
        max_models : int, optional
            Maximum number of hierarchical candidates to fit. Default is
            1024. The search raises rather than returning an unverified
            optimum when the limit is exceeded.

        Returns
        -------
        Self
            This instance fitted with the winning subset on the
            complete-case data used for selection.

        Raises
        ------
        ValueError
            If the settings are invalid or no eligible model exists.
        RuntimeError
            If the search would exceed `max_models`.

        Notes
        -----
        The fitted model and exclusions are only updated on success.
        Neither the R^2 ceiling nor AICc replaces independent validation.
        """
        if not 0 <= rsquared_max <= 1:
            raise ValueError('rsquared_max must be between 0 and 1.')
        if not isinstance(max_models, int) or max_models < 1:
            raise ValueError('max_models must be a positive integer.')

        target = self.target_map[self.target]
        data = self.data.dropna(subset=[target, *self.feature_map.values()])
        if data[target].nunique() < 2:
            raise ValueError('Best-subset search requires a varying response '
                             'on the complete cases.')

        terms = sorted(
            (term for term in self._initial_terms if term != ANOVA.INTERCEPT),
            key=interaction_order)
        parents = {term: set(hierarchical([term])) - {term} for term in terms}

        def candidates() -> Generator[tuple[str, ...], None, None]:
            pending: deque[tuple[int, tuple[str, ...]]] = deque([(0, ())])
            yield ()
            while pending:
                start, included = pending.popleft()
                for i in range(start, len(terms)):
                    term = terms[i]
                    if parents[term].issubset(included):
                        candidate = (*included, term)
                        yield candidate
                        pending.append((i + 1, candidate))

        all_terms = set(terms)
        best_model: RegressionResultsWrapper | None = None
        best_excluded: set[str] = set()
        best_score = (np.inf, len(terms) + 1)
        for count, included in enumerate(candidates(), start=1):
            if count > max_models:
                raise RuntimeError(
                    f'Best-subset search exceeded max_models={max_models}. '
                    'Increase the limit or use recursive_elimination.')
            excluded = all_terms.difference(included)
            formula = self._formula_with_exclusions_(excluded)
            model = smf.ols(formula, data, missing='raise').fit()
            n_params = len(model.params)
            if model.model.rank != n_params or model.nobs <= n_params + 2:
                continue
            if not np.isfinite(model.rsquared) or model.rsquared > rsquared_max:
                continue
            if model.ssr <= 0:
                continue
            aicc = float(model.info_criteria('aicc', dk_params=1))
            score = (aicc, len(included))
            if np.isfinite(aicc) and score < best_score:
                best_score = score
                best_model = model
                best_excluded = excluded

        if best_model is None:
            raise ValueError(
                'No full-rank subset has finite AICc and satisfies '
                f'rsquared_max={rsquared_max}.')
        self._reset_tables_()
        self.excluded = best_excluded
        self._model = best_model
        return self
    
    def recursive_elimination(
            self,
            rsquared_max: float = 0.99,
            ensure_hierarchy: bool = True,
            **kwds
            ) -> Generator[DataFrame, Any]:
        """Perform a recursive parameter elimination on the fitted model.
        
        Starting from the complete model, this method removes one term
        at a time and refits. It continues if an eligible p-value
        exceeds alpha, all eligible p-values are missing, or R^2 exceeds
        `rsquared_max`, unless the minimum model size has been reached.
        It yields goodness-of-fit metrics as elimination progresses.
        
        Parameters
        ----------
        rsquared_max : float in (0, 1], optional
            In-sample R^2 above this threshold triggers another removal
            even if the eligible terms are significant. Default is 0.99.
            This is a pruning heuristic, not a guarantee against
            overfitting. Use 1.0 to disable R^2-based pruning.
        ensure_hierarchy : bool, optional
            Restore missing main effects and lower-order interactions
            required by retained interactions after elimination. This
            can restore nonsignificant terms or raise R^2 above the
            threshold. Default is True.
        **kwds
            Additional keyword arguments for `ols` function of 
            `statsmodels.formula.api`.
        
        Yields
        ------
        DataFrame
            The goodness-of-fit metrics at each step of the recursive 
            feature elimination.

        Notes
        -----
        P-values from the selected model are exploratory, not
        confirmatory: the same data were used to choose the terms.
        
        Examples
        --------

        Prepare a LinearModel instance, fit the model, automatically
        eliminate insignificant terms and plot the relevance of the
        parameters and the residuals. In the DataFrame df_gof you can 
        see when which factor was removed and the current 
        goodness-of-fit values can also be viewed. If you run the 
        following code in  a Jupyter Notebook, the plots and the html 
        representation of the model will be displayed.

        ```python
        import pandas as pd
        import daspi as dsp

        df = dsp.load_dataset('painkillers-dissolution')
        lm = dsp.LinearModel(
                source=df,
                target='dissolution',
                factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
                covariates=['temperature', 'preparation'],
                alpha=0.05,
                order=3,
                encode_categoricals=False
            )
        df_gof = pd.concat(list(lm.recursive_elimination()))
        dsp.ParameterRelevanceCharts(lm).plot().stripes().label(info=True)
        dsp.ResidualsCharts(lm).plot().stripes().label(info=True)
        lm
        ```
        """
        self._model = None
        self.excluded = set()
        self.fit(**kwds)
        max_steps = len(self.terms)
        step = -1
        for step in range(max_steps):
            if self.has_insignificant_term(rsquared_max):
                self.eliminate(self.least_parameter())
                self.fit(**kwds)
                yield self.gof_metrics(step)
            else:
                break
        
        if step < 1:
            yield self.gof_metrics(step)
        
        if ensure_hierarchy and not self.is_hierarchical():
            step = step + 1
            h_parameters = hierarchical(self.terms)
            self.excluded = {e for e in self.excluded if e not in h_parameters}
            self.fit(**kwds)
            yield self.gof_metrics(step)
    
    def anova(
            self,
            typ: Literal['', 'I', 'II', 'III'] = '',
            vif: bool = False
            ) -> DataFrame:
        """Perform an analysis of variance (ANOVA) on the fitted model.

        Parameters
        ----------
        typ : Literal['', 'I', 'II', 'III'], optional
            The type of ANOVA to perform. Default is 'III', see notes
            for more informations about the types.
            - '' : If no or an invalid type is specified, Type-II is 
            used if the model has no significant interactions. 
            Otherwise, Type-III is used for hierarchical models and 
            Type-I is used for non-hierarchical models.
            - 'I' : Type I sum of squares ANOVA.
            - 'II' : Type II sum of squares ANOVA.
            - 'III' : Type III sum of squares ANOVA.
        vif : bool, optional
            If True, variance inflation factors (VIF) are added to the 
            anova table, by default False

        Returns
        -------
        DataFrame
            The ANOVA table as DataFrame containing the following
            columns:
            - DF : Degrees of freedom for model terms.
            - SS : Sum of squares for model terms.
            - F : F statistic value for significance of adding model
            terms.
            - p : P-value for significance of adding model terms.
            - n2 : Eta-square as effect size (proportion of explained
            variance).
            - np2 : Partial eta-square as partial effect size.

        Notes
        -----        
        The ANOVA table provides information about the significance of 
        each factor and interaction in the model. The type of ANOVA 
        determines how the sum of squares is partitioned among the 
        factors.

        The SAS and also Minitab software uses Type III by default. This
        type is also the only one who gives us a SS and p-value for the 
        Intercept. So Type-III is also used internaly for evaluating the
        least significant term. A discussion on which one to use can be 
        found here:
        https://stats.stackexchange.com/a/93031

        A nice conclusion about the differences between the types:
        - Typ-I: We choose the most "important" independent variable and 
        it will receive the maximum amount of variation possible.
        - Typ-II: We ignore the shared variation: no interaction is
        assumed. If this is true, the Type II Sums of Squares are
        statistically more powerful. However if in reality there is an
        interaction effect, the model will be wrong and there will be a
        problem in the conclusions of the analysis.
        - Typ-III: If there is an interaction effect and we are looking 
        for an “equal” split between the independent variables, 
        Type-III should be used.

        source:
        https://towardsdatascience.com/anovas-three-types-of-estimating-sums-of-squares-don-t-make-the-wrong-choice-91107c77a27a

        Examples
        --------
        
        ```python
        import daspi as dsp
        df = dsp.load_dataset('anova3')
        lm = dsp.LinearModel(df, 'Cholesterol', ['Sex', 'Risk', 'Drug'])
        print(lm.anova(typ='III').round(3))
        ```

        ```console
        Typ-III    DF       SS       MS        F      p     n2
        source                                                
        Intercept   1  390.868  390.868  453.467  0.000  0.864
        Sex         1    2.075    2.075    2.407  0.127  0.005
        Risk        1   11.332   11.332   13.147  0.001  0.025
        Drug        2    0.816    0.408    0.473  0.626  0.002
        Residual   55   47.407    0.862      NaN    NaN  0.105
        ```
        """
        column_name = self._anova.columns.name
        if column_name and str(column_name).split('-')[1] != typ:
            self._reset_tables_()
        
        if self._anova.empty:
            if typ not in ('I', 'II', 'III'):
                if not self.has_significant_interactions():
                    typ = 'II'
                elif self.is_hierarchical():
                    typ = 'III'
                else:
                    typ = 'I'
            self._anova = anova_table(self.model, typ=typ)

        if vif:
            self.variance_inflation_factor()
            idx = [i for i in self._vif.index if i in self._anova.index]
            self._anova.loc[idx, ANOVA.VIF] = self._vif.loc[idx, ANOVA.VIF]
        anova = self._anova.copy()
        anova.index = anova.index.map(self._convert_term_name_)
        return anova
    
    def parameter_statistics(
            self, alpha: float = 0.05, use_t: bool = True) -> DataFrame:
        """Calculate the parameter statistics for the fitted model.

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence intervals, by 
            default 0.05.
        use_t : bool, optional
            If True, use t-distribution for hypothesis testing and 
            confidence intervals. If False, use normal distribution, 
            by default True.

        Returns
        -------
        DataFrame
            A pandas DataFrame containing the parameter statistics for 
            the fitted model. The DataFrame includes columns for the 
            parameter estimates, standard errors, t-values 
            (or z-values), and p-values.
        """
        params_table = summary_params_frame(
                self.model,
                yname=self.target,
                xname=list(map(self._convert_term_name_, self.model.params.index)),
                alpha=alpha,
                use_t=use_t
            ).rename(columns={
                'P>|t|': 'p',
                'Conf. Int. Low': 'ci_low',
                'Conf. Int. Upp.': 'ci_upp'})
        return params_table
    
    def variance_inflation_factor(self, threshold: int = 5) -> DataFrame:
        """Calculate the variance inflation factor (VIF) and the 
        generalized variance inflation factor (GVIF) for each predictor
        variable in the fitted model.
            
        This function takes a regression model as input and returns a 
        DataFrame containing the VIF, GVIF (= VIF^(1/2*dof)), threshold 
        for GVIF, collinearity status and calculation kind for each 
        predictor variable in the model. The VIF and GVIF are measures
        of multicollinearity, which can help identify variables that are
        highly correlated with each other.
            
        Parameters
        ----------
        threshold : int, optional
            The threshold for deciding whether a predictor is collinear.
            Common values are 5 and 10. By default 5.
        
        Returns
        -------
        DataFrame
            A DataFrame containing the VIF, GVIF, threshold, collinearity
            status and performed method for each predictor variable in the 
            model.
        """
        if self._vif.empty:
            self._vif = variance_inflation_factor(
                self.model, threshold, generalized=self.generalized_vif)
        return self._vif.copy().rename(index=self.term_map)

    def highest_parameters(
            self,
            factors_only: bool = False) -> list[str]:
        """Determines all main and interaction parameters that do not 
        occur in a higher interaction in this constellation.
        
        Parameters
        ----------
        factors_only : bool, optional
            If true, intercept and interaction parameters are not 
            returned. By default False.
        
        Returns
        -------
        list[str]
            list of highest parameters.
        """
        splitted_params = sorted(
            [p.split(ANOVA.SEP) for p in self.parameters], 
            key=len,
            reverse=True)
        
        _parameters: list[list[str]] = []
        highest_order = len(splitted_params[0])
        last_order = highest_order
        current_params = []
        for split in splitted_params:
            order = len(split)
            if order == highest_order:
                _parameters.append(split)
                continue

            if last_order != order and current_params:
                _parameters.extend(current_params.copy())
                current_params = []

            intersection_count = 0
            for parameter in _parameters:
                intersection_count += len(set(split) & set(parameter))
            if intersection_count < order:
                current_params.append(split)
            last_order = order
        
        parameters= [ANOVA.SEP.join(p) for p in _parameters + current_params]
        if factors_only:
            ignore = self.covariates + [ANOVA.INTERCEPT]
            parameters = [p for p in parameters if p not in ignore]
        return parameters
    
    def has_insignificant_term(self, rsquared_max: float = 0.99) -> bool:
        """Check whether backward elimination should remove another term.

        Parameters
        ----------
        rsquared_max : float in (0, 1], optional
            An in-sample R^2 greater than this threshold triggers
            removal, even if all eligible terms are significant.
            Default is 0.99.

        Returns
        -------
        bool
            Whether the model is above its minimum size and has an
            eligible p-value above alpha, has no available eligible
            p-values, or exceeds `rsquared_max`.
        """
        n_terms_min = 2 if self.skip_intercept_as_least else 1
        if len(self.terms) <= n_terms_min:
            return False
        
        p_values = self.p_values(
            include_intercept=not self.skip_intercept_as_least)
        return bool(
            p_values.isna().all()
            or p_values.max() > self.alpha
            or self.model.rsquared > rsquared_max)

    def has_significant_interactions(self) -> bool:
        """True if fitted model has significant interactions."""
        for parameter in self.highest_parameters():
            if ANOVA.SEP not in parameter:
                continue
            
            if self.p_values()[parameter] < self.alpha:
                return True
        return False
    
    @staticmethod
    def _as_tuple_(value: Any) -> tuple:
        """Ensure that the given value is a tuple."""
        if isinstance(value, tuple):
            return value
        elif isinstance(value, (list, set)):
            return tuple(value)
        else:
            return (value,)

    def predict(self, xs: dict[str, Any]) -> DataFrame:
        """Predict y with given xs. Ensure that all non interactions are 
        given in xs
        
        Parameters
        ----------
        xs : dict[str, Any]
            The values for which you want to predict. Make sure that all
            non interaction parameters are given in xs. If multiple 
            values are to be predicted, provide a list of values for 
            each factor level. For an intercept-only model, pass an
            empty dict to obtain one prediction.
            
        Returns
        -------
        DataFrame
            A DataFrame containing the predicted values for the given
            values of the predictor variables.
        """
        for parameter in self.main_parameters:
            assert parameter in xs, (
                f'Please provide a value for "{parameter}"')
        
        for x in xs:
            assert x in self.main_parameters, (
                f'"{x}" is not a main parameter of the model.')
        
        xs = {
            self.feature_map[f]: self._as_tuple_(v) for f, v in xs.items()}
        df_pred = pd.DataFrame(xs) if xs else pd.DataFrame(index=[0])
        df_pred[self.target] = self.model.predict(df_pred)
        return df_pred.rename(columns=self.main_term_map)
    
    def optimize(
            self,
            maximize: bool = True,
            bounds: dict[str, Any] | None = None
            ) -> dict[str, Any]:
        """Optimize the prediction by optimizing the parameters.

        Parameters
        ----------
        maximize : bool, optional
            Whether to maximize the prediction or minimize it.
        bounds : dict[str, Any], optional
            Bounds for the parameters to optimize, default is None.
            - You can freeze a paramater by setting it to the desired 
                value. For example, to fix the value of a parameter to 1, 
                you can set bounds = {'param_name': 1}.
            - To keep an ordinal or metric parameter within a specific
                range, you can set bounds = {'param_name': (lower, upper)}.
                For example, to constrain a parameter to be between 0 and 
                1, you can set bounds = {'param_name': (0, 1)}.
            - In order to limit the selection of a nominal parameter 
                only to a certain subset of the originally conained values,
                you can set bounds = {'param_name': (val1, val2, ...)}.
                For example, to limit the selection of a nominal parameter
                to the values 'A' and 'B', you can set 
                bounds = {'param_name': ('A', 'B')}.

        Returns
        -------
        dict[str, Any]
            The optimized parameters.
        """
        minimize = not maximize
        bounds = {k: self._as_tuple_(v) for k, v in (bounds or {}).items()}
        xs_optimized = {k: v[0] for k, v in bounds.items() if len(v) == 1}

        coefficients = (self
            .parameter_statistics()
            .drop(ANOVA.INTERCEPT, axis=0, errors='ignore')
            .sort_values(by='coef', ascending=not maximize)
            ['coef'])

        for parameter, coef in coefficients.items():
            for main_parameter in str(parameter).split(ANOVA.SEP):
                nominal = RE.ENCODED_NAME.findall(main_parameter)
                feature = nominal[0] if nominal else main_parameter
                term = self.feature_map[feature]

                if feature in xs_optimized:
                    continue

                if nominal:
                    if (maximize and coef < 0) or (minimize and coef > 0):
                        x = self.data[term].iloc[0]
                    else:
                        dtype = self.data[term].dtype
                        values = RE.ENCODED_VALUE.findall(main_parameter)
                        if dtype.name == 'category':
                            dtype = dtype.categories.dtype # type: ignore
                        x = pd.Series(values, dtype=dtype.name)[0]
                    if x not in bounds.get(feature, (x,)):
                        continue

                else:
                    x_lower = self.data[term].min()
                    x_upper = self.data[term].max()
                    if parameter in bounds:
                        _bounds = sorted(bounds[str(parameter)])
                        assert len(_bounds) == 2, (
                            f'Bounds for "{parameter}" must be a tuple of '
                            'length 2.')
                        
                        _lower, _upper = _bounds
                        assert _lower >= x_lower and _upper <= x_upper, (
                            f'Bounds for "{parameter}" must be within the '
                            f'range of the data ({x_lower}, {x_upper}).')
                        
                        x_lower, x_upper = _lower, _upper

                    x = x_upper if maximize else x_lower
                
                xs_optimized[feature] = x
        return xs_optimized

    def residual_data(self) -> DataFrame:
        """
        Get the residual data from the fitted model.

        Returns
        -------
        DataFrame
            The residual data containing the residuals, observation index, and predicted values.

        Examples
        --------
        
        ```python
        import daspi as dsp
        df = dsp.load_dataset('partial_factorial')
        target = 'Yield'
        factors = [c for c in df.columns if c != target]
        lm = LinearModel(df, target, factors)
        print(lm.residual_data())
        ```

        ```console
            Observation      Residuals  Prediction
        0             1  9.250000e+00       46.75
        1             2  2.000000e+00       51.00
        2             3 -1.050000e+01       73.50
        3             4 -2.500000e-01       65.25
        4             5 -1.421085e-14       53.00
        5             6  1.025000e+01       44.75
        6             7 -2.500000e-01       67.25
        7             8 -1.050000e+01       71.50
        8             9  3.750000e+00       65.25
        9            10 -1.200000e+01       57.00
        10           11 -1.500000e+00       79.50
        11           12  9.250000e+00       83.75
        12           13 -1.000000e+01       59.00
        13           14 -3.250000e+00       63.25
        14           15  9.250000e+00       85.75
        15           16  4.500000e+00       77.50
        ```
        """
        data = self.model.resid
        data.name = ANOVA.RESIDUAL
        data = data.to_frame()
        data[ANOVA.PREDICTION] = self.model.predict()
        data[ANOVA.OBSERVATION] = np.arange(len(data)) + 1
        return data[[ANOVA.OBSERVATION, ANOVA.RESIDUAL, ANOVA.PREDICTION]]
    
    def _dfs_repr_(self) -> list[DataFrame]:
        """Returns a list of DataFrames containing the goodness-of-fit 
        metrics, ANOVA table, and parameter statistics for the fitted 
        model.
        
        Returns
        -------
        dfs : list[pandas.DataFrame]
            A list containing the following DataFrames:
            - Goodness-of-fit metrics
            - Parameter statistics
            - ANOVA table
            - VIF table (if possible)
        """
        if self.model is None:
            self.fit()
        vif = self.model.model.data.exog.shape[1] > 1
        dfs = [
            self.gof_metrics().drop('formula', axis=1),
            self.parameter_statistics(),
            self.anova(typ='I')]
        if vif:
            dfs.append(self.variance_inflation_factor())
        return dfs


class GageStudyModel(LinearModel):
    """Calculates uncertainties for a measurement system (MSA Type 1 
    study), supporting one or multiple GageEstimator instances. By
    default, linearity uncertainty is estimated when more than two
    distinct reference values are present.

    Parameters
    ----------
    source : pandas DataFrame
        Pandas DataFrame as tabular data in a long format used for the
        model.
    target : str
        Column name for source data holding the measurement values.
    reference : str
        Column name holding the reference values for the measured parts.
        This column is also used to identify which measured 
        values belong to which reference part. If the column has missing 
        values, the pandas method `ffill()` is used to ensure that the 
        column is filled. The uncertainty u_lin is estimated when the
        column contains more than two distinct reference values, unless
        a known measurement uncertainty is given with the argument
        `u_lin`.
    tolerance : float | SpecLimits | Specification
        The specification limits for the measurement system. This can 
        be a float, a `SpecLimits` instance or a `Specification` 
        instance. If a float is given, it is interpreted as the 
        tolerance (e.g., 0.1 for ±0.05).
    resolution : float | None
        The resolution of the measurement system. If None, the
        resolution is estimated from the data. If a float is given, it
        is interpreted as the resolution (e.g., 0.01 for a resolution of
        0.01).
    u_cal : MeasurementUncertainty | float
        The measurement uncertainty of the gage used to measure the 
        reference value. This parameter quantifies the uncertainty 
        associated with the measurement device itself, reflecting how 
        much the measured value could vary due to the inherent 
        limitations of the gage. If a float is specified, it is assumed 
        to be the expanded uncertainty with a coverage factor of 
        `k = 2`, which typically corresponds to a 95% confidence level. 
        Please note that the coverage factor of the calibration is 
        independent of the coverage factor selected here.
    u_bi : MeasurementUncertainty | None, optional
        The uncertainty for bias `u_BI` can be specified here if it is 
        known; otherwise, it will be determined from the data. This
        parameter represents the systematic error that may affect the 
        measurement results, indicating how much the measured values 
        deviate from the true value due to consistent inaccuracies.
        The default is None.
    u_lin : MeasurementUncertainty | None, optional
        The measurement uncertainty for linearity `u_LIN`. If omitted,
        it is estimated from the regression lack of fit when more than
        two distinct reference values are provided; with two or fewer,
        it is set to zero. This parameter assesses how well measured
        values conform to a linear relationship with the reference
        values. The default is None.
    u_rest : MeasurementUncertainty | None, optional
        The uncertainty for further uncertainties not covered by the 
        parameters above. This parameter accounts for all additional 
        sources of uncertainty that may affect the overall measurement 
        but are not specifically addressed by the default uncertainties 
        provided here. It provides a more comprehensive assessment of 
        measurement uncertainty by considering factors that may arise 
        from environmental conditions, operator influences, or other 
        unknown variables. If known, it can be specified here; 
        otherwise, the default value is None.
    k : int | float, optional
        The coverage factor for expanded uncertainty. It is used as a 
        multiplier to determine the expanded uncertainty based on the 
        standard uncertainty. The value of `k` is typically set to 
        reflect the desired confidence level in the  measurement 
        results. Default is 2, typical values are:
        - k=2 corresponds to a confidence interval of 95.45%
        - k=3 corresponds to a confidence interval of 99.73%
    tolerance_ratio : float, optional
        The fraction of the full tolerance used to set the adjusted
        limits for the Cg and Cgk calculations. Default is 0.2.
    q_ms_limit : float, optional
        The limit for the Q_MS value. If the Q_MS is below this limit,
        the measurement system is considered acceptable. 
        Default is 0.15.
    cg_limit : float, optional
        The limit for the Gage R&R study's Cg value. If the Cg value
        below this limit, the measurement system is considered
        unacceptable. Default is 1.33.
    cgk_limit : float, optional
        The limit for the Gage R&R study's Cgk value. If the Cgk value
        is below this limit, the measurement system is considered
        unacceptable. Default is 1.33.
    resolution_ratio_limit : float, optional
        The maximum allowed ratio of resolution to tolerance. A
        measurement system is considered acceptable when this ratio is
        at or below the limit. Default is 0.05.
    bias_corrected : bool, optional
        Indicates whether the bias is corrected for the Gage R&R study. 
        If True, the bias is not included in the measurement uncertainty; 
        otherwise, it is included. Default is False.
    
    Examples
    --------
    Run the following command in a jupyter notebook to get the html
    output of `gage` or you can also use `print(repr(gage))` instead:

    ```python
    import daspi as dsp
    df = dsp.load_dataset('grnr_layer_thickness')
    gage = dsp.GageStudyModel(
        source=df,
        target='result_gage',
        reference='reference',
        u_cal=df['U_cal'][0],
        tolerance=df['tolerance'][0],
        resolution=df['resolution'][0],)
    chart = dsp.GageStudyCharts(
            gage, stretch_figsize=1.5
        ).plot(
        ).stripes(
        ).label(
        ) # .save('path/to/file.png')
    gage # or print(repr(gage))
    ```

    Notes
    -----
    Unless `u_lin` is provided, linearity uncertainty is estimated only
    when there are more than two distinct reference values. The
    estimate is the square root of the difference between the linear
    regression residual sum of squares and the reference-level ANOVA
    residual sum of squares, divided by `n_references - 2`. It is zero
    for two or fewer reference values. The study bias is the signed
    bias with the greatest absolute magnitude among the reference-level
    GageEstimator instances.
    """
    __slots__ = (
        '_T_min_UMS',
        '_alpha',
        '_bias',
        '_bias_corrected',
        '_capabilities',
        '_df_u',
        '_gage',
        '_k',
        '_n_references',
        '_q_ms_limit',
        '_ref_gages',
        '_references_analysis',
        '_u_bi',
        '_u_evr',
        '_u_lin',
        '_u_ms',
        '_u_re',
        '_u_rest',
        'reference',
        'source',
        'target',)
    
    _T_min_UMS: float | None
    _alpha: float
    _bias: float | None
    _bias_corrected: bool
    _capabilities: DataFrame
    _df_u: DataFrame
    _gage: GageEstimator
    _k: int | float
    _n_references: int
    _q_ms_limit: float
    _ref_gages: list[GageEstimator]
    _references_analysis: DataFrame
    _u_bi: MeasurementUncertainty | None
    _u_evr: MeasurementUncertainty | None
    _u_lin: MeasurementUncertainty | None
    _u_ms: MeasurementUncertainty | None
    _u_re: MeasurementUncertainty | None
    _u_rest: MeasurementUncertainty | None
    reference: str
    """Reference column name for the measured parts. This column is also
    used to identify which measured values belong to which reference 
    part. If the column has missing values, the pandas method `ffill()` 
    is used to ensure that the column is filled. The uncertainty u_lin
    is determined if the column contains several reference values,
    unless a known measurement uncertainty is given with the argument
    `u_lin`."""
    source: DataFrame
    """Pandas DataFrame as tabular data in a long format used for the
    model."""
    target: str
    """Column name for source data holding the measurement values."""

    def __init__(
            self,
            source: DataFrame,
            target: str,
            reference: str,
            tolerance: float | SpecLimits | Specification,
            resolution: float | None,
            u_cal: MeasurementUncertainty | float,
            u_bi: MeasurementUncertainty | None = None,
            u_lin: MeasurementUncertainty | None = None,
            u_rest: MeasurementUncertainty | None = None,
            k: int | float = 2, # noqa: PYI041
            tolerance_ratio: float = 0.2,
            q_ms_limit: float = 0.15,
            cg_limit: float = 1.33,
            cgk_limit: float = 1.33,
            resolution_ratio_limit: float = 0.05,
            alpha: float = 0.05,
            bias_corrected: bool = False,) -> None:

        self.target = target
        self.reference = reference
        source = source[[target, reference]].copy()
        source[reference] = source[reference].ffill()
        self._n_references = source[reference].nunique()
        self.source = source
        self._u_re = None
        self._u_bi = u_bi
        self._u_lin = u_lin
        self._u_evr = None
        self._u_rest = u_rest
        self._u_ms = None
        self._T_min_UMS = None
        assert 0 < q_ms_limit < 1, (
            f'q_ms_limit must be greater than 0 and less than 1, '
            f'but {q_ms_limit} was provided.')
        self._q_ms_limit = q_ms_limit
        self._bias = None

        super().__init__(
            source=source,
            target=target,
            factors=[reference],
            covariates=[],
            alpha=alpha,
            order=1,
            fit_at_init=True,)
        
        self._gage = GageEstimator(
            samples=source[target] - source[reference],
            reference=0.0,
            u_cal=u_cal,
            tolerance=tolerance,
            resolution=resolution,
            tolerance_ratio=tolerance_ratio,
            agreement=2*k,
            cg_limit=cg_limit,
            cgk_limit=cgk_limit,
            resolution_ratio_limit=resolution_ratio_limit)

        self._ref_gages = []
        self._alpha = alpha
        self.k = k
        self._bias_corrected = bias_corrected
        self._captions = (
            STR['lm_table_caption_ref_gages'],
            STR['lm_table_caption_capabilities'],
            STR['lm_table_caption_mp_uncertainty'],)
        self._reset_tables_()
        self.print_formula = False
    
    @staticmethod
    def from_gage_estimators(
            gages: GageEstimator | list[GageEstimator],
            k: int | float = 2, # noqa: PYI041
            bias_corrected: bool = False) -> 'GageStudyModel':
        """Create a GageStudyModel from a list of GageEstimator 
        instances. This method is useful when you already have 
        GageEstimator instances and want to create a GageStudyModel 
        without needing to provide the source DataFrame and other 
        parameters again.
        
        Parameters
        ----------
        gages : GageEstimator | list[GageEstimator]
            A list of GageEstimator instances to create the model from.
        k : int | float, optional
            The coverage factor for expanded uncertainty. It is used as 
            a multiplier to determine the expanded uncertainty based on 
            the standard uncertainty. The value of `k` is typically set 
            to reflect the desired confidence level in the  measurement 
            results. Default is 2, typical values are:
            - k=2 corresponds to a confidence interval of 95.45%
            - k=3 corresponds to a confidence interval of 99.73%
        
        Returns
        -------
        GageStudyModel
            A new GageStudyModel instance created from the provided 
            GageEstimator instances.
        """
        if isinstance(gages, GageEstimator):
            gages = [gages]
        
        gage0 = gages[0]
        target = str(gage0.samples.name) or ANOVA.TARGET
        source = pd.DataFrame()
        for gage in gages:
            if not isinstance(gage, GageEstimator):
                raise TypeError(
                    f'Expected GageEstimator, got {type(gage).__name__}')
            data = gage.samples.to_frame(name=target)
            data[ANOVA.REFERENCE] = gage.reference
            source = pd.concat([source, data], axis=0, ignore_index=True)
        model = GageStudyModel(
            source=source,
            target=target,
            reference=ANOVA.REFERENCE,
            u_cal=max(g.u_cal for g in gages),
            tolerance=gage0.tolerance,
            resolution=gage0.resolution,
            cg_limit=gage0.cg_limit,
            cgk_limit=gage0.cgk_limit,
            tolerance_ratio=gage0.tolerance_ratio,
            resolution_ratio_limit=gage0.resolution_ratio_limit,
            k=k,
            bias_corrected=bias_corrected)
        model._ref_gages = gages
        return model
    
    @staticmethod
    def _ensure_tuple_(
            value: float | tuple[float, ...],
            n_values: int
            ) -> tuple[float, ...]:
        """Ensure that the given value is a tuple."""
        if isinstance(value, tuple):
            values = value
        elif isinstance(value, (list, set)):
            values = tuple(value)
        else:
            values = (value,) * n_values
        assert len(values) == n_values, (
            f'Expected {n_values} values, got {len(values)}. '
            f'Got {values=}')
        return values
    
    @property
    def gage(self) -> GageEstimator:
        """Returns the GageEstimator instances (read-only)."""
        return self._gage
    
    @property
    def ref_gages(self) -> list[GageEstimator]:
        """Returns a list of GageEstimator instances used in the model
        (read_only).

        If only one reference is used, it returns a list containing 
        one GageEstimator of that reference. If multiple references
        are used, it returns a list of GageEstimator instances for each
        reference part measured."""
        if not self._ref_gages:
            for reference, group in self.source.groupby(self.reference):
                gage = GageEstimator(
                    samples=group[self.target],
                    reference=float(reference), # type: ignore
                    u_cal=self.gage.u_cal,
                    tolerance=self.gage.tolerance,
                    resolution=self.gage.resolution,
                    tolerance_ratio=self.gage.tolerance_ratio,
                    agreement=self.gage.agreement,
                    cg_limit=self.gage.cg_limit,
                    cgk_limit=self.gage.cgk_limit,
                    resolution_ratio_limit=self.gage.resolution_ratio_limit,)
                self._ref_gages.append(gage)
        return self._ref_gages
    
    @property
    def bias_corrected(self) -> bool:
        """Whether the bias is corrected for the Gage R&R study. If 
        True, the bias itself is not included in the measurement 
        uncertainty; otherwise, it is."""
        return self._bias_corrected

    @property
    def bias(self) -> float:
        """Return the signed reference bias with greatest magnitude."""
        if self._bias is None:
            self._bias = max(
                (g.bias for g in self.ref_gages), key=abs)
        return self._bias

    @property
    def n_samples(self) -> int:
        """The number of samples used in the Gage study (read-only)."""
        return self.gage.n_filtered

    @property
    def n_references(self) -> int:
        """Get the amount of references used in the study (read-only)."""
        return self._n_references

    @property
    def n_replications(self) -> int:
        """Return the integer-average replications per reference.

        This equals the replication count for every reference only when
        the study is balanced.
        """
        return self.n_samples // self.n_references

    @property
    def tolerance(self) -> float:
        """Returns the tolerance of the first GageEstimator instance 
        (read-only)."""
        return self.gage.tolerance
    
    @property
    def resolution(self) -> float:
        """Returns the resolution of the first GageEstimator instance
        (read-only)."""
        return self.gage.resolution

    @property
    def k(self) -> int | float:
        """Get the coverage factor `k` used in uncertainty 
        calculations.

        This property returns the coverage factor, which is a multiplier 
        used to determine the expanded uncertainty based on the standard 
        uncertainty. The value of `k` is typically set to reflect the 
        desired confidence level in the measurement results.

        Set the coverage factor with a positive number, typical values 
        are:
        - k=2 corresponds to a confidence interval of 95.45%
        - k=3 corresponds to a confidence interval of 99.73%
        """
        return self._k
    
    @k.setter
    def k(self, k: int | float) -> None: # noqa: PYI041
        assert k > 0, f'k must be positive, typically 2 or 3. Got {k=}'
        self._k = k
        self._reset_tables_()
    
    @property
    def u_cal(self) -> MeasurementUncertainty:
        """The expanded uncertainty of the calibration."""
        return self.gage.u_cal
    
    @property
    def u_re(self) -> MeasurementUncertainty:
        """The uncertainty of the resolution of the testing system
        (read-only)."""
        if self._u_re is None:
            self._u_re = MeasurementUncertainty(
                error_limit=self.resolution / 2,
                distribution='rectangular',
                k=self.k)
        return self._u_re
    
    @property
    def u_bi(self) -> MeasurementUncertainty:
        """The uncertainty of the bias of the testing system (read-only)."""
        if self._u_bi is None:
            if self.bias_corrected:
                self._u_bi = MeasurementUncertainty(standard=0, k=self.k)
            else:
                self._u_bi = MeasurementUncertainty(
                    error_limit=abs(self.bias),
                    distribution='rectangular',
                    k=self.k)
        return self._u_bi

    @property
    def u_lin(self) -> MeasurementUncertainty:
        """Return regression lack-of-fit uncertainty for linearity.

        It is estimated only when more than two references are available;
        otherwise the automatically calculated standard uncertainty is 0.
        """
        if self._u_lin is None:
            if self.n_references > 2:
                y = self.source[self.target]
                x = self.source[self.reference]
                ss_lin = (
                    sum(sm.OLS(y, sm.add_constant(x)).fit().resid**2)
                    - self.anova()['SS']['Residual'])
                s_lin = (ss_lin / (self.n_references - 2))**0.5
            else:
                s_lin = 0
            self._u_lin = MeasurementUncertainty(standard=s_lin, k=self.k)
        return self._u_lin
    
    @property
    def u_evr(self) -> MeasurementUncertainty:
        """The uncertainty of the expanded variance ratio of the testing
        system (read-only)."""
        if self._u_evr is None:
            self._u_evr = MeasurementUncertainty(
                standard=self.anova()['MS']['Residual']**0.5,
                k=self.k)
        return self._u_evr
    
    @property
    def u_rest(self) -> MeasurementUncertainty:
        """The uncertainty of the repeatability of the testing system
        (read-only)."""
        if self._u_rest is None:
            self._u_rest = MeasurementUncertainty(standard=0, k=self.k)
        return self._u_rest
    
    @property
    def u_ms(self) -> MeasurementUncertainty:
        """The uncertainty of the measurement system (read-only)."""
        if self._u_ms is None:
            self._u_ms = self.u_cal.combine_with(
                max(self.u_re, self.u_evr),
                self.u_bi,
                self.u_lin,
                self.u_rest)
        return self._u_ms
    
    @property
    def q_ms_limit(self) -> float:
        """Get the provided limit for the Q_MS as float between 0 and 1
        (read-only)."""
        return self._q_ms_limit
    
    @property
    def T_min_UMS(self) -> float:
        """The minimum allowed tolerance for this testing system based
        on the uncertainty (read-only)."""
        if self._T_min_UMS is None:
            self._T_min_UMS = 2 * self.u_ms.expanded / self.q_ms_limit
        return self._T_min_UMS
    
    def references_analysis(self) -> DataFrame:
        """Returns a DataFrame with the analysis of the reference 
        parts. 
        
        The analysis includes the GageEstimator statistics for each 
        reference part, such as Cg, Cgk, resolution ratio, and bias.

        Returns
        -------
        DataFrame
            Analysis of the reference parts with GageEstimator 
            statistics.
        
        Examples
        --------

        ```python
        import daspi as dsp
        df = dsp.load_dataset('grnr_layer_thickness')
        gage = dsp.GageStudyModel(
            source=df,
            target='result_gage',
            reference='reference',
            u_cal=df['U_cal'][0],
            tolerance=df['tolerance'][0],
            resolution=df['resolution'][0],)
        print(gage.references_analysis())
        ```

        ```console
             Ref     mean     Bias         s      R
        1  0.101  0.10066 -0.00034  0.000688  0.003
        ```
        """
        if not self._references_analysis.empty:
            return self._references_analysis
        
        column_names = ANOVA.REFERENCE_ANALYSIS_COLNAMES
        self._references_analysis = pd.DataFrame({
            column_names[0]: [g.reference for g in self.ref_gages],
            column_names[1]: [g.mean for g in self.ref_gages],
            column_names[2]: [g.bias for g in self.ref_gages],
            column_names[3]: [g.std for g in self.ref_gages],
            column_names[4]: [g.R for g in self.ref_gages],},
            index=[i + 1 for i in range(len(self.ref_gages))],)
        
        return self._references_analysis

    def capabilities(self) -> DataFrame:
        """Returns a DataFrame with the capabilities of the measurement 
        system. 
        
        The capabilities include Cg, Cgk, and the ratio of resolution
        the .

        Returns
        -------
        DataFrame
            Capabilities for Cp, Cpk, Cg, Cgk and the ratio of 
            resolution to standard deviation.
        
        Examples
        --------

        ```python
        import daspi as dsp
        df = dsp.load_dataset('grnr_layer_thickness')
        gage = dsp.GageStudyModel(
            source=df,
            target='result_gage',
            reference='reference',
            u_cal=df['U_cal'][0],
            tolerance=df['tolerance'][0],
            resolution=df['resolution'][0],)
        print(gage.capabilities())
        ```

        ```console
                    Value  Limit  Capable     T_min
        Cg        2.179005   1.33     True  0.018311
        Cgk       1.932051   1.33     True  0.021711
        RE_ratio  0.033333   0.05     True  0.020000
        U_MS      0.096371   0.15     True  0.019274
        p_BI      0.001024   0.05    False       NaN
        ```
        """
        if not self._capabilities.empty:
            return self._capabilities
        
        g = self.gage
        q_ms = self.u_ms.quality_indicator(self.tolerance)
        self._capabilities  = pd.DataFrame({
            ANOVA.CAPABILITY_COLNAMES[0]: [
                g.cg,
                g.cgk,
                g.resolution_ratio,
                q_ms,
                g.p_bias],
            ANOVA.CAPABILITY_COLNAMES[1]: [
                g.cg_limit,
                g.cgk_limit,
                g.resolution_ratio_limit, 
                self.q_ms_limit,
                self._alpha],
            ANOVA.CAPABILITY_COLNAMES[2]: [
                None if g.cg is None else (g.cg >= g.cg_limit),
                g.cgk >= g.cgk_limit,
                g.resolution_ratio <= g.resolution_ratio_limit,
                q_ms <= self.q_ms_limit,
                g.p_bias >= self._alpha],
            ANOVA.CAPABILITY_COLNAMES[3]: [
                g.T_min_cg,
                g.T_min_cgk,
                g.T_min_res,
                self.T_min_UMS,
                None]},
            index=ANOVA.CAPABILITY_ROWS)

        return self._capabilities

    def uncertainties(self) -> DataFrame:
        """Returns a DataFrame with the uncertainties for the 
        measurement system.

        The table contains the following rows:

        - CAL: Calibration uncertainty
        - RE: Resolution uncertainty
        - BI: Bias uncertainty
        - LIN: Linearity uncertainty
        - EVR: Equipment Variation on the Reference
        - REST: Other known and provided uncertainty
        - MS: Measurement System uncertainty

        The table contains the following columns:

        - u: The measurement uncertainty for the respective components
        - U: The expanded uncertainty as k * u
        - Q: The Quality Indicator serves as a quality indicator for the 
          measurement process, reflecting how well the measurement 
          system performs in relation to the specified requirements and 
          tolerances.
        - rank: The rank of the uncertainty component, where a lower
          rank indicates a more significant contribution to the overall 
          uncertainty.

        Returns
        -------
        DataFrame
            Uncertainties for CAL, RE, BI, LIN, EVR, REST, MS.
        
        Examples
        --------

        ```python
        import daspi as dsp
        df = dsp.load_dataset('grnr_layer_thickness')
        gage = dsp.GageStudyModel(
            source=df,
            target='result_gage',
            reference='reference',
            u_cal=df['U_cal'][0],
            tolerance=df['tolerance'][0],
            resolution=df['resolution'][0],)
        print(gage.uncertainties())
        ```

        ```console
                     u         U         Q  rank
        CAL   0.000100  0.000200  0.013333   4.0
        RE    0.000289  0.000577  0.038490   2.0
        BI    0.000196  0.000393  0.026173   3.0
        LIN   0.000000  0.000000  0.000000   NaN
        EVR   0.000688  0.001377  0.091785   1.0
        REST  0.000000  0.000000  0.000000   NaN
        MS    0.000723  0.001446  0.096371   NaN
        ```
        """
        if not self._df_u.empty:
            return self._df_u
        
        _us = tuple(
            getattr(self, f'u_{r.lower()}') for r in ANOVA.UNCERTAINTY_ROWS_MS)
        cols=ANOVA.UNCERTAINTY_COLNAMES
        rows=ANOVA.UNCERTAINTY_ROWS_MS
        df_u = pd.DataFrame({
            cols[0]: [u.standard for u in _us],
            cols[1]: [u.expanded for u in _us],
            cols[2]: [u.quality_indicator(self.tolerance) for u in _us]},
            index=rows)
        mask = (df_u.index != rows[-1]) & (df_u[cols[0]] > 0) 
        df_u.loc[mask, cols[3]] = df_u.loc[mask, cols[0]].rank(ascending=False)
        self._df_u = df_u
        return self._df_u
    
    def anova(
            self,
            typ: Literal['', 'I', 'II', 'III'] = 'I',
            vif: bool = False) -> DataFrame:
        return super().anova(typ, vif)
    
    def _dfs_repr_(self) -> list[DataFrame]:
        dfs = [
            self.references_analysis(),
            self.capabilities(),
            self.uncertainties(),]
        return dfs
    
    def _reset_tables_(self) -> None:
        """Reset the internal tables for reference analysis,
        capabilities and uncertainties."""
        super()._reset_tables_()
        self._references_analysis = pd.DataFrame()
        self._capabilities = pd.DataFrame()
        self._df_u = pd.DataFrame()


class GageRnRModel(LinearModel):
    """A linear regression model for Gage Repeatability and 
    Reproducibility (Gage R&R) analysis.
    
    Parameters
    ----------
    source : pandas DataFrame
        Pandas DataFrame as tabular data in a long format used for the
        model.
    target : str
        Column name for source data holding the measurement values.
    part : str
        Column name for the parts variable (unit under test).
    gage : GageStudyModel
        The provided GageStudyModel instance contains the measurement 
        system's statistics. This class corresponds to measurement 
        system analysis type 1. To calculate the uncertainty for 
        linearity, provide multiple reference parts in the
        `GageStudyModel` instance.
    u_av : str | None, optional
        Column name of the variable that identifies the operator for 
        type 2 Gage R&R. If the operator has no influence (MSA Typ III)
        and was therefore not included in the data acquisition, set
        `u_av` to `None`. In this case, it is recommended to record 
        multiple locations, multiple part holders, or other possible 
        changes to the measuring system and specify them in `u_gv`.
        Default is None.
    u_gv: str | None, optional
        Specifies the measurement uncertainty of gage ss, which 
        reflects the comparability of the measurement system. This 
        uncertainty is determined based on the data. To account for this 
        uncertainty, provide the column name containing the categorical 
        variables for the different measurement systems, test nests, or 
        similar. If not specified, the default is None.
    u_t: MeasurementUncertainty | str | None, optional
        Indicates the measurement uncertainty related to temperature 
        dependence. This uncertainty can be assessed using the data 
        (Method A) or specified directly if known (Method B).

        - Method A: Enter the column name containing the categorical 
          variables for different temperatures.
        - Method B: Specify a MeasurementUncertainty instance directly.

        If neither method is applied, the default is None.
    u_stab: str | None, optional
        Represents the measurement uncertainty related to the stability 
        of the measurement system. This uncertainty is determined from 
        the data. To include this uncertainty, enter the column name 
        containing the categorical variables for the relevant 
        conditions. If not specified, the default is None.
    u_obj: MeasurementUncertainty | str | None, optional
        Specifies the measurement uncertainty associated with the 
        inhomogeneity of the object. This uncertainty can be determined 
        from the data (Method A) or directly specified if known 
        (Method B).

        - Method A: Provide the column name containing the relevant 
          categorical variables for calculation from the data.
        - Method B: Specify a MeasurementUncertainty instance directly.

        If neither method is applied, the default is None.
    u_rest: MeasurementUncertainty | None, optional
        Accounts for uncertainties not covered by the parameters above. 
        This parameter considers additional sources of uncertainty that 
        may impact the overall measurement, such as environmental 
        conditions, operator influences, or other unknown variables. If 
        known, specify the uncertainty here; otherwise, the default is
        None.
    fit_at_init : bool, optional
        If True, the model is fitted at initialization. Otherwise, the
        model is fitted after calling the `fit` method. Default is True.
    
    Examples
    --------
    If you run the following code in a Jupyter Notebook cell, all tables
    will be calculated and output in an HTML format:

    ```python
    import daspi as dsp
    df = dsp.load_dataset('grnr_layer_thickness')
    gage = dsp.GageStudyModel(
        source=df,
        target='result_gage',
        reference='reference',
        u_cal=df['U_cal'][0],
        tolerance=df['tolerance'][0],
        resolution=df['resolution'][0],)
    rnr_model = dsp.GageRnRModel(
        source=df,
        target='result_rnr',
        part='part',
        gage=gage,
        u_av='operator')
    rnr_model # or print(repr(rnr_model))
    ```
    
    References
    ----------
    The calculations are done based on the following references:
    
    [1] Dr. Bill McNeese, BPI Consulting, LLC (09.2012)
    https://www.spcforexcel.com/knowledge/measurement-systems-analysis-gage-rr/anova-gage-rr-part-2/
    
    [2] Minitab, LLC (2025)
    https://support.minitab.com/de-de/minitab/help-and-how-to/quality-and-process-improvement/measurement-system-analysis/how-to/gage-study/crossed-gage-r-r-study/methods-and-formulas/gage-r-r-table/
    
    [3] Curt Ronniger, Software für Statistik, Schulungen und Consulting (2025)
    https://www.versuchsmethoden.de/Mess-System-Analyse.pdf

    [4] VDA Band 5, Mess- und Prüfprozesse. Eignung, Planung und Management
    (Juli 2021) 3. überarbeitete Auflage

    Notes
    -----
    Variance components returned by `rnr()` require a complete, balanced
    crossed design after rows with missing values are excluded. The model
    estimates main effects and two-factor interactions; higher-order
    interactions are not separately estimated.
    """

    __slots__ = (
        '_df_u',
        '_df_ump',
        '_df_ums',
        '_evaluate_ia',
        '_gage',
        '_k',
        '_n_samples',
        '_rnr',
        '_rnr_excluded_interactions',
        '_u_av',
        '_u_evo',
        '_u_gv',
        '_u_ia',
        '_u_mp',
        '_u_obj',
        '_u_rest',
        '_u_stab',
        '_u_t',
        'has_operator',
        'n_levels',
        'part',
        'u_map',
        )
    
    _df_u: DataFrame
    _df_ump: DataFrame
    _df_ums: DataFrame
    _evaluate_ia: bool | Literal['auto']
    _gage: GageStudyModel
    _k: int | float
    _n_samples: int
    _rnr_excluded_interactions: set[str]
    _rnr: DataFrame
    _u_av: MeasurementUncertainty | str | None
    _u_evo: MeasurementUncertainty | None
    _u_gv: MeasurementUncertainty | str | None
    _u_ia: MeasurementUncertainty | None
    _u_mp: MeasurementUncertainty | None
    _u_obj: MeasurementUncertainty | str | None
    _u_rest: MeasurementUncertainty | None
    _u_stab: MeasurementUncertainty | str | None
    _u_t: MeasurementUncertainty | str | None
    has_operator: bool
    """Indicates whether the model has an operator variable."""
    n_levels: 'Series[int]'
    """Series with the number of levels for each variable. The amount
    of replications are stored under equipment variation 'EV'."""
    part: str
    """Column name of the part (unit under test) variable."""
    u_map: dict[str, str]
    """dictionary for mapping original names of uncertainties in the 
    source data to the uncertainty abbreviations used in the model."""

    def __init__(
            self,
            source: DataFrame,
            target: str,
            part: str,
            gage: GageStudyModel,
            u_av: str | None = None,
            u_gv: str | None = None,
            u_t: MeasurementUncertainty | str | None = None,
            u_stab: str | None = None,
            u_obj: MeasurementUncertainty | str | None = None,
            u_rest: MeasurementUncertainty | None = None,
            fit_at_init: bool = True,
            ) -> None:
        assert u_av or u_gv, (
            'Either the u_av (operator) or the u_gv (gage variation) '
            'must be specified')
        
        self.part = part
        self.has_operator = bool(u_av)
        self._gage = gage
        self.k = gage.k
        self._u_evo = None
        self._u_av = u_av
        self._u_gv = u_gv
        self._u_ia = None
        self._u_t = u_t
        self._u_stab = u_stab
        self._u_obj = u_obj
        self._u_rest = u_rest
        self._u_mp = None
        self._evaluate_ia = 'auto'
        self._rnr_excluded_interactions = set()
        u_old = (part, u_av, u_gv, u_t, u_stab, u_obj)
        u_new = ('PV', 'AV', 'GV', 'T', 'STAB', 'OBJ')
        self.u_map = {
            old: new for old, new in zip(u_old, u_new) if isinstance(old, str)}
        factors = list(self.u_map.keys())
        complete_source = source[[target, *factors]].dropna()
        self._n_samples = len(complete_source)
        self.n_levels = complete_source[factors].nunique().rename(self.u_map)
        self.n_levels[ANOVA.EV] = self.n_samples // np.prod(self.n_levels) # type: ignore
            
        super().__init__(
            source=source,
            target=target,
            factors=factors,
            order=2,
            fit_at_init=fit_at_init)
        self._captions = (
            STR['lm_table_caption_summary'],
            STR['lm_table_caption_anova'],
            STR['lm_table_caption_rnr'],
            STR['lm_table_caption_ms_uncertainty'],
            STR['lm_table_caption_mp_uncertainty'],)
        self._reset_tables_()
        self.print_formula = False
    
    @property
    def n_samples(self) -> int:
        """The number of samples used in the Gage R&R study (read-only)."""
        return self._n_samples
    
    @property
    def gage(self) -> GageStudyModel:
        """The provided GageModel instances contains the measurement 
        system's statistics. This classes corresponds to measurement 
        system analysis type 1 (read-only)."""
        return self._gage
    
    @property
    def df_u(self) -> DataFrame:
        """Get the data frame with the whole uncertainty budget as the
        combination of the data frames of MS and MP (`df_ums` and 
        `df_ump`). If the uncertainties are not calculated yet, the
        method `uncertainties()` is called (read-only)."""
        if self._df_u.empty:
            self.uncertainties()
        return self._df_u

    @property
    def df_ums(self) -> DataFrame:
        """Get the data frame with the measurement uncertainty of the 
        measurement system as gage study type 1. If the uncertainties 
        are not calculated yet, the method `uncertainties()` is called 
        (read-only)."""
        if self._df_ums.empty:
            self.uncertainties()
        return self._df_ums

    @property
    def df_ump(self) -> DataFrame:
        """Get the data frame with the measurement uncertainty of the 
        measurement process as gage study type 2 or 3. If the 
        uncertainties are not calculated yet, the method 
        `uncertainties()` is called (read-only)."""
        if self._df_ump.empty:
            self.uncertainties()
        return self._df_ump
    
    @property
    def k(self) -> int | float:
        """The coverage factor for the expanded measurement uncertainty."""
        return self._k
    
    @k.setter
    def k(self, k: int | float) -> None: # noqa: PYI041
        assert k > 0, f'k must be greater than 0, got {k}'
        if hasattr(self, '_df_u') and k != getattr(self, '_k', 0):
            self._df_u = pd.DataFrame()
        self._k = k
    
    @property
    def interactions(self) -> list[str]:
        """Get the interaction parameter names if interaction is present 
        in the fitted model (read-only)."""
        return [p for p in self.parameters if ANOVA.SEP in p]
    
    @property
    def tolerance(self) -> float:
        """The tolerance of the specification (read-only)."""
        return self.gage.tolerance
    
    @property
    def u_evo(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the equipment variation 
        (repeatability) on the object (read-only)."""
        if self._u_evo is None:
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_evo = MeasurementUncertainty(
                standard=rnr['s'][ANOVA.EV],
                k=self.k)
        return self._u_evo
    
    @property
    def u_av(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the appraiser ss 
        (comparability of operators) (read-only)."""
        if self._u_av is None or isinstance(self._u_av, str):
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_av = MeasurementUncertainty(
                standard=rnr['s'].get(ANOVA.AV, 0),
                k=self.k)
        return self._u_av
    
    @property
    def u_gv(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the gage ss 
        (compareability of measurement system) (read-only)."""
        if self._u_gv is None:
            self._u_gv = MeasurementUncertainty(standard=0, k=self.k)
        elif isinstance(self._u_gv, str):
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_gv = MeasurementUncertainty(
                standard=rnr['s'].get(ANOVA.GV, 0),
                k=self.k)
        return self._u_gv

    @property
    def u_ia(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the interaction 
        (read-only)."""
        if self._u_ia is None:
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_ia = MeasurementUncertainty(
                standard=rnr['s'].get(ANOVA.IA, 0),
                k=self.k)
        return self._u_ia
    
    @property
    def u_t(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the temperature
        (read-only)."""
        if self._u_t is None:
            self._u_t = MeasurementUncertainty(standard=0, k=self.k)
        elif isinstance(self._u_t, str):
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_t = MeasurementUncertainty(
                standard=rnr['s'].get('T', 0),
                k=self.k)
        return self._u_t

    @property
    def u_stab(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the stability over time
        (read-only)."""
        if self._u_stab is None:
            self._u_stab = MeasurementUncertainty(standard=0, k=self.k)
        elif isinstance(self._u_stab, str):
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_stab = MeasurementUncertainty(
                standard=rnr['s'].get('STAB', 0),
                k=self.k)
        return self._u_stab
    
    @property
    def u_obj(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the inhomogeneity of the 
        object (read-only)."""
        if self._u_obj is None:
            self._u_obj = MeasurementUncertainty(standard=0, k=self.k)
        elif isinstance(self._u_obj, str):
            rnr = self.rnr(evaluate_ia=self._evaluate_ia)
            self._u_obj = MeasurementUncertainty(
                standard=rnr['s'].get('OBJ', 0),
                k=self.k)
        return self._u_obj
    
    @property
    def u_rest(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the remaining 
        (read-only)."""
        if self._u_rest is None:
            self._u_rest = MeasurementUncertainty(standard=0, k=self.k)
        return self._u_rest

    @property
    def u_ms(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the measurement system
        (read-only)."""
        return self.gage.u_ms
    
    @property
    def u_mp(self) -> MeasurementUncertainty:
        """Get the measurement uncertainty of the measurement process
        (read-only)."""
        if self._u_mp is None:
            self._u_mp = self.gage.u_cal.combine_with(
                max(self.gage.u_re, self.gage.u_evr, self.u_evo),
                self.gage.u_bi,
                self.gage.u_lin,
                self.gage.u_rest,
                self.u_av,
                self.u_gv,
                self.u_ia,
                self.u_t,
                self.u_obj,
                self.u_stab,
                self.u_rest,)
        return self._u_mp

    def anova(
            self,
            typ: Literal['', 'I', 'II', 'III'] = 'I',
            vif: bool = False) -> DataFrame:
        return super().anova(typ, vif)
    
    def _ems_divisor(self, name: str) -> int:
        """Get the divisor for the mean square estimation for the
        specified name."""
        return int(np.prod(self.n_levels[self.n_levels.index != name]))

    def _balanced_factor_levels_(self) -> 'Series[int]':
        """Return factor levels and replications for a complete balanced 
        study.
        
        This method ensures that the design is balanced and complete,
        and returns the number of levels for each factor along with the
        number of replications for the experimental units.
        """
        factor_names = list(self.u_map)
        factor_columns = [self.feature_map[name] for name in factor_names]
        target_column = self.target_map[self.target]
        data = self.data[[*factor_columns, target_column]].dropna()
        if data.empty:
            raise ValueError(
                'Gage R&R variance components require a balanced, complete '
                'crossed design.')

        counts = data.groupby(factor_columns, observed=True).size()
        levels = pd.Series({
            self.u_map[name]: int(data[column].nunique())
            for name, column in zip(factor_names, factor_columns)
        }, dtype='int64')
        expected_cells = int(np.prod(levels))
        if len(counts) != expected_cells or counts.nunique() != 1:
            raise ValueError(
                'Gage R&R variance components require a balanced, complete '
                'crossed design.')

        levels[ANOVA.EV] = int(counts.iloc[0])
        return levels

    def _invalidate_rnr_uncertainties_(self) -> None:
        """Clear uncertainty values that depend on the interaction
        model.
        
        The method resets all uncertainty attributes related to the R&R 
        analysis.
        """
        self._u_evo = None
        self._u_ia = None
        self._u_mp = None
        for attribute, name in (
                ('_u_av', ANOVA.AV),
                ('_u_gv', ANOVA.GV),
                ('_u_t', 'T'),
                ('_u_stab', 'STAB'),
                ('_u_obj', 'OBJ')):
            for factor, mapped_name in self.u_map.items():
                if mapped_name == name:
                    setattr(self, attribute, factor)
                    break
        self._df_u = pd.DataFrame()
        self._df_ump = pd.DataFrame()
        self._df_ums = pd.DataFrame()

    def rnr(
            self,
            evaluate_ia: bool | Literal['auto'] = 'auto'
            ) -> DataFrame:
        """Get the Gage R&R analysis results as table.
        
        The table contains the following rows:

        - R&R: The sum of repeatability, included reproducibility factors,
          and (when evaluated) interaction.
        - EV: The repeatability component (Equipement Variation).
        - AV, GV, T, STAB, OBJ: Estimated components for the corresponding
          appraiser, gage, temperature, stability, and object factors,
          when supplied as data columns.
        - IA: The sum of included two-factor interaction components,
          present only when interactions are evaluated.
        - PV: The part-to-part component.
        - Total: The sum of all reported variance components.

        The table contains the following columns:

        - MS: The variance estimation.
        - MS/Total: The estimated variance divided by the total variance.
        - s: The standard deviation as square root of the variance.
        - 6s: The 6 times the standard deviation.
        - 6s/Total: The 6 times the standard deviation divided by the 
            total 6 times the standard deviation.
        - 6s/Tolerance: The 6 times the standard deviation divided by 
            the tolerance.

        Parameters
        ----------
        evaluate_ia: bool | Literal['auto'] = 'auto'
            Whether to include two-factor interaction terms in the
            analysis. If 'auto', all interactions are included when at
            least one is significant; otherwise, all are excluded and
            the model is refit without them. Interactions excluded by a
            previous `rnr(evaluate_ia=False)` call are restored by a
            later call with `evaluate_ia=True`.

        Returns
        -------
        DataFrame
            The Gage R&R analysis results as table.

        Examples
        --------

        ```python
        import daspi as dsp
        df = dsp.load_dataset('grnr_layer_thickness')
        gage = dsp.GageStudyModel(
            source=df,
            target='result_gage',
            reference='reference',
            u_cal=df['U_cal'][0],
            tolerance=df['tolerance'][0],
            resolution=df['resolution'][0],)
        rnr_model = dsp.GageRnRModel(
            source=df,
            target='result_rnr',
            part='part',
            gage=gage,
            u_av='operator')
        print(rnr_model.rnr())
        ```

        ```console
                         MS  MS/Total         s        6s  6s/Total  6s/Tolerance
        R&R    6.736111e-07   0.02248  0.000821  0.004924  0.149932      0.164148
        EV     6.736111e-07   0.02248  0.000821  0.004924  0.149932      0.164148
        AV     0.000000e+00   0.00000  0.000000  0.000000  0.000000      0.000000
        Part   2.929174e-05   0.97752  0.005412  0.032473  0.988696      1.082437
        Total  2.996535e-05   1.00000  0.005474  0.032844  1.000000      1.094812
        ```
        
        Notes
        -----
        The mean squarse used for the calculation of the variances are
        computed using the `anova` method. The variance components are 
        then calculated as follows. The calculations require a complete,
        balanced crossed design after rows containing missing factor or
        target values are omitted. For multiple factors, the fitted
        model includes main effects and two-factor interactions only;
        higher-order interactions are part of the residual variation.

        **Standard two-factor part/operator study with interaction:**

        $$
        s^2_{EV} = MS_{EV} = MS_{residual}
        $$

        $$
        s^2_{operator} = \\frac{MS_{operator} - MS_{IA}}{n_{parts} n_{replication}}
        $$

        $$
        s^2_{IA} = \\frac{MS_{IA} - MS_{EV}}{n_{replication}}
        $$

        $$
        s^2_{Part} = \\frac{MS_{Part} - MS_{IA}}{n_{operator} n_{replication}}
        $$

        $$
        s^2_{AV} = s^2_{operator} + s^2_{IA}
        $$

        **Standard two-factor part/operator study without interaction:**

        $$
        s^2_{EV} = MS_{EV} = MS_{residual}
        $$

        $$
        s^2_{operator} = \\frac{MS_{operator} - MS_{EV}}{n_{parts} n_{replication}}
        $$

        $$
        s^2_{part} = \\frac{MS_{part} - MS_{EV}}{n_{operator} n_{replication}}
        $$

        For this standard two-factor study:

        $$
        s^2_{RnR} = s^2_{EV} + s^2_{AV}
        $$

        $$
        s^2_{total} = s^2_{RnR} + s^2_{part}
        $$

        For multiple factors, each included two-factor interaction `i:j`
        is estimated as:

        $$
        s^2_{i:j} =
        \\frac{MS_{i:j} - MS_{EV}}
        {n_{replication} \\prod_{k \\notin \\{i,j\\}} n_k}
        $$

        For a main factor `i`, its component is:

        $$
        s^2_i =
        \\frac{MS_i - MS_{EV}
        - \\sum_{j: i:j\\text{ is included}} (MS_{i:j} - MS_{EV})}
        {n_{replication} \\prod_{j \\ne i} n_j}
        $$

        Each interaction contributes only to the main effects that
        participate in it.

        For all supported designs, the R&R component is the sum of EV,
        all non-part main-effect components, and IA when interactions
        are evaluated. The total component is R&R plus PV.
        Negative component estimates are reported as zero.
        """
        if not self._rnr.empty and self._evaluate_ia == evaluate_ia:
            return self._rnr
        
        if evaluate_ia == 'auto':
            evaluate_ia = self.has_significant_interactions()
        assert evaluate_ia in (True, False), (
            f'evaluate_ia must be True, False, or auto, got {evaluate_ia}')
        if self._evaluate_ia != evaluate_ia:
            self._invalidate_rnr_uncertainties_()
        self._evaluate_ia = evaluate_ia

        idx_map = {ANOVA.RESIDUAL: ANOVA.EV} | self.u_map
        idx_rnr_sum = (
            [ANOVA.EV]
            + [n for n in self.u_map.values() if n != ANOVA.PV]
            + [ANOVA.IA])
        idx_order = [ANOVA.RNR] + idx_rnr_sum + [ANOVA.PV, ANOVA.TOTAL]
        columns = ANOVA.RNR_COLNAMES
        self.n_levels = self._balanced_factor_levels_()
        if self._evaluate_ia and self._rnr_excluded_interactions:
            self.excluded.difference_update(self._rnr_excluded_interactions)
            self._rnr_excluded_interactions.clear()
            self.fit()
        elif not self._evaluate_ia:
            idx_rnr_sum.remove(ANOVA.IA)
            idx_order.remove(ANOVA.IA)
            original_excluded = self.excluded.copy()
            for parameter in self.interactions:
                self.eliminate(parameter)
            self._rnr_excluded_interactions.update(
                self.excluded - original_excluded)
            if self.excluded != original_excluded:
                self.fit()

        anova = self.anova().copy().rename(index=idx_map)
        ms = anova['MS']
        ms_error = ms[ANOVA.EV]
        ems: dict[str, float] = {ANOVA.EV: ms_error}
        interaction_adjustments = {name: 0.0 for name in self.u_map.values()}
        if self._evaluate_ia:
            levels = self.n_levels.drop(index=ANOVA.EV)
            interaction_components = []
            for interaction in self.interactions:
                factors = tuple(
                    self.u_map.get(name, name)
                    for name in interaction.split(ANOVA.SEP))
                if len(factors) != 2:
                    raise ValueError(
                        'Gage R&R variance components support '
                        'two-factor interactions only.')
                divisor = int(
                    self.n_levels[ANOVA.EV]
                    * np.prod(levels[~levels.index.isin(factors)]))
                component = (ms[interaction] - ms_error) / divisor
                interaction_components.append(max(0.0, component))
                adjustment = ms[interaction] - ms_error
                for factor in factors:
                    interaction_adjustments[factor] += adjustment
            ems[ANOVA.IA] = sum(interaction_components)

        for name in self.u_map.values():
            error_adjustment = ms_error + interaction_adjustments[name]
            ems[name] = (
                ms[name] - error_adjustment) / self._ems_divisor(name)

        rnr = pd.DataFrame(
            columns=ANOVA.RNR_COLNAMES,
            index=idx_order)
        rnr[columns[0]] = pd.Series(ems).clip(lower=0)
        rnr.loc[ANOVA.TOTAL, :] = rnr.sum()
        rnr.loc[ANOVA.RNR, :] = rnr.loc[idx_rnr_sum, :].sum()
        rnr[columns[1]] = rnr[columns[0]] / rnr[columns[0]][ANOVA.TOTAL]
        rnr[columns[2]] = np.sqrt(rnr[columns[0]])
        rnr[columns[3]] = 6 * rnr[columns[2]]
        rnr[columns[4]] = rnr[columns[3]] / rnr[columns[3]][ANOVA.TOTAL]
        rnr[columns[5]] = rnr[columns[3]] / self.tolerance

        self._rnr = rnr
        return self._rnr
    
    def uncertainties(self) -> DataFrame:
        """The uncertainties of the measurement system.
        
        The table contains the following rows:

        - RE: Resolution uncertainty
        - BI: Bias uncertainty
        - EVR: Equipment variation on the Reference (repeatability) 
        - MS: Measurement System uncertainty
        - EVO: Equipement Variation on the Object(repeatability)
        - AV: Appraiser Variation uncertainty
        - IA: Interaction uncertainty
        - MP: Measurement Process (or Precision) uncertainty

        The table contains the following columns:

        - u: The measurement uncertainty for the respective components
        - U: The expanded uncertainty as k * u
        - Q: The Quality Indicator serves as a quality indicator for the 
          measurement process, reflecting how well the measurement 
          system performs in relation to the specified requirements and 
          tolerances.
        - rank: The rank of the uncertainty component, where a lower
          rank indicates a more significant contribution to the overall 
          uncertainty.

        Returns
        -------
        u : pandas.DataFrame
            The uncertainties of the measurement system.
        
        Examples
        --------

        ```python
        import daspi as dsp
        df = dsp.load_dataset('grnr_layer_thickness')
        gage = dsp.GageStudyModel(
            source=df,
            target='result_gage',
            reference='reference',
            u_cal=df['U_cal'][0],
            tolerance=df['tolerance'][0],
            resolution=df['resolution'][0],)
        rnr_model = dsp.GageRnRModel(
            source=df,
            target='result_rnr',
            part='part',
            gage=gage,
            u_av='operator')
        model.uncertainties()
        print(model.df_u)
        ```

        ```console
                        u         U         Q  rank
        CAL      0.000100  0.000200  0.013333   5.0
        RE       0.000289  0.000577  0.038490   3.0
        BI       0.000196  0.000393  0.026173   4.0
        LIN      0.000000  0.000000  0.000000   NaN
        EVR      0.000688  0.001377  0.091785   2.0
        MS_REST  0.000000  0.000000  0.000000   NaN
        MS       0.000723  0.001446  0.096371   NaN
        EVO      0.000821  0.001641  0.109432   1.0
        AV       0.000000  0.000000  0.000000   NaN
        GV       0.000000  0.000000  0.000000   NaN
        IA       0.000000  0.000000  0.000000   NaN
        T        0.000000  0.000000  0.000000   NaN
        STAB     0.000000  0.000000  0.000000   NaN
        OBJ      0.000000  0.000000  0.000000   NaN
        MP_REST  0.000000  0.000000  0.000000   NaN
        MP       0.000850  0.001700  0.113305   NaN
        ```
        """
        
        if not self._df_u.empty:
            return self._df_u

        df_ums = self.gage.uncertainties().rename(index={'REST': 'MS_REST'})
        
        cols=ANOVA.UNCERTAINTY_COLNAMES
        rows=ANOVA.UNCERTAINTY_ROWS_MP
        uncertainties = tuple(getattr(self, f'u_{r.lower()}') for r in rows)
        df_ump = pd.DataFrame({
            cols[0]: [u.standard for u in uncertainties],
            cols[1]: [u.expanded for u in uncertainties],
            cols[2]: [u.quality_indicator(self.tolerance) for u in uncertainties]},
            index=['MP_REST' if r == 'REST' else r for r in rows])
        
        df_u = pd.concat([df_ums, df_ump], axis=0)
        mask = (~df_u.index.isin(('MS', 'MP'))) & (df_u[cols[0]] > 0) 
        df_u.loc[mask, cols[3]] = df_u.loc[mask, cols[0]].rank(ascending=False)

        self._df_u = df_u
        self._df_ums = df_u.loc[df_ums.index, :].copy()
        self._df_ump = df_u.loc[df_ump.index, :].copy()
        return pd.concat([self._df_ums, self._df_ump])
    
    def _dfs_repr_(self) -> list[DataFrame]:
        """Returns a list of DataFrames containing the goodness-of-fit 
        metrics, ANOVA table, and parameter statistics for the fitted 
        model.
        
        Returns
        -------
        dfs : list[pandas.DataFrame]
            A list containing the following DataFrames:
            - Goodness-of-fit metrics
            - Parameter statistics
            - ANOVA table
            - R&R table
        """
        if self.model is None:
            self.fit()
        
        dfs = [
            self.gof_metrics().drop('formula', axis=1),
            self.anova(),
            self.rnr(),
            self.df_ums,
            self.df_ump]
        return dfs
    
    def _reset_tables_(self) -> None:
        """Reset the anova table, the p_values and the effects."""
        super()._reset_tables_()
        self._rnr = pd.DataFrame()
        self._df_u = pd.DataFrame()
        self._df_ump = pd.DataFrame()
        self._df_ums = pd.DataFrame()


class GeneralizedLinearModel(BaseHTMLReprModel):
    """Generalized Linear Model for count data and proportions.
    
    This class extends the functionality of LinearModel to handle 
    non-normal response distributions, specifically:
    - Poisson distribution for count data (e.g., defect counts)
    - Negative Binomial for overdispersed count data
    - Binomial for proportions/binary data
    
    Unlike standard ANOVA which assumes normally distributed errors,
    GLM uses maximum likelihood estimation and is appropriate for:
    - Count data (number of defects, failures, events)
    - Rate data (defects per unit)
    - Proportion data (pass/fail ratios)
    - Unbalanced designs with different sample sizes
    
    Parameters
    ----------
    source : DataFrame
        Pandas DataFrame in long format containing the data.
    target : str
        Column name of the response variable (counts or proportions).
    factors : list[str]
        Column names of predictor variables (categorical or continuous).
    family : Literal['poisson', 'negbin', 'binomial'], optional
        Distribution family:
        - 'poisson': For count data with mean ≈ variance
        - 'negbin': For overdispersed count data (variance > mean)
        - 'binomial': For proportion/binary data
        Default is 'poisson'.
    offset : str | None, optional
        Column name for offset variable (e.g., exposure time, sample 
        size). Used to model rates instead of counts. Default is None.
    alpha : float, optional
        Significance level for hypothesis tests. Default is 0.05.
    order : int, optional
        Maximum interaction order to include. Default is 1 (main effects
        only).
    fit_at_init : bool, optional
        Whether to fit the model immediately. Default is True.
    
    Examples
    --------
    Analyze defect counts from an unbalanced factorial experiment:
    
    ```python
    import pandas as pd
    import daspi as dsp
    
    # Example data: defect counts for different factor combinations
    data = {
        'Factor_A': ['Low', 'Low', 'High', 'High', 'High'],
        'Factor_B': ['X', 'Y', 'X', 'Y', 'X'],
        'Defects': [12, 8, 5, 3, 6],
        'Sample_Size': [100, 100, 100, 100, 100]
    }
    df = pd.DataFrame(data)
    
    # Fit Poisson GLM
    model = dsp.GLM(
        source=df,
        target='Defects',
        factors=['Factor_A', 'Factor_B'],
        family='poisson',
        order=2  # Include interaction
    )
    
    # View results
    print(model.summary())
    print(model.deviance_check())
    
    # Get factor effects
    print(model.effects())
    ```
    
    Check for overdispersion and switch to Negative Binomial if needed:
    
    ```python
    # Check dispersion
    if model.dispersion > 1.5:
        print("Overdispersion detected! Using Negative Binomial instead.")
        model = dsp.GLM(
            source=df,
            target='Defects',
            factors=['Factor_A', 'Factor_B'],
            family='negbin',
            order=2
        )
    ```
    
    Notes
    -----
    **When to use GLM instead of standard ANOVA:**
    - Response variable is count data (discrete, non-negative integers)
    - Variance increases with the mean
    - Data is unbalanced (unequal sample sizes per group)
    - You want to model rates (e.g., defects per hour)
    
    **Interpreting coefficients:**
    For Poisson/Negative Binomial models with log link:
    - exp(coef) gives the multiplicative effect on the mean
    - exp(coef) - 1 gives the % change in the mean
    
    **Checking model fit:**
    - Use `deviance_check()` to assess goodness of fit
    - Dispersion ≈ 1 indicates good fit for Poisson
    - Dispersion > 1.5 suggests overdispersion → use Negative Binomial
    """
    __slots__ = (
        '_alpha',
        '_deviance',
        '_effects',
        '_initial_terms',
        '_model',
        '_p_values',
        'data',
        'factors',
        'family',
        'feature_map',
        'main_term_map',
        'offset',
        'print_formula',
        'target',
        'target_map',)
    
    _alpha: float
    _deviance: float | None
    _effects: Series
    _initial_terms: list[str]
    _model: Any  # GLMResultsWrapper from statsmodels
    _p_values: Series
    data: DataFrame
    """The data used for fitting the model, with renamed columns
    for internal processing."""
    factors: list[str]
    """List of factor column names used in the model."""
    family: Literal['poisson', 'negbin', 'binomial']
    """The distribution family for the GLM."""
    feature_map: dict[str, str]
    """Mapping of original factor names to internal names (x0, x1, ...)."""
    main_term_map: dict[str, str]
    """Mapping of internal names back to original factor names."""
    offset: str | None
    """Column name of the offset variable, if any."""
    print_formula: bool
    """Whether to print the model formula."""
    target: str
    """Column name of the response variable."""
    target_map: dict[str, str]
    """Mapping of original target name to internal name ('y')."""

    def __init__(
            self,
            source: DataFrame,
            target: str,
            factors: list[str],
            family: Literal['poisson', 'negbin', 'binomial'] = 'poisson',
            offset: str | None = None,
            alpha: float = 0.05,
            order: int = 1,
            fit_at_init: bool = True
            ) -> None:
        
        assert order > 0 and isinstance(order, int), (
            'Interaction order must be a positive integer')
        
        assert family in ('poisson', 'negbin', 'binomial'), (
            f'Family must be poisson, negbin, or binomial, got {family}')
        
        for column in factors + [target]:
            assert column in source, f'Column {column} not found in source!'
        
        if offset is not None:
            assert offset in source, f'Offset column {offset} not found!'
        
        self._captions = (
            STR['lm_table_caption_summary'],
            STR['lm_table_caption_statistics'],)
        
        self.target = target
        self.factors = factors
        self.family = family
        self.offset = offset
        self.alpha = alpha
        self._model = None
        self._deviance = None
        
        # Create name mappings
        self.target_map = {target: 'y'}
        f_main_terms = [f'x{i}' for i in range(len(factors))]
        self.feature_map = {f: _f for f, _f in zip(factors, f_main_terms)}
        self.main_term_map = {v: k for k, v in self.feature_map.items()}
        
        # Prepare data
        columns_to_keep = list(self.feature_map.values()) + list(self.target_map.values())
        if offset is not None:
            offset_map = {offset: 'offset'}
            columns_to_keep.append('offset')
        else:
            offset_map = {}
        
        self.data = (source
            .rename(columns=self.feature_map | self.target_map | offset_map)
            [columns_to_keep]
            .copy())
        
        # Encode categorical factors
        for term in f_main_terms:
            if self.data[term].dtype == 'object' or self.data[term].dtype.name == 'category':
                self.data[term] = self.data[term].astype('category')
        
        # Build formula with interactions
        from itertools import combinations
        terms = f_main_terms.copy()
        for i in range(2, order + 1):
            for combo in combinations(f_main_terms, i):
                terms.append(':'.join(combo))
        
        self._initial_terms = terms
        self._reset_tables_()
        
        if fit_at_init:
            self.fit()
        
        self.print_formula = True
    
    @property
    def fitted(self) -> bool:
        """Whether the model is fitted (read-only)."""
        return self._model is not None
    
    @property
    def model(self) -> Any:
        """Get fitted GLM results. Calls `fit` method if not yet fitted."""
        if not self.fitted:
            warnings.warn('Model not fitted yet, calling `fit` method.')
            self.fit()
        return self._model
    
    @property
    def alpha(self) -> float:
        """Significance threshold for hypothesis tests."""
        return self._alpha
    
    @alpha.setter
    def alpha(self, alpha: float) -> None:
        assert 0 < alpha < 1, 'Alpha must be between 0 and 1'
        self._alpha = alpha
    
    @property
    def formula(self) -> str:
        """Get the model formula (read-only)."""
        terms_str = ' + '.join(self._initial_terms)
        formula = f'{self.target_map[self.target]} ~ {terms_str}'
        if self.offset is not None:
            formula += ' + offset'
        return formula
    
    @property
    def deviance(self) -> float:
        """Deviance of the fitted model (goodness of fit measure)."""
        return float(self.model.deviance)
    
    @property
    def dispersion(self) -> float:
        """Dispersion parameter: deviance / df_resid.
        
        Values > 1 indicate overdispersion (variance > mean).
        For Poisson models, dispersion should be ≈ 1.
        If dispersion > 1.5, consider using Negative Binomial family.
        """
        return self.deviance / self.model.df_resid
    
    def _reset_tables_(self) -> None:
        """Reset cached computation results."""
        self._p_values = pd.Series(dtype='float64')
        self._effects = pd.Series(dtype='float64')
        self._deviance = None
    
    def _convert_term_name_(self, term_name: str) -> str:
        """Convert encoded term names back to original factor names."""
        if term_name == ANOVA.INTERCEPT:
            return term_name
        
        # Handle categorical encoding like x0[T.Level1]
        sep = '[T.' if '[T.' in term_name else '['
        parts = term_name.split(sep)
        if len(parts) > 1:
            # Categorical variable
            base = parts[0]
            level = parts[1].rstrip(']')
            original = self.main_term_map.get(base, base)
            return f'{original}[T.{level}]'
        
        # Handle interactions like x0:x1
        if ':' in term_name:
            terms = term_name.split(':')
            converted = [self.main_term_map.get(t, t) for t in terms]
            return ANOVA.SEP.join(converted)
        
        # Simple term
        return self.main_term_map.get(term_name, term_name)
    
    def fit(self, **kwds) -> Self:
        """Fit the Generalized Linear Model.
        
        Parameters
        ----------
        **kwds
            Additional keyword arguments passed to GLM.fit()
        
        Returns
        -------
        Self
            The fitted model instance for method chaining.
        """
        self._reset_tables_()
        
        # Select the appropriate family
        if self.family == 'poisson':
            family_obj = sm.families.Poisson()
        elif self.family == 'negbin':
            # Note: Negative Binomial requires GLM or NegativeBinomial class
            family_obj = sm.families.NegativeBinomial()
        elif self.family == 'binomial':
            family_obj = sm.families.Binomial()
        else:
            raise ValueError(f'Unknown family: {self.family}')
        
        # Build and fit model
        formula = self.formula
        try:
            if self.offset is not None:
                # GLM with offset
                self._model = smf.glm(
                    formula=formula,
                    data=self.data,
                    family=family_obj,
                    offset=self.data['offset'],
                    **kwds).fit()
            else:
                self._model = smf.glm(
                    formula=formula,
                    data=self.data,
                    family=family_obj,
                    **kwds).fit()
        except Exception as e:
            warnings.warn(
                f'GLM fitting failed: {e}. Check your data and family specification.',
                RuntimeWarning)
            raise
        
        return self
    
    def deviance_check(self) -> dict[str, Any]:
        """Check model fit using deviance statistics.
        
        Returns
        -------
        dict[str, Any]
            dictionary containing:
            - 'deviance': Model deviance
            - 'df_resid': Residual degrees of freedom  
            - 'dispersion': Deviance / df_resid
            - 'pearson_chi2': Pearson chi-square statistic
            - 'overdispersed': Boolean indicating overdispersion
            - 'recommendation': String with modeling recommendation
        """
        dev = self.deviance
        df_resid = self.model.df_resid
        disp = self.dispersion
        pearson = float(self.model.pearson_chi2)
        
        overdispersed = disp > 1.5
        
        if self.family == 'poisson' and overdispersed:
            recommendation = (
                "Overdispersion detected (dispersion > 1.5). "
                "Consider using family='negbin' (Negative Binomial) instead.")
        elif self.family == 'negbin' and disp < 1.2:
            recommendation = (
                "Low dispersion (< 1.2). Poisson family might be sufficient.")
        else:
            recommendation = "Model fit appears reasonable."
        
        return {
            'deviance': dev,
            'df_resid': df_resid,
            'dispersion': disp,
            'pearson_chi2': pearson,
            'overdispersed': overdispersed,
            'recommendation': recommendation
        }
    
    def summary(self) -> Any:
        """Generate a comprehensive summary of the fitted model."""
        return self.model.summary()
    
    def parameter_statistics(self, alpha: float | None = None) -> DataFrame:
        """Get parameter statistics table.
        
        Parameters
        ----------
        alpha : float | None, optional
            Significance level for confidence intervals.
            If None, uses self.alpha.
        
        Returns
        -------
        DataFrame
            Parameter statistics including coefficients, standard errors,
            z-values, p-values, and confidence intervals.
        """
        if alpha is None:
            alpha = self.alpha
        
        # Get summary frame
        params = pd.DataFrame({
            'coef': self.model.params,
            'std err': self.model.bse,
            'z': self.model.tvalues,
            'p': self.model.pvalues,
            'ci_low': self.model.conf_int(alpha=alpha)[0],
            'ci_upp': self.model.conf_int(alpha=alpha)[1]
        })
        
        # Convert index to original names
        params.index = [self._convert_term_name_(idx) for idx in params.index]
        
        return params
    
    def effects(self) -> Series:
        """Calculate standardized effects (coef / std_err).
        
        Returns
        -------
        Series
            Standardized effects for each parameter.
        """
        if self._effects.empty:
            effects = self.model.params / self.model.bse
            effects.index = [
                self._convert_term_name_(idx) for idx in effects.index]
            self._effects = effects
        return self._effects.copy()
    
    def p_values(self) -> Series:
        """Get p-values for all parameters.
        
        Returns
        -------
        Series
            P-values from Wald tests for each parameter.
        """
        if self._p_values.empty:
            p_vals = self.model.pvalues.copy()
            p_vals.index = [
                self._convert_term_name_(idx) for idx in p_vals.index]
            self._p_values = p_vals
        return self._p_values.copy()
    
    def predict(self, xs: dict[str, Any]) -> DataFrame:
        """Predict response for given factor values.
        
        Parameters
        ----------
        xs : dict[str, Any]
            Dictionary mapping factor names to values.
            Can be single values or lists for multiple predictions.
        
        Returns
        -------
        DataFrame
            Predictions with input values and predicted response.
        """
        # Ensure all main factors are provided
        for factor in self.factors:
            assert factor in xs, f'Please provide a value for "{factor}"'
        
        # Map to encoded names
        xs_encoded = {
            self.feature_map[f]: (v if isinstance(v, (list, tuple)) else [v])
            for f, v in xs.items()
        }
        
        df_pred = pd.DataFrame(xs_encoded)
        df_pred[self.target] = self.model.predict(df_pred)
        
        # Rename back to original names
        return df_pred.rename(columns=self.main_term_map)
    
    def compare_groups(self) -> DataFrame:
        """Compare predicted means across factor combinations.
        
        Returns
        -------
        DataFrame
            Table showing mean predictions for each factor combination.
        """
        # Get unique combinations of factors
        unique_combos = self.data[
            list(self.feature_map.values())].drop_duplicates()
        
        # Predict for each combination
        predictions = self.model.predict(unique_combos)
        
        result = unique_combos.copy()
        result['predicted_mean'] = predictions
        result = result.rename(columns=self.main_term_map)
        result = result.sort_values('predicted_mean')
        
        return result
    
    def _dfs_repr_(self) -> list[DataFrame]:
        """DataFrames for HTML representation."""
        return [
            pd.DataFrame({
                'Model': [f'GLM ({self.family})'],
                'Deviance': [f'{self.deviance:.4f}'],
                'Dispersion': [f'{self.dispersion:.4f}'],
                'AIC': [f'{self.model.aic:.4f}'],
                'BIC': [f'{self.model.bic:.4f}']
            }),
            self.parameter_statistics()
        ]
    
    def __str__(self) -> str:
        """String representation showing the formula."""
        # Convert formula to use original names
        formula_parts = self.formula.split(' ~ ')
        if len(formula_parts) == 2:
            target_part = self.target
            terms_part = formula_parts[1]
            
            # Replace encoded names with original
            for encoded, original in self.main_term_map.items():
                terms_part = terms_part.replace(encoded, original)
            
            return f'{target_part} ~ {terms_part} (family={self.family})'
        return self.formula
