# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

__Types of changes__:

- _Added_ for new features.
- _Changed_ for changes in existing functionality.
- _Deprecated_ for soon-to-be removed features.
- _Removed_ for now removed features.
- _Fixed_ for any bug fixes.
- _Security_ in case of vulnerabilities.

## [Unreleased]

## [2.12.0] - 2026-12-23

### Added

- **ANOVA**: `LinearModel.best_subset()` finds the hierarchical model with the lowest corrected AIC (AICc) on common complete cases, subject to a configurable R-squared ceiling. If the search exceeds its model budget or finds no eligible model, it raises without replacing the current fit.

### Changed

- **Statistics and Plotlib**: `Loess` uses adaptive neighborhoods for local polynomial fits without robust residual reweighting. `Lowess` uses local linear fits with iterative Tukey bisquare reweighting and accepts only polynomial order 1. `LoessLine` selects either method with `kind` and exposes the LOWESS reweighting count as `iterations`. Existing fits may produce different results.

### Fixed

- **Plotlib**: `MultivariateChart` keeps plots and stripes aligned with their row and column labels when some combinations have no observations. Missing combinations remain empty.
- **ANOVA**: Backward elimination skips the protected intercept when choosing terms to remove. `LinearModel` also avoids collisions between source column names and the internal names used in model formulas.
- **ANOVA**: Gage studies now select the reference bias with the largest absolute magnitude, use interaction-specific expected mean squares for multifactor gage R&R, and reject incomplete or unbalanced designs. Re-running R&R with different settings restores eligible interactions and refreshes uncertainty estimates.

## [2.11.0] - 2026-12-04

### Added

- **Plotlib**: New `Heatmap` plotter displays numerical matrices or correlation matrices with configurable annotations, masks, color limits and colorbars. Correlation heatmaps select numerical columns automatically and support `pearson`, `spearman` and `kendall` methods.

### Changed

- **Plotlib**: `Heatmap` now defaults to the new balanced blue-to-red `daspi_diverging` colormap, matching seaborn's `diverging_palette(220, 20)` without adding a seaborn dependency. The reversed variant is also registered as `daspi_diverging_r`, and both can be selected by name throughout Matplotlib.

## [2.10.0] - 2026-12-02

### Added

- **Plotlib**: New `Hist` plotter wraps Matplotlib's `Axes.hist` for histograms, with full support for `bins`, `range` (as `bin_range`), `density`, `weights`, `cumulative`, `histtype`, `align`, `rwidth`, `log` and `stacked`. Set `ignore_feature=False` to instead draw one histogram per feature group as filled steps spreading from that group's position on the feature axis (scaled to a `height` defaulting to `CATEGORY.FEATURE_SPACE`), mirroring the `ignore_feature`/`height` convention of `GaussianKDE`/`DensityCurve`, for use alongside `Violin`, `Box`, `GaussianKDE`, etc. in per-category comparison charts.
- **Plotlib**: `Chart.label()` (on `SingleChart`, `JointChart` and `MultivariateChart`) gained a `legend_data` argument to control the legend(s) drawn in addition to the automatically computed ones (hue/shape/size/stripes/smoothing): `None` (default) keeps the automatic behavior, `False` suppresses the legend entirely, a `dict` fully replaces the automatic legend data, and a `Callable` receives the automatic legend data and returns the dict to actually use — the easiest way to modify or append to it without reconstructing it from scratch.
- **Constants**: Added `PLOTTER.RAW_TARGET`/`PLOTTER.RAW_FEATURE` column names, used internally by `MovingAverageLine`, `ExponentialSmoothingLine` and `LoessLine` to keep the original observations available for `show_scatter`.
- **Typing**: Added `LegendDataArg` type alias for the `legend_data` argument of `Chart.label()`.

### Fixed

- **Plotlib**: `MovingAverageLine`, `ExponentialSmoothingLine` and `LoessLine`'s `show_scatter` now correctly draws the original, pre-smoothing/pre-fitting observations as a scatter. Previously it placed markers on the smoothed/fitted curve's own points instead (which, for `LoessLine`, don't even share the same count as the raw data since the fitted curve is evaluated at `n_points` regularly spaced positions).

## [2.9.0] - 2026-12-02

### Added

- **Plotlib**: New `Stairs` plotter draws stepwise constant values with configurable edges, baseline, orientation and optional filling via Matplotlib's `Axes.stairs`.
- **Plotlib**: New `Step` plotter draws feature/target positions as step curves, with configurable `'pre'`, `'post'` or `'mid'` placement and optional point markers.

## [2.8.0] - 2026-11-06

### Added

- **Configuration**: `CONFIG.strategy` and `CONFIG.agreement` manage the default `strategy`/`agreement` used to determine control limits wherever they aren't passed explicitly (e.g. `Chart.stripes()`, `ProcessEstimator`, `GageEstimator`, `CenterLocation`). Included in `CONFIG.configure()` and `CONFIG.reset()`.

### Changed

- **Statistics**: The default `strategy` for control-limit calculations changed from `'norm'` to `'eval'` (now driven by `CONFIG.strategy` / `DEFAULT.STRATEGY`), so the strategy is evaluated from the data unless explicitly overridden. `LocationDispersionEstimator.strategy` now resolves lazily and never returns the literal `'eval'`: it reports whatever `evaluate()` resolved to ('fit', 'norm' or 'data').

## [2.7.0] - 2026-11-04

### Added

- **Plotlib**: New `Chart.set()` method, available on `SingleChart`, `JointChart` and `MultivariateChart`, applies arbitrary `Axes.set()` properties to one, several or all of the chart's Axes. An `ax` selector picks the target Axes (`'all'` by default, `'first'`, `'last'`, a flat index, a `(row, col)` grid index, or `None` to fall back to the currently active Axes). The x/y-paired properties (`xlim`/`ylim`, `xscale`/`yscale`, `xticks`/`yticks`, etc.) are exposed as `feature_*`/`target_*` keywords that resolve to the correct axis based on `target_on_y`; all other properties (`title`, `aspect`, `facecolor`, ...) are forwarded as-is. Like `plot()`/`stripes()`, `set()` cannot be called after `label()`.

## [2.6.0] - 2026-10-29

### Added

- **Plotlib**: New `MovingAverageLine` plotter overlays a rolling-mean smoothing curve on a chart, with configurable `window`, `center` and `min_periods`. New `ExponentialSmoothingLine` plotter overlays an exponentially weighted moving average, with configurable `alpha` and `adjust`. Both sort by the feature column (or use observation order if no feature is given), support an optional `show_scatter` to mark the smoothed curve, and expose a `legend_label` hint stating the window size or smoothing factor (e.g. `MA (n=5)`, `EMA (α=0.2)`).
- **Plotlib**: `SingleChart.legend_data` (and therefore `MultivariateChart`/`JointChart`) now collects any plotted `Plotter` exposing a `legend_label` attribute into a dedicated "Smoothing" legend group, alongside the existing hue/shape/size/stripes groups.
- **Constants**: Added `PLOTTER.SMOOTHED_TARGET`, `PLOTTER.SMOOTHED_FEATURE`, `DEFAULT.MA_WINDOW`, `DEFAULT.EWM_ALPHA` and `KW.FIT_LINE_HANDLE`.
- **Strings**: Added localized `STR['moving_average']`, `STR['exponential_smoothing']` and `STR['smoothing']` strings (en/de/fr).

### Fixed

- **Plotlib**: Passing `color` via `kw_call` to override a plotter's color at call-time (e.g. `chart.plot(Line, kw_call=dict(color='firebrick'))`) previously updated the drawn artist but left `Plotter.color` stale, so legend handles built from `plot.color` (e.g. the new "Smoothing" legend group) could show a different color than the one actually drawn. `Plotter.__init_subclass__` now wraps every subclass's `__call__` to keep `self.color` in sync with any `color` override, for all `Plotter` subclasses.

## [2.5.0] - 2026-10-23

### Added

- **Plotlib**: New `StripeArea` stripe type fills the region between two boundary curves (as opposed to `StripeSpan`'s constant band), supporting the `where`, `interpolate` and `step` options from Matplotlib's `fill_between`/`fill_betweenx`. Useful for e.g. confidence bands or spec limits that vary along the orthogonal axis.
- **Plotlib**: New precast chart `GoodnessOfFitCharts` visualizes R², adjusted R², p_least and normalized AIC across `LinearModel.recursive_elimination` epochs, with a shaded `StripeArea` marking heterarchical epochs (where an interaction term remains while one of its main effects was already eliminated).
- **Anova**: `LinearModel.formula_at_epoch` (staticmethod) extracts the formula recorded at a given elimination epoch from a goodness-of-fit table. `LinearModel.refit_at_epoch` refits the model with that formula, keeping `excluded` in sync so `formula` and related properties stay consistent. `GoodnessOfFitCharts` exposes both as convenience methods.
- **Constants**: Added `ANOVA.EPOCH`, `ANOVA.FORMULA`, `ANOVA.HIERARCHICAL`, `ANOVA.LEAST_PARAMETER`, `ANOVA.P_LEAST`, `ANOVA.AIC`, `ANOVA.R2`, `ANOVA.R2_ADJ`, `ANOVA.R2_PRED` column-name constants, used by `LinearModel.gof_metrics` and `GoodnessOfFitCharts`.
- **Strings**: Added localized `STR['gofcharts_*']` strings (en/de/fr) for `GoodnessOfFitCharts` labels and titles.

### Fixed

- **Plotlib**: `GoodnessOfFitCharts`'s target axis no longer gets rounded out to roughly -0.2..1.2 by the global `round_numbers` autolimit style; `plot()` now sets a tight, data-driven 3% y-axis margin instead.

## [2.4.1] - 2026-10-21

### Fixed

- **Plotlib**: `ProcessCapabilityAnalysisCharts` no longer allows `strategy='eval'`, since each hue group's `ProcessEstimator` could independently evaluate a different strategy, making the chart panel inconsistent. `strategy` is now restricted to `'norm' | 'fit' | 'data'`. `strategy='norm'` now asserts `dist` is also `'norm'`. `strategy='fit'` fits the single given `dist` instead of letting each hue group independently search `possible_dists`, so the `Probability` plot and the capability indices always agree on the same distribution. `strategy='data'` searches `possible_dists` once on the pooled data to pick one representative `dist` shared by every hue group's `Probability` plot.

## [2.4.0] - 2026-10-21

### Added

- **Plotlib**: `Pareto` gained `threshold`/`rest_label` parameters: feature levels whose aggregated target value is <= `threshold` are now combined internally into a single bar (default label `STR['rest']`), removing the need to manually pre-aggregate a "rest" row in the source DataFrame.
- **Strings**: Added localized `STR['rest']` string (en/de/fr), used as the default `rest_label` for `Pareto`.

### Changed

- **Performance**: `import daspi` no longer eagerly imports the ~150 classes/functions re-exported from `daspi/__init__.py`. They are now lazy-loaded on first access via a PEP 562 `__getattr__`, so heavy third-party dependencies (scipy, matplotlib, patsy, statsmodels) are only imported once a symbol that needs them is actually used. This reduces a bare `import daspi` from ~37s to ~1.9s; static type-checking and autocomplete are preserved via a `TYPE_CHECKING` import block.
- **Plotlib**: `ProcessCapabilityAnalysisCharts.label()` now includes the fitted distribution name in the quantile feature label instead of a hardcoded "Std. Normal Distribution quantiles" string.

### Fixed

- **Plotlib**: Fixed mismatched backtick typos and missing opening quotes in several plotter docstrings (`ErrorBar`, `ConfidenceInterval`, `ProportionTest`, `CapabilityConfidenceInterval`), and fixed a `ProportionTest` standalone example that was missing its required `target` argument. Clarified the `ProportionTest` docstring to explain how `target`, `events`, `observations` and `feature` interact.
- **Docs**: Fixed `scatter.md` and `categorical-observation.md` having swapped content (the `Scatter` page was rendering `CategoricalObservation` docs and vice versa). Added missing API doc pages for `Box`, `DensityCurve`, `FittedDensity` and `Lowess`, and missing documented members (`estimate_probability_density`, `sem`, `cp_ci`, `cpk_ci`, `delta_stdev_ci`, `t_test`). Removed stale `confidence.lowess`/`lowess_ci` entries and fixed `montecarlo.Parameter` -> `Specification`. Page titles for single-symbol API pages now match the actual class/function name, and headings no longer repeat the full constructor signature already covered by the Parameters table.

## [2.3.3] - 2026-10-20

### Changed

- **Plotlib**: `DensityCurve._get_lower_estimation_` is now a plain staticmethod (flat line at the feature base) instead of branching on `self.__class__.__name__ == 'Violin'`; `Violin` overrides it directly to mirror the upper estimate.
- **Plotlib**: Added a `_draw_lower_line_` class flag to `DensityCurve` (default `False`) so only double-sided curves like `Violin` draw the flat lower-base line; `GaussianKDE` and `FittedDensity` now draw just the upper curve.

### Fixed

- **Plotlib**: Fixed a hairline gap between adjacent quantile-opacity fill bands in `GaussianKDE`, `FittedDensity` and `Violin`. `SpreadOpacity.subgroup_values` gained a `sharp_edges` option so the boundary sample between two quantile bands belongs to both, and `_kw_fill` forces `edgecolor='none'` to avoid the mplstyle default stroking each band. `QuantileBoxes` is unaffected (discrete per-row bounds, not a shared continuous curve).
- **Plotlib**: The area fill for `cumulative=True` density curves (CDF) is now disabled, since the area under a CDF has no probability-mass interpretation and previously shaded large, misleading regions near flat parts of the curve (e.g. close to 0 or 1). Quantile highlighting is likewise skipped for cumulative curves.
- **Notebooks**: Repaired the marimo doc-content notebooks under `notebooks/`, which had accumulated duplicate cell-level variable names, a stale `LinearModel(features=...)` call (now `factors=`), missing imports, and relative output paths that escaped the repository. All notebooks now run end-to-end and regenerate the chart images used throughout the documentation.

## [2.3.2] - 2026-10-20

### Changed

- **Constants**: Unified and expanded docstrings across `constants.py`: added missing class docstrings (`_Plotter_`, `_Category_`, `_Distribution_`, `_Default_`, `_Anova_`) and missing module-level docstrings for the `LABEL`, `PLOTTER`, `CATEGORY`, `DIST`, `DEFAULT`, `ANOVA` and `DOE` constant instances, expanded skimpy Gage R&R abbreviation docstrings (`PV`, `EV`, `AV`, `GV`, `IA`, `RNR`, `SEP`, `INTERCEPT`), and added usage examples to `COLOR`.

### Fixed

- **Constants**: Fixed stray leading-quote typos in `_Anova_` field docstrings (`EFFECTS`, `TARGET`, `FACTORS`, `REFERENCE`, `SOURCE`, `VIF`).

## [2.3.1] - 2026-10-16

### Changed

- **Plotlib**: `FittedDensity`'s `width` constructor argument (default `CATEGORY.FEATURE_SPACE`) is replaced with `height: float | None = None`, matching `DensityCurve`/`GaussianKDE`. By default the curve now shows the real estimated probability instead of being normalized to a fixed width.

## [2.3.0] - 2026-10-16

### Added

- **Plotlib**: New `FittedDensity` plotter that fits (or assumes) a distribution per `strategy` and draws its PDF/CDF, with curve width controlled via `agreements`. For `strategy='data'` it falls back to the same non-parametric kernel density estimation as `GaussianKDE`, so no distribution is fitted in that case. Supports `cumulative=True` for CDF plots, matching `GaussianKDE`.
- **Plotlib**: `DensityCurve` base class extracted from `GaussianKDE`, factoring out shared grouping, quantile-highlighting, fill and draw logic behind an overridable `estimate()`/`estimate_cumulative()` hook. `GaussianKDE` and `FittedDensity` are now thin subclasses. Both classes and `FittedDensity` are exported from `daspi/__init__.py`.
- **Plotlib**: `GaussianKDE` and `DensityCurve` gained a `cumulative` constructor flag to plot the CDF instead of the PDF, via numeric integration (`cumulative_trapezoid`) by default.
- **Statistics**: Added `estimate_probability_density()` to `estimation.py`, estimating a PDF/CDF over an agreement-based quantile range using a fitted/assumed distribution, or a kernel density estimate for `strategy='data'`.
- **Statistics**: `estimate_kernel_density()` accepts an optional `sequence` parameter so callers can evaluate the same kernel density estimate over a custom range instead of the default margin-based range.
- **Typing**: Introduced `EstimationStrategy` type alias in `_typing.py`, replacing repeated `Literal['eval', 'fit', 'norm', 'data']` annotations across `chart.py`, `facets.py`, `plotter.py`, `precast.py` and `estimation.py`.
- **Docs**: Added an interactive Cause & Effect matrix HTML tool, linked from the 3S scrutinize guide.

### Changed

- **Statistics**: `BaseEstimator.__init__` now casts `_samples` to `pd.Series`.
- **Plotlib**: `SpreadOpacity.subgroup_values` now also accepts `list[float]` sequences.

### Fixed

- **Plotlib**: Fixed a missing `EstimationStrategy` import in `facets.py` that broke all plotlib imports.

## [2.2.0] - 2026-09-04

### Breaking Changes

- **ANOVA naming**: Renamed `get_order` to `interaction_order` for clarity and updated all call sites and `__all__` exports. Renamed `ANOVA.SMALLEST_INTERACTION` constant to `ANOVA.SMALLEST_INTERACTION_ORDER` for consistency.

### Added

- **ANOVA**: Added `include_intercept` option to `LinearModel.effects()` and `LinearModel.p_values()` so callers can opt to drop the intercept row.

### Changed

- **Performance**: Optimized `hierarchical()` by memoizing the interaction-subset computation and simplifying set construction and sorting.

### Fixed

- **ANOVA**: `terms_effect()` no longer surfaces effects for parameters no longer present in the fitted model's design (e.g. imbalanced models where patsy drops levels); results are now filtered to the current model's `term_names`.
- **Plotlib**: `GaussianKDE` now honors the `feature` argument and `ignore_feature=False` produces the expected per-feature separation instead of always using an incrementing base position.

## [2.1.0] - 2026-07-30

### Added

- Gage R&R analysis is now positioned as Workflow 1 in the documentation to emphasize DaSPi's measurement-system-analysis capabilities.

### Changed

- Documentation and navigation were streamlined: workflows were renumbered, docs index content was reorganized, and guide pages were updated for clearer onboarding.
- README was expanded and refreshed, including updated narrative, examples, and generated doc content.
- Package-level `daspi.__init__` documentation text was simplified to reduce duplication with the documentation site.
- Documentation assets were refreshed, including updated workflow images and logo/base branding resources.

### Fixed

- Matplotlib style warnings about unavailable font weight `100` are resolved by updating style definitions to use supported font weight `400` for figure and axes titles.

## [2.0.0] - 2026-07-29

### Breaking Changes

- **Python 3.13+ and pandas v3 required**: Upgraded minimum dependencies to Python 3.13 and pandas v3 with full compatibility support.
- **ANOVA terminology**: Renamed `features` parameter to `factors` throughout the ANOVA module for better alignment with statistical terminology.
- **String properties**: Changed `STR` property names to follow Python conventions: `LANGUAGE` → `language`, `USERNAME` → `username`, `TODAY` → `today`. Uppercase names are reserved for module-level constants.
- **Plotter naming consistency**: 
  - Renamed `Errorbar` to `ErrorBar` for PascalCase consistency.
  - Renamed `Violine` to `Violin` for correct spelling.
- **Box plotter API**: Changed `vert` parameter (bool) to `orientation` parameter (str) following matplotlib 3.11+ deprecation of `vert` parameter.

### Added

- **Configuration system**: New `CONFIG` singleton for centralized configuration management with properties for `language`, `username`, and `style`.
  - Context managers: `CONFIG.use_language()` and `CONFIG.use_style()` for temporary scoped changes.
  - Methods: `CONFIG.configure()` for bulk updates, `CONFIG.reset()` for defaults.
  - Full documentation in new configuration guide.
- **UNBOUNDED constant**: Global constant (`dsp.UNBOUNDED`) for default specification limits, providing a standard way to represent unbounded specifications throughout the package.
- **Context managers**: Added `STR.use_language()` context manager for temporary language switching that automatically reverts.
- **Plotters**:
  - `GaussianKDEContourUnivariate` plotter for univariate kernel density estimation contour plots.
  - Notebook display support for all Chart classes (automatic rendering in Jupyter/IPython environments).
  - `ensure_dir` option to `save()` method of all Chart classes for automatic directory creation.
  - `**kwds` passthrough to `JointChart.label()` method for enhanced customization.
- **Statistical analysis**:
  - `GeneralizedLinearModel` class for analyzing count and proportion data using Poisson, Negative Binomial, or Binomial distributions.
  - `dunn_test()` function for non-parametric pairwise comparisons following Kruskal-Wallis test with multiple comparison corrections (Bonferroni, Holm, Hochberg, Benjamini-Hochberg, Benjamini-Yekutieli).
  - `pairwise_tests()` function with automatic test selection between t-test and Mann-Whitney U based on normality assessment.
  - Comprehensive tests for `cp` and `cpk` capability indices covering edge cases and caching behavior.
- **Documentation**:
  - Package rebranded as "Process Analytics & Six Sigma in Python".
  - Comprehensive three flagship workflows documentation.
  - Documentation for count data analysis features.
  - Enriched hypothesis test docstrings with statistical theory and improved math notation.
  - Module-level docstrings for all statistics, ANOVA, and DOE submodules.
- **DOE improvements**: Support for multi-character factor names in fractional factorial designs.
- **Examples**: Added comprehensive examples to `DistributionEstimator`.

### Changed

- **Anderson-Darling test**: Updated to use scipy's built-in interpolated p-values (more accurate, eliminates FutureWarning about missing method parameter in SciPy 1.19.0+).
- **Configuration synchronization**: `CONFIG.style` now properly synchronized with `plotlib.appearance.style`, always reflecting the actual current matplotlib style.
- **Matplotlib compatibility**: Removed deprecated rcParams parameters (`text.hinting_factor`, `text.kerning_factor`) for matplotlib 3.11+ compatibility.
- **Notebooks**: Replaced Jupyter notebooks with marimo notebooks in examples and documentation generation.
- **Type hints**: Modernized typing throughout package, replacing `Dict`/`List` with built-in `dict`/`list` types and moving sequence types to `collections.abc`.
- **Code quality**: 
  - Improved typings in `config.py`.
  - Fixed mutable default arguments.
  - Alphabetically reordered imports and `__slots__`.
  - Converted `dict(...)` to `{...}` literals.
- **Default arguments**: Uses `UNBOUNDED` as default argument in various methods instead of creating new instances.

### Fixed

- **Configuration**: CONFIG.style synchronization issue when style was changed directly via `plotlib.appearance.style.use()`.
- **LabelFacets**: 
  - `clear()` method no longer fails when artist doesn't have a `_remove_method()` method.
  - `estimate_height()` method now correctly considers multiple lines.
- **TransformPlotter**: Now uses `self.target` and `self.feature` in `super().__init__()` call instead of parameters.
- **Chart classes**: Fixed categorical assignment in Chart classes.
- **Documentation**: Fixed path handling (changed backslashes to forward slashes for cross-platform compatibility).
- **Test suite**:
  - Fixed GeneralizedLinearModel test structure and API usage.
  - Repaired test failures introduced during refactoring.
  - All tests passing with improved coverage.

### Removed

- **Legacy plotters**: `InteractionPlot` and `MainEffectsPlot` classes (incompatible with package design philosophy).
- **Dependencies**: Cleaned up unnecessary dependencies.

## [1.10.1] - 2026-03-03

### Added

- The `PairwiseMatrixCharts` class to precast module to visualize pairwise relationships between features in a dataset.
- The `Box` plotter class to plotlib module for classical boxplot visualization using matplotlib native boxplot.
- The penguins dataset to datasets module.
- Images for each precast example.
- Visual tests for Box plotter.

### Changed

- Default boxplot rcparams within daspi-dark and daspi mplstyle.

### Fixed

- Generating the list of subgroup values at SpreadOpacity class failed if some quantiles were the same, which could happen when there are many duplicate values in the data. This is now fixed by using all values of the quantiles as subgroup values instead of only the unique values.

## [1.9.3] - 2026-02-10

### Added

- Static method `by_resolution` to `FractionalFactorialDesignBuilder` class to create instances by providing resolution.
- Comprehensive tests for the new `by_resolution` method.
- Step-by-step process drawings for Gage R&R analysis.
- Enhanced documentation with additional information for 3s methodology.
- Improved gage analysis documentation and guides.

### Changed

- `GageRnRModel.uncertainties()` method now returns concatenated uncertainties for better usability.

### Fixed

- Bug in `axis` parameter of `groupby` method of `pandas` that is deprecated in pandas v3.0.0, which caused errors in `LinearModel` class.
- Bug in `strings.py` where getting USERNAME failed when using DaSPi on servers (e.g., Google Colab).
- DOE import error, could not import `get_default_generators`

## [1.9.0] - 2026-01-27

### Added

- The `agreement` parameter to `RandomProcessValue` class to define the sigma agreement for process capability calculations.
- The 3s methodology guide to the documentation.
- The gage analysis guide to the documentation.

### Changed

- The option name `disturbances` in `LinearModel` to `covariates` for better understanding.

## [1.8.0] - 2025-11-04

### Added

- The DOE module with classes and functions for design of experiments.
- The `Factor` class to DOE module.
- The `BaseDesignBuilder` class to DOE module.
- The `FullFactorialDesignBuilder` class to DOE module.
- The `FullFactorial2kDesignBuilder` class to DOE module.
- The `FractionalFactorialDesignBuilder` class to DOE module.
- Comprehensive test coverage across the entire package, now at approximately 95%.
- The property `errors` to `ProcessEstimator` class to show errors as percentage values.
- 'About DaSPi' section to documentation.
- Assert tests to check whether data are empty for `SingleChart` class.
- The method `check_current_data()` to `SingleChart` class to check if current data is empty, throws a `UserWarning` if so.
- The option to set a column name when generating descriptive statistics using `describe()` method of `Estimator` classes.
- The option to set a column name when generating process descriptions using `process_descriptions()` method of `Process` classes.
- The option to rotate, align and format tick labels. This option is applied to `SingleChart`, `MultivariateChart` and the underlying `LabelFacets` classes.

### Changed

- The property `processes` of `ProcessEstimator` class to a method.

### Fixed

- Creating uncertainties DataFrame for `GageRnRCharts` failed in certain cases.
- The functions `stdev_ci` and `variance_ci` had incorrect calculations.
- The stacked bars in `Bar` plotter were not always displayed correctly. With this fix, `t_base` is now calculated correctly.


## [1.7.0] - 2025-07-01

### Changed

- The name of `Estimator` class to `LocationDispersionEstimator` and this class now also inherits from `BaseEstimator` class.
- The property name `descriptive_statistic_attrs` of `Estimator` classes to `attrs_describe`.
- The `GageRnRModel` now calculates uncertainties according to the VDA 5 standard.

### Added

- The `BaseEstimator` class to estimation module.
- The `DistributionEstimator` class to estimation module.
- The `root_mean_square()` function to estimation module.
- The `GageStudyModel` class to model module.
- The `BaseHTMLReprModel` class to model module, all Model classes inherit from this class.
- The `CategoricalObservation` class to plotter module.
- The option to stretch the figsize by an amount for `AxesFacets` and all Chart classes.
- The `MeasurementUncertainty` class to estimation module.
- The property `k` (coverage factor) to `LocationDispersionEstimation` class.
- The options `strategy`, `agreement` and `possible_dists` to `GageEstimator` class.

### Removed

- The calculation of measurement uncertainties at `GageEstimator` class.

## [1.6.0] - 2025-06-05

### Changed

- Renamed the module `templates` to `precast`.
- Renamed `Parameter` class to `Specification`.
- The `groupby` option `observed` to `True` within Chart and Plotter classes, due to FutureWarnings.
- `LinearModel` does not require calling `fit` method by default after initialization.
- The attribute name `tick_lables` to `tick_labels` at `Dodger` class.

### Added

- The `inclination_displacement()` function to montecarlo module.
- The `coaxial()` and `perpendicular()` methods to `RandomProcessValue` class at montecarlo module.
- The `GageEstimator` class to estimation module.
- The `GageRnRModel` class to model module.
- The `GageRnRCharts` class to precast module.
- The `t_test()` function to hypothesis module.
- Unit tests across many classes.
- Documentation for plotting guide and numerous examples across many classes.
- The datasets `grnr_adjustment.csv`, `grnr_layer_thickness.csv` and `grnr_spc.csv`.
- The option `margin` to `estimate_kernel_density` and that this option can also be used in the `GaussianKDE` and `GaussianKDEContour` plotters.
- The option to get the full data range for `Estimator` `lcl` and `ucl` when setting `strategy` to 'data' and `agreement` to '1.0' or `float('inf')`.
- The `mask_missing()`, `mask_ok()` methods to `Estimator` class.
- The `mask_error()`, `mask_nok()` and `mask_ok()` methods to `ProcessEstimator` class.
- The `pos_to_ticklabels()` method for `Dodger` class.
- The `Stem` class to plotter module.

## [1.5.0] - 2025-04-29

### Changed

- `LabelAxes` draws all labels within the figure and adjusts the subplots. This ensures that all labels are always rendered.

### Fixed

- Term names for VIF and ANOVA tables are now converted correctly even if there are spaces in the factor levels.

## [1.4.5] - 2025-04-10

### Fixed

- The images should now be displayed on GH pages and PyPI.

## [1.4.4] - 2025-04-10

### Fixed

- Fixed documentation and docstrings to eliminate mkdocs warnings when building documentation.
- Typing in montecarlo module was not suitable for numpy v2.0.0.

### Changed

- Enhanced README.

## [1.4.3] - 2025-04-04

### Changed

- `RandomProcessValue` requires a `Parameter` instance instead of nominal and tolerance.

### Added

- Tests for `RandomProcessValue` class.
- Examples to docstring of `RandomProcessValue` class.

## [1.4.2] - 2025-04-03

### Added

- `Binning` class for binning precise values into a specified number of bins.
- Tests for `Binning` class.
  
### Removed

- The functions `float_to_bins` and `precise_to_bin_nominals` from montecarlo module. They are now part of `Binning` class.

## [1.4.1] - 2025-04-02

### Added

- The option `kind` to choose between 'linear' and 'quantile' approach for `float_to_bins` function in montecarlo module.
- The function `precise_to_bin_nominals` in montecarlo module.

## [1.4.0] - 2025-04-02

### Fixed

- LinearModel returned wrong parameters at highest_parameters method.
- Categoical features are now correctly handled by GaussianKDE.
- LinearModel failed when converting dtype to 'category' in optimize method.
- LinearModel residual_data method failed for non-numeric index values ​​because they were used for "observation." Now, a separate data series is created.
- ProcessEstimator n_nok was calculated incorrectly if usl was not present or 0.
- ProcessEstimator check if lsl and usl are boolean True can lead to incorrectly predictive nok values.

### Changed

- LinearModel method name highest_features to highest_parameters.
- The option center_points to show_center at CenterLocation plotter, due to consistency.
- Individual options for mean, median and control_limits at stripes method for ProcessCapabilityAnalysisCharts
- GaussianKDE and Violin uses now the same call method for plotting.
- No tuple allowed anywhere where spec_limits must be defined.
- ProcessEstimator property name "nok_pred" to "nok_fit.

### Added

- The _kw_fill method to SpreadOpacity class.
- The stripes method for ParameterRelevanceCharts.
- The option dist when instantiating ProcessCapabilityAnalysisCharts.
- The property nok_norm to ProcessEstimator class.
- The p_ks to the returned values of describe method of ProcessEstimator class.
- Tests for LinearModel highest_parameter, optimize and predict methods.
- Tests for ProcessEstimator nok_fit and nok_norm property.

## [1.3.0] - 2025-02-12

### Fixed

- PairComparisonChart failed when plotting MeanTest, because of n_groups was not set.
- The method anova() of LinearModel class failed for typ "I" under certain conditions. Automatically changed to "III" for the moment.
- The function transpose_xy_axes_params() did wrong stuff if axes were shared.

### Changed

- Dependency of matplotlib to >= 3.10.0
- Method description() of Estimator class now returns a DataFrame instead of a Series.
- Terminology for "term", "feature" and "parameter" at LinearModel class so that it is used consistently across all methods.

### Added

- Method include() for LinearModel class to re include a parameter.
- Method optimize() for LinearModel class to optimize the model.
- Method predict() for LinearModel class to predict the response.
- Examples for LinearModel class.
- Example for chart precast.

## [1.2.0] - 2025-02-12

### Fixed

- Transpose xy-axes parameters did not work for MultivariateCharts.
- LinearModel getting captions failed when printing tables.
- SingleChart had wrong key for getting color at plot method.

### Added

- Option to highlight quantiles in the fill area of Violin and GaussianKDE Plotters.
  
### Changed

- The name of the Plotter Quantiles to QuantileBoxes
- QuantileBoxes draws now not overlapping boxes

## [1.1.1] - 2025-01-24

### Added

- Option target_on_y for MultivariateChart

## [1.1.0] - 2025-01-23

### Added

- The options rows and cols in label method of JointChart used to labell the axes rows and columns.
- The Estimation class got now the min and max properties.
- The option exclude added to Estimation describe method, used to exclude variables from the analysis.
- The describe method of ProcessEstimation returns now also ok and nok as percentage values.
- A Beeswarm plotter that is comparable to the Jitter plotter. However, with Beeswarm the points are not distributed randomly, but arranged from the inside to the outside.
- A Quantiles plotter that is comparable to a boxplot. However, quantiles does not draw whiskers but rather just several boxes that show the given number of percent of the observed data.
- The option to change color, marker, target_on_y, size and width in plot method for SingleChart and JointChart.
- The option hide_axis for each Plotter class during initialization.
- The option visible_spines for each Plotter class during initialization.

### Changed

- The class name MultipleVariateChart to MultivariateChart

### Removed

- The option show_density_axis for GaussianKDE. Use hide_axis and visible_spines instead.

## [1.0.1] - 2025-01-09

### Fixed

- Calculating Z-score for ProcessEstimator failure when no specification limit is provided.

## [1.0.0] - 2025-01-09

### Added

- ProcessEstimator z_transform method and tolerance property.
- GaussianKDE ignore_feature option for plotting all at same axis base or not.
- GaussianKDE fill option for filling in the curves.
- SpreadWidth center calculation option kind.
- ProcessEstimator Z_lt property for long-term sigma level.
- ProcessEstimator Z property as sigma level process capability.
- Confidence interval functions for Cp and Cpk in confidence module.
- The function estimate_capability_confidence function in estimation module.
- CapabilityConfidenceIntervall Plotter class.
- Datasets drop_card.csv and salt_sticks.csv.
- AxesFacets mosaic option for more flexability in axes arrangement.
- AxesFacets properties flat and shape.
- Loess class in estimation module used for plotting loess curves.
- Plotting styles ggplot2, daspi-dark and seaborn.
- The module appereance in plotlib used for managing loading and saving styles.
- Colormaps used at seaborn to the module appereance.

### Changed

- Estimator agreement property gets allways the multiplier of sigma agreement.
- Chart property name default_kwds changed to kw_default.
- JointChart possability to add axes independend stripes for mean, median and control_limits
- Errorbars requires now the amount of groups. This is necessary for bonferroni adjustment.
- Chart property name axes_facets changed to Axes.
- Most of the arguments is now only available as a keyword argument in Chart classes.
- When target_on_y is set to False in SingleChart, the x and y axes params are swapped.
- The default plotting color is now black and the palette behaves like ggplot2. That means that the colors changes with the number of groups (except for the first group).

### Removed

- The marker option for TransformPlotter.

### Fixed

- ErrorBarsPlotter and JitterPlotter now use the marker option.
- GaussianKDEPlotter color option now has an effect.
- JointChart handles and labels now get the stripes stuff from all axes and not only from the last one.
- Categorical floating features are now plotted as categorical.


## [0.5.1] - 2024-11-19

### Added

- GaussianKDEContour Plotter for plotting bivariate distributions as contour lines.
- kernel_density_estimation_2d function used to calculate bivariate kernel density estimations.
- Stripe, StripeLine and StripeSpan Plotter for plotting stripes using StripesFacets class or within BlandAltman Plotter.
- Documentation site

### Changed

- StripesFacets now uses the new StripeLine and StripeSpan Plotters.
- BlandAltmanPlotter now uses the new StripeLine and StripeSpan Plotters.
- The target_on_y option is moved from StripesFacets draw method to init.
- Getting Figure and Axes behavior if not given during initialization of a Plotter class. The plt.gca() function is now used.

### Removed

- Option marker when initializing a Line Plotter. Set the marker if needed when calling the plotter.

### Fixed

- Charts got wrong colors if not given during initialization.

## [0.4.0] - 2024-10-24

### Added

- BivariateUnivariateCharts template, provides a set of charts for visualizing the relationship between a target variable and a feature variable.
- Option for Plotters to change the marker. This can be set during initialization of the Plotter.
- Option for Charts to change markers, colors and amount of size bins for categorical differentiation.
- Single feature or target label for JointCharts if all aubplots shares the corressponding axis.

### Fixed

- Categorical feature failed when using floats. Categorical features failed when using floats. Dodging is now always performed, but only with one category if dodge was set to False.

## [0.3.0] - 2024-10-09

### Added

- PairComparisonCharts template, provides a set of charts for visualizing the pairwise comparison of two variables.
- kw_where argument to filter data when calling the plot method of a Chart object. For more information see the documentation [pandas.DataFrame.where](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.where.html)

### Removed

- BaseTemplate, all template chart classes inherits directly from JointChart.

## [0.2.0] - 2024-07-10

### Added

- Option for LinearModel and variance_inflation_factor function to choose if generalized or only straightforward VIFs should be calculated.
- Option for LinearModel if all categorical features should be one-hot encoded or not.
- ParameterRelevanceCharts template and BaseTemplate as parent for ResidualsCharts and ParameterRelevanceCharts.
- anguage dependent strings for sum of squares label, effects label and ParameterRelevanceCharts texts.
- Option to skip plotting nan values for all TransformPlotters.
- Property effect_threshold for LinearModel, which returns the effect value for the given alpha risk.
- Option to skip evaluation of intercept as least significant term for LinearModel.
- Property design_matrix for LinearModel, which returns the currently encoded design matrix.
- Option to draw a percentage line when using the Pareto plotter or not.
- GVIF, its threshold, collinearity decision and method used for the VIF table.

### Changed

- Variance inflation factor function calculates now only values for equal orders.
- Variance inflation factor function returns a DataFrame instead of a Series
- Renamed attribute of LinearModel: exclude -> excluded.
- least_term method of LinearModel when evaluating by effects and some effects are equal, the highest interaction order is returned. Now it also takes into account nan values.
- eliminate method of LinearModel returns self for method chaining.
- Effects are now calculated as absolute t-values.
- Effects table keeps now the original term order (was messed up).

### Fixed

- has_insignificant_term method of LinearModel could not detect minimal terms when the attribute skip_intercept_as_least was set to True.
- Degrees of freedom for VIF table was calculated wrong.

## [0.1.0] - 2024-07-01

Initial release.

### Added

- Character strings in different languages ​​for charts and tables. The language can be set initially and the output adapts automatically. Available languages: German and English.
- Constants that are available globally throughout the package.

__Anova module:__

- LinearModel for running regressions with higher order interactions and analyzing significant terms and their elimination.
- Tables such as ANOVA, VIF and residuals.

__Statistics module:__

- Estimator for calculating statistics such as mean, stdev, skew and excess.
- ProcessEstimator as an extension of the Estimator class which also takes specification limits into account to calculate Cp and Cpk values.
- Confidence interval functions for position, spread, proportions and fit lines.
- Estimation functions for kernel density and distributions
- Hypothesis tests for normality, homogeneity of variance and independence.

__Plotlib module:__

- SingleChart for plotting single Axes charts with different plotters.
- MultivariateChart for plotting charts with multiple Axes, with the plots divided into the individual Axes depending on the categorical variates.
- JointChart for plotting multiple axes to which different plotters can be applied.
- Any type of plotters such as Bar, Violin, KDE, Scatter, Line, Errorbar, Confidence Intervals, Pareto, Bland Altmann, Parallel Coordinate and Jitter.
- Pre-built Matplotlib stylesheet
- Classifiers to classify the plots into different colors, markers or marker sizes depending on the categorical variates.
- Facets for plotting multiple charts in one figure, with the plots divided into the individual Axes depending on the categorical variates. Also for adding stribes to the charts or adding labels, titles 