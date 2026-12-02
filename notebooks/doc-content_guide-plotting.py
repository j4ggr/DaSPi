import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import os
    import sys
    from pathlib import Path
    if not str(Path.cwd()).endswith('DaSPi'):
        os.chdir(Path.cwd().parent.resolve())
    sys.path.insert(0, Path.cwd().as_posix())

    import daspi as dsp
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from math import ceil
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    DPI = 120
    KW_PLOT = {'visible_spines': 'none', 'hide_axis': 'both'}
    BASE_FIGSIZE = 2
    N_COLS = 3
    INFO = f'DaSPi v{dsp.__version__}'
    img_dir = './docs/img/'
    dsp.CONFIG.configure(username='j4ggr', style='daspi')
    INFO
    return (
        BASE_FIGSIZE,
        DPI,
        KW_PLOT,
        Line2D,
        N_COLS,
        Patch,
        ceil,
        dsp,
        img_dir,
        mo,
        np,
        pd,
        plt,
    )


@app.cell
def _(dsp):
    df_pk = dsp.load_dataset('painkillers-dissolution')
    df_iris = dsp.load_dataset('iris')
    df_card = dsp.load_dataset('drop_card')
    return df_card, df_iris, df_pk


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### AxesFacets
    """)
    return


@app.cell
def _(DPI, dsp, img_dir):
    _axes = dsp.AxesFacets(mosaic=[
        'aaa.',
        'bbbc',
        'bbbc',
        'bbbc'])
    _axes.figure.savefig(img_dir+'facets_axes-mosaic.png', bbox_inches='tight', dpi=DPI)
    _axes.figure
    return


@app.cell
def _(dsp):
    _axes = dsp.AxesFacets(
        mosaic=['a.', 'bc'], width_ratios=[3, 1], height_ratios=[1, 3])
    _axes.figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### StripesFacets
    """)
    return


@app.cell
def _(DPI, df_pk, img_dir, plt):
    _fig, _axes = plt.subplots(
        nrows=1, ncols=df_pk['employee'].nunique(), sharex=True, sharey=True)

    for _ax, (_name, _group) in zip(_axes, df_pk.groupby('employee')):
        _ax.scatter(_group['temperature'], _group['dissolution'])
        _ax.set_title(str(_name))

    _fig.savefig(img_dir+'facets_stripes-missing.png', bbox_inches='tight', dpi=DPI)
    _fig
    return


@app.cell
def _(DPI, df_pk, dsp, img_dir, plt):
    _fig, _axes = plt.subplots(
        nrows=1, ncols=df_pk['employee'].nunique(), sharex=True, sharey=True)

    for _ax, (_name, _group) in zip(_axes, df_pk.groupby('employee')):
        _stripes = dsp.StripesFacets(
            _group['dissolution'],
            target_on_y=True,
            single_axes=False,
            mean=True,
            confidence=0.95,
            spec_limits=dsp.SpecLimits(upper=25))
        _ax.scatter(_group['temperature'], _group['dissolution'])
        _ax.set_title(str(_name))
        _stripes.draw(_ax)

    _fig.savefig(img_dir+'facets_stripes-drawn.png', bbox_inches='tight', dpi=DPI)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### LabelFacets
    """)
    return


@app.cell
def _(DPI, Line2D, Patch, dsp, img_dir):
    _axes = dsp.AxesFacets(nrows=3, ncols=2, sharey=True)

    green = dsp.COLOR.GOOD
    red = dsp.COLOR.BAD

    _legend_data={
        'Lines': (
            (Line2D([0], [0], c=red), Line2D([0], [0], c=green)),
            ('red line', 'green line')),
        'Patches': (
            (Patch(color=red), Patch(color=green)), 
            ('red patch', 'green patch'))}

    _labels = dsp.LabelFacets(
        axes=_axes,
        fig_title='Title',
        sub_title='Subtitle',
        xlabel=('xlabel tl', 'xlabel tr', 'xlabel cl', 'xlabel cr', 'xlabel bl', 'xlabel br'),
        ylabel='single ylabel at center',
        info='Info goes here',
        cols=('col 1', 'col 2'),
        col_title='Column title',
        rows=('row 1', 'row 2', 'row3'),
        row_title='Row title',
        legend_data=_legend_data)
    _labels.draw()
    _axes.figure.savefig(img_dir+'facets_labels.png', bbox_inches='tight', dpi=DPI)
    _axes.figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Combination
    """)
    return


@app.cell
def _(DPI, df_pk, dsp, img_dir):
    _axes = dsp.AxesFacets(
        nrows=1, ncols=df_pk['employee'].nunique(), sharex=True, sharey=True)

    for _ax, (_name, _group) in zip(_axes, df_pk.groupby('employee')):
        _stripes = dsp.StripesFacets(
            _group['dissolution'],
            target_on_y=True,
            single_axes=False,
            mean=True,
            confidence=0.95,
            spec_limits=dsp.SpecLimits(upper=25))
        _ax.scatter(_group['temperature'], _group['dissolution'])
        _stripes.draw(_ax)

    _legend_data = {'Lines': _stripes.handles_labels()}

    _labels = dsp.LabelFacets(
        axes=_axes,
        fig_title='Painkillers Dissolution Analysis',
        sub_title='Dissolution time ~ temperature + employee',
        xlabel='Temperature (°C)',
        ylabel='Dissolution time (s)',
        info='Mini-project from the Six Sigma Black Belt training',
        cols=tuple(df_pk['employee'].unique()),
        col_title='Employee',
        legend_data=_legend_data)
    _labels.draw()

    _axes.figure.savefig(img_dir+'facets_combined.png', bbox_inches='tight', dpi=DPI)
    _axes.figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plotters
    """)
    return


@app.cell
def _(DPI, df_iris, dsp, img_dir):
    dsp.style.use('daspi')

    _axes = dsp.AxesFacets(nrows=1, ncols=1)
    _kwds = {
        'source': df_iris,
        'target': 'length',
        'feature': 'width',
        'color': dsp.DEFAULT.PLOTTING_COLOR,
        'ax': _axes[0]}

    _loess_plot = dsp.LoessLine(show_ci=True, **_kwds)
    _loess_plot()
    _scatter_plot = dsp.Scatter(**_kwds)
    _scatter_plot()

    _axes.figure.savefig(img_dir+'plotters_xy-example.png', bbox_inches='tight', dpi=DPI)
    _axes.figure
    return


@app.cell
def _(
    BASE_FIGSIZE,
    DPI,
    KW_PLOT,
    N_COLS,
    ceil,
    df_card,
    df_iris,
    dsp,
    img_dir,
):
    dsp.style.use('daspi-dark')
    _target_c='distance'
    _feature_c='observation'
    _target_i='width'
    _feature_i='length'

    _df_card = df_card.reset_index().rename(columns={'index': _feature_c})
    _df_card[_feature_c] = _df_card[_feature_c] + 1

    _plots = (
        'Line', 'Scatter', 'Stem', 'LinearRegressionLine + Scatter', 'LoessLine + Scatter', 
        'GaussianKDEContour', 'MovingAverageLine', 'ExponentialSmoothingLine')
    _n_rows = ceil(len(_plots) / N_COLS)

    kw_call_smooth={'kw_scatter': {'alpha': 0.2}}

    _chart = dsp.JointChart(
            source=(_df_card,)*3 + (df_iris,)*3 + (_df_card,)*3,
            target=(_target_c,)*3 + (_target_i,)*3 + (_target_c, _target_c, ''),
            feature=(_feature_c,)*3 + (_feature_i,)*3 + (_feature_c,)*3,
            nrows=_n_rows,
            ncols=N_COLS,
            sharex='row',
            sharey='row',
            figsize=(BASE_FIGSIZE*N_COLS, BASE_FIGSIZE*_n_rows)
        ).plot(
            dsp.Line,
            **KW_PLOT
        ).plot(
            dsp.Scatter,
            **KW_PLOT
        ).plot(
            dsp.Stem,
            **KW_PLOT
        ).plot(
            dsp.LinearRegressionLine,
            show_fit_ci=True,
            show_scatter=True,
            kw_call=kw_call_smooth,
            **KW_PLOT
        ).plot(
            dsp.LoessLine,
            show_scatter=True,
            show_fit_ci=True,
            kw_call=kw_call_smooth,
            **KW_PLOT
        ).plot(
            dsp.GaussianKDEContour,
            **KW_PLOT
        ).plot(
            dsp.MovingAverageLine,
            window=5,
            show_scatter=True,
            kw_call=kw_call_smooth,
            **KW_PLOT
        ).plot(
            dsp.ExponentialSmoothingLine,
            alpha=0.3,
            show_scatter=True,
            kw_call=kw_call_smooth,
            **KW_PLOT
        ).plot(
            dsp.HideSubplot
        ).set(
            ax=0,
            xlim=(-1, 42),
            ylim=(-5, 100)
        ).set(
            ax=3,
            xlim=(0.5, 8.5),
            ylim=(-0.5, 5)
        ).set(
            ax=6,
            xlim=(-1, 42),
            ylim=(-5, 100)
        ).label(
            axes_titles=_plots,
            legend_data=False,
        )

    _chart.save(img_dir+'plotters_xy.png', dpi=DPI)
    return


@app.cell
def _(BASE_FIGSIZE, DPI, KW_PLOT, N_COLS, ceil, df_iris, dsp, img_dir):
    dsp.style.use('daspi-dark')
    _target='width'
    _feature='species'

    _plots = (
        'Jitter', 'Beeswarm', 'GaussianKDEContourUnivariate', 'Violin', 'Box', 
        'QuantileBoxes', 'GaussianKDE', 'SpreadWidth', 'Hist')
    _n_rows = ceil(len(_plots) / N_COLS)

    _chart = dsp.JointChart(
            source=df_iris,
            target=_target,
            feature=_feature,
            nrows=_n_rows,
            ncols=N_COLS,
            sharey=True,
            target_on_y=True,
            categorical_feature=True,
            figsize=(BASE_FIGSIZE*N_COLS, BASE_FIGSIZE*_n_rows)
        ).plot(
            dsp.Jitter,
            **KW_PLOT
        ).plot(
            dsp.Beeswarm,
            **KW_PLOT
        ).plot(
            dsp.GaussianKDEContourUnivariate,
            fill=True,
            fade_outers=True,
            **KW_PLOT
        ).plot(
            dsp.Violin,
            agreements=(),
            **KW_PLOT
        ).plot(
            dsp.Box,
            **KW_PLOT
        ).plot(
            dsp.QuantileBoxes,
            **KW_PLOT
        ).plot(
            dsp.GaussianKDE,
            agreements=(),
            ignore_feature=False,
            **KW_PLOT
        ).plot(
            dsp.SpreadWidth,
            strategy='data',
            **KW_PLOT
        ).plot(
            dsp.Hist,
            density=True,
            ignore_feature=False,
            **KW_PLOT
        ).label(
            axes_titles=_plots,
        )
    _chart.axes[0].set(ylim=(-0.5, 5.5))
    _chart.axes[6].set(xlim=(-0.1, 2.9))
    _chart.axes[8].set(xlim=(-0.1, 2.9))
    _chart.save(img_dir+'plotters_univariate.png', dpi=DPI)
    _chart
    return


@app.cell
def _(BASE_FIGSIZE, DPI, KW_PLOT, N_COLS, ceil, df_card, dsp, img_dir):
    dsp.style.use('daspi-dark')
    _target='distance'
    _feature='method'
    _osg=50
    df_card['identity'] = list(range(len(df_card)//2)) * 2
    df_card['observations'] = 1
    df_card ['events'] = list(map(lambda x: 1 if x > _osg else 0, df_card[_target]))
    df_card['proportion'] = list(map(lambda x: 2/len(df_card) if x else 0, df_card['events']))

    _plots = (
        'ParallelCoordinate', 'CenterLocation + Scatter', 
        'StandardErrorMean + Scatter', 'MeanTest', 'VariationTest', 
        'CapabilityConfidenceInterval', 'ProportionTest + Bar')
    _n_plots = len(_plots)
    _n_rows = ceil(_n_plots / N_COLS)

    _chart = dsp.JointChart(
            source=df_card,
            target=(_target,)*(_n_plots -1) + ('proportion', '', ''),
            feature=_feature,
            nrows=_n_rows,
            ncols=N_COLS,
            target_on_y=True,
            categorical_feature=True,
            figsize=(BASE_FIGSIZE*N_COLS, BASE_FIGSIZE*_n_rows)
        ).plot(
            dsp.ParallelCoordinate,
            identity='identity',
            **KW_PLOT
        ).plot(
            dsp.CenterLocation,
            **KW_PLOT
        ).plot(
            dsp.Scatter,
            marker='x',
            on_last_axes=True,
            **KW_PLOT
        ).plot(
            dsp.StandardErrorMean,
            **KW_PLOT
        ).plot(
            dsp.Scatter,
            marker='x',
            on_last_axes=True,
            **KW_PLOT
        ).plot(
            dsp.MeanTest,
            n_groups=1,
            **KW_PLOT
        ).plot(
            dsp.VariationTest,
            n_groups=1,
            **KW_PLOT
        ).plot(
            dsp.CapabilityConfidenceInterval,
            n_groups=1,
            kind='cpk',
            spec_limits=dsp.SpecLimits(upper=_osg),
            **KW_PLOT
        ).plot(
            dsp.ProportionTest,
            n_groups=1,
            observations='observations',
            events='events',
            **KW_PLOT
        ).plot(
            dsp.Bar,
            method='sum',
            on_last_axes=True,
            **KW_PLOT
        ).plot(
            dsp.HideSubplot
        ).plot(
            dsp.HideSubplot
        ).label(
            axes_titles=_plots,
        )
    # _chart.axes[0, 3].set(xlim=(-0.1, 2.9))
    # _chart.axes[0, 6].set(ylim=(-0.5, 5.5))
    _chart.save(img_dir+'plotters_differences.png', dpi=DPI)
    return


@app.cell
def _(BASE_FIGSIZE, DPI, df_card, df_pk, dsp, img_dir, np, pd):
    dsp.style.use('daspi-dark')
    _plots = (
        'Pareto', 'BlandAltman', 'Probability', 'Stairs', 'StripeArea')
    _n_plots = len(_plots)

    _axes = dsp.AxesFacets(
        nrows=2,
        ncols=3,
        figsize=(BASE_FIGSIZE*3, BASE_FIGSIZE*2)
    )

    _model = dsp.LinearModel(
        source=df_pk,
        target='dissolution',
        factors=['employee', 'stirrer', 'brand', 'catalyst', 'water'],
        covariates=['temperature', 'preparation'])
    _effects =  _model.effects()
    _data = (pd
        .concat([_model.anova(typ='I'), _effects], axis=1)
        .reset_index(drop=False)
        .rename(columns={'index': dsp.ANOVA.SOURCE}))

    _pareto = dsp.Pareto(
        source=_data,
        target=dsp.ANOVA.TABLE_COLNAMES[1],
        feature=dsp.ANOVA.SOURCE,
        visible_spines ='none',
        hide_axis= 'both',
        color=dsp.DEFAULT.PLOTTING_COLOR,
        ax=_axes[0, 0])
    _pareto()

    _data = df_card.copy()
    _data['identity'] = list(range(len(_data)//2)) * 2
    _blantaltman = dsp.BlandAltman(
        source=_data,
        target='distance',
        feature='method',
        identity='identity',
        visible_spines ='none',
        hide_axis= 'both',
        color=dsp.DEFAULT.PLOTTING_COLOR,
        ax=_axes[1])
    _blantaltman()

    _probability = dsp.Probability(
        source=df_pk,
        target='dissolution',
        kind='sq',
        visible_spines='none',
        hide_axis='both',
        color=dsp.DEFAULT.PLOTTING_COLOR,
        ax=_axes[2])
    _probability(kw_scatter=dict(alpha=0.5))

    _n_bins = 12
    _counts, _edges = np.histogram(df_pk['dissolution'], bins=_n_bins)

    _stairs = dsp.Stairs(
        source=pd.DataFrame({'count': _counts}),
        target='count',
        edges=_edges,
        fill=True,
        target_on_y=True,
        visible_spines='none',
        hide_axis='both',
        color=dsp.DEFAULT.PLOTTING_COLOR,
        ax=_axes[3])
    _stairs(alpha=dsp.COLOR.FILL_ALPHA)

    _band_x = np.linspace(0, 10, 100)
    _band_width = 0.2 + 0.15 * np.abs(_band_x - 5)
    _band_center = np.sin(_band_x)
    _stripe_area = dsp.StripeArea(
        label='band',
        base=_band_x,
        lower_values=_band_center - _band_width,
        upper_values=_band_center + _band_width,
        color=dsp.DEFAULT.PLOTTING_COLOR)
    _axes[4].plot(_band_x, _band_center, color=dsp.DEFAULT.PLOTTING_COLOR)
    _stripe_area(ax=_axes[4])
    for _pos in ('top', 'bottom', 'left', 'right'):
        _axes[4].spines[_pos].set_visible(False)
    _axes[4].xaxis.set_visible(False)
    _axes[4].yaxis.set_visible(False)

    dsp.HideSubplot(ax=_axes[5])()

    _labels = dsp.LabelFacets(
        _axes,
        axes_titles=_plots).draw()

    _axes.figure.savefig(img_dir+'plotters_special.png', bbox_inches='tight', dpi=DPI)
    _axes.figure
    return


@app.cell
def _(df_iris, dsp, plt):
    dsp.style.use('seaborn')

    exogenous ='length'
    endogenous = 'width'
    _data = df_iris.sort_values(endogenous)
    _fig, _axs = plt.subplots(
        2, 2, sharex='col', sharey='row', width_ratios=[3, 1], height_ratios=[1, 3])

    tl_kde = dsp.GaussianKDE(
        source=_data,
        target=endogenous,
        target_on_y=False,
        hide_axis='feature',
        visible_spines='target',
        ax=_axs[0, 0])
    tl_kde()

    tr_hide = dsp.HideSubplot(_axs[0, 1])
    tr_hide()

    bl_linreg = dsp.LinearRegressionLine(
        source=_data,
        target=exogenous,
        feature=endogenous,
        show_fit_ci=True,
        ax=_axs[1, 0])
    bl_linreg()

    br_kde = dsp.GaussianKDE(
        source=_data,
        target=exogenous,
        target_on_y=True,
        hide_axis='feature',
        visible_spines='target',
        ax=_axs[1, 1])
    br_kde()
    _fig
    return


@app.cell
def _(DPI, df_pk, dsp, img_dir):
    dsp.style.use('daspi')

    _chart = dsp.SingleChart(
            source=df_pk,
            target='dissolution',
            feature='employee',
            hue='brand',
            dodge=True,
        ).plot(
            dsp.Beeswarm
        ).plot(
            dsp.CenterLocation,
            show_line=True,
            show_center=False,
        ).plot(
            dsp.MeanTest,
            n_groups=1,
            marker='_',
            kw_center={'size': 100}
        ).stripes(
            mean=True,
            confidence=0.95
        ).label(
            fig_title='Painkillers Dissolution Analysis',
            sub_title='Dissolution time vs. Employee, Brand, and Stirrer',
            target_label='Dissolution time (s)',
            feature_label='Employee',
            info='Mini-project from the Six Sigma Black Belt training'
        )

    _chart.save(img_dir+'plotters_single-chart_example.png', dpi=DPI)
    return


if __name__ == "__main__":
    app.run()
