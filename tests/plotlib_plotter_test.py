import sys
import pytest

import matplotlib
matplotlib.use('Agg')

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from pytest import approx

sys.path.append(Path(__file__).parent.resolve()) # type: ignore

from daspi import LINE
from daspi import COLOR
from daspi import DEFAULT
from daspi import CATEGORY
from daspi import PLOTTER
from daspi import STR
from daspi.plotlib.plotter import *
from daspi.statistics.estimation import Lowess


class TestPlotterColorSync:
    """Covers the generic `Plotter.__init_subclass__` wrapper that
    keeps `self.color` in sync with a `color` override passed to
    `__call__` (e.g. via `kw_call`), regardless of which concrete
    Plotter subclass is used."""

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame(dict(x=[1, 2, 3], y=[1.0, 2.0, 3.0]))

    def test_call_color_override_syncs_self_color(
            self, source: pd.DataFrame, ax: Axes) -> None:
        line = Line(source=source, target='y', feature='x', ax=ax)
        line(color='firebrick')
        assert line.color == 'firebrick'

    def test_no_color_override_keeps_default(
            self, source: pd.DataFrame, ax: Axes) -> None:
        line = Line(source=source, target='y', feature='x', ax=ax)
        default_color = line.color
        line()
        assert line.color == default_color


class TestStairs:

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame({'value': [1.0, 3.0, 2.0]})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_call_draws_stairs_with_edges(
            self, source: pd.DataFrame, ax: Axes) -> None:
        edges = [0, 1, 2, 4]
        plotter = Stairs(
            source=source, target='value', edges=edges, ax=ax)

        plotter(color='firebrick')

        patch = ax.patches[-1]
        vertices = patch.get_path().vertices
        assert np.allclose(np.unique(vertices[:, 0]), edges)
        assert np.allclose(
            np.unique(vertices[:, 1]), [0, 1, 2, 3])
        assert to_hex(patch.get_edgecolor()) == to_hex('firebrick')

    def test_call_supports_horizontal_orientation(
            self, source: pd.DataFrame, ax: Axes) -> None:
        edges = [-1, 0, 2, 3]
        plotter = Stairs(
            source=source,
            target='value',
            edges=edges,
            target_on_y=False,
            baseline=None,
            ax=ax)

        plotter()

        assert np.allclose(
            np.unique(ax.patches[-1].get_path().vertices[:, 1]), edges)
        assert plotter.kw_default['orientation'] == 'horizontal'

    def test_call_can_override_edges_and_fill(
            self, source: pd.DataFrame, ax: Axes) -> None:
        plotter = Stairs(source=source, target='value', ax=ax)

        plotter(edges=[10, 11, 12, 13], fill=True)

        patch = ax.patches[-1]
        assert np.allclose(
            np.unique(patch.get_path().vertices[:, 0]), [10, 11, 12, 13])
        assert patch.get_fill()


class TestHeatmap:

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame({
            'a': [1.0, 2.0, 3.0, 4.0],
            'b': [4.0, 3.0, 2.0, 1.0],
            'label': list('wxyz'),
        })

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_direct_matrix_draws_values_and_labels(
            self, source: pd.DataFrame, ax: Axes) -> None:
        matrix = source[['a', 'b']].corr()
        plotter = Heatmap(source=matrix, ax=ax, cbar=False, annot=False)

        plotter()

        assert np.allclose(ax.images[-1].get_array(), matrix.to_numpy())
        assert [text.get_text() for text in ax.get_xticklabels()] == ['a', 'b']
        assert [text.get_text() for text in ax.get_yticklabels()] == ['a', 'b']

    def test_default_uses_daspi_diverging_colormap(
            self, source: pd.DataFrame, ax: Axes) -> None:
        plotter = Heatmap(
            source=source[['a', 'b']].corr(),
            ax=ax,
            cbar=False,
            annot=False)

        plotter()

        assert plotter.cmap == 'daspi_diverging'
        assert ax.images[-1].cmap.name == 'daspi_diverging'
        assert 'daspi_diverging_r' in colormaps

    def test_allows_colormap_override(
            self, source: pd.DataFrame, ax: Axes) -> None:
        plotter = Heatmap(
            source=source[['a', 'b']].corr(),
            cmap='viridis',
            ax=ax,
            cbar=False,
            annot=False)

        plotter()

        assert ax.images[-1].cmap.name == 'viridis'

    def test_correlation_selects_numerical_columns(
            self, source: pd.DataFrame, ax: Axes) -> None:
        plotter = Heatmap(
            source=source, correlation=True, ax=ax, cbar=False)

        assert list(plotter.matrix.columns) == ['a', 'b']
        assert np.allclose(
            plotter.matrix.to_numpy(),
            source[['a', 'b']].corr().to_numpy())
        assert plotter.vmin == -1.0
        assert plotter.vmax == 1.0

    def test_upper_mask_hides_cells_and_annotations(
            self, source: pd.DataFrame, ax: Axes) -> None:
        matrix = source[['a', 'b']].corr()
        plotter = Heatmap(
            source=matrix, mask='upper', ax=ax, cbar=False)

        plotter()

        image_data = np.ma.getmaskarray(ax.images[-1].get_array())
        assert image_data.tolist() == [[False, True], [False, False]]
        assert [text.get_text() for text in ax.texts] == [
            '1.00', '-1.00', '1.00']

    def test_adds_colorbar(self, source: pd.DataFrame, ax: Axes) -> None:
        figure = ax.figure
        initial_axes = len(figure.axes)

        Heatmap(source=source[['a', 'b']].corr(), ax=ax)()

        assert len(figure.axes) == initial_axes + 1

    def test_rejects_non_numerical_matrix(
            self, source: pd.DataFrame, ax: Axes) -> None:
        with pytest.raises(TypeError, match='numerical'):
            Heatmap(source=source, ax=ax)


class TestStep:

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame({
            'x': [1.0, 2.0, 4.0],
            'y': [2.0, 1.0, 3.0]})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.mark.parametrize(
        ('where', 'drawstyle'),
        [('pre', 'steps-pre'), ('post', 'steps-post'), ('mid', 'steps-mid')])
    def test_call_sets_positions_and_drawstyle(
            self,
            source: pd.DataFrame,
            ax: Axes,
            where: str,
            drawstyle: str) -> None:
        plotter = Step(source=source, target='y', feature='x', ax=ax)

        plotter(where=where)

        line = ax.lines[-1]
        assert np.allclose(line.get_xdata(), source['x'])
        assert np.allclose(line.get_ydata(), source['y'])
        assert line.get_drawstyle() == drawstyle

    def test_call_supports_target_on_x(
            self, source: pd.DataFrame, ax: Axes) -> None:
        plotter = Step(
            source=source, target='y', feature='x',
            target_on_y=False, ax=ax)

        plotter(marker='o', color='navy')

        line = ax.lines[-1]
        assert np.allclose(line.get_xdata(), source['y'])
        assert np.allclose(line.get_ydata(), source['x'])
        assert line.get_marker() == 'o'
        assert to_hex(line.get_color()) == to_hex('navy')


class TestStripe:
    
    class ConcreteStripe(Stripe):
        @property
        def handle(self) -> Patch:
            return Patch()
            
        def __call__(self, ax, **kwds) -> None:
            pass

    @pytest.fixture
    def stripe(self) -> ConcreteStripe:
        return self.ConcreteStripe(
            label='test',
            orientation='horizontal', 
            position=1.0,
            width=0.5
        )

    def test_init_defaults(self, stripe: ConcreteStripe) -> None:
        assert stripe.color == COLOR.STRIPE
        assert stripe.lower_limit == 0.0
        assert stripe.upper_limit == 1.0
        assert stripe.zorder == 0.7
        assert stripe.show_position == False

    def test_decimals_property(self) -> None:
        stripe = self.ConcreteStripe('test', 0.1, 1.0, 'vertical')
        assert stripe.decimals == 4
        
        stripe = self.ConcreteStripe('test', 3.0, 1.0, 'vertical')
        assert stripe.decimals == 3
        
        stripe = self.ConcreteStripe('test', 25.0, 1.0, 'vertical')
        assert stripe.decimals == 2
        
        stripe = self.ConcreteStripe('test', 500.0, 1.0, 'vertical')
        assert stripe.decimals == 1
        
        stripe = self.ConcreteStripe('test', 10000.0, 1.0, 'vertical')
        assert stripe.decimals == 0

    def test_determine_decimals(self) -> None:
        assert Stripe.determine_decimals(0.1) == 4
        assert Stripe.determine_decimals(2.5) == 3
        assert Stripe.determine_decimals(25.0) == 2
        assert Stripe.determine_decimals(500.0) == 1
        assert Stripe.determine_decimals(10000.0) == 0

    def test_label_with_position(self) -> None:
        stripe = self.ConcreteStripe(
            'test', 1.234, 1.0, 'horizontal', show_position=True)
        assert stripe.label == '$test=1.234$'
        
        stripe = self.ConcreteStripe('test', 10000, 1.0, 'horizontal', show_position=True)
        assert stripe.label == '$test=10000$'

    def test_label_without_position(self, stripe: ConcreteStripe) -> None:
        assert stripe.label == '$test$'

    def test_identity(self, stripe: ConcreteStripe) -> None:
        expected = f'$test$_{COLOR.STRIPE}'
        assert stripe.identity == expected


class TestStripeLine:

    @pytest.fixture
    def stripe(self) -> StripeLine:
        return StripeLine(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0
        )
    
    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_init_defaults(self, stripe: StripeLine) -> None:
        assert stripe.color == COLOR.STRIPE
        assert stripe.lower_limit == 0.0
        assert stripe.upper_limit == 1.0
        assert stripe.zorder == 0.7
        assert stripe.show_position == False
        assert stripe.linestyle == LINE.DASHED

    def test_init_custom_values(self) -> None:
        stripe = StripeLine(
            label='custom',
            orientation='vertical',
            position=2.0,
            color='red',
            lower_limit=0.5,
            upper_limit=1.5,
            zorder=1.0,
            show_position=True,
            linestyle='solid',
            width=3.0
        )
        assert stripe.color == 'red'
        assert stripe.lower_limit == 0.5
        assert stripe.upper_limit == 1.5
        assert stripe.zorder == 1.0
        assert stripe.show_position == True
        assert stripe.linestyle == 'solid'
        assert stripe.width == 3.0
    
    def test_init_priorities(self) -> None:
        stripe = StripeLine(
            label='custom',
            orientation='vertical',
            position=2.0,
            width=1,
            color='red',
            linestyle='solid',)
        assert stripe.width == 1
        assert stripe.color == 'red'
        assert stripe.linestyle == 'solid'
        
        stripe = StripeLine(
            label='custom',
            orientation='vertical',
            position=2.0,
            width=1,
            linewidth=2,
            color='red',
            linestyle='solid',)
        assert stripe.width == 2
        assert stripe.color == 'red'
        assert stripe.linestyle == 'solid'
        stripe = StripeLine(
            label='custom',
            orientation='vertical',
            position=2.0,
            width=1,
            linewidth=2,
            lw=3,
            color='red',
            c='blue',
            linestyle='solid',
            ls='dashed')
        assert stripe.width == 3
        assert stripe.color == 'blue'
        assert stripe.linestyle == 'dashed'

    def test_init_with_kwds(self) -> None:
        stripe = StripeLine(
            label='kwds',
            orientation='horizontal',
            position=1.0,
            ls='dotted',
            lw=4.0,
            c='blue'
        )
        assert stripe.linestyle == 'dotted'
        assert stripe.width == 4.0
        assert stripe.color == 'blue'
    
    def test_call_idempotent(self, stripe: StripeLine, ax: Axes) -> None:
        assert not ax in stripe._axes
        n_axes = len(stripe._axes)
        stripe(ax)
        n_lines = len(ax.lines)
        assert ax in stripe._axes
        assert len(stripe._axes) == n_axes + 1
        stripe(ax)
        assert len(ax.lines) == n_lines
        assert len(stripe._axes) == n_axes + 1

    def test_call_horizontal(self, stripe: StripeLine, ax: Axes) -> None:
        stripe(ax)
        assert ax in stripe._axes
        assert len(ax.lines) == 1
        line = ax.lines[0]
        assert line.get_ydata()[0] == stripe.position # type: ignore
        assert line.get_color() == stripe.color
        assert line.get_linewidth() == stripe.width
        assert line.get_zorder() == stripe.zorder

    def test_call_vertical(self, ax: Axes) -> None:
        stripe = StripeLine(
            label='vertical',
            orientation='vertical',
            position=2.0,
            color='red')
        assert not ax in stripe._axes
        n_lines = len(ax.lines)
        stripe(ax)
        assert len(ax.lines) == n_lines + 1
        assert ax in stripe._axes
        line = ax.lines[-1]
        assert line.get_xdata()[0] == stripe.position # type: ignore
        assert line.get_color() == stripe.color
        assert line.get_linewidth() == stripe.width
        assert line.get_zorder() == stripe.zorder

    def test_handle_properties(self, stripe: StripeLine) -> None:
        handle = stripe.handle
        assert isinstance(handle, Line2D)
        assert handle.get_color() == COLOR.STRIPE
        assert handle.get_linewidth() == stripe.width
        assert handle.get_linestyle() == '--'
        assert handle.get_markersize() == 0
        assert len(handle.get_xdata()) == 0 # type: ignore
        assert len(handle.get_ydata()) == 0 # type: ignore

        stripe = StripeLine(
            label='test',
            orientation='horizontal', 
            position=1.0,
            width=3.0,
            color='red',
            linestyle=':')
        handle = stripe.handle
        assert handle.get_color() == 'red'
        assert handle.get_linewidth() == 3.0
        assert handle.get_linestyle() == ':'



class TestStripeSpan:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_init_with_position_width(self) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0)
        assert stripe.lower_position == 0.0
        assert stripe.upper_position == 2.0
        assert stripe.position == 1.0
        assert stripe.width == 2.0
        assert stripe.color == COLOR.STRIPE
        assert stripe.alpha == COLOR.CI_ALPHA
        assert stripe.lower_limit == 0.0
        assert stripe.upper_limit == 1.0
        assert stripe.zorder == 0.7
        assert stripe.border_linewidth == 0

    def test_init_with_lower_upper_position(self) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='vertical',
            lower_position=0.0,
            upper_position=2.0)
        assert stripe.lower_position == 0.0
        assert stripe.upper_position == 2.0
        assert stripe.position == 1.0
        assert stripe.width == 2.0

    def test_init_invalid_parameters(self) -> None:
        with pytest.raises(AssertionError):
            StripeSpan(
                label='test',
                orientation='horizontal',
                position=1.0,
                width=2.0,
                lower_position=0.0,
                upper_position=2.0)

        with pytest.raises(AssertionError):
            StripeSpan(
                label='test',
                orientation='horizontal')
            
        with pytest.raises(AssertionError):
            StripeSpan(
                label='test',
                orientation='horizontal',
                position=1.0,
                lower_position=0.0,
                upper_position=2.0)

        with pytest.raises(AssertionError):
            StripeSpan(
                label='test',
                orientation='horizontal',
                position=1.0,
                width=2.0,
                upper_position=2.0)

    def test_handle_property(self) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0)
        handle = stripe.handle
        assert isinstance(handle, Patch)
        assert handle.get_alpha() == COLOR.CI_ALPHA
        assert to_hex(handle.get_facecolor()) == COLOR.STRIPE.lower()
        
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0,
            color=COLOR.PALETTE[0],
            alpha=0.123)
        handle = stripe.handle
        assert isinstance(handle, Patch)
        assert handle.get_alpha() == 0.123
        assert to_hex(handle.get_facecolor()) == to_hex(COLOR.PALETTE[0]).lower()

    def test_call_horizontal(self, ax: Axes) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0,
            border_linewidth=1.0)
        stripe(ax)
        assert ax in stripe._axes
        assert len(ax.patches) == 1
        patch = ax.patches[0]
        assert patch.get_alpha() == COLOR.CI_ALPHA
        assert patch.get_linewidth() == 1.0
        assert patch.get_zorder() == 0.7

    def test_call_vertical(self, ax: Axes) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='vertical',
            position=1.0,
            width=2.0)
        stripe(ax)
        assert ax in stripe._axes
        assert len(ax.patches) == 1

    def test_call_idempotent(self, ax: Axes) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0)
        stripe(ax)
        n_patches = len(ax.patches)
        stripe(ax)
        assert len(ax.patches) == n_patches

    def test_custom_styling(self, ax: Axes) -> None:
        stripe = StripeSpan(
            label='test',
            orientation='horizontal',
            position=1.0,
            width=2.0,
            color='red',
            alpha=0.3,
            zorder=2.0,
            border_linewidth=2.0)
        stripe(ax)
        patch = ax.patches[0]
        assert patch.get_facecolor()[:3] == (1.0, 0.0, 0.0)
        assert patch.get_alpha() == 0.3
        assert patch.get_zorder() == 2.0
        assert patch.get_linewidth() == 2.0


class TestStripeArea:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def base(self) -> np.ndarray:
        return np.linspace(0, 10, 11)

    def test_init_defaults(self, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1)
        assert np.array_equal(stripe.base, base)
        assert np.array_equal(stripe.lower_values, base - 1)
        assert np.array_equal(stripe.upper_values, base + 1)
        assert stripe.where is None
        assert stripe.interpolate == False
        assert stripe.step is None
        assert stripe.color == COLOR.STRIPE
        assert stripe.alpha == COLOR.CI_ALPHA
        assert stripe.zorder == 0.7
        assert stripe.border_linewidth == 0
        assert stripe.show_position == False

    def test_init_broadcasts_scalars(self, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=-1.0,
            upper_values=1.0)
        assert stripe.lower_values.shape == base.shape
        assert stripe.upper_values.shape == base.shape
        assert np.all(stripe.lower_values == -1.0)
        assert np.all(stripe.upper_values == 1.0)

    def test_init_position_and_width(self, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=-1.0,
            upper_values=1.0)
        assert stripe.position == approx(0.0)
        assert stripe.width == approx(2.0)

    def test_init_where_mask(self, base: np.ndarray) -> None:
        where = base > 5
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            where=where)
        assert stripe.where is not None
        assert np.array_equal(stripe.where, where)

    def test_init_with_kwds(self, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            c='blue',
            lw=2.0)
        assert stripe.color == 'blue'
        assert stripe.border_linewidth == 2.0

    def test_handle_property(self, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            color=COLOR.PALETTE[0],
            alpha=0.123)
        handle = stripe.handle
        assert isinstance(handle, Patch)
        assert handle.get_alpha() == 0.123
        assert to_hex(handle.get_facecolor()) == to_hex(COLOR.PALETTE[0]).lower()

    def test_call_horizontal(self, ax: Axes, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            border_linewidth=1.0)
        stripe(ax)
        assert ax in stripe._axes
        assert len(ax.collections) == 1
        collection = ax.collections[0]
        assert collection.get_alpha() == COLOR.CI_ALPHA
        assert collection.get_zorder() == 0.7

    def test_call_vertical(self, ax: Axes, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            orientation='vertical')
        stripe(ax)
        assert ax in stripe._axes
        assert len(ax.collections) == 1

    def test_call_idempotent(self, ax: Axes, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1)
        stripe(ax)
        n_collections = len(ax.collections)
        stripe(ax)
        assert len(ax.collections) == n_collections

    def test_call_with_where(self, ax: Axes, base: np.ndarray) -> None:
        where = base > 5
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            where=where)
        stripe(ax)
        collection = ax.collections[0]
        # the filled polygon should only span the masked (base > 5) region
        xs = collection.get_paths()[0].vertices[:, 0]
        assert xs.min() >= 5.0

    def test_custom_styling(self, ax: Axes, base: np.ndarray) -> None:
        stripe = StripeArea(
            label='test',
            base=base,
            lower_values=base - 1,
            upper_values=base + 1,
            color='red',
            alpha=0.3,
            zorder=2.0,
            border_linewidth=2.0)
        stripe(ax)
        collection = ax.collections[0]
        assert collection.get_facecolor()[0][:3] == approx((1.0, 0.0, 0.0))
        assert collection.get_alpha() == 0.3
        assert collection.get_zorder() == 2.0


class TestMovingAverageLine:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame(dict(
            x=np.arange(20),
            y=np.array([1.0, 3.0] * 10)))

    def test_rolling_mean_values(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=2, ax=ax)
        expected = source['y'].rolling(window=2).mean().to_numpy()
        assert np.allclose(
            ma.source[PLOTTER.SMOOTHED_TARGET].to_numpy(),
            expected,
            equal_nan=True)

    def test_sorts_by_feature(self, ax: Axes) -> None:
        source = pd.DataFrame(dict(x=[3, 1, 2], y=[30.0, 10.0, 20.0]))
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=1, ax=ax)
        assert list(ma.source[PLOTTER.SMOOTHED_FEATURE]) == [1, 2, 3]
        assert list(ma.source[PLOTTER.SMOOTHED_TARGET]) == [10.0, 20.0, 30.0]

    def test_uses_observation_order_without_feature(self, ax: Axes) -> None:
        source = pd.DataFrame(dict(y=[1.0, 2.0, 3.0]))
        ma = MovingAverageLine(source=source, target='y', window=1, ax=ax)
        assert list(ma.source[PLOTTER.SMOOTHED_FEATURE]) == [1, 2, 3]

    def test_legend_label(self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=5, ax=ax)
        assert ma.legend_label == f'{STR["moving_average"]} (n=5)'

    def test_call_draws_line(self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=3, color='red',
            ax=ax)
        ma()
        assert len(ax.lines) == 1
        assert ax.lines[0].get_color() == 'red'
        assert ax.lines[0].get_marker() == ''

    def test_show_scatter_draws_raw_observations(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=3, marker='o',
            show_scatter=True, ax=ax)
        ma()
        assert ax.lines[0].get_marker() == ''
        assert len(ax.collections) == 1
        scatter = ax.collections[0]
        offsets = scatter.get_offsets()
        assert np.allclose(offsets[:, 0], source['x'])
        assert np.allclose(offsets[:, 1], source['y'])
        assert scatter.get_paths()[0] is not None

    def test_show_scatter_respects_target_on_y_false(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=3,
            show_scatter=True, target_on_y=False, ax=ax)
        ma()
        offsets = ax.collections[0].get_offsets()
        assert np.allclose(offsets[:, 0], source['y'])
        assert np.allclose(offsets[:, 1], source['x'])

    def test_no_show_scatter_draws_no_collection(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=3, ax=ax)
        ma()
        assert len(ax.collections) == 0

    def test_call_color_override_syncs_legend_color(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ma = MovingAverageLine(
            source=source, target='y', feature='x', window=3, ax=ax)
        ma(color='firebrick')
        assert ax.lines[0].get_color() == 'firebrick'
        assert ma.color == 'firebrick'


class TestExponentialSmoothingLine:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame(dict(
            x=np.arange(20),
            y=np.array([1.0, 3.0] * 10)))

    def test_ewm_mean_values(self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3, ax=ax)
        expected = source['y'].ewm(alpha=0.3, adjust=False).mean().to_numpy()
        assert np.allclose(
            ema.source[PLOTTER.SMOOTHED_TARGET].to_numpy(), expected)

    def test_invalid_alpha_raises(self, source: pd.DataFrame, ax: Axes) -> None:
        with pytest.raises(AssertionError):
            ExponentialSmoothingLine(
                source=source, target='y', feature='x', alpha=0.0, ax=ax)
        with pytest.raises(AssertionError):
            ExponentialSmoothingLine(
                source=source, target='y', feature='x', alpha=1.5, ax=ax)

    def test_legend_label(self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.2, ax=ax)
        assert ema.legend_label == f'{STR["exponential_smoothing"]} (\u03b1=0.2)'

    def test_call_draws_line(self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3, color='navy',
            ax=ax)
        ema()
        assert len(ax.lines) == 1
        assert ax.lines[0].get_color() == 'navy'
        assert ax.lines[0].get_marker() == ''

    def test_show_scatter_draws_raw_observations(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3, marker='o',
            show_scatter=True, ax=ax)
        ema()
        assert ax.lines[0].get_marker() == ''
        assert len(ax.collections) == 1
        scatter = ax.collections[0]
        offsets = scatter.get_offsets()
        assert np.allclose(offsets[:, 0], source['x'])
        assert np.allclose(offsets[:, 1], source['y'])

    def test_show_scatter_respects_target_on_y_false(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3,
            show_scatter=True, target_on_y=False, ax=ax)
        ema()
        offsets = ax.collections[0].get_offsets()
        assert np.allclose(offsets[:, 0], source['y'])
        assert np.allclose(offsets[:, 1], source['x'])

    def test_no_show_scatter_draws_no_collection(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3, ax=ax)
        ema()
        assert len(ax.collections) == 0

    def test_call_color_override_syncs_legend_color(
            self, source: pd.DataFrame, ax: Axes) -> None:
        ema = ExponentialSmoothingLine(
            source=source, target='y', feature='x', alpha=0.3, ax=ax)
        ema(color='navy')
        assert ax.lines[0].get_color() == 'navy'
        assert ema.color == 'navy'


class TestLoessLine:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        np.random.seed(0)
        x = 5 * np.random.random(30)
        return pd.DataFrame(dict(
            x=x,
            y=np.sin(x) * 3 * np.exp(-x) + np.random.normal(0, 0.2, 30)))

    def test_call_draws_line_with_n_points(
            self, source: pd.DataFrame, ax: Axes) -> None:
        loess = LoessLine(
            source=source, target='y', feature='x', n_points=20, color='red',
            ax=ax)
        loess()
        assert len(ax.lines) == 1
        assert ax.lines[0].get_color() == 'red'
        assert ax.lines[0].get_marker() == ''
        assert len(ax.lines[0].get_xdata()) == 20

    def test_show_scatter_draws_raw_observations_not_fitted_sequence(
            self, source: pd.DataFrame, ax: Axes) -> None:
        """Regression test: `show_scatter` must draw the original,
        pre-fitting observations, not points on the fitted lowess
        curve (which has its own, generally different, `n_points`
        length)."""
        loess = LoessLine(
            source=source, target='y', feature='x', n_points=20,
            show_scatter=True, ax=ax)
        loess()
        assert len(ax.collections) == 1
        offsets = loess.ax.collections[0].get_offsets()
        assert len(offsets) == len(source)
        assert len(offsets) != len(ax.lines[0].get_xdata())
        assert np.allclose(np.sort(offsets[:, 0]), np.sort(source['x']))
        assert np.allclose(np.sort(offsets[:, 1]), np.sort(source['y']))

    def test_show_scatter_respects_target_on_y_false(
            self, source: pd.DataFrame, ax: Axes) -> None:
        loess = LoessLine(
            source=source, target='y', feature='x', show_scatter=True,
            target_on_y=False, ax=ax)
        loess()
        offsets = ax.collections[0].get_offsets()
        assert np.allclose(np.sort(offsets[:, 0]), np.sort(source['y']))
        assert np.allclose(np.sort(offsets[:, 1]), np.sort(source['x']))

    def test_no_show_scatter_draws_no_collection(
            self, source: pd.DataFrame, ax: Axes) -> None:
        loess = LoessLine(source=source, target='y', feature='x', ax=ax)
        loess()
        assert len(ax.collections) == 0

    def test_lowess_kind_uses_robust_local_linear_model(
            self, source: pd.DataFrame, ax: Axes) -> None:
        line = LoessLine(
            source=source, target='y', feature='x', kind='LOWESS',
            iterations=1, ax=ax)

        assert isinstance(line.model, Lowess)
        assert line.model.order == 1

    def test_invalid_kind_is_rejected(
            self, source: pd.DataFrame, ax: Axes) -> None:
        with pytest.raises(ValueError, match='kind must be'):
            LoessLine(
                source=source, target='y', feature='x',
                kind='invalid', ax=ax) # type: ignore

class TestPareto:

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        return pd.DataFrame(dict(
            x=list('abcdefghijklmno'),
            y=list(100/x for x in range(1, 16))))

    def test_no_threshold_keeps_all_levels(
            self, source: pd.DataFrame, ax: Axes) -> None:
        pareto = Pareto(source=source, target='y', feature='x', ax=ax)
        assert pareto.threshold is None
        assert pareto.rest_label == STR['rest']
        assert len(pareto.source) == len(source)
        assert set(pareto.source['x']) == set(source['x'])

    def test_default_rest_label_follows_language(
            self, source: pd.DataFrame, ax: Axes) -> None:
        with STR.use_language('de'):
            pareto = Pareto(
                source=source, target='y', feature='x', threshold=10,
                ax=ax)
            assert pareto.rest_label == 'Rest'
            assert 'Rest' in set(pareto.source['x'])

    def test_threshold_combines_low_values_into_rest(
            self, source: pd.DataFrame, ax: Axes) -> None:
        pareto = Pareto(
            source=source, target='y', feature='x', threshold=10, ax=ax)
        assert 'rest' in set(pareto.source['x'])
        kept = source.loc[source['y'] > 10, 'x']
        combined = source.loc[source['y'] <= 10, 'y'].sum()
        assert set(pareto.source['x']) == set(kept) | {'rest'}
        rest_value = pareto.source.loc[
            pareto.source['x'] == 'rest', 'y'].iat[0]
        assert rest_value == approx(combined)
        assert len(pareto.source) == len(kept) + 1

    def test_threshold_with_custom_rest_label(
            self, source: pd.DataFrame, ax: Axes) -> None:
        pareto = Pareto(
            source=source, target='y', feature='x', threshold=10,
            rest_label='others', ax=ax)
        assert 'others' in set(pareto.source['x'])
        assert 'rest' not in set(pareto.source['x'])

    def test_threshold_none_below_combines_nothing(
            self, source: pd.DataFrame, ax: Axes) -> None:
        pareto = Pareto(
            source=source, target='y', feature='x', threshold=0, ax=ax)
        assert 'rest' not in set(pareto.source['x'])
        assert len(pareto.source) == len(source)

    def test_threshold_rest_label_collision_raises(
            self, source: pd.DataFrame, ax: Axes) -> None:
        with pytest.raises(AssertionError) as err:
            Pareto(
                source=source, target='y', feature='x', threshold=10,
                rest_label='a', ax=ax)
        assert 'rest_label' in str(err.value)

    def test_threshold_with_method_aggregates_before_combining(
            self, ax: Axes) -> None:
        source = pd.DataFrame(dict(
            x=['a', 'a', 'b', 'b', 'c'],
            y=[1, 1, 2, 2, 20]))
        pareto = Pareto(
            source=source, target='y', feature='x', threshold=3,
            method='sum', ax=ax)
        values = dict(zip(pareto.source['x'], pareto.source['y']))
        assert values['c'] == approx(20)
        assert values['b'] == approx(4)
        assert values['rest'] == approx(2)
        assert 'a' not in values


class TestGaussianKDEContourUnivariate:
    
    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        """Create sample data for testing."""
        np.random.seed(42)
        data = {
            'category': ['A'] * 30 + ['B'] * 30,
            'value': np.concatenate([
                np.random.normal(10, 2, 30),
                np.random.normal(15, 2, 30)
            ])
        }
        return pd.DataFrame(data)
    
    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_init_defaults(self, sample_data: pd.DataFrame) -> None:
        """Test initialization with default parameters."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category'
        )
        assert plotter.fill == True
        assert plotter.n_points == DEFAULT.KD_SEQUENCE_LEN
        assert plotter.width == CATEGORY.FEATURE_SPACE
        assert plotter.shape == (DEFAULT.KD_SEQUENCE_LEN, DEFAULT.KD_SEQUENCE_LEN)
        assert plotter.target == 'value'
        assert plotter.feature == 'category'
        assert plotter.target_on_y == True

    def test_init_custom_parameters(self, sample_data: pd.DataFrame) -> None:
        """Test initialization with custom parameters."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            width=0.5,
            fill=False,
            fade_outers=False,
            n_points=50,
            target_on_y=False,
            color='red'
        )
        assert plotter.fill == False
        assert plotter.n_points == 50
        assert plotter.width == 0.5
        assert plotter.shape == (50, 50)
        assert plotter.target_on_y == False
        assert plotter.color == 'red'

    def test_colormap_with_fill(self, sample_data: pd.DataFrame) -> None:
        """Test colormap creation when fill=True."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            fill=True,
            color='blue'
        )
        assert plotter.cmap is not None
        # The colormap should have transparent at one end and the color at the other
        assert plotter.cmap(0.0)[3] == 0.0  # transparent
        # The other end should be the specified color (blue)

    def test_colormap_with_fade_outers(self, sample_data: pd.DataFrame) -> None:
        """Test colormap creation when fill=False and fade_outers=True."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            fill=False,
            fade_outers=True,
            color='green'
        )
        assert plotter.cmap is not None
        # When fade_outers=True, colormap should fade from transparent to color
        assert plotter.cmap(0.0)[3] == 0.0  # transparent at start

    def test_colormap_without_fade(self, sample_data: pd.DataFrame) -> None:
        """Test colormap creation when fill=False and fade_outers=False."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            fill=False,
            fade_outers=False,
            color='red'
        )
        assert plotter.cmap is not None

    def test_kw_default_property(self, sample_data: pd.DataFrame) -> None:
        """Test that kw_default returns correct keyword arguments."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category'
        )
        kwds = plotter.kw_default
        assert 'cmap' in kwds
        assert kwds['cmap'] == plotter.cmap

    def test_transform_method(self, sample_data: pd.DataFrame) -> None:
        """Test the transform method creates correct data structure."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            n_points=20
        )
        
        # Get data for one category
        category_data = sample_data[sample_data['category'] == 'A']
        feature_data = 0.5  # arbitrary feature position
        
        result = plotter.transform(feature_data, category_data['value'])
        
        # Check result structure
        assert isinstance(result, pd.DataFrame)
        assert 'category' in result.columns
        assert 'value' in result.columns
        assert PLOTTER.TRANSFORMED_FEATURE in result.columns
        assert PLOTTER.F_BASE_NAME in result.columns
        
        # Check result dimensions - should be n_points^2 for 2D KDE
        assert len(result) == 400  # 20 * 20
        
        # Check F_BASE_NAME is consistent
        assert (result[PLOTTER.F_BASE_NAME] == feature_data).all()

    def test_call_with_fill(self, sample_data: pd.DataFrame, ax: Axes) -> None:
        """Test plotting with fill=True creates contourf."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            fill=True,
            n_points=20,
            ax=ax
        )
        
        initial_collections = len(ax.collections)
        plotter()
        
        # contourf adds collections to the axes
        assert len(ax.collections) > initial_collections

    def test_call_without_fill(self, sample_data: pd.DataFrame, ax: Axes) -> None:
        """Test plotting with fill=False creates contour lines."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            fill=False,
            n_points=20,
            ax=ax
        )
        
        initial_collections = len(ax.collections)
        plotter()
        
        # contour adds collections to the axes
        assert len(ax.collections) > initial_collections

    def test_target_on_y_true(self, sample_data: pd.DataFrame, ax: Axes) -> None:
        """Test that target_on_y=True correctly sets up axes."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            target_on_y=True,
            n_points=20,
            ax=ax
        )
        plotter()
        
        # When target_on_y=True, feature is on x-axis
        assert plotter.x.name == 'category'
        assert plotter.y.name == 'value'

    def test_target_on_y_false(self, sample_data: pd.DataFrame, ax: Axes) -> None:
        """Test that target_on_y=False correctly sets up axes."""
        plotter = GaussianKDEContourUnivariate(
            source=sample_data,
            target='value',
            feature='category',
            target_on_y=False,
            n_points=20,
            ax=ax
        )
        plotter()
        
        # When target_on_y=False, target is on x-axis
        assert plotter.x.name == 'value'
        assert plotter.y.name == 'category'

    def test_multiple_features(self, ax: Axes) -> None:
        """Test with multiple feature categories."""
        np.random.seed(42)
        data = pd.DataFrame({
            'category': ['A'] * 20 + ['B'] * 20 + ['C'] * 20,
            'value': np.concatenate([
                np.random.normal(10, 2, 20),
                np.random.normal(15, 2, 20),
                np.random.normal(12, 2, 20)
            ])
        })
        
        plotter = GaussianKDEContourUnivariate(
            source=data,
            target='value',
            feature='category',
            n_points=20,
            ax=ax
        )
        
        # Should process all three categories
        plotter()
        assert len(ax.collections) > 0

    def test_skip_na_handling(self, ax: Axes) -> None:
        """Test that skip_na parameter is properly handled."""
        np.random.seed(42)
        data = pd.DataFrame({
            'category': ['A'] * 20 + ['B'] * 20,
            'value': list(np.random.normal(10, 2, 15)) + [np.nan] * 5 + 
                     list(np.random.normal(15, 2, 20))
        })
        
        # Test with skip_na='any'
        plotter = GaussianKDEContourUnivariate(
            source=data,
            target='value',
            feature='category',
            skip_na='any',
            n_points=20,
            ax=ax
        )
        
        # Should successfully plot despite NaN values
        plotter()
        assert len(ax.collections) > 0


class TestDensityCurve:

    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        np.random.seed(0)
        return pd.DataFrame({'value': np.random.normal(5, 1, 100)})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_estimate_not_implemented(
            self, sample_data: pd.DataFrame) -> None:
        with pytest.raises(NotImplementedError):
            DensityCurve(source=sample_data, target='value')

    def test_constant_curve_default_height(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', target_on_y=False)
        sequence, estimation = curve._constant_curve(2.0, 7.0)
        assert sequence == [7.0]
        assert estimation == [curve.stretch + 2.0]

    def test_constant_curve_with_height(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', height=3.0,
            target_on_y=False)
        sequence, estimation = curve._constant_curve(1.0, 4.0)
        assert sequence == [4.0]
        assert estimation == [1.0 + 3.0]

    def test_transform_constant_data(self) -> None:
        df = pd.DataFrame({'value': [5.0] * 20})
        curve = GaussianKDE(
            source=df, target='value', target_on_y=False)
        data = curve.transform(0.0, df['value'])
        assert len(data) == 1
        assert data[curve.target].iloc[0] == 5.0

    def test_estimate_cumulative_numeric_integration(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', target_on_y=False)
        feature_data = 0.0
        _, cumulated = curve.estimate_cumulative(
            feature_data, sample_data['value'])
        assert cumulated[0] == approx(feature_data, abs=1e-6)
        assert cumulated[-1] == approx(
            feature_data + curve.stretch, abs=1e-6)
        assert np.all(np.diff(cumulated) >= -1e-9)

    def test_estimate_cumulative_with_height(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', height=4.0,
            target_on_y=False)
        feature_data = 1.0
        _, cumulated = curve.estimate_cumulative(
            feature_data, sample_data['value'])
        assert cumulated[0] == approx(feature_data, abs=1e-6)
        assert cumulated[-1] == approx(feature_data + 4.0, abs=1e-6)

    def test_transform_cumulative_dispatch(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', target_on_y=False,
            cumulative=True)
        data = curve.transform(0.0, sample_data['value'])
        assert data[curve.feature].min() == approx(0.0, abs=1e-6)
        assert data[curve.feature].max() == approx(curve.stretch, abs=1e-6)

    def test_highlight_quantiles_requires_fill(
            self, sample_data: pd.DataFrame) -> None:
        curve = GaussianKDE(
            source=sample_data, target='value', fill=True,
            agreements=(2, 4, 6))
        assert curve.highlight_quantiles == True
        curve_no_fill = GaussianKDE(
            source=sample_data, target='value', fill=False,
            agreements=(2, 4, 6))
        assert curve_no_fill.highlight_quantiles == False


class TestGaussianKDECumulative:

    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        np.random.seed(0)
        return pd.DataFrame({'value': np.random.normal(5, 1, 100)})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_cumulative_flag_default_false(
            self, sample_data: pd.DataFrame) -> None:
        kde = GaussianKDE(source=sample_data, target='value')
        assert kde.cumulative == False

    def test_cumulative_flag_set(self, sample_data: pd.DataFrame) -> None:
        kde = GaussianKDE(
            source=sample_data, target='value', cumulative=True)
        assert kde.cumulative == True

    def test_call_cumulative_produces_monotonic_curve(
            self, sample_data: pd.DataFrame, ax: Axes) -> None:
        kde = GaussianKDE(
            source=sample_data, target='value', target_on_y=False,
            cumulative=True, ax=ax)
        kde()
        values = kde.source[kde.feature].to_numpy()
        assert values.min() == approx(0.0, abs=1e-6)
        assert values.max() == approx(kde.stretch, abs=1e-6)
        assert len(ax.lines) > 0

    def test_call_non_cumulative_produces_bell_shape(
            self, sample_data: pd.DataFrame, ax: Axes) -> None:
        kde = GaussianKDE(
            source=sample_data, target='value', target_on_y=False,
            cumulative=False, ax=ax)
        kde()
        values = kde.source[kde.feature].to_numpy()
        assert values.min() >= 0.0
        assert len(ax.lines) > 0


class TestFittedDensity:

    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        np.random.seed(0)
        return pd.DataFrame({'value': np.random.normal(5, 1, 100)})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_init_defaults(self, sample_data: pd.DataFrame) -> None:
        fd = FittedDensity(source=sample_data, target='value')
        assert fd.cumulative == False
        assert fd.strategy == 'data'
        assert fd.margin == 0
        assert fd.fill == True

    def test_init_custom_parameters(self, sample_data: pd.DataFrame) -> None:
        fd = FittedDensity(
            source=sample_data, target='value', strategy='norm',
            cumulative=True, fill=False, height=0.25)
        assert fd.strategy == 'norm'
        assert fd.cumulative == True
        assert fd.fill == False
        assert fd.height == 0.25

    def test_estimate_returns_pdf(self, sample_data: pd.DataFrame) -> None:
        fd = FittedDensity(
            source=sample_data, target='value', strategy='norm',
            target_on_y=False)
        sequence, estimation = fd.estimate(0.0, sample_data['value'])
        assert len(sequence) == fd.n_points
        assert len(estimation) == fd.n_points
        assert np.all(estimation >= 0)

    def test_estimate_cumulative_returns_cdf(
            self, sample_data: pd.DataFrame) -> None:
        fd = FittedDensity(
            source=sample_data, target='value', strategy='norm',
            target_on_y=False)
        _, estimation = fd.estimate_cumulative(
            0.0, sample_data['value'])
        assert np.all(np.diff(estimation) >= -1e-9)
        assert estimation.min() >= -1e-6
        assert estimation.max() <= fd.stretch + 1e-6

    def test_call_pdf(self, sample_data: pd.DataFrame, ax: Axes) -> None:
        fd = FittedDensity(
            source=sample_data, target='value', target_on_y=False,
            strategy='norm', ax=ax)
        fd()
        assert len(ax.lines) > 0

    def test_call_cumulative(
            self, sample_data: pd.DataFrame, ax: Axes) -> None:
        fd = FittedDensity(
            source=sample_data, target='value', target_on_y=False,
            strategy='norm', cumulative=True, ax=ax)
        fd()
        assert len(ax.lines) > 0


class TestHist:

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        np.random.seed(0)
        return pd.DataFrame({'value': np.random.normal(5, 1, 100)})

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_default_orientation_is_horizontal(
            self, source: pd.DataFrame, ax: Axes) -> None:
        """Mirrors `GaussianKDE`: `target_on_y=True` (default) puts the
        target data on the y-axis and spreads the counts sideways."""
        hist = Hist(source=source, target='value', ax=ax)
        assert hist.kw_default['orientation'] == 'horizontal'

    def test_target_on_y_false_sets_vertical_orientation(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', target_on_y=False, ax=ax)
        assert hist.kw_default['orientation'] == 'vertical'

    def test_call_draws_bar_histogram_with_all_counts(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', bins=10, target_on_y=False,
            ax=ax)

        hist()

        assert len(ax.patches) == 10
        assert len(ax.containers) == 1
        assert isinstance(ax.containers[0], BarContainer)
        counts = sum(p.get_height() for p in ax.patches) # type: ignore[attr-defined]
        assert counts == approx(len(source))

    def test_call_respects_bins_parameter(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', bins=5, target_on_y=False,
            ax=ax)

        hist()

        assert len(ax.patches) == 5

    def test_call_kwds_override_init_bins(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', bins=10, target_on_y=False,
            ax=ax)

        hist(bins=5)

        assert len(ax.patches) == 5

    def test_call_density_normalizes_area_to_one(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', bins=10, target_on_y=False,
            density=True, ax=ax)

        hist()

        heights = np.array([p.get_height() for p in ax.patches]) # type: ignore[attr-defined]
        widths = np.array([p.get_width() for p in ax.patches]) # type: ignore[attr-defined]
        assert (heights * widths).sum() == approx(1.0)

    def test_call_bin_range_restricts_edges(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', target_on_y=False, bins=5,
            bin_range=(0, 10), ax=ax)

        hist()

        lefts = sorted({round(p.get_x(), 5) for p in ax.patches}) # type: ignore[attr-defined]
        assert lefts[0] == approx(0.0)
        assert lefts[-1] + ax.patches[-1].get_width() == approx(10.0) # type: ignore[attr-defined]

    def test_call_with_weights_scales_counts(
            self, source: pd.DataFrame, ax: Axes) -> None:
        weights = np.full(len(source), 2.0)
        hist = Hist(
            source=source, target='value', bins=10, target_on_y=False,
            weights=weights, ax=ax)

        hist()

        counts = sum(p.get_height() for p in ax.patches) # type: ignore[attr-defined]
        assert counts == approx(2 * len(source))

    def test_call_facecolor_and_edgecolor_from_color(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', target_on_y=False,
            color='firebrick', ax=ax)

        hist()

        patch = ax.patches[-1]
        assert to_hex(patch.get_edgecolor()) == to_hex('firebrick') # type: ignore[attr-defined]
        assert patch.get_facecolor()[-1] == approx(COLOR.FILL_ALPHA) # type: ignore[attr-defined]

    def test_call_step_histtype_is_unfilled_polygon(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', target_on_y=False,
            histtype='step', ax=ax)

        hist()

        assert len(ax.patches) == 1
        assert isinstance(ax.patches[-1], Polygon)
        assert ax.patches[-1].get_fill() == False

    def test_call_orientation_places_data_on_expected_axis(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='value', target_on_y=True, bins=10,
            ax=ax)

        hist()

        counts = sum(p.get_width() for p in ax.patches) # type: ignore[attr-defined]
        assert counts == approx(len(source))


class TestHistGrouped:
    """Covers `ignore_feature=False`: one histogram per feature group,
    drawn as filled steps spreading from that group's position on the
    feature axis, mirroring `GaussianKDE`."""

    @pytest.fixture
    def source(self) -> pd.DataFrame:
        np.random.seed(0)
        return pd.DataFrame(dict(
            x=['first'] * 50 + ['second'] * 50 + ['third'] * 50,
            y=(
                list(np.random.normal(3, 1, 50))
                + list(np.random.normal(4, 1, 50))
                + list(np.random.normal(2, 1, 50)))))

    @pytest.fixture
    def ax(self) -> Axes:
        return plt.subplots(1, 1)[1]

    def test_ignore_feature_true_keeps_single_pooled_histogram(
            self, source: pd.DataFrame, ax: Axes) -> None:
        """Default behavior (`ignore_feature=True`) is unaffected by a
        real feature column: still one pooled `Axes.hist` call."""
        hist = Hist(
            source=source, target='y', feature='x', target_on_y=False,
            ax=ax)

        hist()

        assert len(ax.containers) == 1
        counts = sum(p.get_height() for p in ax.patches) # type: ignore[attr-defined]
        assert counts == approx(len(source))

    def test_ignore_feature_false_draws_one_histogram_per_group(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            target_on_y=False, ax=ax)

        hist()

        assert len(ax.patches) == 3
        assert hist._original_f_values == ('first', 'second', 'third')

    def test_grouped_bars_anchored_at_feature_baselines(
            self, source: pd.DataFrame, ax: Axes) -> None:
        """With `target_on_y=False`, bars grow upward (y-axis) from
        each group's baseline position (0, 1, 2)."""
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            target_on_y=False, ax=ax)

        hist()

        baselines = sorted(p.get_path().get_extents().y0 for p in ax.patches)
        assert np.allclose(baselines, [0.0, 1.0, 2.0])

    def test_grouped_bars_default_to_feature_space_height(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            target_on_y=False, ax=ax)

        hist()

        for i, p in enumerate(ax.patches):
            extent = p.get_path().get_extents()
            assert extent.y1 - i == approx(CATEGORY.FEATURE_SPACE)

    def test_height_overrides_default_feature_space(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            height=2.0, target_on_y=False, ax=ax)

        hist()

        for i, p in enumerate(ax.patches):
            extent = p.get_path().get_extents()
            assert extent.y1 - i == approx(2.0)

    def test_target_on_y_true_spreads_sideways(
            self, source: pd.DataFrame, ax: Axes) -> None:
        """With `target_on_y=True` (default), bars grow sideways
        (x-axis) from each group's baseline, matching `GaussianKDE`."""
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            ax=ax)

        hist()

        baselines = sorted(p.get_path().get_extents().x0 for p in ax.patches)
        assert np.allclose(baselines, [0.0, 1.0, 2.0])

    def test_label_feature_ticks_uses_original_values(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            target_on_y=False, ax=ax)
        hist()

        hist.label_feature_ticks()

        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['first', 'second', 'third']

    def test_grouped_bin_edges_span_each_groups_own_data_range(
            self, source: pd.DataFrame, ax: Axes) -> None:
        hist = Hist(
            source=source, target='y', feature='x', ignore_feature=False,
            bins=10, target_on_y=False, ax=ax)

        hist()

        for name, p in zip(('first', 'second', 'third'), ax.patches):
            extent = p.get_path().get_extents()
            group = source.loc[source['x'] == name, 'y']
            assert extent.x0 <= group.min()
            assert extent.x1 >= group.max()
