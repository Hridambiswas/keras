from unittest import mock

import numpy as np
import pytest
from absl.testing import parameterized

from keras.src import testing
from keras.src.visualization import plot_image_gallery as gallery_module


@pytest.mark.skipif(gallery_module.plt is None, reason="Requires `matplotlib`.")
class PlotImageGalleryTest(testing.TestCase):
    def _plot(self, batch_size, **kwargs):
        """Returns the figure and the pixel value of each image drawn on it."""
        plt = gallery_module.plt
        # Image `i` is filled with the value `i`, to tell the images apart.
        images = np.ones((batch_size, 4, 4, 3), dtype="uint8")
        images *= np.arange(batch_size, dtype="uint8")[:, None, None, None]
        with mock.patch.object(plt, "show"), mock.patch.object(plt, "close"):
            gallery_module.plot_image_gallery(
                images, data_format="channels_last", **kwargs
            )
        figure = plt.gcf()
        self.addCleanup(plt.close, figure)
        drawn = [
            int(image.get_array()[0, 0, 0])
            for axis in figure.axes
            for image in axis.get_images()
        ]
        return figure, drawn

    @parameterized.parameters(1, 2, 3, 5, 7, 8, 9, 10)
    def test_default_grid_shows_all_images(self, batch_size):
        _, drawn = self._plot(batch_size)
        self.assertEqual(drawn, list(range(batch_size)))

    @parameterized.named_parameters(
        ("rows_only", {"rows": 2}, (2, 3)),
        ("cols_only", {"cols": 2}, (3, 2)),
        ("one_row", {"rows": 1}, (1, 5)),
        ("one_col", {"cols": 1}, (5, 1)),
    )
    def test_infers_missing_dimension(self, kwargs, expected_grid):
        figure, drawn = self._plot(5, **kwargs)
        grid = figure.axes[0].get_gridspec().get_geometry()
        self.assertEqual(grid, expected_grid)
        self.assertEqual(drawn, list(range(5)))

    def test_explicit_grid_limits_images(self):
        _, drawn = self._plot(5, rows=2, cols=2)
        self.assertEqual(drawn, [0, 1, 2, 3])
