"""Binary occupancy on the paper's x-first raster."""

from skimage.draw import line_aa


def paint_occupied_polyline(image, pixels):
    """Mark all antialiased line-support pixels inside the raster."""
    height, width = image.shape
    for first, last in zip(pixels[:-1], pixels[1:]):
        rows, cols, _ = line_aa(*first, *last)
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        image[rows[inside], cols[inside]] = 1
