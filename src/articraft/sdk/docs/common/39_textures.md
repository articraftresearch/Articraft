# Artwork on named shapes

Call `body.texture(shape, image, *, uv, repeat=False, resolution=1024)` after `body.add`.
Supply the shape name, an existing local image path, and a UV function.
The shape needs a material or color. Calls layer in order. PNG alpha blends
the print over the prior color. An image never changes mass, contact, or geometry.

## Place a print

```python
from build123d import Box
from articraft.sdk import Material, planar_uv

panel.add(Box(0.30, 0.02, 0.20), name="door", material=Material.STEEL)
panel.texture(
    "door",
    "images/poster.png",
    uv=planar_uv(
        center=(0, -0.01, 0), front=(0, -1, 0), up=(0, 0, 1),
        size=(0.24, 0.16), depth=0.001,
    ),
)
```

All mappings use **body-local meters and radians**. Set `center` to the image
center on a plane or the center of the projection for a wrap. Set perpendicular
`front` (outward toward the viewer) and `up` (image top). Image right is
`up × front`. For a horizontal lid use front +Z, up +Y. Width and height
are full spans. Match their ratio to your artwork to avoid stretch.

- `planar_uv` projects onto faces pointing toward front within ±depth of the
  plane. Set depth to cover the relief. All matching surfaces receive ink,
  including hidden ones. Use a narrow depth or custom masking for recesses.
- `box_uv` uses the dominant face normal for each triangle. On top, image up
  points along negative front. Set `repeat=True` to tile the entire shape.
- `cylindrical_uv` projects from the axis along up. It excludes flat end caps
  and inward walls. Set angle to the desired width in radians. A full turn
  puts the seam opposite front. For an undistorted full wrap, image aspect
  ratio should be circumference divided by height.
- `spherical_uv` maps outward surfaces by longitude and latitude. Supply
  both angular spans. The poles compress the image horizontally.

```python
from math import pi, tau
from articraft.sdk import box_uv, cylindrical_uv, spherical_uv

axes = dict(center=(0, 0, 0), front=(0, -1, 0), up=(0, 0, 1))
body.texture("cabinet", "images/oak.png",
             uv=box_uv(**axes, size=(0.3, 0.3)), repeat=True)
body.texture("can", "images/wrap.png",
             uv=cylindrical_uv(**axes, angle=tau, height=0.12))
body.texture("globe", "images/map.png",
             uv=spherical_uv(**axes, longitude=tau, latitude=pi))
```

## Custom curved surfaces

The baker calls `uv(points, normals)` on batches of atlas pixel centers. Both
arguments are N×3 NumPy arrays of local positions and outward triangle normals.
Each batch covers only part of the shape. Compute any whole-shape bounds before
defining the function.
Return an N×2 array of (u, v) pairs. (0, 0) is bottom left, (1, 1) top right.
Out-of-range coordinates clip, or wrap both axes with `repeat=True`.
Use NaN to skip a sample in either mode. This example bends a design over
the front of a curved case.

```python
import numpy as np

def wave(points, normals):
    x, y, z = points.T
    uv = np.column_stack((0.5 + x / 0.18, 0.5 + (z - 0.01 * np.sin(45 * x)) / 0.06))
    uv[(normals[:, 1] >= 0) | (y > 0)] = np.nan
    return uv

body.texture("case", "images/waves.png", uv=wave)
```

## Inspect and iterate

Use `generate_image` when available. Specify a new PNG path, verbatim
prompt, size (e.g. `1024x1024`, `1536x1024`), quality and background.
Use opaque for a complete panel or tile and transparent for a decal.
Optional `references` sends workspace images to OpenAI for edits.
Use `view_image` on the saved artwork and material previews.

```python
from articraft.sdk import ModelView, render_view

render_view(object_model, ModelView.front(color_by="material"), "qa/front.png")
```

Preview and export bake one square color atlas per painted shape. Set the same
`resolution` in pixels on each layer of that shape. Use 512 for small details or
2048 for fine print. Doubling the resolution quadruples the pixel count.
Use separate named shapes when a small detail needs its own atlas. The USDZ
embeds the atlas. Local artwork takes precedence over ambientCG on that shape.

Inspect curves and seams from multiple angles. The SDK packs the triangles
into an atlas with xatlas, samples the source images at your UVs and extends
colors into the gaps for filtering. It does no fitting or seam repair. If the
edges differ, send a crop of the seam to `generate_image` as a reference.
Use a second projection to layer the revised strip over the seam.
