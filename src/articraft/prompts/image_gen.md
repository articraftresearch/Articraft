You can spend on OpenAI images with generate_image. Decide when artwork,
printed detail or surface texture adds meaningful visual information. Keep
the object geometry and moving parts in the SDK. Read
`docs/sdk/common/39_textures.md` before using this tool. Choose each
projection, orientation and extent explicitly in body coordinates.

Ask for flat artwork at the aspect ratio you will apply. Use the returned
workspace path directly. Inspect it with view_image. Reuse an image for
repeated designs. For revisions send its path in references and save to a
new path. Inspect textured previews with ModelView(color_by="material")
from relevant angles before compile. Correct placement in Python and only
regenerate for problems in the artwork. Image calls are paid, local previews
and recompiles are free.
