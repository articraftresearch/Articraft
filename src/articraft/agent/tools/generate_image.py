from __future__ import annotations

import io
from typing import Any

from PIL import Image

from articraft.agent.images import prepare_image
from articraft.agent.tools._core import Tool, ToolContext, display_path, schema, workspace_path


async def run(context: ToolContext, args: dict[str, Any]) -> str:
    generator = context.image_generator
    if generator is None:
        raise ValueError("generate_image requires --image-gen")
    path = workspace_path(context.workspace, args["path"])
    if path.suffix.lower() != ".png":
        raise ValueError("path must end in .png")
    if path.exists():
        raise ValueError("Output already exists. Use a new path for the revision.")
    refs = [
        prepare_image(workspace_path(context.workspace, name))
        for name in args.get("references", [])
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    data, cost = await generator.generate(
        prompt=args["prompt"],
        size=args["size"],
        quality=args["quality"],
        background=args["background"],
        references=refs,
    )
    context.image_cost += cost
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        image.verify()
        width, height = image.size
    with path.open("xb") as output:
        output.write(data)
    return (
        f"Saved {display_path(context.workspace, path)} "
        f"({width}x{height} PNG, {generator.model}, estimated ${cost:.5f})."
    )


TOOL = Tool(
    "generate_image",
    schema(
        "generate_image",
        "Generate one paid PNG in the workspace or edit supplied images. Returns a path. "
        "Use view_image to inspect it. Read docs/sdk/common/39_textures.md for placement.",
        {
            "prompt": {"type": "string", "description": "Complete image request sent verbatim."},
            "path": {
                "type": "string",
                "description": "New workspace PNG path, e.g. images/crest.png.",
            },
            "size": {
                "type": "string",
                "description": "WIDTHxHEIGHT in pixels, e.g. 1024x1024 or 1536x1024.",
            },
            "background": {"type": "string", "enum": ["opaque", "transparent", "auto"]},
            "quality": {
                "type": "string",
                "enum": ["low", "medium", "high", "xhigh", "max", "auto"],
            },
            "references": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Workspace images to send to OpenAI in order for editing or guidance. "
                    "Omit for a new image."
                ),
            },
        },
        ["prompt", "path", "size", "background", "quality"],
    ),
    run,
)
