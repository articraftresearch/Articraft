# Model providers

Articraft supports OpenAI, Anthropic, Gemini, OpenRouter, and Atlas Cloud. OpenAI is the default.

## Configure a provider

Set the API key for the provider that you want to use:

| Provider | API key | Default model | Reference images |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `gpt-6.3-astra` | Yes |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-fable-5-2` | Yes |
| Gemini | `GEMINI_API_KEY` | `gemini-4-carbon` | Yes |
| OpenRouter | `OPENROUTER_API_KEY` | `nvidia/nemotron-3-ultra-550b-a55b:free` | No |
| Atlas Cloud | `ATLASCLOUD_API_KEY` | `openai/gpt-4.1-mini` | No |

You can put the key in `.env` or set it for one command. Do not commit API keys.

Select a provider with `--provider`:

```shell
ANTHROPIC_API_KEY=your_key_here uv run articraft \
  --provider anthropic "a folding chair"
```

## Select a model

Each default is the most capable model of its provider. Use `--model` or the provider's
environment variable to select another model:

| Provider | Models | Environment variable |
| --- | --- | --- |
| OpenAI | `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` | `ARTICRAFT_MODEL` |
| Anthropic | `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` | `ARTICRAFT_ANTHROPIC_MODEL` |
| Gemini | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash` | `ARTICRAFT_GEMINI_MODEL` |

```shell
uv run articraft --model gpt-6.2-sol "a folding chair"
uv run articraft --provider anthropic --model claude-opus-5-5 "a folding chair"
GEMINI_API_KEY=your_key_here uv run articraft \
  --provider gemini --model gemini-4-hydrogen "a folding chair"
```

For these models, Articraft keeps a 272,000-token working context budget. It estimates cost
from each provider's standard token prices, including cached input and cache writes. See the
price pages of [OpenAI](https://developers.openai.com/api/docs/pricing),
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), and
[Gemini](https://aistudio.google.com/docs/pricing).

Two models have prices that depend on the request or the date:

- `claude-haiku-5-5` costs more for a request whose prompt is longer than 100,000 tokens.
- `gemini-3.8-flash` has introductory prices through December 31, 2026.

The estimate follows both rules.

Articraft passes an unknown model name to the selected provider. The provider returns an
error if it does not accept the name.

The live interface cannot estimate cost or context use for an unknown model. The run can
still continue if the provider accepts the model.

## Generate artwork

Use `--image-gen` or `image_gen=True` in `generate()` or `generate_async()`.
This enables paid [OpenAI image calls](https://developers.openai.com/api/docs/guides/image-generation)
during the agent loop. You need `OPENAI_API_KEY` even if you choose Anthropic or
Gemini to write the code. OpenRouter and Atlas Cloud cannot inspect images in Articraft.

```shell
uv run articraft --image-gen --image-model gpt-image-2.5-sunburst "a decorated music box"
```

The image model defaults to `gpt-image-2.5-flare`. Use `--image-model`,
`image_model=` or `ARTICRAFT_IMAGE_MODEL` to choose Flare or Sunburst from
GPT Image 2.5 or 2.6. Setting the model alone leaves generation disabled.

Each tool call sends a prompt and any workspace images the agent selects as
references to OpenAI. It writes one PNG. The run cost includes estimated
image charges at standard rates. There is no separate limit on image calls.

`--textures` downloads ambientCG maps after generation. It works independently
of `--image-gen`. Local artwork takes precedence over ambientCG on the same
shape. Preview and export read local images without calling an image model.

## Set the reasoning effort

One setting controls how much the model reasons. Set it with `--effort` or
`ARTICRAFT_REASONING_EFFORT`. The default is `high`. Articraft sends the value to the provider
unchanged:

| Provider | Request field | Accepted values |
| --- | --- | --- |
| OpenAI | `reasoning.effort` | `low`, `medium`, `high`, `xhigh`, `max`. `gpt-6.1-terra` and `gpt-6-luna` also accept `none`. |
| Anthropic | `output_config.effort` | `low`, `medium`, `high`, `xhigh`, `max` |
| Gemini | `generation_config.thinking_level` | `low`, `medium`, `high`. `gemini-4-neon` and `gemini-4-hydrogen` also accept `xhigh`. |

`low`, `medium`, and `high` work with every listed model. The provider returns an error for a
value that the model does not accept. OpenRouter does not use this setting.

## Anthropic thinking and refusals

Claude models think adaptively. Articraft sends their thinking blocks back unchanged between
tool calls. A thinking block is valid only with the conversation that produced it. Thus, turns
that stay in context after a compaction go back without their thinking blocks.

Anthropic's safety classifiers can decline a request. Articraft asks the API to retry a
declined request on the fallback model that Anthropic recommends. The cost estimate for such a
turn still uses the prices of the selected model. If no fallback applies, the run stops and
reports the refusal category.

## Use OpenRouter

OpenRouter accepts text prompts only. Do not pass `--image` with this provider.

Set `OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` if you want OpenRouter attribution.
These values are optional.

OpenRouter reports token use and request cost when its API returns them. Articraft does not
keep a context window catalog for OpenRouter models.

Set `ARTICRAFT_OPENROUTER_CONTEXT_WINDOW_TOKENS` to the selected model's context window to
enable conversation compaction — the number is on the model's OpenRouter page, or in
`GET /api/v1/models` as `context_length`. Articraft replaces older turns with a compact
summary when the conversation approaches that budget, and the live interface shows context
use against it. When the value is unset, Articraft does not know the window and never
compacts. Values between 1 and 36383 are rejected.

The model's maximum output size is separate from its context window. If it is below
8192, set `ARTICRAFT_OPENROUTER_SUMMARY_MAX_OUTPUT_TOKENS` to that limit or lower.
This setting defaults to 8192 and must be positive. It caps summary requests only.
A smaller limit requested by the agent is still respected. It does not change ordinary
generation requests.

## Use Atlas Cloud

The `atlascloud` adapter uses the [Chat Completions API](https://www.atlascloud.ai/docs/llm-protocols?utm_source=github&utm_medium=link&utm_campaign=Articraft)
at `https://api.atlascloud.ai/v1/chat/completions`. It supports text and function calls;
reference images are not supported by this adapter. Choose a tool-capable model and
use its exact Atlas Cloud model ID, including the vendor prefix:

```shell
ATLASCLOUD_API_KEY=your_key_here uv run articraft \
  --provider atlascloud --model openai/gpt-4.1-mini "a folding chair"
```

`ARTICRAFT_ATLASCLOUD_MODEL` sets the model without `--model`.
`ARTICRAFT_ATLASCLOUD_MAX_OUTPUT_TOKENS` defaults to 8192 and caps both ordinary
and summary requests; set it within the selected model's output limit.
`ARTICRAFT_ATLASCLOUD_REQUEST_TIMEOUT_SECONDS` defaults to 900.
Requests are sent once, without automatic retries, since a failed connection may
still correspond to a billable generation.

Token use is recorded. Cost remains zero in the run record because this adapter
does not estimate Atlas Cloud pricing; zero does not mean the request was free.
For conversation compaction, set `ARTICRAFT_ATLASCLOUD_CONTEXT_WINDOW_TOKENS` to
the selected model's context window. The default 0 leaves compaction disabled;
nonzero values must be at least 36384. Obtain the limits from the current Atlas
Cloud model catalog instead of reusing another provider's model limits.

## Use the Python API

Pass the same provider and model names to `generate()` or `generate_async()`:

```python
result = articraft.generate(
    "a folding chair",
    provider="anthropic",
    model="claude-sonnet-5-5",
)
```

The function checks the required API key before it starts the run.
