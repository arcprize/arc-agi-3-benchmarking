# ARC-AGI-3 Benchmarking

## Quickstart

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if not already installed.

1. Clone the arc-agi-3-benchmarking repo, enter the directory

```bash
git clone https://github.com/arcprize/arc-agi-3-benchmarking.git
cd arc-agi-3-benchmarking
```

2. Install dependencies

```bash
uv venv
uv sync
```

3. Copy .env.example to .env

```bash
cp .env.example .env
```

4. Get an API key from the [Arc Prize Website](https://arcprize.org/) and set it as an environment variable in your .env file.

```bash
ARC_API_KEY=your_api_key_here
```

5. Run the benchmarking agent against ls20.

```bash
uv run main.py --game=ls20
```


## Running the Official Benchmarking Agent

1. Get a model provider API key, or configure [Anthropic WIF](#anthropic-authentication).

Provider key links:

- [OpenAI](https://platform.openai.com/)
- [Anthropic](https://console.anthropic.com/)
- [Google Gemini](https://console.cloud.google.com/)
- [xAI](https://console.x.ai/home)
- [DeepSeek](https://console.deepseek.com/)
- [Groq](https://groq.com/)
- [OpenRouter](https://openrouter.ai/)
- [Fireworks](https://app.fireworks.ai/)

2. Set your provider keys as environment variables in your .env file.

```bash
ANTHROPIC_API_KEY=your_anthropic_key_here
OPENAI_API_KEY=your_openai_key_here
GOOGLE_API_KEY=your_google_key_here
XAI_API_KEY=your_xai_key_here
GROK_API_KEY=your_grok_key_here
DEEPSEEK_API_KEY=your_deepseek_key_here
GROQ_API_KEY=your_groq_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
FIREWORKS_API_KEY=your_fireworks_key_here
```

3. View available games (there should be 25).

```bash
uv run main.py --list-games
```

4. View available model config.

```bash
uv run main.py --list-configs
```

5. Run the official benchmarking agent against a game:

```bash
uv run main.py --game=ls20 --config=openai-gpt-5-4-2026-03-05
```

Native Anthropic configs are also available:

```bash
uv run main.py --game=ls20 --config=anthropic-opus-4-7-medium
uv run main.py --game=ls20 --config=anthropic-opus-4-7-low-thinking
```

Anthropic responses preserve the reported thinking-token count as a breakdown of
output tokens in both streaming and non-streaming runs, without adding it again
to token totals or costs.

6. Or on all games:

```bash
uv run main.py --config=openai-gpt-5-4-2026-03-05
```

7. View your scorecard

When you run a benchmark, a scorecard is saved on the ARC server. If you are logged in, you can browse your saved scorecards at [arcprize.org/scorecards](https://arcprize.org/scorecards).

## Standard and Provider Adapter harnesses

ARC-AGI-3 games span many model calls, so the harness must determine what
carries forward between actions. The Standard harness uses a provider-neutral
text history and asks the model to preserve useful discoveries in visible
notes. These configurations use `manual_rolling`.

The Provider Adapter harness uses the provider's native conversation and
reasoning state. It uses native compaction when the provider supplies it and a
domain-neutral harness summary otherwise. These configurations use
`continuous_conversation`; `openai-gpt-5-6-sol-max-provider-adapter` and
`google-gemini-3-8-flash-low-provider-adapter` are examples.
The `xai-grok-4-7-low-provider-adapter` profile adds xAI-native encrypted
reasoning replay and separate Responses compaction using `XAI_API_KEY`.
See the [xAI Provider Adapter](docs/xai-provider-adapter.md) for its request
contract, compaction boundaries, and opt-in live tests.

Inception Mercury models can opt into `inception.chat_completions.v1` for native
encrypted `reasoning_details` replay and harness summary compaction. See the
[Inception Provider Adapter](docs/inception-provider-adapter.md) for configuration,
supported response formats, and local validation.

The Anthropic Provider Adapter profile is `anthropic-opus-5-low-provider-adapter`.
It uses Opus 5 at low reasoning effort, preserves native thinking blocks between
actions, and uses Anthropic's native on-demand compaction at a 175k completed-
context threshold. It summarizes completed history before presenting the next
frame, so the newest observation reaches the action request unchanged. It records
provider-reported thinking-token usage when available without double-counting
output tokens. The profile also enables Anthropic automatic prompt caching with
the default 5-minute TTL so repeated native history can be reused. Set
`ANTHROPIC_API_KEY` or configure [Anthropic WIF](#anthropic-authentication) to use it:

```bash
uv run main.py --game=ls20 --config=anthropic-opus-5-low-provider-adapter
```

See [runtime state adapters](docs/runtime-state.md) for replay, compaction,
recording, and data-handling details.

DeepSeek thinking mode can opt into `deepseek.chat_completions.v1`. The adapter
uses DeepSeek's documented tools protocol, replays exact `reasoning_content`, and
uses harness summary compaction. See the
[DeepSeek Provider Adapter guide](docs/deepseek-provider-adapter.md).

OpenAI-compatible open-weight endpoints can opt into
`open_source.chat_completions.v1`. The generic adapter replays native reasoning
fields without tools and reuses harness summary compaction. Checked-in low
profiles for GLM-5.3-Flash and Qwen3.8-27B are documented in the
[open-source Provider Adapter guide](docs/open-source-provider-adapter.md).

Both harnesses use the same games, actions, limits, and scoring. The Standard
harness supports controlled comparisons across providers, while the Provider
Adapter harness measures performance using provider-native context management.
Their results should be reported separately and clearly labeled.

## Gemini connections

Gemini `generate_content` configs can enable streaming with `request.stream: true`.
The runner handles continuation tokens and counts the latest cumulative usage
within each stream request, then adds reported usage across requests, including
interrupted ones.
Reasoning tokens are included in output tokens and reported separately.
Streams that finish without usage metadata are rejected. Existing configs
without the flag keep using non-streaming `generateContent`.

Both the Standard and the Provider Adapter harnesses enable TCP keepalive for
direct Gemini connections via `google-genai`, including streaming and
non-streaming requests. Where supported, probes start after 60 seconds of
inactivity, with a 15-second interval and a limit of four unanswered probes.
Unsupported options fall back to accepted settings or operating system
defaults. Unsupported or denied live socket options are logged and skipped
before any HTTP request bytes are sent. Request timeouts, generation retry
policies, continuation handling, and token accounting remain unchanged.
Connections routed through a proxy configured by the environment or operating
system retain the SDK's default proxy transport. Direct connections exempted by
`NO_PROXY` still receive keepalive settings. No model config changes are
required. TLS verification uses the same CA context as the SDK, including
`SSL_CERT_FILE` and `SSL_CERT_DIR`. Configured options, per-family applied
settings, and setup failures are recorded in the runner's existing `logs.log`
file. Diagnostic deduplication resets when the CLI opens a new run log. Before
opening a scorecard, preflight checks CA file loading, CA directory
permissions, proxy URLs, port ranges, and bypass syntax. Certificates loaded
from CA directories need OpenSSL-compatible hash entries; remote certificate
trust and connectivity are verified when connecting. Bypass matching retains
HTTPX's existing scheme/host/port semantics for shared `NO_PROXY` settings.
HTTPX ignores paths and related URL components in these rules. CLI startup
validation errors exit with status 2.

## Anthropic authentication

Both the Standard and the Provider Adapter harnesses support legacy API keys and AWS
Workload Identity Federation (WIF). They use the same model configs; no WIF
environment-variable names or authentication options need to be added to the
model YAML.

For legacy authentication, set the key named by `client.api_key_env` in the model
config (normally `ANTHROPIC_API_KEY`). Custom key variables such as
`ANTHROPIC_API_KEY_NO_ZDR` remain supported. If `api_key_env` is omitted for an
Anthropic config, the runner defaults to `ANTHROPIC_API_KEY`.

For AWS WIF, inject these standard environment variables into the container, or
set them in `.env` for a local run with AWS credentials:

```bash
ANTHROPIC_FEDERATION_RULE_ID=fdrl_...
ANTHROPIC_ORGANIZATION_ID=00000000-0000-0000-0000-000000000000
ANTHROPIC_SERVICE_ACCOUNT_ID=svac_...
ANTHROPIC_WORKSPACE_ID=wrkspc_...
```

All four values are required. The runner requires `ANTHROPIC_WORKSPACE_ID`
to target the intended workspace explicitly, even when the federation rule
selects a single workspace.

Setting any of the four required WIF variables selects WIF for native
Anthropic configs, even if a legacy API key is also present. Missing, empty, or
whitespace-only required values fail startup validation. To use an API key,
unset all four WIF variables and remove them from `.env` if present. Other
providers continue using their existing API-key configuration.

The runner follows [Anthropic's AWS WIF example](https://platform.claude.com/docs/en/manage-claude/wif-providers/aws):
it uses the workload's normal AWS credentials to call regional STS in
`us-east-1`, requesting a 900-second identity token with audience
`https://api.anthropic.com` and signing algorithm `RS256`. The AWS account must
have outbound federation enabled, and the job role must have
`sts:GetWebIdentityToken` permission. The corresponding issuer, federation rule,
and service-account workspace membership must already be configured in Claude
Console.

Startup validation checks configuration without making network requests. The
first model request obtains an AWS identity token and exchanges it for an
Anthropic access token. The Anthropic SDK caches and refreshes that access
token, calling STS for a fresh identity token on each exchange. Authentication
failures do not switch the run back to an API key.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
