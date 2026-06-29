# fusion-gateway

**Multi-sample fan-out + judged synthesis for a self-hosted [LiteLLM](https://github.com/BerriAI/litellm) gateway.**

A LiteLLM `CustomLLM` provider that turns one request into a *panel* of parallel
completions and a single temperature-0 *judge* pass that synthesizes them into
one grounded answer — the self-hosted, evidence-backed cousin of OpenRouter's
Fusion. No vendor lock-in, no 4–5× markup to a third party: every panel and
judge call routes back through your own gateway, so cost-tracking, fallbacks,
and response callbacks all still apply.

```
client ──▶ LiteLLM gateway ──▶ fusion provider ──┐
                  ▲                               │  panel: N parallel samples
                  └───────────────────────────────┤  (back through the gateway)
                  ▲                               │
                  └────────────── judge (T=0) ◀───┘  one synthesis pass
                                     │
client ◀── final answer ◀───────────┘
```

## Why this exists (the due-diligence)

OpenRouter shipped Fusion — a panel of models that deliberate, then a judge
synthesizes one answer. The headline benchmark gains are real, but the
2025–2026 literature says the *interesting* part isn't model diversity:

- **Self-MoA beats mixed MoA.** Aggregating multiple samples from one strong
  model outperformed mixing different models by ~6.6% on AlpacaEval and ~3.8%
  across MMLU/MATH/CRUX — mixing in *weaker* models dilutes quality.
  ([arXiv:2502.00674](https://arxiv.org/abs/2502.00674))
- **The synthesis step is where the gain lives**, not the diversity. OpenRouter
  saw the same thing: fusing a model with *itself* still lifted its score.
- **It's not free, and not always better.** On modern frontier models,
  self-consistency gains plateau early and sometimes *decline* while token cost
  scales linearly — so it should be reserved for genuinely hard problems, not
  applied by default. ([arXiv:2511.00751](https://arxiv.org/abs/2511.00751))

So the version worth building is **judged self-consistency on one strong model,
invoked deliberately** — which is exactly the default config here (`self-moa`).
A `diverse` config is included, but you should only ship it if the included
bench proves it beats `self-moa` on *your* prompts.

## Install

The provider just needs to be importable by your LiteLLM proxy and have
`openai` available (it usually already is). Bind-mount the package into your
proxy and register it:

```yaml
# config.yaml
litellm_settings:
  custom_provider_map:
    - {provider: "fusion", custom_handler: fusion_gateway.fusion_provider.handler}

model_list:
  - model_name: my/fusion
    litellm_params:
      model: fusion/self-moa       # stem selects a recipe from CONFIGS
      api_base: http://localhost:4000/v1
    model_info:
      mode: chat
```

```bash
# env (the provider calls back through the gateway as a server-side caller)
FUSION_GATEWAY_BASE=http://localhost:4000/v1
FUSION_GATEWAY_KEY=$LITELLM_MASTER_KEY
```

Then call it like any other model:

```bash
curl $GATEWAY/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{
  "model": "my/fusion",
  "messages": [{"role":"user","content":"..."}]
}'
```

See [`config.example.yaml`](./config.example.yaml) for the full snippet.

## Configs

Recipes live in `CONFIGS` in [`fusion_gateway/fusion_provider.py`](./fusion_gateway/fusion_provider.py).
Each entry is a panel (list of `(model, n_samples, temperature)`) plus a judge:

| stem | panel | judge | when |
|---|---|---|---|
| `self-moa` *(default)* | 3× one strong model @ T=0.7 | same model @ T=0 | the evidence-backed default |
| `diverse` | 2× strong + 1× second model | second model @ T=0 | only if your bench justifies it |

Point panel/judge at **real model groups** — never at a fusion alias (the
provider asserts this to prevent infinite recursion).

### Design choices worth keeping

- **Judge always at temperature 0** — deterministic synthesis.
- **Recursion guard** — panel/judge can't reference the fusion alias.
- **Single candidate ⇒ no judge** — if the panel collapses to one answer, it's
  returned directly (no pointless synthesis pass).
- **Sub-calls route through the gateway** — so fallbacks/cost-tracking apply per
  call. On a gateway where the panel model has >1 replica, the N samples spread
  across replicas, so wall-clock ≈ one panel call + one judge call.

## Bench: is fusion actually worth it *here*?

Don't take the literature on faith — measure on your models:

```bash
export FUSION_GATEWAY_BASE=http://localhost:4000/v1
export FUSION_GATEWAY_KEY=$LITELLM_MASTER_KEY
python bench/run_bench.py --prompts bench/prompts.jsonl \
  --solo my/strong-model --fusion my/fusion --diverse my/fusion-diverse \
  --judge my/judge --out bench/results.json
```

It runs 30 hard prompts through solo / self-MoA / diverse, has a judge blind-rank
the (anonymized, position-debiased) answers, and prints head-to-head win-rates.
**Decision rule:** ship `self-moa` if it beats solo; ship `diverse` *only* if it
beats `self-moa` by more than its extra cost is worth.

## Cost & latency, honestly

- A `self-moa` call costs roughly `N panel samples + 1 judge` completions (~4×
  a solo call at N=3). That's the price; it buys reliability on hard problems,
  not speed.
- It **adds latency** even when panel samples parallelize, because the judge
  can't start until the panel finishes. Don't put it on a latency-critical path.
- **Gate it.** Expose it as an explicit alias the caller opts into (or behind a
  cheap difficulty classifier). Applying it to every request is the documented
  way to pay more for occasionally *worse* answers.

## Tests

```bash
pip install -e ".[dev]"
pytest          # unit tests stub the gateway — no live models needed
```

## License

MIT. See [LICENSE](./LICENSE).
