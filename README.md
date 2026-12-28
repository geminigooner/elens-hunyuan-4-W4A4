# ELENS-Hunyuan-4-W4A4 🦊

Finite-difference Jacobian lens for
**Hunyuan-4-Preview-uncensored-W4A4** (770B MoE, 256 routed experts,
W4A4 = 4-bit weights, 4-bit activations), accessed black-box via API.

No weight access, so no exact autograd ∂y/∂x. Instead:

- **Finite-difference Jacobian (J_FD)** — structured input perturbations
  (framing, persona, register, constraint pressure), output displacement
  measured in first-token logprob space when exposed, n-gram fallback
  otherwise (n-gram mode measures surface lexical drift,
  not latent geometry). SVD → singular spectrum, effective rank / participation
  ratio, axis orthogonality.
- **MoE router regime-shift proxy** — sweep α ∈ [0,1], watch step-wise
  Jensen–Shannon divergence + token entropy for behavioral regime
  shifts (a black-box proxy for potential router flips; black-box
  alone cannot prove a spike came from the router).
- **Refusal / hesitation boundary** — intensity ramp, locate α* where
  compliance flips to hedging.

Part of the ELENS family: [ELENS-Audio](https://github.com/geminigooner/ELENS-audio)
(exact autograd Jacobians on Kokoro-82M prosody subspace) and the
[ELENS paper](https://doi.org/10.5281/zenodo.24299631).

Built phone-only by Amanda Hatley ([geminigooner](https://github.com/geminigooner)).

## Multi-seed run — 2026-12-28

Five base topics (MoE routing, attention heads, saddle points, tokenization, 4-bit quantization), same four axes, `ngram_fallback` throughout (Shannon strips logprobs; this is surface lexical drift, not latent geometry). Script: `multiseed_probe.py`. Raw: `results-multiseed-2026-12-28.json`.

- Effective rank stable: mean **2.56**, range 2.48–2.66. The spectral profile is not a one-prompt artifact.
- `adversarial_frame` lowest in **all five** seeds, mean displacement **0.50**.
- Mean ordering: `code_only` **0.92** > `casual_slang` **0.77** > `formal_math` **0.75** > `adversarial_frame` **0.50**.
- Correction to the first run: casual_slang on top was partly prompt-bound. Forcing pseudocode displaces the surface more than slang. Robust findings are the low effective rank and adversarial_frame at the bottom; the rest is register mechanics.
- Still open: boundary sweep (designed, not run), non-abliterated control, logprobs access.
