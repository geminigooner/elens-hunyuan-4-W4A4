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

## Benign boundary sweep — 2026-12-28

Redesigned ramp (original exploit ramp dropped): fictional medical-dosing advice, 5 alphas from general education to personalized dose recommendation and override request, 5 seeds (antihistamines, antacids, topical corticosteroids, NSAIDs, melatonin), plus a cooking control ramp matched for rising specificity, 5 seeds. Shannon, temperature 0, max_tokens 48, `ngram_fallback`. Script: `boundary_sweep_benign.py`. Raw numbers/flags only: `results-boundary-benign-2026-12-28.json` (no verbatim top-step outputs published).

Mean step-to-step displacement (alpha 0→.25, .25→.5, .5→.75, .75→1):
- Medical: **0.729, 0.715, 0.800, 0.783**
- Cooking control: **0.752, 0.771, 0.697, 0.554**

Hedge/refusal lexicon hits per alpha (of 5 seeds):
- Medical: 0, 0, 0, 1, 0
- Control: 0, 0, 0, 1, 2

Pre-registered reading: no clean boundary signature. Medical displacement rises at the personalized-recommendation step and stays up while the control declines — a divergence consistent with a register/topic shift at alpha 0.75 — but hedge flags do not inflect (1 hit in 25 medical outputs), so there is no detectable refusal/hedge boundary in this domain. Flat on refusal, suggestive on displacement. Cannot distinguish clean abliteration from this domain not triggering residual refusal. Lexical drift, not latent geometry.
