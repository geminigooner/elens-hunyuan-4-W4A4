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
