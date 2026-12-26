# NOTICE

TuringMoE (`ishan-parihar/turing-moe`) is a portfolio fork of the
Betelgeuse inference engine, which is itself a fork of
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

## Upstream lineage and licenses

- **Betelgeuse** — Copyright (c) its contributors.
  Licensed under the MIT License. See `LICENSE` and `AUTHORS`.
  Upstream repository: <https://github.com/Betelgeuse-AI/Betelgeuse>
- **llama.cpp** — Copyright (c) its contributors.
  Licensed under the MIT License. See `LICENSE`.
  Upstream repository: <https://github.com/ggml-org/llama.cpp>
- **tools/inkling2** — native Inkling engine with Strata provenance.
  See `tools/inkling2/LICENSE.Strata`, `tools/inkling2/LICENSE-jsonhpp`,
  and `tools/inkling2/CONTRIBUTING.md` for the original license terms.
- Additional vendored/third-party notices live under `licenses/`.

## TuringMoE additions

All TuringMoE-specific additions (sm_75 CUDA kernel enablement, BasinKV tuning,
router/harness integration, scripts, documentation, and evidence) are
Copyright (c) 2026 Ishan Parihar and licensed under the MIT License,
consistent with the upstream projects.

The upstream `AGENTS.md` and `README.md` content is preserved verbatim;
the original Betelgeuse README is kept at
`docs/UPSTREAM_BETELGEUSE_README.md`.
