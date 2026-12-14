# A10 historical benchmark verification

All 18 benchmark JSON files match the earlier summary on all 72 mean RTF, mean TTFP, mean E2EL and throughput values. Each run completed 20 requests with zero failures or timeouts. All 15 separate listening samples match their SHA-256, sample rate and duration. Five identical texts across three variants, seed 20261124.

Values below are medians of three run means. The final column is the median of within-round ratios.

| c | Metric | Base | Fused | Fused/base |
|---|---|---|---|---|
| 1 | mean_audio_rtf | 0.32336 | 0.22968 | 0.71332 |
| 1 | mean_e2el_ms | 1774.01430 | 1275.74836 | 0.72175 |
| 1 | mean_audio_ttfp_ms | 47.69753 | 45.78243 | 0.97309 |
| 1 | request_throughput | 0.56352 | 0.78355 | 1.38542 |
| 1 | mean_audio_duration_s | 5.50400 | 5.55600 | 1.00945 |
| 1 | mean_audio_underrun_s | 0.56750 | 0.38969 | 0.68634 |
| 4 | mean_audio_rtf | 1.17819 | 0.83436 | 0.71308 |
| 4 | mean_e2el_ms | 6400.15793 | 4543.06610 | 0.70984 |
| 4 | mean_audio_ttfp_ms | 4664.71607 | 3308.94414 | 0.70936 |
| 4 | request_throughput | 0.57454 | 0.80670 | 1.40407 |
| 4 | mean_audio_duration_s | 5.50400 | 5.55600 | 1.00945 |
| 4 | mean_audio_underrun_s | 0.55997 | 0.37219 | 0.66268 |

Per-request records include audio duration and latency only. P50 and P99 TTFP and underrun are available at run level. No direct P100 TTFP or underrun, full 20-prompt list, WER/SIM or exact Omni source revision is established by these records. Listening samples were generated separately.

## Listening sample IDs and texts

- smoke001 — The quick brown fox jumps over the lazy dog near the riverbank at sunset.
- smoke002 — Welcome to the future of text-to-speech synthesis in production systems.
- smoke003 — Yesterday the team finished rolling out the new authentication flow.
- smoke004 — She walked carefully across the wet cobblestones, careful not to slip.
- smoke005 — The conference call is scheduled for nine in the morning, Pacific time.

## Source and scope

November 25, 2026. Qwen3-TTS-12Hz-0.6B-CustomVoice, A10 with 11 GB visible. Each round compares the default two-stage configuration, frame-local KV, and KV plus the fused predictor. The run files use roundN/variant/c1.json and c4.json. The separate audio folders include WAVs, exact synthesis texts, frame counts, hashes and the sample seed. They are independent of timed requests.

Model and tokenizer paths are reduced to basenames. Audio paths and overlay parent paths are relative. Place overlays beside the packaged default YAML. Environment and pytest files are excerpts. The final historical GPU run used a mocker shim. No source checkout revision for the installed Omni package was recorded. The vLLM build commit identifies vLLM only.
