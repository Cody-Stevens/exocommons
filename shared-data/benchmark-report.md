# ExoCommons Verification Benchmark Report

- **Schema Version:** `1.1.0`
- **Generated (UTC):** `2026-11-30T18:52:46Z`
- **Repository:** `https://github.com/Cody-Stevens/exocommons` (`e9e1393809149cccd7b3a250038aa283a31ba3f8`)
- **Reproduce:** `cd packages/harness && uv run exocommons-bench run --out-json ../../shared-data/benchmarks.json --out-md ../../shared-data/benchmark-report.md`
- **Environment:** Python `3.13.16`, NumPy `2.5.5`, `mpmath` precision `50` decimal digits
- **Optional Adapters Detected:** none installed
- **CI Gate Summary:** `8` reference gates passed, `0` reference gates failed, `4` known pitfalls confirmed (`12` total checks)

## Headline Findings

| Chapter | Kind | Severity | Finding | Metric | Detail |
| --- | --- | --- | --- | --- | --- |
| `transit` | `pitfall` | `critical` | Naive float32 Mandel-Agol fails near contact and terrestrial scales | **100,961.6 ppm peak error (7/8 regimes failed)** | ExoCommons' in-repo single-precision Mandel-Agol reference peaks at 100,961.6 ppm in inner_tangency_z_eq_p and produces 49.0 ppm error on a 1.15 ppm terrestrial transit (p=0.001), reproducing the default float32 JAX numerical precision pitfall. |
| `transit` | `pitfall` | `warn` | Canonical float64 Mandel-Agol spikes within 1e-12 of z = p | **12.43 ppm at inner_tangency_z_eq_p vs. 5.00e-06 ppm for GL-64** | Direct evaluation of (q/a)*Pi in ExoCommons' canonical Mandel-Agol (2002) float64 reference suffers cancellation near abs(z - p) <= 1e-10, whereas cosine-substituted 64-node Gauss-Legendre stays below 0.00001 ppm across all 8 pathological regimes with 0 NaNs. |
| `exposure` | `pitfall` | `warn` | Un-supersampled 1800s cadence distorts high-impact transits by >1000 ppm | **1024.2 ppm (N=1) -> 1.24 ppm (N=21)** | For a P=2.5 d, a/R*=7.5, b=0.85 transit, Kipping (2010) midpoint resampling reduces 30-minute exposure distortion monotonically by nearly three orders of magnitude. |
| `ldc3` | `pitfall` | `info` | Kipping (2016) LDC3 achieves ~98.2% validity and ~94.0% coverage | **98.18% valid, 93.97% coverage** | Interior f64 round-trip error stays at 6.61e-14, but the analytic circular cone cap protrudes past c2+c3+c4=1 at all four alpha_h=1 corners (I(0) = -0.00486 < 0) and misses the low-c4 wedge. |
| `vetting` | `pitfall` | `warn` | Double-applying CROWDSAP to PDCSAP inflates planet radii by 8% to 41% | **+8.47% R_p at CROWDSAP=0.85 (+41.42% at 0.50)** | SPOC PDCSAP flux already removes aperture crowding; dividing depths by CROWDSAP again biases a 1000 ppm transit to 1176.5 ppm at CROWDSAP=0.85. |

## 1. Differential Transit Model Accuracy (vs. 50-Digit `mpmath` Oracle)

Pass gate per regime: max absolute error `<= 1.0 ppm` and `0` NaN/Inf outputs.

### Exact center (z = 0) (`center_z0`)

Parameters: `p = 0.1`, `u1 = 0.3`, `u2 = 0.2` (z = 0 and micro-offset neighborhood [0, 1e-12, 1e-8, 1e-5]).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 0.0 | 0.0 | 0 | 2.024 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 0.0302 | 0.0302 | 0 | 20.317 | PITFALL PASS |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 9.206 | REFERENCE PASS |

### Inner tangency singularity (z = p) (`inner_tangency_z_eq_p`)

Parameters: `p = 0.1`, `u1 = 0.3`, `u2 = 0.2` (z = p +/- {0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-5} around elliptic Pi pole).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 12.4332 | 0.0135 | 0 | 2.295 | PITFALL CONFIRMED |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 100961.5646 | 38.5593 | 0 | 27.582 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 3.854 | REFERENCE PASS |

### 2nd/3rd contact (z = 1 - p) (`second_third_contact`)

Parameters: `p = 0.1`, `u1 = 0.3`, `u2 = 0.2` (z = (1 - p) +/- {0, 1e-10, 1e-7, 1e-6, 1e-4} around k -> 1 singularity).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 1.00e-06 | 0.0 | 0 | 5.566 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 9.3386 | 0.2643 | 0 | 55.432 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 4.970 | REFERENCE PASS |

### 1st/4th contact (z = 1 + p) (`first_fourth_contact`)

Parameters: `p = 0.1`, `u1 = 0.3`, `u2 = 0.2` (z = (1 + p) +/- {0, 1e-9, 1e-6, 1e-3} limb entry/exit).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 0.0 | 0.0 | 0 | 4.607 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 6.6160 | 0.0 | 0 | 19.615 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 6.259 | REFERENCE PASS |

### Triple confluence (p = 0.5, z = p = 1 - p) (`large_companion_p05`)

Parameters: `p = 0.5`, `u1 = 0.3`, `u2 = 0.2` (p = 0.5 spanning z = 0, z = 0.5 +/- {0, 1e-10, 1e-7, 1e-5, 1e-4}, and limb).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 2.9816 | 1.00e-06 | 0 | 3.954 | PITFALL CONFIRMED |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 26.5852 | 0.0422 | 0 | 35.209 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 5.00e-06 | 0.0 | 0 | 5.082 | REFERENCE PASS |

### Small terrestrial planet (p = 0.001) (`small_terrestrial_p0001`)

Parameters: `p = 0.001`, `u1 = 0.3`, `u2 = 0.2` (p = 0.001 (~1.15 ppm depth) across center, z = p, disk, and limb).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 3.00e-06 | 0.0 | 0 | 4.084 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 48.9568 | 0.1548 | 0 | 38.451 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 10.999 | REFERENCE PASS |

### Companion larger than star (p = 1.15) (`companion_gt_star_p115`)

Parameters: `p = 1.15`, `u1 = 0.3`, `u2 = 0.2` (p = 1.15 eclipsing binary across total eclipse, z = p - 1, z = p, and limb).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 0.0260 | 0.0 | 0 | 5.328 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 81939.3229 | 2.4878 | 0 | 35.276 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 5.026 | REFERENCE PASS |

### Grazing geometry (b = 0.95) (`grazing_b095`)

Parameters: `p = 0.1`, `u1 = 0.3`, `u2 = 0.2` (Grazing transit chord z = sqrt(0.95^2 + x^2) from z = 0.95 to 1.099).

| Model | Dtype | Implementation | Max Error (ppm) | Median Error (ppm) | NaN Count | Runtime (us/eval) | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `mandel_agol_f64` | `f64` | `in_repo_reference` (`mandel_agol_f64_scalar`) | 0.0 | 0.0 | 0 | 9.140 | REFERENCE PASS |
| `mandel_agol_f32` | `f32` | `in_repo_reference` (`mandel_agol_f32_scalar`) | 1.0104 | 0.1432 | 0 | 67.533 | PITFALL CONFIRMED |
| `gauss_legendre_f64` | `f64` | `in_repo_reference` (`gauss_legendre_f64`) | 0.0 | 0.0 | 0 | 5.777 | REFERENCE PASS |

Dense `z`-profile summary (`p = 0.1, u1 = 0.3, u2 = 0.2`, `84` separation samples in `[0, 1.15]`):
- `mandel_agol_f64` peak error: `12.4332 ppm`
- `mandel_agol_f32` peak error: `100961.5646 ppm`
- `gauss_legendre_f64` peak error: `0.0 ppm`

## 2. Kipping (2010) Finite-Exposure Integration Benchmark

Orbit: `P = 2.5 days`, `a/R* = 7.5`, `b = 0.85`, `p = 0.1`, `u1 = 0.3`, `u2 = 0.2`.

| Cadence (s) | Supersample `N` | Max Error (ppm) | Ingress Distortion (ppm) | Impact Param `b` |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 1 | 1.0940 | 1.0940 | 0.85 |
| 20 | 3 | 0.1020 | 0.1020 | 0.85 |
| 20 | 5 | 0.0347 | 0.0347 | 0.85 |
| 20 | 7 | 0.0171 | 0.0171 | 0.85 |
| 20 | 11 | 0.0067 | 0.0067 | 0.85 |
| 20 | 21 | 0.0018 | 0.0018 | 0.85 |
| 120 | 1 | 18.4469 | 18.4469 | 0.85 |
| 120 | 3 | 1.8846 | 1.8846 | 0.85 |
| 120 | 5 | 0.7134 | 0.7134 | 0.85 |
| 120 | 7 | 0.2939 | 0.2939 | 0.85 |
| 120 | 11 | 0.1211 | 0.1211 | 0.85 |
| 120 | 21 | 0.0306 | 0.0306 | 0.85 |
| 200 | 1 | 40.9266 | 40.9266 | 0.85 |
| 200 | 3 | 4.0832 | 4.0832 | 0.85 |
| 200 | 5 | 1.3190 | 1.3190 | 0.85 |
| 200 | 7 | 0.7024 | 0.7024 | 0.85 |
| 200 | 11 | 0.2993 | 0.2993 | 0.85 |
| 200 | 21 | 0.0722 | 0.0722 | 0.85 |
| 600 | 1 | 219.5004 | 219.5004 | 0.85 |
| 600 | 3 | 20.9676 | 20.9676 | 0.85 |
| 600 | 5 | 7.1702 | 7.1702 | 0.85 |
| 600 | 7 | 3.5509 | 3.5509 | 0.85 |
| 600 | 11 | 1.3518 | 1.3518 | 0.85 |
| 600 | 21 | 0.3769 | 0.3769 | 0.85 |
| 1800 | 1 | 1024.1586 | 1024.1586 | 0.85 |
| 1800 | 3 | 79.7364 | 79.7364 | 0.85 |
| 1800 | 5 | 26.1084 | 26.1084 | 0.85 |
| 1800 | 7 | 12.5538 | 12.5538 | 0.85 |
| 1800 | 11 | 4.8203 | 4.8203 | 0.85 |
| 1800 | 21 | 1.2372 | 1.2372 | 0.85 |

## 3. Kipping (2016) `LDC3` Reparametrization Audit

Law reference: Sing (2009) 3-parameter law; Kipping (2016, MNRAS 455, 1680) unit-cube reparametrization.

| Audit Metric | Value |
| --- | ---: |
| Monte Carlo sample count | 10000 |
| Interior round-trip max error (`f64`) | 6.606e-14 |
| Interior round-trip max error (`f32`) | 1.019e-05 |
| Physical validity pass rate (200-pt `mu` grid) | 98.18% |
| Unit-cube coverage of Kipping-valid volume | 93.97% |
| 2-sample KS statistic (`c2`, `c3`, `c4`) | `0.0155`, `0.0291`, `0.0398` |

### Unit-Cube Corner Checks (`(alpha_h, alpha_r, alpha_t)`)

| Corner | `c2` | `c3` | `c4` | Physically Valid | Note |
| --- | ---: | ---: | ---: | --- | --- |
| `(0,0,0)` | 0.000000 | 0.000000 | 0.000000 | yes | Cone apex (uniform disk I(mu)=1); physically valid, but inverse map divides by zero (non-invertible degeneracy). |
| `(0,0,1)` | 0.000000 | 0.000000 | 0.000000 | yes | Cone apex (uniform disk I(mu)=1); physically valid, but inverse map divides by zero (non-invertible degeneracy). |
| `(0,1,0)` | 0.000000 | 0.000000 | 0.000000 | yes | Cone apex (uniform disk I(mu)=1); physically valid, but inverse map divides by zero (non-invertible degeneracy). |
| `(0,1,1)` | 0.000000 | 0.000000 | 0.000000 | yes | Cone apex (uniform disk I(mu)=1); physically valid, but inverse map divides by zero (non-invertible degeneracy). |
| `(1,0,0)` | 4.500842 | -7.996825 | 4.500842 | no | Cone axis cap protrudes past c2+c3+c4=1 (min I=-0.00486 < 0 at mu=0); alpha_t is also azimuthally degenerate at alpha_r=0. |
| `(1,0,1)` | 4.500842 | -7.996825 | 4.500842 | no | Cone axis cap protrudes past c2+c3+c4=1 (min I=-0.00486 < 0 at mu=0); alpha_t is also azimuthally degenerate at alpha_r=0. |
| `(1,1,0)` | 3.000842 | -7.996825 | 6.000842 | no | Cone base rim (base rim at alpha_t=0); min I=-0.00486, min dI/dmu=0.00367, inverse finite=True. |
| `(1,1,1)` | 3.000842 | -7.996825 | 6.000842 | no | Cone base rim (periodic wrap alpha_t=1 equals alpha_t=0); min I=-0.00486, min dI/dmu=0.00367, inverse finite=True. |

## 4. Vetting & Crowding Diagnostics

### PDCSAP Crowding Double-Correction Bias (`true_depth_ppm = 1000.0`)

| `CROWDSAP` | True Depth (ppm) | Double-Corrected Depth (ppm) | Implied `R_p` Inflation (%) |
| ---: | ---: | ---: | ---: |
| 0.50 | 1000.0 | 2000.0 | +41.42% |
| 0.70 | 1000.0 | 1428.6 | +19.52% |
| 0.85 | 1000.0 | 1176.5 | +8.47% |
| 0.92 | 1000.0 | 1087.0 | +4.26% |
| 0.98 | 1000.0 | 1020.4 | +1.02% |

### Pipeline Diagnostic Checks

| Check ID | Name | Kind | Status | Summary |
| --- | --- | --- | --- | --- |
| `spoc_nan_gap_handling` | SPOC NaN cadence gap preservation | `reference` | `pass` | Preserved 1147 normal SPOC NaN cadences (5.81% of 19728) without false corruption alerts or zero-fill bias. |
| `spoc_momentum_dump_recovery` | Momentum-dump QUALITY mask & 250 ppm transit recovery | `reference` | `pass` | Masking 63 QUALITY=32 desaturation cadences reduced OOT RMS from 127.5 to 115.5 ppm; recovered 230.6 +/- 13.3 ppm (injected 250.0 ppm, SNR=17.3). |
| `pdcsap_crowding_double_correction` | PDCSAP CROWDSAP double-correction bias audit | `pitfall` | `warn` | Re-applying CROWDSAP to already-corrected PDCSAP flux inflates a 1000 ppm transit to 1176.5 ppm (+8.47% R_p) at CROWDSAP=0.85 and 2000.0 ppm (+41.42% R_p) at CROWDSAP=0.50. |
| `neb_dilution_sensitivity` | Nearby eclipsing binary (NEB) aperture dilution bound | `reference` | `pass` | A 50% intrinsic EB at Delta_m=6.5 inside the TESS aperture dilutes to 1252.8 ppm; companions up to Delta_m=8.25 mag can mimic a 250 ppm planetary transit. |
| `trilegal_unreachable_fallback` | TRILEGAL-unreachable graceful fallback | `reference` | `pass` | Simulated Padova TRILEGAL timeout caught cleanly with zero crash; fell back to galactic_latitude_fallback_prior (0.949 stars/arcmin^2) with degraded flag. |
