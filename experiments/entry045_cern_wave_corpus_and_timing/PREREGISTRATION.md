# Entry 045 Pre-Registration: Truncated-Tail Envelopes, 9,965-Artifact CERN Corpus Fleet Disagreement, & ATLAS ITk Endeavour Pulse-Width Timing Tomography

- **Entry:** `045`
- **Contract:** `omr-entry045-cern-wave-corpus-and-timing/v1.0`
- **Frozen Seed:** `SEED = 20261245`
- **Frozen Thresholds & Bandpass:**
  - Pre-declared fixed superlevel threshold: `tau = 0.12` (`post_hoc_retuning_allowed = False`)
  - Mesoscopic bandpass: `[tau_min, tau_max] = [0.05, 0.25]`
- **Frozen Wave 2-5 & Endeavour Read-Only CERN Corpus Roster:**
  1. **Trenz 4.36 GiB Truncated Archive Stream (`trenz_4gb_stream_audit.json`):** `3,753 / 5,852` `aria2` pieces (`alpha = 64.13%`, `u = 35.87%` missing tail, `129,527` recovered files / `5.579 GB` before `"invalid compressed data"`).
  2. **ATLAS ITk Endeavour AMACv2 RTL Pulse-Width Timing Corpus (`boundary-findings.json` `509` cases, `correlated-findings.json` `625` 4D cases + `1,250` reply checks, `focused-findings.json` `23` checks, `host-exerciser-findings.json` `114` checks):** `1,134` live Icarus Verilog timing cases across 4 timing axes (`short_pulse`, `long_pulse`, `bit_gap`, `quiet_interval`).
  3. **CERN Boutique 100% Manifest Reconciliation (`cern_100pct_manifest_reconciliation.json`):** All `9,965` corpus entries (`0` unaccounted) across `9` top-level directories and `18` forensic dispositions.
  4. **Wave 2-5 Hardware Fleets:** `118` FELIX FLX712/FLX155/FLX182 builds (`felix_fleet_118_audit.json`: `26` timing-failed vs `6` timing-met, `40` `.mcs`, `39` `.bit`, `32` tarballs, `1` `.pdi`), `54` Lattice FPGA binaries (`lattice_54bins_audit.json`: `36` WIN16_NE, `15` PE32, `3` DOS_MZ), `12` GEP PetaLinux `.wic.gz` images (`wic_fleet_12_scan.json`: `1` truncated gzip, `12/12` empty-password + telnetd/ftpd + tcf-agent), and `8` Versal `xcvp1802` `.xsa` handoffs (`xsa_8_delta.json`: `8/8` unique PLM vs `1/1` shared PSM).
  5. **WDB `10,759,544`-Event Functional Signal Diversity vs. Symbolic Provenance (`waveform-mapping-findings.json`):** `363` storage streams across `8` physical signal families vs `360/363` (`99.17%`) unmapped symbolic labels.
- **Frozen SymPy Proof Packet (`Theorems 91-93`, `0` residual, `91` cumulative OMR proofs):**
  - Script: `proofs/verify_entry045_cern_wave_corpus_and_timing_v1.py`
  - Receipt: `evidence/entry045_cern_wave_corpus_and_timing_proofs_v1.json`
  - `proofs_sha384`: `069982950295904716e797f37cbabbce91fbe52aac948905fc85188d02c285dd2bc768f545c0c60e4b3231196737e142`
- **Privacy & Hygiene Lock:** Zero `/home/`, `/media/`, MAC, IPv4, email, hostname, or `U+2014` em-dash leaks; exact 7 non-clinical constitutional invariants (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`).

---

## Pre-Registered Falsifiable Hypotheses (`H45.1`-`H45.5`)

1. **`H45.1` (Theorem 91 - Truncated-Stream Tail Envelope Certification Gate on Trenz & WIC):**
   - On Trenz (`u = 2099/5852 = 0.358681 > tau = 0.12`), the exact Theorem 91 envelope yields `A_0.12^max >= A_0.12^min + 2` and positive sharpness width `Phi_4^max - Phi_4^min > 0.25`, forcing `TRUNCATED_DEFER` (`ABSTAIN / DEFER`) rather than false `COMMIT` certification (`F47a`); simultaneously flags `1/12` truncated `.wic.gz` images in the GEP fleet.
2. **`H45.2` (Theorem 92 - Exact Zero-Interaction Elementary-Symmetric Separability on `625` Endeavour RTL Cases):**
   - Across all `625` correlated 4-parameter ATLAS ITk Endeavour AMACv2 RTL simulations (`k = 0..4`), observed acceptance rates match the normalized elementary symmetric polynomials `r_k = e_k(1/2, 1/2, 1/2, 3/4) / C(4, k)` (`1, 9/16, 30/96, 44/256, 24/256`) to **exact `0.000000` maximum absolute error**, exhibiting strictly decreasing acceptance (`Spearman rho = -1.0`, exact 5-perm `p = 1/120 = 0.008333`) and the exact re-entrant `A_0.12` sequence `[1, 2, 2, 2, 1]` with U-shaped `Phi_4` crossing `tau = 0.12` between `k = 3` and `k = 4`.
3. **`H45.3` (Theorem 93A - Asymmetric PLM Drift vs. PSM Monoculture Collapse on `8` Versal XSAs):**
   - Across the `8` Versal `xcvp1802` `.xsa` handoffs, PLM uniqueness (`8/8`, `Phi_4 = 8^(-3/4) = 0.210224`) vs shared PSM monoculture (`1/1`, `Phi_4 = 1.0`) matches Theorem 93's exact sharpness gap `Delta Phi_4 = 1 - 8^(-3/4) = 0.789776` to `0.000000` error (`F47b`).
4. **`H45.4` (Theorem 93B - Exact Law of Total Brier Variance Across `9,965`-Artifact CERN Corpus & Wave 2-5 Fleets):**
   - Decomposing the `9,965`-artifact manifest (`0` unaccounted) and Wave 2-5 hardware fleets (`118` FELIX builds `26/32 = 81.25%` timing-failed, `54` Lattice `36/54` WIN16_NE, `12/12` GEP WIC empty-password/telnetd/ftpd/tcf-agent) verifies exact hierarchical identity `|D_total - (sum W_g D_within_g + D_between)| <= 1e-12` with non-trivial between-fleet disagreement.
5. **`H45.5` (WDB Physical Signal Diversity vs. Symbolic Provenance Deficit `F47c`):**
   - Across `363` WDB storage streams (`10,759,544` events), physical signal classification yields high multi-modal diversity (`A_0.12 = 4`, `Phi_4 < 0.50`, `K_band > 1.5`) while symbolic mapping stays collapsed on `unmapped` (`360/363 = 99.17%`, `Phi_4 = 0.9917`), proving a `> 0.50` sharpness divergence between physical morphology and symbolic auditability (`F47c`).

---

## Pre-Declared Counterexample Slots (`F47a`-`F47c`)

- **`F47a` (Truncation Blindness on Partial Archives):** Static file-type histograms computed over Trenz's `129,527` recovered files (`64.13%` downloaded) ignore `35.87%` unobserved tail mass that can introduce `+2` new superlevel classes (`A_0.12^max - A_0.12^min >= 2`) and shift `Phi_4` by `> 0.25`.
- **`F47b` (Asymmetric Loader Diversity Masking Co-Processor Monoculture):** Inspecting only primary PLM hashes (`8/8` unique across `8` Versal XSAs) hides a `100%` shared PSM co-processor monoculture (`Delta Phi_4 = 0.7898`), while `12/12` GEP PetaLinux images replicate identical empty-password + telnetd/ftpd + tcf-agent posture.
- **`F47c` (Physical Signal Diversity Masked by Unmapped Symbolic Provenance):** WDB captures rich 8-class physical waveforms (`A_0.12 = 4`, `Phi_4 = 0.4648`) yet lacks symbolic RTL bindings on `360/363` (`99.17%`) streams (`Phi_4 = 0.9917` on unmapped -> `ABSTAIN`).
