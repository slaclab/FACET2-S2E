# Loading settings from a FACET-II DAQ scan

The magnet and RF settings saved in a FACET-II DAQ scan can be loaded into the Bmad lattice. This is optional: without a scan, the simulations use the lattice from `setLattice_configs/` (see [bmad_simulations.md](bmad_simulations.md)).

## Where the DAQ data is

The DAQ data is only accessible from inside SLAC; its location is given in the internal FACET-II documentation. Tell the package where it is in one of two ways:

- set the `FACET2_DAQ_ROOT` environment variable to the root folder of the DAQ data, e.g. once for the conda environment:
  ```bash
  conda env config vars set FACET2_DAQ_ROOT=<DAQ data root>
  conda activate <your environment>     # re-activate to apply
  ```
- or pass `daq_root="<DAQ data root>"` to `get_tao_from_experiment()`.

The DAQ data may not be visible from every node (see [installation.md](installation.md#on-s3df)).

## Choosing a scan

A scan is identified by three strings:

| Argument | Example | Meaning |
|---|---|---|
| `experiment` | `"BEAMPHYS"` | Experiment name |
| `scan_number` | `"14438"` | DAQ scan number |
| `date` | `"/2026/20260121"` | `/YYYY/YYYYMMDD` of the scan |

The file that gets read is
`<DAQ data root>/<experiment><date>/<experiment>_<scan_number>/<experiment>_<scan_number>.mat`.

## With `get_tao_from_experiment()`

Pass the three strings to `get_tao_from_experiment()`; everything else works as described in [bmad_simulations.md](bmad_simulations.md). There, the beam energy is matched to the lattice automatically, and the correctors are off unless `correctors_coef` is set.

## With `initializeTao()` / `trackBeam()`

The DAQ values can also be applied on top of the standard `initializeTao()` / `trackBeam()` setup: the lattice from `defaults.yml`, CSR only in the bunch compressors, and the beam loaded through `activeBeamFile.h5`.

```python
import os
import FACET2_S2E as qs
from Experimental_functions import DATASET

REPO = "/path/to/FACET2-S2E"
DAQ_ROOT = os.environ["FACET2_DAQ_ROOT"]   # see "Where the DAQ data is" above

tao = qs.initializeTao(
    filePath=REPO,
    inputBeamFilePathSuffix="/beams/2024-12-11_Impact_OneBunch/2024-12-11_oneBunch.h5",
    numMacroParticles=50000,
    csrTF=True,
)

ds = DATASET("", "BEAMPHYS", "14438", pathfull=f"{DAQ_ROOT}/BEAMPHYS/2026/20260121")

# Everything (RF, quads, sextupoles, correctors):
qs.edit_tao_based_on_experiment_database(tao, ds)            # correctors_coef=0 to skip the correctors
# ...or only the RF (energy profile), leaving the magnets untouched:
# qs.edit_energy_tao_based_on_experiment_database(tao, ds)

qs.trackBeam(tao, filepath=REPO, trackStart="L0AFEND", trackEnd="END",
             centerBC14=True, assertBC14Energy=True,
             centerBC20=True, assertBC20Energy=True)

P = qs.getBeamAtElement(tao, "END")    # openPMD ParticleGroup
```

Here the beam keeps the energy stored in its file. The DAQ RF settings can shift the design energy at L0AFEND, so the beam and the lattice may start at slightly different energies.

The corrector defaults differ on purpose: `edit_tao_based_on_experiment_database()` loads everything, correctors included, while `get_tao_from_experiment()` leaves the correctors off because simulations usually don't want them.

## What is loaded

Each value is the mean over the shots of the DAQ (finite values only: failed reads and NaN shots are skipped). For a scan, pass `step=<n>` to `get_tao_from_experiment()` (or call `select_daq_step(ds, n)` on a `DATASET`) to load the shots of one step. Without it every setting is averaged over all steps, with a warning: for a scan of a phase or a magnet that is a state the machine was never in (BEAMPHYS_19874, an L2 phase scan from −49.1° to −34.1°, averages to −41.5°).

| Group | Lattice elements | DAQ source |
|---|---|---|
| Injector RF | `L0AF` phase and voltage, `L0BF` phase and voltage | `KLYS_LI10_31_SFB_PDES` (−20° offset), `KLYS_LI10_31_ADES`, `KLYS_LI10_41_SFB_PDES`, `KLYS_LI10_41_ADES`. L0A is set to the energy implied by the QA10361/71 fields, and L0B to keep 125 MeV at BX10661. |
| L1 phase | All L1 cavities | `KLYS_LI11_11_FB_FAST_PACT` and `KLYS_LI11_21_FB_FAST_PACT` (`BSA_List_S11RF`), the phase the L1 fast feedback reports and the live model uses; else `KLYS_LI11_11_SSSB_PDES`, which stays at −18.03° while PACT moves. `l1_phase="PDES"` or a number of degrees overrides it. |
| L2 / L3 RF | Every klystron's cavities (DAQs from about June 2026, `nonBSA_List_LINAC_SBST` + `L2KLYS` / `L3KLYS`) | Phase = SBST PDES + klystron PDES. Relative voltage = ENLD (extended DAQ, `nonBSA_List_LINAC_ENLD_KPHR`), else AMPL. On/off = on-beam status (ONBEAM10, else TACT), else AMPL > 0. Scaled to 4500 / 10000 MeV. Older DAQs: one phase per linac (`LI14_SBST_1_PHAS`, `LI19_SBST_1_PHAS`) and equal gradients. |
| L1 amplitude | | The gradient is set so the energy is 335 MeV. |
| Quadrupoles | Sector 10, sector 11 (to QM11393), Q19851 and Q19871, and sector 20 (W-chicane Q1–Q6 including the boost supplies, final focus, spectrometer) | `*_BDES`, `*_BCON`, `*_BACT` |
| Linac quadrupoles | Q11401–Q19801 and the BC14 quads (extended DAQ, from 2026-11) | `nonBSA_List_LINAC_QUADS`, `nonBSA_List_S14` (BACT). The SLC quads Q11401–Q13901 carry ~0.2 A less current than the control system displays, so they are set to the field of the real current, 0.5–5 % below BACT (`slc_quad_correction=True`, `slc_quad_real_field`). Without these lists, Q11401–Q12401 are refit by the L2 virtual match (`l2_match`). |
| Sextupoles | S1EL, S2EL, S3EL, S3ER, S2ER, S1ER strengths | `LI20_LGPS_*_BACT` |
| Sextupole movers | X/Y offsets of S1EL, S2EL, S2ER, S1ER (S3 stays at 0) | `SIOC_SYS1_ML00_AO5x2` (mm). Their zero relative to the beam is unknown, so `get_tao_from_experiment()` replaces them by the emittance tune of both planes when it tracks a beam with the feedback (`bc20_sextupole_tune`). |
| Correctors | Sector 10 from XC10721 (or from the start with `correctors_from_beg`) and sector 11, scaled by `correctors_coef` | `*COR_*_BDES`, `*COR_*_BCON` |
| Dipole energies | DL10, BC11, BC14 (extended DAQ, else 4500 MeV), BC20 bends. Used only with `tune_dipoles=True`. | `BEND_*`, `LI20_LGPS_*` |

**Not loaded:**
- the quadrupoles of sectors 12–19 with DAQs before 2026-11 (see the L2 virtual match);
- bend fields (setting `B_FIELD` in Bmad moves every downstream element);
- whether the L3 energy feedback was on: L3 is always scaled to 10 GeV at BC20 (with `energy_edit_on_beam`, for the tracked beam). A scan run with the feedback off (BEAMPHYS_19874: the BC20 energy drifted by −0.7 %) needs the L3 voltages fixed by hand;
- laser heater, XTCAV and kickers;
- the beam distribution.

These keep their values from `defaults.yml` and the `lattice` file.

The DAQ files are read with `Experimental_functions.DATASET`, a modified copy of Robert Ariniello's [standaloneFACETScripts](https://github.com/rariniello/standaloneFACETScripts) (see [`src/Experimental_functions/PROVENANCE.md`](../src/Experimental_functions/PROVENANCE.md)).
