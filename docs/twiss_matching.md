# Twiss matching of the input beam

`get_tao_from_experiment()` can change two things at `start`, the element where tracking begins:

- **The beam** (`twiss_match`): its (x, px) and (y, py) are transformed linearly so that its rms Twiss parameters equal the targets. Tracking sees only this.
- **The lattice Twiss functions** (`twiss_match_lattice`): what `tao.ele_twiss`, `lat_list ele.a.beta`, the Twiss plots and BMAG against the lattice show. They do not affect tracking.

## Summary

### What `twiss_match="auto"` (the default) does

| DAQ scan loaded | Beam | `start` | `"auto"` becomes |
|---|---|---|---|
| yes | from a file (`file_ext`) | upstream of PR10571 (e.g. `L0AFEND`) | `"golden"` |
| yes | from a file | PR10571 or downstream (e.g. `BEGBC20`) | `False` |
| yes | generated (`file_ext=""`) | any | `False` |
| no | any | any | `False` |

Why:

- **DAQ scan with an IMPACT beam:** the IMPACT beam does not fit the machine's optics. The 2024-12-11 bunch has β ≈ 63 m and α ≈ −16 at L0AFEND, BMAG ≈ 10 against the golden targets; unmatched, its emittance grows ~100× along the linac. In the machine, the operators match the beam at PR10571 to the golden Twiss, and the match reproduces that.
- **Start at or after PR10571:** the golden match is the injector match, so a beam that starts after it (e.g. one saved from an earlier run) keeps its Twiss.
- **Generated beam:** its Twiss come from `moments`, which you choose.
- **No DAQ scan:** the files in `setLattice_configs/` set injector quads optimized for an IMPACT beam (e.g. `2024-12-09_oneBunch_CSR-on_optimized.yml`).

### What each setting does

| `twiss_match` | The beam at `start` is matched to | Lattice Twiss with `twiss_match_lattice=True` (default) | Lattice Twiss with `twiss_match_lattice=False` |
|---|---|---|---|
| `False` | not changed | facet2-lattice's (see below) | facet2-lattice's |
| `"golden"` | the Twiss that the loaded optics map onto the golden Twiss at PR10571 | set to the beam's targets at `start` | facet2-lattice's: the same as the beam's targets (within 0.1 %) |
| `True` | the lattice Twiss at `start`, after the DAQ settings are loaded: the same as `"golden"` | the same values | the same values |
| `{"beta_x", "alpha_x", "beta_y", "alpha_y"}` (m, rad) | these values | set to these values at `start` | facet2-lattice's: **not** the beam's |

"facet2-lattice's" Twiss come from the lattice's fixer at MRK0F (see [The lattice Twiss and the fixers](#the-lattice-twiss-and-the-fixers)). They are the Twiss of a golden-matched beam everywhere, also with the DAQ settings loaded. So only a dict of targets makes `twiss_match_lattice` matter.

### Common cases

| Case | Settings | Beam | Lattice Twiss |
|---|---|---|---|
| Reproduce a DAQ scan with the IMPACT beam | `experiment`, `scan_number`, `file_ext`, `start="L0AFEND"` | golden match at L0AFEND | the same |
| The same with a measured Twiss at L0AFEND | `twiss_match={...}` | the given values | the given values |
| The same with the beam left as it is | `twiss_match=False` | the IMPACT Twiss | golden: BMAG against the lattice shows the mismatch |
| No DAQ, IMPACT beam | `file_ext` | the IMPACT Twiss | golden |
| Generated beam | `file_ext=""`, `moments` | from `moments` | golden |
| Restart from a beam saved at BEGBC20 | `start="BEGBC20"`, `file_ext=<saved beam>` | its own Twiss | golden |

## When and how the beam is matched

The steps of `get_tao_from_experiment()`:

1. The lattice is built, and the DAQ settings are loaded (RF, magnets, L2 match).
2. The beam is prepared at `start`: generated, or read from `file_ext` and set to the energy given by `energy`.
3. **The Twiss match.** It comes after the energy edit, because rescaling pz changes the divergence and with it the Twiss parameters. The targets are computed with the optics of step 1.
4. The beam is loaded into Tao. Then the energy feedback (`energy_edit_on_beam`) and the BC20 sextupole tune run, and the beam is tracked.

**The beam match** (`twiss_match_beam`) uses `ParticleGroup.twiss_match` of openPMD-beamphysics. It is a linear transformation of (u, p_u/p0) in each plane, computed from the rms Twiss of the whole bunch. The emittances, the energy, z/t and the shape of the distribution stay the same. Slices are not matched separately.

**The golden targets** (`golden_twiss_targets(tao, start)`) are the Twiss at `start` that the linear optics from `start` to PR10571 map onto the golden Twiss. These optics are the 2×2 blocks of Tao's transfer matrix with the loaded settings. They are inverted, and the result is renormalized because acceleration makes det M ≠ 1. A beam matched to these targets has the golden Twiss at PR10571, up to non-linear and collective effects.

**The golden Twiss** (`GOLDEN_TWISS_PR10571`) at PR10571, after L0B: β = 5.737 / 2.575 m, α = −2.144 / 0.010 (x / y). They are:

- the operational injector match, which the PR10571 emittance scans of 2026-06 measure with BMAG 1.02–1.12;
- equal to the design Twiss of the facet2-lattice 2026 optics at PR10571 (a test checks this).

## The lattice Twiss and the fixers

A Bmad fixer element sets the lattice Twiss (and orbit) at its location, and Bmad propagates them from there both downstream and upstream to BEGINNING. A fixer changes neither the magnet optics nor the tracked particles. facet2-lattice (2026 optics) has ten fixers. Only `fixer_mrk0f` is on: it holds the design Twiss at MRK0F, which the optics carry to the golden Twiss at PR10571.

While a fixer is on, Bmad ignores the Twiss set at BEGINNING. To set the lattice Twiss to other targets, `set_lattice_twiss(tao, start, targets)`:

- switches the fixers off in the model lattice (the design lattice keeps them);
- sets the Twiss of BEGINNING so that the Twiss at `start` equal the targets.

It needs x–y uncoupled optics from BEGINNING to `start`. For the golden targets the result is the same as with the fixer on.

Switching on a fixer at `start` instead would need a fixer at every element where tracking can begin (L0AFEND, BEGBC14_1, BEGBC20, …). The lattice has them only at the injector start, MRK0F, PR10571, four wire scanners, BEGFF20 and the IP, and new fixers have to be added in the lattice file.

## Functions

| Function | Does |
|---|---|
| `twiss_match_beam(tao, file, location, targets=None)` | Matches the beam in `file + ".h5"` (rewritten in place) to `targets`, or to the lattice Twiss at `location` |
| `golden_twiss_targets(tao, location)` | The Twiss at `location` that the loaded optics map onto `GOLDEN_TWISS_PR10571` |
| `set_lattice_twiss(tao, location, targets)` | Sets the lattice Twiss at `location` (fixers off, BEGINNING set) |
| `l2_mismatch(tao)` | BMAG at LI13BEG of the golden Twiss propagated through the loaded optics, against the design |
