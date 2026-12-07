"""Build and edit a Tao lattice from a FACET-II DAQ experiment dataset.

Holds the BMAD-element-to-EPICS-PV maps (quadrupoles, sextupoles, cavities,
correctors, bends) and the functions that read a DAQ DATASET and push those
values into the lattice.

Moved from DAQdatasetToSimFunctions.py (all) and simulationFunctions.py
(get_tao_from_experiment).
"""

import os
from pathlib import Path
from Experimental_functions import DATASET
import numpy as np
from pmd_beamphysics import ParticleGroup

from ...beam.generation import make_simple_bunch_standalone
from ...beam.manipulation import edit_bunch_parameters
import re
from .lattice.linac import setLinacPhase, setLinacGradientAuto, matchStringWrapper, getEnergyChangeFromElements
from .lattice.set_lattice import setQuadkG, setSextkG, fixMagnetFields
from .core import initializeTao, trackBeam
from .energy import save_dipoles, treat_dipoles
from .runs import set_beam, tune_bc20_sextupole_offsets, twiss_match_beam, set_lattice_twiss, golden_twiss_targets, GOLDEN_TWISS_PR10571, l2_virtual_match, l2_mismatch, edit_energy_based_on_beam_all, run_initialized_sim_edit_bunch_energy, run_initialized_sim_edit_lattice_energy_for_dipoles, run_initialized_sim


## Initialize and run a simulation


### High end

def daq_scan_path(experiment, date, daq_root=None):
    """Folder of a DAQ experiment, <daq_root>/<experiment><date> (e.g. date="/2026/20260121").

    daq_root: root folder of the FACET-II DAQ data. If None, the FACET2_DAQ_ROOT environment variable is used.
    """
    root = daq_root or os.environ.get("FACET2_DAQ_ROOT")
    if not root:
        raise ValueError("The location of the FACET-II DAQ data is not set: pass daq_root=... or set the "
                         "FACET2_DAQ_ROOT environment variable (see docs/daq_settings.md).")
    return os.path.join(root, experiment + date)


def get_tao_from_experiment(experiment="", scan_number="", date="", start='L0AFEND', finish='PR11375', filepath=None, locationsToSave = [], daq_root=None,
                            csrTF=False, lscTF=False, file_ext = "", energy=None, N_in_simple_bunch=5e4, N_to_use_from_file=None, tune_dipoles_to_125_335_4500_10000_MeV=False, tune_dipoles=True,
                            correctors_coef=0, correctors_from_beg=False, run=True, gaussFromExternal=False, edit_only_energy_from_exp=False, energy_edit_on_beam=False, verbose=False,
                            lattice='setLattice_configs/2024-12-09_oneBunch_CSR-on_optimized.yml', moments=[None,None,None,None,None,None], means=[0,0,0,0,None], charge=1.6e-9, sr_wakes_on=False, lr_wakes_on=False,
                            desired_beam_energies_for_the_feedback=None, desired_P0Cs_MeV=[None,None,None,None], grid_size=[32,32,32], lsc_method="slice", csr_method="1_dim", n_bin=32,
                            edited_bunch_energy_at_checkpoints_MeV=[None, None, None, None], beam_edits=True, twiss_match="auto", l0a_energy_MeV="quads", l2_match="auto",
                            daq_sextupole_offsets=True, keep_magnet_fields=True, bc20_sextupole_tune="auto", twiss_match_lattice=True,
                            n_rf_steps=100, daq_linac_quads=True, rf_amplitude="auto", rf_on_off="auto", step=None, l1_phase="auto",
                            slc_quad_correction=True):
    '''
    experiment: "BEAMPHYS" is an example.
    scan_number: DAQ scan number. "14438" is an example.
    date: the date when the scan was taken in a specific form. "/2026/20260121" is an example.
    daq_root: root folder of the FACET-II DAQ data. If None, the FACET2_DAQ_ROOT environment variable is used.
    step: load one step of a scan DAQ: every setting is the mean over the shots of that step (select_daq_step).
    None (default): the mean over all shots, with a warning if the DAQ has more than one step.
    l1_phase: the L1 phase. "auto" (default): FB_FAST_PACT of 11-1/11-2 if the DAQ records it (the phase the L1
    feedback reports, which the live model uses; SSSB_PDES stays -18.03 deg while PACT moves), else SSSB_PDES.
    "PACT", "PDES", or a number of degrees. See get_l1_phase; the value used is in tao.daq_l1_phase.

    start: where the simulation starts. This 1) can affect the initial bunch energy (see "energy"), 2) determines the start for the energy_edit_on_beam and run_initialized_sim functions.
    finish: determines the finish for the energy_edit_on_beam and run_initialized_sim functions.

    filepath: Path to the FACET2-S2E repository (the folder with bmad/, beams/, setLattice_configs/, temp_beam/).
    If None, it is taken from the location of the installed package (works with "pip install -e .").

    lattice: additional lattice settings to use.

    file_ext: the beam file. Not required (default is ""). If it is "", a Gaussian bunch will be created with "moments". "moments" in this case is required!
    N_to_use_from_file: randomly choose N_to_use_from_file particles from the external bunch.
    gaussFromExternal: if True, a Gaussian bunch will be created instead of the supplied bunch, with sizes being the same as in the supplied bunch.
    alpha in this case is set to 0, and the emittance is changed accordingly.
    N_in_simple_bunch: number of particles in the created Gaussian bunch (even if created from the external file with gaussFromExternal).

    locationsToSave: Usually, tao saves the bunch to RAM (I believe). The beam will be saved to the disk at the locationsToSave entries.
    Note that it will give an error if Tao does not save a provided location to RAM. To add the location to RAM, go to the quickstart -> initializeTao -> edit the "set beam add_saved_at" lines.

    csrTF, lscTF, sr_wakes_on, lr_wakes_on: bool settings for the collective effects. Work separately.
    grid_size: the grid size used by SC or CSR if they are 3d.
    lsc_method: off, fft_3d or slice.
    csr_method: off, steady_state_3d or 1_dim.
    n_bin: number of longitudinal slices in the slice/1_dim methods.

    energy: initial energy of the bunch in MeV (if positive number).
    Set energy=-1 to use the energy from the beam file, or energy=None to use the energy from the lattice / experiment (if experiment and scan_number are provided).

    moments: list of 6 numbers, the RMS sizes of the bunch in x, xp, y, yp, z, pz (in meters, radians, meters, radians, meters, MeV/c).
    Set a moment to -1 to keep the same as in the input file (applicable to each number). Default is -1 for all.

    means: list of 5 numbers, the means of the bunch in x, xp, y, yp, z (in meters, radians, meters, radians, meters).
    Set a mean to -1 to keep the same as in the input file (applicable to each number). Default is [0,0,0,0,-1] (I needed a centered bunch. Change this if needed).
    z and t are set to 0 in the set_beam() by default.
    
    desired_P0Cs_MeV: This settings allows using different cavity energies (from 125, 335, 4500, and 10000) while preserving the linac geometry.
    For example, setting it to [124, None, None, None], will adjust the injector and L1 cavities to have [124, 335, 4500, 10000] MeV. This will result in a non-zero <x> inside of the dogleg.

    energy_edit_on_beam: The beam feedback. If collective effects slow the bunch down, the cavity voltages will be adjusted to match the desired_beam_energies_for_the_feedback.
    In the injector only L0B is scaled, and the beam keeps its energy at "start" (set by "energy"; energy=-1 keeps the energy of the beam file).
    desired_beam_energies_for_the_feedback: <pz> in eV that you would like to see before the dogleg, bc11, bc14, and bc20 (see the energy_edit_on_beam function).

    correctors_coef: what corrector strength to use from the DAQ database. -1/10 for the experimental values; 0 to turn them off.
    correctors_from_beg: if True, all DAQ saved correctors will be used. If False, correctors will be enabled from BX0FBEG.

    edit_only_energy_from_exp: if true, the quadrupoles, sextupoles, dipoles, and correctors will not be loaded from the DAQ database.

    tune_dipoles: if True, the dipole fields are adjusted using DB_FIELD to the corresponding angle and rho from the .tao lattice at some energies:
    Will tune to the DAQ values (it saves energy) if experiment and scan_number are provided, and to the default [125, 335, 4500, 10000] otherwise.
    tune_dipoles_to_125_335_4500_10000_MeV: if True, the dipole magnetic fields are set to [125, 335, 4500, 10000] even if the DAQ is provided.
    If False, the dipole fields are not adjusted and follow the lattice energy, as with initializeTao() and trackBeam().

    twiss_match, twiss_match_lattice: match the transverse Twiss of the beam at "start", and set the lattice Twiss
    (tao.ele_twiss, plots; not used by tracking) to the same targets. Case tables: docs/twiss_matching.md.
    twiss_match: "auto" (default): "golden" if the DAQ settings are loaded, the beam is from a file (file_ext) and
    "start" is upstream of PR10571; False otherwise. "golden": the Twiss at "start" that the loaded optics map onto
    the golden injector match at PR10571 (golden_twiss_targets). True: the lattice Twiss at "start". A dict
    {"beta_x", "alpha_x", "beta_y", "alpha_y"} (m, rad): these values. False: no matching.
    twiss_match_lattice: True (default): a beam match also sets the lattice Twiss at "start" (set_lattice_twiss,
    which switches the fixers off). It matters only for a dict: otherwise the lattice's own Twiss (fixer_mrk0f) are
    already those of a golden-matched beam.
    n_rf_steps: RF steps per structure for the cavities of L1-L3 (see initializeTao; L0 keeps the lattice's 5000), 100
    by default (converged for E320_17418 up to BEGBC20); None keeps the lattice's 1000/5000 everywhere, which makes a
    DAQ load with the feedback ~8x slower.

    l0a_energy_MeV: energy at the end of L0A (L0AFEND), used only with the DAQ settings. L0B is then set to keep
    125 MeV at the dogleg (before the DAQ quads are set).
    "quads" (default): implied by the DAQ fields of QA10361/71, assuming design K1 (get_l0a_energy_from_quads);
    65-70 MeV for BEAMPHYS 14438. A number: this energy. "beam": the mean energy of the beam file (file_ext).
    None: the L0A/L0B split of the KLYS ADES values (87.5 MeV at L0AFEND for BEAMPHYS 14438): the beam is then
    rescaled to that energy and the injector quads focus it as if it had 87.5 MeV.

    daq_sextupole_offsets: apply the W-chicane sextupole mover readbacks (SIOC:SYS1:ML00:AO5x2) as sextupole offsets.
    False: sextupoles centred (strengths still from the DAQ).

    daq_linac_quads: if True (default) and the DAQ records the linac quads (extended DAQ from 2026-11:
    nonBSA_List_LINAC_QUADS = Q11401-Q19801, nonBSA_List_S14 = the BC14 quads), they are set to their BACT
    readbacks (set_daq_linac_quads; result in tao.daq_linac_quads) and l2_match="auto" does no L2 match. The BMAG of
    the golden injector Twiss at LI13BEG is then in tao.daq_linac_quads["bmag_LI13BEG"] (TEST_19587: 13.0/2.0; the
    recorded quads did not match the golden beam into L2 on 2026-05-24 either). The same DAQs record the BC14 bends,
    which then set the BC14 dipole energy (else 4500 MeV).
    slc_quad_correction: if True (default), the SLC quads Q11401-Q13901 are set to their real fields: they carry
    ~0.2 A less current than the control system displays (operations, 2026-12; slc_quad_real_field), 0.5-5 % less field.
    rf_amplitude, rf_on_off: the L2/L3 klystron amplitude ("ENLD", "AMPL") and on/off rule ("ONBEAM", "AMPL") of
    set_linac_rf_per_klystron; "auto" (default) uses ENLD and the on-beam status (ONBEAM10, else TACT) when the
    extended DAQ has them. Older DAQs: AMPL, and on = AMPL > 0.

    l2_match: "auto" (default): True if the DAQ magnets are loaded (experiment and scan_number given, and not
    edit_only_energy_from_exp) and the DAQ does not record the linac quads (see daq_linac_quads), False otherwise.
    If True, run l2_virtual_match after the DAQ settings are loaded: the quads that the DAQ does not record
    (Q11401-Q12401) are refit so that the golden injector Twiss arrive in L2 (LI13BEG) with the design Twiss.
    The DAQ L2 matching quads (QM11358/62/93) alone leave BMAG ~4.6/5.4 in L2 for BEAMPHYS 14438. A dict is passed
    to l2_virtual_match as keyword arguments. The result is stored in tao.l2_match_result.

    bc20_sextupole_tune: "auto" (default): True if the DAQ magnets are loaded and energy_edit_on_beam is True (the
    feedback gives a tracked beam), and "start" is upstream of BEGBC20; False otherwise.
    If True, the beam is tracked from "start" to BEGBC20 with the settings of this call (e.g. wakes), and the x and y
    offsets of the W-chicane sextupoles are fitted within +-2 mm to minimize the projected emittances after BC20
    (tune_bc20_sextupole_offsets with planes="xy"), as the operators tune the dispersion with the movers. The fitted
    offsets replace the DAQ mover readbacks (daq_sextupole_offsets), whose zero relative to the beam is unknown in
    both planes: with the x offsets alone, the DAQ y readbacks left 11.5 mm of vertical dispersion and eps_ny 100 um
    at the IP for E300_16599 (13 um with both planes). A dict is passed to tune_bc20_sextupole_offsets as keyword
    arguments (e.g. {"max_offset": 4e-3}; {"planes": "x"} keeps the DAQ y readbacks). The result is stored in
    tao.bc20_tune_result.

    keep_magnet_fields: if True (default), the fields of the quads, sextupoles and correctors are fixed (Bmad
    field_master = T, see fixMagnetFields) once they are set (DAQ readbacks or lattice config, then l2_match), so that the
    later energy edits (save_dipoles, the feedback on beam) do not change them. With False, Bmad keeps K1/K2 instead,
    and the fields scale with the change of P0C: after the feedback with wakes P0C is ~1% above the beam energy at BC14
    and BC20 (the reference particle feels no wakes), so every magnet there acts ~1% too strong on the beam.
    '''
    if filepath is None:
        # src/FACET2_S2E/simulators/bmad/experiment.py -> repository root (same rule as initializeTao)
        filepath = str(Path(__file__).resolve().parents[4])
    if not os.path.isfile(f"{filepath}/bmad/models/f2_elec/tao.init"):
        raise FileNotFoundError(f'No FACET2-S2E lattice found in "{filepath}". Pass filepath="/path/to/FACET2-S2E", '
                                'or install the package with "pip install -e ." so that the repository can be found automatically.')

    tao = initializeTao(filePath = filepath, loadCustomLatticeTF=True, csrTF=csrTF, lscTF=lscTF, latticeFile=lattice, bmad_grid_size=grid_size, verbose=verbose, sr_wakes_on=sr_wakes_on, lr_wakes_on=lr_wakes_on, lsc_method=lsc_method, csr_method=csr_method, n_bin=n_bin, autoLoadActiveFile=False,
                        n_rf_steps=n_rf_steps)
    
    if isinstance(l0a_energy_MeV, str) and l0a_energy_MeV == "beam":
        if file_ext == "":
            raise ValueError('l0a_energy_MeV="beam" needs a beam file (file_ext)')
        l0a_energy_MeV = float(np.mean(ParticleGroup(file_ext + ".h5").energy))*1e-6

    dipoleEnergies_MeV = [125, 335, 4500, 10000]
    # copy the experiment data
    if experiment!="" and scan_number!="":
        ds = DATASET("", experiment, scan_number, pathfull = daq_scan_path(experiment, date, daq_root))
        select_daq_step(ds, step)
        # check if magnets data is not needed. Dogleg energy is always 125 MeV (maybe need to change to the mean of 'BEND_IN10_661_BDES' and 'BEND_IN10_751_BDES' (they are in GeV), so that the magnet strengths are actually correct)
        if edit_only_energy_from_exp:
            tao = edit_energy_tao_based_on_experiment_database(tao, ds, l0a_energy_MeV=l0a_energy_MeV,
                                                               rf_amplitude=rf_amplitude, rf_on_off=rf_on_off, l1_phase=l1_phase)
        else:
            tao = edit_tao_based_on_experiment_database(tao, ds, correctors_coef=correctors_coef, correctors_from_beg=correctors_from_beg,
                                                        l0a_energy_MeV=l0a_energy_MeV, sextupole_offsets=daq_sextupole_offsets,
                                                        linac_quads=daq_linac_quads, rf_amplitude=rf_amplitude, rf_on_off=rf_on_off,
                                                        l1_phase=l1_phase, slc_quad_correction=slc_quad_correction)
            dipoleEnergies_MeV = save_dipole_energies_from_the_DAQ_database(ds)
        tao.daq_step = step

    if tune_dipoles_to_125_335_4500_10000_MeV:
        dipoleEnergies_MeV = [125, 335, 4500, 10000]

    daq_magnets_loaded = experiment != "" and scan_number != "" and not edit_only_energy_from_exp
    if isinstance(l2_match, str) and l2_match == "auto":
        l2_match = daq_magnets_loaded and getattr(tao, "daq_linac_quads", None) is None
    if l2_match:
        tao.l2_match_result = l2_virtual_match(tao, verbose=verbose, **(l2_match if isinstance(l2_match, dict) else {}))
    elif getattr(tao, "daq_linac_quads", None) is not None:
        tao.daq_linac_quads["bmag_LI13BEG"] = b = l2_mismatch(tao)
        if max(b) > 2:
            print(f"Warning: with the recorded linac quads the golden injector Twiss arrive at LI13BEG with BMAG "
                  f"{b[0]:.2f}/{b[1]:.2f}: the beam or the optics upstream of L2 differ from the model. l2_match=True "
                  f"refits Q11401-Q12401 instead.")

    if keep_magnet_fields:
        fixMagnetFields(tao)

    fields = save_dipoles(tao, dipoleEnergies_MeV)

    # tao.cmd(f'set global lattice_calc_on = T')
    # deal with the bunch
    current_e_start = tao.ele_gen_attribs(start)["P0C"]*1e-6 if energy is None else energy
    folder = filepath + "/"
    file = folder+ "temp_beam/temp"
    if beam_edits:
        if file_ext=='':
            moments = [0 if moment is None else moment for moment in moments]
            make_simple_bunch_standalone(N = N_in_simple_bunch, meanPzMeV = current_e_start, moments=moments, save_path = file, charge=charge)
        else:
            energy_from_file = None if energy==-1 else current_e_start
            edit_bunch_parameters(file_ext, pzMeV=energy_from_file, moments=moments, means=means, charge=charge, path_to_write=file)
            if gaussFromExternal:
                P = ParticleGroup(file+".h5")
                moments = [np.std(P.x),np.std(P.xp),np.std(P.y),np.std(P.yp),np.std(P.t)*3e8,np.std(P.pz)]
                make_simple_bunch_standalone(N = N_in_simple_bunch, meanPzMeV = current_e_start, moments=moments, save_path = file)
                edit_bunch_parameters(file, pzMeV=current_e_start, moments=moments, means=means, charge=charge, path_to_write=file)
    if isinstance(twiss_match, str) and twiss_match == "auto":
        twiss_match = "golden" if (experiment != "" and scan_number != "" and file_ext != ""
                                   and _is_upstream(tao, start, GOLDEN_TWISS_PR10571["location"])) else False
    if twiss_match:
        # after the energy edit: rescaling pz changes the divergence, and with it the Twiss parameters
        if isinstance(twiss_match, str) and twiss_match == "golden":
            targets = golden_twiss_targets(tao, start)
        else:
            targets = twiss_match if isinstance(twiss_match, dict) else None
        targets = twiss_match_beam(tao, file, start, targets=targets, verbose=verbose)
        if twiss_match_lattice:
            set_lattice_twiss(tao, start, targets, verbose=verbose)
    set_beam(tao, file, numMacroParticles=None if (gaussFromExternal or file_ext=='') else N_to_use_from_file)

    # energy feedback on beam
    if energy_edit_on_beam:
        # L0B only, and the beam keeps the energy chosen with "energy" (e.g. energy=-1: the energy of the beam file)
        tao = edit_energy_based_on_beam_all(tao, start, file, verbose=verbose, desired_beam_energies=desired_beam_energies_for_the_feedback,
                                            change_only_L0B=True, change_file_pz=False,
                                            finalnumMacroParticles=N_to_use_from_file, tune_dipoles=tune_dipoles, dipole_fields=fields)

    if tune_dipoles:
        tao = treat_dipoles(tao, fields)

    if isinstance(bc20_sextupole_tune, str) and bc20_sextupole_tune == "auto":
        bc20_sextupole_tune = daq_magnets_loaded and energy_edit_on_beam and _is_upstream(tao, start, "BEGBC20")
    if bc20_sextupole_tune:
        trackBeam(tao, filepath=filepath, trackStart=start, trackEnd="BEGBC20", autoLoadActiveFile=False)
        tao.bc20_tune_result = tune_bc20_sextupole_offsets(
            tao, verbose=verbose, **{"planes": "xy", **(bc20_sextupole_tune if isinstance(bc20_sextupole_tune, dict) else {})})

    # run the sim and save the bunch
    if run:
        pre = 'temp_beam/'
        suf = 'temp'
        if locationsToSave == []:
            locationsToSave = [start, finish]
        if edited_bunch_energy_at_checkpoints_MeV!=[None, None, None, None]:
            tao = run_initialized_sim_edit_bunch_energy(tao, start, finish, edited_bunch_energy_at_checkpoints_MeV=edited_bunch_energy_at_checkpoints_MeV, pre=pre, suf=suf, locations=locationsToSave)
        elif desired_P0Cs_MeV!=[None, None, None, None]:
            tao = run_initialized_sim_edit_lattice_energy_for_dipoles(tao, locationsToSave[0], locationsToSave[-1], pre, suf, locationsToSave, desired_P0Cs_MeV=desired_P0Cs_MeV)
        else:
            tao = run_initialized_sim(tao, locationsToSave[0], locationsToSave[-1], pre, suf, locationsToSave)
    return tao


def _is_upstream(tao, ele, other):
    return tao.ele_head(ele)["ix_ele"] < tao.ele_head(other)["ix_ele"]


## Edit lattice according to experiment

### BMAD to DAQ maps

#quadrupoles
bmad_quad_to_pv_map = {
    # s10
    'QA10361': ["nonBSA_List_S10", 'QUAD_IN10_361_BDES'],
    'QA10371': ["nonBSA_List_S10", 'QUAD_IN10_371_BDES'],
    'QE10425': ["nonBSA_List_S10", 'QUAD_IN10_425_BDES'],
    'QE10441': ["nonBSA_List_S10", 'QUAD_IN10_441_BDES'],
    'QE10511': ["nonBSA_List_S10", 'QUAD_IN10_511_BDES'],
    'QE10525': ["nonBSA_List_S10", 'QUAD_IN10_525_BDES'],
    'QM10631': ["nonBSA_List_S10", 'QUAD_IN10_631_BDES'],
    'QM10651': ["nonBSA_List_S10", 'QUAD_IN10_651_BDES'],
    'QB10731': ["nonBSA_List_S10", 'QUAD_IN10_731_BDES'],
    'QM10771': ["nonBSA_List_S10", 'QUAD_IN10_771_BDES'],
    'QM10781': ["nonBSA_List_S10", 'QUAD_IN10_781_BDES'],

    # s11: readbacks (BACT). BCON is the saved configuration and can differ from the machine by 10-20% (BEAMPHYS 14438: QM11358/62/93)
    'QA11132': ["nonBSA_List_S11", 'QUAD_LI11_132_BACT'],
    'Q11201': ["nonBSA_List_S11", 'QUAD_LI11_201_BACT'],
    'QA11265': ["nonBSA_List_S11", 'QUAD_LI11_265_BACT'],
    'Q11301': ["nonBSA_List_S11", 'QUAD_LI11_301_BACT'],
    'QM11312': ["nonBSA_List_S11", 'QUAD_LI11_312_BACT'],
    'CQ11317': ["nonBSA_List_S11", 'QUAD_LI11_317_BACT'],
    'SQ11340': ["nonBSA_List_S11", 'QUAD_LI11_340_BACT'],
    'CQ11352': ["nonBSA_List_S11", 'QUAD_LI11_352_BACT'],
    'QM11358': ["nonBSA_List_S11", 'QUAD_LI11_358_BACT'],
    'QM11362': ["nonBSA_List_S11", 'QUAD_LI11_362_BACT'],
    'QM11393': ["nonBSA_List_S11", 'QUAD_LI11_393_BACT'],

    # s12 - s18
    # NOT SAVED IN DAQ?

    # s19
    # MOST ARE NOT SAVED IN DAQ?
    'Q19851': ["nonBSA_List_S19", 'QUAD_LI19_851_BACT'],
    'Q19871': ["nonBSA_List_S19", 'QUAD_LI19_871_BACT'],

    # s20
    'SQ1': ['nonBSA_List_S20Magnets', 'LI20_QUAD_2086_BACT'],
    'Q1EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2060_BACT'],
    'Q2EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2130_BACT'],
    'Q3EL_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2150_BACT'],
    'Q3EL_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2150_BACT'],
    'Q4EL_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q4EL_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q4EL_3': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q5EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2230_BACT'],
    'Q6E': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2251_BACT'],
    'Q5ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2230_BACT'],
    'Q4ER_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q4ER_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q4ER_3': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2200_BACT'],
    'Q3ER_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2150_BACT'],
    'Q3ER_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2150_BACT'],
    'Q2ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2130_BACT'],
    'Q1ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2060_BACT'],
    #'SQ2': ['nonBSA_List_S20Magnets', 'LI20_QUAD_3015_BACT'], SQ2 is not in the BMAD model. But it is usually 0 anyway.
    'Q5FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3011_BACT'],
    'Q4FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3311_BACT'],
    'Q3FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3151_BACT'],
    'Q2FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_1910_BACT'],
    'Q1FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3204_BACT'],
    'Q0FF': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3031_BACT'],
    'Q0D': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3141_BACT'],
    'Q1D': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3261_BACT'],
    'Q2D': ['nonBSA_List_S20Magnets', 'LI20_LGPS_3091_BACT']
}


bmad_quad_to_pv_map_boost = {
    # s20
    'Q1EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2061_BACT'],
    'Q2EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2131_BACT'],
    'Q3EL_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2151_BACT'],
    'Q3EL_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2151_BACT'],
    'Q4EL_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2201_BACT'],
    'Q4EL_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2201_BACT'],
    'Q4EL_3': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2201_BACT'],
    'Q5EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2231_BACT'],

    'Q5ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2262_BACT'],
    'Q4ER_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2281_BACT'],
    'Q4ER_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2281_BACT'],
    'Q4ER_3': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2281_BACT'],
    'Q3ER_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2341_BACT'],
    'Q3ER_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2341_BACT'],
    'Q2ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2371_BACT'],
    'Q1ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2441_BACT']
}


# sextupoles
bmad_sextupoles_to_pv_map = {
    'S1EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2145_BACT'],
    'S2EL': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2165_BACT'],
    'S3EL_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2195_BACT'],
    'S3EL_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2195_BACT'],
    'S3ER_2': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2275_BACT'],
    'S3ER_1': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2275_BACT'],
    'S2ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2335_BACT'],
    'S1ER': ['nonBSA_List_S20Magnets', 'LI20_LGPS_2365_BACT']
}


# sextupole offsets (in mm) (s1l, s2l, s2r, s1r)
sextupole_offsets_x_from_daq = [['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO552'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO502'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO517'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO567']]


sextupole_offsets_y_from_daq = [['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO557'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO507'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO522'],
                                ['nonBSA_List_S20Magnets', 'SIOC_SYS1_ML00_AO572']]


# reading the DAQ
def _daq_mean(database, lst, key, drop_zeros=False):
    """Mean of the finite shots of PV `key` in DAQ list `lst`; None if the list or the PV is missing or no shot is
    finite. A shot whose read failed is NaN in every PV of its list (E300_16599: 4 of 500 shots), and the extended
    DAQ (F2_DAQ_S2E, 2026-11) saves a PV it could not read as NaN (metadata.<list>.failed_PVs). Zeros can be saved as
    integers (uint8), so the values are cast to float. drop_zeros: also skip exact zeros, for BSA PVs whose missed
    samples are saved as 0 (KLYS_LI11_x1_FB_FAST_PACT: 1-3% of the shots in the 2026-11 DAQs).
    """
    d = database._data["scalars"].get(lst)
    if d is None or key not in d:
        return None
    v = np.asarray(d[key], dtype=float).ravel()
    v = v[np.isfinite(v) & ((v != 0) if drop_zeros else True)]
    return float(v.mean()) if v.size else None


def daq_steps(database):
    """The scan steps recorded in a DAQ dataset (sorted unique values of scalars["steps"]); [] if it has none."""
    steps = database._data["scalars"].get("steps")
    if steps is None:
        return []
    steps = np.asarray(steps, dtype=float).ravel()
    return sorted({int(s) for s in steps[np.isfinite(steps)]})


def select_daq_step(database, step):
    """Restrict a DAQ dataset to the shots of one scan step, in place, and return it.

    Every per-shot array of the scalar lists (BSA and non-BSA lists: one value per shot, aligned with
    scalars["steps"]) and scalars["steps"] itself keep only the shots with steps == step. Arrays of another length
    (the SCP BPM lists, the common indices) are left alone; the loader does not use them.
    step=None leaves the dataset as it is, and warns if it has more than one step: the loader then averages every
    setting over all steps, which for a scan of a phase or a magnet is a state the machine was never in
    (BEAMPHYS_19874, L2 phase scan of 30 steps: the SBST mean is -41.5 deg, the steps go -49.1 ... -34.1 deg).
    The chosen step is stored as database.daq_step.
    """
    steps = daq_steps(database)
    if step is None:
        if len(steps) > 1:
            print(f"Warning: the DAQ has {len(steps)} scan steps ({steps[0]}...{steps[-1]}) and no step was chosen: every "
                  f"setting is the mean over all of them. Pass step=<n> to load one step.")
        return database
    sc = database._data["scalars"]
    if not steps:
        raise ValueError(f"step={step}: the DAQ has no scalars['steps']")
    all_steps = np.asarray(sc["steps"], dtype=float).ravel()
    sel = all_steps == step
    if not sel.any():
        raise ValueError(f"step={step} has no shots; the DAQ has steps {steps}")
    for lst, d in sc.items():
        if not isinstance(d, dict):
            continue
        for pv, v in d.items():
            x = np.asarray(v)
            if x.ndim >= 1 and x.shape[0] == len(all_steps):
                d[pv] = x[sel]
    sc["steps"] = all_steps[sel]
    database.daq_step = step
    return database


def _daq_entry(database, entry):
    """_daq_mean for a [list, PV] entry of the maps above."""
    return _daq_mean(database, entry[0], entry[1])


def _daq_required(database, entry):
    v = _daq_entry(database, entry)
    if v is None:
        raise ValueError(f"The DAQ has no finite value of {entry[1]} ({entry[0]})")
    return v


def _warn_missing(what, names):
    if names:
        print(f"Warning: no finite DAQ value for {len(names)} {what} (lattice values kept): {names}")


# injector cavities
def get_l0a_phase(database):
    """Read the L0A phase from the DAQ database and apply the FACET phase offset.
    """
    return _daq_required(database, ["nonBSA_List_S10RF", 'KLYS_LI10_31_SFB_PDES'])-20


def get_l0a_ampl(database):
    """Read the L0A amplitude from the database and convert to Tao voltage units.
    """
    return _daq_required(database, ["nonBSA_List_S10RF", 'KLYS_LI10_31_ADES'])*2.864664e6


def get_l0b_phase(database):
    """Read the L0B phase from the database.
    """
    return _daq_required(database, ["nonBSA_List_S10RF", 'KLYS_LI10_41_SFB_PDES'])


def get_l0b_ampl(database):
    """Read the L0B amplitude from the database and convert to Tao voltage units.
    """
    return _daq_required(database, ["nonBSA_List_S10RF", 'KLYS_LI10_41_ADES'])*2.864664e6


L0A_ENERGY_QUADS = ['QA10361', 'QA10371']  # between L0A and L0B, no acceleration: they see the L0AFEND energy


def get_l0a_energy_from_quads(tao, database, quads=L0A_ENERGY_QUADS, verbose=False):
    """L0AFEND energy (MeV) implied by the DAQ fields of the quads between L0A and L0B, assuming that they are set
    to the design K1 (the fields scale with energy): p = c*(BDES/10/L)/K1_design. The dogleg quads QM10771/81 give
    125.1 MeV this way for BEAMPHYS 14438, and QA10361/71 give 65.1/69.5 MeV (the design lattice has 64 MeV).
    Returns None if the quads are off or the DAQ has no field for them.
    """
    energies = []
    for k in quads:
        v = bmad_quad_to_pv_map[k]
        ele = tao.ele_gen_attribs(k, which="design")
        bdes = _daq_entry(database, v)
        if bdes is not None and ele["K1"] != 0 and bdes != 0:
            energies.append(299792458.0*(bdes/10/ele["L"])/ele["K1"]*1e-6)
    energies = [e for e in energies if np.isfinite(e) and e > 0]
    if verbose:
        print(f"L0AFEND energy implied by {quads}: {np.round(energies, 2)} MeV")
    if not energies:
        return None
    if max(energies)/min(energies) > 1.15:
        print(f"Warning: L0AFEND energies implied by {quads} differ by more than 15%: {np.round(energies, 2)} MeV")
    return float(np.mean(energies))


def _daq_value(database, key, lists):
    """Mean of PV `key` from the first of `lists` that has a finite value of it (None if none does)."""
    for lst in lists:
        v = _daq_mean(database, lst, key)
        if v is not None:
            return v
    return None


L1_PACT_LIST = "BSA_List_S11RF"
L1_PACT_PVS = ("KLYS_LI11_11_FB_FAST_PACT", "KLYS_LI11_21_FB_FAST_PACT")


def l1_phase_from_daq(database, source="auto"):
    """(phase [deg], source used) of the L1 cavities from the DAQ; see get_l1_phase. The source is "PACT", "PDES" or
    "given" (a number was passed); the phase is None if the chosen source is not in the DAQ."""
    if not isinstance(source, str):
        return float(source), "given"
    source = source.upper()
    if source not in ("AUTO", "PACT", "PDES"):
        raise ValueError(f'l1_phase must be "auto", "PACT", "PDES" or a number of degrees, not {source!r}')
    if source in ("AUTO", "PACT"):
        pact = [v for v in (_daq_mean(database, L1_PACT_LIST, pv, drop_zeros=True) for pv in L1_PACT_PVS) if v is not None]
        if pact or source == "PACT":
            return (float(np.mean(pact)) if pact else None), "PACT"
    return _daq_value(database, 'KLYS_LI11_11_SSSB_PDES', ["nonBSA_List_LINAC_SBST", "nonBSA_List_LINAC_KLYS"]), "PDES"


def get_l1_phase(database, source="auto"):
    """Read the L1 cavity phase [deg] from the DAQ database.

    source: "PACT": the mean KLYS:LI11:11/21:FB_FAST_PACT (BSA_List_S11RF), the phase that the L1 fast feedback reports;
    "PDES": KLYS:LI11:11:SSSB_PDES (nonBSA_List_LINAC_SBST, DAQs from about June 2026, or the deprecated
    nonBSA_List_LINAC_KLYS); "auto" (default): PACT if the DAQ has it, else PDES. A number is returned as it is.
    PACT is the operating phase: the live model's own L1 phase, atan2(AO925, AO921) of SIOC:SYS1:ML02 (in
    nonBSA_List_LINAC_FB_LEM), equals it within 0.07 deg at every step of BEAMPHYS_19874 (-19.0 ... -19.6 deg) and in
    TEST_19872 (-21.9 deg), while SSSB_PDES reads -18.03 deg in every 2026 DAQ (E300_16612: PACT -28.2 deg).
    Exact zeros in PACT are missed BSA samples and are skipped. Returns None if the source is not in the DAQ.
    """
    return l1_phase_from_daq(database, source)[0]


def get_l2_phase(database):
    """Read the L2 cavity phase from the database.
    """
    return _daq_required(database, ["nonBSA_List_LINAC_KLYS", 'LI14_SBST_1_PHAS'])


def get_l3_phase(database):
    """Read the L3 cavity phase from the database.
    """
    return _daq_required(database, ["nonBSA_List_LINAC_KLYS", 'LI19_SBST_1_PHAS'])


# Per-klystron L2/L3 RF (DAQs with nonBSA_List_LINAC_SBST + nonBSA_List_LINAC_L2KLYS/L3KLYS, from about June 2026)
KLYS_LISTS = {"L2": "nonBSA_List_LINAC_L2KLYS", "L3": "nonBSA_List_LINAC_L3KLYS"}
# extended DAQ (F2_DAQ_S2E, 2026-11): ENLD (and KPHR) of every L2/L3 klystron, plus PDES/PHAS/ADES/AMPL of 19-8;
# the on-beam status FCUDKLYS:LIss:k:ONBEAM10 (as matlabTNG F2_klys.m reads it); the AIDA TACT table
# (data_struct.klys_tact); the live model's per-linac RF summary (SIOC:SYS1:ML02:AO920-931)
ENLD_LIST = "nonBSA_List_LINAC_ENLD_KPHR"
ONBEAM_LIST = "nonBSA_List_LINAC_ONBEAM"
FB_LEM_LIST = "nonBSA_List_LINAC_FB_LEM"


def has_per_klystron_rf(database):
    sc = database._data["scalars"]
    return "nonBSA_List_LINAC_SBST" in sc and all(l in sc for l in KLYS_LISTS.values())


def _klys_tact(database):
    """{"KLYS:LIss:k1": accel (bool)} from the AIDA TACT table that the extended DAQ saves at the start, or None."""
    try:
        vals = database._data["klys_tact"]["start"]["data"]["values"]
        return {str(n): bool(a) for n, a in zip(np.atleast_1d(vals["name"]), np.atleast_1d(vals["accel"]))}
    except (KeyError, TypeError, IndexError):
        return None


def klystron_on_beam(database, sec, k, tact=None):
    """On-beam status of klystron sec-k: ONBEAM10 (nonBSA_List_LINAC_ONBEAM), else the "accel" column of the TACT
    table, else None (not recorded). The two agree except for 11-1 (EPICS L1 klystron), where ONBEAM10 is right.
    """
    v = _daq_mean(database, ONBEAM_LIST, f"FCUDKLYS_LI{sec}_{k}_ONBEAM10_RVAL")
    if v is not None:
        return v > 0.5
    tact = _klys_tact(database) if tact is None else tact
    return None if tact is None else tact.get(f"KLYS:LI{sec}:{k}1")


def set_linac_rf_per_klystron(tao, database, linac, energy_gain, amplitude="auto", on_off="auto"):
    """Set the L2 or L3 cavities klystron by klystron:
    - phase = LI<s>:SBST:1:PDES + LI<s>:KLYS:<n>1:PDES (set values: the SBST PHAS readbacks are not usable);
    - relative voltage: amplitude="ENLD" (no-load energy gain, the live model's choice), "AMPL" (klystron amplitude
      readback; not an energy-gain measure: V_live/AMPL is 3.2-6.1 over the L2 klystrons, MOD-6), or "auto" (ENLD if
      the DAQ has nonBSA_List_LINAC_ENLD_KPHR, else AMPL);
    - on/off: on_off="ONBEAM" (ONBEAM10, else TACT accel; the live model's rule), "AMPL" (AMPL > 0 and PHAS !=
      -10000), or "auto" (the on-beam status where it is recorded, else the AMPL rule). A klystron without an
      amplitude or phase in the DAQ is off;
    - the voltages are then scaled together to give `energy_gain` [eV] (the per-linac fudge factor).
    Differences from the F2 live model (F2_live_model/bmad.py): equal gradient per structure, not equal voltage
    (MOD-7), and 15-2/19-8 are not forced off.
    Returns {"effective_phase_deg", "off": [...], "missing": [...], "amplitude": "ENLD"|"AMPL", "on_off": {...}}.
    """
    if amplitude == "auto":
        amplitude = "ENLD" if ENLD_LIST in database._data["scalars"] else "AMPL"
    klys = {}
    for n in map(str, matchStringWrapper(tao, linac)):
        m = re.match(r"K(\d\d)_(\d)", n)
        klys.setdefault((int(m.group(1)), int(m.group(2))), []).append(n)
    lists = [KLYS_LISTS[linac], ENLD_LIST]          # 19-8 is only in the ENLD list
    tact = _klys_tact(database)
    off, missing, rule = [], [], {}
    for (sec, k), cavs in sorted(klys.items()):
        name = f"{sec}-{k}"
        sbst = _daq_value(database, f"LI{sec}_SBST_1_PDES", ["nonBSA_List_LINAC_SBST"])
        pdes = _daq_value(database, f"LI{sec}_KLYS_{k}1_PDES", lists)
        ampl = _daq_value(database, f"LI{sec}_KLYS_{k}1_{amplitude}", [ENLD_LIST] if amplitude == "ENLD" else lists)
        if None in (sbst, pdes, ampl):
            missing.append(name); on = False
        else:
            beam = klystron_on_beam(database, sec, k, tact) if on_off in ("auto", "ONBEAM") else None
            if beam is not None:
                on, rule[name] = beam and ampl > 0, "ONBEAM"
            elif on_off == "ONBEAM":
                on, rule[name] = False, "not recorded"
            else:
                a = _daq_value(database, f"LI{sec}_KLYS_{k}1_AMPL", lists)
                phas = _daq_value(database, f"LI{sec}_KLYS_{k}1_PHAS", lists)
                on, rule[name] = (a is not None and a > 0 and ampl > 0 and (phas is None or phas > -9999)), "AMPL"
            if not on: off.append(name)
        phase = (sbst + pdes) if on else 0.0
        length = sum(tao.ele_gen_attribs(c)["L"] for c in cavs)
        for c in cavs:
            tao.cmd(f"set ele {c} PHI0 = {phase/360.}")
            tao.cmd(f"set ele {c} GRADIENT = {ampl*1e6/length if on else 0.0}")
    names = list(map(str, matchStringWrapper(tao, linac)))
    gain = getEnergyChangeFromElements(tao, names)
    if not gain > 0:
        raise ValueError(f"No {linac} klystron is on with the DAQ RF values (off: {off}, no DAQ data: {missing})")
    scale = energy_gain/gain
    z = 0
    for c in names:
        g = tao.ele_gen_attribs(c)["GRADIENT"]*scale
        tao.cmd(f"set ele {c} GRADIENT = {g}")
        z += g*tao.ele_gen_attribs(c)["L"]*np.exp(2j*np.pi*tao.ele_gen_attribs(c)["PHI0"])
    if missing:
        print(f"Warning: no DAQ RF data for {linac} klystrons {missing}; they are set off")
    rules = sorted(set(rule.values()))
    return {"effective_phase_deg": float(np.rad2deg(np.angle(z))), "off": off, "missing": missing,
            "amplitude": amplitude, "on_off": rules[0] if len(rules) == 1 else rule}


def live_model_rf(database):
    """The F2 live model's per-linac RF summary when the DAQ recorded it (nonBSA_List_LINAC_FB_LEM), else None:
    {linac: {"ampl_MeV": sum ENLD cos(phi), "chirp_MeV": sum ENLD sin(phi), "fudge": design gain / ampl,
    "phase_deg": atan2(chirp, ampl)}} from SIOC:SYS1:ML02:AO920-923 / AO924-927 / AO928-931 (L0..L3; the live
    model fakes L0 and L1). The fudge is the calibration that the live model needs to reach the design energy
    gain with the recorded phases.
    """
    out = {}
    for i, L in enumerate(("L0", "L1", "L2", "L3")):
        a, c, f = (_daq_mean(database, FB_LEM_LIST, f"SIOC_SYS1_ML02_AO{n}") for n in (920 + i, 924 + i, 928 + i))
        if None not in (a, c, f):
            out[L] = {"ampl_MeV": a, "chirp_MeV": c, "fudge": f, "phase_deg": float(np.degrees(np.arctan2(c, a)))}
    return out or None


def check_live_model_rf(daq_rf, live, max_fudge_ratio_change=0.10):
    """Compare the loaded L2/L3 RF with the live model's (live_model_rf) and warn when the live model's L2 and L3
    fudges differ by more than max_fudge_ratio_change: the recorded L2 phases then do not give the L2 energy gain
    with the L3 calibration, so the beam's L2 phase is probably not the recorded one (2026-05-24: L2/L3 fudge
    1.122/1.115 at 14:21, 1.409/1.130 at 20:26 after the L2 knob went from -48 to -60 deg).
    Returns {"phase_difference_deg": {linac: ours - live}, "fudge_ratio_L2_L3": r}.
    """
    out = {"phase_difference_deg": {L: daq_rf[L]["effective_phase_deg"] - live[L]["phase_deg"]
                                    for L in ("L2", "L3") if L in live and L in daq_rf}}
    if "L2" in live and "L3" in live:
        r = live["L2"]["fudge"]/live["L3"]["fudge"]
        out["fudge_ratio_L2_L3"] = r
        if abs(r - 1) > max_fudge_ratio_change:
            print(f"Warning: the live model needs an L2 fudge of {live['L2']['fudge']:.3f} against "
                  f"{live['L3']['fudge']:.3f} in L3. With the L3 calibration the recorded L2 phases "
                  f"(effective {live['L2']['phase_deg']:.1f} deg) do not give the L2 energy gain, so the beam's L2 "
                  f"phase is probably not the recorded one.")
    return out


# L3
bmad_cavity_to_pv_map = {
    'K19_8A1': ['nonBSA_List_S20Magnets', 'LI19_KLYS_81_ADES'],
    'K19_8A2': ['nonBSA_List_S20Magnets', 'LI19_KLYS_81_ADES'],
    'K19_8A3': ['nonBSA_List_S20Magnets', 'LI19_KLYS_81_ADES']
}


bmad_corrector_to_pv_map_before_dogleg = {
    # Correctors before L0AFEND
    'YC10122': ["nonBSA_List_S10", 'YCOR_IN10_122_BDES'],
    'XC10121': ["nonBSA_List_S10", 'XCOR_IN10_121_BDES'],
    'XC10221': ["nonBSA_List_S10", 'XCOR_IN10_221_BDES'],
    'YC10222': ["nonBSA_List_S10", 'YCOR_IN10_222_BDES'],
    'YC10312': ["nonBSA_List_S10", 'YCOR_IN10_312_BDES'],
    'XC10311': ["nonBSA_List_S10", 'XCOR_IN10_311_BDES'],
    
    # Correctors after L0AFEND
    'YC10382': ["nonBSA_List_S10", 'YCOR_IN10_382_BDES'],
    'XC10381': ["nonBSA_List_S10", 'XCOR_IN10_381_BDES'],
    'YC10412': ["nonBSA_List_S10", 'YCOR_IN10_412_BDES'],
    'XC10411': ["nonBSA_List_S10", 'XCOR_IN10_411_BDES'],
    'YC10492': ["nonBSA_List_S10", 'YCOR_IN10_492_BDES'],
    'XC10491': ["nonBSA_List_S10", 'XCOR_IN10_491_BDES'],
    'XC10521': ["nonBSA_List_S10", 'XCOR_IN10_521_BDES'],
    'YC10522': ["nonBSA_List_S10", 'YCOR_IN10_522_BDES'],
    'XC10641': ["nonBSA_List_S10", 'XCOR_IN10_641_BDES'],
    'YC10642': ["nonBSA_List_S10", 'YCOR_IN10_642_BDES'],
}


bmad_corrector_to_pv_map = {    
    # Correctors after the dogleg beginning
    'XC10721': ["nonBSA_List_S10", 'XCOR_IN10_721_BDES'],
    'YC10722': ["nonBSA_List_S10", 'YCOR_IN10_722_BDES'],
    'XC10761': ["nonBSA_List_S10", 'XCOR_IN10_761_BDES'],
    'YC10762': ["nonBSA_List_S10", 'YCOR_IN10_762_BDES'],
    
    # correctors in sector 11
    'YC11105': ["nonBSA_List_S11", 'YCOR_LI11_105_BACT'],
    'XC11104': ["nonBSA_List_S11", 'XCOR_LI11_104_BACT'],
    'YC11141': ["nonBSA_List_S11", 'YCOR_LI11_141_BACT'],
    'XC11140': ["nonBSA_List_S11", 'XCOR_LI11_140_BACT'],
    'XC11202': ["nonBSA_List_S11", 'XCOR_LI11_202_BACT'],
    'YC11203': ["nonBSA_List_S11", 'YCOR_LI11_203_BACT'],
    'YC11273': ["nonBSA_List_S11", 'YCOR_LI11_273_BACT'],
    'XC11272': ["nonBSA_List_S11", 'XCOR_LI11_272_BACT'],
    'YC11305': ["nonBSA_List_S11", 'YCOR_LI11_305_BACT'],
    'XC11304': ["nonBSA_List_S11", 'XCOR_LI11_304_BACT'],
    'YC11321': ["nonBSA_List_S11", 'YCOR_LI11_321_BACT'],
    'YC11365': ["nonBSA_List_S11", 'YCOR_LI11_365_BACT'],
    'XC11398': ["nonBSA_List_S11", 'XCOR_LI11_398_BACT'],
    'YC11399': ["nonBSA_List_S11", 'YCOR_LI11_399_BACT'],
    
    # Sector 19 correctors
    'XC19202': ["nonBSA_List_S19", 'LI19_XCOR_202_BACT'],
    'XC19302': ["nonBSA_List_S19", 'LI19_XCOR_302_BACT'],
    'XC19402': ["nonBSA_List_S19", 'LI19_XCOR_402_BACT'],
    'XC19502': ["nonBSA_List_S19", 'LI19_XCOR_502_BACT'],
    'XC19602': ["nonBSA_List_S19", 'LI19_XCOR_602_BACT'],
    'XC19700': ["nonBSA_List_S19", 'LI19_XCOR_700_BACT'],
    'XC19802': ["nonBSA_List_S19", 'LI19_XCOR_802_BACT'],
    'XC19900': ["nonBSA_List_S19", 'LI19_XCOR_900_BACT'],

    'YC19203': ["nonBSA_List_S19", 'LI19_YCOR_203_BACT'],
    'YC19303': ["nonBSA_List_S19", 'LI19_YCOR_303_BACT'],
    'YC19403': ["nonBSA_List_S19", 'LI19_YCOR_403_BACT'],
    # 'YC57145': ["", ''], - not saved in DAQ
    # 'YC57146': ["", ''], - not saved in DAQ
    'YC19503': ["nonBSA_List_S19", 'LI19_YCOR_503_BACT'],
    'YC19603': ["nonBSA_List_S19", 'LI19_YCOR_603_BACT'],
    'YC19700': ["nonBSA_List_S19", 'LI19_YCOR_700_BACT'],
    'YC19803': ["nonBSA_List_S19", 'LI19_YCOR_803_BACT'],
    'YC19900': ["nonBSA_List_S19", 'LI19_YCOR_900_BACT'],

    'XC1996': ["nonBSA_List_S20Magnets", 'LI20_XCOR_1996_BACT'],

    # BC20 chicane, horizontal
    'XC1E':   ["nonBSA_List_S20Magnets", 'LI20_XCOR_2096_BACT'],
    'XC2E':   ["nonBSA_List_S20Magnets", 'LI20_XCOR_2176_BACT'],
    'XC3E':   ["nonBSA_List_S20Magnets", 'LI20_XCOR_2326_BACT'],
    'XC4E':   ["nonBSA_List_S20Magnets", 'LI20_XCOR_2396_BACT'],
    'XC2460': ["nonBSA_List_S20Magnets", 'LI20_XCOR_2460_BACT'],
    # BC20 chicane, vertical
    'YC1E':   ["nonBSA_List_S20Magnets", 'LI20_YCOR_2087_BACT'],
    'YC2181': ["nonBSA_List_S20Magnets", 'LI20_YCOR_2181_BACT'],
    'YC2E':   ["nonBSA_List_S20Magnets", 'LI20_YCOR_2227_BACT'],
    'YC3E':   ["nonBSA_List_S20Magnets", 'LI20_YCOR_2267_BACT'],
    'YC2321': ["nonBSA_List_S20Magnets", 'LI20_YCOR_2321_BACT'],
    'YCWIGE': ["nonBSA_List_S20Magnets", 'LI20_YCOR_2420_BACT'],
    # bend trims
    'XCB2LE': ["nonBSA_List_S20Magnets", 'LI20_BTRM_2111_BACT'],
    'XCB3LE': ["nonBSA_List_S20Magnets", 'LI20_BTRM_2241_BACT'],
    'XCB3RE': ["nonBSA_List_S20Magnets", 'LI20_BTRM_2261_BACT'],
    'XCB2RE': ["nonBSA_List_S20Magnets", 'LI20_BTRM_2391_BACT'],
    # final focus / spectrometer
    'XC1FF':  ["nonBSA_List_S20Magnets", 'LI20_XCOR_3026_BACT'],
    'YC1FF':  ["nonBSA_List_S20Magnets", 'LI20_YCOR_3017_BACT'],
    'YC2FF':  ["nonBSA_List_S20Magnets", 'LI20_YCOR_3057_BACT'],
    'XC3FF':  ["nonBSA_List_S20Magnets", 'LI20_XCOR_3086_BACT'],
    # XC1EX (LI20:XCOR:3276, LI20_XCOR_3276_BACT) is only in the PAX bypass line of facet2-lattice since the
    # 2026 optics, and f2_elec uses the PAX line (f2_elec_pax), so it is not in the model.
}


### Linac quads of the extended DAQ (F2_DAQ_S2E, 2026-11)
# nonBSA_List_LINAC_QUADS: the 66 SCP quads LIss:QUAD:n01 (Q11401 ... Q19801: the L2 match quads and every FODO quad),
# nonBSA_List_S14: the BC14 EPICS quads QUAD:LI14:701..901 (with the tweak quads CQ14738/CQ14866) and bends
# BEND:LI14:720..883 (GeV). No older list records any of these, which is why the loader refits Q11401-Q12401
# (l2_virtual_match) without them.
LINAC_QUAD_LISTS = ("nonBSA_List_LINAC_QUADS", "nonBSA_List_S14")
BC14_BEND_PVS = [["nonBSA_List_S14", f"BEND_LI14_{n}_BACT"] for n in (720, 796, 808, 883)]


def has_daq_linac_quads(database):
    return all(l in database._data["scalars"] for l in LINAC_QUAD_LISTS)


def daq_linac_quad_map(tao, database, readback="BACT"):
    """{Bmad quad: [list, PV]} for the quads in LINAC_QUAD_LISTS, matched through the element alias (the control
    system name in facet2-lattice FACET2e_devicenames.bmad): Q11401 -> LI11:QUAD:401 -> LI11_QUAD_401_BACT,
    CQ14738 -> QUAD:LI14:738 -> QUAD_LI14_738_BACT. readback: "BACT" or "BDES".
    """
    sc = database._data["scalars"]
    lists = [l for l in LINAC_QUAD_LISTS if l in sc]
    out = {}
    for q in map(str, tao.lat_list("quad::*", "ele.name", flags="-no_slaves")):
        key = f"{tao.ele_head(q).get('alias', '').replace(':', '_')}_{readback}"
        for lst in lists:
            if key in sc[lst]:
                out[q] = [lst, key]
    return out


### SLC quads Q11401-Q13901: the real field is below the displayed one (operations, 2026-12)
# These SLC quads carry less current than the control system shows. On the up-branch IVB polynomial of the SLC
# database (current [A] vs |integrated field| [kG]; one magnet type, IVBU), the displayed BACT and BDES are the fields
# of the readback currents IACT and IDES plus 0.244 A (LI11) or 0.183 A (LI12, LI13); LI11:QUAD:501 shows no offset
# (caget of IVBU, BACT, IACT, BDES, IDES on 2026-12-04). The real field is the one of the readback current, 0.5-5 %
# below the display (most for the weak LI11/LI12 quads; Q11401 -1.9 %). LI14-LI19 run on bulk supplies with boost
# trims (IACT is the trim), so they are not included.
SLC_QUAD_IVBU = (-0.252134, 1.90303, -0.0488697, 0.00965881, -0.00113089, 7.57252e-05, -2.66346e-06, 3.8091e-08)
SLC_QUAD_IVBU_LI11 = (-0.252134, 1.90393) + SLC_QUAD_IVBU[2:]
SLC_QUAD_CURRENT_OFFSET_A = {**{f"LI11:QUAD:{n}01": 0.244 for n in (4, 6, 7, 8, 9)}, "LI11:QUAD:501": 0.0,
                             **{f"LI1{s}:QUAD:{n}01": 0.183 for s in (2, 3) for n in range(2, 10)}}


def slc_quad_real_field(device, field_kG, offset_A=None):
    """Integrated field [kG, sign kept] of an SLC quad of SLC_QUAD_CURRENT_OFFSET_A (device = control-system name,
    e.g. "LI12:QUAD:201") at the current IVBU(|field|) - offset_A (default: its offset in SLC_QUAD_CURRENT_OFFSET_A)."""
    off = SLC_QUAD_CURRENT_OFFSET_A[device] if offset_A is None else offset_A
    p = np.polynomial.Polynomial(SLC_QUAD_IVBU_LI11 if device.startswith("LI11") else SLC_QUAD_IVBU)
    dp = p.deriv()
    b = abs(float(field_kG))
    target, x = p(b) - off, b
    for _ in range(8):                  # Newton; the polynomial is monotonic over the magnet range
        x -= (p(x) - target)/dp(x)
    return float(np.copysign(max(x, 0.0), field_kG))


def set_daq_linac_quads(tao, database, readback="BACT", max_bact_bdes_difference=(0.05, 0.5), slc_current_correction=True):
    """Set the quads of daq_linac_quad_map (except those already in bmad_quad_to_pv_map) to their DAQ readbacks
    (BACT, integrated kG; or readback="BDES"). A quad whose BACT and BDES differ by more than
    max(rel*|BDES|, abs kG) is reported and set to `readback` (TEST_19587: LI18 201-501 and the LI19 FODO quads at
    BACT 0.54 kG with BDES 24-36 kG, i.e. off; the others agree to 0.3%).
    slc_current_correction: set the SLC quads Q11401-Q13901 to their real fields (slc_quad_real_field: ~0.2 A less
    current than displayed, 0.5-5 % less field).
    Returns {"set": [quads], "missing": [quads without a finite value], "bact_vs_bdes": {quad: (BACT, BDES)},
    "slc_corrected": {quad: (displayed, real) [kG]}}.
    """
    rel, absolute = max_bact_bdes_difference
    done, missing, differ, slc = [], [], {}, {}
    tao.cmd("set global lattice_calc_on = F")          # one lattice calculation for all quads
    try:
        for q, (lst, key) in daq_linac_quad_map(tao, database, readback).items():
            if q in bmad_quad_to_pv_map:
                continue
            v = _daq_mean(database, lst, key)
            if v is None:
                missing.append(q)
                continue
            base = key[:-len(readback)]
            bact, bdes = _daq_mean(database, lst, base + "BACT"), _daq_mean(database, lst, base + "BDES")
            if bact is not None and bdes is not None and abs(bact - bdes) > max(rel*abs(bdes), absolute):
                differ[q] = (bact, bdes)
            device = base[:-1].replace("_", ":")
            if slc_current_correction and device in SLC_QUAD_CURRENT_OFFSET_A:
                slc[q] = (v, slc_quad_real_field(device, v))
                v = slc[q][1]
            setQuadkG(tao, q, v)
            done.append(q)
    finally:
        tao.cmd("set global lattice_calc_on = T")
    _warn_missing("linac quads", missing)
    if differ:
        print(f"Warning: BACT and BDES differ for {len(differ)} linac quads (set to {readback}): "
              f"{ {q: tuple(round(x, 2) for x in v) for q, v in differ.items()} }")
    return {"set": done, "missing": missing, "bact_vs_bdes": differ, "slc_corrected": slc}


### Lattice edit functions

def edit_tao_based_on_experiment_database(tao, dataset, correctors_coef=-1/10, correctors_from_beg=False, l0a_energy_MeV="quads",
                                          sextupole_offsets=True, linac_quads=True, rf_amplitude="auto", rf_on_off="auto",
                                          l1_phase="auto", slc_quad_correction=True):
    '''
    - Bend settings are disabled because setting B_FIELD in BMAD changes the positions of all downstream elements.
    - Correctors may be either all enabled (with correctors_coef != 0), enabled only from the dogleg beginning (correctors_from_beg=False), or turned off (correctors_coef=0).
    - linac_quads: if the DAQ records the linac quads (has_daq_linac_quads, extended DAQ from 2026-11), set them
      too (set_daq_linac_quads; result in tao.daq_linac_quads, else None). slc_quad_correction: the SLC quads
      Q11401-Q13901 at their real fields, ~0.2 A below the displayed current (slc_quad_real_field).
    - PVs without a finite value (failed reads) keep the lattice value, with a warning; the injector RF must exist.
    - The RF (and l1_phase, l0a_energy_MeV, rf_amplitude, rf_on_off): see edit_energy_tao_based_on_experiment_database.
    Cavities:
    - The phase set to all klystrons is the same (for a given cavity). But the EPICS databases suggest that in experiment there are two klystrons with +- large phase offset. It is disregarded here.
    - The voltage is also the same, and is tuned to match the default 125, 335, 4500, 10000 MeV.
    '''
    # Imported here (rather than at module level) to avoid a circular import with
    # simulationFunctions, which itself imports functions from this module.
    from .lattice.set_lattice import setAllWChicaneSextupolesXOffsets, setAllWChicaneSextupolesYOffsets

    # tao.cmd(f'set ele L0BF PHI0 = {l0bphase / 360.}')
    # tao.cmd(f'set ele L0BF VOLTAGE = {(61.0e6 + (mean_energy_MeV_lattice-125)*1e6) / math.cos(2*math.pi*l0bphase/360)}')

    # energies first: the quad fields below are converted to K1 at the lattice energy
    tao = edit_energy_tao_based_on_experiment_database(tao, dataset, l0a_energy_MeV=l0a_energy_MeV,
                                                       rf_amplitude=rf_amplitude, rf_on_off=rf_on_off, l1_phase=l1_phase)

    missing = []
    for k, v in bmad_quad_to_pv_map.items():
        quad_integrated_T = _daq_entry(dataset, v)
        boost = _daq_entry(dataset, bmad_quad_to_pv_map_boost[k]) if k in bmad_quad_to_pv_map_boost else 0.0
        if quad_integrated_T is None or boost is None:
            missing.append(k)
            continue
        setQuadkG(tao, k, quad_integrated_T + boost)
    tao.daq_linac_quads = (set_daq_linac_quads(tao, dataset, slc_current_correction=slc_quad_correction)
                           if linac_quads and has_daq_linac_quads(dataset) else None)

    # for k, v in bmad_bend_to_pv_map.items():
    #     bend_T = np.mean(dataset._data["scalars"][v[0]][v[1]])*tao.ele_gen_attribs(k)["ANGLE"]/tao.ele_gen_attribs(k)["L"]/0.299792458
    #     # print(f'{k} bend T from DAQ: {bend_T}')
    #     tao.cmd(f'set ele {k} B_FIELD = {bend_T}')
    #     # print(f'{k}: {tao.ele_gen_attribs(k)["B_FIELD"]}')


    for k, v in bmad_sextupoles_to_pv_map.items():
        sextupole_DAQ = _daq_entry(dataset, v)
        if sextupole_DAQ is None:
            missing.append(k)
            continue
        setSextkG(tao, k, sextupole_DAQ)

    # Offsets in m, ordered as (S1EL, S2EL, S3EL, S3ER, S2ER, S1ER). The DAQ has movers only for S1/S2 (s1l, s2l, s2r, s1r); S3 stays at 0.
    # Float arrays: an integer array would truncate the mm-scale offsets to 0. A mover without a value stays at 0.
    sextXOffsets = np.zeros(6)
    sextYOffsets = np.zeros(6)
    mover = lambda entry: (_daq_entry(dataset, entry) or 0.0)*1e-3
    for i in range(2 if sextupole_offsets else 0):
        sextXOffsets[i] = mover(sextupole_offsets_x_from_daq[i])
        sextYOffsets[i] = mover(sextupole_offsets_y_from_daq[i])
    for i in (range(1, 3) if sextupole_offsets else ()):
        # i=1 -> S1ER (s1r), i=2 -> S2ER (s2r)
        sextXOffsets[-i] = mover(sextupole_offsets_x_from_daq[-i])
        sextYOffsets[-i] = mover(sextupole_offsets_y_from_daq[-i])
    setAllWChicaneSextupolesXOffsets(tao, sextXOffsets[0], sextXOffsets[1], sextXOffsets[2], sextXOffsets[3], sextXOffsets[4], sextXOffsets[5])
    setAllWChicaneSextupolesYOffsets(tao, sextYOffsets[0], sextYOffsets[1], sextYOffsets[2], sextYOffsets[3], sextYOffsets[4], sextYOffsets[5])

    correctors = dict(bmad_corrector_to_pv_map_before_dogleg) if correctors_from_beg else {}
    correctors.update(bmad_corrector_to_pv_map)
    for k, v in correctors.items():
        kick = _daq_entry(dataset, v)
        if kick is None:
            if correctors_coef:
                missing.append(k)
            continue
        tao.cmd(f'set ele {k} BL_KICK = {kick*correctors_coef}')  # need 1/10 to transform kG-m (unit of PV) to T-m (units of BMAD)
    _warn_missing("magnets", missing)

    return tao


# bends
bmad_bend_to_pv_map = {
    # s10
    # NOT SAVED IN DAQ?
    # 'BCX10451': ["", ''],
    # 'BCX10461': ["", ''],
    # 'BCX10475': ["", ''],
    # 'BCX10481': ["", ''],
    'BX10661': ["nonBSA_List_S10", 'BEND_IN10_661_BDES'],
    'BX10751': ["nonBSA_List_S10", 'BEND_IN10_751_BDES'],
    # s11
    'BCX11314': ["nonBSA_List_S11", 'BEND_LI11_314_BACT'],
    'BCX11331': ["nonBSA_List_S11", 'BEND_LI11_331_BACT'],
    'BCX11338': ["nonBSA_List_S11", 'BEND_LI11_338_BACT'],
    'BCX11355': ["nonBSA_List_S11", 'BEND_LI11_355_BACT'],
    # s14
    # NOT SAVED IN DAQ?
    # 'BCX14720': ["", ''],
    # 'BCX14796': ["", ''],
    # 'BCX14808': ["", ''],
    # 'BCX14883': ["", ''],
    # s20
    'B1LE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_1990_BACT'],
    'WIGE1': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2420_BACT'],
    'WIGE3': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2420_BACT'],
    'B1RE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_1990_BACT'],
    'B2LE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2110_BACT'],
    'B3LE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2240_BACT'],
    'B3RE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2240_BACT'],
    'B2RE': ["nonBSA_List_S20Magnets", 'LI20_LGPS_2110_BACT'],
    'WIGE2': ["nonBSA_List_S20Magnets", 'LI20_BTRM_2420_BACT']
}


def _mean_bend_energy_GeV(dataset, entries):
    v = [x for x in (_daq_entry(dataset, e) for e in entries) if x is not None]
    return float(np.mean(v)) if v else None


def get_mean_energy_of_some_dipoles(dataset, dipoles):
    return _mean_bend_energy_GeV(dataset, [bmad_bend_to_pv_map[dipole] for dipole in dipoles])


def save_dipole_energies_from_the_DAQ_database(dataset):
    """Bend energies [MeV] of the dogleg, BC11, BC14 and BC20 from the DAQ bend readbacks (GeV). BC14
    (BEND:LI14:720..883) is in the extended DAQ only (nonBSA_List_S14); a chicane without values gets the default
    125/335/4500/10000 MeV."""
    bendEnergiesMeV = [125, 335, 4500, 10000]
    groups = [[bmad_bend_to_pv_map[d] for d in ("BX10661", "BX10751")],
              [bmad_bend_to_pv_map[d] for d in ("BCX11314", "BCX11331", "BCX11338", "BCX11355")],
              BC14_BEND_PVS,
              [bmad_bend_to_pv_map[d] for d in ("B1LE", "B1RE", "B2LE", "B3LE", "B3RE", "B2RE")]]
    for i, entries in enumerate(groups):
        e = _mean_bend_energy_GeV(dataset, entries)
        if e is not None:
            bendEnergiesMeV[i] = e*1e3
    return bendEnergiesMeV


def edit_energy_tao_based_on_experiment_database(tao, dataset, l0a_energy_MeV="quads", rf_amplitude="auto", rf_on_off="auto",
                                                l1_phase="auto"):
    '''
    Cavities:
    - L1: one phase for all cavities, from get_l1_phase(dataset, l1_phase): "auto" (default) = FB_FAST_PACT if the DAQ
      records it, else SSSB_PDES; "PACT", "PDES", or a number of degrees. The value and its source are in
      tao.daq_l1_phase.
    - L2, L3: with the per-klystron DAQ lists (has_per_klystron_rf), every klystron gets its own phase (SBST PDES +
      KLYS PDES) and relative voltage (ENLD with the extended DAQ, else AMPL; rf_amplitude), on/off from the on-beam
      status where recorded (rf_on_off), see set_linac_rf_per_klystron; the result is in tao.daq_rf. If the DAQ has
      the live model's RF summary, it is in tao.daq_rf["live_model"], compared in tao.daq_rf["live_model_check"]
      (check_live_model_rf).
      Older DAQs (nonBSA_List_LINAC_KLYS): one phase for the whole linac (LI14 / LI19 SBST PHAS), equal gradients.
    - The voltages are scaled to give the default 125, 335, 4500, 10000 MeV.
    l0a_energy_MeV: energy at L0AFEND. "quads" (default): implied by the DAQ fields of QA10361/71
    (get_l0a_energy_from_quads). A number: this energy. None: the L0A/L0B split of the KLYS ADES values
    (87.5 MeV at L0AFEND for BEAMPHYS 14438, which the injector quads do not support).
    L0B is then set to keep 125 MeV at the dogleg.
    '''
    if isinstance(l0a_energy_MeV, str) and l0a_energy_MeV == "quads":
        l0a_energy_MeV = get_l0a_energy_from_quads(tao, dataset)
        if l0a_energy_MeV is None:
            print("Warning: no DAQ fields for the L0A quads, the L0A energy is taken from the KLYS ADES split")
    l0a_phase = get_l0a_phase(dataset)
    l0a_ampl = get_l0a_ampl(dataset)
    
    l0b_phase = get_l0b_phase(dataset)
    l0b_ampl = get_l0b_ampl(dataset)

    #print([l0a_phase, l0a_ampl, l0b_phase, l0b_ampl])

    tao.cmd(f'set ele L0AF PHI0 = {l0a_phase / 360.}')
    tao.cmd(f'set ele L0AF VOLTAGE = {l0a_ampl}')
    
    tao.cmd(f'set ele L0BF PHI0 = {l0b_phase / 360.}')
    tao.cmd(f'set ele L0BF VOLTAGE = {l0b_ampl}')

    edited_energy_dogleg_MeV = 125
    current_e_start = tao.ele_gen_attribs('BEGINNING')["P0C"]
    current_e_dogleg = tao.ele_gen_attribs('BX10661')["P0C"]
    coef_e = 1 + 1e6*(edited_energy_dogleg_MeV - current_e_dogleg*1e-6)/(current_e_dogleg-current_e_start)
    tao.cmd(f'set ele L0AF VOLTAGE = {l0a_ampl*coef_e}')
    tao.cmd(f'set ele L0BF VOLTAGE = {l0b_ampl*coef_e}')

    if l0a_energy_MeV is not None:
        # L0A to give l0a_energy_MeV at L0AFEND, then L0B to keep the dogleg energy
        e0 = tao.ele_gen_attribs('BEGINNING')["P0C"]
        ea = tao.ele_gen_attribs('L0AFEND')["P0C"]
        tao.cmd(f'set ele L0AF VOLTAGE = {tao.ele_gen_attribs("L0AF")["VOLTAGE"]*(l0a_energy_MeV*1e6 - e0)/(ea - e0)}')
        ea = tao.ele_gen_attribs('L0AFEND')["P0C"]
        eb = tao.ele_gen_attribs('BX10661')["P0C"]
        tao.cmd(f'set ele L0BF VOLTAGE = {tao.ele_gen_attribs("L0BF")["VOLTAGE"]*(edited_energy_dogleg_MeV*1e6 - ea)/(eb - ea)}')

    phase, source = l1_phase_from_daq(dataset, l1_phase)
    if phase is None:
        raise ValueError(f"The DAQ has no L1 phase ({'KLYS_LI11_x1_FB_FAST_PACT' if source == 'PACT' else 'KLYS_LI11_11_SSSB_PDES'}); "
                         "pass l1_phase=<degrees>")
    tao.daq_l1_phase = {"phase_deg": phase, "source": source,
                        "SSSB_PDES": l1_phase_from_daq(dataset, "PDES")[0], "FB_FAST_PACT": l1_phase_from_daq(dataset, "PACT")[0]}
    setLinacPhase(tao, "L1", phase)
    setLinacGradientAuto(tao, "L1", (335-125)*1e6)
    gains = {"L2": (4500-335)*1e6, "L3": (10000-4500)*1e6}
    if has_per_klystron_rf(dataset):
        tao.daq_rf = {L: set_linac_rf_per_klystron(tao, dataset, L, gains[L], amplitude=rf_amplitude, on_off=rf_on_off)
                      for L in ("L2", "L3")}
        live = live_model_rf(dataset)
        if live is not None:
            tao.daq_rf["live_model"] = live
            tao.daq_rf["live_model_check"] = check_live_model_rf(tao.daq_rf, live)
    else:
        tao.daq_rf = None
        for L, get_phase in (("L2", get_l2_phase), ("L3", get_l3_phase)):
            setLinacPhase(tao, L, get_phase(dataset))
            setLinacGradientAuto(tao, L, gains[L])
    
    return tao
