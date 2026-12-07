"""
Tests with a real Tao for the Bmad workflow functions: lattice queries, energy tuning and dipoles,
tracking runs, DAQ-database lattice edits (with a fake DATASET) and get_tao_from_experiment.

Every test works in a temporary copy of the repository layout (bmad/ and setLattice_configs/ are
symlinked, beams/ and temp_beam/ are real folders), so nothing is written into the repository.
pytao keeps one global Tao state, so each test initializes its own Tao (about 1 s).
Tests that take more than ~10 s (whole-linac tracking, full get_tao_from_experiment runs) are marked slow.
"""

import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from pmd_beamphysics import ParticleGroup

import FACET2_S2E as qs
from FACET2_S2E.simulators.bmad import experiment as exp
from FACET2_S2E.simulators.bmad.energy import default_bend_fields, save_dipoles, treat_dipoles
from FACET2_S2E.simulators.bmad.lattice.linac import matchStringWrapper
from FACET2_S2E.simulators.bmad.core import L0_N_RF_STEPS
from FACET2_S2E.simulators.bmad.lattice.set_lattice import setXTCAV

pytestmark = pytest.mark.requires_tao

REPO = Path(__file__).resolve().parents[2]
CONFIG = "setLattice_configs/2024-12-09_oneBunch_CSR-on_optimized.yml"
# RF steps per structure for these tests, instead of the default 100 (the lattice's 1000/5000 made the suite take
# ~55 min instead of ~5); the functions under test do not depend on the step count.
N_RF_STEPS = 10
IMPACT_BEAM = "beams/2024-12-11_Impact_OneBunch/2024-12-11_oneBunch"


@pytest.fixture(scope="module")
def s2e_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("s2e_root")
    (root / "bmad").symlink_to(REPO / "bmad")
    (root / "setLattice_configs").symlink_to(REPO / "setLattice_configs")
    (root / IMPACT_BEAM).parent.mkdir(parents=True)
    (root / f"{IMPACT_BEAM}.h5").symlink_to(REPO / f"{IMPACT_BEAM}.h5")
    (root / "temp_beam").mkdir()
    return str(root)


@pytest.fixture
def tao(s2e_root):
    return qs.initializeTao(filePath=s2e_root, loadCustomLatticeTF=True, latticeFile=CONFIG, verbose=False,
                            autoLoadActiveFile=False, csrTF=False, lscTF=False, sr_wakes_on=False, lr_wakes_on=False,
                            n_rf_steps=N_RF_STEPS)


def P0C(tao, ele):
    return tao.ele_gen_attribs(ele)["P0C"]


def gaussian_beam_file(tao, root, name="test", N=300, at="L0AFEND"):
    np.random.seed(0)
    path = f"{root}/temp_beam/{name}"
    qs.make_simple_bunch_standalone(N=N, meanPzMeV=P0C(tao, at)*1e-6, moments=[1e-4, 1e-5, 1e-4, 1e-5, 3e-4, 0],
                                    charge=1e-9, save_path=path)
    return path


def mean_pz_after_tracking(tao, beam_file, start, finish):
    qs.set_beam(tao, beam_file)
    qs.run_initialized_sim(tao, start, finish, locations=None)
    return np.mean(qs.getBeamAtElement(tao, finish, tToZ=False).pz)


class FakeDataset:
    """Stands in for Experimental_functions.DATASET: dataset._data["scalars"][list][pv] -> array of shots."""

    def __init__(self):
        self._data = {"scalars": defaultdict(lambda: defaultdict(lambda: np.array([0.0, 0.0])))}

    def set(self, entry, value):
        self._data["scalars"][entry[0]][entry[1]] = np.array([value, value])

    def get(self, entry):
        return self._data["scalars"][entry[0]][entry[1]]


def add_linac_quads(ds, tao, scale=1.0):
    """The extended-DAQ quad lists (LINAC_QUADS: SCP quads LIss:QUAD:n01; S14: QUAD:LI14:*) for every lattice quad with
    such an alias, at `scale` x the present field (BACT = BDES). Returns {quad: [list, BACT key]}."""
    out = {}
    for q in map(str, tao.lat_list("quad::*", "ele.name", flags="-no_slaves")):
        alias = tao.ele_head(q).get("alias", "")
        lst = ("nonBSA_List_LINAC_QUADS" if re.fullmatch(r"LI1\d:QUAD:\d+", alias) else
               "nonBSA_List_S14" if alias.startswith("QUAD:LI14:") else None)
        if lst is None or q in exp.bmad_quad_to_pv_map:
            continue
        key = alias.replace(":", "_")
        for rb in ("BACT", "BDES"):
            ds.set([lst, f"{key}_{rb}"], scale*qs.getQuadkG(tao, q))
        out[q] = [lst, f"{key}_BACT"]
    return out


def make_fake_dataset(tao):
    """A DAQ dataset close to the present lattice, with a few distinct, recognizable values."""
    ds = FakeDataset()
    for k, entry in exp.bmad_quad_to_pv_map.items():
        ds.set(entry, qs.getQuadkG(tao, k) - (np.mean(ds.get(exp.bmad_quad_to_pv_map_boost[k])) if k in exp.bmad_quad_to_pv_map_boost else 0))
    ds.set(exp.bmad_quad_to_pv_map["QA10361"], qs.getQuadkG(tao, "QA10361") + 0.1)
    ds.set(exp.bmad_quad_to_pv_map_boost['Q1EL'], np.mean(ds.get(exp.bmad_quad_to_pv_map_boost['Q1EL'])) + 0.5)
    for i, (k, entry) in enumerate(exp.bmad_sextupoles_to_pv_map.items()):
        ds.set(entry, qs.getSextkG(tao, k) + 1.0)
    for i in range(4):
        ds.set(exp.sextupole_offsets_x_from_daq[i], 0.1*(1 + i))     # mm: s1l, s2l, s2r, s1r
        ds.set(exp.sextupole_offsets_y_from_daq[i], -0.1*(1 + i))
    ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_31_SFB_PDES'], 20 + 360*tao.ele_gen_attribs('L0AF')['PHI0'])
    ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_31_ADES'], tao.ele_gen_attribs('L0AF')['VOLTAGE']/2.864664e6)
    ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_41_SFB_PDES'], -15.0)
    ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_41_ADES'], tao.ele_gen_attribs('L0BF')['VOLTAGE']/2.864664e6)
    ds.set(["nonBSA_List_LINAC_KLYS", 'KLYS_LI11_11_SSSB_PDES'], -20.0)
    ds.set(["nonBSA_List_LINAC_KLYS", 'LI14_SBST_1_PHAS'], -38.0)
    ds.set(["nonBSA_List_LINAC_KLYS", 'LI19_SBST_1_PHAS'], 0.0)
    ds.set(exp.bmad_corrector_to_pv_map['XC10721'], 2e-3)                # kG m
    ds.set(exp.bmad_corrector_to_pv_map_before_dogleg['XC10121'], 3e-4)
    for k, entry in exp.bmad_bend_to_pv_map.items():          # GeV
        ds.set(entry, 0.125 if k in ("BX10661", "BX10751") else 0.335 if k.startswith("BCX11") else 10.0)
    return ds


class TestLatticeQueries:
    def test_get_element_array(self, tao):
        bends = qs.get_element_array(tao, "BX0FBEG", "BX0FEND", values_to_show=["SBend"])
        assert set(bends[:, 1]) >= {"BX10661", "BX10751"}
        assert set(bends[:, 2]) == {"SBend"}
        everything = qs.get_element_array(tao, "BX0FBEG", "BX0FEND")
        assert everything[0, 1] == "BX0FBEG" and everything[-1, 1] == "BX0FEND"
        wider = qs.get_element_array(tao, "BX0FBEG", "BX0FEND", marginl=1, marginr=1)
        assert len(wider) == len(everything) + 2

    def test_get_element_array_show_and_remove(self, tao):
        shown = qs.get_element_array(tao, "BX0FBEG", "BX0FEND", values_to_show=["SBend", "Quadrupole"],
                                     values_to_remove=["Quadrupole"])
        assert set(shown[:, 2]) == {"SBend"}

    def test_get_rij_matches_tao_matrix(self, tao):
        mat6 = tao.matrix("BC11CBEG", "BC11CEND")["mat6"]
        for i, j in [(1, 1), (1, 2), (5, 6), (6, 6)]:
            assert qs.get_rij(tao, "BC11CBEG", "BC11CEND", i, j) == pytest.approx(mat6[i-1][j-1], rel=1e-5, abs=1e-12)

    def test_get_tijk_is_the_coefficient_of_delta_squared(self, tao, s2e_root):
        """z_out = R56 delta + T566 delta^2 (Bmad Taylor maps hold monomial coefficients, no 1/2)."""
        a, b = "BC11CBEG", "BC11CEND"
        p0 = P0C(tao, a)
        d = np.linspace(-0.02, 0.02, 9)
        n = len(d)
        ParticleGroup(data=dict(x=np.zeros(n), px=np.zeros(n), y=np.zeros(n), py=np.zeros(n), z=np.zeros(n),
                                t=np.zeros(n), pz=p0*(1 + d), status=np.ones(n, dtype=int), weight=np.full(n, 1e-15),
                                species='electron')).write(f"{s2e_root}/temp_beam/delta.h5")
        qs.set_beam(tao, f"{s2e_root}/temp_beam/delta", timeCenterTF=False)
        qs.run_initialized_sim(tao, a, b, locations=None)
        out = qs.getBeamAtElement(tao, b, tToZ=False)
        t = out.t[np.argsort(out.pz)]
        z = -299792458*(t - t[n//2])
        t566, r56, _ = np.polyfit(d, z, 2)
        assert qs.get_rij(tao, a, b, 5, 6) == pytest.approx(r56, rel=2e-3)
        assert qs.get_tijk(tao, a, b, 5, 6, 6) == pytest.approx(t566, rel=2e-3)
        assert qs.get_tijk(tao, a, b, 5, 6, 1) == qs.get_tijk(tao, a, b, 5, 1, 6)

    @pytest.mark.slow
    def test_second_order_bunch_length(self, tao, s2e_root):
        """Fully compressed by R56: what is left is T566 delta^2, which the 2nd-order theory must reproduce."""
        a, b = "BC11CBEG", "BC11CEND"
        p0 = P0C(tao, a)
        r56 = qs.get_rij(tao, a, b, 5, 6)
        sd = 0.01
        sz = r56*sd
        sigma = np.zeros((6, 6))
        sigma[0, 0] = sigma[2, 2] = (50e-6)**2
        sigma[1, 1] = sigma[3, 3] = (5e-6)**2
        sigma[4, 4], sigma[5, 5], sigma[4, 5] = sz**2, (sd*p0)**2, -sz*sd*p0   # delta = -z/R56
        sigma[5, 4] = sigma[4, 5]
        np.random.seed(1)
        qs.make_bunch(3000, sigma, [0, 0, 0, 0, 0, p0], save_path=f"{s2e_root}/temp_beam/chirped")
        size_sim, size_2nd = qs.make_comparison_dz_2nd_order(tao, beam_file=f"{s2e_root}/temp_beam/chirped", start=a, finish=b)
        _, size_1st = qs.make_comparison_dz_2nd_order(tao, beam_file=f"{s2e_root}/temp_beam/chirped", start=a, finish=b,
                                                      second_order=False)
        t566 = qs.get_tijk(tao, a, b, 5, 6, 6)
        assert size_sim == pytest.approx(abs(t566)*np.sqrt(2)*sd**2, rel=0.15)
        assert size_2nd == pytest.approx(size_sim, rel=0.05)
        assert size_1st < 0.2*size_sim


class TestMagnets:
    def test_sextupole_offsets(self, tao):
        qs.setAllWChicaneSextupolesXOffsets(tao, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3)
        qs.setAllWChicaneSextupolesYOffsets(tao, -1e-3, -2e-3, -3e-3, -4e-3, -5e-3, -6e-3)
        expected = {"S1EL": 1e-3, "S2EL": 2e-3, "S3EL_1": 3e-3, "S3EL_2": 3e-3, "S3ER_1": 4e-3, "S3ER_2": 4e-3,
                    "S2ER": 5e-3, "S1ER": 6e-3}
        for ele, dx in expected.items():
            assert tao.ele_gen_attribs(ele)["X_OFFSET"] == pytest.approx(dx), ele
            assert tao.ele_gen_attribs(ele)["Y_OFFSET"] == pytest.approx(-dx), ele

    def test_fix_magnet_fields(self, tao):
        """After fixMagnetFields an energy change keeps the fields (K follows P0C); by default Bmad keeps K instead."""
        def state():
            return (qs.getQuadkG(tao, "Q1FF"), qs.getSextkG(tao, "S1EL"), tao.ele_gen_attribs("Q1FF")["K1"], P0C(tao, "Q1FF"))
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[125, 335, 4500, 10000])
        b0, s0, k0, p0 = state()
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[125, 335, 4500, 9800])
        b1, _, k1, p1 = state()
        assert k1 == pytest.approx(k0, rel=1e-9) and b1 == pytest.approx(b0*p1/p0, rel=1e-9)   # default: K kept
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[125, 335, 4500, 10000])
        qs.fixMagnetFields(tao)
        b0, s0, k0, p0 = state()
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[125, 335, 4500, 9800])
        b2, s2, k2, p2 = state()
        assert p2/p0 == pytest.approx(0.98, rel=1e-3)
        assert b2 == pytest.approx(b0, rel=1e-9) and s2 == pytest.approx(s0, rel=1e-9)
        assert k2 == pytest.approx(k0*p0/p2, rel=1e-9)
        tao.cmd("set ele Q1FF K1 = -0.5")          # K can still be set: the field follows
        assert qs.getQuadkG(tao, "Q1FF") == pytest.approx(b2*(-0.5)/k2, rel=1e-9)

    def test_collective_effect_settings(self, tao):
        qs.applyBMADCollectiveEffectSettings(tao, csrTF=True, lscTF=False, bmad_grid_size=[16, 16, 32],
                                             sr_wakes_on=True, lr_wakes_on=False, verbose=False, n_bin=40)
        com = tao.bmad_com()
        assert com["csr_and_space_charge_on"] and com["sr_wakes_on"] and not com["lr_wakes_on"]
        sc = tao.space_charge_com()
        assert list(sc["space_charge_mesh_size"]) == [16, 16, 32]
        assert sc["n_bin"] == 40
        qs.applyBMADCollectiveEffectSettings(tao, verbose=False, sr_wakes_on=False, lr_wakes_on=False)
        assert not tao.bmad_com()["csr_and_space_charge_on"]


class TestEnergy:
    def test_tune_to_P0Cs(self, tao):
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[124, 340, None, 9900])
        # one-step linear rescaling of the cavities: a few ppm off
        assert P0C(tao, "BX0FBEG") == pytest.approx(124e6, rel=1e-4)
        assert P0C(tao, "BC11CBEG") == pytest.approx(340e6, rel=1e-4)
        assert P0C(tao, "ENDL2F") == pytest.approx(4500e6, rel=1e-4)
        assert P0C(tao, "ENDL3F_2") == pytest.approx(9900e6, rel=1e-4)

    def test_tune_to_P0Cs_only_L0B(self, tao):
        l0a = tao.ele_gen_attribs("L0AF")["VOLTAGE"]
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[124, 335, 4500, 10000], change_only_L0B=True)
        assert tao.ele_gen_attribs("L0AF")["VOLTAGE"] == l0a
        assert P0C(tao, "BX0FBEG") == pytest.approx(124e6, rel=1e-4)

    @pytest.mark.slow
    def test_save_and_treat_dipoles(self, tao):
        p0c_before = P0C(tao, "BX0FBEG")
        fields = save_dipoles(tao, [125, 335, 4500, 10000])
        for name, value in default_bend_fields.items():
            key = name if name in fields else name + "#1"   # split bends are saved per slice (B2LE#1, B2LE#2)
            assert fields[key] == pytest.approx(value, rel=1e-3), name   # the stored table is the nominal one
        assert P0C(tao, "BX0FBEG") == pytest.approx(p0c_before, rel=1e-4)  # energies restored
        qs.tune_to_P0Cs(tao, desired_P0Cs_MeV=[120, 320, 4400, 9800])
        field = lambda name: tao.ele_gen_attribs(name)["B_FIELD"] + tao.ele_gen_attribs(name)["DB_FIELD"]
        assert abs(field("BX10661")/fields["BX10661"] - 1) > 0.02       # bends followed the lower energy
        treat_dipoles(tao, fields)
        for name in ("BX10661", "BCX11314", "BCX14720", "B1LE"):
            assert field(name) == pytest.approx(fields[name], rel=1e-9), name


class TestRuns:
    def test_set_beam_and_run(self, tao, s2e_root):
        qs.set_beam(tao, f"{s2e_root}/{IMPACT_BEAM}", numMacroParticles=300)
        e = ParticleGroup(f"{s2e_root}/{IMPACT_BEAM}_e.h5")
        assert len(e) == 300 and np.all(e.z == 0) and np.mean(e.t) == pytest.approx(0, abs=1e-20)
        qs.run_initialized_sim(tao, "L0AFEND", "BX0FBEG")
        for loc in ("L0AFEND", "BX0FBEG"):
            assert os.path.exists(f"{s2e_root}/temp_beam/{loc}temp.h5")
        start = ParticleGroup(f"{s2e_root}/temp_beam/L0AFENDtemp.h5")
        out = ParticleGroup(f"{s2e_root}/temp_beam/BX0FBEGtemp.h5")
        assert len(out) == 300
        # the raw IMPACT beam is not at the lattice energy (get_tao_from_experiment rescales it); compare the gain
        gain = P0C(tao, "BX0FBEG") - P0C(tao, "L0AFEND")
        assert np.mean(out.pz) - np.mean(start.pz) == pytest.approx(gain, rel=0.02)

    def test_more_particles_than_in_file(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root, N=100)
        qs.set_beam(tao, f, numMacroParticles=5e4)
        assert len(ParticleGroup(f + "_e.h5")) == 100

    def test_edit_energy_based_on_beam_inj(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root)
        mean_pz_after_tracking(tao, f, "L0AFEND", "BX0FBEG")
        qs.edit_energy_based_on_beam_inj(tao, desiredPzMeV=124, change_only_L0B=True)
        assert mean_pz_after_tracking(tao, f, "L0AFEND", "BX0FBEG") == pytest.approx(124e6, rel=1e-4)

    def test_edit_energy_based_on_beam_L1(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root)
        mean_pz_after_tracking(tao, f, "L0AFEND", "BC11CBEG")
        qs.edit_energy_based_on_beam_L1(tao, desiredPzMeV=330)
        assert mean_pz_after_tracking(tao, f, "L0AFEND", "BC11CBEG") == pytest.approx(330e6, rel=1e-4)


class TestExperimentDatabase:
    def test_daq_scan_path(self, monkeypatch):
        monkeypatch.delenv("FACET2_DAQ_ROOT", raising=False)
        with pytest.raises(ValueError, match="FACET2_DAQ_ROOT"):
            exp.daq_scan_path("BEAMPHYS", "/2026/20260121")
        assert exp.daq_scan_path("BEAMPHYS", "/2026/20260121", daq_root="/daq") == "/daq/BEAMPHYS/2026/20260121"
        monkeypatch.setenv("FACET2_DAQ_ROOT", "/env/daq")
        assert exp.daq_scan_path("BEAMPHYS", "/2026/20260121") == "/env/daq/BEAMPHYS/2026/20260121"
        assert exp.daq_scan_path("BEAMPHYS", "/2026/20260121", daq_root="/daq") == "/daq/BEAMPHYS/2026/20260121"

    def test_cavity_getters(self):
        ds = FakeDataset()
        ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_31_SFB_PDES'], 5.0)
        ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_31_ADES'], 2.0)
        ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_41_SFB_PDES'], -15.0)
        ds.set(["nonBSA_List_S10RF", 'KLYS_LI10_41_ADES'], 3.0)
        assert qs.get_l0a_phase(ds) == pytest.approx(-15.0)          # FACET phase offset of -20 deg
        assert qs.get_l0a_ampl(ds) == pytest.approx(2*2.864664e6)
        assert qs.get_l0b_phase(ds) == pytest.approx(-15.0)
        assert qs.get_l0b_ampl(ds) == pytest.approx(3*2.864664e6)

    def test_dipole_energies(self, tao):
        assert exp.save_dipole_energies_from_the_DAQ_database(make_fake_dataset(tao)) == \
            pytest.approx([125, 335, 4500, 10000])

    def test_edit_energy(self, tao):
        qs.edit_energy_tao_based_on_experiment_database(tao, make_fake_dataset(tao))
        assert 360*tao.ele_gen_attribs("L0BF")["PHI0"] == pytest.approx(-15.0)
        for ele, e in (("BX10661", 125e6), ("BC11CBEG", 335e6), ("ENDL2F", 4500e6), ("ENDL3F_2", 10000e6)):
            assert P0C(tao, ele) == pytest.approx(e, rel=1e-4), ele

    def test_edit_lattice(self, tao):
        ds = make_fake_dataset(tao)
        quads = {k: qs.getQuadkG(tao, k) for k in exp.bmad_quad_to_pv_map}
        xc_before = tao.ele_gen_attribs("XC10121")["BL_KICK"]
        qs.edit_tao_based_on_experiment_database(tao, ds, correctors_coef=-0.1)
        assert qs.getQuadkG(tao, "QA10361") == pytest.approx(quads["QA10361"] + 0.1, abs=1e-6)
        assert qs.getQuadkG(tao, "Q1EL") == pytest.approx(quads["Q1EL"] + 0.5, abs=1e-6)   # base + boost PV
        assert qs.getQuadkG(tao, "QE10425") == pytest.approx(quads["QE10425"], abs=1e-6)
        for k, entry in exp.bmad_sextupoles_to_pv_map.items():
            assert qs.getSextkG(tao, k) == pytest.approx(np.mean(ds.get(entry)), abs=1e-6), k
        # movers in mm -> m; S3 has no mover
        for ele, dx in (("S1EL", 1e-4), ("S2EL", 2e-4), ("S2ER", 3e-4), ("S1ER", 4e-4), ("S3EL_1", 0), ("S3ER_2", 0)):
            assert tao.ele_gen_attribs(ele)["X_OFFSET"] == pytest.approx(dx), ele
            assert tao.ele_gen_attribs(ele)["Y_OFFSET"] == pytest.approx(-dx), ele
        assert tao.ele_gen_attribs("XC10721")["BL_KICK"] == pytest.approx(-2e-4)       # kG m -> T m
        assert tao.ele_gen_attribs("XC10121")["BL_KICK"] == xc_before        # before the dogleg: off by default

    def test_l0a_energy_without_quad_fields(self, tao, capsys):
        """An RF-only DAQ (no QA10361/71 fields, or only NaN shots): the L0A energy comes from the KLYS ADES split."""
        ds = make_fake_dataset(tao)
        (lst_a, key_a), (lst_b, key_b) = (exp.bmad_quad_to_pv_map[q] for q in exp.L0A_ENERGY_QUADS)
        only_b = exp.get_l0a_energy_from_quads(tao, ds, quads=exp.L0A_ENERGY_QUADS[1:])
        ds._data["scalars"][lst_a].pop(key_a)
        assert exp.get_l0a_energy_from_quads(tao, ds) == pytest.approx(only_b)     # the other quad alone
        ds._data["scalars"][lst_b][key_b] = np.array([np.nan, np.nan])
        assert exp.get_l0a_energy_from_quads(tao, ds) is None
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        assert "no DAQ fields for the L0A quads" in capsys.readouterr().out
        l0a_split = P0C(tao, "L0AFEND")
        qs.edit_energy_tao_based_on_experiment_database(tao, ds, l0a_energy_MeV=None)
        assert P0C(tao, "L0AFEND") == pytest.approx(l0a_split, rel=1e-9)
        assert P0C(tao, "BX10661") == pytest.approx(125e6, rel=1e-4)

    def test_correctors_from_beginning(self, tao):
        qs.edit_tao_based_on_experiment_database(tao, make_fake_dataset(tao), correctors_coef=-0.1, correctors_from_beg=True)
        assert tao.ele_gen_attribs("XC10121")["BL_KICK"] == pytest.approx(-3e-5)


class TestPerKlystronRF:
    def per_klystron_dataset(self, tao):
        """Fake DAQ with the June-2026 lists: SBST PDES per sector, klystron PDES/PHAS/AMPL."""
        ds = make_fake_dataset(tao)
        for sec in range(11, 20):
            ds.set(["nonBSA_List_LINAC_SBST", f"LI{sec}_SBST_1_PDES"], -50.0 if 12 <= sec <= 14 else 0.0)
            lst = "nonBSA_List_LINAC_L2KLYS" if sec < 15 else "nonBSA_List_LINAC_L3KLYS"
            for k in range(1, 9):
                ds.set([lst, f"LI{sec}_KLYS_{k}1_PDES"], 0.0)
                ds.set([lst, f"LI{sec}_KLYS_{k}1_PHAS"], 0.0)
                ds.set([lst, f"LI{sec}_KLYS_{k}1_AMPL"], 60.0)
        ds.set(["nonBSA_List_LINAC_SBST", "KLYS_LI11_11_SSSB_PDES"], -18.0)
        ds.set(["nonBSA_List_LINAC_L2KLYS", "LI12_KLYS_31_AMPL"], 0.0)          # off
        ds.set(["nonBSA_List_LINAC_L2KLYS", "LI13_KLYS_21_AMPL"], 120.0)        # twice the voltage
        ds.set(["nonBSA_List_LINAC_L3KLYS", "LI19_KLYS_41_PDES"], -70.0)        # phase-split pair
        ds.set(["nonBSA_List_LINAC_L3KLYS", "LI19_KLYS_51_PDES"], 70.0)
        return ds

    def test_phases_amplitudes_and_energy(self, tao):
        ds = self.per_klystron_dataset(tao)
        assert exp.has_per_klystron_rf(ds)
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        ph = lambda e: 360*tao.ele_gen_attribs(e)["PHI0"]
        V = lambda k: sum(tao.ele_gen_attribs(c)["VOLTAGE"] for c in map(str, matchStringWrapper(tao, "L2")) if c.startswith(k))
        assert ph("K11_4A") == pytest.approx(0.0) and ph("K12_1A") == pytest.approx(-50.0)
        assert ph("K19_4A") == pytest.approx(-70.0) and ph("K19_5A") == pytest.approx(70.0)
        assert tao.ele_gen_attribs("K12_3A")["GRADIENT"] == 0
        assert V("K13_2") == pytest.approx(2*V("K13_1"), rel=1e-9)
        assert "12-3" in tao.daq_rf["L2"]["off"]
        assert P0C(tao, "ENDL2F") == pytest.approx(4.5e9, rel=1e-3)
        assert P0C(tao, "ENDL3F_2") == pytest.approx(10e9, rel=1e-3)
        assert 360*tao.ele_gen_attribs(matchStringWrapper(tao, "L1")[0])["PHI0"] == pytest.approx(-18.0)

    def test_scale_keeps_ratios(self, tao):
        names = list(map(str, matchStringWrapper(tao, "L2")))
        tao.cmd(f"set ele {names[0]} GRADIENT = {2*tao.ele_gen_attribs(names[1])['GRADIENT']}")
        r0 = tao.ele_gen_attribs(names[0])["GRADIENT"]/tao.ele_gen_attribs(names[1])["GRADIENT"]
        qs.scaleLinacGradientAuto(tao, "L2", 4.0e9)
        assert tao.ele_gen_attribs(names[0])["GRADIENT"]/tao.ele_gen_attribs(names[1])["GRADIENT"] == pytest.approx(r0)
        assert P0C(tao, "ENDL2F") - P0C(tao, "BEGL2F") == pytest.approx(4.0e9, rel=1e-4)

    def test_no_net_gain_raises(self, tao):
        """Phases at 90 deg: no gradient gives the energy gain (the net gain is ~1e-5 of the crest gain, not 0)."""
        qs.setLinacPhase(tao, "L2", 90.0)
        with pytest.raises(ValueError, match="no net energy change"):
            qs.setLinacGradientAuto(tao, "L2", 4.0e9)
        for c in map(str, matchStringWrapper(tao, "L2")):
            tao.cmd(f"set ele {c} GRADIENT = 0")
        with pytest.raises(ValueError, match="no net energy change"):            # falls back to equal gradients
            qs.scaleLinacGradientAuto(tao, "L2", 4.0e9)

    def extended_dataset(self, tao):
        """per_klystron_dataset + the extended-DAQ lists: ENLD per klystron (19-8 only there), ONBEAM10."""
        ds = self.per_klystron_dataset(tao)
        for sec in range(11, 20):
            for k in range(1, 9):
                ds.set(["nonBSA_List_LINAC_ENLD_KPHR", f"LI{sec}_KLYS_{k}1_ENLD"], 200.0)
                ds.set(["nonBSA_List_LINAC_ONBEAM", f"FCUDKLYS_LI{sec}_{k}_ONBEAM10_RVAL"], 1)
        ds.set(["nonBSA_List_LINAC_ENLD_KPHR", "LI13_KLYS_11_ENLD"], 400.0)     # twice the voltage (AMPL: equal)
        ds.set(["nonBSA_List_LINAC_ONBEAM", "FCUDKLYS_LI13_3_ONBEAM10_RVAL"], 0)  # standby: AMPL > 0, but off beam
        for x in ("PDES", "PHAS", "AMPL"):                                     # 19-8: only in the ENLD list (as in E300_16612)
            ds._data["scalars"]["nonBSA_List_LINAC_L3KLYS"].pop(f"LI19_KLYS_81_{x}", None)
        ds.set(["nonBSA_List_LINAC_ENLD_KPHR", "LI19_KLYS_81_PDES"], 10.0)
        return ds

    def test_enld_and_on_beam_status(self, tao):
        ds = self.extended_dataset(tao)
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        V = lambda k: sum(tao.ele_gen_attribs(c)["VOLTAGE"] for L in ("L2", "L3")
                          for c in map(str, matchStringWrapper(tao, L)) if c.startswith(k))
        rf = tao.daq_rf
        assert rf["L2"]["amplitude"] == "ENLD" and rf["L2"]["on_off"] == "ONBEAM"
        assert V("K13_1") == pytest.approx(2*V("K13_4"), rel=1e-9)            # ENLD weights, not the equal AMPLs
        assert V("K13_2") == pytest.approx(V("K13_4"), rel=1e-9)              # AMPL 120 does not matter
        assert V("K13_3") == 0 and "13-3" in rf["L2"]["off"]
        assert "12-3" not in rf["L2"]["off"]                                  # on beam with ENLD > 0 (AMPL = 0 ignored)
        if any(str(c).startswith("K19_8") for c in matchStringWrapper(tao, "L3")):
            assert "19-8" not in rf["L3"]["missing"] + rf["L3"]["off"]
            assert 360*tao.ele_gen_attribs("K19_8A1")["PHI0"] == pytest.approx(10.0)
        assert P0C(tao, "ENDL2F") == pytest.approx(4.5e9, rel=1e-3)
        assert P0C(tao, "ENDL3F_2") == pytest.approx(10e9, rel=1e-3)
        # the June rule on the same DAQ
        qs.edit_energy_tao_based_on_experiment_database(tao, ds, rf_amplitude="AMPL", rf_on_off="AMPL")
        assert tao.daq_rf["L2"]["amplitude"] == "AMPL" and "12-3" in tao.daq_rf["L2"]["off"]
        assert V("K13_3") > 0 and V("K13_2") == pytest.approx(2*V("K13_4"), rel=1e-9)

    def test_nan_shots_and_failed_pvs(self, tao):
        """A failed shot is NaN in every PV of its list; a PV that could not be read is NaN in every shot."""
        ds = self.per_klystron_dataset(tao)
        sc = ds._data["scalars"]
        for lst in ("nonBSA_List_LINAC_L2KLYS", "nonBSA_List_S10RF"):
            for key in list(sc[lst]):
                sc[lst][key] = np.append(sc[lst][key], np.nan)
        sc["nonBSA_List_LINAC_L2KLYS"]["LI12_KLYS_21_AMPL"] = np.array([np.nan, np.nan])
        sc["nonBSA_List_LINAC_L2KLYS"]["LI12_KLYS_41_PDES"] = np.array([0, 0], dtype=np.uint8)   # zeros saved as uint8
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        assert 360*tao.ele_gen_attribs("L0BF")["PHI0"] == pytest.approx(-15.0)
        assert "12-2" in tao.daq_rf["L2"]["missing"] and "12-4" not in tao.daq_rf["L2"]["missing"]
        assert P0C(tao, "ENDL2F") == pytest.approx(4.5e9, rel=1e-3)

    def test_no_finite_phase_or_status(self, tao):
        """Extended DAQ with PVs that have no finite shot: no SBST or klystron PDES -> the klystron is off ("missing");
        no ONBEAM10 (and no TACT table) -> the AMPL rule, or off with rf_on_off="ONBEAM"."""
        ds = self.extended_dataset(tao)
        nan = np.array([np.nan, np.nan])
        sc = ds._data["scalars"]
        sc["nonBSA_List_LINAC_SBST"]["LI12_SBST_1_PDES"] = nan                  # the whole sector
        sc["nonBSA_List_LINAC_L2KLYS"]["LI13_KLYS_41_PDES"] = nan
        sc["nonBSA_List_LINAC_ONBEAM"]["FCUDKLYS_LI14_2_ONBEAM10_RVAL"] = nan
        sc["nonBSA_List_LINAC_ONBEAM"].pop("FCUDKLYS_LI14_3_ONBEAM10_RVAL")
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        rf = tao.daq_rf["L2"]
        assert {f"12-{k}" for k in range(1, 9)} | {"13-4"} <= set(rf["missing"])
        assert tao.ele_gen_attribs("K12_1A")["GRADIENT"] == 0 and tao.ele_gen_attribs("K13_4A")["GRADIENT"] == 0
        assert rf["on_off"]["14-2"] == rf["on_off"]["14-3"] == "AMPL" and rf["on_off"]["14-1"] == "ONBEAM"
        assert not {"14-2", "14-3"} & set(rf["off"] + rf["missing"])
        assert P0C(tao, "ENDL2F") == pytest.approx(4.5e9, rel=1e-3)
        qs.edit_energy_tao_based_on_experiment_database(tao, ds, rf_on_off="ONBEAM")
        rf = tao.daq_rf["L2"]
        assert rf["on_off"]["14-2"] == rf["on_off"]["14-3"] == "not recorded" and {"14-2", "14-3"} <= set(rf["off"])

    def test_linac_without_klystrons_raises(self, tao):
        ds = self.per_klystron_dataset(tao)
        for key in list(ds._data["scalars"]["nonBSA_List_LINAC_L3KLYS"]):
            if key.endswith("_AMPL"):
                ds.set(["nonBSA_List_LINAC_L3KLYS", key], 0.0)
        with pytest.raises(ValueError, match="No L3 klystron is on"):
            qs.edit_energy_tao_based_on_experiment_database(tao, ds)

    def test_live_model_check(self, tao, capsys):
        """SIOC:SYS1:ML02:AO920-931: 2026-05-24 20:26 numbers; the L2 fudge 1.41 vs L3 1.13 is flagged."""
        ds = self.extended_dataset(tao)
        for n, v in {922: 2950.0, 926: -3478.0, 930: 1.409, 923: 4866.0, 927: 36.27, 931: 1.130}.items():
            ds.set(["nonBSA_List_LINAC_FB_LEM", f"SIOC_SYS1_ML02_AO{n}"], v)
        qs.edit_energy_tao_based_on_experiment_database(tao, ds)
        live, check = tao.daq_rf["live_model"], tao.daq_rf["live_model_check"]
        assert set(live) == {"L2", "L3"} and live["L2"]["phase_deg"] == pytest.approx(-49.69, abs=0.01)
        assert check["fudge_ratio_L2_L3"] == pytest.approx(1.409/1.130)
        assert check["phase_difference_deg"]["L2"] == pytest.approx(tao.daq_rf["L2"]["effective_phase_deg"] + 49.69, abs=0.01)
        assert "L2 fudge of 1.409" in capsys.readouterr().out


class TestDaqLinacQuads:
    def test_quads_from_aliases_and_bc14_bends(self, tao, capsys):
        ds = make_fake_dataset(tao)
        quads = add_linac_quads(ds, tao, scale=1.02)
        assert len(quads) >= 70 and {"Q11401", "Q12201", "CQ14738", "Q19801"} <= set(quads)
        assert exp.daq_linac_quad_map(tao, ds) == quads
        before = {q: qs.getQuadkG(tao, q) for q in quads}
        ds.set(["nonBSA_List_LINAC_QUADS", "LI19_QUAD_201_BACT"], 0.54)        # switched off: BACT << BDES
        for n, e in zip((720, 796, 808, 883), (4.50, 4.50, 4.51, 4.51)):
            ds.set(["nonBSA_List_S14", f"BEND_LI14_{n}_BACT"], e)
        exp.edit_tao_based_on_experiment_database(tao, ds)
        res = tao.daq_linac_quads
        assert set(res["set"]) == set(quads) and res["missing"] == []
        assert list(res["bact_vs_bdes"]) == ["Q19201"] and "Q19201" in capsys.readouterr().out
        assert qs.getQuadkG(tao, "Q19201") == pytest.approx(0.54, rel=1e-9)
        for q in ("CQ14738", "Q19801"):
            assert qs.getQuadkG(tao, q) == pytest.approx(1.02*before[q], rel=1e-9)
        # SLC quads Q11401-Q13901: the real field, ~0.2 A below the displayed one (default slc_quad_correction=True)
        assert len(res["slc_corrected"]) == 22 and "Q14201" not in res["slc_corrected"]
        for q, dev in (("Q11401", "LI11:QUAD:401"), ("Q12201", "LI12:QUAD:201")):
            assert res["slc_corrected"][q][0] == pytest.approx(1.02*before[q], rel=1e-6)
            assert qs.getQuadkG(tao, q) == pytest.approx(exp.slc_quad_real_field(dev, 1.02*before[q]), rel=1e-6)
            assert abs(qs.getQuadkG(tao, q)) < abs(1.02*before[q])
        exp.edit_tao_based_on_experiment_database(tao, ds, slc_quad_correction=False)
        assert tao.daq_linac_quads["slc_corrected"] == {}
        assert qs.getQuadkG(tao, "Q12201") == pytest.approx(1.02*before["Q12201"], rel=1e-9)
        assert exp.save_dipole_energies_from_the_DAQ_database(ds)[2] == pytest.approx(4505.0)

    def test_old_daq_keeps_lattice_quads(self, tao):
        ds = make_fake_dataset(tao)
        k1 = tao.ele_gen_attribs("Q12201")["K1"]
        exp.edit_tao_based_on_experiment_database(tao, ds)
        assert tao.daq_linac_quads is None
        assert tao.ele_gen_attribs("Q12201")["K1"] == pytest.approx(k1, rel=1e-9)
        assert exp.save_dipole_energies_from_the_DAQ_database(ds)[2] == 4500


class TestL2VirtualMatch:
    def test_restores_the_match_with_the_non_daq_quads(self, tao):
        k_daq = tao.ele_gen_attribs("QM11393")["K1"]
        tao.cmd(f"set ele QM11393 K1 = {1.2*k_daq}")         # a mismatch upstream of the matching quads
        before = {q: tao.ele_gen_attribs(q)["K1"] for q in qs.L2_MATCH_QUADS}
        result = qs.l2_virtual_match(tao)
        assert max(result["bmag_before"]) > 1.5
        assert max(result["bmag_after"]) < 1.1     # the regularization leaves ~1.07 with the 2026 design targets
        assert tao.ele_gen_attribs("QM11393")["K1"] == pytest.approx(1.2*k_daq)   # only the listed quads change
        for q, f in result["factors"].items():
            assert tao.ele_gen_attribs(q)["K1"] == pytest.approx(f*before[q], rel=1e-9)
            assert 0.5 <= f <= 2.0


class TestRFSteps:
    def test_override_default_and_lattice_values(self, tao, s2e_root):
        cavities, l0 = ("K11_4A", "K15_1A"), ("L0AF", "L0BF")
        steps = lambda eles: {tao.ele_gen_attribs(e)["N_RF_STEPS"] for e in eles}
        assert steps(cavities) == {N_RF_STEPS} and steps(l0) == {5000}       # L0 keeps the lattice's 5000
        tao = qs.initializeTao(filePath=s2e_root, verbose=False, autoLoadActiveFile=False)
        assert steps(cavities) == {100} and steps(l0) == {5000}
        tao = qs.initializeTao(filePath=s2e_root, verbose=False, autoLoadActiveFile=False, n_rf_steps=8000)
        assert steps(cavities) == steps(l0) == {8000}
        tao = qs.initializeTao(filePath=s2e_root, verbose=False, autoLoadActiveFile=False, n_rf_steps=None)
        assert steps(l0) == {L0_N_RF_STEPS}                                  # facet2-lattice: 5000 in L0 and LI11
        assert steps(["K15_1A"]) == {1000}                                   # 1000 elsewhere


class TestDeflectors:
    def test_transverse_deflectors_are_crab_cavities(self, tao):
        """XTCAVF, TCY15280 (vertical, rolled 90 deg) and TCY10490 are crab cavities: a voltage streaks the beam
        and does not change the reference energy (facet2-lattice 1ef7bf6 had made XTCAVF and TCY15280 lcavities)."""
        for name, tilt in (("XTCAVF", 0.0), ("TCY15280", np.pi/2), ("TCY10490", np.pi/2)):
            assert tao.ele_head(name)["key"] == "Crab_Cavity", name
            assert tao.ele_gen_attribs(name)["TILT"] == pytest.approx(tilt), name
        p_end = P0C(tao, "END")
        setXTCAV(tao, 20e6, 0.0)
        assert P0C(tao, "END") == pytest.approx(p_end, rel=1e-12)


class TestLatticeTwiss:
    def test_design_twiss_at_PR10571_is_golden(self, tao):
        # facet2-lattice (2026 optics) pins the design Twiss at MRK0F (fixer_mrk0f): PR10571 is then the golden match
        tw = tao.ele_twiss("PR10571", which="design")
        g = qs.GOLDEN_TWISS_PR10571
        for plane, mode in (("x", "a"), ("y", "b")):
            assert tw[f"beta_{mode}"] == pytest.approx(g[f"beta_{plane}"], rel=1e-3)
            assert tw[f"alpha_{mode}"] == pytest.approx(g[f"alpha_{plane}"], abs=2e-3)

    def test_set_lattice_twiss_overrides_the_fixer(self, tao):
        # targets that are not the golden match: the fixer at MRK0F would otherwise keep the golden Twiss everywhere
        targets = qs.golden_twiss_targets(tao, "L0AFEND")
        targets = {**targets, "beta_x": 2*targets["beta_x"], "alpha_y": targets["alpha_y"] + 1.0}
        qs.set_lattice_twiss(tao, "L0AFEND", targets)
        from FACET2_S2E.simulators.bmad.runs import _propagate_twiss
        for loc in ("PR10571", "BEGL1F"):
            want = _propagate_twiss(tao, "L0AFEND", loc, targets)
            tw = tao.ele_twiss(loc)
            assert [tw["beta_a"], tw["alpha_a"], tw["beta_b"], tw["alpha_b"]] == pytest.approx(want, rel=1e-6, abs=1e-6)
        assert tao.ele_twiss("PR10571", which="design")["beta_a"] == pytest.approx(qs.GOLDEN_TWISS_PR10571["beta_x"], rel=1e-3)


class TestBC20SextupoleTune:
    @pytest.mark.slow
    def test_tune_reduces_emittance_and_restores_state(self, tao, s2e_root):
        """A beam 1% below P0C with a 1% energy spread leaves dispersion after the W chicane; the sextupole x offsets
        (within +-2 mm) cancel it. Tao's beam settings are restored afterwards."""
        np.random.seed(1)
        path = f"{s2e_root}/temp_beam/bc20_tune"
        p = 0.99*P0C(tao, "BEGBC20")
        qs.make_simple_bunch_standalone(N=400, meanPzMeV=p*1e-6, moments=[30e-6, 3e-6, 30e-6, 3e-6, 50e-6, 0.01*p],
                                        charge=1.6e-9, save_path=path)
        # the caller tracks its own beam (300 particles) in beam mode
        qs.make_simple_bunch_standalone(N=300, meanPzMeV=p*1e-6, moments=[30e-6, 3e-6, 30e-6, 3e-6, 50e-6, 0.01*p],
                                        charge=1.6e-9, save_path=path + "_caller")
        tao.cmd(f"set beam_init position_file = {path}_caller.h5")
        tao.cmd("reinit beam")
        tao.cmd("set beam_init track_start = BEGBC20")
        tao.cmd("set beam_init track_end = ENDBC20")
        tao.cmd("set global track_type = beam")
        result = qs.tune_bc20_sextupole_offsets(tao, beam=ParticleGroup(path + ".h5"), n_particles=400)
        assert result["eps_n_after"][0] < 0.7*result["eps_n_before"][0]    # 28.9 -> 17.3 um for this beam
        for name, dx in result["x_offsets_m"].items():
            assert abs(dx) <= 2e-3 + 1e-12
            assert tao.ele_gen_attribs(name)["X_OFFSET"] == pytest.approx(dx)
        assert tao.beam_init(0)["position_file"] == f"{path}_caller.h5" and tao.tao_global()["track_type"] == "beam"
        assert (tao.beam(0)["track_start"], tao.beam(0)["track_end"]) == ("BEGBC20", "ENDBC20")
        assert len(tao.bunch1("ENDBC20", "x")) == 300                     # the caller's beam, tracked again
        tao.cmd("set global track_type = single")

    @pytest.mark.slow
    def test_tune_xy_centres_y_offsets(self, tao, s2e_root):
        """planes="xy" fits the y offsets too. A 1 mm y offset of S2EL (a skew quadrupole at large eta_x) makes
        vertical dispersion; the x-only tune keeps it, the xy tune removes it."""
        np.random.seed(1)
        path = f"{s2e_root}/temp_beam/bc20_tune_xy"
        p = 0.99*P0C(tao, "BEGBC20")
        qs.make_simple_bunch_standalone(N=400, meanPzMeV=p*1e-6, moments=[30e-6, 3e-6, 30e-6, 3e-6, 50e-6, 0.01*p],
                                        charge=1.6e-9, save_path=path)
        tao.cmd("set ele S2EL Y_OFFSET = 1e-3")
        try:
            beam = ParticleGroup(path + ".h5")
            tao.cmd("set global lattice_calc_on = F")                       # kept off for the caller
            only_x = qs.tune_bc20_sextupole_offsets(tao, beam=beam, n_particles=400)
            assert tao.tao_global()["lattice_calc_on"] is False and tao.tao_global()["track_type"] == "single"
            tao.cmd("set global lattice_calc_on = T")
            assert "y_offsets_m" not in only_x and tao.ele_gen_attribs("S2EL")["Y_OFFSET"] == pytest.approx(1e-3)
            xy = qs.tune_bc20_sextupole_offsets(tao, beam=beam, n_particles=400, planes="xy")
            assert set(xy["x_offsets_m"]) == set(xy["y_offsets_m"]) == set(qs.BC20_TUNE_SEXTUPOLES)
            assert xy["eps_n_after"][1] < 0.5*only_x["eps_n_after"][1]
            assert xy["eps_n_after"][0] < 0.7*xy["eps_n_before"][0]
            for name, dy in xy["y_offsets_m"].items():
                assert abs(dy) <= 2e-3 + 1e-12
                assert tao.ele_gen_attribs(name)["Y_OFFSET"] == pytest.approx(dy)
        finally:
            for name in qs.BC20_TUNE_SEXTUPOLES:
                tao.cmd(f"set ele {name} X_OFFSET = 0")
                tao.cmd(f"set ele {name} Y_OFFSET = 0")


class TestGetTaoFromExperiment:
    @pytest.mark.slow
    def test_generated_beam(self, s2e_root):
        np.random.seed(2)
        tao = qs.get_tao_from_experiment(start="L0AFEND", finish="BX0FBEG", filepath=s2e_root, N_in_simple_bunch=300,
                                         moments=[1e-4, 1e-5, 1e-4, None, 3e-4, None], n_rf_steps=N_RF_STEPS)
        start = ParticleGroup(f"{s2e_root}/temp_beam/L0AFENDtemp.h5")
        assert np.std(start.x) == pytest.approx(1e-4, rel=0.15)
        assert np.std(start.yp) == 0
        out = ParticleGroup(f"{s2e_root}/temp_beam/BX0FBEGtemp.h5")
        assert np.mean(out.pz) == pytest.approx(P0C(tao, "BX0FBEG"), rel=5e-3)

    @pytest.mark.slow
    def test_beam_from_file(self, s2e_root):
        tao = qs.get_tao_from_experiment(start="L0AFEND", finish="BX0FBEG", filepath=s2e_root,
                                         file_ext=f"{s2e_root}/{IMPACT_BEAM}", N_to_use_from_file=300, n_rf_steps=N_RF_STEPS)
        out = ParticleGroup(f"{s2e_root}/temp_beam/BX0FBEGtemp.h5")
        assert len(out) == 300
        assert np.mean(out.pz) == pytest.approx(P0C(tao, "BX0FBEG"), rel=5e-3)

    @pytest.mark.slow
    def test_daq_branch(self, tao, s2e_root):
        ds = make_fake_dataset(tao)
        q_before = qs.getQuadkG(tao, "QA10361")
        k1_before = tao.ele_gen_attribs("QA10361")["K1"]
        with patch.object(exp, "DATASET", lambda *args, **kwargs: ds):
            tao = qs.get_tao_from_experiment(experiment="TEST", scan_number="1", filepath=s2e_root, run=False, daq_root="/daq",
                                             N_in_simple_bunch=100, moments=[1e-4]*6, n_rf_steps=N_RF_STEPS)
            assert qs.getQuadkG(tao, "QA10361") == pytest.approx(q_before + 0.1, abs=1e-6)
            assert 360*tao.ele_gen_attribs("L0BF")["PHI0"] == pytest.approx(-15.0)
            assert hasattr(tao, "l2_match_result")          # l2_match="auto": DAQ magnets loaded
            assert not hasattr(tao, "bc20_tune_result")     # bc20_sextupole_tune="auto": no feedback, no tracked beam
            tao = qs.get_tao_from_experiment(experiment="TEST", scan_number="1", filepath=s2e_root, run=False, daq_root="/daq",
                                             N_in_simple_bunch=100, moments=[1e-4]*6, edit_only_energy_from_exp=True,
                                             n_rf_steps=N_RF_STEPS)
            # quads not loaded: K1 is kept (the kG readback follows the edited energy)
            assert tao.ele_gen_attribs("QA10361")["K1"] == pytest.approx(k1_before, rel=1e-9)
            assert 360*tao.ele_gen_attribs("L0BF")["PHI0"] == pytest.approx(-15.0)
            assert not hasattr(tao, "l2_match_result")      # magnets not loaded

    @pytest.mark.slow
    def test_daq_branch_with_linac_quads(self, tao, s2e_root):
        """Extended DAQ: the linac quads are recorded, so l2_match="auto" does no L2 match (daq_linac_quads=False:
        it does)."""
        ds = make_fake_dataset(tao)
        quads = add_linac_quads(ds, tao, scale=1.05)
        q = qs.getQuadkG(tao, "Q11701")
        with patch.object(exp, "DATASET", lambda *args, **kwargs: ds):
            tao = qs.get_tao_from_experiment(experiment="TEST", scan_number="1", filepath=s2e_root, run=False, daq_root="/daq",
                                             N_in_simple_bunch=100, moments=[1e-4]*6, n_rf_steps=N_RF_STEPS)
            assert not hasattr(tao, "l2_match_result") and set(tao.daq_linac_quads["set"]) == set(quads)
            assert qs.getQuadkG(tao, "Q11701") == pytest.approx(exp.slc_quad_real_field("LI11:QUAD:701", 1.05*q), rel=1e-6)
            assert len(tao.daq_linac_quads["slc_corrected"]) == 22                # slc_quad_correction=True by default
            assert len(tao.daq_linac_quads["bmag_LI13BEG"]) == 2 and min(tao.daq_linac_quads["bmag_LI13BEG"]) >= 1
            tao = qs.get_tao_from_experiment(experiment="TEST", scan_number="1", filepath=s2e_root, run=False, daq_root="/daq",
                                             N_in_simple_bunch=100, moments=[1e-4]*6, n_rf_steps=N_RF_STEPS,
                                             daq_linac_quads=False)
            assert hasattr(tao, "l2_match_result") and tao.daq_linac_quads is None

    @pytest.mark.slow
    def test_daq_branch_step_l1_phase_and_tune_planes(self, tao, s2e_root):
        """A two-step scan DAQ: step=2 loads the shots of step 2 only; the L1 phase comes from FB_FAST_PACT (missed BSA
        samples = 0 skipped) when the DAQ has it, else from SSSB_PDES; the BC20 tune fits both planes by default."""
        ds = make_fake_dataset(tao)
        sc = ds._data["scalars"]
        sc["steps"] = np.array([1.0, 2.0])
        sc["BSA_List_S11RF"]["KLYS_LI11_11_FB_FAST_PACT"] = np.array([-21.0, -25.0])
        sc["BSA_List_S11RF"]["KLYS_LI11_21_FB_FAST_PACT"] = np.array([-21.0, 0.0])
        sc["nonBSA_List_S10RF"]["KLYS_LI10_41_SFB_PDES"] = np.array([-15.0, -12.0])
        tunes = []
        kw = dict(experiment="TEST", scan_number="1", filepath=s2e_root, run=False, daq_root="/daq", N_in_simple_bunch=100,
                  moments=[1e-4]*6, n_rf_steps=N_RF_STEPS, l2_match=False, bc20_sextupole_tune=True)
        with patch.object(exp, "DATASET", lambda *args, **kwargs: ds), patch.object(exp, "trackBeam", lambda *a, **k: None), \
                patch.object(exp, "tune_bc20_sextupole_offsets", lambda tao, **k: tunes.append(k) or {}):
            tao = qs.get_tao_from_experiment(**kw, step=2)
            assert tao.daq_step == 2 and qs.daq_steps(ds) == [2]
            assert 360*tao.ele_gen_attribs("L0BF")["PHI0"] == pytest.approx(-12.0)      # step 2's value, not the mean
            assert tao.daq_l1_phase["source"] == "PACT" and tao.daq_l1_phase["phase_deg"] == pytest.approx(-25.0)
            assert tao.daq_l1_phase["SSSB_PDES"] == pytest.approx(-20.0)
            assert 360*tao.ele_gen_attribs(matchStringWrapper(tao, "L1")[0])["PHI0"] == pytest.approx(-25.0)
            assert tunes[-1]["planes"] == "xy"
            tao = qs.get_tao_from_experiment(**{**kw, "bc20_sextupole_tune": {"planes": "x"}}, l1_phase="PDES")
            assert 360*tao.ele_gen_attribs(matchStringWrapper(tao, "L1")[0])["PHI0"] == pytest.approx(-20.0)
            assert tunes[-1]["planes"] == "x"

    @pytest.mark.slow
    def test_feedback_keeps_beam_energy_and_l0a(self, s2e_root):
        """energy=-1 + energy_edit_on_beam: the beam keeps its file energy at L0AFEND and only L0B is scaled
        (scaling L0A and rescaling the beam to the new L0AFEND energy mismatched IMPACT beams to the injector quads)."""
        path = f"{s2e_root}/temp_beam/off_energy"
        qs.make_simple_bunch_standalone(N=200, meanPzMeV=66.0, moments=[1e-4, 1e-5, 1e-4, 1e-5, 3e-4, 0], charge=1e-9, save_path=path)
        kw = dict(start="L0AFEND", filepath=s2e_root, file_ext=path, energy=-1, run=False, sr_wakes_on=False, lr_wakes_on=False,
                  n_rf_steps=N_RF_STEPS)
        tao = qs.get_tao_from_experiment(**kw)
        p0c_l0a = P0C(tao, "L0AFEND")
        fields = {q: qs.getQuadkG(tao, q) for q in ("QM11358", "Q14701", "Q1FF")}
        desired = [124e6, 330e6, 4400e6, 9900e6]
        tao = qs.get_tao_from_experiment(**kw, energy_edit_on_beam=True, desired_beam_energies_for_the_feedback=desired)
        assert P0C(tao, "L0AFEND") == pytest.approx(p0c_l0a, rel=1e-12)
        for q, b in fields.items():     # keep_magnet_fields: the feedback changes P0C, not the magnet fields
            assert qs.getQuadkG(tao, q) == pytest.approx(b, rel=1e-9), q
        assert np.mean(ParticleGroup(f"{s2e_root}/temp_beam/temp.h5").pz) == pytest.approx(66e6, rel=1e-3)
        qs.run_initialized_sim(tao, "L0AFEND", "ENDL3F_2", locations=None)
        for loc, e in zip(("BX0FBEG", "BC11CBEG", "ENDL2F", "ENDL3F_2"), desired):
            assert np.mean(qs.getBeamAtElement(tao, loc, tToZ=False).pz) == pytest.approx(e, rel=1e-3), loc

    def test_missing_repository(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No FACET2-S2E lattice"):
            qs.get_tao_from_experiment(filepath=str(tmp_path))


class TestScans:
    def test_make_1d_scan(self):
        calls = []

        def change(state, value, **kwargs):
            calls.append(value)
            return state + [value]

        def result(state, **kwargs):
            return state[-1]**2

        values, output = qs.make_1d_scan([], mean=1.0, nscan=5, scan_span=2.0, function_to_change_tao_in_scan=change,
                                         function_to_get_results_in_scan=result, plot=True)
        assert np.allclose(values, [0, 0.5, 1, 1.5, 2])
        assert np.allclose(output, values**2)
        assert calls == list(values)


@pytest.mark.slow
class TestFullLinac:
    def test_edit_energy_based_on_beam_all(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root, N=200)
        desired = [124e6, 330e6, 4400e6, 9900e6]
        tao = qs.edit_energy_based_on_beam_all(tao, "L0AFEND", f, desired_beam_energies=desired)
        qs.set_beam(tao, f)
        qs.run_initialized_sim(tao, "L0AFEND", "ENDL3F_2", locations=None)
        for loc, e in zip(("BX0FBEG", "BC11CBEG", "ENDL2F", "ENDL3F_2"), desired):
            assert np.mean(qs.getBeamAtElement(tao, loc, tToZ=False).pz) == pytest.approx(e, rel=1e-3), loc

    def test_run_initialized_sim_edit_bunch_energy(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root, N=200)
        qs.set_beam(tao, f)
        qs.run_initialized_sim_edit_bunch_energy(tao, "L0AFEND", "BC11CEND", edited_bunch_energy_at_checkpoints_MeV=[None, 330, None, None])
        assert np.mean(qs.getBeamAtElement(tao, "BC11CEND", tToZ=False).pz) == pytest.approx(330e6, rel=1e-4)

    def test_run_initialized_sim_edit_lattice_energy_for_dipoles(self, tao, s2e_root):
        f = gaussian_beam_file(tao, s2e_root, N=200)
        qs.set_beam(tao, f)
        qs.run_initialized_sim_edit_lattice_energy_for_dipoles(tao, "L0AFEND", "BC11CBEG", desired_P0Cs_MeV=[124, None, None, None])
        assert os.path.exists(f"{s2e_root}/temp_beam/BC11CBEGtemp.h5")
        assert np.mean(ParticleGroup(f"{s2e_root}/temp_beam/BC11CBEGtemp.h5").pz) == pytest.approx(335e6, rel=5e-3)
