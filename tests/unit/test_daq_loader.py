"""
Tests for the DAQ loader helpers (simulators/bmad/experiment.py).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import FACET2_S2E as qs
from FACET2_S2E.simulators.bmad import experiment as exp


class _FakeTao:
    """Only what get_l0a_energy_from_quads needs: design L and K1 of the quads."""
    def __init__(self, design):
        self.design = design

    def ele_gen_attribs(self, ele, which="model"):
        assert which == "design"
        return self.design[ele]


class _FakeDataset:
    def __init__(self, values):
        self._data = {"scalars": {}}
        for k, value in values.items():
            lst, pv = exp.bmad_quad_to_pv_map[k]
            self._data["scalars"].setdefault(lst, {})[pv] = np.array([value, value])


def _bdes_kG(K1, L, p_eV):
    # inverse of setQuadkG for an electron: B1_GRADIENT = -BDES/L/10 [T/m], K1 = -B1_GRADIENT*c/p
    return K1*L*10*p_eV/299792458.0


DESIGN = {"QA10361": {"L": 0.1, "K1": -11.3}, "QA10371": {"L": 0.1, "K1": 11.4}}


def test_l0a_energy_from_quads_inverts_the_field():
    ds = _FakeDataset({k: _bdes_kG(d["K1"], d["L"], 67e6) for k, d in DESIGN.items()})
    assert qs.get_l0a_energy_from_quads(_FakeTao(DESIGN), ds) == pytest.approx(67.0, rel=1e-12)


def test_l0a_energy_from_quads_averages_and_skips_switched_off_quads():
    ds = _FakeDataset({"QA10361": _bdes_kG(-11.3, 0.1, 65e6), "QA10371": _bdes_kG(11.4, 0.1, 69e6)})
    assert qs.get_l0a_energy_from_quads(_FakeTao(DESIGN), ds) == pytest.approx(67.0, rel=1e-12)
    ds = _FakeDataset({"QA10361": 0.0, "QA10371": _bdes_kG(11.4, 0.1, 69e6)})
    assert qs.get_l0a_energy_from_quads(_FakeTao(DESIGN), ds) == pytest.approx(69.0, rel=1e-12)
    ds = _FakeDataset({"QA10361": 0.0, "QA10371": 0.0})
    assert qs.get_l0a_energy_from_quads(_FakeTao(DESIGN), ds) is None


def test_s11_magnets_use_readbacks():
    for pv_map in (exp.bmad_quad_to_pv_map, exp.bmad_corrector_to_pv_map, exp.bmad_bend_to_pv_map):
        for k, (lst, pv) in pv_map.items():
            if lst == "nonBSA_List_S11":
                assert pv.endswith("_BACT"), (k, pv)


class _ScanDataset:
    """A scan DAQ: scalars["steps"] per shot, lists of per-shot arrays, and an SCP-like array of another length."""
    def __init__(self, steps, lists):
        self._data = {"scalars": {"steps": np.asarray(steps, dtype=float), **lists}}


def test_daq_steps_and_select_one_step(capsys):
    ds = _ScanDataset([1, 1, 2, 2, 3], {
        "nonBSA_List_LINAC_SBST": {"LI12_SBST_1_PDES": np.array([-49.0, -49.0, -48.5, -48.5, -48.0])},
        "BSA_List_S11RF": {"KLYS_LI11_11_FB_FAST_PACT": np.array([-19.6, -19.7, -19.4, 0.0, -19.3])},
        "SCP_BPM_List_S20": {"BPMS_LI20_2050_X": np.arange(7.0)}})
    assert qs.daq_steps(ds) == [1, 2, 3]
    assert qs.select_daq_step(ds, None) is ds                    # no step: unchanged, with a warning
    assert "3 scan steps" in capsys.readouterr().out
    assert len(ds._data["scalars"]["nonBSA_List_LINAC_SBST"]["LI12_SBST_1_PDES"]) == 5
    with pytest.raises(ValueError, match="no shots"):
        qs.select_daq_step(ds, 4)
    qs.select_daq_step(ds, 2)
    sc = ds._data["scalars"]
    assert ds.daq_step == 2 and qs.daq_steps(ds) == [2]
    assert exp._daq_mean(ds, "nonBSA_List_LINAC_SBST", "LI12_SBST_1_PDES") == pytest.approx(-48.5)
    assert list(sc["BSA_List_S11RF"]["KLYS_LI11_11_FB_FAST_PACT"]) == [-19.4, 0.0]
    assert len(sc["SCP_BPM_List_S20"]["BPMS_LI20_2050_X"]) == 7    # other length: left alone


def test_daq_without_steps():
    ds = _ScanDataset([], {})
    ds._data["scalars"].pop("steps")
    assert qs.daq_steps(ds) == []
    assert qs.select_daq_step(ds, None) is ds
    with pytest.raises(ValueError, match="no scalars"):
        qs.select_daq_step(ds, 1)


def test_l1_phase_sources():
    pdes = {"nonBSA_List_LINAC_SBST": {"KLYS_LI11_11_SSSB_PDES": np.array([-18.03, -18.03, -18.03])}}
    pact = {"BSA_List_S11RF": {"KLYS_LI11_11_FB_FAST_PACT": np.array([-21.8, 0.0, -21.9]),     # 0: missed BSA sample
                               "KLYS_LI11_21_FB_FAST_PACT": np.array([-21.85, -21.85, np.nan])}}
    both = _ScanDataset([1, 1, 1], {**pdes, **pact})
    assert qs.get_l1_phase(both) == pytest.approx(np.mean([-21.85, -21.85]))     # auto: PACT, zeros skipped
    assert exp.l1_phase_from_daq(both, "auto")[1] == "PACT"
    assert qs.get_l1_phase(both, "pdes") == pytest.approx(-18.03)
    assert exp.l1_phase_from_daq(both, -20)[0] == -20.0 and exp.l1_phase_from_daq(both, -20)[1] == "given"
    only_pdes = _ScanDataset([1, 1, 1], pdes)
    assert exp.l1_phase_from_daq(only_pdes) == (pytest.approx(-18.03), "PDES")   # auto falls back to PDES
    assert qs.get_l1_phase(only_pdes, "PACT") is None
    old = _ScanDataset([1, 1], {"nonBSA_List_LINAC_KLYS": {"KLYS_LI11_11_SSSB_PDES": np.array([-20.0, -20.0])}})
    assert qs.get_l1_phase(old) == pytest.approx(-20.0)                          # deprecated list
    zeros = _ScanDataset([1, 1], {**pdes, "BSA_List_S11RF": {pv: np.zeros(2) for pv in exp.L1_PACT_PVS}})
    assert exp.l1_phase_from_daq(zeros)[1] == "PDES"                              # PACT never sampled
    with pytest.raises(ValueError, match="l1_phase"):
        qs.get_l1_phase(both, "SSSB")


def test_slc_quad_real_field():
    """SLC quads Q11401-Q13901: the real field is the one of the current IVBU(|displayed|) - offset (0.244 A in LI11,
    0.183 A in LI12/LI13, 0 for LI11:QUAD:501); the 2026-12-04 caget: LI12:QUAD:201 BACT 3.08395 kG at IACT 5.16875 A."""
    p = np.polynomial.Polynomial(exp.SLC_QUAD_IVBU)
    real = exp.slc_quad_real_field("LI12:QUAD:201", 3.08395)
    assert p(real) == pytest.approx(5.16875, abs=2e-3)                     # the readback current
    assert real == pytest.approx(2.98, abs=0.01)                            # 3.4 % below the display
    neg = exp.slc_quad_real_field("LI13:QUAD:901", -8.99399)                # defocusing: sign kept, magnitude reduced
    assert neg < 0 and abs(neg) < 8.99399
    assert p(abs(neg)) == pytest.approx(p(8.99399) - 0.183, abs=1e-9)
    p11 = np.polynomial.Polynomial(exp.SLC_QUAD_IVBU_LI11)
    assert p11(exp.slc_quad_real_field("LI11:QUAD:401", 7.383)) == pytest.approx(p11(7.383) - 0.244, abs=1e-9)
    assert exp.slc_quad_real_field("LI11:QUAD:501", -2.83) == pytest.approx(-2.83, abs=1e-12)   # no offset
    assert len(exp.SLC_QUAD_CURRENT_OFFSET_A) == 22 and "LI14:QUAD:201" not in exp.SLC_QUAD_CURRENT_OFFSET_A
