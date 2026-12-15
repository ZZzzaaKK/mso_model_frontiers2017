import brian2 as br
import numpy as np
import pandas
import pytest
from brian2 import ms, nA, second

import mso_model.audiotools as audio
from mso_model.gbc import make_gbc_group
from mso_model.mso import make_mso_group
from mso_model.mso_connect import (cochlea_to_gbc, excitatory_to_mso,
                                   inhibitory_to_mso, make_anf_group)


def _run(duration, *objects):
    br.Network(*objects).run(duration)


def _single_spike_source(t):
    return br.SpikeGeneratorGroup(1, [0], [t] * second)


def test_generate_tone_and_delay():
    tone = audio.generate_tone(400, 0.1, 100e3)
    assert len(tone) == 10000

    delayed = audio.delay_signal(tone, -100e-6, 100e3)
    assert delayed.shape == (10000, 2)
    # negative delay (left ear leads): right channel is delayed by 10 samples
    np.testing.assert_allclose(delayed[:, 0], tone)
    np.testing.assert_allclose(delayed[10:, 1], tone[:-10], atol=1e-6)


def test_make_anf_group_spike_times():
    trains = pandas.DataFrame({'spikes': [np.array([0.001, 0.003]),
                                          np.array([]),
                                          np.array([0.002])]})
    group = make_anf_group(trains)
    mon = br.SpikeMonitor(group)
    _run(5 * ms, group, mon)

    assert len(group) == 3
    np.testing.assert_array_equal(np.bincount(mon.i, minlength=3), [2, 0, 1])
    np.testing.assert_allclose(sorted(mon.t / second), [0.001, 0.002, 0.003])


@pytest.mark.parametrize('make_group, currents', [
    (make_mso_group, [0, 12]),
    (make_gbc_group, [0, 2]),
])
def test_neuron_group_rest_and_step_current(make_group, currents):
    group = make_group(len(currents))
    group.i_stim = currents * nA
    mon = br.SpikeMonitor(group)
    _run(50 * ms, group, mon)

    counts = np.bincount(mon.i, minlength=len(currents))
    assert counts[0] == 0
    assert counts[1] >= 1


def test_excitatory_synapse_peak_is_num_e_times_strength():
    strength = 20e-9
    source = _single_spike_source(1e-3)
    mso = make_mso_group(1)
    ipsi, contra = excitatory_to_mso(mso, ipsi_group=source,
                                     strength=strength, num_e=6)
    assert contra is None
    mon = br.StateMonitor(mso, 'ex_syn_i', record=True)
    _run(6 * ms, source, mso, ipsi, mon)

    g = mon.ex_syn_i[0]
    assert g.max() == pytest.approx(6 * strength, rel=0.05)
    # spike at 1 ms + 1.5 ms common delay + tau_e (to within a few time steps)
    assert mon.t[g.argmax()] / second == pytest.approx(1e-3 + 1.5e-3 + 0.17e-3,
                                                       abs=6e-5)


def test_inhibitory_synapse_peak_is_num_i_times_strength():
    strength = 20e-9
    source = _single_spike_source(1e-3)
    mso = make_mso_group(1)
    ipsi, contra = inhibitory_to_mso(mso, ipsi_group=source,
                                     strength=strength, num_i=3)
    assert contra is None
    mon = br.StateMonitor(mso, 'in_syn_i', record=True)
    _run(8 * ms, source, mso, ipsi, mon)

    g = mon.in_syn_i[0]
    assert g.max() == pytest.approx(3 * strength, rel=0.05)
    t1, t2 = 0.14e-3, 1.6e-3
    t_peak = t1 * t2 / (t2 - t1) * np.log(t2 / t1)
    assert mon.t[g.argmax()] / second == pytest.approx(1e-3 + 1.5e-3 + t_peak,
                                                       abs=6e-5)


def test_cochlea_to_gbc_fixed_number_of_distinct_inputs():
    n = 300
    anf = br.SpikeGeneratorGroup(n, np.array([], dtype=int),
                                 np.array([]) * second)
    out = cochlea_to_gbc(anf, n)
    gbc, synapses = out['neuron_groups']

    assert len(gbc) == n
    sources, targets = np.asarray(synapses.i), np.asarray(synapses.j)
    np.testing.assert_array_equal(np.bincount(targets, minlength=n), 40)
    assert len(set(zip(sources, targets))) == len(sources)


def test_phase_locked_input_drives_mso():
    n = 50
    period = 1 / 400
    volley_times = np.arange(0.002, 0.1, period)
    indices = np.tile(np.arange(n), len(volley_times))
    times = np.repeat(volley_times, n)
    left = br.SpikeGeneratorGroup(n, indices, times * second)
    right = br.SpikeGeneratorGroup(n, indices, times * second)

    mso = make_mso_group(n)
    syn_ipsi, syn_contra = excitatory_to_mso(mso, ipsi_group=left,
                                             contra_group=right,
                                             strength=20e-9)
    mon = br.SpikeMonitor(mso)
    _run(100 * ms, left, right, mso, syn_ipsi, syn_contra, mon)

    assert mon.num_spikes > 0
