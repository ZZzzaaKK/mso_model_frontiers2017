'''
Copyright (C) 2014-2018  Joerg Encke
This file is part of mso_model.

mso_model is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

auditory_brain is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with mso_model.  If not, see <http://www.gnu.org/licenses/>.
'''

import brian2 as br
import cochlea as coch
import numpy as np
from brian2 import second, siemens

from mso_model.gbc import make_gbc_group

# Random number generator for the connectivity. It is deliberately separate
# from numpy's global state, because cochlea.run_zilany2014 re-seeds that.
_rng = np.random.default_rng()


def set_seed(seed):
    """Seed the random number generator that picks the connections."""
    global _rng
    _rng = np.random.default_rng(seed)


def make_anf_group(anf_trains):
    """Convert spike trains from `cochlea` to a brian2 SpikeGeneratorGroup.

    Parameters
    ----------
    anf_trains : pandas.DataFrame
        Spike trains as returned by `cochlea.run_zilany2014`. Every row is
        one neuron, the column 'spikes' holds the spike times in seconds.

    Returns
    -------
    brian2.SpikeGeneratorGroup
    """
    spikes = [np.asarray(s, dtype=float) for s in anf_trains['spikes']]

    indices = np.concatenate([np.full(len(s), i, dtype=int)
                              for i, s in enumerate(spikes)])
    times = np.concatenate(spikes)

    return br.SpikeGeneratorGroup(len(spikes), indices, times * second)


def binaural_cochlea(sound, fs, c_freq, anf_num=(100, 0, 0), seed=None):
    """ Run two cochlea models where the sound is thee same apart from a
    predefined itd

    Parameters
    ----------
    sound : numpy.Array
        This contains two columns, the first for the ipsi the second
        for the contralateral ear.
    fs : int
        Sample frequency of the Sound in Hz
    c_freq : float
        center frequency of the auditory nerve fibres in Hz
    anf_num : tuple
        A tuple of lenght 3 giving the number of auditory nerve fibres.
        (HSR, MSR, LSR)
    seed : convertible to 32bit integer
        The seed for the random number generator

    Returns
    -------
    dict
        A dict containing the spikes and the neuron groups

        keys:
        - spikes: A list with the spike trains [ipsi spikes, contra spikes]
        - neuron_groups: A list with he brian neuron groups [ipsi group, contra group]

    """

    # Calculate Spiketrains for ipsi and contralateral sounds
    anf_i = coch.run_zilany2014(sound[:, 0],
                                fs,
                                anf_num=anf_num,
                                cf=(c_freq, c_freq, 1),
                                seed=seed,
                                powerlaw='approximate',
                                species='human',)

    anf_c = coch.run_zilany2014(sound[:, 1],
                                fs,
                                anf_num=anf_num,
                                cf=(c_freq, c_freq, 1),
                                seed=seed,
                                powerlaw='approximate',
                                species='human')

    # Create neuron groups.
    anf_group_c = make_anf_group(anf_c)
    anf_group_i = make_anf_group(anf_i)

    return {"spikes": [anf_i, anf_c],
            "neuron_groups": [anf_group_i, anf_group_c]}


def cochlea_to_gbc(anf_group, n_gbc):
    """Connect an ANF group to a newly created group of GBCs.

    Every GBC receives input from exactly `p * len(anf_group)` different,
    randomly picked ANFs (p = 40 / n_gbc).

    Returns
    -------
    dict
        {'neuron_groups': [gbc_group, synapses]}
    """

    gbc_group = make_gbc_group(n_gbc)

    n_source = len(anf_group)
    p_connect = 40 / n_gbc
    n_in = round(p_connect * n_source)
    weight = 0.0047561806622803005 * 1e-6 * siemens

    # Fixed number of (distinct) presynaptic neurons per GBC.
    sources = np.concatenate([_rng.choice(n_source, n_in, replace=False)
                              for _ in range(n_gbc)])
    targets = np.repeat(np.arange(n_gbc), n_in)

    synapses_i = br.Synapses(anf_group, gbc_group,
                             on_pre='ge_syn_post += weight',
                             namespace={'weight': weight})
    synapses_i.connect(i=sources, j=targets)

    return {'neuron_groups': [gbc_group, synapses_i]}


def _random_connections(n_source, n_target, n_per_target):# TODO: remove this too after testing new delay_signal() function
def pad_for_fft(signal):
    '''Zero buffer a signal with zeros so that it reaches the next closest
       :math`$2^n$` length.

       This Function attaches zeros to a signal to adjust the length of the signal
       to a multiple of 2 for efficent FFT calculation.

       Parameters:
       -----------
       signal : ndarray
           The input signal

       Returns:
       --------
       ndarray : The zero bufferd output signal.

    '''
    exponent = np.ceil(np.log2(len(signal)))
    n_out = 2**exponent
    out_signal = np.zeros(int(n_out))
    out_signal[:len(signal)] = signal
    return out_signal
    """Pick `n_per_target` random presynaptic neurons for every target.

    Neurons are drawn with replacement, so a pair can be connected more
    than once (which then acts like a stronger synapse).
    """
    sources = _rng.integers(0, n_source, size=n_target * n_per_target)
    targets = np.repeat(np.arange(n_target), n_per_target)
    return sources, targets


def _connect_to_mso(source_group, mso_group, target_var, eqs, namespace,
                    strength, n_per_target, delay):
    """Create synapses from `source_group` that sum into `mso_group.<target_var>`."""
    synapse = br.Synapses(source_group,
                          mso_group,
                          model=eqs + '\n%s_post = x : 1 (summed)' % target_var,
                          on_pre='y += strength',
                          delay=delay * second,
                          namespace=dict(namespace, strength=strength))
    sources, targets = _random_connections(len(source_group),
                                            len(mso_group),
                                            n_per_target)
    synapse.connect(i=sources, j=targets)
    return synapse


def inhibitory_to_mso(mso_group,
                      ipsi_group=None,
                      contra_group=None,
                      strength=0,
                      num_i=3,
                      tau_i1=0.14e-3,
                      tau_i2=1.6e-3,
                      ipsi_delay=0,
                      contra_delay=0):
    """Connect inhibitory neurons to MSO neurons.

    This establishes the inhibitory connections to MSO neurons via
    biexponential synapses. num_i neurons from both the ipsi-lateral and
    contra-lateral group are connected to one MSO neuron. The neurons are
    picked randomly.

    Parameters
    ----------
    mso_group : brian2.NeuronGroup
        The MSO neuron group
    ipsi_group : brian2.NeuronGroup
        The ipsi-lateral neuron group. No group is connected if set to
        None. (default = None)
    contra_group : brian2.NeuronGroup
        The contra-lateral neuron group. No group is connected if set to
        None. (default = None)
    strength : float
        The synaptic strength in Simens. (default=None)
    num_i : int
        The number of connections from the ipsi- and contra- lateral
        side to on neuron (default = 3)
    tau_i1 : float
        First time constant of the biexponential in seconds
        (default = 0.14 ms)
    tau_i2 : float
        Second time constant in seconds of the biexpontential
        (default = 1.6 ms)
    ipsi_delay : float
        Delay of all ipsi-lateral inputs in seconds (default = 0)
    contra_delay : float
        Delay of all contra-lateral inputs in seconds (default = 0)

    Returns
    -------
    A list containing the two brian synapse groups

    [ipsi_lateral, contra_lateral]
    """

    # All synaptic inputs are delayed by 1.5ms so that negative delays
    # are possible
    all_delay = 1.5e-3
    ipsi_delay += all_delay
    contra_delay += all_delay

    # Biexponential synapse, normalised to a peak value of 1 per unit of
    # strength: g(t) = tau2 / (tau2 - tau1) * (exp(-t/tau1) - exp(-t/tau2))
    tau1 = tau_i1 * second
    tau2 = tau_i2 * second
    eqs = '''
    dx/dt = (invpeak * y - x) / tau1 : 1 (clock-driven)
    dy/dt = -y / tau2 : 1 (clock-driven)
    '''
    namespace = dict(tau1=tau1, tau2=tau2,
                     invpeak=(tau_i2 / tau_i1) ** (tau_i1 / (tau_i2 - tau_i1)))

    if ipsi_group is not None:
        ipsi_synapse = _connect_to_mso(ipsi_group, mso_group, 'in_syn_i',
                                       eqs, namespace, strength, num_i,
                                       ipsi_delay)
    else:
        ipsi_synapse = None

    if contra_group is not None:
        contra_synapse = _connect_to_mso(contra_group, mso_group, 'in_syn_c',
                                         eqs, namespace, strength, num_i,
                                         contra_delay)
    else:
        contra_synapse = None

    return [ipsi_synapse, contra_synapse]


def excitatory_to_mso(mso_group,
                      ipsi_group=None,
                      contra_group=None,
                      strength=0,
                      num_e=6,
                      tau_e=.17e-3,
                      ipsi_delay=0,
                      contra_delay=0):
    """Connect excitatory neurons to MSO neurons.

    This establishes the excitatory connections to MSO neurons via
    alpha synapses. num_e neurons from both the ipsi-lateral and
    contra-lateral group are connected to one MSO neuron. The neurons are
    picked randomly.

    Parameters
    ----------
    mso_group : brian2.NeuronGroup
        The MSO neuron group
    ipsi_group : brian2.NeuronGroup
        The ipsi-lateral neuron group. No group is connected if set to
        None. (default = None)
    contra_group : brian2.NeuronGroup
        The contra-lateral neuron group. No group is connected if set to
        None. (default = None)
    strength : float
        The synaptic strength in Simens. (default=None)
    num_e : int
        The number of connections from the ipsi- and contra- lateral
        side to on neuron (default = 6)
    tau_e : int
        Time constant of the alpha synapse in seconds. (default = 0.17 ms)
    ipsi_delay : float
        Delay of all ipsi-lateral inputs in seconds (default = 0)
    contra_delay : float
        Delay of all contra-lateral inputs in seconds (default = 0)

    Returns
    -------
    A list containing the two brian synapse groups

    [ipsi_lateral, contra_lateral]
    """

    # All synaptic inputs are delayed by 1.5ms so that negative delays
    # are possible
    all_delay = 1.5e-3
    ipsi_delay += all_delay
    contra_delay += all_delay

    # Alpha synapse: g(t) = t / tau * exp(1 - t / tau), peak value 1 at t = tau
    eqs = '''
    dx/dt = (y - x) / tau : 1 (clock-driven)
    dy/dt = -y / tau : 1 (clock-driven)
    '''
    namespace = dict(tau=tau_e * second)

    # Strength has to pe multiplied with e so that we gain correct
    # amplitudes!
    strength *= np.exp(1)

    if ipsi_group is not None:
        ipsi_synapse = _connect_to_mso(ipsi_group, mso_group, 'ex_syn_i',
                                       eqs, namespace, strength, num_e,
                                       ipsi_delay)
    else:
        ipsi_synapse = None

    if contra_group is not None:
        contra_synapse = _connect_to_mso(contra_group, mso_group, 'ex_syn_c',
                                         eqs, namespace, strength, num_e,
                                         contra_delay)
    else:
        contra_synapse = None

    return [ipsi_synapse, contra_synapse]
