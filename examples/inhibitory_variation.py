'''Calculates the results of the inhibitory variation script

To plot the results run the inhibitory_variation_plot script
afterwards:

    uv run examples/inhibitory_variation.py
    uv run examples/inhibitory_variation_plot.py

'''

import itertools
import multiprocessing

import brian2 as br
import cochlea as coch
import numpy as np
import pandas
from brian2 import second

import mso_model.audiotools as audio
from mso_model.helper import run
from mso_model.mso import make_mso_group
from mso_model.mso_connect import (
    cochlea_to_gbc,
    excitatory_to_mso,
    inhibitory_to_mso,
    make_anf_group,
)

RESULT_FILE = 'inhibitory_variation.pkl'


def run_exp(c_freq, itd, str_e, str_i):
    br.defaultclock.dt = 20E-6 * second

    #Basic Parameters
    fs_coch = 100e3 # s/second
    duration = 100E-3 # seconds##
    pad = 20E-3 # second
    dbspl = 50
    n_neuron = 500
    dt_coch = 1/fs_coch
    n_pad = int(pad/dt_coch)
    const_dt = 100e-6

    sound = audio.generate_tone(c_freq, duration, fs_coch)
    sound = sound * audio.cosine_fade_window(sound, 20e-3, fs_coch)
    sound = coch.set_dbspl(sound, dbspl)
    sound = np.concatenate((np.zeros(n_pad), sound, np.zeros(n_pad)))
    sound = audio.delay_signal(sound, np.abs(itd), fs_coch)

    if itd < 0:
        sound = sound[:, ::-1]
    duration = len(sound) / fs_coch

    # construct ipsi and contra-lateral ANF trains and convert them to
    # neuron groups
    cochlea_train_left = coch.run_zilany2014(sound=sound[:, 0],
                                             fs=fs_coch,
                                             anf_num=(n_neuron, 0, 0),
                                             cf=c_freq,
                                             species='human',
                                             seed=0)

    cochlea_train_right = coch.run_zilany2014(sound=sound[:, 1],
                                             fs=fs_coch,
                                             anf_num=(n_neuron, 0, 0),
                                             cf=c_freq,
                                             species='human',
                                             seed=0)

    anf_group_left = make_anf_group(cochlea_train_left)
    anf_group_right = make_anf_group(cochlea_train_right)


    # Setup a new mso group and new gbc groups
    mso_group_left = make_mso_group(n_neuron)
    mso_group_right = make_mso_group(n_neuron)

    gbc_group_left = cochlea_to_gbc(anf_group_left, n_neuron)
    gbc_group_right = cochlea_to_gbc(anf_group_right, n_neuron)

    # Synaptic connections for the groups
    syn_mso_l_in_ipsi, syn_mso_l_in_contra = inhibitory_to_mso(mso_group=mso_group_left,
                                                               ipsi_group=gbc_group_left['neuron_groups'][0],
                                                               contra_group=gbc_group_right['neuron_groups'][0],
                                                               strength=str_i,
                                                               ipsi_delay=0,
                                                               contra_delay=-0.6e-3 + const_dt)

    syn_mso_r_in_ipsi, syn_mso_r_in_contra = inhibitory_to_mso(mso_group=mso_group_right,
                                                               ipsi_group=gbc_group_right['neuron_groups'][0],
                                                               contra_group=gbc_group_left['neuron_groups'][0],
                                                               strength=str_i,
                                                               ipsi_delay=0,
                                                               contra_delay=-0.6e-3 + const_dt)


    syn_mso_l_ex_ipsi, syn_mso_l_ex_contra  = excitatory_to_mso(mso_group=mso_group_left,
                                                                ipsi_group=anf_group_left,
                                                                contra_group=anf_group_right,
                                                                strength=str_e,
                                                                contra_delay=const_dt)

    syn_mso_r_ex_ipsi, syn_mso_r_ex_contra  = excitatory_to_mso(mso_group=mso_group_right,
                                                                ipsi_group=anf_group_right,
                                                                contra_group=anf_group_left,
                                                                strength=str_e,
                                                                contra_delay=const_dt)


    sp_mon_left = br.SpikeMonitor(mso_group_left)
    sp_mon_right = br.SpikeMonitor(mso_group_right)

    network = ([mso_group_left,
                mso_group_right,
                anf_group_left,
                anf_group_right,
                syn_mso_l_ex_ipsi,
                syn_mso_l_ex_contra,
                syn_mso_l_in_ipsi,
                syn_mso_l_in_contra,
                syn_mso_r_ex_ipsi,
                syn_mso_r_ex_contra,
                syn_mso_r_in_ipsi,
                syn_mso_r_in_contra,
                sp_mon_left,
                sp_mon_right]
               + gbc_group_left['neuron_groups']
               + gbc_group_right['neuron_groups'])

    run(duration, network, report=None)

    return {'spikes_left': np.asarray(sp_mon_left.t / second),
            'spikes_right': np.asarray(sp_mon_right.t / second),
            'n_neuron': n_neuron,
            'duration': duration}


def _call(func, kwargs):
    return func(**kwargs)


def run_grid(func, params, processes=None):
    """Run `func` for every combination of the values in `params`.

    Parameters
    ----------
    func : callable
        Called with one keyword argument per key of `params`. Must return a
        dict.
    params : dict
        Maps argument names to lists of values.
    processes : int, optional
        Number of worker processes (default: number of CPUs).

    Returns
    -------
    pandas.DataFrame
        One row per parameter combination, with the parameters and the
        entries of the returned dicts as columns.
    """
    keys = list(params)
    combos = [dict(zip(keys, values))
              for values in itertools.product(*(params[k] for k in keys))]

    # 'spawn' avoids problems with forking a process that already imported
    # brian2.
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(processes) as pool:
        results = pool.starmap(_call, [(func, c) for c in combos])

    return pandas.DataFrame([dict(c, **r) for c, r in zip(combos, results)])


if __name__ == '__main__':
    params = {'c_freq':[125],
              'itd': np.linspace(-1e-3, 1e-3, 15),
              'str_e':[20e-9],
              'str_i':np.linspace(0e-9, 20e-9, 5)}

    res = run_grid(run_exp, params)
    res.to_pickle(RESULT_FILE)
    print(f'Saved results to {RESULT_FILE}')
