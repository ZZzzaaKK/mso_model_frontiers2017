'''Plot the results of the inhibitory variation script

You need to previously run the inhibitory_variation.py
script so that the inhibitory_variation.pkl result file
is generated in the current working directory.

'''
import matplotlib.pyplot as plt
import numpy as np
import pandas

res = pandas.read_pickle('inhibitory_variation.pkl')


def calc_fr(spikes, n_neuron, start=0.045, stop=0.145):
    """Mean firing rate in sps per neuron between `start` and `stop`."""
    n_spikes = np.sum((spikes >= start) & (spikes <= stop))
    return n_spikes / n_neuron / (stop - start)


def gaus(x, a, x0, sigma, b):
    return a * np.exp(-(x - x0)**2 / (sigma**2)) + b

res['rate_left'] = [calc_fr(s, n) for s, n in zip(res.spikes_left, res.n_neuron)]
res['rate_right'] = [calc_fr(s, n) for s, n in zip(res.spikes_right, res.n_neuron)]
sel_curve = res[res.str_i == res.str_i.unique()[-2]]

fig, ax = plt.subplots(1, 1)
for strength in np.sort(res.str_i.unique()):
    sg = res[res.str_i == strength]
    ax.plot(sg.itd * 1e3, sg.rate_left, label=f'{strength * 1e9:.0f} nS')
ax.set_ylim(0, 90)
ax.set_ylabel('Firing rate / sps')
ax.set_xlabel('ITD / ms')
ax.set_yticks([0, 30, 60, 90])
ax.set_xlim(-1, 1)
ax.legend(title='Inhibitory strength')

fig.savefig('inhibitory_variation.png', dpi=150)
print('Saved plot to inhibitory_variation.png')
