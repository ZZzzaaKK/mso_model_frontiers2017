'''
Copyright (C) 2014-2018  Jörg Encke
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

import brian2
import numpy as np
from brian2 import defaultclock, second


def set_fs(fs):
    defaultclock.dt = (1/fs) * second


def reset_defaultclock():
    """Kept for backwards compatibility; does nothing.

    In brian2 the clock cannot be set directly. Every new `brian2.Network`
    starts at t = 0 anyway, which is what `run` below relies on.
    """


reset = reset_defaultclock


def run(duration, objects, **kwargs):
    """Run a brian2 simulation

    This is a convenience function to easily
    run a brian network while also offering a flexible
    way of introducing Monitors.

    Parameters
    ----------
    duration : float
        Duration of the simulation in seconds.

    objects : list
        A collection of Brian objects to be simulated.

    export_dict : dict
        A dictionary of state trace to export. The Key gives
        the neuron group to read the state from and the value
        is a list of strings naming the state variables.
        {neuron1:['v', 'n']} for example would create state
        monitors for the variables v and n of neuron1

    **kwargs :
       Further kwargs ar passed to the brian network run function

    Returns
    -------
    If export_dict is given as a kwarg, The function returns a dictionary
    where the keys has been replaced by a pandas.DataFrame that contains
    the time and value treaces of the requested variables.

    """

    import pandas

    # If export_dict is given, create a number
    # of State Monitors for the requested variables
    monitor_objects = []
    monitor_dict = {}
    if "export_dict" in kwargs:
        export_dict = kwargs.pop("export_dict")

        for o, l in export_dict.items():
            monitor_dict[o] = []
            for i in l:
                monitor = brian2.StateMonitor(o, i, record=True)
                monitor_dict[o].append(monitor)
                monitor_objects.append(monitor)

    net = brian2.Network(*objects, *monitor_objects)

    kwargs.setdefault('report', 'text')
    kwargs.setdefault('report_period', 1 * second)

    net.run(
        duration*second,
        **kwargs
    )

    for o, l in monitor_dict.items():
        pds_dict = {}
        for i, m in enumerate(l):
            var_name = export_dict[o][i]
            data = np.asarray(getattr(m, var_name))
            pds_dict[var_name] = list(data)
        pds_dict['time'] = len(data) * [np.asarray(m.t / second)]
        pds_frame = pandas.DataFrame(pds_dict)
        monitor_dict[o] = pds_frame

    return monitor_dict
