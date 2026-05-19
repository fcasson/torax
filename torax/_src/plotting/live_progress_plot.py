# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Live plotting utilities for TORAX simulation progress."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from torax._src.orchestration import sim_state as sim_state_lib


@dataclass
class SimulationProgressPlotter:
  """Plots a few scalar diagnostics from accepted simulation states."""

  plt: any
  fig: any = field(init=False)
  axes: np.ndarray = field(init=False)
  _steps: list[int] = field(default_factory=list, init=False)
  _times: list[float] = field(default_factory=list, init=False)
  _dts: list[float] = field(default_factory=list, init=False)
  _te0: list[float] = field(default_factory=list, init=False)
  _ti0: list[float] = field(default_factory=list, init=False)
  _ne0: list[float] = field(default_factory=list, init=False)
  _outer_iterations: list[float] = field(default_factory=list, init=False)
  _time_line: any = field(init=False)
  _dt_line: any = field(init=False)
  _te_line: any = field(init=False)
  _ti_line: any = field(init=False)
  _ne_line: any = field(init=False)
  _iter_line: any = field(init=False)

  def __post_init__(self):
    self.plt.ion()
    self.fig, axes = self.plt.subplots(
        2,
        2,
        figsize=(10, 7),
        num='TORAX Live Progress',
    )
    self.axes = np.asarray(axes)

    self._time_line = self.axes[0, 0].plot([], [], color='C0')[0]
    self.axes[0, 0].set_title('Accepted Time')
    self.axes[0, 0].set_xlabel('Accepted step')
    self.axes[0, 0].set_ylabel('t [s]')

    self._dt_line = self.axes[0, 1].plot([], [], color='C1')[0]
    self.axes[0, 1].set_title('Time Step')
    self.axes[0, 1].set_xlabel('Accepted step')
    self.axes[0, 1].set_ylabel('dt [s]')
    self.axes[0, 1].set_yscale('log')

    self._te_line = self.axes[1, 0].plot([], [], label='T_e(0)', color='C2')[0]
    self._ti_line = self.axes[1, 0].plot([], [], label='T_i(0)', color='C3')[0]
    self.axes[1, 0].set_title('Core Center Temperature')
    self.axes[1, 0].set_xlabel('Accepted step')
    self.axes[1, 0].set_ylabel('keV')
    self.axes[1, 0].legend(loc='best')

    self._ne_line = self.axes[1, 1].plot([], [], label='n_e(0)', color='C4')[0]
    self._iter_line = self.axes[1, 1].plot(
        [], [], label='outer iters', color='C5'
    )[0]
    self.axes[1, 1].set_title('Center Density and Solver Work')
    self.axes[1, 1].set_xlabel('Accepted step')
    self.axes[1, 1].set_ylabel('n_e [m^-3] / iterations')
    self.axes[1, 1].legend(loc='best')

    self.fig.tight_layout()
    self.fig.show()

  def __call__(self, current_state: sim_state_lib.SimState) -> None:
    step = len(self._steps)
    self._steps.append(step)
    self._times.append(float(current_state.t))
    self._dts.append(max(float(current_state.dt), 1e-16))
    self._te0.append(float(current_state.core_profiles.T_e.value[0]))
    self._ti0.append(float(current_state.core_profiles.T_i.value[0]))
    self._ne0.append(float(current_state.core_profiles.n_e.value[0]))
    self._outer_iterations.append(
        float(current_state.solver_numeric_outputs.outer_solver_iterations)
    )

    x = self._steps
    self._time_line.set_data(x, self._times)
    self._dt_line.set_data(x, self._dts)
    self._te_line.set_data(x, self._te0)
    self._ti_line.set_data(x, self._ti0)
    self._ne_line.set_data(x, self._ne0)
    self._iter_line.set_data(x, self._outer_iterations)

    for axis in self.axes.reshape(-1):
      axis.relim()
      axis.autoscale_view()

    self.fig.canvas.draw_idle()
    self.fig.canvas.flush_events()
    self.plt.pause(0.001)

  def block_until_closed(self) -> None:
    self.plt.ioff()
    self.plt.show()
