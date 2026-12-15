"""The sputter wind in 1D.

A target at x = 0 emits cold metal atoms into 2 cm of argon at 1 Pa, refilled from a
reservoir at the far end. The wind pushes the argon away from the target: the argon density
after 0.1 ms, for three sputtered fluxes.
"""

import matplotlib.pyplot as plt
from plasmacoll.constants import BOLTZMANN

from gasdynamics import Boundary, GasDynamics

fill = 1.0 / (BOLTZMANN * 300.0)  # the argon density at 1 Pa and 300 K

fig, ax = plt.subplots()
for flux in (1e21, 1e22, 3e22):
    wind = GasDynamics.uniform(
        0.02,
        40,
        diffusion=0.3,
        thermal_conductivity=0.02,
        boundaries={
            "x_lower": Boundary.wall(300.0, metal_flux=flux, metal_energy=0.05),
            "x_upper": Boundary.inflow(1.0, 300.0),
        },
    )
    wind.set_uniform(1.0, 300.0)
    state = wind.run(1e-4)
    ax.plot(
        1e3 * state.x,
        state.gas_number / fill,
        label=f"{flux:.0e} m$^{{-2}}$ s$^{{-1}}$",
    )
ax.set(xlabel="x (mm)", ylabel="argon density / fill density", title="Sputter wind")
ax.legend(title="sputtered flux")
ax.grid(True)
