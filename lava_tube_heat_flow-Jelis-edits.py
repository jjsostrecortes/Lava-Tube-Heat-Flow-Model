'''
1D heat flow model. Can calculate heat flow for basalt on the Moon or Earth. On the Moon, a two layer model (regolith and basalt) 
is used. The model includes a void space (cave) layer underneath the roof with boundary conditions at the roof-void and void-base
interfaces. For Earth, the model can also include a fracture layer (air-filled) within the roof to simulate fractures affecting heat
transfer. The model will automatically find the largest possible timestep that satisfies numerical stability conditions. Note that
each celestial body will take time to come to equilibrium depending on thickness of rock and regolith, so play with the day value
some and inspect the gif output. 

Author: Tyler Paladino

Modifications by: Jelis J. Sostre Cortes, January 2026.

Run from command line. 
Ex for Earth: 
python lava_tube_heat_flow.py --Earth --roof_thickness 5 --regolith_thickness 0 --void_thickness 10 --base_thickness 5 --fracture_thickness 0.5 --lower_boundary 273 --days 365

This will run an earth model for 365 days with a tube roof thickness of 5 meters, no regolith, a void space of 10 meters,
a base thickness of 5 meters, a fracture layer (air) of 0.5 meters at the top of the roof, and a lower boundary temperature of 273 K.
Use --fracture_position to place the fracture: 0=top (default), 0.5=middle of roof, 1=bottom (near void).

Ex. for Moon:
python lava_tube_heat_flow.py --Moon --roof_thickness 100 --regolith_thickness 5 --void_thickness 20 --base_thickness 50 --lower_boundary 45 --days 3650

This will run a Moon model for 3650 days with a tube roof thickness of 100 meters, 5 meters of regolith, a void space of 20 meters,
a base thickness of 50 meters, and a lower boundary temperature of 45 K.

Ex. for Earth with ERA5 surface boundary condition (radiative + convective + solar flux):
python lava_tube_heat_flow.py --Earth --roof_thickness 5 --regolith_thickness 0 --void_thickness 10 --base_thickness 5 --lower_boundary 273 --days 365 --ERA5_input_path data/ERA5_ts.nc --starting_date 2020-06-02_06:00 --repeat day

This uses ERA5 reanalysis data (ssrd, t2m) for surface forcing instead of the cosine temperature curve.

Output will be a .gif and a .csv in the same directory the code was run from. The .csv contains data
that can be visualzied in heat_flow_viz.py

Required packages:
imageio
matplotlib
numpy
pandas
tqdm
xarray (when using ERA5 surface boundary condition)
'''

import argparse
import datetime
import io
import os
import warnings

import imageio.v2 as imageio
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

def parse():
    parser = argparse.ArgumentParser()

    parser.add_argument("--Earth",
                        help="Set Earth to True",
                        action="store_true"
                        )
    
    parser.add_argument("--Moon",
                        help="Set Moon to True",
                        action="store_true"
                        )

    parser.add_argument("--roof_thickness", 
                        help="Set tube roof thickness in meters",
                        required = True)

    parser.add_argument("--regolith_thickness", 
                        help="Set regolith thickness in meters",
                        required = True)

    parser.add_argument("--void_thickness", 
                        help="Set void space (cave) thickness in meters",
                        required = True)

    parser.add_argument("--base_thickness", 
                        help="Set base thickness in meters (below void space). Use 0 for no base layer.",
                        required=True)

    parser.add_argument("--fracture_thickness", 
                        help="Set fracture layer thickness in meters (air-filled fractures in roof, Earth only)",
                        default = 0.0)

    parser.add_argument("--fracture_position",
                        help="Fracture placement within roof: fraction 0-1. 0=top (near surface), 0.5=middle, 1=bottom (near void). Default 0.",
                        type=float,
                        default=0.0)

    parser.add_argument("--lower_boundary", 
                        help="Set lower boundary. Either 45 K, 290 K, or T_basalt (Average of max/min temps from field)",
                        required = True)
    parser.add_argument("--days", 
                        help="Number of days to run model for",
                        required = True)
    parser.add_argument("--ERA5_input_path",
                        help="Path to ERA5 reanalysis timeseries data (ssrd, t2m). When provided, uses radiative+convective+solar surface BC instead of cosine forcing.",
                        required=False)
    parser.add_argument("--starting_date",
                        help="Starting date in format YYYY-MM-DD_HH:MM (UTC). Required when using ERA5_input_path.",
                        required=False)
    parser.add_argument("--repeat",
                        help="Time repetition when using ERA5: 'day' (repeat 1st 24h), 'year' (repeat 1st 365 days), or 'none'. Default 'none'.",
                        default="none",
                        required=False)
    inputs = parser.parse_args()

    return inputs

def calc_K(temp, vacuum=False):
    """Calculates thermal diffusivity using the emperical formula
    k = A+ B/T + CT^3 from Fujii et al. 1973. A, B, and C parameters are
    for basalt (also from Fujii et al. 1973)

    Parameters
    ----------
    temp : float
        Temperature value at some depth
    vacuum : bool, optional
        Whether the calculation is in vacuum or not, by default False

    Returns
    -------
    therm_diffusivity : float
        Thermal Diffusivity in units of m^2/s
    """
    if vacuum == False:
        A = 3.59e-3  # (cm^2/s)
        B = 1.65  # (cm^2 K/s)
        C = -0.68e-12  # (cm^2/s K^3)
    elif vacuum == True:
        A = 3.03e-3  # (cm^2/s)
        B = 1.30  # (cm^2 K/s)
        C = 1.93e-12  # (cm^2/s K^3)
    therm_diffusivity = A + (B / temp) + (C * temp**3)  # cm^2/s
    # print(therm_diffusivity/10000)
    return therm_diffusivity / 10000


def calc_K_regolith(conductivity, cp, density=1100):
    """Calculates thermal diffusivity from conductivity, specific heat,
    and density

    Parameters
    ----------
    conductivity : float
        Thermal conductivity
    cp : float
        Specific heat
    density : float
        Bulk rock density, by default 1100 (kg/m^3) (Hayne et al. 2013)

    Returns
    -------
    float
        _description_
    """
    return conductivity / (density * cp)


def calc_conductivity(T, Kc=3.4e-3, chi=2.7):
    """Calculate thermal conductivity based on eq. A4 from Hayne et al. 2017

    Parameters
    ----------
    T : array
        Temperature array (K)
    Kc : float
        Phonon conductivity, by default 3.4e-3 (W m^-1 K^-1)
    chi : float
        Radiative conductivity parameter, by default 2.7 (unitless)

    Returns
    -------
    float
        Thermal conductivity (W m^-1 K^-1)
    """
    return Kc * (1 + chi * (T / 350) ** 3)


def calc_conductivity_earth(T):
    """Calculate temperature dependent thermal conductivity for Earth basalt.
    Uses relation from Haenel and Zoth (1973), found accurate for basalt by Halbert and Parnell (2022).
    """
    return 3.6 - (0.49e-2 * T) + (0.61e-5 * T**2) + (2.58e-9 * T**3)


def calculate_radiative_heat_flux(T_ambient, T_surf, epsilon=0.95):
    """Calculates radiative heat flux at surface using Stefan-Boltzmann law.

    Args:
        T_ambient (float): Ambient/sky temperature (K)
        T_surf (float): Surface temperature (K)
        epsilon (float, optional): Emissivity. Defaults to 0.95.

    Returns:
        Q_rad (float): Radiative heat flux (W m^-2)
    """
    sigma = 5.67e-8  # Stefan-Boltzmann constant (W m^-2 K^-4)
    Q_rad = sigma * epsilon * (T_surf**4 - T_ambient**4)
    return Q_rad


def calculate_convective_heat_flux(T_ambient, T_surf, h=25):
    """Calculates convective heat flux above surface.

    Args:
        T_ambient (float): Ambient temperature (K)
        T_surf (float): Surface temperature (K)
        h (float): Convective heat transfer coefficient (W m^-2 K^-1)

    Returns:
        float: Convective heat flux (W m^-2)
    """
    return h * (T_surf - T_ambient)


def get_ERA5_at_ts(ds, timestep, start_time, repeat):
    """Gets ERA5 data at current timestep.

    Args:
        ds (xarray): ERA5 reanalysis data
        timestep (int): current timestep in seconds
        start_time (datetime): starting time of simulation (UTC)
        repeat (str): 'day', 'year', or 'none' for time repetition

    Returns:
        xarray Dataset: ERA5 data at the given timestep
    """
    if repeat == "day":
        timestep = timestep % (24 * 60 * 60)
    elif repeat == "year":
        timestep = timestep % (365 * 24 * 60 * 60)

    time_now = start_time + datetime.timedelta(seconds=timestep)
    return ds.sel(valid_time=time_now, method="nearest")


def calc_cp(T, c0=-3.6125, c1=2.7431, c2=2.3616e-3, c3=-1.234e-5, c4=8.9093e-9):
    """Calculate specific heat using heat capacity coefficients from
    Hayne et al. (2017) eq. A6 and table A1 using equations from Hemingway et al. (1981)
    and Ledlow et al. (1992)

    Parameters
    ----------
    T : array
        Temperature array (K)
    c0 : float, optional
        c0 specific heat equation coefficient, by default -3.6125 (J kg^-1 K^-1)
    c1 : float, optional
        c1 specific heat equation coefficient, by default 2.7431 (J kg^-1 K^-2)
    c2 : _type_, optional
        c2 specific heat equation coefficient, by default 2.3616e-3 J (kg^-1 K^-3)
    c3 : _type_, optional
        c3 specific heat equation coefficient, by default -1.234e-5 J (kg^-1 K^-4)
    c4 : _type_, optional
        c4 specific heat equation coefficient, by default 8.9093e-9 J (kg^-1 K^-5)

    Returns
    -------
    float
        Specific heat capacity (J kg^-1 K^-1)
    """
    return c0 + (c1 * T) + (c2 * T**2) + (c3 * T**3) + (c4 * T**4)


def calc_K_void(temp, vacuum=True):
    """Calculates thermal diffusivity for void space (air/vacuum).
    Uses very low thermal conductivity values appropriate for air or vacuum.
    NOTE: This is kept for backward compatibility but void space now uses convection.

    Parameters
    ----------
    temp : float
        Temperature value at some depth
    vacuum : bool, optional
        Whether the void is in vacuum (Moon) or has air (Earth), by default True

    Returns
    -------
    float
        Thermal Diffusivity in units of m^2/s
    """
    if vacuum:
        # For vacuum: very low thermal conductivity (~0.001 W/m/K for residual gas)
        # Using air properties at low pressure as approximation
        k_void = 0.001  # W/m/K (very low for vacuum)
        cp_void = 1000  # J/kg/K (specific heat of air)
        rho_void = 0.001  # kg/m^3 (very low density for vacuum)
    else:
        # For air at Earth conditions
        k_void = 0.025  # W/m/K (thermal conductivity of air at room temp)
        cp_void = 1000  # J/kg/K (specific heat of air)
        rho_void = 1.2  # kg/m^3 (density of air at room temp)
    
    # Thermal diffusivity = k / (rho * cp)
    return k_void / (rho_void * cp_void)


def calc_convective_h(T_surface, T_fluid, void_height, vacuum=False):
    """Calculate convective heat transfer coefficient for natural convection in void space.
    
    The void is a HORIZONTAL layer (roof above, base below). For Earth (air-filled):
    - If roof is hotter than air (or base hotter than air): use horizontal enclosed-layer
      correlations with L = void_height.
    - STABLE STRATIFICATION (hot roof, cold base): convection is suppressed; use
      conduction limit Nu = 1 so h = k_air/L. This is the typical lava-tube case.
    - UNSTABLE (hot base, cold roof): use horizontal layer Nu (e.g. Rayleigh-Bénard).
    For Moon (vacuum), convection is negligible.
    
    Parameters
    ----------
    T_surface : float
        Surface temperature (K) — roof or base interface
    T_fluid : float
        Fluid (air) temperature in void (K)
    void_height : float
        Height of void space (m) - characteristic length
    vacuum : bool, optional
        Whether void is in vacuum (Moon) or has air (Earth), by default False
    
    Returns
    -------
    float
        Convective heat transfer coefficient (W/m²·K)
    """
    if vacuum:
        return 0.001  # W/m²·K
    
    T_mean = (T_surface + T_fluid) / 2
    k_air = 0.02414 + 7.8e-5 * (T_mean - 273.15)
    mu_air = 1.846e-5 * (T_mean / 273.15)**0.7
    rho_air = 1.225 * (273.15 / T_mean)
    cp_air = 1005.0
    beta = 1.0 / T_mean
    g = 9.81
    nu = mu_air / rho_air
    alpha = k_air / (rho_air * cp_air)
    delta_T = abs(T_surface - T_fluid)
    
    if delta_T < 0.1:
        # Conduction limit: h = k_air / L (Nu = 1)
        return max(k_air / void_height, 1.0)
    
    Ra = (g * beta * delta_T * void_height**3) / (nu * alpha)
    
    # Horizontal layer: heated from below (unstable) vs heated from above (stable).
    # We don't have both surfaces here — we get one h for roof-void and one for base-void.
    # Use effective Nu for "enclosed horizontal layer" with L = void_height.
    # When T_surface > T_fluid: heat into fluid (e.g. hot roof); when T_fluid > T_surface: heat out.
    # For the cavity as a whole: if roof hot and base cold → stable → Nu ≈ 1.
    # So use Nu = 1 (conduction) as default for horizontal air layer in caves to avoid
    # overestimating convection; optional: use correlation only for unstable case.
    # Hollands et al. type: for horizontal layer Nu = 1 + ... for low Ra; we use Nu = 1 to be conservative.
    Nu = 1.0
    
    # Optional: allow weak convection for large unstable Ra (e.g. hot base scenario)
    # Nu = max(1.0, 0.2 * Ra**0.25) then clamp Nu to avoid huge h
    if Ra > 1e3:
        Nu = max(Nu, min(0.2 * Ra**0.25, 5.0))
    
    h = Nu * k_air / void_height
    h = max(1.0, min(h, 15.0))  # W/m²·K — conservative for cave air
    return h


# Stefan-Boltzmann constant (W/m²·K⁴)
STEFAN_BOLTZMANN = 5.670374419e-8


def calc_radiative_h(T_mean, emissivity=0.3):
    """Linearized radiative heat transfer coefficient for surface-to-cavity radiation.
    
    q_rad = ε*σ*(T1^4 - T2^4) ≈ h_rad*(T1-T2) for small ΔT, with h_rad = 4*ε*σ*T_mean^3.
    Uses modest emissivity (0.3) so convection remains dominant (~70-85% of total).
    
    Parameters
    ----------
    T_mean : float
        Mean temperature (K)
    emissivity : float, optional
        Surface emissivity (0-1). Default 0.3 keeps radiation secondary to convection.
    
    Returns
    -------
    float
        h_rad in W/m²·K
    """
    return 4.0 * emissivity * STEFAN_BOLTZMANN * (T_mean ** 3)


def calc_radiative_flux(T_surface, T_void, emissivity=0.3):
    """Radiative heat flux from surface to void (W/m²). Positive = heat into void."""
    return emissivity * STEFAN_BOLTZMANN * (T_surface**4 - T_void**4)


def calc_void_temperature_convection(T_roof, T_base, void_height, T_void_prev, dt, vacuum=False):
    """Calculate void space temperature using convection + radiation model.
    
    Assumes void is well-mixed (uniform temperature) and exchanges heat
    with roof and base through convection (dominant) and radiation (secondary).
    For Earth (air-filled), both mechanisms apply. For Moon (vacuum), radiation only.
    
    Parameters
    ----------
    T_roof : float
        Temperature at roof-void interface (K)
    T_base : float
        Temperature at void-base interface (K)
    void_height : float
        Height of void space (m)
    T_void_prev : float
        Previous void temperature (K)
    dt : float
        Timestep (s)
    vacuum : bool, optional
        Whether void is in vacuum, by default False
    
    Returns
    -------
    float
        New void temperature (K)
    """
    if vacuum:
        # In vacuum, use radiation-dominated heat transfer (simplified)
        return (T_roof + T_base) / 2
    
    # Air properties
    T_mean = (T_roof + T_base + T_void_prev) / 3
    rho_air = 1.225 * (273.15 / T_mean)  # kg/m³
    cp_air = 1005.0  # J/kg·K
    
    # Convective heat transfer coefficients (dominant)
    h_roof = calc_convective_h(T_roof, T_void_prev, void_height, vacuum=False)
    h_base = calc_convective_h(T_base, T_void_prev, void_height, vacuum=False)
    
    # Heat flux from roof and base: convection + radiation (W/m²)
    # Convection: Q = h*(T_surface - T_void), positive when surface hotter
    # Radiation: Q = ε*σ*(T_surface^4 - T_void^4), same sign convention
    Q_roof = h_roof * (T_roof - T_void_prev) + calc_radiative_flux(T_roof, T_void_prev)
    Q_base = h_base * (T_base - T_void_prev) + calc_radiative_flux(T_base, T_void_prev)
    
    # Net heat flux (positive = heating void)
    Q_net = Q_roof + Q_base
    
    # Energy balance: dE = Q_net * dt = rho * cp * void_height * dT  (per unit area)
    dT = Q_net * dt / (rho_air * cp_air * void_height)
    
    # Cap dT per step to avoid instability (e.g. limit to fraction of roof-base gap)
    T_range = abs(T_roof - T_base)
    if T_range > 1.0:
        dT = np.clip(dT, -0.2 * T_range, 0.2 * T_range)
    
    T_void_new = T_void_prev + dT
    
    # Keep void within physical bounds (between roof and base)
    T_low = min(T_roof, T_base)
    T_high = max(T_roof, T_base)
    T_void_new = np.clip(T_void_new, T_low - 5.0, T_high + 5.0)
    
    return float(T_void_new)


def calc_cos_eq(temps, times):
    """Calculate parameters for equation of cosine function with the form of:
    y = A*cos(pi/p * (x-h)) + k

    Parameters
    ----------
    temps : list
        list with length of 2. 0th element is max temp, 1st element is min temp
    times : list
        list with length of 2. 0th element is max time, 1st element is min time

    Returns
    -------
    A_func : int
        Amplitude of Cosine
    k_func : int
        Vertial shift of Cosine
    p_func : int
        Period of Cosine
    h_func : int
        Phase shift of Cosine
    """
    # Calculating parameters for cosine eq.
    A_func = abs((temps[0] - temps[1]) / 2)
    k_func = (temps[0] + temps[1]) / 2
    p_func = times[0] - times[1]
    h_func = times[1]
    return A_func, k_func, p_func, h_func


def get_penetration_depth(temp_arr, bulk_temp, threshold=1):
    """Calculates the deepest location where temperature penetrates.
    Threshold allows one to tune how large of a change must occur between
    grid points to be deemed significant

    Parameters
    ----------
    temp_arr : arr
        Temperature array (K)
    threshold : int, optional
        Threshold temperature, by default 1 K

    Returns
    -------
    int
        Index of greatest penetration depth
    """
    # Find difference between each value and bulk rock temperature
    # Add 0 to bottom to maintain length
    # diff = abs(np.diff(temp_arr,prepend=0))
    diff = temp_arr - bulk_temp

    # Find all indices where above difference is greater than threshold
    penetration_depths = np.where(diff >= threshold)

    # Convert 1st element (the only element) to list
    pdep_list = penetration_depths[0].tolist()

    if not (pdep_list):
        return 0
    else:
        # Get last value since we care about the deepest change
        return pdep_list[-1]


def find_reg_depth_idx(roof_thick, dom_len, dom_arr):
    """Creates a boolean that contains 1 for basalt and
    0 for regolith. Calculates what proportion of the domain is
    basalt or regolith

    Parameters
    ----------
    roof_thick : int
        Roof thickness
    dom_len : int
        Length of domain
    dom_arr : array
        grid array

    Returns
    -------
    bool
        Regolith boolean list
    """
    # Set list up to track what material we're in
    # 1 = basalt, 0 = regolith
    reg_bool = np.ones_like(dom_arr)

    # If roof thickness is the same as domain length, there is no regolith
    # Return bool of only 1s.
    if roof_thick == dom_len:
        return reg_bool
    else:
        # Set from 0th element to correct portion of x that has regolith equal to 0
        reg_bool[len(dom_arr) - round(len(dom_arr) / (dom_len / roof_thick)) :: -1] = 0

        return reg_bool


def find_material_idx(regolith_thick, roof_thick, void_thick, base_thick, fracture_thick, fracture_position, dom_arr):
    """Creates arrays that track material type at each grid point.
    0 = regolith, 1 = basalt (roof), 2 = void, 3 = basalt (base), 4 = fracture (air)

    Parameters
    ----------
    regolith_thick : float
        Regolith thickness
    roof_thick : float
        Roof thickness
    void_thick : float
        Void space thickness
    base_thick : float
        Base thickness
    fracture_thick : float
        Fracture layer thickness (air-filled, within roof)
    fracture_position : float
        Fraction 0-1: where fracture top starts within roof. 0=top, 0.5=middle, 1=bottom
    dom_arr : array
        Grid array

    Returns
    -------
    material_arr : array
        Array with material type at each grid point
    surface_fracture_idx : int
        Index of surface/regolith-fracture interface (top of fracture)
    fracture_roof_idx : int
        Index of fracture-roof interface (bottom of fracture)
    roof_void_idx : int
        Index of roof-void interface
    void_base_idx : int
        Index of void-base interface
    """
    material_arr = np.zeros_like(dom_arr, dtype=int)
    
    # Calculate cumulative depths
    # Structure: regolith -> [roof basalt] -> [fracture at fracture_position] -> [roof basalt] -> void -> base
    # fracture_position: 0=top of roof, 1=bottom of roof. Fracture sits within roof.
    regolith_end = regolith_thick
    roof_end = regolith_thick + roof_thick
    void_end = regolith_thick + roof_thick + void_thick
    base_end = regolith_thick + roof_thick + void_thick + base_thick

    # Fracture placement: position in [0,1] gives depth of fracture top within roof
    # 0 = top (right after regolith), 1 = bottom (just above void)
    if fracture_thick > 0:
        pos = np.clip(fracture_position, 0.0, 1.0)
        avail = roof_thick - fracture_thick  # Space for fracture to move
        fracture_start = regolith_end + pos * max(avail, 0)
        fracture_end = fracture_start + fracture_thick
    else:
        fracture_start = regolith_end
        fracture_end = regolith_end
    
    # Find indices for each interface
    if fracture_thick > 0:
        # Surface/regolith to fracture interface (top of fracture)
        surface_fracture_idx = np.argmin(np.abs(dom_arr - fracture_start))
        # Fracture to roof interface (bottom of fracture)
        fracture_roof_idx = np.argmin(np.abs(dom_arr - fracture_end))
        # Roof to void interface
        roof_void_idx = np.argmin(np.abs(dom_arr - roof_end))
    else:
        surface_fracture_idx = None
        fracture_roof_idx = None
        roof_void_idx = np.argmin(np.abs(dom_arr - (regolith_thick + roof_thick)))  # This is the roof-void interface
    void_base_idx = np.argmin(np.abs(dom_arr - void_end))
    
    # Assign material types
    for i, x_pos in enumerate(dom_arr):
        if x_pos <= regolith_end:
            material_arr[i] = 0  # regolith
        elif x_pos <= roof_end:
            # Within roof: check if in fracture zone
            if fracture_thick > 0 and fracture_start <= x_pos < fracture_end:
                material_arr[i] = 4  # fracture (air)
            else:
                material_arr[i] = 1  # basalt (roof)
        elif x_pos <= void_end:
            material_arr[i] = 2  # void
        elif x_pos <= base_end:
            material_arr[i] = 3  # basalt (base)
        else:
            material_arr[i] = 3  # basalt (base) - extend to end of domain
    
    return material_arr, surface_fracture_idx, fracture_roof_idx, roof_void_idx, void_base_idx


def calc_dtmax(dx_step, therm_diff):
    """Calculates the maximum timestep value based off the spatial resolution
    and the thermal diffusivity

    Parameters
    ----------
    dx_step : float
        Spatial resolution in meters
    therm_diff : float
        Thermal diffusivity in m^2/s

    Returns
    -------
    float
        Maximum timestep to not be exceeded
    """
    return (dx_step**2) / (2 * therm_diff)

def find_best_dt(lower_t_bound, del_x, temp_min, temp_max, args):
    """Precompute possible timestep values and find the largest timestep that satisfies numerical conditions.

    Parameters
    ----------
    lower_t_bound : float
        lower boundary temperature [K]
    del_x : float
        spatial resolution [m]
    temp_min : float
        minimum temperature in entire model domain [K]
    temp_max : float
        Maximum temperature in entire model domain [K]
    args : Namespace
        Parsed in arguments

    Returns
    -------

    best_dt : float
        Best dt value (largest without violating any numerical conditions)
    """    
    # Generate range of timesteps to test in log space. 
    dt_range_test = np.logspace(1, 9, 1000)
    print("Finding optimal dt value")
    # for dt in tqdm(dt_range_test):

    # Create list of temperatures based on lowest to highest temps in domain
    if lower_t_bound < temp_min:
        T_list = np.linspace(lower_t_bound, temp_max, 100000)
    else:
        T_list = np.linspace(temp_min, temp_max, 100000)

    if args.Earth:
        K_rock = calc_K(T_list, vacuum=False)
        dtmax_rock = calc_dtmax(del_x, K_rock)
        rock_bool = dt_range_test <= np.min(dtmax_rock)
        combined_bool = rock_bool
        void_thick = float(getattr(args, 'void_thickness', 0))
        fracture_thick = float(getattr(args, 'fracture_thickness', 0))
        if void_thick > 0:
            K_void = calc_K_void(T_list, vacuum=False)
            void_bool = dt_range_test <= np.min(calc_dtmax(del_x, K_void))
            combined_bool = combined_bool & void_bool
        if fracture_thick > 0:
            K_fracture = calc_K_void(T_list, vacuum=False)
            fracture_bool = dt_range_test <= np.min(calc_dtmax(del_x, K_fracture))
            combined_bool = combined_bool & fracture_bool
        candidates = np.where(combined_bool)[0]
        if len(candidates) == 0:
            raise ValueError("No stable timestep found. Try smaller --nx (finer grid) or check domain setup.")
        best_dt_idx = candidates[-1]
        
    elif args.Moon:
        K_rock = calc_K(T_list, vacuum=True)
        K_reg = calc_K_regolith(calc_conductivity(T_list), calc_cp(T_list))
        dtmax_rock = calc_dtmax(del_x, K_rock)
        dtmax_reg = calc_dtmax(del_x, K_reg)
        rock_bool = dt_range_test <= np.min(dtmax_rock)
        reg_bool = dt_range_test <= np.min(dtmax_reg)
        combined_bool = rock_bool & reg_bool
        void_thick = float(getattr(args, 'void_thickness', 0))
        if void_thick > 0:
            K_void = calc_K_void(T_list, vacuum=True)
            void_bool = dt_range_test <= np.min(calc_dtmax(del_x, K_void))
            combined_bool = combined_bool & void_bool
        candidates = np.where(combined_bool)[0]
        if len(candidates) == 0:
            raise ValueError("No stable timestep found. Try smaller --nx (finer grid) or check domain setup.")
        best_dt_idx = candidates[-1]

        
    #best_dt = dt_range_test[best_dt_idx]
    best_dt = dt_range_test[best_dt_idx] * 0.99  # 1% safety margin
    return best_dt

def main():
    ############################# Define inputs ########################################
    
    cmd_inputs = parse()
    # Regolith thickness
    regolith_thickness = float(cmd_inputs.regolith_thickness) # Should be 0 for Earth
    # Tube roof thickness
    tube_roof = float(cmd_inputs.roof_thickness)
    # Void space thickness
    void_thickness = float(cmd_inputs.void_thickness)
    # Base thickness
    base_thickness = float(cmd_inputs.base_thickness)
    # Fracture layer thickness (air-filled, within roof, Earth only)
    fracture_thickness = float(cmd_inputs.fracture_thickness)
    fracture_position = float(getattr(cmd_inputs, "fracture_position", 0.0))
    if fracture_thickness > 0:
        if fracture_thickness > tube_roof:
            raise ValueError(f"fracture_thickness ({fracture_thickness}) cannot exceed roof_thickness ({tube_roof})")
        if not (0 <= fracture_position <= 1):
            warnings.warn(f"fracture_position {fracture_position} clamped to [0,1]")

    # Days to run model for
    days = int(cmd_inputs.days)
    # Convert to seconds
    total_time = 24 * 60 * 60 * days
    if cmd_inputs.Earth:
        # Max and min diurnal temps/times from UAS data (median from day and night).
        max_temp = 68 + 273.15  # (K)
        max_temp_time = 15 * 60 * 60  # (seconds since midnight)
        min_temp = 1 + 273.15  # (K)
        min_temp_time = 5 * 60 * 60 # (seconds since midnight)
    elif cmd_inputs.Moon:
        # Max and min diurnal temps/times from Diviner data.
        max_temp = 356.43  # (K) Williams et al. 2017 over Highland 1
        max_temp_time = ((29.53 / 2) * 24 * 60 * 60)  # (seconds since midnight) https://svs.gsfc.nasa.gov/12739
        min_temp = 87.76  # (K) Williams et al. 2017 over Highland 1
        min_temp_time = 0  # (seconds since midnight)


    # Total length of domain in meters
    # Structure: regolith -> fracture (air, near top surface) -> roof (below fracture) -> void -> base
    # Note: fracture is within the roof, so total roof thickness includes fracture space
    L = regolith_thickness + tube_roof + void_thickness + base_thickness

    # Number of grid points
    nx = 80  # Increased to better resolve multiple layers

    #  Space array + grid spacing
    x, dx = np.linspace(0, L, nx, retstep=True)

    # Find which parts of domain are regolith (for backward compatibility)
    regolith_bool = find_reg_depth_idx(tube_roof, regolith_thickness + tube_roof, x)

    # Find material types and interface indices
    material_arr, surface_fracture_idx, fracture_roof_idx, roof_void_idx, void_base_idx = find_material_idx(
        regolith_thickness, tube_roof, void_thickness, base_thickness, fracture_thickness, fracture_position, x
    )

    # Bulk rock temperature.
    T_basalt = (max_temp + min_temp) / 2  # (K)

    # Set lower boundary of model to either the middle between max and min temperature or as boundary set in args
    if cmd_inputs.lower_boundary == "T_basalt":
        lower_boundary = T_basalt
    else:
        lower_boundary = float(cmd_inputs.lower_boundary)
        
    ######################## Compute time & temperature arrays ############################
    
    # Precompute smallest timestep value that satisfies numerical requirements
    dt = find_best_dt(lower_boundary,dx,min_temp,max_temp,cmd_inputs)

    # Create time array based on dt
    nt = np.arange(1, total_time, dt)
    print("dt=" + str(dt))
    print("dx=" + str(dx))

    # Get cosine equation parameters for upper boundary temperature forcing (used when ERA5 not provided)
    A, k, p, h = calc_cos_eq([max_temp, min_temp], [max_temp_time, min_temp_time])
    # Create temperature curve. This is what will be referenced to set the upper boundary at every timestep
    temp_curve = -A * np.cos((np.pi / p) * (nt - h)) + k

    # ERA5 surface boundary condition (radiative + convective + solar flux)
    use_ERA5_surface_bc = cmd_inputs.ERA5_input_path is not None
    ERA5_ds = None
    start_dt = None
    repeat = getattr(cmd_inputs, "repeat", "none") or "none"
    if use_ERA5_surface_bc:
        if not cmd_inputs.starting_date:
            raise ValueError("--starting_date is required when using --ERA5_input_path")
        start_dt = datetime.datetime.strptime(cmd_inputs.starting_date, "%Y-%m-%d_%H:%M")
        ERA5_ds = xr.open_dataset(cmd_inputs.ERA5_input_path)
        if start_dt + datetime.timedelta(days=days) > pd.to_datetime(ERA5_ds.valid_time.max().data).to_pydatetime():
            raise ValueError(
                f"Simulation end date ({start_dt + datetime.timedelta(days=days)}) is beyond ERA5 dataset range "
                f"({pd.to_datetime(ERA5_ds.valid_time.max().data).to_pydatetime()})."
            )
        print("Using ERA5 surface boundary condition (radiative + convective + solar flux)")

    # Create temperature array to model on. Make same length as x domain. Set all values equal to basalt temp to start
    T = np.ones_like(x) * T_basalt

    # Upper boundary condition before loop
    if use_ERA5_surface_bc:
        ERA5_init = get_ERA5_at_ts(ERA5_ds, nt[0], start_dt, repeat)
        T[0] = float(ERA5_init.t2m.data)  # Initialize with ERA5 2m temperature
    else:
        T[0] = temp_curve[0]  # (K)
    
    # Initialize void space temperature (well-mixed assumption)
    # Find void space indices
    if roof_void_idx is not None and void_base_idx is not None:
        void_start_idx = roof_void_idx + 1
        void_end_idx = void_base_idx - 1
        # Ensure indices are valid
        if void_start_idx < len(T) and void_end_idx < len(T) and void_start_idx <= void_end_idx:
            # Initialize void with average of roof and base temperatures
            T_void = (T_basalt + lower_boundary) / 2
            # Set all void grid points to same temperature (well-mixed)
            for i in range(void_start_idx, void_end_idx + 1):
                if i < len(T):
                    T[i] = T_void
        else:
            void_start_idx = None
            void_end_idx = None
    else:
        void_start_idx = None
        void_end_idx = None

    # Initialize fracture space temperature (well-mixed, convective+radiative like void)
    if fracture_thickness > 0 and surface_fracture_idx is not None and fracture_roof_idx is not None:
        fracture_pts = np.where(material_arr == 4)[0]
        if len(fracture_pts) > 0:
            fracture_start_idx = fracture_pts[0]
            fracture_end_idx = fracture_pts[-1]
            T_fracture_init = (T_basalt + T[0]) / 2  # Between surface and bulk
            for i in range(fracture_start_idx, fracture_end_idx + 1):
                if i < len(T):
                    T[i] = T_fracture_init
        else:
            fracture_start_idx = None
            fracture_end_idx = None
    else:
        fracture_start_idx = None
        fracture_end_idx = None

    ############################### Heat flow model computation ##############################

    # Set up plots
    fig, ax = plt.subplots(1, 1)
    fig.tight_layout(pad=1.8)
    ax.set_ylabel("Depth [m]")
    ax.set_xlabel("Temperature [K]")
    ax.grid(visible=True)

    # ax[1].set_xlabel("Time [years]")
    # ax[1].set_ylabel("Temperature [K]")


    images = []
    T_surf = []
    count = 0
    # Loop through time
    for ti, ts in enumerate(tqdm(nt)):
        # Separate counter for outputs
        count += 1
        
        # Setup new temperature array for future time. Fill with zeros
        Tnew = np.zeros_like(T)
        
        # Loop through space using finite difference explicit discretization of Diffusion Eq.
        for i in range(1, nx - 1):
            # Handle interface points separately with special boundary conditions
            # Only handle if interface is not at domain boundaries
            
            # Surface/regolith-fracture interface (if fractures exist) - convective + radiative like void
            if fracture_thickness > 0 and surface_fracture_idx is not None and fracture_start_idx is not None and i == surface_fracture_idx and surface_fracture_idx > 0 and surface_fracture_idx < nx - 1:
                T_fracture = T[fracture_start_idx]  # Well-mixed fracture temperature
                fracture_height = fracture_thickness
                h_conv = calc_convective_h(T[i - 1], T_fracture, fracture_height, vacuum=cmd_inputs.Moon)
                h_eff = h_conv
                if cmd_inputs.Earth:
                    T_mean = (T[i - 1] + T_fracture) / 2
                    h_rad = calc_radiative_h(T_mean)
                    h_eff = h_conv + h_rad
                if material_arr[i - 1] == 0:  # regolith
                    k_solid = calc_conductivity(T[i - 1])  # W/m/K
                else:
                    if cmd_inputs.Earth:
                        k_solid = calc_K(T[i - 1], vacuum=False) * 2000 * 800
                    else:
                        k_solid = calc_K(T[i - 1], vacuum=True) * 2000 * 800
                k_over_dx = k_solid / dx
                Tnew[i] = (k_over_dx * T[i - 1] + h_eff * T_fracture) / (k_over_dx + h_eff)
                continue
            # Fracture-roof interface (if fractures exist) - convective + radiative like void
            elif fracture_thickness > 0 and fracture_roof_idx is not None and fracture_end_idx is not None and i == fracture_roof_idx and fracture_roof_idx > 0 and fracture_roof_idx < nx - 1:
                T_fracture = T[fracture_end_idx]  # Well-mixed fracture temperature
                fracture_height = fracture_thickness
                h_conv = calc_convective_h(T[i + 1], T_fracture, fracture_height, vacuum=cmd_inputs.Moon)
                h_eff = h_conv
                if cmd_inputs.Earth:
                    T_mean = (T[i + 1] + T_fracture) / 2
                    h_rad = calc_radiative_h(T_mean)
                    h_eff = h_conv + h_rad
                if cmd_inputs.Earth:
                    k_roof = calc_K(T[i + 1], vacuum=False) * 2000 * 800
                else:
                    k_roof = calc_K(T[i + 1], vacuum=True) * 2000 * 800
                k_over_dx = k_roof / dx
                Tnew[i] = (k_over_dx * T[i + 1] + h_eff * T_fracture) / (k_over_dx + h_eff)
                continue
            # Roof-void interface - use convective heat transfer
            elif i == roof_void_idx and roof_void_idx > 0 and roof_void_idx < nx - 1:
                # Get void temperature (well-mixed, use first void grid point)
                void_start_idx = roof_void_idx + 1
                if void_start_idx < len(T):
                    T_void = T[void_start_idx]  # Well-mixed void temperature
                else:
                    T_void = T_basalt
                
                # Heat transfer: convection (dominant) + radiation (secondary)
                void_height = void_thickness
                h_conv = calc_convective_h(T[i - 1], T_void, void_height, vacuum=cmd_inputs.Moon)
                h_eff = h_conv
                if cmd_inputs.Earth:
                    T_mean = (T[i - 1] + T_void) / 2
                    h_rad = calc_radiative_h(T_mean)
                    h_eff = h_conv + h_rad  # convection dominant, radiation adds
                
                if cmd_inputs.Earth:
                    k_roof = calc_K(T[i - 1], vacuum=False) * 2000 * 800
                else:
                    k_roof = calc_K(T[i - 1], vacuum=True) * 2000 * 800
                
                # Boundary condition: k_roof*(T[i-1]-T[i])/dx = h_eff*(T[i]-T_void)
                k_over_dx = k_roof / dx
                Tnew[i] = (k_over_dx * T[i - 1] + h_eff * T_void) / (k_over_dx + h_eff)
                continue
            elif i == void_base_idx and void_base_idx > 0 and void_base_idx < nx - 1:
                # Void-base interface - use convective heat transfer
                # Get void temperature (well-mixed, use last void grid point)
                void_end_idx = void_base_idx - 1
                if void_end_idx >= 0:
                    T_void = T[void_end_idx]  # Well-mixed void temperature
                else:
                    T_void = T_basalt
                
                # Heat transfer: convection (dominant) + radiation (secondary)
                void_height = void_thickness
                h_conv = calc_convective_h(T[i + 1], T_void, void_height, vacuum=cmd_inputs.Moon)
                h_eff = h_conv
                if cmd_inputs.Earth:
                    T_mean = (T[i + 1] + T_void) / 2
                    h_rad = calc_radiative_h(T_mean)
                    h_eff = h_conv + h_rad
                
                if cmd_inputs.Earth:
                    k_base = calc_K(T[i + 1], vacuum=False) * 2000 * 800
                else:
                    k_base = calc_K(T[i + 1], vacuum=True) * 2000 * 800
                
                # Boundary condition: k_base*(T[i+1]-T[i])/dx = h_eff*(T_void - T[i])
                k_over_dx = k_base / dx
                Tnew[i] = (k_over_dx * T[i + 1] + h_eff * T_void) / (k_over_dx + h_eff)
                continue
                
            # Determine material type and calculate thermal diffusivity
            material = material_arr[i]
            
            if material == 0:  # regolith
                K = calc_K_regolith(calc_conductivity(T[i]), calc_cp(T[i]))
            elif material == 1:  # basalt (roof)
                # If we're on Earth
                if cmd_inputs.Earth:
                    K = calc_K(T[i], vacuum=False)
                # If we're on the Moon
                elif cmd_inputs.Moon:
                    K = calc_K(T[i], vacuum=True)
            elif material == 2:  # void space - skip standard finite difference, will use convection model
                # Void space is well-mixed, skip standard conduction update
                # Temperature will be updated using convection model after the loop
                continue
            elif material == 4:  # fracture (air) - skip standard FD, use convective+radiative model like void
                continue
            elif material == 3:  # basalt (base)
                # If we're on Earth
                if cmd_inputs.Earth:
                    K = calc_K(T[i], vacuum=False)
                # If we're on the Moon
                elif cmd_inputs.Moon:
                    K = calc_K(T[i], vacuum=True)

            # Double check we're not violating maximum timestep condition
            dtmax = calc_dtmax(dx, K)
            if dt >= dtmax:
                warnings.warn("timestep: " + str(dt) + " is greater than " + str(dtmax))

            # forward explicit finite difference approximation (the model!)
            Tnew[i] = T[i] + K * dt * ((T[i + 1] - (2 * T[i]) + T[i - 1]) / dx**2)
        
        # Once all temperatures have been calcualted at every location, reinforce boundary conditions
        if use_ERA5_surface_bc:
            # Surface boundary: radiative + convective + solar flux (ghost node method)
            ERA5_now = get_ERA5_at_ts(ERA5_ds, ts, start_dt, repeat)
            T_ambient = float(ERA5_now.t2m.data)
            Q_rad = calculate_radiative_heat_flux(T_ambient, T[0])
            Q_conv = calculate_convective_heat_flux(T_ambient, T[0], h=25)
            Q_solar = float(ERA5_now.ssrd.data) / 3600  # J/m^2 to W/m^2
            # Conductivity and diffusivity at surface for ghost node
            if cmd_inputs.Earth:
                conductivity = calc_conductivity_earth(T[0])
                K_ghost = calc_K(T[0], vacuum=False)
            elif cmd_inputs.Moon:
                conductivity = calc_conductivity(T[0])
                if material_arr[0] == 0:  # regolith
                    K_ghost = calc_K_regolith(calc_conductivity(T[0]), calc_cp(T[0]))
                else:
                    K_ghost = calc_K(T[0], vacuum=True)
            T_ghost_top = T[1] - (((2 * dx) / conductivity) * (Q_rad + Q_conv - Q_solar))
            Tnew[0] = T[0] + K_ghost * dt * ((T[1] - (2 * T[0]) + T_ghost_top) / dx**2)
        else:
            Tnew[0] = temp_curve[ti]
        Tnew[-1] = lower_boundary
        
        # Update void space temperature using convection model (well-mixed assumption)
        # Do this AFTER boundary conditions are set so we use updated interface temperatures
        if (void_start_idx is not None and void_end_idx is not None and 
            roof_void_idx is not None and void_base_idx is not None and
            void_start_idx < len(Tnew) and void_end_idx < len(Tnew) and
            void_start_idx <= void_end_idx):
            
            # Get temperatures at interfaces (use Tnew after boundary conditions applied)
            # For roof interface, use the temperature at roof-void boundary
            if roof_void_idx < len(Tnew):
                T_roof_interface = Tnew[roof_void_idx]
            else:
                T_roof_interface = T_basalt
            
            # For base interface, use the temperature at void-base boundary
            if void_base_idx < len(Tnew):
                T_base_interface = Tnew[void_base_idx]
            else:
                T_base_interface = lower_boundary
            
            # Current void temperature (well-mixed, use first void point from previous timestep)
            T_void_prev = T[void_start_idx] if void_start_idx < len(T) else T_basalt
            
            # Calculate new void temperature using convection
            T_void_new = calc_void_temperature_convection(
                T_roof_interface, T_base_interface, void_thickness, 
                T_void_prev, dt, vacuum=cmd_inputs.Moon
            )
            
            # Set all void grid points to same temperature (well-mixed)
            for j in range(void_start_idx, void_end_idx + 1):
                if j < len(Tnew):
                    Tnew[j] = T_void_new

        # Update fracture space temperature using convection model (well-mixed, like void)
        if (fracture_thickness > 0 and fracture_start_idx is not None and fracture_end_idx is not None and
            surface_fracture_idx is not None and fracture_roof_idx is not None and
            fracture_start_idx < len(Tnew) and fracture_end_idx < len(Tnew) and
            fracture_start_idx <= fracture_end_idx):
            T_surf_fracture = Tnew[surface_fracture_idx] if surface_fracture_idx < len(Tnew) else T_basalt
            T_fracture_roof = Tnew[fracture_roof_idx] if fracture_roof_idx < len(Tnew) else T_basalt
            T_fracture_prev = T[fracture_start_idx] if fracture_start_idx < len(T) else T_basalt
            T_fracture_new = calc_void_temperature_convection(
                T_surf_fracture, T_fracture_roof, fracture_thickness,
                T_fracture_prev, dt, vacuum=False  # Fracture is air-filled (Earth)
            )
            for j in range(fracture_start_idx, fracture_end_idx + 1):
                if j < len(Tnew):
                    Tnew[j] = T_fracture_new

        # Set current T equal to Tnew
        T = Tnew

        # Save temperature value 1 grid point below surface.
        T_surf.append(T[1])
        
        ################ Plotting #######################
        # Output plot every 250 timesteps
        if count == 250 or ti == 0:

            # Plot temperature curve
            ax.plot(Tnew, x, "-bo")
            ax.invert_yaxis()

            ax.set_xlabel("Temperature [K]")
            ax.set_ylabel("Depth [m]")
            ax.minorticks_on()

            ax.set_title("Surf Temp=" + str(round(T[1], 3)) + " K")

            # set x limits of plot based on what variable lowest temp is in
            if lower_boundary < min_temp:
                ax.set_xlim(lower_boundary - 5, max_temp)
            elif lower_boundary >= min_temp:
                ax.set_xlim(min_temp - 5, max_temp)
            
            # Plot dotted grey lines to show material transitions
            if cmd_inputs.Moon:
                # Regolith/basalt transition
                reg_basalt_transition = x[np.where(np.roll(regolith_bool, 1) != regolith_bool)[0][-1]]
                ax.axhline(
                    y=reg_basalt_transition,
                    linestyle=":",
                    color="grey",
                    alpha=0.5,
                    label="Regolith/Basalt"
                    )
            
            # Surface/regolith-fracture interface (if fractures exist, near top)
            if fracture_thickness > 0 and surface_fracture_idx is not None and surface_fracture_idx < len(x):
                ax.axhline(
                    y=x[surface_fracture_idx],
                    linestyle=":",
                    color="orange",
                    alpha=0.7,
                    label="Surface/Fracture"
                    )
            
            # Fracture-roof interface (if fractures exist)
            if fracture_thickness > 0 and fracture_roof_idx is not None and fracture_roof_idx < len(x):
                ax.axhline(
                    y=x[fracture_roof_idx],
                    linestyle=":",
                    color="orange",
                    alpha=0.7,
                    label="Fracture/Roof"
                    )
            
            # Roof-void interface
            if roof_void_idx < len(x):
                ax.axhline(
                    y=x[roof_void_idx],
                    linestyle="--",
                    color="red",
                    alpha=0.7,
                    label="Roof/Void"
                    )
            
            # Void-base interface
            if void_base_idx < len(x):
                ax.axhline(
                    y=x[void_base_idx],
                    linestyle="--",
                    color="blue",
                    alpha=0.7,
                    label="Void/Base"
                    )

            # Plot solar forcing curve on second plot
            # ax[1].plot(ts / 60 / 60 / 24 / 365, temp_curve[ti], "bo")
            # ax[1].minorticks_on()

            # Set limits
            # ax[1].set_xlim(0, total_time / 60 / 60 / 24 / 365)
            # ax[1].set_ylim(min_temp, max_temp)
            # ax[1].set_title("Current Time=" + str(round(ts / 60 / 60 / 24, 3)) + " days")

            # Reset counter
            count = 0
            # Save current plot image to array
            img_buf = io.BytesIO()
            fig.savefig(img_buf)
            images.append(imageio.imread(img_buf))

        # Reset axis. Add back grid
        ax.cla()
        ax.grid(visible=True)
    
    # Once timestepping loop is done, Create filename string based off regolith thickness,
    # void thickness, and lower temperature boundary
    fn = "heat_flow_reg-" + str(regolith_thickness) + "m_void-" + str(void_thickness) + "m_lower_bound-" + str(lower_boundary)

    # Save gif
    imageio.mimsave(fn + "_K.gif", images)

    # Create dictionary of surface temp values and full time array
    out_dict = {"time": nt, "surf_temp": T_surf}
    # Convert to Dataframe
    df = pd.DataFrame(out_dict)
    # Output as csv
    df.to_csv(fn + "_K.csv")
    
if __name__ == '__main__':
    main()