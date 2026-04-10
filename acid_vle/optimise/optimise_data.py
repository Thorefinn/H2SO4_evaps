import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.optimize import minimize
from acid_vle.activity_eNRTL_and_PDH import eNRTL_activity_coefficients
from acid_vle.reaction import calculate_sulfuric_equilibrium, rxn_equi
from acid_vle.constants import A, B, species 
from acid_vle.activity_parameters import params
from acid_vle.utils import h2so4_mole_fraction
from acid_vle.constants import P


# --- 1. Experimental Data Source (H2SO4-H2O System) ---



# ============================================================
# Grid for cmap plot (New Data)
# ============================================================
x_grid = np.linspace(0.0, 1.0, 51)           # x_a (H2SO4 mole fraction) grid
T_list = np.array([0, 10, 20, 40, 60, 80])   # Temperature list in °C
T_list_K = T_list + 273.15                   # Temperature list in K

xa_full = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00])

# Data provided by the user, covering 0°C to 180°C across 25 mole fractions.
ln_gamma_water_data_full = [
    {
        'Temperature_C': 0.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-12.421, -12.410, -12.608, -12.537, -12.375, -12.174, -11.060, -10.098, -9.339, -8.746, -8.249, -7.781, -7.282, -6.697, -5.997, -5.125, -4.291, -3.490, -2.720, -2.001, -1.359, -0.815, -0.383, -0.100, -0.000])
    },
    {
        'Temperature_C': 10.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-11.880, -11.873, -12.077, -12.010, -11.853, -11.656, -10.565, -9.626, -8.892, -8.324, -7.853, -7.412, -6.945, -6.395, -5.728, -4.913, -4.119, -3.349, -2.609, -1.918, -1.301, -0.777, -0.365, -0.096, -0.000])
    },
    {
        'Temperature_C': 20.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-11.372, -11.370, -11.578, -11.516, -11.364, -11.171, -10.103, -9.187, -8.477, -7.933, -7.487, -7.072, -6.633, -6.113, -5.474, -4.711, -3.955, -3.215, -2.504, -1.840, -1.246, -0.741, -0.348, -0.093, -0.000])
    },
    {
        'Temperature_C': 25.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-11.130, -11.130, -11.340, -11.280, -11.130, -10.940, -9.883, -8.978, -8.280, -7.748, -7.314, -6.912, -6.485, -5.979, -5.351, -4.613, -3.876, -3.150, -2.453, -1.802, -1.220, -0.725, -0.340, -0.091, -0.000])
    },
    {
        'Temperature_C': 30.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-10.895, -10.897, -11.109, -11.051, -10.903, -10.716, -9.670, -8.776, -8.090, -7.569, -7.147, -6.758, -6.343, -5.849, -5.232, -4.517, -3.798, -3.086, -2.403, -1.765, -1.194, -0.708, -0.333, -0.089, -0.000])
    },
    {
        'Temperature_C': 40.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-10.445, -10.451, -10.667, -10.614, -10.470, -10.287, -9.263, -8.391, -7.727, -7.230, -6.832, -6.465, -6.073, -5.602, -5.002, -4.332, -3.647, -2.963, -2.307, -1.694, -1.145, -0.678, -0.318, -0.086, -0.000])
    },
    {
        'Temperature_C': 50.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-10.020, -10.030, -10.250, -10.201, -10.061, -9.881, -8.879, -8.030, -7.387, -6.913, -6.537, -6.193, -5.822, -5.370, -4.784, -4.154, -3.501, -2.844, -2.215, -1.627, -1.098, -0.649, -0.305, -0.083, -0.000])
    },
    {
        'Temperature_C': 60.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-9.617, -9.631, -9.855, -9.809, -9.674, -9.498, -8.516, -7.690, -7.068, -6.616, -6.261, -5.939, -5.588, -5.153, -4.577, -3.983, -3.361, -2.729, -2.127, -1.562, -1.054, -0.623, -0.293, -0.080, -0.000])
    },
    {
        'Temperature_C': 70.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-9.236, -9.253, -9.479, -9.438, -9.307, -9.134, -8.173, -7.368, -6.766, -6.336, -6.003, -5.701, -5.368, -4.949, -4.381, -3.819, -3.225, -2.619, -2.042, -1.501, -1.012, -0.599, -0.283, -0.078, -0.000])
    },
    {
        'Temperature_C': 80.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-8.876, -8.893, -9.122, -9.085, -8.957, -8.787, -7.847, -7.064, -6.481, -6.073, -5.760, -5.477, -5.162, -4.757, -4.195, -3.662, -3.094, -2.512, -1.960, -1.443, -0.973, -0.577, -0.273, -0.077, -0.000])
    },
    {
        'Temperature_C': 90.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-8.533, -8.551, -8.782, -8.749, -8.624, -8.456, -7.537, -6.775, -6.211, -5.824, -5.530, -5.266, -4.967, -4.577, -4.018, -3.510, -2.967, -2.408, -1.882, -1.387, -0.935, -0.557, -0.265, -0.076, -0.000])
    },
    {
        'Temperature_C': 100.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-8.209, -8.226, -8.457, -8.427, -8.305, -8.140, -7.240, -6.500, -5.954, -5.587, -5.291, -4.994, -4.671, -4.407, -3.850, -3.342, -2.845, -2.308, -1.807, -1.334, -0.900, -0.538, -0.258, -0.075, -0.000])
    },
    {
        'Temperature_C': 110.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-7.901, -7.915, -8.145, -8.118, -7.999, -7.835, -6.956, -6.238, -5.710, -5.363, -5.107, -4.879, -4.610, -4.246, -3.691, -3.170, -2.726, -2.212, -1.734, -1.284, -0.867, -0.521, -0.252, -0.076, -0.000])
    },
    {
        'Temperature_C': 120.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-7.610, -7.618, -7.846, -7.822, -7.705, -7.543, -6.684, -5.987, -5.477, -5.149, -4.872, -4.724, -4.286, -4.094, -3.539, -3.091, -2.612, -2.119, -1.665, -1.236, -0.836, -0.507, -0.247, -0.076, -0.000])
    },
    {
        'Temperature_C': 130.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-7.334, -7.334, -7.558, -7.536, -7.421, -7.260, -6.421, -5.747, -5.254, -4.945, -4.724, -4.527, -4.286, -4.094, -3.539, -3.091, -2.612, -2.119, -1.665, -1.236, -0.836, -0.507, -0.247, -0.076, -0.000]) # Note: 70/65/60/55% data missing from this column
    },
    {
        'Temperature_C': 140.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-7.074, -7.062, -7.280, -7.261, -7.146, -6.986, -6.168, -5.516, -5.041, -4.750, -4.545, -4.363, -4.135, -3.811, -3.258, -2.838, -2.394, -1.943, -1.535, -1.148, -0.780, -0.482, -0.240, -0.080, -0.000])
    },
    {
        'Temperature_C': 150.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-6.828, -6.801, -7.012, -6.993, -6.880, -6.719, -5.923, -5.294, -4.836, -4.563, -4.373, -4.205, -3.989, -3.679, -3.127, -2.719, -2.292, -1.861, -1.474, -1.107, -0.756, -0.471, -0.238, -0.082, -0.000])
    },
    {
        'Temperature_C': 160.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-6.597, -6.551, -6.752, -6.734, -6.620, -6.459, -5.685, -5.079, -4.638, -4.383, -4.208, -4.053, -3.849, -3.552, -3.003, -2.605, -2.193, -1.781, -1.417, -1.069, -0.733, -0.463, -0.237, -0.085, -0.000])
    },
    {
        'Temperature_C': 170.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-6.380, -6.311, -6.500, -6.481, -6.367, -6.205, -5.454, -4.871, -4.448, -4.209, -4.048, -3.905, -3.712, -3.429, -2.884, -2.495, -2.099, -1.706, -1.362, -1.033, -0.712, -0.456, -0.237, -0.089, -0.000])
    },
    {
        'Temperature_C': 180.0,
        'xa': np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00]),
        'ln_gamma_w': np.array([-6.177, -6.081, -6.255, -6.235, -6.118, -5.956, -5.228, -4.669, -4.264, -4.041, -3.893, -3.761, -3.580, -3.310, -2.771, -2.391, -2.008, -1.633, -1.310, -1.000, -0.693, -0.450, -0.238, -0.093, -0.000])
    },

        {
        'Temperature_C': 190.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.987, -5.859, -6.016, -5.993, -5.874, -5.711, -5.006, -4.473, -4.087, -3.879, -3.742, -3.621, -3.450, -3.194, -2.663, -2.291, -1.921, -1.565, -1.261, -0.969, -0.676, -0.445, -0.240, -0.097, 0.000])
    },
    {
        'Temperature_C': 200.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.812, -5.646, -5.783, -5.756, -5.634, -5.469, -4.789, -4.282, -3.914, -3.721, -3.595, -3.484, -3.323, -3.081, -2.560, -2.196, -1.839, -1.500, -1.215, -0.940, -0.661, -0.442, -0.243, -0.102, 0.000])
    },
    {
        'Temperature_C': 210.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.649, -5.441, -5.555, -5.523, -5.397, -5.229, -4.576, -4.095, -3.747, -3.567, -3.452, -3.349, -3.197, -2.969, -2.461, -2.105, -1.761, -1.439, -1.172, -0.913, -0.649, -0.440, -0.247, -0.108, 0.000])
    },
    {
        'Temperature_C': 220.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.500, -5.244, -5.332, -5.293, -5.161, -4.991, -4.365, -3.913, -3.584, -3.416, -3.311, -3.216, -3.073, -2.858, -2.366, -2.019, -1.687, -1.382, -1.132, -0.889, -0.638, -0.440, -0.251, -0.113, 0.000])
    },
    {
        'Temperature_C': 230.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.365, -5.054, -5.112, -5.066, -4.927, -4.755, -4.157, -3.733, -3.425, -3.272, -3.173, -3.085, -2.950, -2.748, -2.275, -1.937, -1.618, -1.329, -1.096, -0.867, -0.629, -0.441, -0.257, -0.119, 0.000])
    },
    {
        'Temperature_C': 250.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.134, -4.695, -4.683, -4.617, -4.461, -4.283, -3.746, -3.383, -3.119, -2.988, -2.902, -2.824, -2.704, -2.527, -2.104, -1.787, -1.492, -1.236, -1.032, -0.830, -0.617, -0.445, -0.271, -0.132, 0.000])
    },
    {
        'Temperature_C': 260.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-5.038, -4.526, -4.473, -4.395, -4.228, -4.046, -3.543, -3.212, -2.970, -2.850, -2.769, -2.694, -2.580, -2.415, -2.022, -1.718, -1.436, -1.195, -1.005, -0.815, -0.614, -0.449, -0.279, -0.139, 0.000])
    },
    {
        'Temperature_C': 270.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.956, -4.362, -4.265, -4.173, -3.994, -3.808, -3.339, -3.043, -2.825, -2.715, -2.637, -2.564, -2.456, -2.302, -1.944, -1.654, -1.384, -1.159, -0.981, -0.802, -0.613, -0.454, -0.288, -0.145, 0.000])
    },
    {
        'Temperature_C': 280.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.887, -4.205, -4.059, -3.951, -3.759, -3.569, -3.136, -2.875, -2.682, -2.581, -2.506, -2.433, -2.331, -2.187, -1.868, -1.594, -1.338, -1.127, -0.961, -0.792, -0.614, -0.461, -0.298, -0.153, 0.000])
    },
    {
        'Temperature_C': 290.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.832, -4.054, -3.854, -3.728, -3.522, -3.328, -2.933, -2.708, -2.542, -2.449, -2.375, -2.301, -2.204, -2.070, -1.794, -1.538, -1.296, -1.100, -0.944, -0.784, -0.617, -0.468, -0.308, -0.160, 0.000])
    },
    {
        'Temperature_C': 300.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.789, -3.907, -3.651, -3.505, -3.283, -3.084, -2.729, -2.543, -2.403, -2.318, -2.244, -2.169, -2.075, -1.950, -1.723, -1.486, -1.258, -1.078, -0.930, -0.778, -0.622, -0.476, -0.320, -0.167, 0.000])
    },
    {
        'Temperature_C': 310.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.761, -3.766, -3.449, -3.282, -3.042, -2.838, -2.524, -2.378, -2.267, -2.188, -2.112, -2.035, -1.944, -1.827, -1.653, -1.439, -1.226, -1.060, -0.920, -0.774, -0.629, -0.485, -0.332, -0.174, 0.000])
    },
    {
        'Temperature_C': 320.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.746, -3.630, -3.247, -3.056, -2.797, -2.588, -2.318, -2.213, -2.132, -2.059, -1.981, -1.899, -1.810, -1.701, -1.585, -1.396, -1.199, -1.038, -0.913, -0.773, -0.638, -0.495, -0.345, -0.182, 0.000])
    },
    {
        'Temperature_C': 330.0,
        'xa': xa_full,
        'ln_gamma_w': np.array([-4.744, -3.500, -3.046, -2.829, -2.549, -2.335, -2.111, -2.049, -1.999, -1.931, -1.849, -1.761, -1.674, -1.571, -1.518, -1.357, -1.177, -1.030, -0.910, -0.774, -0.649, -0.506, -0.359, -0.189, 0.000])
    },
]



# Molecular weights
MW_H2SO4 = 98.079  # g/mol
MW_H2O = 18.015  # g/mol

def mole_fraction_to_wt_percent(x_a):
    """Convert mole fraction of H2SO4 to weight percent"""
    if x_a == 0:
        return 0.0
    if x_a == 1:
        return 100.0
    n_h2so4 = x_a
    n_h2o = 1 - x_a
    mass_h2so4 = n_h2so4 * MW_H2SO4
    mass_h2o = n_h2o * MW_H2O
    wt_percent = (mass_h2so4 / (mass_h2so4 + mass_h2o)) * 100
    return wt_percent

# Store all simulation results
all_results = []

print("=== RUNNING SIMULATIONS FOR MULTIPLE TEMPERATURES ===\n")

# Loop through each temperature dataset
for temp_data in ln_gamma_water_data_full:
    T_C = temp_data['Temperature_C']
    T_K = T_C + 273.15
    xa_exp = temp_data['xa']#[:-1]
    ln_gamma_w_exp = temp_data['ln_gamma_w']#[:-1]
    gamma_w_exp = np.exp(ln_gamma_w_exp)  # Convert ln to actual gamma
    
    print(f"Processing Temperature: {T_C}°C ({T_K} K)")
    
    # Convert mole fractions to weight percent
    wt_percent_exp = np.array([mole_fraction_to_wt_percent(x) for x in xa_exp])
    
    # Simulate for each composition
    for wt, x_a_apparent, gamma_exp in zip(wt_percent_exp, xa_exp, gamma_w_exp):
        try:

            # 1. Define Input (Apparent Basis)
            n_acid_in = x_a_apparent
            n_water_in = 1.0 - x_a_apparent # Apparent water mole fraction


            # 2 Get mole fractions and concentrations
            mole = h2so4_mole_fraction(wt, T_K)
            H2SO4_conc_liq = mole['moles_H2SO4']
            H2O_conc_liq = mole['moles_H2O']
            
            # Calculate chemical equilibrium (H2SO4 dissociation)
            liq_comp_conc = calculate_sulfuric_equilibrium(
                rxn_equi(A, B, T_K), 
                H2SO4_conc_liq, 
                H2O_conc_liq
            )

            if liq_comp_conc is None:
                print("Equilibrium solver failed.")
                continue
            
            # 3. Prepare True Mole Fraction Array
            # Ensure this order matches your 'species' list exactly
            # species = ['H2O','H2SO4','H3O+','HSO4-','SO4--','H5O2+','SO3','H2S2O7']
            n_true_array = np.array([liq_comp_conc[s] for s in species])
            n_true_total = np.sum(n_true_array)
            

            # Calculate True Mole Fractions (x_true)
            x_var = n_true_array / n_true_total


            # Get activity coefficients from eNRTL
            solution_exp = eNRTL_activity_coefficients(
                species, x_var, T_K, P, params, wt
            )
            
            # Extract True Gamma for Water (Index 0)
            ln_gamma_w_true = solution_exp['ln_gamma'][0]
            gamma_w_true = np.exp(ln_gamma_w_true)
            
            # 5. *** CRITICAL STEP: CONVERT TO APPARENT BASIS ***
            # Gamma_App = Gamma_True * (x_True / x_App)
            
            x_w_true = x_var[0]        # True mole fraction of H2O (very small at high acid)
            x_w_apparent = n_water_in  # Apparent mole fraction of H2O (e.g., 0.1)
            
            if x_w_apparent > 1e-10:
                gamma_w_sim_apparent = gamma_w_true * (x_w_true / x_w_apparent)
            else:
                # At pure acid (x_w_app = 0), water activity coefficient is undefined or 0 limit
                gamma_w_sim_apparent = 0.0

            # print(f"  x_w_true: {x_w_true:.4e}")
            # print(f"  x_w_app:  {x_w_apparent:.4e}")
            # print(f"  Gamma True: {gamma_w_true:.4e}")
            # print(f"  Gamma App:  {gamma_w_sim_apparent:.4e}")

            # 6. Store Results
            all_results.append({
                "Temperature_C": T_C,
                "Temperature_K": T_K,
                # FIX: Use 'x_a' here as well
                "Mole Fraction H2SO4": x_a_apparent, 
                "Wt%": wt,
                "Simulated γ_w": gamma_w_sim_apparent,
                # FIX: Use 'x_a' for indexing
                "Experimental γ_w": gamma_w_exp[list(xa_exp).index(x_a_apparent)], 
                "Percent Deviation": np.abs((gamma_w_sim_apparent - gamma_exp)/gamma_exp) * 100,
                "% Relative Error": np.abs((gamma_w_sim_apparent - gamma_exp)/gamma_exp) * 100,
                "Percent Deviation": np.abs((gamma_w_sim_apparent - gamma_exp)/gamma_exp) * 100,
                "abs Error": np.abs((gamma_w_sim_apparent - gamma_exp)) 
            })
        except Exception as e:
            print(f"  Error at T={T_C}°C, wt%={wt:.2f}: {e}")
            continue

# Create DataFrame
df_all = pd.DataFrame(all_results)
print(df_all)
# Print summary statistics by temperature
print("\n=== VALIDATION SUMMARY BY TEMPERATURE ===\n")
for T_C in df_all['Temperature_C'].unique():
    df_temp = df_all[df_all['Temperature_C'] == T_C]
    avg_dev = df_temp['% Relative Error'].mean()
    print(f"T = {T_C}°C: Avg Abs Deviation = {avg_dev:.2f}%")

# Overall average deviation
overall_avg_dev = df_all['% Relative Error'].mean()
print(f"\nOverall Average Absolute Deviation: {overall_avg_dev:.2f}%")

# ============================================================================
# PLOTTING
# ============================================================================

# 1. Line Plot: Activity Coefficient
fig1, ax1 = plt.subplots(figsize=(12, 8))
selected_temps = [ 100, 150, 200, 250]
colors = plt.cm.viridis(np.linspace(0, 1, len(selected_temps)))

for i, T_C in enumerate(selected_temps):
    df_temp = df_all[df_all['Temperature_C'] == T_C]
    if len(df_temp) > 0:
        ax1.plot(df_temp['Mole Fraction H2SO4'], df_temp['Simulated γ_w'],
                marker='o', linestyle='-', color=colors[i], linewidth=2, markersize=5,
                label=f'Sim {T_C}°C', alpha=0.8)
        ax1.plot(df_temp['Mole Fraction H2SO4'], df_temp['Experimental γ_w'],
                marker='x', linestyle='--', color=colors[i], markersize=6, markeredgewidth=2, alpha=0.6)

ax1.set_xlabel('H₂SO₄ Mole Fraction', fontsize=13)
ax1.set_ylabel('Water Activity Coefficient (γ_H₂O)', fontsize=13)
ax1.set_title('Model Validation', fontsize=14)
ax1.legend(fontsize=10, ncol=2)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_yscale('log')
plt.tight_layout()
plt.savefig("results_pic/line_plot_activity_coefficients.png", dpi=300)
plt.show()

# --- NEW PLOT: Relative Error Line Plot ---
fig_err, ax_err = plt.subplots(figsize=(12, 6))

for i, T_C in enumerate(selected_temps):
    df_temp = df_all[df_all['Temperature_C'] == T_C]
    if len(df_temp) > 0:
        ax_err.plot(df_temp['Mole Fraction H2SO4'], df_temp['% Relative Error'],
                marker='o', linestyle='-', color=colors[i], linewidth=2, 
                label=f'{T_C}°C')

ax_err.set_xlabel('H₂SO₄ Mole Fraction', fontsize=13)
ax_err.set_ylabel('Relative Error (%)', fontsize=13)
ax_err.set_title('Model Relative Error vs Concentration', fontsize=14)
ax_err.legend(fontsize=10)
ax_err.grid(True, linestyle='--', alpha=0.6)
ax_err.set_yscale('log') # Log scale helps visualize large error variations
plt.tight_layout()
plt.show()

# --- CONTOUR PLOTS (Including Relative Error) ---
fig2, (ax2, ax3, ax4) = plt.subplots(1, 3, figsize=(20, 6))

# Prepare Grid
temps = np.sort(df_all['Temperature_C'].unique())
x_fracs = np.sort(df_all['Mole Fraction H2SO4'].unique())
X, Y = np.meshgrid(x_fracs, temps)
Z_sim = np.zeros_like(X)
Z_exp = np.zeros_like(X)
Z_rel_err = np.zeros_like(X) # New Grid for Relative Error
Z_rel_err_absolute = np.zeros_like(X) # New Grid for Absolute Error

for i, temp in enumerate(temps):
    for j, x_frac in enumerate(x_fracs):
        # Match data points
        df_point = df_all[
            (df_all['Temperature_C'] == temp) & 
            (np.abs(df_all['Mole Fraction H2SO4'] - x_frac) < 0.001)
        ]
        
        if len(df_point) > 0:
            val_sim = df_point['Simulated γ_w'].values[0]
            val_exp = df_point['Experimental γ_w'].values[0]
            val_err = df_point['% Relative Error'].values[0]
            val_err_absolute = df_point['abs Error'].values[0]
            
            # Avoid log(0)
            Z_sim[i, j] = np.log10(val_sim) if val_sim > 1e-20 else -20
            Z_exp[i, j] = np.log10(val_exp) if val_exp > 1e-20 else -20
            Z_rel_err[i, j] = val_err
            Z_rel_err_absolute[i, j] = val_err_absolute
        else:
            Z_sim[i, j] = np.nan
            Z_exp[i, j] = np.nan
            Z_rel_err[i, j] = np.nan
            Z_rel_err_absolute[i, j] = np.nan
# 1. Simulated Contour
levels = np.linspace(np.nanmin(Z_exp), np.nanmax(Z_exp), 20)
cf1 = ax2.contourf(X, Y, Z_sim, levels=levels, cmap='viridis')
ax2.set_title('Simulated ln(γ_H₂O)')
ax2.set_xlabel('H₂SO₄ Mole Fraction')
ax2.set_ylabel('Temperature (°C)')
plt.colorbar(cf1, ax=ax2)
plt.savefig("contour_simulated.png", dpi=300)

# 2. Experimental Contour
cf2 = ax3.contourf(X, Y, Z_exp, levels=levels, cmap='viridis')
ax3.set_title('Experimental ln(γ_H₂O)')
ax3.set_xlabel('H₂SO₄ Mole Fraction')
plt.colorbar(cf2, ax=ax3)
plt.savefig("contour_sim_exp.png", dpi=300)


# 3. Relative Error Contour (New)
# # Using 'Reds' cmap and limiting max value for better contrast
# cf3 = ax4.contourf(X, Y, Z_rel_err, levels=20, cmap='inferno', vmin=0, vmax=100)
# ax4.set_title('Relative Error (%)')
# ax4.set_xlabel('H₂SO₄ Mole Fraction')
# cbar4 = plt.colorbar(cf3, ax=ax4)
# cbar4.set_label('Error %')
# plt.savefig("results_pic/contour_relative_error.png", dpi=400)
# plt.tight_layout()

# 3. Absolute Error Contour (New)
# Using 'Reds' cmap and limiting max value for better contrast
cf3 = ax4.contourf(X, Y, Z_rel_err_absolute, levels=20, cmap='inferno')
ax4.set_title('Absolute Error ')
ax4.set_xlabel('H₂SO₄ Mole Fraction')
cbar4 = plt.colorbar(cf3, ax=ax4)
cbar4.set_label('Error')
plt.savefig("results_pic/contour_absolute_error.png", dpi=400)
plt.tight_layout()
plt.show()

print("\n=== PLOTS GENERATED ===")
print("1. Line plot comparing simulated vs experimental for selected temperatures")
print("2. Contour maps showing ln(γ_H₂O) as function of T and x_H2SO4")
print("3. Deviation map showing prediction accuracy")
