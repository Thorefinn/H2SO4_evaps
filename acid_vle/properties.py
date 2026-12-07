import numpy as np
from constants import R, omega, kij, Tc, Pc

MW_H2SO4 = 98.079
MW_H2O = 18.015
MW_HF = 20.006
MW_H2O2 = 34.0147
MW_H2SO5 = 114.0784


#########################################################################################################
# perrys handbook. https://www.handymath.com/cgi-bin/sulfurictble11.cgi?submit=Entry

def calculate_h2so4_density(wt_percent, temperature_kelvin):
    """
    Calculate density of H2SO4 solution using temperature-concentration table.
    
    Parameters:
    -----------
    wt_percent : float
        Weight percentage of H2SO4 (0-85%)
    temperature_kelvin : float
        Temperature in Kelvin
    
    Returns:
    --------
    float : density in kg/m³
    """
    
    # Temperature columns in Celsius
    temperatures_celsius = np.array([0, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100])
    
    # Concentration rows (wt%)
    concentrations = np.array([   1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,        41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,        61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80,        81, 82, 83, 84, 85, 86,87,88,89,90,91,92,93,94,95,96,97,98,99,100    ])
    
    # Density data (g/mL) - rows are concentrations, columns are temperatures
    density_data = np.array([
        [1.0074, 1.0068, 1.0060, 1.0051, 1.0038, 1.0022, 0.9986, 0.9944, 0.9895, 0.9779, 0.9645],        [1.0147, 1.0138, 1.0129, 1.0118, 1.0104, 1.0087, 1.0050, 1.0006, 0.9956, 0.9839, 0.9705],        [1.0219, 1.0206, 1.0197, 1.0184, 1.0169, 1.0152, 1.0113, 1.0067, 1.0017, 0.9900, 0.9766],        [1.0291, 1.0275, 1.0264, 1.0250, 1.0234, 1.0216, 1.0176, 1.0129, 1.0078, 0.9961, 0.9827],        [1.0364, 1.0344, 1.0332, 1.0317, 1.0300, 1.0281, 1.0240, 1.0192, 1.0140, 1.0022, 0.9888],        [1.0437, 1.0414, 1.0400, 1.0385, 1.0367, 1.0347, 1.0305, 1.0256, 1.0203, 1.0084, 0.9950],        [1.0511, 1.0485, 1.0469, 1.0453, 1.0434, 1.0414, 1.0371, 1.0321, 1.0266, 1.0146, 1.0013],        [1.0585, 1.0556, 1.0539, 1.0522, 1.0502, 1.0481, 1.0437, 1.0386, 1.0330, 1.0209, 1.0076],        [1.0660, 1.0628, 1.0610, 1.0591, 1.0571, 1.0549, 1.0503, 1.0451, 1.0395, 1.0273, 1.0140],        [1.0735, 1.0700, 1.0681, 1.0661, 1.0640, 1.0617, 1.0570, 1.0517, 1.0460, 1.0338, 1.0204],        [1.0810, 1.0773, 1.0753, 1.0731, 1.0710, 1.0686, 1.0637, 1.0584, 1.0526, 1.0403, 1.0269],        [1.0886, 1.0846, 1.0825, 1.0802, 1.0780, 1.0756, 1.0705, 1.0651, 1.0593, 1.0469, 1.0335],        [1.0962, 1.0920, 1.0898, 1.0874, 1.0851, 1.0826, 1.0774, 1.0719, 1.0661, 1.0536, 1.0402],        [1.1039, 1.0994, 1.0971, 1.0947, 1.0922, 1.0897, 1.0844, 1.0788, 1.0729, 1.0603, 1.0469],        [1.1116, 1.1069, 1.1045, 1.1020, 1.0994, 1.0968, 1.0914, 1.0857, 1.0798, 1.0671, 1.0537],        [1.1194, 1.1145, 1.1120, 1.1094, 1.1067, 1.1040, 1.0985, 1.0927, 1.0868, 1.0740, 1.0605],        [1.1272, 1.1221, 1.1195, 1.1168, 1.1141, 1.1113, 1.1057, 1.0998, 1.0938, 1.0809, 1.0674],        [1.1351, 1.1298, 1.1271, 1.1243, 1.1215, 1.1187, 1.1129, 1.1070, 1.1009, 1.0879, 1.0744],        [1.1430, 1.1375, 1.1347, 1.1318, 1.1290, 1.1261, 1.1202, 1.1142, 1.1081, 1.0950, 1.0814],        [1.1510, 1.1453, 1.1424, 1.1394, 1.1365, 1.1335, 1.1275, 1.1215, 1.1153, 1.1021, 1.0885],        [1.1590, 1.1531, 1.1501, 1.1471, 1.1441, 1.1410, 1.1349, 1.1288, 1.1226, 1.1093, 1.0957],        [1.1670, 1.1609, 1.1579, 1.1548, 1.1517, 1.1486, 1.1424, 1.1362, 1.1299, 1.1166, 1.1029],        [1.1751, 1.1688, 1.1657, 1.1626, 1.1594, 1.1563, 1.1500, 1.1437, 1.1373, 1.1239, 1.1102],        [1.1832, 1.1768, 1.1736, 1.1704, 1.1672, 1.1640, 1.1576, 1.1512, 1.1448, 1.1313, 1.1176],        [1.1914, 1.1848, 1.1816, 1.1783, 1.1750, 1.1718, 1.1653, 1.1588, 1.1523, 1.1388, 1.1250],        [1.1996, 1.1929, 1.1896, 1.1862, 1.1829, 1.1796, 1.1730, 1.1665, 1.1599, 1.1463, 1.1325],        [1.2078, 1.2010, 1.1976, 1.1942, 1.1909, 1.1875, 1.1808, 1.1742, 1.1676, 1.1539, 1.1400],        [1.2160, 1.2091, 1.2057, 1.2023, 1.1989, 1.1955, 1.1887, 1.1820, 1.1753, 1.1616, 1.1476],        [1.2243, 1.2173, 1.2138, 1.2104, 1.2069, 1.2035, 1.1966, 1.1898, 1.1831, 1.1693, 1.1553],        [1.2326, 1.2255, 1.2220, 1.2185, 1.2150, 1.2115, 1.2046, 1.1977, 1.1909, 1.1771, 1.1630],        [1.2409, 1.2338, 1.2302, 1.2267, 1.2232, 1.2196, 1.2126, 1.2057, 1.1988, 1.1849, 1.1708],        [1.2493, 1.2421, 1.2385, 1.2349, 1.2314, 1.2278, 1.2207, 1.2137, 1.2068, 1.1928, 1.1787],        [1.2577, 1.2504, 1.2468, 1.2432, 1.2396, 1.2360, 1.2289, 1.2218, 1.2148, 1.2008, 1.1866],        [1.2661, 1.2588, 1.2552, 1.2515, 1.2479, 1.2443, 1.2371, 1.2300, 1.2229, 1.2088, 1.1946],        [1.2746, 1.2672, 1.2636, 1.2599, 1.2563, 1.2526, 1.2454, 1.2383, 1.2311, 1.2169, 1.2027],        [1.2831, 1.2757, 1.2720, 1.2684, 1.2647, 1.2610, 1.2538, 1.2466, 1.2394, 1.2251, 1.2109],        [1.2917, 1.2843, 1.2805, 1.2769, 1.2732, 1.2695, 1.2622, 1.2550, 1.2477, 1.2334, 1.2192],        [1.3004, 1.2929, 1.2891, 1.2855, 1.2818, 1.2780, 1.2707, 1.2635, 1.2561, 1.2418, 1.2276],        [1.3091, 1.3016, 1.2978, 1.2941, 1.2904, 1.2866, 1.2793, 1.2720, 1.2646, 1.2503, 1.2361],        [1.3179, 1.3103, 1.3065, 1.3028, 1.2991, 1.2953, 1.2880, 1.2806, 1.2732, 1.2589, 1.2446],        [1.3268, 1.3191, 1.3153, 1.3116, 1.3079, 1.3041, 1.2967, 1.2893, 1.2819, 1.2675, 1.2532],        [1.3357, 1.3280, 1.3242, 1.3205, 1.3167, 1.3129, 1.3055, 1.2981, 1.2907, 1.2762, 1.2619],        [1.3447, 1.3370, 1.3332, 1.3294, 1.3256, 1.3218, 1.3144, 1.3070, 1.2996, 1.2850, 1.2707],        [1.3538, 1.3461, 1.3423, 1.3384, 1.3346, 1.3308, 1.3234, 1.3160, 1.3086, 1.2939, 1.2796],        [1.3630, 1.3553, 1.3515, 1.3476, 1.3437, 1.3399, 1.3325, 1.3251, 1.3177, 1.3029, 1.2886],        [1.3724, 1.3646, 1.3608, 1.3569, 1.3530, 1.3492, 1.3417, 1.3343, 1.3269, 1.3120, 1.2976],        [1.3819, 1.3740, 1.3702, 1.3663, 1.3624, 1.3586, 1.3510, 1.3435, 1.3362, 1.3212, 1.3067],        [1.3915, 1.3835, 1.3797, 1.3758, 1.3719, 1.3680, 1.3604, 1.3528, 1.3455, 1.3305, 1.3159],        [1.4012, 1.3931, 1.3893, 1.3854, 1.3814, 1.3775, 1.3699, 1.3623, 1.3549, 1.3399, 1.3253],        [1.4110, 1.4029, 1.3990, 1.3951, 1.3911, 1.3872, 1.3795, 1.3719, 1.3644, 1.3494, 1.3348],        [1.4209, 1.4128, 1.4088, 1.4049, 1.4009, 1.3970, 1.3893, 1.3816, 1.3740, 1.3590, 1.3444],        [1.4310, 1.4228, 1.4188, 1.4148, 1.4109, 1.4069, 1.3991, 1.3914, 1.3837, 1.3687, 1.3540],        [1.4412, 1.4329, 1.4289, 1.4248, 1.4209, 1.4169, 1.4091, 1.4013, 1.3996, 1.3785, 1.3637],        [1.4515, 1.4431, 1.4391, 1.4350, 1.4310, 1.4270, 1.4191, 1.4113, 1.4036, 1.3884, 1.3735],        [1.4619, 1.4535, 1.4494, 1.4453, 1.4412, 1.4372, 1.4293, 1.4214, 1.4137, 1.3984, 1.3834],        [1.4724, 1.4640, 1.4598, 1.4557, 1.4516, 1.4475, 1.4396, 1.4317, 1.4239, 1.4085, 1.3934],        [1.4830, 1.4746, 1.4703, 1.4662, 1.4621, 1.4580, 1.4500, 1.4420, 1.4342, 1.4187, 1.4035],        [1.4937, 1.4852, 1.4809, 1.4768, 1.4726, 1.4685, 1.4604, 1.4524, 1.4446, 1.4290, 1.4137],        [1.5045, 1.4959, 1.4916, 1.4875, 1.4832, 1.4791, 1.4709, 1.4629, 1.4551, 1.4393, 1.4240],        [1.5154, 1.5067, 1.5024, 1.4983, 1.4940, 1.4898, 1.4816, 1.4735, 1.4656, 1.4497, 1.4344],        [1.5264, 1.5177, 1.5133, 1.5091, 1.5048, 1.5006, 1.4923, 1.4842, 1.4762, 1.4602, 1.4449],        [1.5375, 1.5287, 1.5243, 1.5200, 1.5157, 1.5115, 1.5031, 1.4950, 1.4869, 1.4708, 1.4554],        [1.5487, 1.5398, 1.5354, 1.5310, 1.5267, 1.5225, 1.5140, 1.5058, 1.4977, 1.4815, 1.4660],        [1.5600, 1.5510, 1.5465, 1.5421, 1.5378, 1.5335, 1.5250, 1.5167, 1.5086, 1.4923, 1.4766],        [1.5714, 1.5623, 1.5578, 1.5533, 1.5490, 1.5446, 1.5361, 1.5277, 1.5195, 1.5031, 1.4873],        [1.5828, 1.5736, 1.5691, 1.5646, 1.5602, 1.5558, 1.5472, 1.5388, 1.5305, 1.5140, 1.4981],        [1.5943, 1.5850, 1.5805, 1.5760, 1.5715, 1.5671, 1.5584, 1.5499, 1.5416, 1.5249, 1.5089],        [1.6059, 1.5965, 1.5920, 1.5874, 1.5829, 1.5785, 1.5697, 1.5611, 1.5528, 1.5359, 1.5198],        [1.6176, 1.6081, 1.6035, 1.5989, 1.5944, 1.5899, 1.5811, 1.5724, 1.5640, 1.5470, 1.5307],        [1.6293, 1.6198, 1.6151, 1.6105, 1.6059, 1.6014, 1.5925, 1.5838, 1.5753, 1.5582, 1.5417],        [1.6411, 1.6315, 1.6268, 1.6221, 1.6175, 1.6130, 1.6040, 1.5952, 1.5867, 1.5694, 1.5527],        [1.6529, 1.6433, 1.6385, 1.6338, 1.6292, 1.6246, 1.6155, 1.6067, 1.5981, 1.5806, 1.5637],        [1.6648, 1.6551, 1.6503, 1.6456, 1.6409, 1.6363, 1.6271, 1.6182, 1.6095, 1.5919, 1.5747],        [1.6768, 1.6670, 1.6622, 1.6574, 1.6526, 1.6480, 1.6387, 1.6297, 1.6209, 1.6031, 1.5857],        [1.6888, 1.6789, 1.6740, 1.6692, 1.6644, 1.6597, 1.6503, 1.6412, 1.6322, 1.6142, 1.5966],        [1.7008, 1.6908, 1.6858, 1.6810, 1.6761, 1.6713, 1.6619, 1.6526, 1.6435, 1.6252, 1.6074],        [1.7128, 1.7026, 1.6976, 1.6927, 1.6878, 1.6829, 1.6734, 1.6640, 1.6547, 1.6361, 1.6181],        [1.7247, 1.7144, 1.7093, 1.7043, 1.6994, 1.6944, 1.6847, 1.6751, 1.6657, 1.6469, 1.6286],        [1.7365, 1.7261, 1.7209, 1.7158, 1.7108, 1.7058, 1.6959, 1.6862, 1.6766, 1.6575, 1.6390],        [1.7482, 1.7376, 1.7323, 1.7272, 1.7221, 1.7170, 1.7069, 1.6971, 1.6873, 1.6680, 1.6493],        [1.7597, 1.7489, 1.7435, 1.7383, 1.7331, 1.7279, 1.7177, 1.7077, 1.6978, 1.6782, 1.6594],        [1.7709, 1.7599, 1.7544, 1.7491, 1.7437, 1.7385, 1.7281, 1.7180, 1.7080, 1.6882, 1.6692],        [1.7815, 1.7704, 1.7649, 1.7594, 1.7540, 1.7487, 1.7382, 1.7279, 1.7179, 1.6979, 1.6787],        [1.7916, 1.7804, 1.7748, 1.7693, 1.7639, 1.7585, 1.7479, 1.7375, 1.7274, 1.7072, 1.6878],        [1.8009, 1.7897, 1.7841, 1.7786, 1.7732, 1.7678, 1.7571,	1.7466,	1.7364,	1.7161,	1.6966],        [1.8095, 1.7983, 1.7927,	1.7872,	1.7818,	1.7763,	1.7657,	1.7552,	1.7449,	1.7245,	1.7050],        [1.8173, 1.8061, 1.8006,	1.7951,	1.7897,	1.7842,	1.7736,	1.7632,	1.7529,	1.7324,	1.7129],        [1.8243, 1.8132, 1.8077,	1.8022,	1.7968,	1.7914,	1.7809,	1.7705,	1.7602,	1.7397,	1.7202],        [1.8306, 1.8195,	1.8141,	1.8087,	1.8033,	1.7979,	1.7874,	1.7770,	1.7669,	1.7464,	1.7269],        [1.8361, 1.8252,	1.8198,	1.8144,	1.8091,	1.8038,	1.7933,	1.7829,	1.7729,	1.7525,	1.7331],        [1.8410, 1.8302,	1.8248,	1.8195,	1.8142,	1.8090,	1.7986,	1.7883,	1.7783,	1.7581,	1.7388],        [1.8453,    1.8346, 1.8293, 1.8240,	1.8188,	1.8136,	1.8033,	1.7932,	1.7832,	1.7633,	1.7439],        [1.8490,	1.8384,	1.8331,	1.8279,	1.8227,	1.8176,	1.8074,	1.7974,	1.7876,	1.7681,	1.7485],        [1.8520,	1.8415,	1.8363,	1.8312,	1.8260,	1.8210,	1.8109,	1.8011,	1.7914,	 np.nan, np.nan	 ],        [1.8544,	1.8439,	1.8388,	1.8337,	1.8286,	1.8236,	1.8137,	1.8040,	1.7944,	 np.nan, np.nan	 ],        [1.8560,	1.8457,	1.8406,	1.8355,	1.8305,	1.8255,	1.8157,	1.8060,	1.7965,	 np.nan, np.nan	 ],        [1.8569,	1.8466,	1.8414,	1.8364,	1.8314,	1.8264,	1.8166,	1.8071,	1.7977,	 np.nan, np.nan	 ],        [1.8567,	1.8463,	1.8411,	1.8361,	1.8310,	1.8261,	1.8163,	1.8068,	1.7976,	 np.nan, np.nan	 ],        [1.8551,	1.8445,	1.8393,	1.8342,	1.8292,	1.8242,	1.8145,	1.8050,	1.7958,	 np.nan, np.nan	 ],        [1.8517,	1.8409,	1.8357,	1.8305,	1.8255,	1.8205,	1.8107,	1.8013,	1.7922,	 np.nan, np.nan	]    ])     # Convert temperature
    temperature_celsius = temperature_kelvin - 273.15

    # Clamp concentration to dataset range
    if wt_percent < concentrations[0]:
        wt_percent = concentrations[0]
    elif wt_percent > concentrations[-1]:
        wt_percent = concentrations[-1]

    # --- Find nearest concentration indices ---
    c2_idx = np.searchsorted(concentrations, wt_percent)
    c1_idx = max(0, c2_idx - 1)
    if c2_idx >= len(concentrations):
        c2_idx = len(concentrations) - 1
    c1 = concentrations[c1_idx]
    c2 = concentrations[c2_idx]

    # --- Find nearest temperature indices ---
    if temperature_celsius <= temperatures_celsius[0]:
        t1_idx, t2_idx = 0, 1
        extrapolate_high = extrapolate_low = False
    elif temperature_celsius >= temperatures_celsius[-1]:
        t1_idx, t2_idx = len(temperatures_celsius) - 2, len(temperatures_celsius) - 1
        extrapolate_high = True
        extrapolate_low = False
    else:
        t2_idx = np.searchsorted(temperatures_celsius, temperature_celsius)
        t1_idx = t2_idx - 1
        extrapolate_high = extrapolate_low = False

    t1 = temperatures_celsius[t1_idx]
    t2 = temperatures_celsius[t2_idx]

    # --- Extract corner densities ---
    d_c1_t1 = density_data[c1_idx, t1_idx]
    d_c1_t2 = density_data[c1_idx, t2_idx]
    d_c2_t1 = density_data[c2_idx, t1_idx]
    d_c2_t2 = density_data[c2_idx, t2_idx]

    # Replace NaNs with nearest available value within dataset
    for arr in [(c1_idx, [t1_idx, t2_idx]), (c2_idx, [t1_idx, t2_idx])]:
        ci, ti_list = arr
        for ti in ti_list:
            if np.isnan(density_data[ci, ti]):
                # Find nearest non-NaN along the temperature axis
                valid_mask = ~np.isnan(density_data[ci, :])
                if np.any(valid_mask):
                    valid_temps = temperatures_celsius[valid_mask]
                    valid_dens = density_data[ci, valid_mask]
                    nearest_t = valid_temps[np.argmin(np.abs(valid_temps - temperatures_celsius[ti]))]
                    nearest_d = valid_dens[np.argmin(np.abs(valid_temps - temperatures_celsius[ti]))]
                    density_data[ci, ti] = nearest_d

    # Reload possibly fixed values
    d_c1_t1 = density_data[c1_idx, t1_idx]
    d_c1_t2 = density_data[c1_idx, t2_idx]
    d_c2_t1 = density_data[c2_idx, t1_idx]
    d_c2_t2 = density_data[c2_idx, t2_idx]

    # --- Temperature interpolation or extrapolation ---
    if extrapolate_high:
        d_c1 = d_c1_t1 + (d_c1_t2 - d_c1_t1) * (temperature_celsius - t1) / (t2 - t1)
        d_c2 = d_c2_t1 + (d_c2_t2 - d_c2_t1) * (temperature_celsius - t1) / (t2 - t1)
    else:
        d_c1 = d_c1_t1 + (d_c1_t2 - d_c1_t1) * (temperature_celsius - t1) / (t2 - t1)
        d_c2 = d_c2_t1 + (d_c2_t2 - d_c2_t1) * (temperature_celsius - t1) / (t2 - t1)

    # --- Concentration interpolation ---
    if c1 != c2:
        dens_interp = d_c1 + (d_c2 - d_c1) * (wt_percent - c1) / (c2 - c1)
    else:
        dens_interp = d_c1

    return round(dens_interp * 1000, 4)


def calculate_hf_density(wt_percent, temperature_kelvin):
    """
    Calculate liquid density of aqueous HF solution (kg/m³).
    Uses empirical correlation for HF-H2O mixtures across 0-100 wt% HF
    with temperature correction around 298.15 K.
    """
    wt_clamped = float(np.clip(wt_percent, 0.0, 100.0))
    w = wt_clamped / 100.0

    # Pure water density (~997 kg/m³ at 298.15 K) and pure liquid HF density (~958 kg/m³ at 298.15 K)
    # Aqueous HF exhibits a maximum density (~1260 kg/m³) around 70-75 wt% due to strong H-bonding/ion pairing
    rho_water_298 = 997.0
    rho_hf_298 = 958.0
    excess_rho = 720.0 * w * (1.0 - 0.65 * w) * (1.0 - w)
    rho_298 = (1.0 - w) * rho_water_298 + w * rho_hf_298 + excess_rho

    # Thermal expansion correction
    beta_T = (1.0 - w) * 0.35 + w * 1.45  # kg/(m³·K)
    rho = rho_298 - beta_T * (temperature_kelvin - 298.15)
    return float(max(rho, 500.0))


def calculate_h2o2_density(wt_percent, temperature_kelvin):
    """
    Calculate liquid density of aqueous H2O2 solution (kg/m^3) across 0-100 wt% H2O2.
    Uses the experimental cubic polynomial correlation of Easton, Mitchell & Wynne-Jones (1952),
    Trans. Faraday Soc. 48, 796-801 (accurate to 1:5000 across 0-96 C) and Huckaba & Keyes (1948),
    J. Am. Chem. Soc. 70, 2578-2581:
        d(w, t) [g/cm^3] = A(t) + B(t)*w + C(t)*w^2 + D(t)*w^3
    where w = wt_percent / 100.0 and t = T [C].
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    t_C = float(temperature_kelvin - 273.15)

    # Easton, Mitchell & Wynne-Jones (1952) p. 799 exact cubic coefficients at 0, 10, 25, 50, 96 C
    t_grid = np.array([0.0, 10.0, 25.0, 50.0, 96.0])
    A_grid = np.array([0.9998, 0.9997, 0.9970, 0.9880, 0.9612])
    B_grid = np.array([0.39939, 0.36790, 0.34672, 0.31382, 0.27652])
    C_grid = np.array([0.01758, 0.06208, 0.06995, 0.09402, 0.11956])
    D_grid = np.array([0.05470, 0.02954, 0.02885, 0.01910, 0.00000])

    def eval_poly_at_idx(idx):
        return A_grid[idx] + B_grid[idx] * w + C_grid[idx] * (w ** 2) + D_grid[idx] * (w ** 3)

    rho_grid = np.array([eval_poly_at_idx(i) for i in range(len(t_grid))])

    if t_C <= t_grid[0]:
        slope = (rho_grid[1] - rho_grid[0]) / (t_grid[1] - t_grid[0])
        d_g_cm3 = rho_grid[0] + slope * (t_C - t_grid[0])
    elif t_C >= t_grid[-1]:
        slope = (rho_grid[-1] - rho_grid[-2]) / (t_grid[-1] - t_grid[-2])
        d_g_cm3 = rho_grid[-1] + slope * (t_C - t_grid[-1])
    else:
        d_g_cm3 = float(np.interp(t_C, t_grid, rho_grid))

    return float(max(d_g_cm3 * 1000.0, 500.0))


def calculate_h2o2_excess_volume(wt_percent, temperature_kelvin):
    """
    Calculates molar volume V_m, ideal molar volume V_m^id, excess molar volume V^E [cm^3/mol],
    and percent volume contraction theta = -100 * V^E / V_m^id following
    Giguere, Knop & Falk (1958), Can. J. Chem. 36, 883-895.
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    n_p = w / MW_H2O2
    n_w = (1.0 - w) / 18.01528
    x_p = n_p / (n_p + n_w) if (n_p + n_w) > 0 else 0.0
    x_w = 1.0 - x_p

    d_mix = calculate_h2o2_density(wt_percent, temperature_kelvin) / 1000.0  # g/cm^3
    d_w0 = calculate_h2o2_density(0.0, temperature_kelvin) / 1000.0
    d_p0 = calculate_h2o2_density(100.0, temperature_kelvin) / 1000.0

    M_avg = x_w * 18.01528 + x_p * MW_H2O2
    V_m = M_avg / d_mix
    V_id = x_w * (18.01528 / d_w0) + x_p * (MW_H2O2 / d_p0)
    V_E = V_m - V_id
    theta_pct = -100.0 * V_E / V_id
    return {
        'x_H2O2': float(x_p),
        'V_m_cm3_mol': float(V_m),
        'V_id_cm3_mol': float(V_id),
        'V_E_cm3_mol': float(V_E),
        'contraction_pct': float(theta_pct),
    }


# # Example usage
# print("Test cases:")
# print(f"0 wt% at 298.15 K (25°C): {calculate_h2so4_density(0, 298.15)} kg/m³")
# print(f"50 wt% at 323.15 K (50°C): {calculate_h2so4_density(30, 373.15)} kg/m³")
# print(f"80 wt% at 373.15 K (100°C): {calculate_h2so4_density(85, 353.15)} kg/m³")
# print(f"10 wt% at 273.15 K (0°C): {calculate_h2so4_density(10, 273.15)} kg/m³")
# print(f"30 wt% at 250 K (-23°C, extrapolated): {calculate_h2so4_density(30, 373.15)} kg/m³")
# print(f"30 wt% at 250 K (-23°C, extrapolated): {calculate_h2so4_density(35, 390.15)} kg/m³")
# print(f"60 wt% at 400 K (127°C, extrapolated): {calculate_h2so4_density(60, 350)} kg/m³")










#####################################################################################################
# ==============================================================================
# 1. MISSING PROPERTY CORRELATIONS (H2SO4 - H2O System)
# ==============================================================================

def get_surface_tension(T_K, wt_percent, model='H2SO4', wt_peroxide=0.0):
    """
    Calculates gas-liquid surface tension sigma [N/m] across H2SO4, HF, H2O2, and CARO.

    Sources:
      - H2O: IAPWS / Vargaftik (sigma_298 = 0.07199 N/m, dsigma/dT = -1.55e-4 N/(m·K)).
      - H2SO4-H2O: Myhre, Nielsen & Saastad (1998), J. Chem. Eng. Data 43, 617-622 &
        Sabinina & Terpugov (1935) — captures the ionic hydration maximum near ~45 wt%
        (~0.076 N/m at 25 C) and decrease to 0.0547 N/m at 96 wt% (0.0525 N/m at 100 wt%).
      - H2O2-H2O: Phibbs & Giguere (1951), Can. J. Chem. 29, 173-181, Table III —
        sigma increases with H2O2 concentration (0.0797 N/m for pure H2O2 at 25 C).
      - HF-H2O: Simons & Bouknight (1932) / DIPPR — monotonic decrease toward pure liquid HF
        (0.0084 N/m near 293 K; ~0.041 N/m at 49 wt% HF).
      - CARO: Sulfate-backbone surface tension blended with peroxide mass fraction.
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    dT = float(T_K) - 298.15
    mdl = str(model).upper()

    if mdl == 'H2O2':
        sigma_298 = 0.07199 * (1.0 - w) + 0.07970 * w - 0.00320 * w * (1.0 - w)
        dsigma_dT = -(1.55e-4 * (1.0 - w) + 1.45e-4 * w)
        return float(max(sigma_298 + dsigma_dT * dT, 0.005))

    if mdl == 'HF':
        sigma_298 = 0.07199 * ((1.0 - w) ** 1.35) + 0.00840 * w
        dsigma_dT = -(1.55e-4 * (1.0 - w) + 0.78e-4 * w)
        return float(max(sigma_298 + dsigma_dT * dT, 0.003))

    if mdl == 'CARO':
        wp = float(np.clip(wt_peroxide / 100.0, 0.0, 0.95))
        ws_rel = float(np.clip(w / max(1.0 - wp, 1e-6), 0.0, 1.0))
        sig_s = get_surface_tension(T_K, ws_rel * 100.0, model='H2SO4')
        sig_p = get_surface_tension(T_K, 100.0, model='H2O2')
        return float(max((1.0 - wp) * sig_s + wp * sig_p, 0.008))

    # H2SO4-H2O (Myhre, Nielsen & Saastad 1998)
    sigma_298 = 0.07199 * (1.0 - w) + 0.05250 * w + 0.06400 * w * (1.0 - w) * (1.0 - 0.45 * w)
    dsigma_dT = -(1.55e-4 * (1.0 - w) + 0.72e-4 * w)
    return float(max(sigma_298 + dsigma_dT * dT, 0.008))


def get_silicon_wafer_properties(T_K, thickness_m=775e-6):
    """
    Returns thermophysical properties of a crystalline silicon wafer at T_K [K]:
      - k_Si [W/(m·K)]: Glassbrenner & Slack (1964) / Touloukian phonon conductivity
      - Cp_Si [J/(kg·K)]: Desai (1986), J. Phys. Chem. Ref. Data 15, 967
      - rho_Si [kg/m^3]: 2329.0 kg/m^3
      - alpha_Si [m^2/s]: thermal diffusivity
      - thickness_m [m]: SEMI standard 775 um for 300 mm wafers
    """
    T_eff = float(np.clip(T_K, 220.0, 1200.0))
    rho_si = 2329.0
    k_si = 148.0 * ((300.0 / T_eff) ** 1.30)
    cp_si = 712.0 + 0.245 * (T_eff - 298.15) - (1.48e7 / (T_eff ** 2)) + (1.48e7 / (298.15 ** 2))
    cp_si = float(np.clip(cp_si, 500.0, 1050.0))
    return {
        "rho_Si": rho_si,
        "k_Si": float(k_si),
        "Cp_Si": cp_si,
        "alpha_Si": float(k_si / (rho_si * cp_si)),
        "thickness_m": float(thickness_m),
        "emissivity_Si": 0.67,
    }


def get_wafer_contact_angle_deg(
    surface_state="hydrophilic",
    model="H2SO4",
    wt_percent=50.0,
    T_K=298.15,
    wt_peroxide=0.0,
    contact_angle_deg=None,
):
    """
    Returns equilibrium liquid-solid Young contact angle theta_e [deg] on a silicon wafer.
    If `contact_angle_deg` is explicitly supplied, returns it clipped to [1.0, 150.0].
    Otherwise computes theta_e from Zisman / Young wetting physics for:
      - 'hydrophilic': Chemical/thermal SiO2 surface (SPM / SC1 / O3 cleaned, high surface energy,
        theta_e ~ 7-13 deg).
      - 'hydrophobic': HF-last H-terminated Si(100) surface (critical surface tension
        sigma_c ~ 0.024 N/m; DI water ~ 78 deg, 96 wt% H2SO4 ~ 64 deg, 49 wt% HF ~ 50 deg;
        Reinhardt & Kern 2018; Yan 2023a).
    """
    if contact_angle_deg is not None:
        return float(np.clip(contact_angle_deg, 1.0, 150.0))

    sigma = get_surface_tension(T_K, wt_percent, model=model, wt_peroxide=wt_peroxide)
    state = str(surface_state).strip().lower()
    if state in ("hydrophobic", "sih", "hf_last", "bare_si"):
        # Zisman relation on H-terminated Si: cos(theta_e) = 1 - b_SiH * (sigma - sigma_c)
        # Calibrated to DI water (sigma = 0.072 N/m -> theta_e = 78.0 deg -> cos = 0.2079)
        sigma_c = 0.0240
        b_sih = (1.0 - np.cos(np.deg2rad(78.0))) / (0.07199 - sigma_c)
        cos_th = float(np.clip(1.0 - b_sih * max(sigma - sigma_c, 0.0), -0.60, 0.996))
        return float(np.rad2deg(np.arccos(cos_th)))

    # Hydrophilic SiO2 surface (high polar surface energy, complete/near-complete wetting)
    cos_th = float(np.clip(1.0 - 0.42 * max(sigma - 0.020, 0.0), 0.960, 0.998))
    return float(np.rad2deg(np.arccos(cos_th)))


def get_thermal_properties(T_K, wt_percent, model='H2SO4'):
    """
    Returns Thermal Diffusivity (alpha) [m^2/s] needed for Lewis Number.
    """
    k_mix = get_liquid_thermal_conductivity(T_K, wt_percent, model=model)
    Cp_mix = get_liquid_cp(T_K, wt_percent, model=model)
    if model == 'HF':
        rho_mix = calculate_hf_density(wt_percent, T_K)
    elif model == 'H2O2':
        rho_mix = calculate_h2o2_density(wt_percent, T_K)
    elif model == 'CARO':
        rho_mix = calculate_caro_density(wt_percent, T_K)
    else:
        rho_mix = calculate_h2so4_density(wt_percent, T_K)
    return k_mix / (rho_mix * Cp_mix)


def get_liquid_thermal_conductivity(T_K, wt_percent, model='H2SO4'):
    """
    Calculates liquid thermal conductivity k_L [W/(m·K)] as a function of
    temperature and acid weight percentage.
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    k_water = 0.606 + 0.0012 * (T_K - 298.15) - 5e-6 * ((T_K - 298.15) ** 2)
    k_water = float(np.clip(k_water, 0.45, 0.69))

    if model == 'HF':
        k_acid = 0.25 - 0.0005 * (T_K - 298.15)
    elif model == 'H2O2':
        # Schumb et al. (1955) / Merz et al. (EUCASS 2025): pure liquid H2O2 k_L ~ 0.56 W/(m·K) at 25 C
        k_acid = 0.560 + 0.0007 * (T_K - 298.15)
    else:
        k_acid = 0.335 + 0.00025 * (T_K - 298.15)

    return float((1.0 - w) * k_water + w * k_acid - 0.08 * w * (1.0 - w))


def get_liquid_cp(T_K, wt_percent, model='H2SO4'):
    """
    Calculates liquid specific heat capacity Cp_L [J/(kg·K)].
    For H2O2-H2O, uses Giguere et al. (1955) Table II / Jildeh et al. (2019) Eq. B.3:
      Cp_H2O2(25 C) = 2628 J/(kg·K) (0.628 cal/(g·K) = 21.35 cal/(mol·K)).
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    Cp_water = 4184.0
    if model == 'HF':
        Cp_acid = 2550.0 + 2.5 * (T_K - 298.15)
        excess_cp = -650.0 * w * (1.0 - w)
    elif model == 'H2O2':
        Cp_acid = 2628.0 + 1.8 * (T_K - 298.15)
        # Giguere et al. (1955) Table II slight negative excess specific heat
        excess_cp = -115.0 * w * (1.0 - w)
    elif model == 'CARO':
        # Zeleznik (1991) Table 7 H2SO4-H2O heat capacity anchor
        return float(calculate_h2so4_excess_enthalpy(wt_percent, T_K=T_K, input_is_wt=True)['Cp_J_kg_K'])
    else:
        Cp_acid = 1380.0 + 1.85 * (T_K - 298.15)
        excess_cp = -650.0 * w * (1.0 - w)

    return float(max((1.0 - w) * Cp_water + w * Cp_acid + excess_cp, 1000.0))


def get_liquid_viscosity(T_K, wt_percent, model='H2SO4'):
    """
    Calculates dynamic viscosity mu_L [Pa·s] of aqueous acid solution.
    For H2SO4, incorporates the Ota-San experimental 96 wt% temperature table
    and concentration scaling from pure water to concentrated acid.
    For H2O2, calibrated to Phibbs & Giguere (1951), Can. J. Chem. 29, 173-181
    and Saji et al. (2024), J. Mol. Liq. 401, 124530, Fig. 3.
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    T_C = float(T_K - 273.15)

    mu_water = 2.414e-5 * (10.0 ** (247.8 / max(T_K - 140.0, 50.0)))

    if model == 'HF':
        mu_acid = 2.4e-4 * np.exp(850.0 * ((1.0 / T_K) - (1.0 / 298.15)))
        return float(np.exp((1.0 - w) * np.log(mu_water) + w * np.log(mu_acid)))

    if model == 'H2O2':
        # Pure H2O2 viscosity: 1.819 mPa·s at 0 C, 1.249 mPa·s at 20 C, 1.155 mPa·s at 25 C (Phibbs & Giguere 1951)
        mu_h2o2 = 1.155e-3 * np.exp(1690.0 * ((1.0 / T_K) - (1.0 / 298.15)))
        # Phibbs & Giguere (1951) / Saji et al. (2024) H-bonding excess viscosity bump peaking at ~60-70 wt% H2O2
        ln_mu_excess = 0.23 * w * (1.0 - w) * (1.0 + 0.45 * w) * (293.15 / max(T_K, 250.0))
        mu_mix = np.exp((1.0 - w) * np.log(mu_water) + w * np.log(mu_h2o2) + ln_mu_excess)
        return float(max(mu_mix, 1e-4))

    visc_96_mPas = np.array([
        21.0778, 18.1321, 15.7089, 13.6921, 11.9966, 10.5587, 9.33036, 8.27412,
        7.36079, 6.56716, 5.87455, 5.26781, 4.73448, 4.26426, 3.84854, 3.48009,
        3.15278, 2.86141, 2.60153, 2.36931, 2.16144, 1.97508, 1.80773, 1.65724,
        1.52171, 1.3995, 1.28914, 1.18936, 1.09904, 1.01717, 0.942882, 0.875391,
        0.814006, 0.758111, 0.707161, 0.660668, 0.6182, 0.579373, 0.543845, 0.51132,
        0.481544, 0.454323, 0.429565, 0.407491, 0.390266, 0.360563
    ])
    temp_grid_C = np.arange(25, 255, 5)
    mu_96 = float(np.interp(T_C, temp_grid_C, visc_96_mPas)) * 1e-3  # Pa·s

    w_norm = min(w / 0.96, 1.0)
    shape_w = w_norm ** 1.65
    mu_mix = np.exp((1.0 - shape_w) * np.log(mu_water) + shape_w * np.log(mu_96))
    return float(max(mu_mix, 1e-4))


def get_liquid_diffusivity(T_K, wt_percent, model='H2SO4'):
    """
    Calculates effective liquid-phase ambipolar/molecular diffusivity D_L [m^2/s]
    using the Nernst-Haskell limiting ionic diffusivity and Stokes-Einstein viscosity scaling.

    For HF-H2O (Claude Improvement #5):
      - Limiting ionic molar conductivities at 298.15 K:
        lambda_H+^0 = 349.8 S·cm^2/mol, lambda_F-^0 = 55.4 S·cm^2/mol, lambda_HF2-^0 = 75.0 S·cm^2/mol
      - Nernst-Haskell ambipolar diffusivity for (H+, F-):
        D_NH(H+,F-) = (2*R*T / F^2) * (lambda_H+*lambda_F-) / (lambda_H+ + lambda_F-) = 2.546e-9 m^2/s
      - Nernst-Haskell ambipolar diffusivity for (H+, HF2-):
        D_NH(H+,HF2-) = 3.301e-9 m^2/s
      - Molecular undissociated HF diffusivity in water at 298.15 K: D_HF,mol^0 = 1.68e-9 m^2/s

    For H2O2-H2O:
      - Calibrated to Borggaard (1972) / van Stroe-Biezen et al. (1993) / Peralta & Odriozola (2023):
        D(10 C) = 0.88e-9, D(20 C) = 1.35e-9, D(25 C) = 1.54e-9, D(30 C) = 1.75e-9, D(40 C) = 2.20e-9 m^2/s.
    """
    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    if model == 'HF':
        F_const = 96485.3321  # C/mol
        lam_H = 349.8e-4      # S·m^2/mol
        lam_F = 55.4e-4       # S·m^2/mol
        lam_HF2 = 75.0e-4     # S·m^2/mol
        D_nh_F = (2.0 * R * 298.15 / (F_const**2)) * ((lam_H * lam_F) / (lam_H + lam_F))
        D_nh_HF2 = (2.0 * R * 298.15 / (F_const**2)) * ((lam_H * lam_HF2) / (lam_H + lam_HF2))
        D_mol_HF = 1.68e-9
        # Weight between ionic ambipolar diffusion and molecular HF diffusion across concentration
        ion_frac = 0.25 * np.exp(-2.5 * w) + 0.15 * w * (1.0 - w)
        D_0_298 = ion_frac * (0.5 * D_nh_F + 0.5 * D_nh_HF2) + (1.0 - ion_frac) * D_mol_HF
    elif model == 'H2O2':
        D_0_298 = 1.54e-9 * (1.0 - 0.12 * w)
    else:
        D_0_298 = 2.02e-9

    mu_water_298 = 8.90e-4  # Pa·s
    mu_L = get_liquid_viscosity(T_K, wt_percent, model=model)

    D_L = D_0_298 * (T_K / 298.15) * ((mu_water_298 / mu_L) ** 0.85)
    return float(np.clip(D_L, 1e-11, 2e-8))


def get_liquid_ionic_conductivity(T_K, wt_percent, x_speciation=None, density_kg_m3=None, model='H2SO4'):
    """
    Calculates electrical (ionic) conductivity kappa [S/m] of the liquid acid solution
    from true ionic speciation and viscosity-corrected Nernst-Einstein ion mobilities
    (calibrated to Darling 1964 experimental H2SO4 conductivity data).
    """
    if density_kg_m3 is None:
        if model == 'HF':
            density_kg_m3 = calculate_hf_density(wt_percent, T_K)
        elif model == 'H2O2':
            density_kg_m3 = calculate_h2o2_density(wt_percent, T_K)
        else:
            density_kg_m3 = calculate_h2so4_density(wt_percent, T_K)

    mu_L = get_liquid_viscosity(T_K, wt_percent, model=model)
    mu_ref = 8.90e-4  # Water at 298.15 K [Pa·s]

    if x_speciation is not None:
        x_spec = np.asarray(x_speciation, dtype=float)
        x_spec = x_spec / max(np.sum(x_spec), 1e-30)
        if model == 'H2SO4' and len(x_spec) >= 8:
            M_vec = np.array([18.015, 98.079, 19.018, 97.071, 96.063, 37.038, 80.066, 178.142]) * 1e-3
            avg_M = float(np.sum(x_spec * M_vec))
            c_tot = density_kg_m3 / max(avg_M, 1e-6)  # total molarity [mol/m^3]

            c_H3O = c_tot * x_spec[2]
            c_HSO4 = c_tot * x_spec[3]
            c_SO4 = c_tot * x_spec[4]
            c_H5O2 = c_tot * x_spec[5]

            # In concentrated H2SO4 (80-98 wt%), proton Grotthuss hopping requires free/hydrated
            # water bridges and is attenuated by ion-ion relaxation (Darling 1964).
            water_hop_factor = 0.06 + 0.94 * ((x_spec[0] + 0.35 * x_spec[5]) ** 0.65)
            arrhenius_scale = ((mu_ref / mu_L) ** 0.78) * (1.0 + 0.016 * (T_K - 298.15))
            mobility_scale = arrhenius_scale * water_hop_factor

            lam_H3O = 0.03496 * mobility_scale
            lam_H5O2 = 0.02500 * mobility_scale
            lam_HSO4 = 0.00520 * mobility_scale
            lam_SO4 = 0.01600 * mobility_scale

            kappa = (
                c_H3O * lam_H3O
                + c_H5O2 * lam_H5O2
                + c_HSO4 * lam_HSO4
                + 4.0 * c_SO4 * (lam_SO4 / 2.0)
            )
            return float(max(kappa, 0.01))

        elif model == 'HF' and len(x_spec) >= 6:
            M_vec = np.array([18.015, 20.006, 1.008, 18.998, 39.004, 59.010]) * 1e-3
            avg_M = float(np.sum(x_spec * M_vec))
            c_tot = density_kg_m3 / max(avg_M, 1e-6)
            mobility_scale = ((mu_ref / mu_L) ** 0.75) * (1.0 + 0.015 * (T_K - 298.15))
            kappa = c_tot * (
                x_spec[2] * 0.03496
                + x_spec[3] * 0.00554
                + x_spec[4] * 0.00750
                + x_spec[5] * 0.00600
            ) * mobility_scale
            return float(max(kappa, 0.01))

        elif model == 'H2O2' and len(x_spec) >= 6:
            # species_H2O2 = ['H2O', 'H2O2', 'H3O+', 'HO2-', 'OH-', 'H3O2+']
            M_vec = np.array([18.015, 34.0147, 19.018, 33.0067, 17.0073, 35.0227]) * 1e-3
            avg_M = float(np.sum(x_spec * M_vec))
            c_tot = density_kg_m3 / max(avg_M, 1e-6)  # mol/m^3
            mobility_scale = ((mu_ref / mu_L) ** 0.80) * (1.0 + 0.016 * (T_K - 298.15))
            # Trace ionic conductivity of ultra-pure H2O2-H2O (~1e-4 to 5e-4 S/m, peaking around 50-65 wt% H2O2)
            kappa = c_tot * (
                x_spec[2] * 0.03496
                + x_spec[3] * 0.00550
                + x_spec[4] * 0.01980
                + x_spec[5] * 0.02200
            ) * mobility_scale
            return float(max(kappa, 1e-7))

    w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
    if model == 'H2O2':
        kappa_298 = 3.5e-4 * w * (1.0 - w) + 5.5e-6
        return float(max(kappa_298 * (1.0 + 0.018 * (T_K - 298.15)), 1e-7))
    kappa_298 = 380.0 * w * ((1.0 - 0.92 * w) ** 1.8) + 8.5 * (w ** 2) * (1.0 - w)
    return float(max(kappa_298 * (1.0 + 0.018 * (T_K - 298.15)), 0.01))


def get_gas_properties(T_K, P_Pa=101325.0):
    """
    Calculates gas-phase (air/vapor film) physical properties at temperature T_K and pressure P_Pa.
    """
    M_air = 0.02896  # kg/mol
    rho_g = (P_Pa * M_air) / (R * T_K)
    mu_g = 1.716e-5 * ((T_K / 273.15) ** 1.5) * ((273.15 + 110.4) / (T_K + 110.4))
    nu_g = mu_g / max(rho_g, 1e-6)
    Cp_g = 1006.0 + 0.05 * (T_K - 298.15)
    k_g = 0.0241 * ((T_K / 273.15) ** 0.82)
    Pr_g = (Cp_g * mu_g) / k_g
    return {
        "rho_g": float(rho_g),
        "mu_g": float(mu_g),
        "nu_g": float(nu_g),
        "k_g": float(k_g),
        "Cp_g": float(Cp_g),
        "Pr_g": float(Pr_g),
    } 


################################################################################
def calculate_pure_pr_parameters(T, Tc, Pc, omega):
    """
    Calculates pure component Peng-Robinson parameters a_i and b_i.
    
    Inputs:
    T: System Temperature [K]
    Tc: Critical Temperature [K]
    Pc: Critical Pressure [Pa]
    omega: Acentric factor
    """
    # Reduced temperature
    Tr = T / Tc
    
    # m_i polynomial (from your provided equation)
    m = 0.37464 + 1.54226*omega - 0.26992*(omega**2)
    
    # alpha function (from your provided equation)
    alpha = (1 + m * (1 - np.sqrt(Tr)))**2
    
    # Pure component a and b
    # a_i = 0.45724 * (R^2 * Tc^2 / Pc) * alpha
    a_pure = 0.45724 * (R**2 * Tc**2 / Pc) * alpha
    
    # b_i = 0.07780 * (R * Tc / Pc)
    b_pure = 0.07780 * (R * Tc / Pc)
    
    return a_pure, b_pure

def calculate_partial_fugacity_coeffs(T, P, y, Tc_list = Tc, Pc_list = Pc, omega_list = omega, kij = kij):
    """
    Calculates Partial Fugacity Coefficients (phi_i) using Peng-Robinson EOS.
    
    Inputs:
    T: Temperature [K]
    P: Pressure [Pa]
    y: List/Array of mole fractions [y_H2SO4, y_H2O]
    Tc_list, Pc_list, omega_list: Lists of properties aligned with y
    kij: Binary interaction parameter matrix
    """
    N = len(y)
    y = np.array(y)
    
    # 1. Calculate Pure Component Parameters
    pure_a = np.zeros(N)
    pure_b = np.zeros(N)
    for i in range(N):
        pure_a[i], pure_b[i] = calculate_pure_pr_parameters(T, Tc_list[i], Pc_list[i], omega_list[i])
        
    # 2. Mixing Rules (Van der Waals)
    # a_mix = sum(sum(y_i * y_j * a_ij))
    # b_mix = sum(y_i * b_i)
    amix = 0.0
    bmix = 0.0
    aij_mat = np.zeros((N, N))
    
    for i in range(N):
        bmix += y[i] * pure_b[i]
        for j in range(N):
            # Geometric mean combining rule for a_ij with interaction parameter k_ij
            aij_mat[i,j] = np.sqrt(pure_a[i] * pure_a[j]) * (1.0 - kij[i,j])
            amix += y[i] * y[j] * aij_mat[i,j]
            
    # 3. Dimensionless EOS Parameters A and B
    # A = aP / (R^2 T^2)
    A = amix * P / (R**2 * T**2)
    
    # B = bP / (RT)
    B = bmix * P / (R * T)
    
    # 4. Solve Cubic Equation for Z (Compressibility Factor)
    # Z^3 - (1-B)Z^2 + (A - 2B - 3B^2)Z - (AB - B^2 - B^3) = 0
    coeffs = [
        1.0, 
        -(1.0 - B), 
        (A - 2.0*B - 3.0*B**2), 
        -(A*B - B**2 - B**3)
    ]
    
    roots = np.roots(coeffs)
    # Filter for real roots only
    real_roots = np.real(roots[np.isreal(roots)])
    real_roots = np.sort(real_roots)
    
    # For GAS phase, take the largest real root
    Z = real_roots[-1]
    
    # 5. Calculate Partial Fugacity Coefficients (phi_i)
    phi = np.zeros(N)
    sqrt2 = np.sqrt(2.0)
    
    term_log_Z_B = np.log(max(Z - B, 1e-10)) # prevent log(negative)
    term_log_fraction = np.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
    
    for i in range(N):
        # Calculate the derivative term: 2 * sum(y_j * a_ij) / a_mix
        sum_y_aij = 0.0
        for j in range(N):
            sum_y_aij += y[j] * aij_mat[i,j]
            
        # The partial fugacity equation
        # term1 = (b_i / b) * (Z - 1)
        term1 = (pure_b[i] / bmix) * (Z - 1.0)
        
        # term2 = ln(Z - B)
        term2 = term_log_Z_B
        
        # term3 = (A / (2*sqrt(2)*B)) * [ (2*sum(y*a_ij)/a) - (b_i/b) ] * ln(...)
        bracket = (2.0 * sum_y_aij / amix) - (pure_b[i] / bmix)
        term3 = (A / (2.0 * sqrt2 * B)) * bracket * term_log_fraction
        
        ln_phi = term1 - term2 - term3
        phi[i] = np.exp(ln_phi)
        
    return phi



def get_psat_hf(T_system):
    """
    Calculates the saturation vapor pressure of pure liquid Hydrogen Fluoride (HF).

    Calibrated to experimental pure-HF vapor pressures across 273-400 K:
    - Normal boiling point: 19.51 C (292.66 K) at 101,325 Pa (Simons, 1924; Jarry & Davis, 1953)
    - 25.0 C (298.15 K): 1.21 bar; 29.8 C: 1.45 bar; 100-112 C: Munter et al. (1947) / Vieweg (1963)
    
    Args:
        T_system (float): Temperature in Kelvin.
        
    Returns:
        float: Saturation vapor pressure in Pascals (Pa).
    """
    # Calibrated Antoine coefficients for pure liquid HF (log10(P_bar) = A - B / (T + C))
    A = 6.193484
    B = 2530.1363
    C = 116.03495
    
    log10_P_bar = A - (B / (T_system + C))
    P_bar = 10.0 ** log10_P_bar
    P_pa = P_bar * 100000.0
    
    return P_pa


def get_psat_h2o2(T_system, correlation='scatchard'):
    """
    Calculates the saturation vapor pressure of pure liquid Hydrogen Peroxide (H2O2) in Pascals (Pa).

    Correlations:
    - 'scatchard': Scatchard, Kavanagh & Ticknor (1952), J. Am. Chem. Soc. 74, 3715-3720, Eq. (8):
          log10(P_mmHg) = 44.5760 - 4025.3 / T - 12.996 * log10(T) + 0.0046055 * T
      (Gives P_sat(25 C) = 1.964 mmHg = 261.8 Pa; Normal boiling point T_b = 150.2 C = 423.35 K).
    - 'manatt': Manatt & Manatt (2004), Chem. Eur. J. 10, 6540-6557, Eq. (11) (extended to Tc = 730.15 K):
          log10(P_mmHg) = 30.39106 - 3622.309 / T - 7.75652 * log10(T) + 0.00195838 * T

    Args:
        T_system (float): Temperature in Kelvin.
        correlation (str): 'scatchard' (default) or 'manatt'.

    Returns:
        float: Saturation vapor pressure in Pascals (Pa).
    """
    T = float(T_system)
    if correlation == 'manatt':
        log10_P_mmHg = 30.98269 - (3622.309 / T) - 7.75652 * np.log10(T) + 0.00195838 * T
    else:
        log10_P_mmHg = 44.5760 - (4025.3 / T) - 12.996 * np.log10(T) + 0.0046055 * T

    P_mmHg = 10.0 ** log10_P_mmHg
    return float(P_mmHg * 133.322368)


def calculate_h2o2_decomposition_rate(T_system, wt_percent=50.0, mode='unstabilized_hydrothermal'):
    """
    Calculates the first-order liquid-phase thermal decomposition rate constant k_dec(T) [s^-1]
    for H2O2(l) -> H2O(l) + 0.5 O2(g) (Delta H_dec = -23.44 kcal/mol = -98.07 kJ/mol, Giguere et al. 1955).

    Modes:
    - 'unstabilized_hydrothermal': Foustoukos et al. (2011), Geochim. Cosmochim. Acta 75, 1594-1607, Table 2:
          k_dec(T) = A * exp(-Ea / (R * T)),   A = 728 s^-1, Ea = 45.1 kJ/mol
      (Benchmarked against Lin et al. 1991 & Croiset et al. 1997 across 60-200 C).
    - 'pH_dependent_inczedy': Incorporates the Inczedy & Erdey (1962) perhydroxyl [HO2-] maximum
      around 60-65 wt% H2O2 where base-catalyzed homogeneous decomposition peaks.
    - 'stabilized_semiconductor': High-purity stabilized H2O2 (Schumb et al. 1955; ~1e-3x hydrothermal rate).
    """
    T = float(T_system)
    A_foust = 728.0
    Ea_foust = 45100.0  # J/mol
    k_base = A_foust * np.exp(-Ea_foust / (R * T))

    if mode == 'pH_dependent_inczedy':
        w = float(np.clip(wt_percent / 100.0, 0.0, 1.0))
        # Inczedy & Erdey (1962): [HO2-] peaks at 65 wt% H2O2
        ho2_factor = 0.25 + 3.2 * (w ** 1.2) * ((1.0 - w) ** 0.85)
        return float(k_base * ho2_factor)
    elif mode == 'stabilized_semiconductor':
        return float(k_base * 1e-3)
    return float(k_base)


def calculate_hf_vapor_association(T_K, P_Pa=101325.0, y_hf=1.0):
    """
    Calculates vapor-phase Hydrogen Fluoride (HF) self-association into
    monomers (HF), dimers (HF)2, hexamers (HF)6, and octamers (HF)8
    following the Schotte (1980) / Lee & Kim (2001) chemical association EOS:
        i HF <-> (HF)_i,   i = 2, 6, 8

    References:
    - W. Schotte, Ind. Eng. Chem. Process Des. Dev. 19 (1980) 432-439.
    - J. Lee, H. Kim, Fluid Phase Equilibria 190 (2001) 47-59, Eqs. (1)-(16).
    - P. Wang, A. Anderko, R. D. Young, Fluid Phase Equilibria 203 (2002) 141-176, Figs. 18-19.
    - R. W. Long, J. H. Hildebrand, W. E. Morrell, J. Am. Chem. Soc. 65 (1943) 182-187.

    Args:
        T_K (float): Temperature in Kelvin.
        P_Pa (float): Total gas pressure in Pascals (default 101325.0 Pa).
        y_hf (float): Apparent (analytical/stoichiometric) mole fraction of HF in vapor [0, 1].

    Returns:
        dict: Vapor association properties containing:
            - 'Z_ch': Chemical compressibility factor n_T / n_0
            - 'inv_Z': Reciprocal compressibility factor 1 / Z_ch = n_0 / n_T
            - 'phi_hf_ch': Chemical fugacity coefficient of HF (z_1 / (y_hf * Z_ch))
            - 'phi_h2o_ch': Chemical fugacity coefficient of H2O (1 / Z_ch)
            - 'z_monomer': True vapor mole fraction of HF monomer (HF)
            - 'z_dimer': True vapor mole fraction of HF dimer (HF)2
            - 'z_hexamer': True vapor mole fraction of HF hexamer (HF)6
            - 'z_octamer': True vapor mole fraction of HF octamer (HF)8
            - 'z_h2o': True vapor mole fraction of H2O
            - 'oligomer_distribution': Fraction of HF oligomers [z1, z2, z6, z8] normalized to HF species
            - 'MW_eff_hf': Effective apparent molecular weight of HF vapor (g/mol)
    """
    from scipy.optimize import brentq

    T = float(T_K)
    P_bar = max(float(P_Pa) * 1e-5, 1e-12)
    y_A = float(np.clip(y_hf, 0.0, 1.0))
    y_B = 1.0 - y_A

    if y_A <= 1e-12:
        return {
            'Z_ch': 1.0,
            'inv_Z': 1.0,
            'phi_hf_ch': 1.0,
            'phi_h2o_ch': 1.0,
            'z_monomer': 0.0,
            'z_dimer': 0.0,
            'z_hexamer': 0.0,
            'z_octamer': 0.0,
            'z_h2o': 1.0,
            'oligomer_distribution': np.array([1.0, 0.0, 0.0, 0.0]),
            'MW_eff_hf': 20.0063,
        }

    # Lee & Kim (2001) Eq. (15): Dimerization equilibrium constant K (bar^-1)
    ln_K = (
        4174.107 / T
        + 33.6226 * np.log(T)
        - 0.1846 * T
        + 0.0001304 * (T ** 2)
        - 164.1108
    )
    K_dim = np.exp(ln_K)

    # Lee & Kim (2001) Eq. (3) with optimal kappa = 4.665:
    # f(j) = kappa^(j-1) / (j-1)!
    kappa = 4.665
    f_vals = [1.0, kappa, (kappa**2)/2.0, (kappa**3)/6.0, (kappa**4)/24.0, (kappa**5)/120.0, (kappa**6)/720.0]
    K2 = f_vals[0] * K_dim
    K6 = np.prod(f_vals[:5]) * (K_dim ** 5)
    K8 = np.prod(f_vals[:7]) * (K_dim ** 7)

    # True mole fractions in vapor mixture of HF oligomers (1, 2, 6, 8) + non-associating H2O (B):
    # Let z_1 be the true mole fraction of HF monomer in the vapor mixture.
    # Then z_i = K_i * P_bar^(i-1) * z_1^i for i = 2, 6, 8.
    # Total HF stoichiometric moles per true vapor mole:
    # S_HF(z_1) = z_1 + 2*z_2 + 6*z_6 + 8*z_8
    # Total oligomer true mole fraction:
    # S_true(z_1) = z_1 + z_2 + z_6 + z_8
    # Since y_A = S_HF / (S_HF + z_B) and z_B = 1 - S_true(z_1):
    # y_A * (1 - S_true(z_1) + S_HF(z_1)) - S_HF(z_1) = 0
    def residual(z1):
        z2 = K2 * P_bar * (z1 ** 2)
        z6 = K6 * (P_bar ** 5) * (z1 ** 6)
        z8 = K8 * (P_bar ** 7) * (z1 ** 8)
        S_true = z1 + z2 + z6 + z8
        S_HF = z1 + 2.0 * z2 + 6.0 * z6 + 8.0 * z8
        return y_A * (1.0 - S_true + S_HF) - S_HF

    z1_max = brentq(
        lambda z: z + K2 * P_bar * (z**2) + K6 * (P_bar**5) * (z**6) + K8 * (P_bar**7) * (z**8) - 1.0,
        0.0, 1.0
    )
    if y_A >= 1.0 - 1e-12:
        z1 = z1_max
    else:
        z1 = brentq(residual, 0.0, z1_max)

    z2 = K2 * P_bar * (z1 ** 2)
    z6 = K6 * (P_bar ** 5) * (z1 ** 6)
    z8 = K8 * (P_bar ** 7) * (z1 ** 8)
    S_true = z1 + z2 + z6 + z8
    S_HF = z1 + 2.0 * z2 + 6.0 * z6 + 8.0 * z8
    z_h2o = max(0.0, 1.0 - S_true)

    # n_0 / n_T = S_HF + z_h2o
    inv_Z = S_HF + z_h2o
    Z_ch = 1.0 / inv_Z

    # Chemical fugacity coefficients (Malanowski & Anderko, 1992):
    # phi_HF^ch = z_1 / (y_A * Z_ch), phi_H2O^ch = z_h2o / (y_B * Z_ch) = 1 / Z_ch
    phi_hf_ch = z1 / max(y_A * Z_ch, 1e-30)
    phi_h2o_ch = 1.0 / Z_ch

    olig_dist = np.array([z1, z2, z6, z8]) / max(S_true, 1e-30)
    MW_eff_hf = 20.0063 * (S_HF / max(S_true, 1e-30))

    return {
        'Z_ch': float(Z_ch),
        'inv_Z': float(inv_Z),
        'phi_hf_ch': float(phi_hf_ch),
        'phi_h2o_ch': float(phi_h2o_ch),
        'z_monomer': float(z1),
        'z_dimer': float(z2),
        'z_hexamer': float(z6),
        'z_octamer': float(z8),
        'z_h2o': float(z_h2o),
        'oligomer_distribution': olig_dist,
        'MW_eff_hf': float(MW_eff_hf),
    }


#########################################################################################################
# Zeleznik (1991) Excess Enthalpy & Heat Capacity + Caro's Acid / SPM Properties, H0 & Radical Kinetics
#########################################################################################################
from scipy.interpolate import CubicSpline

# Exact transcription of Zeleznik (1991), J. Phys. Chem. Ref. Data 20(6), 1157-1200, Table 7 (p. 1191)
# at T_ref = 298.150 K, P = 0.10000 MPa across x_1 = 0.00, 0.02, ..., 1.00 (1 = H2SO4, 2 = H2O):
_ZELEZNIK_X1_GRID = np.linspace(0.0, 1.0, 51)

# Dimensionless molar excess enthalpy H^(r)/RT at 298.15 K (exact 0 at pure H2O and pure H2SO4):
_ZELEZNIK_HR_OVER_RT_298 = np.array([
     0.0000, -0.6184, -1.2175, -1.7819, -2.3069, -2.7912, -3.2353, -3.6403, -4.0074, -4.3382,
    -4.6341, -4.8965, -5.1264, -5.3249, -5.4929, -5.6317, -5.7422, -5.8252, -5.8816, -5.9124,
    -5.9183, -5.9004, -5.8598, -5.7973, -5.7143, -5.6117, -5.4909, -5.3531, -5.1995, -5.0314,
    -4.8501, -4.6566, -4.4521, -4.2377, -4.0144, -3.7834, -3.5458, -3.3026, -3.0550, -2.8041,
    -2.5508, -2.2958, -2.0398, -1.7828, -1.5245, -1.2636, -0.9983, -0.7270, -0.4496, -0.1742,
     0.0000,
], dtype=float)

# Dimensionless molar isobaric heat capacity Cp / R at 298.15 K (Zeleznik 1991 Table 7, p. 1191):
_ZELEZNIK_CP_OVER_R_298 = np.array([
     9.0620,  9.0104,  9.0941,  9.1808,  9.2273,  9.2342,  9.2160,  9.1907,  9.1749,  9.1823,
     9.2227,  9.3025,  9.4247,  9.5889,  9.7931, 10.0326, 10.3016, 10.5931, 10.8995, 11.2130,
    11.5259, 11.8312, 12.1223, 12.3936, 12.6407, 12.8604, 13.0507, 13.2108, 13.3414, 13.4446,
    13.5236, 13.5827, 13.6274, 13.6634, 13.6974, 13.7362, 13.7860, 13.8528, 13.9415, 14.0558,
    14.1973, 14.3659, 14.5588, 14.7705, 14.9936, 15.2194, 15.4397, 15.6528, 15.8759, 16.1773,
    16.7420,
], dtype=float)

# Dimensionless molar isobaric heat capacity Cp / R at 300.00 K (Zeleznik 1991 Table 7, p. 1192):
_ZELEZNIK_CP_OVER_R_300 = np.array([
     9.0619,  9.0124,  9.0964,  9.1824,  9.2282,  9.2345,  9.2160,  9.1908,  9.1755,  9.1838,
     9.2256,  9.3070,  9.4310,  9.5971,  9.8030, 10.0440, 10.3140, 10.6060, 10.9126, 11.2258,
    11.5381, 11.8424, 12.1323, 12.4022, 12.6477, 12.8658, 13.0543, 13.2129, 13.3422, 13.4443,
    13.5225, 13.5820, 13.6272, 13.6638, 13.6983, 13.7376, 13.7880, 13.8555, 13.9449, 14.0600,
    14.2025, 14.3721, 14.5662, 14.7791, 15.0033, 15.2302, 15.4517, 15.6660, 15.8906, 16.1942,
    16.7745,
], dtype=float)

_SPLINE_HE_298 = CubicSpline(_ZELEZNIK_X1_GRID, _ZELEZNIK_HR_OVER_RT_298 * R * 298.15, bc_type='natural')
_SPLINE_CP_298 = CubicSpline(_ZELEZNIK_X1_GRID, _ZELEZNIK_CP_OVER_R_298 * R, bc_type='natural')
_SPLINE_DCP_DT = CubicSpline(
    _ZELEZNIK_X1_GRID, (_ZELEZNIK_CP_OVER_R_300 - _ZELEZNIK_CP_OVER_R_298) * R / 1.85, bc_type='natural'
)


def calculate_h2so4_excess_enthalpy(wt_or_x, T_K=298.15, input_is_wt=True):
    """
    Calculates Gibbs-Duhem-exact molar excess enthalpy H^E [J/mol], partial molar
    excess enthalpies H_1^E (H2SO4) and H_2^E (H2O) [J/mol], and mixture isobaric
    heat capacity Cp [J/(mol·K) and J/(kg·K)] of aqueous H2SO4 from Zeleznik (1991),
    J. Phys. Chem. Ref. Data 20(6), 1157-1200, Table 7.

    Enforces exact thermodynamic consistency:
        H_1^E = H^E + (1 - x_1) * (dH^E / dx_1)
        H_2^E = H^E - x_1 * (dH^E / dx_1)
        dH^E / dT = Cp^E(x_1, T) = Cp(x_1, T) - [x_1 * Cp_1^0(T) + (1 - x_1) * Cp_2^0(T)]
    """
    T = float(np.clip(T_K, 250.0, 550.0))
    dT = T - 298.15

    if input_is_wt:
        w = float(np.clip(wt_or_x, 0.0, 100.0)) / 100.0
        n1 = w / 98.079
        n2 = (1.0 - w) / 18.01528
        x1 = float(np.clip(n1 / max(n1 + n2, 1e-30), 0.0, 1.0))
    else:
        x1 = float(np.clip(wt_or_x, 0.0, 1.0))
    x2 = 1.0 - x1

    hE_298 = float(_SPLINE_HE_298(x1))
    dhE_dx1_298 = float(_SPLINE_HE_298(x1, 1))

    cp_298 = float(_SPLINE_CP_298(x1))
    dcp_dx1_298 = float(_SPLINE_CP_298(x1, 1))
    dcp_dT = float(np.clip(_SPLINE_DCP_DT(x1), -0.05, 0.35))
    ddcp_dx1_dT = float(np.clip(_SPLINE_DCP_DT(x1, 1), -1.0, 1.0))

    cp0_w_298 = float(_SPLINE_CP_298(0.0))
    cp0_s_298 = float(_SPLINE_CP_298(1.0))
    dcp0_w_dT = float(_SPLINE_DCP_DT(0.0))
    dcp0_s_dT = float(_SPLINE_DCP_DT(1.0))

    cp_id_298 = x1 * cp0_s_298 + x2 * cp0_w_298
    dcp_id_dx1_298 = cp0_s_298 - cp0_w_298
    dcp_id_dT = x1 * dcp0_s_dT + x2 * dcp0_w_dT
    ddcp_id_dx1_dT = dcp0_s_dT - dcp0_w_dT

    cpE_298 = cp_298 - cp_id_298
    dcpE_dx1_298 = dcp_dx1_298 - dcp_id_dx1_298
    dcpE_dT = dcp_dT - dcp_id_dT
    ddcpE_dx1_dT = ddcp_dx1_dT - ddcp_id_dx1_dT

    # Temperature integration H^E(T) = H^E(298.15) + Cp^E(298.15)*dT + 0.5*(dCp^E/dT)*dT^2
    hE_T = hE_298 + cpE_298 * dT + 0.5 * dcpE_dT * (dT ** 2)
    dhE_dx1_T = dhE_dx1_298 + dcpE_dx1_298 * dT + 0.5 * ddcpE_dx1_dT * (dT ** 2)
    if x1 <= 1e-14 or x1 >= 1.0 - 1e-14:
        hE_T = 0.0

    H1_E = hE_T + x2 * dhE_dx1_T
    H2_E = hE_T - x1 * dhE_dx1_T

    cp_mol_T = max(cp_298 + dcp_dT * dT, 55.0)
    MW_mix_kg = (x1 * 98.079 + x2 * 18.01528) * 1e-3
    cp_kg_T = cp_mol_T / max(MW_mix_kg, 1e-6)

    return {
        'x_H2SO4': x1,
        'wt_H2SO4': (x1 * 98.079 / max(x1 * 98.079 + x2 * 18.01528, 1e-30)) * 100.0,
        'H_E_J_mol': float(hE_T),
        'H_H2SO4_E_J_mol': float(H1_E),
        'H_H2O_E_J_mol': float(H2_E),
        'Cp_J_mol_K': float(cp_mol_T),
        'Cp_J_kg_K': float(cp_kg_T),
        'Cp_E_J_mol_K': float(cpE_298 + dcpE_dT * dT),
    }


def calculate_caro_density(wt_acid, T_K=298.15, wt_peroxide=0.0, wt_caro=0.0):
    """
    Calculates liquid density [kg/m^3] of ternary/quaternary H2SO4-H2O2-H2SO5-H2O
    (Caro's acid / Piranha / SPM) solutions using additive partial specific volumes
    anchored to Perry's H2SO4-H2O table, Easton et al. (1952) H2O2-H2O density, and
    Kyrki (1963) pure H2SO5 liquid density (~1740 kg/m^3 at 298.15 K).

    Compatible with 2-argument calls `calculate_caro_density(wt_total_solute, T_K)`.
    """
    w_s = max(float(wt_acid), 0.0) / 100.0
    w_p = max(float(wt_peroxide), 0.0) / 100.0
    w_c = max(float(wt_caro), 0.0) / 100.0
    w_sol = min(w_s + w_p + w_c, 0.9999)
    if w_sol <= 1e-12:
        return float(calculate_h2so4_density(0.0, T_K))

    # Normalize if sum slightly exceeds 1
    if w_s + w_p + w_c > 0.9999:
        scale = 0.9999 / (w_s + w_p + w_c)
        w_s *= scale
        w_p *= scale
        w_c *= scale

    # Effective binary acid+water density for the sulfate/peroxysulfate electrolyte backbone
    wt_backbone = min((w_s + w_c) / max(1.0 - w_p, 1e-6) * 100.0, 100.0)
    rho_sw = calculate_h2so4_density(wt_backbone, T_K)
    rho_pw = calculate_h2o2_density(100.0, T_K)
    # Pure H2SO5 is slightly less dense than pure H2SO4 (~1740 vs 1830 kg/m^3 at 25 C; Kyrki 1963)
    rho_caro_pure = max(1740.0 - 0.95 * (float(T_K) - 298.15), 1350.0)
    rho_s_pure = max(calculate_h2so4_density(100.0, T_K), 1400.0)

    v_spec = ((1.0 - w_p) / rho_sw) + (w_p / rho_pw) + w_c * ((1.0 / rho_caro_pure) - (1.0 / rho_s_pure))
    return float(1.0 / max(v_spec, 1e-5))


# Hammett acidity function H_0(w, 298.15 K) of aqueous H2SO4 (Paul & Long 1957;
# Jorgenson & Hartter 1963; Johnson, Katritzky & Shapiro 1969, JACS 91, 6654-6657):
_HAMMETT_WT_GRID = np.array([
    0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 65.0, 70.0,
    75.0, 80.0, 85.0, 90.0, 92.0, 94.0, 96.0, 98.0, 99.0, 100.0,
], dtype=float)
_HAMMETT_H0_298 = np.array([
    0.80, -0.02, -0.43, -1.10, -1.73, -2.42, -3.38, -4.46, -5.10, -5.80,
    -6.60, -7.52, -8.29, -8.92, -9.23, -9.59, -9.88, -10.44, -10.95, -11.93,
], dtype=float)


def calculate_hammett_H0(wt_h2so4, T_K=298.15):
    """
    Evaluates the temperature-dependent Hammett acidity function H_0(w, T) of
    aqueous H2SO4 across 0-100 wt% and 273-523 K per Johnson, Katritzky & Shapiro
    (1969), J. Am. Chem. Soc. 91, 6654-6657 (|H_0| attenuates inversely with T).
    """
    wt = float(np.clip(wt_h2so4, 0.0, 100.0))
    T = float(np.clip(T_K, 250.0, 600.0))
    h0_298 = float(np.interp(wt, _HAMMETT_WT_GRID, _HAMMETT_H0_298))
    if h0_298 < 0.0:
        return float(h0_298 * ((298.15 / T) ** 0.82))
    return float(h0_298)


def calculate_o2_solubility_h2so4(wt_h2so4, T_K=298.15, P_O2_Pa=101325.0):
    """
    Calculates dissolved O2 Henry saturation concentration c_O2,sat [mol/L] in
    aqueous H2SO4 at temperature T_K [K] and O2 partial pressure P_O2_Pa [Pa],
    accounting for Sechenov electrolyte salting-out (Narita et al. 1983;
    Weisenberger & Schumpe 1996; Tromans 1998) and van 't Hoff temperature dependence.
    """
    T = float(np.clip(T_K, 273.15, 550.0))
    P_atm = max(float(P_O2_Pa) / 101325.0, 0.0)
    # Pure water O2 Henry constant at 298.15 K: 1.26e-3 M/atm, dH_sol = -12.0 kJ/mol
    c0_w = 1.26e-3 * np.exp((-12000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    w = float(np.clip(wt_h2so4, 0.0, 100.0)) / 100.0
    # Sechenov salting-out peaking around 65-75 wt% (ionic strength maximum), partial recovery in pure H2SO4
    salting_factor = np.exp(-1.55 * w * (1.0 - 0.38 * (w ** 2)))
    return float(max(c0_w * salting_factor * P_atm, 1e-9))


def calculate_caro_kinetics_and_radicals(
    T_K,
    c_H2SO4_M,
    c_H2O2_M,
    c_Caro_M,
    c_H2O_M,
    wt_h2so4_eq,
    K_eq_app=None,
    pH_eff=-1.0,
    trace_metal_ppm=0.0,
):
    """
    Computes finite-rate chemical kinetics [mol/(L·s)] and quasi-steady-state
    free-radical / singlet-oxygen concentrations [mol/L] for Caro's acid / SPM:

    1. Reversible peresterification / hydrolysis (Monger & Redlich 1956, J. Phys. Chem. 60, 797;
       Kyrki 1963; Dalleska et al. 2000, J. Phys. Chem. A 104):
           H2SO4 + H2O2  <=>  H2SO5 + H2O     (H_0 acid-catalyzed, exact k_b = k_f / K_eq_app)
    2. Caro's acid homolytic O-O cleavage generating hydroxyl & sulfate radicals
       (Christenson et al. 2008; Sasahira et al. 2022, ECS Trans. 108(4), 185):
           H2SO5 -> OH• + HSO4• (SO4•-)
    3. H2O2 homolytic & concentrated-acid thermal decomposition
       (Wu, Chen, Cheng, Lee & Shu 2008, J. Therm. Anal. Calorim. 93, 115; Kuhn 1957):
           H2O2 -> 2 OH•  ->  H2O + 0.5 O2
    4. Bimolecular cross-peroxide decomposition generating singlet oxygen 1O2
       (Evans & Upton 1985; Goodman & Robson 1963):
           H2SO5 + H2O2 -> H2SO4 + H2O + 1O2 -> O2(g)
    5. Dilute/neutral Ball & Edwards (1956, JACS 78, 1125) pathway:
           HSO5- + SO5^2- -> 2 SO4^2- + H+ + 1O2   (pKa2 = 9.40; negligible in acidic SPM)
    """
    T = float(np.clip(T_K, 260.0, 600.0))
    cS = max(float(c_H2SO4_M), 0.0)
    cP = max(float(c_H2O2_M), 0.0)
    cC = max(float(c_Caro_M), 0.0)
    cW = max(float(c_H2O_M), 1e-9)
    wt_eq = float(np.clip(wt_h2so4_eq, 0.0, 100.0))

    H0 = calculate_hammett_H0(wt_eq, T_K=T)
    # Acid-catalysis enhancement factor from protonation of H2SO4 / HSO4- (Dalleska et al. 2000; Monger & Redlich 1956):
    # Matches Monger & Redlich (1956) half-times at 25 C (~45 min at 65 wt%, ~3 min at 78 wt%, ~12 s at 88 wt%, ~2 s at 94 wt%)
    # and < 1 s equilibration at 110-130 C in 4:1 SPM (Christenson et al. 2008).
    acid_drive = (10.0 ** (0.48 * max(-H0 - 4.0, 0.0))) / (1.0 + 0.02 * (10.0 ** (0.48 * max(-H0 - 9.2, 0.0))))
    arr_form = np.exp((-56500.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    k_f = 1.65e-5 * acid_drive * arr_form  # M^-1 s^-1

    if K_eq_app is None:
        # Apparent concentration equilibrium quotient [Caro][H2O]/([H2SO4][H2O2]) fallback
        K_eq_app = (10.0 ** (-1.92 + 0.187 * min(cS, 18.0))) * np.exp((-5720.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    K_eq_eff = max(float(K_eq_app), 1e-8)
    k_b = k_f / K_eq_eff

    r_form_fwd = k_f * cS * cP
    r_form_rev = k_b * cC * cW
    r_caro_net = r_form_fwd - r_form_rev  # M/s (+ forms Caro, - hydrolyzes Caro)

    # (D1) Caro homolytic O-O cleavage: H2SO5 -> OH• + SO4•- (Christenson 2008: t_1/2 ~ 1.5 h at 130 C; Sasahira 2022)
    # Undissociated molecular H2SO5 fraction increases above 85 wt% H2SO4, accelerating O-O homolysis:
    f_mol_caro = 1.0 / (1.0 + 10.0 ** (9.3 + H0))
    k_hom_C = (2.8e-9 + 1.4e-8 * f_mol_caro) * np.exp((-106000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    if trace_metal_ppm > 0.0:
        k_hom_C *= (1.0 + 0.35 * float(trace_metal_ppm))
    r_hom_C = k_hom_C * cC  # M/s

    # (D2) H2O2 thermal + concentrated-acid decomposition (Wu et al. 2008 Table 4; Kuhn 1957):
    k_hom_P = 3.2e-8 * np.exp((-92000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    # Concentrated-acid H3O2+ catalyzed pathway + Kuhn (1957) >92 wt% acceleration:
    acid_p_factor = 1.0 + 0.18 * (10.0 ** (0.35 * max(-H0 - 6.5, 0.0)))
    k_dec_P = (1.8e-7 * acid_p_factor) * np.exp((-82000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    if trace_metal_ppm > 0.0:
        k_dec_P *= (1.0 + 0.80 * float(trace_metal_ppm))
    r_hom_P = k_hom_P * cP
    r_dec_P_total = (k_hom_P + k_dec_P) * cP  # M/s

    # (D3) Bimolecular cross-peroxide decomposition: H2SO5 + H2O2 -> H2SO4 + H2O + 1O2
    k_cross = 2.4e-4 * (1.0 + 2.5 * f_mol_caro) * np.exp((-68000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    r_cross = k_cross * cC * cP  # M/s

    # (D4) Ball & Edwards (1956) pH ~ 9.4 pathway: r_BE = k_BE * [HSO5-] * [SO5^2-]
    pKa2_T = 9.40 - 0.012 * (T - 298.15)
    ratio_so5_hso5 = 10.0 ** np.clip(float(pH_eff) - pKa2_T, -25.0, 2.0)
    c_HSO5_est = cC / (1.0 + ratio_so5_hso5)
    c_SO5_est = c_HSO5_est * ratio_so5_hso5
    k_BE = 0.041 * np.exp((-45200.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    r_BE = k_BE * c_HSO5_est * c_SO5_est  # M/s

    # Total O2 gas generation rate [mol/(L·s)]:
    # Each homolytic/thermal H2O2 or Caro loss yields 0.5 mol O2; each cross or BE reaction yields 1.0 mol O2
    r_O2_gen = 0.5 * r_dec_P_total + 0.5 * r_hom_C + 1.0 * r_cross + 1.0 * r_BE

    # Quasi-Steady-State Free-Radical Concentrations (Buxton et al. 1988; Neta, Huie & Ross 1988):
    arr_diff = np.exp((-14000.0 / R) * ((1.0 / T) - (1.0 / 298.15)))
    k_OH_P = 2.7e7 * arr_diff
    k_OH_C = 1.7e7 * arr_diff
    k_OH_HSO4 = 4.7e5 * arr_diff
    k_SO4_P = 1.2e7 * arr_diff
    k_SO4_C = 1.0e5 * arr_diff
    k_SO4_W = 25.0 * arr_diff
    k_term_rad = 5.0e8 * arr_diff

    R_init_OH = 2.0 * r_hom_P + r_hom_C
    R_init_SO4 = r_hom_C
    R_init_tot = R_init_OH + R_init_SO4

    # Radical sink frequencies [s^-1], floored by quadratic self-termination sqrt(2 * k_t * R_init)
    term_floor = np.sqrt(max(2.0 * k_term_rad * R_init_tot, 1e-30))
    sink_OH = k_OH_P * cP + k_OH_C * cC + k_OH_HSO4 * cS + term_floor + 1e2
    c_OH_rad = R_init_OH / sink_OH

    # HSO4- scavenging of OH• converts OH• into longer-lived SO4•- / HSO4• radical in concentrated H2SO4!
    R_prod_SO4 = R_init_SO4 + (k_OH_HSO4 * cS) * c_OH_rad
    sink_SO4 = k_SO4_P * cP + k_SO4_C * cC + k_SO4_W * min(cW / 55.5, 1.0) + term_floor + 20.0
    c_SO4_rad = R_prod_SO4 / sink_SO4

    # Peroxyl / superoxide-acid radical HO2• formed by OH•/SO4•- + H2O2, terminated via 2 HO2• -> H2O2 + O2
    R_prod_HO2 = (k_OH_P * c_OH_rad + k_SO4_P * c_SO4_rad) * cP + (k_OH_C * c_OH_rad + k_SO4_C * c_SO4_rad) * cC
    k_t_HO2 = 8.3e5 * arr_diff
    c_HO2_rad = np.sqrt(max(R_prod_HO2 / max(2.0 * k_t_HO2, 1.0), 0.0))

    # Singlet oxygen 1O2 concentration from cross-peroxide + Ball-Edwards, quenched at k_d ~ 2.5e5 s^-1
    k_quench_1O2 = 2.5e5
    c_1O2 = (r_cross + r_BE) / k_quench_1O2

    return {
        'k_f_M_s': float(k_f),
        'k_b_M_s': float(k_b),
        'r_form_fwd_M_s': float(r_form_fwd),
        'r_form_rev_M_s': float(r_form_rev),
        'r_caro_net_M_s': float(r_caro_net),
        'r_hom_Caro_M_s': float(r_hom_C),
        'r_hom_H2O2_M_s': float(r_hom_P),
        'r_dec_H2O2_M_s': float(r_dec_P_total),
        'r_cross_M_s': float(r_cross),
        'r_BallEdwards_M_s': float(r_BE),
        'r_O2_gen_M_s': float(r_O2_gen),
        'r_radical_init_M_s': float(R_init_tot),
        'c_OH_rad_M': float(c_OH_rad),
        'c_SO4_rad_M': float(c_SO4_rad),
        'c_HO2_rad_M': float(c_HO2_rad),
        'c_1O2_M': float(c_1O2),
        'H0_hammett': float(H0),
        'f_molecular_H2SO5': float(f_mol_caro),
    }

# --- Example Usage with Data from Image ---

# 1. Component Data (H2SO4, H2O)
# Note: Pressure converted from bar to Pa (1 bar = 100,000 Pa)

# 2. System Conditions
T_sys = 410.0  # K (from your example)
P_sys = 101325.0 # Pa (1 atm example)

# 3. Gas Composition (y)
# Example: Trace acid vapor
y_gas = [0.00005, 0.99995] 



# 5. Calculation
phi = calculate_partial_fugacity_coeffs(T_sys, P_sys, y_gas)

# print(f"Conditions: T={T_sys} K, P={P_sys} Pa")
# print(f"Gas Composition: y_H2SO4={y_gas[0]}, y_H2O={y_gas[1]}")
# print("-" * 30)
# print(f"phi_H2SO4: {phi[0]:.4f}")
# print(f"phi_H2O:   {phi[1]:.4f}")
# print("-" * 30)
# print(f"Fugacity f_H2SO4 = y * phi * P = {y_gas[0] * phi[0] * P_sys:.4e} Pa")
# print(f"Fugacity f_H2O   = y * phi * P = {y_gas[1] * phi[1] * P_sys:.4e} Pa")