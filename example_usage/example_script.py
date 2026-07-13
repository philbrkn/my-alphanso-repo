# Example Python script to run an ALPHANSO calculation directly

import logging

from alphanso.transport import Transport

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# --- Beam Calculation ---
# This example demonstrates a simple beam calculation.
print("Running Favorite Test Problem 1...")
fav1_config = {
    "name": "Favorite test problem 1",
    "calc_type": "homogeneous",
    # "matdef": {"Be-9": 1.0},
    "matdef": {
        94239: 8.42143e-1,  # Pu-239 (ZAID format: ZZZAAA)
        94240: 3.98484e-2,  # Pu-240
        8016: 1.17958e-1,
        8017: 5.02911e-5,
        # 8000: 0.15,  # Natural oxygen (AAA=000 for natural abundances)
    },
    # "beam_energy": 5.0,
    "output_dir": "./favorite_test1_output",
    "num_alpha_groups": 100,
    # "min_alpha_energy": 1e-11,
    # "max_alpha_energy": 15,
    "caluculate_gammas": False,
}

fav1_results = Transport.calculate(fav1_config)
# print(beam_results)
print(f"\nTarget total yield: {fav1_results['an_yield']:.8e} n/s/cm^2")
print(f"Gamma yield: {fav1_results['gamma_yield']:.8e} n/s/cm^2")

# --- Homogeneous Calculation ---
# This example demonstrates a homogeneous calculation with a UO2-like material.

# print("\nRunning Homogeneous Calculation...")
# homogeneous_config = {
#     "name": "Example Homogeneous Calculation from Script",
#     "calc_type": "homogeneous",
#     "matdef": {
#         92235: 0.5,  # U-235 (ZAID format: ZZZAAA)
#         92238: 0.35,  # U-238
#         8000: 0.15,  # Natural oxygen (AAA=000 for natural abundances)
#     },
#     "output_dir": "./homogeneous_example_output",
# }
#
# homogeneous_results = Transport.calculate(homogeneous_config)
# print(homogeneous_results)

# --- Interface Calculation ---
# This example demonstrates an interface calculation with Pu-238 source and Be-9 target.

# print("\nRunning Interface Calculation...")
# interface_config = {
#     "name": "Example Interface Calculation from Script",
#     "calc_type": "interface",
#     "source_matdef": {"Pu-238": 1.0},
#     "source_density": 19.8,  # g/cm^3
#     "target_matdef": {"Be-9": 1.0},
#     "output_dir": "./interface_example_output",
# }
#
# interface_results = Transport.calculate(interface_config)
# print(f"Interface yield: {interface_results['an_yield']:.3e} n/s/cm^2")

# --- Sandwich Calculation ---
# This example demonstrates a multi-layer sandwich calculation.

# print("\nRunning Sandwich Calculation...")
# sandwich_config = {
#     "name": "Example Multi-Layer Sandwich from Script",
#     "calc_type": "sandwich",
#     "source_matdef": {"Pu-238": 1.0},
#     "source_density": 19.8,  # g/cm^3
#     "target_matdef": {"Be-9": 1.0},
#     "intermediate_layers": [
#         {
#             "matdef": {
#                 "C": 1.0
#             },  # Natural abundances can be input by omitting atomic mass
#             "density": 2.26,
#             "thickness": 1.0e-4,  # 1 micron
#         },
#         {
#             "matdef": {"Al-27": 1.0},
#             "density": 2.70,
#             "thickness": 1.0e-4,  # 1 micron
#         },
#     ],
#     "output_dir": "./sandwich_example_output",
#     # "num_alpha_groups": 15000,
#     # "min_alpha_energy": 1e-11,
#     # "max_alpha_energy": 15,
# }
# sandwich_results = Transport.calculate(sandwich_config)
# print(f"Sandwich total yield: {sandwich_results['an_yield']:.3e} n/s/cm^2")
# print(f"Target yield: {sandwich_results['yield_target']:.3e} n/s/cm^2")
# print(f"Per-layer yields: {[f'{y:.3e}' for y in sandwich_results['yield_layers']]}")
