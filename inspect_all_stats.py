#!/usr/bin/env python3
"""
Inspect the contents of all_stats.mat
"""

import scipy.io as sio
import numpy as np

# Load the mat file
data = sio.loadmat('all_stats.mat')

print("=" * 60)
print("Contents of all_stats.mat")
print("=" * 60)

# List all variables
print("\nVariables in the file:")
for key in data.keys():
    if not key.startswith('__'):
        var = data[key]
        print(f"\n{key}:")
        print(f"  Type: {type(var)}")
        if isinstance(var, np.ndarray):
            print(f"  Shape: {var.shape}")
            print(f"  Dtype: {var.dtype}")
            print(f"  Min: {np.min(var):.6f}, Max: {np.max(var):.6f}")
            if var.size < 20:
                print(f"  Values: {var}")
            else:
                print(f"  First few values: {var.flatten()[:10]}")
        else:
            print(f"  Value: {var}")

print("\n" + "=" * 60)
