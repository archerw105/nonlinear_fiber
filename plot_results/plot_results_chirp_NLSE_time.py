#!/usr/bin/env python3
"""
Plot higher-order soliton (NLSE) temporal evolution
Python equivalent of the MATLAB script
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import os

# Clear any existing plots
plt.close('all')

# Load data
data_path = 'results/full_chirped_NLSE_time_256_80e.mat'
if not os.path.exists(data_path):
    print(f"Error: Data file not found at {data_path}")
    exit(1)

data = loadmat(data_path)
Y_submit = data['Y_submit']
Y_test = data['Y_test']
steps = data['steps'][0, 0]

s = Y_submit.shape[1]
isteps = steps - 1

zvec = np.arange(1, isteps + 2)
ml_targets = Y_test.T
ml_pred = Y_submit.T

# Labels
yl = 'intensity (lin)'
el = 'error (lin)'
xl = 'time (a.u.)'

ylimit = [0, 0.2]  # ylim for single-shot
elimit = [-0.02, 0.02]  # ylim for single-shot error
cylimit = ylimit  # colorbar limits
celimit = elimit  # colorbar limits

# Select one realization
num_vec = np.arange(1, 101)

eAve = np.zeros(len(num_vec))
eAveSq = np.zeros(len(num_vec))
eRMS = np.zeros(len(num_vec))

for ii, num in enumerate(num_vec):
    # Extract evolution data for this realization
    start_idx = (num - 1) * isteps
    end_idx = num * isteps
    correct_evo = ml_targets[:, start_idx:end_idx]
    predicted_evo = ml_pred[:, start_idx:end_idx]
    
    # Pad arrays for visualization
    correct_evo_p = np.zeros((correct_evo.shape[0] + 1, correct_evo.shape[1] + 1))
    predicted_evo_p = np.zeros((predicted_evo.shape[0] + 1, predicted_evo.shape[1] + 1))
    correct_evo_p[:correct_evo.shape[0], :correct_evo.shape[1]] = correct_evo
    predicted_evo_p[:predicted_evo.shape[0], :predicted_evo.shape[1]] = predicted_evo
    
    # Calculate errors
    eAve[ii] = np.sum(np.abs(predicted_evo - correct_evo))
    eAveSq[ii] = eAve[ii]**2
    eRMS[ii] = np.sqrt(np.sum(np.abs(predicted_evo - correct_evo)**2) / 
                       np.sum(np.abs(correct_evo)**2))
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    
    # Plot 1: Correct evolution final state
    plt.subplot(3, 3, 1)
    plt.plot(correct_evo[:, -1])
    plt.xlabel(xl)
    plt.ylabel(yl)
    plt.xlim([0, s-1])
    plt.ylim(ylimit)
    plt.title(f'correct evo: {ii+1}')
    
    # Plot 2: Predicted evolution final state
    plt.subplot(3, 3, 2)
    plt.plot(predicted_evo[:, -1])
    plt.xlabel(xl)
    plt.ylabel(yl)
    plt.xlim([0, s-1])
    plt.ylim(ylimit)
    plt.title('predicted')
    
    # Plot 3: Error in final state
    plt.subplot(3, 3, 3)
    plt.plot(correct_evo[:, -1] - predicted_evo[:, -1])
    plt.xlabel(xl)
    plt.ylabel(el)
    plt.xlim([0, s-1])
    plt.ylim(elimit)
    plt.title('error')
    
    # Plot 4-5: Correct evolution heatmap
    # MATLAB pcolor uses vectors as grid coordinates directly
    # pcolor(X, Y, C) where X is 1:s+1, Y is zvec, C is (isteps+1, s+1)
    plt.subplot(3, 3, (4, 7))
    X_coords = np.arange(1, s+2)  # 1:s+1 in MATLAB
    Y_coords = zvec
    im1 = plt.pcolormesh(X_coords, Y_coords, correct_evo_p.T, shading='auto', cmap='jet')
    plt.clim(cylimit)
    cbar1 = plt.colorbar(im1, location='top')
    plt.xlabel(xl)
    plt.ylabel('distance (a.u.)')
    plt.xlim([1, s])
    
    # Plot 5-6: Predicted evolution heatmap
    plt.subplot(3, 3, (5, 8))
    im2 = plt.pcolormesh(X_coords, Y_coords, predicted_evo_p.T, shading='auto', cmap='jet')
    plt.clim(cylimit)
    cbar2 = plt.colorbar(im2, location='top')
    plt.xlabel(xl)
    plt.ylabel('distance (a.u.)')
    plt.xlim([1, s])
    
    # Plot 6-7: Error heatmap
    plt.subplot(3, 3, (6, 9))
    error_m = correct_evo_p.T - predicted_evo_p.T
    im3 = plt.pcolormesh(X_coords, Y_coords, error_m, shading='auto', cmap='jet')
    plt.clim(celimit)
    cbar3 = plt.colorbar(im3, location='top')
    plt.xlabel(xl)
    plt.ylabel('distance (a.u.)')
    plt.xlim([1, s])
    
    # Maximize figure and pause
    plt.tight_layout()
    mng = plt.get_current_fig_manager()
    try:
        mng.window.wm_state('zoomed')  # Windows
    except:
        try:
            mng.frame.Maximize(True)  # wxPython
        except:
            pass  # Other backends
    
    plt.show(block=False)
    input("Press Enter to continue to next realization...")
    plt.close()

# Print statistics
print(f'Mean absolute error: {np.mean(eAve)}')
print(f'Mean squared error: {np.mean(eAveSq)}')
print(f'Averaged root mean squared error: {np.mean(eRMS)}, std: {np.std(eRMS)}, '
      f'min: {np.min(eRMS)}, max: {np.max(eRMS)}')
