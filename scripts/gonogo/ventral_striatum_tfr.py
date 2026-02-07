#%%
"""
Generate TFRs for ventral striatum responses during the Go/NoGo task
"""

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import mne

from scipy.stats import zscore
from pymer4.models import Lmer

striatum_metadata = pd.read_csv('/d/gmi/1/karimmithani/seeg/metadata/seeg_striatum_electrodes.csv')
subject_specific_processed_dir = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/gonogo/subject_specific'
outdir = '/d/gmi/1/karimmithani/repos_for_publication/thalamostriatal_gating/test/striatum_only'
epochs_outdir = os.path.join(outdir, 'subject_specific_epochs')
tfr_outdir = os.path.join(outdir, 'subject_specific_tfr')
interested_events = ['Nogo Incorrect', 'Nogo Correct', 'Go Correct']

if not os.path.exists(tfr_outdir):
    os.makedirs(tfr_outdir)

def compute_psd(signal, fs=256, nperseg=64):  # fs = sampling frequency
    psds, freqs = mne.time_frequency.psd_array_multitaper(signal, sfreq=fs, fmin=1, fmax=40, adaptive=True, normalization='full', verbose=False)
    return freqs, psds

#%%    

subjects = striatum_metadata['seeg_id'].unique()

for subj in subjects:
    subj_processed_dir = os.path.join(subject_specific_processed_dir, subj)
    if not os.path.exists(subj_processed_dir):
        print(f'Skipping {subj} as no processed directory found..')
        continue
    
    if os.path.exists(os.path.join(tfr_outdir, f'{subj}_Nogo_Correct_tfr.h5')):
        print(f'Skipping {subj} as TFR files already exist..')
        continue
    
    print(f'Processing subject {subj}...')
    
    subj_striatum_contact = striatum_metadata[striatum_metadata['seeg_id'] == subj]['vs_contact'].values[0]
    
    sessions = [x for x in os.listdir(subj_processed_dir) if 'day' in x]
    
    subj_epochs = []
    subj_epochs_raw = []
    for sess in sessions:
        sess_processed_dir = os.path.join(subj_processed_dir, sess)
        
        sess_raw_fname = os.path.join(sess_processed_dir, f'{subj}_{sess}_downsampled_raw.fif')
        if not os.path.exists(sess_raw_fname):
            print(f'Skipping {subj} {sess} as no raw file found..')
            continue
        
        sess_raw = mne.io.read_raw_fif(sess_raw_fname, preload=True)
        
        # Every so often the striatum contact is not present by default, in which case we need to add it manually
        if subj == 'SEEG-SK-78':
            data_ch1 = sess_raw.copy().pick_channels(['LVS1-LVS2']).get_data()
            data_ch2 = sess_raw.copy().pick_channels(['LVS2-LVS3']).get_data()
            # New channel is LVS1-LVS3, therefore we have to add it manually
            new_data = data_ch1 + data_ch2
            new_ch_name = 'LVS1-LVS3'
            sess_raw.add_channels([mne.io.RawArray(new_data, mne.create_info([new_ch_name], sess_raw.info['sfreq'], ['eeg']))], force_update_info=True)
            
        # Extract striatum contact
        sess_raw = sess_raw.pick_channels([subj_striatum_contact])
        
        sess_raw_orig = sess_raw.copy()  # Keep original raw for later use
        sess_raw_orig._data = zscore(sess_raw_orig._data, axis=1, ddof=1)
        
        # Epoch
        events, event_id = mne.events_from_annotations(sess_raw)
        epochs_raw = mne.Epochs(sess_raw_orig, events, event_id, tmin=-1, tmax=2, baseline=None, preload=True)
        
        # Generate TFR
        freqs = np.arange(1, 41, 1)  # Frequencies from 1 to 40 Hz
        n_cycles = freqs / 2.0  # Different number of cycles per frequency
        for event in interested_events:
            if event not in epochs_raw.event_id:
                print(f'Event {event} not found in {subj} {sess}. Skipping...')
                continue
            power = mne.time_frequency.tfr_multitaper(epochs_raw[event], freqs=freqs, n_cycles=n_cycles, return_itc=False, average=True, n_jobs=1, verbose=False)
            # Save TFR
            power.save(os.path.join(tfr_outdir, f'{subj}_{sess}_{event}_tfr.h5'), overwrite=True)

#%% Aggregate TFR data across subjects, baselining if requested

# Miscellaneous plotting parameters
plt.rcParams['font.family'] = 'FreeSans'
plt.rcParams.update({'font.size': 25})
# Set the font color and axis color
custom_colour = '#3c3c3c'  # Define the dark grey color
plt.rcParams['text.color'] = custom_colour
plt.rcParams['axes.labelcolor'] = custom_colour
plt.rcParams['xtick.color'] = custom_colour
plt.rcParams['ytick.color'] = custom_colour
plt.rcParams['axes.linewidth'] = 2

baseline_period = (-0.5, 0)  # Set to None if no baseline is needed
aggregated_tfr_data = {}
for event in interested_events:
    # if event != 'Nogo Incorrect': continue
    aggregated_tfr_data[event] = []
    for subj in subjects:
        subj_tfr_files = [f for f in os.listdir(tfr_outdir) if f.startswith(f'{subj}_') and f.endswith(f'{event}_tfr.h5')]
        if not subj_tfr_files:
            print(f'No TFR files found for {subj} {event}. Skipping...')
            continue
        
        for tfr_file in subj_tfr_files:
            tfr_path = os.path.join(tfr_outdir, tfr_file)
            tfr_data = mne.time_frequency.read_tfrs(tfr_path)[0]
            
            if baseline_period is not None:
                tfr_data.apply_baseline(baseline=baseline_period, mode='percent', verbose=False)
            
            # Crop
            tfr_data.crop(tmin=-0.5, tmax=1)
            
            aggregated_tfr_data[event].append(tfr_data.data)
    
    # Concatenate across subjects
    if aggregated_tfr_data[event]:
        aggregated_tfr_data[event] = np.concatenate(aggregated_tfr_data[event], axis=0)
    else:
        print(f'No data to aggregate for {event}.')
    
    mean_tfr = np.mean(aggregated_tfr_data[event], axis=0)
    
    times = tfr_data.times
    freqs = tfr_data.freqs

    # plt.figure(figsize=(16, 6), dpi=300)
    plt.figure(figsize=(16, 14), dpi=300)
    extent = [times[0], times[-1], freqs[0], freqs[-1]]  # x: time, y: frequency
    aspect = 'auto'  # Prevent distortion
    plt.imshow(mean_tfr, cmap='RdBu_r', vmin=-1, vmax=1,
           origin='lower', extent=extent, aspect=aspect)

    plt.colorbar(label='Power (% change from baseline)')
    plt.title(f'Mean TFR for {event}')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    # plt.ylim(0, 20)
    plt.tight_layout()
    sns.despine()
    # Remove X and Y lines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_visible(False)
    plt.gca().spines['bottom'].set_visible(False)
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
    plt.show()
    
plt.rcdefaults()  # Reset to default settings
