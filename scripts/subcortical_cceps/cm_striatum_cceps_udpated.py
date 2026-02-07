#%%
"""
Analysis pipeline for bidirectional cortico–subcortical CCEPs between
ventral striatum and centromedian thalamus.

This script:
1. Parses stimulation artifacts from SEEG recordings
2. Constructs stimulus-locked epochs
3. Computes evoked responses, ITPC, and time–frequency power
4. Performs cluster-based permutation testing
5. Aggregates subject-level metrics for group analysis

Dependencies: MNE-Python, NumPy, SciPy, Pandas
"""

# Standard library
import os
import pickle
from math import floor, ceil

# Scientific Python stack
import numpy as np
import pandas as pd
from scipy import stats
import scipy.signal
from scipy.ndimage import label

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Neurophysiology
import mne

# Utilities
from tqdm import tqdm

# User-defined variables
outdir = '/d/gmi/1/karimmithani/repos_for_publication/thalamostriatal_gating/test' # Output directory
cceps_processed_dir = '/d/gmi/1/karimmithani/seeg/ccep/processed_revised' # Path to minimally preprocessed CCEP data
stimulated_regions = ['ventral_striatum', 'centromedian_thalamus'] # Regions that were stimulated in the dataset, used for parsing annotations and identifying events
apply_baseline = True # Whether to apply baseline correction to the epochs
overwrite_epochs = False # Whether to overwrite existing epochs
baseline_min = -0.200 # Minimum time for baseline correction, if desired (lowest = -0.200 seconds)
n_permutations = 1000 # Number of permutations for the circular shift permutation test of evoked responses
one_samp_threshold = 2 # Cluster-forming threshold for one-sample t-test of evoked responses
vs_metadata_fname = '/d/gmi/1/karimmithani/seeg/metadata/seeg_striatum_electrodes.csv' # Path to metadata for ventral striatum electrodes
vs_ccep_datalist_fname = '/d/gmi/1/karimmithani/seeg/ccep/metadata/vs_ccep_datalist.csv' # Data list for ventral striatum CCEPs, containing subject IDs and file paths
cm_metadata_fname = '/d/gmi/1/karimmithani/seeg/metadata/seeg_thalamic_electrodes.csv' # Path to metadata for thalamic electrodes
cm_ccep_datalist_fname = '/d/gmi/1/karimmithani/seeg/ccep/metadata/cm_ccep_datalist.csv' # Data list for thalamic CCEPs, containing subject IDs and file paths
subjects_to_include = ['SEEG-SK-67', 'SEEG-SK-68', 'SEEG-SK-69', 'SEEG-SK-71',
       'SEEG-SK-72', 'SEEG-SK-73', 'SEEG-SK-74', 'SEEG-SK-75',
       'SEEG-SK-76', 'SEEG-SK-77', 'SEEG-SK-80', 'SEEG-SK-82'] # Subjects who have SPES data in both regions

# Miscellaneous variables
STIM_ZSCORE_THRESHOLD_PRIMARY = 5
STIM_ZSCORE_THRESHOLD_FALLBACK = 3
MIN_INTERSTIM_INTERVAL_SEC = 0.75
VARIANCE_ZSCORE_THRESHOLD = 2

if not os.path.exists(outdir):
    os.makedirs(outdir)

# =============================================================================
# Functions
# =============================================================================
def parse_stimulations(raw, subj_stim_channel, figs_path):
    """
    Detects electrical stimulation artifacts and annotates individual stimulation
    pulses within each stimulation block.

    Parameters
    ----------
    raw : mne.io.Raw
        Continuous SEEG recording.
    subj_stim_channel : str
        Bipolar stimulation channel (e.g., 'A1-A2').
    figs_path : str
        Directory for diagnostic plots of detected stimulations.

    Returns
    -------
    raw : mne.io.Raw
        Raw object with stimulation annotations added.
        
    """
    
    fs = raw.info['sfreq']
    evs, event_id = mne.events_from_annotations(raw)
    
    # We will only keep the events that are relevant to the pre-specified stimulation channels
    events_to_keep = []
    events_to_keep.extend([x for x in event_id.keys() if subj_stim_channel in x and 'hfs' not in x]) # 'hfs' = high-frequency stimulation, excluded in this analysis
    # If events_to_keep is empty, it may be because channel names need to be capitalized
    if len(events_to_keep) == 0:
        events_to_keep.extend([x for x in event_id.keys() if subj_stim_channel.upper() in x and 'hfs' not in x])
    event_id = {k: v for k, v in event_id.items() if k in events_to_keep}
    
    # Detect stimulations based on stim artifacts, using unfiltered data
    ## These artifacts are easier to detect on bipolar montage, so we identify them before re-referencing
    stim_data = raw.copy()
    stim_data = stim_data.pick([x.upper() for x in subj_stim_channel.split('-')])
    stim_data = mne.set_bipolar_reference(stim_data, anode=subj_stim_channel.split('-')[0].upper(), cathode=subj_stim_channel.split('-')[1].upper())
    stim_timeseries = stim_data.get_data().flatten()
    
    events_to_drop = []
    onsets = []
    durations = []
    descriptions = []
    orig_time = raw.annotations.orig_time
    for idx, (ev, eidx) in enumerate(event_id.items()):
        
        print(f'Processing Event: {ev}')
        
        stim_pair = ev.split(' ')[0].upper()
        stim_freq = ev.split(' ')[1]
        stim_width = ev.split(' ')[2]
        stim_amp = ev.split(' ')[4]
        
        event = [x for x in evs if x[2] == eidx]
        event = event[0].reshape(1,3)
        # If there are multiple events corresponding to a single event id (suggesting accidental multiple annotations), retain only the last one and print a message
        if len(event) > 1:
            print(f'Multiple events found for {ev}, retaining the last one')
            event = event[0][-1]
        
        # If the event is the last one, we will set the endtime to 30s or the end of the recording
        if (idx + 1 < len(event_id)) and ((event[0][0] / fs) + 15 < (raw.n_times - 1) / fs):
            event_endtime = [(x[0] / fs) for x in evs if x[2] == eidx + 1][0]
        else:
            print('Last event, setting endtime to 30s')
            if (event[0][0] / fs) + 20 < (raw.n_times - 1) / fs:
                event_endtime = (event[0][0] / fs) + 30
            else:
                event_endtime = (raw.n_times - 1) / fs
        
        # Quick checkpoints to make sure the timing is correct
        if event_endtime < (event[0][0] / fs):
            event_endtime = (event[0][0] / fs) + 30
        
        if event_endtime - (event[0][0] / fs) < 1: # This means that the script picked up the wrong next event
            event_endtime = (event[0][0] / fs) + 10 # We never start the next CCEP within 10s seconds of the last one        
    
        ev_start = event[0][0] / fs
        
        # Starting at the annotation, we will detect every stimulation that occurs up until the next annotation
        event_stim_timeseries = stim_timeseries[floor(ev_start * fs): ceil(event_endtime * fs)]
        event_zscore = np.abs(stats.zscore(event_stim_timeseries))
        
        peaks = scipy.signal.find_peaks(event_zscore, height=STIM_ZSCORE_THRESHOLD_PRIMARY, distance=int(MIN_INTERSTIM_INTERVAL_SEC*fs))[0]
        if len(peaks) == 0:
            peaks = scipy.signal.find_peaks(event_zscore, height=STIM_ZSCORE_THRESHOLD_FALLBACK, distance=int(MIN_INTERSTIM_INTERVAL_SEC*fs))[0]
        # If there is a trough in the signal, reset the index to this
        for ii in range(len(peaks)):
            signal = np.abs(np.diff(event_zscore[peaks[ii]:int(peaks[ii]+(MIN_INTERSTIM_INTERVAL_SEC*fs))]))
            subsequent_peaks = scipy.signal.find_peaks(signal, height=1, distance=int(MIN_INTERSTIM_INTERVAL_SEC*fs))[0]
            if len(subsequent_peaks) > 0:
                peaks[ii] = peaks[ii] + subsequent_peaks[0]
        
        peaks_final = []
        # Identify and remove erroneous repeat stimulations (i.e. not enough time between stimulations)
        for ii in range(len(peaks)):
            signal_poststim = np.abs(np.diff(event_zscore[peaks[ii]:int(peaks[ii]+(MIN_INTERSTIM_INTERVAL_SEC*fs))]))[int(0.1*fs):int(0.7*fs)]
            artifactual_peaks_poststim = scipy.signal.find_peaks(signal_poststim, height=1, distance=int(0.4*fs))[0]
            signal_prestim = np.abs(np.diff(event_zscore[int(peaks[ii]-(0.3*fs)):int(peaks[ii]-(0.025*fs))]))
            artifactual_peaks_prestim = scipy.signal.find_peaks(signal_prestim, height=1, distance=int(0.4*fs))[0]
            if (len(artifactual_peaks_poststim) > 0) or (len(artifactual_peaks_prestim) > 0):
                plt.plot(event_zscore[int(peaks[ii]-(0.2*fs)):int(peaks[ii]+(MIN_INTERSTIM_INTERVAL_SEC*fs))], color='darkred', alpha=0.5)
            else:
                peaks_final.append(peaks[ii])
        if len(peaks_final) != len(peaks):
            print('@'*50)
            print(f'Dropped {len(peaks) - len(peaks_final)} stimulations due to artifacts')
            print('@'*50)
            plt.title(f'Artifactual Peaks for {ev}')
            # plt.show()
            plt.savefig(os.path.join(figs_path, f'{ev}_artifactual_peaks.png'))
            plt.close()
        
        if len(peaks_final) == 0:
            print()
            print('@'*50)
            print(f'No useable stimulations detected for {ev}')
            print('@'*50)
            plt.close()
            events_to_drop.append(ev)
            continue
        for iiidx, ii in enumerate(peaks_final):
            plt.plot(event_zscore[int(ii-(0.2*fs)):int(ii+(0.75*fs))], color='black', alpha=0.05)
        plt.title(f'Final Peaks for {ev}')
        # plt.show()
        plt.savefig(os.path.join(figs_path, f'{ev}_final_peaks.png'))
        plt.close()
        
        # Create annotations for the stimulations
        for peak in peaks_final:
            onsets.append((peak + event[0][0]) / fs)
            durations.append(0)
            descriptions.append(f'{stim_pair} {stim_freq} {stim_width} {stim_amp}')
    
    if len(onsets) == 0:
        print('No stimulations detected')
        return

    # Create annotations for the stimulations
    stim_annotations = mne.Annotations(onset=onsets, duration=durations, description=descriptions, orig_time=orig_time)
    raw.set_annotations(stim_annotations)
    
    return raw

#%%
# =============================================================================
# Main
# =============================================================================

vs_metadata = pd.read_csv(vs_metadata_fname)
vs_ccep_datalist = pd.read_csv(vs_ccep_datalist_fname)
vs_metadata = pd.merge(vs_metadata, vs_ccep_datalist, left_on='seeg_id', right_on='subject', how='left')
vs_metadata = vs_metadata.dropna(subset=['file_path'])

cm_metadata = pd.read_csv(cm_metadata_fname)
cm_ccep_datalist = pd.read_csv(cm_ccep_datalist_fname)
cm_metadata = pd.merge(cm_metadata, cm_ccep_datalist, left_on='seeg_id', right_on='subject', how='left')
cm_metadata = cm_metadata.dropna(subset=['file_path'])

merged_metadata = pd.merge(vs_metadata, cm_metadata, on='seeg_id', how='inner', suffixes=('_vs', '_cm'))

#%% Load data and parse stimulations

subject_specific_outdir = os.path.join(outdir, 'subject_specific')
if not os.path.exists(subject_specific_outdir):
    os.makedirs(subject_specific_outdir)

aggregated_ccep_df = []
ccep_metrics_df = []
aggregated_tfrs_from_cm = {}
aggregated_itpcs_from_cm = {}
aggregated_tfrs_from_vs = {}
aggregated_itpcs_from_vs = {}
aggregated_tstats_from_cm = {}
aggregated_tstats_from_vs = {}
for subj in tqdm(subjects_to_include):
    
    print(f'Processing subject {subj}')
    subj_outdir = os.path.join(subject_specific_outdir, subj)
    if not os.path.exists(subj_outdir):
        os.makedirs(subj_outdir)
    figs_path = os.path.join(subj_outdir, 'figs')
    if not os.path.exists(figs_path):
        os.makedirs(figs_path)
    
    # Identify contacts to keep for this analysis
    subj_vs_channel = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'vs_contact'].values[0].split('-')
    subj_vs_channel_stim = [x.upper() for x in merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'stim_channel_vs'].values[0].split('-')]
    subj_cm_channel = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'thalamic_contact'].values[0].split('-')
    subj_cm_channel_stim = [x.upper() for x in merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'stim_channel_cm'].values[0].split('-')]
    contacts_to_keep = subj_vs_channel + subj_cm_channel + subj_vs_channel_stim + subj_cm_channel_stim
    contacts_to_keep = list(set(contacts_to_keep))  # Remove duplicates
    
    if not os.path.exists(os.path.join(subj_outdir, f'{subj}_vs-epo.fif')) or overwrite_epochs:
        # Get the file paths for the subject
        vs_file_path = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'file_path_vs'].values[0]
        vs_raw = mne.io.read_raw_edf(vs_file_path, preload=True)
        vs_raw = vs_raw.pick(contacts_to_keep)
        # High-pass filter the data to remove slow drifts
        vs_raw.filter(l_freq=0.5, h_freq=None, fir_design='firwin')
        # Notch filter to remove 60 Hz line noise
        vs_raw.notch_filter(freqs=np.arange(60, 241, 60), fir_design='firwin')
        vs_stim_channel = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'stim_channel_vs'].values[0]
        vs_raw_annotated = parse_stimulations(vs_raw, vs_stim_channel, figs_path)
        vs_raw_annotated.save(os.path.join(subj_outdir, f'{subj}_vs-annotated_raw.fif'), overwrite=True)
        
        # Generate epochs from annotations
        events, event_id = mne.events_from_annotations(vs_raw_annotated)
        # Keep only 1hz events in the event_id
        event_id = {k: v for k, v in event_id.items() if '1hz' in k} # Follows convention used when acquiring SPES data
        vs_epochs = mne.Epochs(vs_raw_annotated, events, event_id, tmin=-0.200, tmax=0.750, baseline=None, preload=True)
        vs_epochs.save(os.path.join(subj_outdir, f'{subj}_vs-epo.fif'), overwrite=True)
    
    # Repeat for the thalamic data
    if not os.path.exists(os.path.join(subj_outdir, f'{subj}_cm-epo.fif')) or overwrite_epochs:
        # Get the file paths for the subject
        cm_file_path = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'file_path_cm'].values[0]
        cm_raw = mne.io.read_raw_edf(cm_file_path, preload=True)
        cm_raw = cm_raw.pick(contacts_to_keep)
        # High-pass filter the data to remove slow drifts
        cm_raw.filter(l_freq=0.5, h_freq=None, fir_design='firwin')
        cm_stim_channel = merged_metadata.loc[merged_metadata['seeg_id'] == subj, 'stim_channel_cm'].values[0]
        cm_raw_annotated = parse_stimulations(cm_raw, cm_stim_channel, figs_path)
        cm_raw_annotated.save(os.path.join(subj_outdir, f'{subj}_cm-annotated_raw.fif'), overwrite=True)
        
        # Generate epochs from annotations
        events, event_id = mne.events_from_annotations(cm_raw_annotated)
        # Keep only 1hz events in the event_id
        event_id = {k: v for k, v in event_id.items() if '1hz' in k or '1Hz' in k} # Follows convention used when acquiring SPES data
        cm_epochs = mne.Epochs(cm_raw_annotated, events, event_id, tmin=-0.200, tmax=0.750, baseline=None, preload=True)
        cm_epochs.save(os.path.join(subj_outdir, f'{subj}_cm-epo.fif'), overwrite=True)
    
    # Load the epochs and extract responses from the deepest contacts
    vs_epochs = mne.read_epochs(os.path.join(subj_outdir, f'{subj}_vs-epo.fif'))
    cm_epochs = mne.read_epochs(os.path.join(subj_outdir, f'{subj}_cm-epo.fif'))
    
    # Exclude trials with high variance
    # NOTE: The naming convention switches here; we are examining responses in the vs_epochs that were recorded from the cm_channel, and vice versa
    vs_epochs_data = vs_epochs.get_data(picks=[subj_cm_channel[0]]).squeeze()
    vs_variance = stats.zscore(np.var(vs_epochs_data, axis=1))
    vs_bad_trials = np.where(vs_variance > VARIANCE_ZSCORE_THRESHOLD)[0]
    cm_epochs_data = cm_epochs.get_data(picks=[subj_vs_channel[0]]).squeeze()
    cm_variance = stats.zscore(np.var(cm_epochs_data, axis=1))
    cm_bad_trials = np.where(cm_variance > VARIANCE_ZSCORE_THRESHOLD)[0]
    # Drop bad trials from the epochs
    vs_epochs.drop(vs_bad_trials, reason='High variance')
    cm_epochs.drop(cm_bad_trials, reason='High variance')
    
    # Apply baseline
    if apply_baseline:
        vs_epochs.apply_baseline(baseline=(baseline_min, -0.1))
        cm_epochs.apply_baseline(baseline=(baseline_min, -0.1))

    # Trim off baseline period
    vs_epochs.crop(tmin=0.0, tmax=0.75)
    cm_epochs.crop(tmin=0.0, tmax=0.75)
    
    # Zero out the first 5 ms to account for stimulation artifact
    # NOTE: Direct access to _data is used here to zero out stimulation artifact samples after epoching; this is safe because epochs are already loaded
    vs_epochs._data[:, vs_epochs.ch_names.index(subj_cm_channel[0]), :int(0.01 * vs_epochs.info['sfreq'])] = 0
    cm_epochs._data[:, cm_epochs.ch_names.index(subj_vs_channel[0]), :int(0.01 * cm_epochs.info['sfreq'])] = 0
    
    vs_evoked_df = cm_epochs.pick([subj_vs_channel[0]]).to_data_frame()
    vs_evoked_df = vs_evoked_df.rename(columns={subj_vs_channel[0]: 'evoked'})
    vs_evoked_df['stim_amp'] = vs_evoked_df['condition'].apply(lambda x: int(x.split(' ')[-1].strip('ma')))
    vs_evoked_df['stim_freq'] = vs_evoked_df['condition'].apply(lambda x: x.split(' ')[1])
    vs_evoked_df['recorded_contact'] = subj_vs_channel[0]
    vs_evoked_df['recorded_region'] = 'VS'
    
    cm_evoked_df = vs_epochs.pick([subj_cm_channel[0]]).to_data_frame()
    cm_evoked_df = cm_evoked_df.rename(columns={subj_cm_channel[0]: 'evoked'})
    cm_evoked_df['stim_amp'] = cm_evoked_df['condition'].apply(lambda x: int(x.split(' ')[-1].strip('ma')))
    cm_evoked_df['stim_freq'] = cm_evoked_df['condition'].apply(lambda x: x.split(' ')[1])
    cm_evoked_df['recorded_contact'] = subj_cm_channel[0]
    cm_evoked_df['recorded_region'] = 'CM'
    
    # Concatenate the dataframes
    print(f'Creating combined CCEPs dataframe for {subj}')
    combined_df = pd.concat([vs_evoked_df, cm_evoked_df], axis=0).reset_index(drop=True)
    # Retain only events with the highest two stimulation amplitudes
    max_stim_amp = np.min([vs_evoked_df['stim_amp'].max(), cm_evoked_df['stim_amp'].max()]) # We want to ensure matched stimulation amplitudes across both regions
    combined_df = combined_df[combined_df['stim_amp'] >= (max_stim_amp - 1)]
    combined_df['subject'] = subj
    combined_df = combined_df.reset_index(drop=True)
    
    # Calculate ITPC for epochs in the highest two stimulation amplitudes
    freqs = np.arange(1, 40, 1)  # Frequency range for ITPC calculation
    n_cycles = freqs / 2.  # Number of cycles for each frequency
    highest_stim_amp_events_cm = list(combined_df[(combined_df['stim_amp'] >= (max_stim_amp - 1)) & (combined_df['recorded_region']=='CM')]['condition'].unique())
    epochs_recorded_from_cm = vs_epochs[highest_stim_amp_events_cm]
    itpc_from_cm = mne.time_frequency.tfr_multitaper(epochs_recorded_from_cm, freqs=freqs, return_itc=True, n_cycles=n_cycles, average=True)
    itpc_from_cm = itpc_from_cm[1].data.squeeze()
    tfr_from_cm = mne.time_frequency.tfr_multitaper(epochs_recorded_from_cm, freqs=freqs, return_itc=False, n_cycles=n_cycles, average=True)
    tfr_from_cm = tfr_from_cm.data.squeeze()
    highest_stim_amp_events_vs = list(combined_df[(combined_df['stim_amp'] >= (max_stim_amp - 1)) & (combined_df['recorded_region']=='VS')]['condition'].unique())
    epochs_recorded_from_vs = cm_epochs[highest_stim_amp_events_vs]
    itpc_from_vs = mne.time_frequency.tfr_multitaper(epochs_recorded_from_vs, freqs=freqs, return_itc=True, n_cycles=n_cycles, average=True)
    itpc_from_vs = itpc_from_vs[1].data.squeeze()
    tfr_from_vs = mne.time_frequency.tfr_multitaper(epochs_recorded_from_vs, freqs=freqs, return_itc=False, n_cycles=n_cycles, average=True)
    tfr_from_vs = tfr_from_vs.data.squeeze()
    
    # Collect the ITPC and TFR results for group-level analysis and plotting
    aggregated_tfrs_from_cm[subj] = tfr_from_cm
    aggregated_itpcs_from_cm[subj] = itpc_from_cm
    aggregated_tfrs_from_vs[subj] = tfr_from_vs
    aggregated_itpcs_from_vs[subj] = itpc_from_vs
    
    # Extract evoked responses for each region
    vs_evoked = combined_df[combined_df['recorded_region'] == 'VS']
    cm_evoked = combined_df[combined_df['recorded_region'] == 'CM']
    
    # Average evoked responses across each region
    combined_df = combined_df[['time', 'evoked', 'recorded_region']].groupby(['recorded_region', 'time']).mean().reset_index()
    combined_df['subject'] = subj
    
    # Calculate the coefficient of determination (R^2) for each region    
    if not vs_evoked.empty:
        vs_grand_mean = combined_df[combined_df['recorded_region'] == 'VS']['evoked'].values.mean()
        vs_mean_response = combined_df[combined_df['recorded_region'] == 'VS']['evoked'].values
        vs_trials = np.stack(vs_evoked.groupby('epoch')['evoked'].apply(list).reset_index()['evoked'].values)
        vs_sst = np.sum((vs_trials - vs_grand_mean) ** 2)
        vs_ssr = np.sum((vs_trials - vs_mean_response) ** 2)
        vs_cod = 1 - (vs_ssr / vs_sst)
        vs_evoked.to_csv(os.path.join(subj_outdir, f'{subj}_vs_evoked.csv'), index=False)
    else:
        vs_cod = np.nan
    
    if not cm_evoked.empty:
        cm_grand_mean = combined_df[combined_df['recorded_region'] == 'CM']['evoked'].values.mean()
        cm_mean_response = combined_df[combined_df['recorded_region'] == 'CM']['evoked'].values
        cm_trials = np.stack(cm_evoked.groupby('epoch')['evoked'].apply(list).reset_index()['evoked'].values)
        cm_sst = np.sum((cm_trials - cm_grand_mean) ** 2)
        cm_ssr = np.sum((cm_trials - cm_mean_response) ** 2)
        cm_cod = 1 - (cm_ssr / cm_sst)
        cm_evoked.to_csv(os.path.join(subj_outdir, f'{subj}_cm_evoked.csv'), index=False)
    else:
        cm_cod = np.nan
    
    # Calculate the number of trials that exceed a threshold for each region
    # Epochs are reloaded here to ensure artifact rejection and smoothing do not propagate to earlier analyses
    vs_epochs = mne.read_epochs(os.path.join(subj_outdir, f'{subj}_vs-epo.fif'))
    cm_epochs = mne.read_epochs(os.path.join(subj_outdir, f'{subj}_cm-epo.fif'))
    
    # Drop trials with high variance
    vs_epochs.drop(vs_bad_trials, reason='High variance')
    cm_epochs.drop(cm_bad_trials, reason='High variance')
    
    # Smooth the epochs with a moving average filter
    vs_epochs._data[:, vs_epochs.ch_names.index(subj_cm_channel[0]), :] = scipy.ndimage.uniform_filter1d(vs_epochs._data[:, vs_epochs.ch_names.index(subj_cm_channel[0]), :], size=50, axis=1)
    cm_epochs._data[:, cm_epochs.ch_names.index(subj_vs_channel[0]), :] = scipy.ndimage.uniform_filter1d(cm_epochs._data[:, cm_epochs.ch_names.index(subj_vs_channel[0]), :], size=50, axis=1)
    
    # Zero out some samples to account for stimulation artifact
    baseline_samples = int(np.abs(baseline_min) * vs_epochs.info['sfreq'])-int(0.01 * vs_epochs.info['sfreq'])
    vs_epochs._data[:, vs_epochs.ch_names.index(subj_cm_channel[0]), baseline_samples:int(baseline_samples + (0.02 * vs_epochs.info['sfreq']))] = 0
    cm_epochs._data[:, cm_epochs.ch_names.index(subj_vs_channel[0]), baseline_samples:int(baseline_samples + (0.02 * cm_epochs.info['sfreq']))] = 0

    vs_trials = cm_epochs.get_data(picks=[subj_vs_channel[0]]).squeeze()
    cm_trials = vs_epochs.get_data(picks=[subj_cm_channel[0]]).squeeze()
    
    vs_trials_normalized = stats.zscore(vs_trials, axis=1)
    cm_trials_normalized = stats.zscore(cm_trials, axis=1)
    
    # One-sample t-test
    vs_trials_tstat, vs_trials_pval = stats.ttest_1samp(vs_trials, 0, axis=0)
    cm_trials_tstat, cm_trials_pval = stats.ttest_1samp(cm_trials, 0, axis=0)
    
    # Save the tstats
    np.save(os.path.join(subj_outdir, f'{subj}_vs_trials_tstat.npy'), vs_trials_tstat)
    np.save(os.path.join(subj_outdir, f'{subj}_cm_trials_tstat.npy'), cm_trials_tstat)
    
    aggregated_tstats_from_vs[subj] = vs_trials_tstat
    aggregated_tstats_from_cm[subj] = cm_trials_tstat
    
    # Trim to the time window of interest
    vs_trials_tstat = vs_trials_tstat[(vs_epochs.times >= 0) & (vs_epochs.times <= 0.5)]
    cm_trials_tstat = cm_trials_tstat[(cm_epochs.times >= 0) & (cm_epochs.times <= 0.5)]
    
    # Trim ITPC to the time window of interest as well
    tmp_trimmed = vs_epochs.copy().crop(tmin=0, tmax=0.75)
    itpc_from_vs = itpc_from_vs[:, (tmp_trimmed.times >= 0) & (tmp_trimmed.times <= 0.5)]
    tmp_trimmed = cm_epochs.copy().crop(tmin=0, tmax=0.75)
    itpc_from_cm = itpc_from_cm[:, (tmp_trimmed.times >= 0) & (tmp_trimmed.times <= 0.5)]
    
    vs_trials_abovethreshold = np.abs(vs_trials_tstat) > one_samp_threshold
    cm_trials_abovethreshold = np.abs(cm_trials_tstat) > one_samp_threshold
    
    # Get clusters of consecutive timepoints exceeding the threshold
    vs_labeled_array, vs_num_features = label(vs_trials_abovethreshold)
    cm_labeled_array, cm_num_features = label(cm_trials_abovethreshold)
    
    # Perform a temporal permutation test to determine the significance of the clusters
    n_timepoints = vs_trials_tstat.shape[0]
    vs_clusters_circular = []
    cm_clusters_circular = []
    vs_sum_tstat_circular = []
    cm_sum_tstat_circular = []
    for i in tqdm(range(n_permutations)):
        vs_circular_shifted = np.zeros_like(vs_trials)
        cm_circular_shifted = np.zeros_like(cm_trials)
        for n_trials in range(vs_trials.shape[0]):
            shift = np.random.randint(n_timepoints)
            vs_circular_shifted[n_trials, :] = np.roll(vs_trials[n_trials, :], shift)
        
        for n_trials in range(cm_trials.shape[0]):
            shift = np.random.randint(n_timepoints)
            cm_circular_shifted[n_trials, :] = np.roll(cm_trials[n_trials, :], shift)
            
        vs_circular_shifted_tstat, _ = stats.ttest_1samp(vs_circular_shifted, 0, axis=0)
        cm_circular_shifted_tstat, _ = stats.ttest_1samp(cm_circular_shifted, 0, axis=0)
        
        # Get clusters of consecutive timepoints exceeding the threshold
        vs_circular_shifted_abovethreshold = np.abs(vs_circular_shifted_tstat) > one_samp_threshold
        cm_circular_shifted_abovethreshold = np.abs(cm_circular_shifted_tstat) > one_samp_threshold
        vs_labeled_array_circular, vs_num_features_circular = label(vs_circular_shifted_abovethreshold)
        cm_labeled_array_circular, cm_num_features_circular = label(cm_circular_shifted_abovethreshold)
        vs_cluster_sizes_circular = [np.sum(vs_labeled_array_circular == j) for j in range(1, vs_num_features_circular + 1)]
        cm_cluster_sizes_circular = [np.sum(cm_labeled_array_circular == j) for j in range(1, cm_num_features_circular + 1)]
        if len(vs_cluster_sizes_circular) > 0:
            vs_clusters_circular.append(vs_cluster_sizes_circular)
            vs_sum_tstat_circular.append([np.sum(vs_circular_shifted_tstat[vs_labeled_array_circular == j]) for j in range(1, vs_num_features_circular + 1)])
        else:
            vs_clusters_circular.append([0])
            vs_sum_tstat_circular.append([0])
        if len(cm_cluster_sizes_circular) > 0:
            cm_clusters_circular.append(cm_cluster_sizes_circular)
            cm_sum_tstat_circular.append([np.sum(cm_circular_shifted_tstat[cm_labeled_array_circular == j]) for j in range(1, cm_num_features_circular + 1)])
        else:
            cm_clusters_circular.append([0])
            cm_sum_tstat_circular.append([0])
    # Flatten the list of lists
    vs_clusters_circular = [item for sublist in vs_clusters_circular for item in sublist]
    cm_clusters_circular = [item for sublist in cm_clusters_circular for item in sublist]
    vs_sum_tstat_circular = [item for sublist in vs_sum_tstat_circular for item in sublist]
    cm_sum_tstat_circular = [item for sublist in cm_sum_tstat_circular for item in sublist]
    
    # Identify the 95th percentile of the maximum cluster sizes from the circular shift permutations
    vs_cluster_size_threshold_circular = np.percentile(vs_clusters_circular, 95)
    cm_cluster_size_threshold_circular = np.percentile(cm_clusters_circular, 95)
    vs_sum_tstat_threshold_circular = np.percentile(vs_sum_tstat_circular, 95)
    cm_sum_tstat_threshold_circular = np.percentile(cm_sum_tstat_circular, 95)
    
    # Calculate the size of each cluster in the original data
    vs_cluster_sizes = [np.sum(vs_labeled_array == i) for i in range(1, vs_num_features + 1)]
    cm_cluster_sizes = [np.sum(cm_labeled_array == i) for i in range(1, cm_num_features + 1)]
    # And also the sum of t-statistics within each cluster
    if len(vs_cluster_sizes) > 0:
        vs_sum_tstat = [np.sum(vs_trials_tstat[vs_labeled_array == i]) for i in range(1, vs_num_features + 1)]
        vs_sum_tstat = np.max(np.abs(vs_sum_tstat))
    else:
        vs_sum_tstat = 0
    if len(cm_cluster_sizes) > 0:
        cm_sum_tstat = [np.sum(cm_trials_tstat[cm_labeled_array == i]) for i in range(1, cm_num_features + 1)]
        cm_sum_tstat = np.max(np.abs(cm_sum_tstat))
    else:
        cm_sum_tstat = 0
    
    # # If there is at least one cluster > the cluster size threshold, we will consider this significant
    if len(vs_cluster_sizes) > 0 and np.any(np.array(vs_sum_tstat) >= vs_sum_tstat_threshold_circular):
        vs_trials_significant = True
    else:
        vs_trials_significant = False
            
    if len(cm_cluster_sizes) > 0 and np.any(np.array(cm_sum_tstat) >= cm_sum_tstat_threshold_circular):
        cm_trials_significant = True
    else:
        cm_trials_significant = False
    
    ccep_metrics_df.append({
        'subject': subj,
        'number_of_trials_vs': vs_trials.shape[0],
        'number_of_trials_cm': cm_trials.shape[0],
        'vs_cod': vs_cod,
        'cm_cod': cm_cod,
        'vs_itpc': itpc_from_vs.mean(axis=0).mean(axis=0),
        'cm_itpc': itpc_from_cm.mean(axis=0).mean(axis=0),
        'vs_trials_tstat_mean': np.abs(vs_trials_tstat[~np.isnan(vs_trials_tstat)]).mean(),
        'cm_trials_tstat_mean': np.abs(cm_trials_tstat[~np.isnan(cm_trials_tstat)]).mean(),
        'vs_trials_tstat_max': np.abs(vs_trials_tstat[~np.isnan(vs_trials_tstat)]).max(),
        'cm_trials_tstat_max': np.abs(cm_trials_tstat[~np.isnan(cm_trials_tstat)]).max(),
        'vs_sum_tstat': vs_sum_tstat,
        'cm_sum_tstat': cm_sum_tstat,
        'max_cluster_size_vs': max(vs_cluster_sizes) if vs_cluster_sizes else 0,
        'max_cluster_size_cm': max(cm_cluster_sizes) if cm_cluster_sizes else 0,
        'permuted_cluster_size_threshold_vs': vs_cluster_size_threshold_circular,
        'permuted_cluster_size_threshold_cm': cm_cluster_size_threshold_circular,
        'permuted_sum_tstat_threshold_vs': vs_sum_tstat_threshold_circular,
        'permuted_sum_tstat_threshold_cm': cm_sum_tstat_threshold_circular,
        'vs_trials_significant': vs_trials_significant,
        'cm_trials_significant': cm_trials_significant,
        'max_stim_amp': max_stim_amp,
        
    })
    
    aggregated_ccep_df.append(combined_df)

aggregated_ccep_df = pd.concat(aggregated_ccep_df, axis=0).reset_index(drop=True)
ccep_metrics_df = pd.DataFrame(ccep_metrics_df)

# Save out aggregated data
aggregated_ccep_df.to_csv(os.path.join(outdir, 'aggregated_ccep_responses.csv'), index=False)
ccep_metrics_df.to_csv(os.path.join(outdir, 'ccep_metrics.csv'), index=False)

import pickle
with open(os.path.join(outdir, 'aggregated_tfrs_from_cm.pkl'), 'wb') as f:
    pickle.dump(aggregated_tfrs_from_cm, f)
with open(os.path.join(outdir, 'aggregated_itpcs_from_cm.pkl'), 'wb') as f:
    pickle.dump(aggregated_itpcs_from_cm, f)
with open(os.path.join(outdir, 'aggregated_tfrs_from_vs.pkl'), 'wb') as f:
    pickle.dump(aggregated_tfrs_from_vs, f)
with open(os.path.join(outdir, 'aggregated_itpcs_from_vs.pkl'), 'wb') as f:
    pickle.dump(aggregated_itpcs_from_vs, f)
with open(os.path.join(outdir, 'aggregated_tstats_from_cm.pkl'), 'wb') as f:
    pickle.dump(aggregated_tstats_from_cm, f)
with open(os.path.join(outdir, 'aggregated_tstats_from_vs.pkl'), 'wb') as f:
    pickle.dump(aggregated_tstats_from_vs, f)
        
#%% Analyze CoD
cod_metrics_df = ccep_metrics_df[['subject', 'vs_cod', 'cm_cod']].copy()
cod_metrics_df_melted = cod_metrics_df.melt(id_vars='subject', value_vars=['vs_cod', 'cm_cod'], var_name='region', value_name='cod')

sns.stripplot(data=cod_metrics_df_melted, x='region', y='cod', hue='region', dodge=False, jitter=False, s=10, edgecolor='black', linewidth=1.5, alpha=0.7)
plt.yscale('log')
# Plot individual lines connecting the points for each subject
for subj in cod_metrics_df['subject'].unique():
    subj_data = cod_metrics_df_melted[cod_metrics_df_melted['subject'] == subj]
    plt.plot(subj_data['region'], subj_data['cod'], color='black', alpha=0.5, linewidth=0.5)
plt.show()

# Test for differences in CoD between regions
modelling_df = cod_metrics_df.copy()
modelling_df = modelling_df.dropna()
modelling_df_log = modelling_df.copy()
modelling_df_log['vs_cod'] = np.log10(modelling_df_log['vs_cod'])
modelling_df_log['cm_cod'] = np.log10(modelling_df_log['cm_cod'])

modelling_df['diff'] = modelling_df['vs_cod'] - modelling_df['cm_cod']
w, p = stats.wilcoxon(modelling_df['diff'])
print(f'Wilcoxon signed-rank test between VS and CM CoD: W = {w}, p-value = {p}')

print(f'Mean VS CoD: {modelling_df["vs_cod"].mean()} ± {modelling_df["vs_cod"].std()}')
print(f'Mean CM CoD: {modelling_df["cm_cod"].mean()} ± {modelling_df["cm_cod"].std()}')


#%% Assess ITPC
itpc_df = ccep_metrics_df[['subject', 'vs_itpc', 'cm_itpc']].copy()
itpc_df_melted = itpc_df.melt(id_vars='subject', value_vars=['vs_itpc', 'cm_itpc'], var_name='region', value_name='itpc')
sns.stripplot(data=itpc_df_melted, x='region', y='itpc', hue='region', dodge=False, jitter=False, s=10, edgecolor='black', linewidth=1.5, alpha=0.7)
plt.yscale('log')
# Plot individual lines connecting the points for each subject
for subj in itpc_df['subject'].unique():
    subj_data = itpc_df_melted[itpc_df_melted['subject'] == subj]
    plt.plot(subj_data['region'], subj_data['itpc'], color='black', alpha=0.5, linewidth=0.5)
plt.show()
# Test for differences in ITPC between regions
modelling_df = itpc_df.copy()
modelling_df = modelling_df.dropna()
modelling_df_log = modelling_df.copy()
modelling_df_log['vs_itpc'] = np.log10(modelling_df_log['vs_itpc'])
modelling_df_log['cm_itpc'] = np.log10(modelling_df_log['cm_itpc'])

modelling_df['diff'] = modelling_df['vs_itpc'] - modelling_df['cm_itpc']
w, p = stats.wilcoxon(modelling_df['diff'])
print(f'Wilcoxon signed-rank test between VS and CM ITPC: W = {w}, p-value = {p}')

print(f'Mean VS ITPC: {modelling_df["vs_itpc"].mean()} ± {modelling_df["vs_itpc"].std()}')
print(f'Mean CM ITPC: {modelling_df["cm_itpc"].mean()} ± {modelling_df["cm_itpc"].std()}')

#%% Examine T-statistics
tstat_df = ccep_metrics_df[['subject', 'vs_trials_tstat_mean', 'cm_trials_tstat_mean', 'vs_trials_tstat_max', 'cm_trials_tstat_max', 'vs_trials_significant', 'cm_trials_significant']
].copy()
tstat_df_melted = tstat_df[[ 'subject', 'vs_trials_tstat_mean', 'cm_trials_tstat_mean']].melt(id_vars='subject', value_vars=['vs_trials_tstat_mean', 'cm_trials_tstat_mean'], 
                                 var_name='region_stat', value_name='tstat')
sns.stripplot(data=tstat_df_melted, x='region_stat', y='tstat', hue='region_stat', dodge=False, jitter=False, s=10, edgecolor='black', linewidth=1.5, alpha=0.7)
for subj in tstat_df['subject'].unique():
    subj_data = tstat_df_melted[tstat_df_melted['subject'] == subj]
    plt.plot(subj_data['region_stat'], subj_data['tstat'], color='black', alpha=0.5, linewidth=0.5)
plt.xlabel('Region and Statistic')
plt.ylabel('Absolute Mean T-statistic')
plt.title('Distribution of T-statistics for VS and CM Regions')
plt.legend()
plt.show()
modelling_df = tstat_df[['subject', 'vs_trials_tstat_mean', 'cm_trials_tstat_mean']].copy()
modelling_df = modelling_df.dropna()
modelling_df['diff'] = modelling_df['vs_trials_tstat_mean'] - modelling_df['cm_trials_tstat_mean']

w, p = stats.wilcoxon(modelling_df['diff'])
print(f'Wilcoxon signed-rank test between VS and CM mean T-statistics: W = {w}, p-value = {p}')

# Now we will also look at the maximum T-statistics
tstat_df_melted_max = tstat_df[[ 'subject', 'vs_trials_tstat_max', 'cm_trials_tstat_max']].melt(id_vars='subject', value_vars=['vs_trials_tstat_max', 'cm_trials_tstat_max'], 
                                 var_name='region_max_stat', value_name='tstat_max')
sns.stripplot(data=tstat_df_melted_max, x='region_max_stat', y='tstat_max', hue='region_max_stat', dodge=False, jitter=False, s=10, edgecolor='black', linewidth=1.5, alpha=0.7)
for subj in tstat_df['subject'].unique():
    subj_data = tstat_df_melted_max[tstat_df_melted_max['subject'] == subj]
    plt.plot(subj_data['region_max_stat'], subj_data['tstat_max'], color='black', alpha=0.5, linewidth=0.5)
plt.xlabel('Region and Statistic')
plt.ylabel('Absolute Maximum T-statistic')
plt.title('Distribution of Maximum T-statistics for VS and CM Regions')
plt.legend()
plt.show()
modelling_df_max = tstat_df[['subject', 'vs_trials_tstat_max', 'cm_trials_tstat_max']].copy()
modelling_df_max = modelling_df_max.dropna()
modelling_df_max['diff'] = modelling_df_max['vs_trials_tstat_max'] - modelling_df_max['cm_trials_tstat_max']

w_max, p_max = stats.wilcoxon(modelling_df_max['diff'])
print(f'Wilcoxon signed-rank test between VS and CM maximum T-statistics: W = {w_max}, p-value = {p_max}')


# Chi-square test for significance of just VS trials (i.e. are there more significant than non-significant trials in the VS region?)
vs_significant_count = tstat_df['vs_trials_significant'].value_counts()
vs_chi2, vs_p = stats.chisquare(vs_significant_count)
# And also odds ratio
vs_odds_ratio = vs_significant_count[True] / vs_significant_count[False] if vs_significant_count[False] > 0 else np.inf
print(f'Chi-square test for VS trials significance: Chi2 = {vs_chi2}, p-value = {vs_p}, Odds Ratio = {vs_odds_ratio}')

cm_significant_count = tstat_df['cm_trials_significant'].value_counts()
cm_chi2, cm_p = stats.chisquare(cm_significant_count)
cm_odds_ratio = cm_significant_count[True] / cm_significant_count[False] if cm_significant_count[False] > 0 else np.inf
print(f'Chi-square test for CM trials significance: Chi2 = {cm_chi2}, p-value = {cm_p}, Odds Ratio = {cm_odds_ratio}')

# Do CM and VS differ in terms of number of significant trials?
contingency_table = pd.crosstab(tstat_df['vs_trials_significant'], tstat_df['cm_trials_significant'])
chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
print(f'Chi-square test between VS and CM trials significance: Chi2 = {chi2}, p-value = {p}')

# How many subjects showed both significant VS and CM trials compared to only one region or neither?
both_significant = contingency_table.loc[True, True] if (True in contingency_table.index) and (True in contingency_table.columns) else 0
vs_only_significant = contingency_table.loc[True, False] if (True in contingency_table.index) and (False in contingency_table.columns) else 0
cm_only_significant = contingency_table.loc[False, True] if (False in contingency_table.index) and (True in contingency_table.columns) else 0
neither_significant = contingency_table.loc[False, False] if (False in contingency_table.index) and (False in contingency_table.columns) else 0
print(f'Number of subjects with both significant VS and CM trials: {both_significant}')
print(f'Number of subjects with only significant VS trials: {vs_only_significant}')
print(f'Number of subjects with only significant CM trials: {cm_only_significant}')
print(f'Number of subjects with neither significant VS nor CM trials: {neither_significant}')
# Calculate chi-square test and odds ratio of having significant trials in both regions vs only one or neither
contingency_table_2 = np.array([[both_significant, 0],
                                [0, vs_only_significant + cm_only_significant + neither_significant]])
chi2_2, p_2, dof_2, expected_2 = stats.chi2_contingency(contingency_table_2)
odds_ratio_2 = (both_significant * 0) / ((vs_only_significant + cm_only_significant + neither_significant) ** 2) if (vs_only_significant + cm_only_significant + neither_significant) > 0 else np.inf
print(f'Chi-square test for having significant trials in both regions vs only one or neither: Chi2 = {chi2_2}, p-value = {p_2}, Odds Ratio = {odds_ratio_2}')
