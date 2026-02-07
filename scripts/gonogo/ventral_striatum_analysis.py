#%%
"""
Striatum-only low-frequency analysis during Go/No-Go task.

This script:
1. Extracts striatal SEEG epochs aligned to task events
2. Computes low-frequency amplitude envelopes and raw signals
3. Performs time-resolved mixed-effects modeling (LMER)
4. Assesses task-related modulation and behavioral correlations
5. Computes power spectral density (PSD) and frequency-wise effects

Dependencies: MNE-Python, NumPy, Pandas, SciPy, pymer4
"""

# Standard library
import os

# Scientific stack
import numpy as np
import pandas as pd
from scipy.stats import zscore, ttest_ind, ttest_1samp, spearmanr, pearsonr
from scipy.ndimage import gaussian_filter1d

# Neurophysiology
import mne

# Statistics / modeling
from pymer4.models import Lmer

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Utilities
from tqdm import tqdm

# User-defined variables
striatum_metadata = pd.read_csv('/d/gmi/1/karimmithani/seeg/metadata/seeg_striatum_electrodes.csv')
subject_specific_processed_dir = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/gonogo/subject_specific'
outdir = '/d/gmi/1/karimmithani/repos_for_publication/thalamostriatal_gating/test/striatum_only/vs_analysis'
epochs_outdir = os.path.join(outdir, 'subject_specific_epochs')
subjects_to_include = ['SEEG-SK-54', 'SEEG-SK-55', 'SEEG-SK-62', 'SEEG-SK-64',
       'SEEG-SK-65', 'SEEG-SK-66', 'SEEG-SK-67', 'SEEG-SK-68',
       'SEEG-SK-69', 'SEEG-SK-71', 'SEEG-SK-72', 'SEEG-SK-73',
       'SEEG-SK-74', 'SEEG-SK-75', 'SEEG-SK-76', 'SEEG-SK-77',
       'SEEG-SK-78', 'SEEG-SK-79', 'SEEG-SK-80', 'SEEG-SK-81',
       'SEEG-SK-82'] # Subjects who completed the Go/No-Go task with both striatal and thalamic contacts

# Miscellaneous variables and analysis parameters
LOW_FREQ_BAND = (1, 8)          # Hz
EPOCH_TMIN = -1.0               # s
EPOCH_TMAX = 2.0                # s
BASELINE = (-0.5, 0.0)          # s
PSD_FREQ_RANGE = (1, 40)        # Hz
SELECTED_WINDOW = (0.25, 0.6)   # s

if not os.path.exists(epochs_outdir):
    os.makedirs(epochs_outdir)

# =============================================================================
# Functions
# =============================================================================

def compute_psd(signal, fs=256):  # fs = sampling frequency
    psds, freqs = mne.time_frequency.psd_array_multitaper(signal, sfreq=fs, fmin=1, fmax=40, adaptive=True, normalization='full', verbose=False)
    return freqs, psds

def add_missing_striatum_channel(raw, subject_id):
    """
    In at least one subject, the second deepest contact in the VS electrode (LVS2) malfunctioned
    so we need to adjust the montage manually
    """
    
    if subject_id != 'SEEG-SK-78':
        return raw
    
    data_ch1 = raw.copy().pick_channels(['LVS1-LVS2']).get_data()
    data_ch2 = raw.copy().pick_channels(['LVS2-LVS3']).get_data()
    new_data = data_ch1 + data_ch2
    new_ch_name = 'LVS1-LVS3'
    
    raw.add_channels(
        [mne.io.RawArray(
            new_data,
            mne.create_info([new_ch_name], raw.info['sfreq'], ['eeg'])
        )],
        force_update_info=True
    )
    return raw

#%%   
# =============================================================================
# Main
# =============================================================================

subjects = striatum_metadata['seeg_id'].unique()

for subj in subjects:
    subj_processed_dir = os.path.join(subject_specific_processed_dir, subj)
    if not os.path.exists(subj_processed_dir):
        print(f'Skipping {subj} as no processed directory found..')
        continue
    
    if os.path.exists(os.path.join(epochs_outdir, f'{subj}_striatum_lowfrequency_epochs.csv')) and os.path.exists(os.path.join(epochs_outdir, f'{subj}_striatum_epochs_raw.csv')):
        print(f'Skipping {subj} as epochs already exist..')
        continue
    
    print(f'Processing subject {subj}...')
    
    # Extract pre-identified striatum contact for the subject
    subj_striatum_contact = striatum_metadata[striatum_metadata['seeg_id'] == subj]['vs_contact'].values[0]
    
    # Most subjects completed more than one session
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
        
        # Add missing striatum channel if needed
        sess_raw = add_missing_striatum_channel(sess_raw, subj)
        
        # Extract striatum contact
        sess_raw = sess_raw.pick_channels([subj_striatum_contact])
        sess_raw_orig = sess_raw.copy()  # Keep original raw for later use
        
        # Filter to low frequencies
        sess_raw.filter(l_freq=LOW_FREQ_BAND[0], h_freq=LOW_FREQ_BAND[1], fir_design='firwin', skip_by_annotation='edge')
        
        # Compute amplitude envelope using the hilbert transform
        sess_ae = sess_raw.copy().apply_hilbert(envelope=True)
        
        # Normalize data
        # NOTE: Direct access to _data is intentional here for normalization after Hilbert transform on preloaded data
        sess_ae._data = zscore(sess_ae._data, axis=1, ddof=1)
        sess_raw_orig._data = zscore(sess_raw_orig._data, axis=1, ddof=1)
        
        # Epoch
        events, event_id = mne.events_from_annotations(sess_raw)
        epochs = mne.Epochs(sess_ae, events, event_id, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=BASELINE, preload=True)
        epochs_df = epochs.to_data_frame(scalings={'eeg': 1}, long_format=False)
        epochs_df.rename(columns={subj_striatum_contact: 'amplitude_envelope_normalized'}, inplace=True)
        
        epochs_raw = mne.Epochs(sess_raw_orig, events, event_id, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX, baseline=BASELINE, preload=True)
        epochs_df_raw = epochs_raw.to_data_frame(scalings={'eeg': 1}, long_format=False)
        epochs_df_raw.rename(columns={subj_striatum_contact: 'raw_signal_normalized'}, inplace=True)
        
        # Add details regarding button press
        events = epochs_df.groupby(['epoch'])['condition'].unique().reset_index()
        events['condition'] = events['condition'].apply(lambda x: list(x)[0] if len(x) == 1 else 'Error: Multiple events')
        if 'Error: Multiple events' in events['condition'].values:
            raise ValueError(f'Error: Multiple events found in epoch for subject {subj}. Please check the epochs.')
        events['prev_event_label'] = events['condition'].shift(1)
        # For Button events, check the previous event to determine if it's a button press following a Go Correct or Nogo Incorrect trial
        events['event_label_adjusted'] = events.apply(lambda row: row['condition'] if row['condition'] != 'Button' else (
            'button_go_correct' if row['prev_event_label'] == 'Go Correct' else (
                'button_nogo_incorrect' if row['prev_event_label'] == 'Nogo Incorrect' else 'Button'
            )
        ), axis=1)
        epochs_df = pd.merge(epochs_df, events[['epoch', 'event_label_adjusted']], on=['epoch'], how='left')
        # Sanity check: The number of events that don't match up between event and event_label_adjusted is equal to the number of Button events
        num_mismatched_events = epochs_df[epochs_df['condition'] != epochs_df['event_label_adjusted']].shape[0]
        num_button_events = epochs_df[epochs_df['condition'] == 'Button'].shape[0]
        if num_mismatched_events != num_button_events:
            print(f'Warning: Number of mismatched events ({num_mismatched_events}) does not match number of Button events ({num_button_events}) for subject {subj}.')
        epochs_df['condition'] = epochs_df['event_label_adjusted']
        epochs_df.drop(columns=['event_label_adjusted'], inplace=True)
        epochs_df['subject'] = subj
        epochs_df['session'] = sess
        
        epochs_df_raw = pd.merge(epochs_df_raw, events[['epoch', 'event_label_adjusted']], on=['epoch'], how='left')
        epochs_df_raw['condition'] = epochs_df_raw['event_label_adjusted']
        epochs_df_raw.drop(columns=['event_label_adjusted'], inplace=True)
        epochs_df_raw['subject'] = subj
        epochs_df_raw['session'] = sess
        
        subj_epochs.append(epochs_df)
        subj_epochs_raw.append(epochs_df_raw)
    subj_epochs_df = pd.concat(subj_epochs, ignore_index=True)
    subj_epochs_df.to_csv(os.path.join(epochs_outdir, f'{subj}_striatum_lowfrequency_epochs.csv'), index=False)
    
    subj_epochs_raw_df = pd.concat(subj_epochs_raw, ignore_index=True)
    subj_epochs_raw_df.to_csv(os.path.join(epochs_outdir, f'{subj}_striatum_epochs_raw.csv'), index=False)
        
#%% Analysis

# Load all subjects' epochs
aggregated_epochs_df = []
aggregated_epochs_df_raw = []
for subj in tqdm(subjects, desc='Loading epochs...'):
    subj_epochs_fname = os.path.join(epochs_outdir, f'{subj}_striatum_lowfrequency_epochs.csv')
    if not os.path.exists(subj_epochs_fname):
        print(f'Skipping {subj} as no epochs file found..')
        continue
    subj_epochs_df = pd.read_csv(subj_epochs_fname)
    aggregated_epochs_df.append(subj_epochs_df)
    
    subj_epochs_raw_fname = os.path.join(epochs_outdir, f'{subj}_striatum_epochs_raw.csv')
    subj_epochs_raw_df = pd.read_csv(subj_epochs_raw_fname)
    aggregated_epochs_df_raw.append(subj_epochs_raw_df)

aggregated_epochs_df = pd.concat(aggregated_epochs_df, ignore_index=True)
aggregated_epochs_df_raw = pd.concat(aggregated_epochs_df_raw, ignore_index=True)

#%% Retain only subjects that are in the selected list (i.e. those with both striatal and thalamic contacts)
aggregated_epochs_df = aggregated_epochs_df[aggregated_epochs_df['subject'].isin(subjects_to_include)].copy()
aggregated_epochs_df_raw = aggregated_epochs_df_raw[aggregated_epochs_df_raw['subject'].isin(subjects_to_include)].copy()

#%% Time-resolved LMER
if not os.path.exists(os.path.join(outdir, 'striatum_lowfrequency_lmer_results.csv')):
    modelling_df = aggregated_epochs_df.copy()
    modelling_df = modelling_df[modelling_df['condition'].isin(['Nogo Incorrect', 'Nogo Correct'])].copy() # Retain only main comparison of interest (inhibitory lapses)
    modelling_df = modelling_df[(modelling_df['time'] >= -0.5) & (modelling_df['time'] <= 2)].copy()
    lmer_results = []
    for time in tqdm(modelling_df['time'].unique(), desc='Fitting LMER models'):
        time_df = modelling_df[modelling_df['time'] == time].copy()
        model = Lmer('amplitude_envelope_normalized ~ condition + (1|subject)', data=time_df)
        model.fit()
        result = model.summary().reset_index()
        lmer_results.append({
            'time': time,
            'estimate': result.loc[result['index'] == 'conditionNogo Incorrect', 'Estimate'].values[0],
            'tstat': result.loc[result['index'] == 'conditionNogo Incorrect', 'T-stat'].values[0],
            'pvalue': result.loc[result['index'] == 'conditionNogo Incorrect', 'P-val'].values[0],
        })
    lmer_results_df = pd.DataFrame(lmer_results)
    lmer_results_df.to_csv(os.path.join(outdir, 'striatum_lowfrequency_lmer_results.csv'), index=False)
else:
    print('Loading existing LMER results...')
    lmer_results_df = pd.read_csv(os.path.join(outdir, 'striatum_lowfrequency_lmer_results.csv'))

#%% Plot
plotting_df = aggregated_epochs_df.copy()
plotting_df_grouped = plotting_df[plotting_df['condition'].isin(['Nogo Incorrect', 'Nogo Correct', 'Go Correct'])].copy()
plotting_df_grouped = plotting_df_grouped.groupby(['subject', 'time', 'condition']).mean(numeric_only=True).reset_index()

# First let's plot altogether (across all trials)
plt.figure(figsize=(12, 6), dpi=300)
sns.lineplot(data=plotting_df, x='time', y='amplitude_envelope_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
             hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], linewidth=2)
plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
plt.title('Normalized Amplitude Envelope of Striatum Contacts')
plt.xlabel('Time (s)')
plt.ylabel('Normalized Amplitude Envelope (Z-score)')
plt.legend(title='Condition')
plt.show()

# Verify that the same pattern holds when we average within subject first
plt.figure(figsize=(12, 6), dpi=300)
sns.lineplot(data=plotting_df_grouped, x='time', y='amplitude_envelope_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
             hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], linewidth=2)
plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
plt.title('Normalized Amplitude Envelope of Striatum Contacts (Grouped by Subject)')
plt.xlabel('Time (s)')
plt.ylabel('Normalized Amplitude Envelope (Z-score)')
plt.legend(title='Condition')
plt.show()

# Also plot the LMER results
plt.figure(figsize=(12, 6), dpi=300)
sns.lineplot(data=lmer_results_df, x='time', y='tstat', linewidth=2)
plt.axhline(y=2, color='r', linestyle='--', linewidth=0.5, label='p < 0.05')
plt.axhline(y=-2, color='r', linestyle='--', linewidth=0.5)
plt.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
plt.show()


#%% Publication quailty figure, uncomment to plot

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

plt.figure(figsize=(14, 8), dpi=300)
sns.lineplot(data=plotting_df, x='time', y='amplitude_envelope_normalized', hue='condition', hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], errorbar=('se',1), palette='Set1', linewidth=3)
plt.xlabel('Time (s)')
plt.ylabel('Amplitude Envelope')
plt.title('')
plt.legend(title='')
sns.despine()
plt.axvline(x=0, color='black', linestyle='--', linewidth=1.5)  # Add a vertical line at time = 0
plt.show()

# Now let's plot the average power within a selected window, which we will use for subsequent analyses
# NOTE: this will need to be adjusted depending on the window the user wishes to model

# selected_window = [0, 0.25] # Action Selection
selected_window = [0.25, 0.6] # Action Initiation
plotting_df = aggregated_epochs_df.copy()
plotting_events = ['Nogo Incorrect', 'Nogo Correct', 'Go Correct']
tmp = plotting_df[plotting_df['condition'].isin(plotting_events)].copy()
tmp = tmp[(tmp['time'] >= selected_window[0]) & (tmp['time'] <= selected_window[1])].copy()
tmp2 = tmp.groupby(['subject', 'condition']).mean().reset_index()
plt.figure(figsize=(12, 10), dpi=300)
sns.stripplot(data=tmp2, x='condition', y='amplitude_envelope_normalized', jitter=False, dodge=False, s=25, hue='condition', hue_order=plotting_events, palette='Set1', edgecolor='black', linewidth=1.5, alpha=0.9)
for subj in tmp2['subject'].unique():
    sns.lineplot(data=tmp2[tmp2['subject']==subj], x='condition', y='amplitude_envelope_normalized', color='gray', alpha=0.5, linewidth=2)
plt.xlabel('Condition')
plt.ylabel('Normalized Power (Z-score)')
sns.despine()
plt.show()

# Model the average power within the selected window using LMER to confirm that the effect is significant
model = Lmer('amplitude_envelope_normalized ~ condition + (1|subject)', data=tmp2)
model.fit()
result = model.summary().reset_index()
print(result)

# Reset to default plotting parameters
plt.rcdefaults()

# Bin into different power levels and plot Nogo accuracy
epoch_power_binned = aggregated_epochs_df[['subject', 'session', 'time', 'condition', 'epoch', 'amplitude_envelope_normalized']].copy()
epoch_power_binned = epoch_power_binned[(epoch_power_binned['time'] >= selected_window[0]) & (epoch_power_binned['time'] <= selected_window[1])]
epoch_power_binned = epoch_power_binned.groupby(['subject', 'session', 'condition', 'epoch']).mean().reset_index()
epoch_power_binned = epoch_power_binned[epoch_power_binned['condition'].isin(['Nogo Incorrect', 'Nogo Correct'])]
epoch_power_binned = epoch_power_binned.dropna(subset=['amplitude_envelope_normalized'])
epoch_power_binned['power_bin'] = pd.qcut(epoch_power_binned['amplitude_envelope_normalized'], q=6, labels=False)
epoch_power_binned['power_bin'] = epoch_power_binned['power_bin'].astype(int)
# Save bin power ranges for later
binned_power_ranges = epoch_power_binned.groupby('power_bin')['amplitude_envelope_normalized'].agg(['min', 'max']).reset_index()
binned_power_ranges['min'] = binned_power_ranges['min'].round(2)
binned_power_ranges['max'] = binned_power_ranges['max'].round(2)
# Within each bin, calculate the proportion of Nogo Incorrect out of all responses
epoch_power_binned['nogo_incorrect'] = epoch_power_binned['condition'].apply(lambda x: 1 if x == 'Nogo Incorrect' else 0)
epoch_power_binned = epoch_power_binned.groupby(['subject', 'power_bin']).agg({'nogo_incorrect': 'mean', 'condition': 'count'}).reset_index()

# Plot

# Publication quality figure (uncomment to plot)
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

plt.figure(figsize=(16, 8), dpi=300)
sns.barplot(data=epoch_power_binned, x='power_bin', y='nogo_incorrect', errorbar=('se',1), palette='Reds', width=0.75, edgecolor='black', linewidth=1.5, alpha=0.9)
# Replace x-ticks with power ranges
xticks = [f"{binned_power_ranges.loc[binned_power_ranges['power_bin'] == i, 'min'].values[0]} - {binned_power_ranges.loc[binned_power_ranges['power_bin'] == i, 'max'].values[0]}" for i in range(
    len(binned_power_ranges))]
plt.xticks(ticks=range(len(binned_power_ranges)), labels=xticks, rotation=45)
plt.xlabel('Power Bin (Z-scored)')
plt.ylabel('Proportion of Nogo Incorrect')
# plt.title(f'Proportion of Nogo Incorrect Responses by Pre-stimulus Power in {thalamic_nucleus}')
sns.despine()
plt.show()

model = Lmer('nogo_incorrect ~ power_bin + (1|subject)', data=epoch_power_binned)
model.fit()
result = model.summary().reset_index()
print(result)

# Reset to default plotting parameters
plt.rcdefaults()

#%% Plot PSDs over selected window

psd_df = aggregated_epochs_df_raw.copy()
psd_df = psd_df[psd_df['condition'].isin(['Nogo Incorrect', 'Nogo Correct', 'Go Correct'])].copy()
psd_df = psd_df[(psd_df['time'] >= selected_window[0]) & (psd_df['time'] <= selected_window[1])].copy()
# Pivot dataframe such that the signal is a single column
psd_df = psd_df.pivot_table(index=['subject', 'session', 'epoch', 'condition'], columns='time', values='raw_signal_normalized').reset_index()
row_arrays = [np.array(row) for row in psd_df.iloc[:, 5:].values]
psd_df['signal'] = row_arrays
# Drop the original columns
psd_df = psd_df[['subject', 'session', 'epoch', 'condition', 'signal']]

psd_df[['freqs', 'psd']] = psd_df['signal'].apply(lambda x: pd.Series(compute_psd(x, fs=256)))

psd_df_extracted = psd_df.explode('psd')[['subject', 'session', 'epoch', 'condition', 'psd']]
# Assign frequencies to each unique subject, session, epoch, condition combination
freqs = psd_df['freqs'].iloc[0]  # Assuming all subjects have the same frequencies
psd_df_extracted['freqs'] = psd_df_extracted.groupby(['subject', 'session', 'epoch', 'condition'])['psd'].transform(lambda x: freqs)

# Normalize
psd_df_extracted['psd'] = pd.to_numeric(psd_df_extracted['psd'], errors='coerce')
psd_df_extracted['psd_normalized'] = psd_df_extracted.groupby(['subject', 'session'])['psd'].transform(lambda x: zscore(x, ddof=1))

# Smooth PSDs
from scipy.ndimage import gaussian_filter1d
psd_df_extracted['psd_normalized'] = psd_df_extracted.groupby(['subject', 'session', 'epoch', 'condition'])['psd_normalized'].transform(lambda x: gaussian_filter1d(x, sigma=1))

# Limit frequencies
plotting_df = psd_df_extracted[(psd_df_extracted['freqs'] >= 1) & (psd_df_extracted['freqs'] <= 20)].copy()

# Plot
plt.figure(figsize=(12, 6), dpi=300)
sns.lineplot(data=plotting_df, x='freqs', y='psd_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
             hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], linewidth=2)
plt.show()

# Aggregate and plot
plotting_df_aggregated = plotting_df.groupby(['subject', 'session', 'condition', 'freqs']).mean(numeric_only=True).reset_index()
plt.figure(figsize=(12, 6))
sns.lineplot(data=plotting_df_aggregated, x='freqs',
                y='psd_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
                hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], linewidth=2)

# Publication quality figure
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

plt.figure(figsize=(10, 6), dpi=300)
sns.lineplot(data=plotting_df_aggregated, x='freqs', y='psd_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
             hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], linewidth=4)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power (Z-score)')
plt.title('')
plt.legend().remove()
plt.ylim(-0.4, 2.5)
sns.despine()
plt.show()

# Reset to default plotting parameters
plt.rcdefaults()

# Frequency-wise LMER
psd_lmer_df = []
for freq in tqdm(plotting_df_aggregated['freqs'].unique()):
    tmp = plotting_df_aggregated[plotting_df_aggregated['freqs'] == freq].copy()
    tmp = tmp[tmp['condition'].isin(['Nogo Incorrect', 'Nogo Correct'])]
    
    model = Lmer('psd_normalized ~ condition + (1|subject)', data=tmp)
    results = model.fit()
    psd_lmer_df.append({
        'freq': freq,
        'tstat': results.loc['conditionNogo Incorrect', 'T-stat'],
        'pval': results.loc['conditionNogo Incorrect', 'P-val'],
        'estimate': results.loc['conditionNogo Incorrect', 'Estimate'],
    })
psd_lmer_df = pd.DataFrame(psd_lmer_df)

#%% Also aggregate task-related data to compare electrophysiological findings to
seeg_processed_dir = '/d/gmi/1/karimmithani/seeg/processed'
task_metadata = []
task_metadata_detailed = []
for subj in subjects:
    sessions = [x for x in os.listdir(os.path.join(seeg_processed_dir, subj)) if 'day' in x]
    for sess in sessions:
        sess_fname = os.path.join(seeg_processed_dir, subj, sess, 'GoNogo_py', 'task_summary.csv')
        if not os.path.exists(sess_fname):
            print(f'Skipping {subj} {sess} as no events file found..')
            continue
        sess_events = pd.read_csv(sess_fname)
        sess_mean_go_rt = sess_events[sess_events['event'] == 'Go Correct']['rt'].mean()
        sess_mean_nogo_rt = sess_events[sess_events['event'] == 'Nogo Incorrect']['rt'].mean()
        sess_go_accuracy = len(sess_events[sess_events['event'] == 'Go Correct']) / len(sess_events[sess_events['event'].isin(['Go Correct', 'Go Incorrect'])])
        sess_nogo_accuracy = len(sess_events[sess_events['event'] == 'Nogo Correct']) / len(sess_events[sess_events['event'].isin(['Nogo Correct', 'Nogo Incorrect'])])
        task_metadata.append({
            'subject': subj,
            'session': sess,
            'mean_go_rt': sess_mean_go_rt,
            'mean_nogo_rt': sess_mean_nogo_rt,
            'go_accuracy': sess_go_accuracy,
            'nogo_accuracy': sess_nogo_accuracy
        })
        
        sess_events['subject'] = subj
        sess_events['session'] = sess
        sess_events['epoch'] = sess_events['trial_number'] - 1
        sess_events = sess_events.drop(columns=['trial_number'])
        task_metadata_detailed.append(sess_events)

task_metadata_df = pd.DataFrame(task_metadata)
task_metadata_detailed_df = pd.concat(task_metadata_detailed, ignore_index=True)

#%% Does the difference correspond with any task-related metrics?

# NOTE: the user can change the t-test conditions and task variable of interest depending on the specific question they want to ask. For example,
# if they want to know whether power differences between Go Correct and Go Incorrect trials correlate with Go reaction time, they would change
# ttest_conditions to ['Go Incorrect', 'Go Correct'] and task_var to 'mean_go_rt'

ttest_conditions = ['Nogo Incorrect', 'Nogo Correct'] # ['Go Incorrect', 'Go Correct'] ; ['Nogo Incorrect', 'Nogo Correct']
task_var = 'mean_nogo_rt' 
power_with_clinical = aggregated_epochs_df[['subject', 'session', 'time', 'condition', 'epoch', 'amplitude_envelope_normalized']].copy()
power_with_clinical = power_with_clinical.dropna(subset=['amplitude_envelope_normalized'])
power_with_clinical = power_with_clinical[(power_with_clinical['time'] >= selected_window[0]) & (power_with_clinical['time'] <= selected_window[1])]
power_with_clinical = power_with_clinical[power_with_clinical['condition'].isin(ttest_conditions)]
power_with_clinical = power_with_clinical.groupby(['subject', 'session', 'epoch', 'condition']).mean().reset_index()
# Calculate t-stat for each subject and session
power_with_clinical = power_with_clinical.pivot(index=['subject', 'session', 'epoch'], columns='condition', values='amplitude_envelope_normalized').reset_index()
power_with_clinical = power_with_clinical.groupby(['subject', 'session']).apply(lambda x: ttest_ind(x[ttest_conditions[0]].dropna(), x[ttest_conditions[1]].dropna())[0]).reset_index()
power_with_clinical.columns = ['subject', 'session', 'tstat']
power_with_clinical = pd.merge(power_with_clinical, task_metadata_df, on=['subject', 'session'], how='left')

power_with_clinical.to_csv(os.path.join(outdir, f'striatum_lowfrequency_power_with_task_metrics_{selected_window[0]}_{selected_window[1]}.csv'), index=False)

tmp = power_with_clinical.dropna()

# Convert accuracy to continuous/ numeric
tmp['nogo_accuracy'] = tmp['nogo_accuracy'].astype(float)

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

if ttest_conditions == ['Nogo Incorrect', 'Nogo Correct']:
    color = 'darkred'
elif ttest_conditions == ['Go Incorrect', 'Go Correct']:
    color = 'darkgreen'

plt.figure(figsize=(12, 8), dpi=300)
sns.scatterplot(data=tmp, x=task_var, y="tstat", s=200, edgecolor='black', linewidth=1.5, alpha=0.9, color=color)
plt.xlabel(task_var.replace('_', ' ').title())
sns.regplot(data=tmp, x=task_var, y="tstat", scatter=False, ci=95, color='black', line_kws={'linewidth': 4, 'linestyle': '-', 'alpha': 0.7})
if ttest_conditions == ['Nogo Incorrect', 'Nogo Correct']:
    plt.xlabel('Mean Nogo Reaction Time (s)')
    plt.ylabel('T-statistic (Nogo Incorrect vs Nogo Correct)')
elif ttest_conditions == ['Go Incorrect', 'Go Correct']:
    plt.xlabel('Mean Go Reaction Time (s)')
    plt.ylabel('T-statistic (Go Correct vs Go Incorrect)')
sns.despine()
plt.show()

corr, pval = pearsonr(tmp[task_var], tmp["tstat"])
print(f'Correlation between {task_var} and {"tstat"}: r = {corr:.2f}, p = {pval:.3f}')

#%% Examine button press effects
button_press_df = aggregated_epochs_df.copy()
button_press_df = button_press_df[button_press_df['condition'].isin(['button_nogo_incorrect', 'button_go_correct'])].copy()
button_press_df_aggregated = button_press_df.groupby(['subject', 'session', 'condition', 'time']).mean(numeric_only=True).reset_index()

# One-sample t-test
button_onesample_ttest_df = []
for time in button_press_df_aggregated['time'].unique():
    tmp = button_press_df_aggregated[button_press_df_aggregated['time'] == time].copy()
    tmp = tmp[tmp['condition'] == 'button_nogo_incorrect']
    t, p = ttest_1samp(tmp['amplitude_envelope_normalized'], 0)
    button_onesample_ttest_df.append({
        'time': time,
        'tstat': t,
        'pval': p
    })
button_onesample_ttest_df = pd.DataFrame(button_onesample_ttest_df)
    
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

#%%
fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(32, 18), dpi=300)
ax = ax.flatten()
sns.lineplot(data=button_press_df_aggregated[button_press_df_aggregated['condition']=='button_nogo_incorrect'], x='time', y='amplitude_envelope_normalized', hue='condition', palette='Set1', errorbar=('se', 1),
             hue_order=['button_nogo_incorrect', 'button_go_correct'], linewidth=4, ax=ax[0])
ax[0].set_title('Normalized Amplitude Envelope of Striatum Contacts (Button Press)')
ax[0].set_xlabel('Time (s)')
ax[0].set_ylabel('Normalized Amplitude Envelope (Z-score)')
ax[0].legend(title='Condition') 
ax[0].axvline(x=0, color='k', linestyle='--', linewidth=1.5)
ax[0].axhline(y=0, color='k', linestyle='--', linewidth=1.5)
ax[0].legend(title='Condition', bbox_to_anchor=(1.05, 1), loc='upper left')
sns.lineplot(data=button_onesample_ttest_df, x='time', y='tstat', ax=ax[1], linewidth=4)
ax[1].set_title('One-sample t-test of Button Press Effects')
ax[1].set_xlabel('Time (s)')
ax[1].set_ylabel('T-statistic')
# ax[1].axvline(x=-0.09, color='r', linestyle='--', linewidth=1.5)
ax[1].axvline(x=0, color='k', linestyle='--', linewidth=1.5)
ax[1].axhline(y=2, color='r', linestyle='--', linewidth=1.5, label='p < 0.05')
ax[1].axhline(y=-2, color='r', linestyle='--', linewidth=1.5)
sns.despine()
