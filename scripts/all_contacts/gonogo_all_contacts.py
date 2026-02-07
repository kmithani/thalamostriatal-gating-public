#%%
"""
Region-wise mixed-effects analysis of band-limited SEEG power during Go/No-Go task.

For each bipolar contact (mapped to AAL regions), this script:
1. Computes low-frequency amplitude envelopes
2. Epochs data around task events
3. Compares Nogo Incorrect vs Nogo Correct responses using time-resolved LMERs
4. Aggregates results by anatomical region (laterality removed)
5. Saves per-region statistics and figures for group-level interpretation

"""

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import mne

from scipy.stats import ttest_ind, zscore, pearsonr, spearmanr
from pymer4.models import Lmer
from statsmodels.stats.multitest import multipletests

import nibabel as nib
import scipy.ndimage
from seegloc.fuzzyquery_aal import lookup_aal_region

from tqdm import tqdm
import re
import io
import contextlib
from joblib import Parallel, delayed


subject_specific_processed_path = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/gonogo/subject_specific'
outdir_base = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/all_contacts/aggregated_by_region_revised'
interested_timeperiod = [-1, 2]
target_sfreq = 256 # Frequency to downsample the data to
labels_dir = '/d/gmi/1/karimmithani/seeg/labels'
regenerate_epochs = False # Set to True to regenerate epochs
regenerate_onesample_tstats = False # Set to True to regenerate one-sample t-statistics
striatum_metadata = pd.read_csv('/d/gmi/1/karimmithani/seeg/metadata/seeg_striatum_electrodes.csv')
thalamus_metadata = pd.read_csv('/d/gmi/1/karimmithani/seeg/metadata/seeg_thalamic_electrodes.csv')
subjects_to_include = ['SEEG-SK-54', 'SEEG-SK-55', 'SEEG-SK-62', 'SEEG-SK-64',
       'SEEG-SK-65', 'SEEG-SK-66', 'SEEG-SK-67', 'SEEG-SK-68',
       'SEEG-SK-69', 'SEEG-SK-71', 'SEEG-SK-72', 'SEEG-SK-73',
       'SEEG-SK-74', 'SEEG-SK-75', 'SEEG-SK-76', 'SEEG-SK-77',
       'SEEG-SK-78', 'SEEG-SK-79', 'SEEG-SK-80', 'SEEG-SK-81',
       'SEEG-SK-82'] # Subjects that have both striatum and thalamus contacts and completed the Go/No-Go task

# Miscellaneous variables
sphere_radius = 5 # Radius of the sphere around each coordinate
mni_path = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
template_img = nib.load(mni_path)
template_img_data = template_img.get_fdata()
MIN_SUBJECTS = 5 # Minimum number of subjects with data for a given region to be included in LMER analyses

frequency_bands = { 
    'lowfreq': [1, 8], # Written this way to allow for modularity in case we want to add other frequency bands later
}

if not os.path.exists(outdir_base):
    os.makedirs(outdir_base)

# =============================================================================
# 
# =============================================================================

def generate_volumetric(img_df, template_img_path=mni_path, weight_colname='weight', smoothing_kernel=None, sphere_radius=sphere_radius, return_img=True, aggregate_mode='sum'):
    
    '''
    Generate a volumetric mask from a dataframe containing MNI coordinates and weights
    
    Parameters
    ----------
    img_df: DataFrame containing MNI coordinates and weights
    template_img_path: Path to the template image
    weight_colname: Name of the column containing the weights
    smoothing_kernel: Sigma of the Gaussian kernel used for smoothing
    sphere_radius: Radius of the sphere around each coordinate
    return_img: Return the mask as a Nifti1Image object
    aggregate_mode: 'mean' or 'sum'
    
    Returns
    ----------
    mask_img: Numpy array or Nifti1Image object
    
    '''
    
    template_img = nib.load(template_img_path)
    affine = template_img.affine
    mask_img = np.zeros_like(template_img.get_fdata())
    count_img = np.zeros_like(mask_img)
    voxel_indices = []
    voxel_weights = []
    for rowidx, row in img_df.iterrows():
        ch_coord = np.array([row['mni_x'], row['mni_y'], row['mni_z']])
        if np.isnan(ch_coord).any():
            continue
        ch_coord_homogeneous = np.append(ch_coord, 1)
        voxel_index = np.dot(np.linalg.inv(affine), ch_coord_homogeneous)[:3].astype(int)
        voxel_indices.append(voxel_index)
        voxel_weights.append(row[weight_colname])
    voxel_indices = np.array(voxel_indices)
    for idx, (x, y, z) in enumerate(voxel_indices):
        for i in range(-sphere_radius, sphere_radius):
            for j in range(-sphere_radius, sphere_radius):
                for k in range(-sphere_radius, sphere_radius):
                    if np.sqrt(i**2 + j**2 + k**2) <= sphere_radius:
                        mask_img[x+i, y+j, z+k] += voxel_weights[idx]
                        count_img[x+i, y+j, z+k] += 1
    if smoothing_kernel is not None:
        mask_img = scipy.ndimage.gaussian_filter(mask_img, sigma=smoothing_kernel)
    
    if aggregate_mode == 'mean':
        mask_img = mask_img / count_img
        # Convert NaNs to 0
        mask_img[np.isnan(mask_img)] = 0
    elif aggregate_mode == 'sum':
        pass
    else:
        raise ValueError('aggregate_mode must be either "mean" or "sum"')
    
    if not return_img: # Return the mask as a numpy array
        return mask_img
    else:
        mask_img = nib.Nifti1Image(mask_img, affine)
        return mask_img

def convert_labels_to_bipolar(labels, return_as_df=False):
    '''
    Given labels of SEEG channels, convert them to bipolar.
    
    Parameters
    ----------
    labels : list
        List of channel labels.
    return_as_df : bool, optional
        If True, return the bipolar pairs as a DataFrame. Default is False.
        
    Returns
    -------
    transformed : list or DataFrame
        List of bipolar pairs. If return_as_df is True, the output is a DataFrame with columns 'ch1' and '
        ch2'.
    
    '''
    
    label_set = set(labels)
    transformed = []

    for s in labels:
        match = re.match(r"^(.*?)(\d+)$", s)
        if match:
            prefix, num = match.groups()
            num = int(num)
            ch1 = f"{prefix}{num}"
            ch2 = f"{prefix}{num + 1}"
            if ch1 in label_set and ch2 in label_set:
                if return_as_df:
                    transformed.append({'ch1': ch1, 'ch2': ch2})
                else:
                    transformed.append(f"{ch1}-{ch2}")

    if return_as_df:
        return pd.DataFrame(transformed)
    return transformed

def fit_model(time, tmp, ch, lmer_condition_var):
    print(f'Fitting model for time: {time}')
    tmp = tmp.dropna(subset=[ch])
    if len(tmp) < 10: # If there are less than 10 data points, we won't have enough power to fit the model, so we skip it
        return None
    model = Lmer(f'{ch} ~ condition + (1|subject)', data=tmp)
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        model.fit()
    result = model.summary().to_dict()
    return {
        'time': time,
        'tstat': result['T-stat'][f'condition{lmer_condition_var}'],
        'pval': result['P-val'][f'condition{lmer_condition_var}'],
        'estimate': result['Estimate'][f'condition{lmer_condition_var}'],
        'residuals': np.abs(model.residuals).mean()
    }

#%%
# =============================================================================
# Main
# =============================================================================

# Loop over each subject, loop over each contact, and compute t-statistics between Incorrect and Correct responses on Nogo trials
# Significant contacts will be saved to a CSV file to be aggregated across subjects and plotted later

subjects = [x for x in os.listdir(subject_specific_processed_path) if 'SEEG' in x]

for freq, fb in frequency_bands.items():
    all_epochs = []
    outdir = os.path.join(outdir_base, freq)
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    
    print('==' * 50)
    print(f'Processing frequency band: {freq}')
    print('==' * 50)

    subject_specific_outdir = os.path.join(outdir, 'subject_specific')
    if not os.path.exists(subject_specific_outdir):
        os.makedirs(subject_specific_outdir)
    for subj in subjects:
        subj_processed_dir = os.path.join(subject_specific_processed_path, subj)
        
        subj_outdir = os.path.join(subject_specific_outdir, subj)
        if not os.path.exists(subj_outdir):
            os.makedirs(subj_outdir)
        
        subj_labels_fname = os.path.join(labels_dir, f'{subj}.labels.csv')
        if not os.path.exists(subj_labels_fname):
            print(f'No labels file found for subject {subj}, skipping...')
            continue
        subj_labels = pd.read_csv(subj_labels_fname)
        subj_labels = subj_labels.dropna(subset=['mni_x', 'mni_y', 'mni_z'])
        subj_labels['coords_tuple'] = list(zip(subj_labels['mni_x'], subj_labels['mni_y'], subj_labels['mni_z']))
        subj_labels['aal_region'] = subj_labels['coords_tuple'].apply(lambda x: lookup_aal_region(x, fuzzy_dist=5)[1])
        subj_labels_bipolar = convert_labels_to_bipolar(subj_labels['Label'].tolist(), return_as_df=True)
        subj_labels_bipolar['label_bipolar'] = subj_labels_bipolar['ch1'] + '-' + subj_labels_bipolar['ch2']
        subj_labels = pd.merge(subj_labels, subj_labels_bipolar, left_on='Label', right_on='ch1', how='inner')
        subj_labels_dict = subj_labels[['label_bipolar', 'aal_region']].set_index('label_bipolar').to_dict()['aal_region']
        
        # Re-label striatum and thalamus contacts
        subj_vs_contact = striatum_metadata[striatum_metadata['seeg_id'] == subj]['vs_contact'].values[0]
        subj_thalamus_contact = thalamus_metadata[thalamus_metadata['seeg_id'] == subj]['thalamic_contact'].values[0]
        
        # Append to the labels dict
        subj_labels_dict[subj_vs_contact] = 'VS'
        subj_labels_dict[subj_thalamus_contact] = 'CM'
        
        sessions = [x for x in os.listdir(subj_processed_dir) if 'day' in x]
        
        if not os.path.exists(os.path.join(subj_outdir, f'{subj}_amplitude_envelope_epochs.csv')) or regenerate_epochs:
            print(f'Generating amplitude envelope epochs for subject {subj}...')
            subj_epochs = []
            for sess in sessions:
                sess_processed_dir = os.path.join(subj_processed_dir, sess)
                
                # Load raw data
                sess_raw_fname = os.path.join(sess_processed_dir, f'{subj}_{sess}_raw.fif')
                
                if not os.path.exists(sess_raw_fname):
                    # raise FileNotFoundError(f'Raw data file not found: {sess_raw_fname}')
                    print(f'Raw data file not found: {sess_raw_fname}, skipping session {sess}')
                    continue
                
                sess_raw = mne.io.read_raw_fif(sess_raw_fname, preload=True)
                # In one subject, the second VS channel malfunctioned so the montage needs to be adjusted manually (see "ventral_striatum_analysis.py" for details)
                if subj == 'SEEG-SK-78':
                    data_ch1 = sess_raw.copy().pick_channels(['LVS1-LVS2']).get_data()
                    data_ch2 = sess_raw.copy().pick_channels(['LVS2-LVS3']).get_data()
                    # New channel is LVS1-LVS3, therefore we have to add it manually
                    new_data = data_ch1 + data_ch2
                    new_ch_name = 'LVS1-LVS3'
                    sess_raw.add_channels([mne.io.RawArray(new_data, mne.create_info([new_ch_name], sess_raw.info['sfreq'], ['eeg']))], force_update_info=True)
                
                # Downsample
                sess_raw.resample(target_sfreq, npad='auto')
                
                # Filter data and compute amplitude envelope
                sess_raw.filter(fb[0], fb[1], fir_design='firwin', n_jobs=-1, phase='zero-double')  # Apply bandpass filter
                sess_raw = sess_raw.apply_hilbert(envelope=True, n_jobs=-1)  # Compute amplitude envelope
                
                events, event_id = mne.events_from_annotations(sess_raw)
                
                # Normalize data
                sess_raw._data = zscore(sess_raw._data, axis=1, ddof=1)
                
                epochs = mne.Epochs(sess_raw, events, event_id, tmin=interested_timeperiod[0], tmax=interested_timeperiod[1], baseline=None, preload=True)
                epochs_df = epochs.to_data_frame(long_format=False)
                # Drop columns that are not in the bipolar labels
                epochs_df = epochs_df[[col for col in epochs_df.columns if col in ['condition', 'epoch', 'time'] or col in subj_labels['label_bipolar'].tolist()]]
                # Replace column names with bipolar labels
                epochs_df = epochs_df.rename(columns=subj_labels_dict)
                epochs_df_melted = pd.melt(epochs_df,
                                           id_vars=['condition', 'epoch', 'time'],
                                           value_vars=[col for col in epochs_df.columns if col not in ['condition', 'epoch', 'time']],
                                           var_name='channel', value_name='value')
                epochs_df_melted = epochs_df_melted.groupby(['condition', 'epoch', 'time', 'channel']).mean().reset_index()  # Average duplicate columns (if any)
                # Convert back to wide format
                epochs_df = epochs_df_melted.pivot_table(index=['condition', 'epoch', 'time'], columns='channel', values='value').reset_index()
                # Drop a blank column if there is one (sometimes AAL lookup fails and we end up with a blank region label)
                epochs_df = epochs_df[[col for col in epochs_df.columns if col != '']]
                
                subj_epochs.append(epochs_df)
                
            subj_epochs_df = pd.concat(subj_epochs, ignore_index=True)
            subj_epochs_df.to_csv(os.path.join(subj_outdir, f'{subj}_amplitude_envelope_epochs.csv'), index=False)
        else:
            print(f'Loading existing amplitude envelope epochs for subject {subj}...')
            subj_epochs_df = pd.read_csv(os.path.join(subj_outdir, f'{subj}_amplitude_envelope_epochs.csv'))
            subj_epochs_df['subject'] = subj
        # Convert all _R in columns to _L to ignore laterality
        ## First, we need to check if there are any areas with both _R and _L versions; if so, we drop the _R versions
        cols = subj_epochs_df.columns.tolist()
        cols_to_drop = []
        for col in cols:
            if col.endswith('_R'):
                corresponding_L = col[:-2] + '_L'
                if corresponding_L in cols:
                    cols_to_drop.append(col)
        subj_epochs_df = subj_epochs_df.drop(columns=cols_to_drop)
        ## Now we can replace remaining _R with _L
        subj_epochs_df.columns = [col.replace('_R', '_L') for col in subj_epochs_df.columns]
        subj_epochs_df['subject'] = subj
        all_epochs.append(subj_epochs_df)
    all_epochs_df = pd.concat(all_epochs, ignore_index=True)
    
    roi_specific_outdir = os.path.join(outdir, 'by_region_nolaterality')
    if not os.path.exists(roi_specific_outdir):
        os.makedirs(roi_specific_outdir)
    for roi in all_epochs_df.columns:
        
        if roi in ['condition', 'epoch', 'time', 'subject']:
            continue
        roi_outdir = os.path.join(roi_specific_outdir, roi)
        if not os.path.exists(roi_outdir):
            os.makedirs(roi_outdir)
            
        roi_results_fname = os.path.join(roi_outdir, f'{roi}_lmer_results_{freq}.csv')
        if os.path.exists(roi_results_fname):
            print(f'LMER results already exist for {roi}, skipping...')
            continue
        
        plotting_df = all_epochs_df[['condition', 'epoch', 'time', 'subject', roi]].rename(columns={roi: 'value'})
        plotting_df = plotting_df[plotting_df['condition'].isin(['Nogo Incorrect', 'Nogo Correct', 'Go Correct'])]
        
        # If number of subjects with data is less than pre-defined threshold, skip
        num_subjects_with_data = plotting_df.dropna(subset=['value'])['subject'].nunique()
        if num_subjects_with_data < MIN_SUBJECTS:
            print(f'Not enough subjects with data for {roi}, skipping...')
            continue
        
        print('==' * 50)
        print(f'Processing region: {roi}')
        print('==' * 50)
        
        # Apply baseline to each epoch
        plotting_df['value'] = plotting_df.groupby(['subject', 'epoch'])[ 'value'].transform(lambda x: x - x[plotting_df['time'] < 0].mean())
        
        # Group before plotting
        plotting_df_grouped = plotting_df.groupby(['subject', 'condition', 'time'])['value'].mean().reset_index()
        
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=plotting_df_grouped, x='time', y='value', hue='condition', errorbar=('se', 1), hue_order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], palette='Set1')
        plt.title(f'Amplitude Envelope in {freq} band for {roi}')
        plt.xlabel('Time (s)')
        plt.ylabel('Normalized Amplitude Envelope')
        plt.axvline(0, color='k', linestyle='--')
        plt.legend(title='Condition')
        # Move legend outside the plot
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        # plt.tight_layout()
        plt.savefig(os.path.join(roi_outdir, f'{roi}_amplitude_envelope_{freq}.png'))
        plt.close()
        
        # Let's also plot a stripplot for the three periods of interest
        fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
        periods = [(0, 0.25), (0.25, 0.6), (0.6, 2.0)]
        period_names = ['Action Selection (0-0.25)', 'Action Initiation (0.25 to 0.6s)', 'Outcome Evaluation (0.6 to 2.0s)']
        for i, (start, end) in enumerate(periods):
            period_df = plotting_df_grouped[(plotting_df_grouped['time'] >= start) & (plotting_df_grouped['time'] < end)]
            period_df = period_df.groupby(['subject', 'condition'])['value'].mean().reset_index()
            sns.stripplot(data=period_df, x='condition', y='value', ax=axs[i], order=['Go Correct', 'Nogo Correct', 'Nogo Incorrect'], hue='condition',palette='Set1', jitter=False, hue_order = ['Nogo Incorrect', 'Nogo Correct', 'Go Correct'],
                          s=10, linewidth=0.5, edgecolor='black', dodge=False)
            # sns.boxplot(data=period_df, x='condition', y='value', ax=axs[i], order=['Nogo Incorrect', 'Nogo Correct', 'Go Correct'], showcaps=True, boxprops={'facecolor':'None'}, showfliers=False, whiskerprops={'linewidth':2}, medianprops={'color':'black', 'linewidth':2})
            # Plot individual subject lines
            for subject in period_df['subject'].unique():
                subject_data = period_df[period_df['subject'] == subject]
                axs[i].plot(['Go Correct', 'Nogo Correct', 'Nogo Incorrect'], subject_data['value'], color='gray', alpha=0.5)
            axs[i].set_title(f'{period_names[i]}')
            axs[i].set_xlabel('Condition')
            axs[i].set_ylabel('Normalized Amplitude Envelope')
        plt.suptitle(f'Amplitude Envelope in {freq} band for {roi} across periods')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(roi_outdir, f'{roi}_amplitude_envelope_periods_{freq}.png'))
        plt.close()
        
        plotting_df.to_csv(os.path.join(roi_outdir, f'{roi}_amplitude_envelope_{freq}.csv'), index=False)
        
        # Time-resolved LMER    
        grouped = plotting_df.groupby('time')
        results = Parallel(n_jobs=-1)(
            delayed(fit_model)(time, group, 'value', 'Nogo Incorrect')
            for time, group in grouped
        )
        results_df = pd.DataFrame(results)
        
        results_df['region'] = roi
        # results_df['frequency_band'] = freq
        results_df.to_csv(roi_results_fname, index=False)
        
        # Also plot the t-statistics over time
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=results_df, x='time', y='tstat', color='b')
        plt.title(f'LMER t-statistics over time for {roi} in {freq} band')
        plt.xlabel('Time (s)')
        plt.ylabel('t-statistic for Nogo Incorrect vs Go Correct')
        plt.axhline(0, color='k', linestyle='--')
        plt.axvline(0, color='k', linestyle='--')
        plt.axhline(2, color='r', linestyle='--', label='t-stat threshold')        
        plt.axhline(-2, color='r', linestyle='--')
        plt.legend()
        plt.savefig(os.path.join(roi_outdir, f'{roi}_lmer_tstats_{freq}.png'))
        plt.close()
        