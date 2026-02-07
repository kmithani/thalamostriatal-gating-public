#%%
####################################################################################################
# Hypothesis-driven analysis of SIB pre-/post- NAc-DBS PET changes in the thalamus
#
#
# Karim Mithani
# February 2025
####################################################################################################

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import nibabel as nib

from scipy.stats import pearsonr, spearmanr, zscore, wilcoxon, ttest_1samp
from statsmodels.stats.multitest import multipletests

# User-defined variables
pet_img_fname = '/d/gmi/1/karimmithani/sib/phase1/imaging/fdgpet/analysis/electrodes_removed/excluding_first_patient/prepost_paired_final/all_pet_normalized_prepost_diff.nii.gz'
# thalamus_mask_fname = '/d/gmi/1/karimmithani/utilities/thalamus_atlas_reading/CM_combined.nii.gz'
clinical_data_fname = '/d/gmi/1/karimmithani/sib/phase1/clinical/results/percent_change.csv'
thalamic_atlas = '/d/gmi/1/karimmithani/utilities/thalamus_atlas_reading'
# atlas_mask_threshold = 0

#%%
####################################################################################################
# Main
####################################################################################################

clinical_data = pd.read_csv(clinical_data_fname)
clinical_data = clinical_data[clinical_data['study_id'] != 'ASD_DBS_001'] # First patient was excluded from PET analysis

pet_img = nib.load(pet_img_fname)
pet_data = pet_img.get_fdata()

#%%
thalamus_atlas_rois = [x for x in os.listdir(thalamic_atlas) if x.endswith('.nii.gz') if not x.startswith('.')]
thalamus_roi_results = []
# for atlas_mask_threshold in np.linspace(0, 1.09, 21):
for atlas_mask_threshold in [0.1]:
    for i, roi in enumerate(thalamus_atlas_rois):
        
        # if i == 0: break # For debugging
        roi_base = roi.split('.')[0]
        roi_path = os.path.join(thalamic_atlas, roi)
        
        thalamus_mask_img = nib.load(roi_path)
        thalamus_mask_data = thalamus_mask_img.get_fdata()
        
        if np.max(thalamus_mask_data) < atlas_mask_threshold:
            print(f'Skipping {roi_base} as max value is less than threshold {atlas_mask_threshold}')
            continue
        
        thalamus_suvs = []
        for subjidx in range(pet_data.shape[-1]):
            subj_data = pet_data[..., subjidx]
            subj_thalamus_data = subj_data[thalamus_mask_data >= atlas_mask_threshold]
            thalamus_suvs.append({'subject': subjidx, 'roi': roi_base, 'mean_suv': np.max(subj_thalamus_data), 'std_suv': np.std(subj_thalamus_data)})
        thalamus_suvs_df = pd.DataFrame(thalamus_suvs)
        
        thalamus_suvs_df = thalamus_suvs_df.sort_values(by='mean_suv')
        thalamus_suvs_df = thalamus_suvs_df.reset_index(drop=True)
        thalamus_suvs_df = thalamus_suvs_df.reset_index(drop=False)
        
        # If all SUV values are 0, skip this ROI
        if np.abs(thalamus_suvs_df['mean_suv']).sum() == 0:
            continue
    
        w, p = wilcoxon(thalamus_suvs_df['mean_suv'])
        # print(f'Wilcoxon test for {roi_base}: W={w}, p={p}')
        t, p = ttest_1samp(thalamus_suvs_df['mean_suv'], 0)
        # print(f'T-test for {roi_base}: t={t}, p={p}')
        thalamus_roi_results.append({
            'roi': roi_base,
            'atlas_mask_threshold': atlas_mask_threshold,
            'mean_suv': thalamus_suvs_df['mean_suv'].mean(),
            'std_suv': thalamus_suvs_df['mean_suv'].std(),
            'wilcoxon_w': w,
            'wilcoxon_p': p,
            'ttest_t': t,
            'ttest_p': p
        })

thalamus_roi_results = pd.DataFrame(thalamus_roi_results)
thalamus_roi_results['wilcoxon_p_corrected'] = multipletests(thalamus_roi_results['wilcoxon_p'], method='bonferroni')[1]
thalamus_roi_results['ttest_p_corrected'] = multipletests(thalamus_roi_results['ttest_p'], method='bonferroni')[1]
thalamus_roi_results_significant = thalamus_roi_results[(thalamus_roi_results['wilcoxon_p_corrected'] < 0.05) | (thalamus_roi_results['ttest_p_corrected'] < 0.05)]
    
# thalamus_mask_img = nib.load(thalamus_mask_fname)
# thalamus_mask_data = thalamus_mask_img.get_fdata()

# thalamus_suvs = []
# for subjidx in range(pet_data.shape[-1]):
#     subj_data = pet_data[..., subjidx]
#     subj_thalamus_data = subj_data[thalamus_mask_data >= 0.1]
#     thalamus_suvs.append({'subject': subjidx, 'mean_suv': np.mean(subj_thalamus_data), 'std_suv': np.std(subj_thalamus_data)})
    
# thalamus_suvs_df = pd.DataFrame(thalamus_suvs)

#%%
roi_of_interest = 'Pf'
atlas_mask_threshold = 0.1  # Adjust this threshold as needed

roi_files = [x for x in os.listdir(thalamic_atlas) if roi_of_interest in x and x.endswith('.nii.gz') and not x.startswith('.')]
if len(roi_files) == 0:
    raise ValueError(f'No ROI files found for {roi_of_interest} in {thalamic_atlas}')

for fidx, file in enumerate(roi_files):
    thalamus_mask_img = nib.load(os.path.join(thalamic_atlas, file))
    if fidx == 0:
        thalamus_mask_data = thalamus_mask_img.get_fdata()
    else:
        thalamus_mask_data += thalamus_mask_img.get_fdata()
        
thalamus_suvs = []
for subjidx in range(pet_data.shape[-1]):
    subj_data = pet_data[..., subjidx]
    subj_thalamus_data = subj_data[thalamus_mask_data >= atlas_mask_threshold]
    thalamus_suvs.append({'subject': subjidx, 'roi': roi_of_interest, 'mean_suv': np.max(subj_thalamus_data), 'std_suv': np.std(subj_thalamus_data)})
thalamus_suvs_df = pd.DataFrame(thalamus_suvs)

thalamus_suvs_df = thalamus_suvs_df.sort_values(by='mean_suv')
thalamus_suvs_df = thalamus_suvs_df.reset_index(drop=True)
thalamus_suvs_df = thalamus_suvs_df.reset_index(drop=False)
thalamus_suvs_df['tmp'] = 0
w, p = wilcoxon(thalamus_suvs_df['mean_suv'])
print(f'Wilcoxon test: W={w}, p={p}')
t, p = ttest_1samp(thalamus_suvs_df['mean_suv'], 0)
print(f'T-test: t={t}, p={p}')
# plt.figure()
# sns.scatterplot(data=thalamus_suvs_df, y='tmp', x='mean_suv', hue='index', s=100)
# plt.xlabel('Mean SUV')
plotting_df = thalamus_suvs_df[['index', 'mean_suv']]
plotting_df = plotting_df.rename(columns={'index': 'subject', 'mean_suv': 'final'})
# Add a small vertical jitter to the final
plotting_df['final'] = plotting_df['final'] + np.abs(np.random.normal(0, 0.02, plotting_df.shape[0]))
plotting_df['baseline'] = 0
plotting_df = pd.melt(plotting_df, id_vars='subject', value_vars=['baseline', 'final'], var_name='timepoint', value_name='mean_suv')
plt.figure()
sns.stripplot(data=plotting_df, x='timepoint', y='mean_suv', hue='subject', s=10, dodge=False, jitter=False, alpha=0.5)
sns.lineplot(data=plotting_df, x='timepoint', y='mean_suv', hue='subject', alpha=0.5)
plt.axhline(0, color='black', linestyle='--')


#%%
correlation_df = []
clinical_data['subject'] = np.arange(clinical_data.shape[0])
pet_clinical_df = pd.merge(thalamus_suvs_df, clinical_data, on='subject', how='inner')

for score in pet_clinical_df.drop(columns=['index', 'subject', 'roi', 'mean_suv', 'std_suv', 'tmp', 'study_id', 'id']).columns:
    # If there are NaNs in the clinical data, remove them
    if pet_clinical_df[score].isnull().sum() > 0:
        continue
    # Z-score the clinical data
    correlation = pearsonr((pet_clinical_df[score]), (pet_clinical_df['mean_suv']))
    correlation_df.append({'score': score, 'correlation': correlation[0], 'p-value': correlation[1]})
    plt.figure()
    sns.scatterplot(x=(pet_clinical_df[score]), y=(pet_clinical_df['mean_suv']), s=100)
    plt.xlabel(score)
    plt.ylabel('Mean SUV')
    plt.title(f'{score} vs. Mean SUV')
    plt.show()
correlation_df = pd.DataFrame(correlation_df)

# for score in clinical_data.columns[1:-1]:
#     if score == 'id' or score == 'subject':
#         continue
#     # If there are NaNs in the clinical data, remove them
#     if clinical_data[score].isnull().sum() > 0:
#         continue
#     # Z-score the clinical data
#     correlation = pearsonr(zscore(clinical_data[score]), zscore(thalamus_suvs_df['mean_suv']))
#     correlation_df.append({'score': score, 'correlation': correlation[0], 'p-value': correlation[1]})
#     plt.figure()
#     sns.scatterplot(x=zscore(clinical_data[score]), y=zscore(thalamus_suvs_df['mean_suv']), s=100)
#     plt.xlabel(score)
#     plt.ylabel('Mean SUV')
#     plt.title(f'{score} vs. Mean SUV')
#     plt.show()
# correlation_df = pd.DataFrame(correlation_df)
