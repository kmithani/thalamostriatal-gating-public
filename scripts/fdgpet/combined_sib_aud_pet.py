#%%
"""
PET FDG analysis of metabolic change after VS-DBS in SIB and AUD cohorts.

Inputs:
- Pre–post normalized FDG-PET difference images (post minus pre), MNI space.
- Clinical outcome measures for each cohort (z-scored and combined).

Outputs:
- Whole-brain one-sample t-stat map of PET change
- Thalamic-restricted t-stat map
- ROI-extracted SUV change in CM (and atlas ROIs)
- Figures relating CM change to clinical outcomes

Notes:
- Subject ordering in combined PET stack is assumed to match combined clinical dataframe.
  Please verify before running.
  
"""

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import nibabel as nib

from scipy.stats import pearsonr, spearmanr, zscore, wilcoxon, ttest_1samp, ttest_ind, mannwhitneyu
from statsmodels.stats.multitest import multipletests

# User-defined variables
sib_pet_img_fname = '/d/gmi/1/karimmithani/sib/phase1/imaging/fdgpet/analysis/electrodes_removed/excluding_first_patient/prepost_paired_final/all_pet_normalized_prepost_diff.nii.gz'
aud_pet_img_fname = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/aud_fmri/pet/analysis/all_pet_normalized_prepost_diff.nii.gz'
sib_clinical_data_fname = '/d/gmi/1/karimmithani/sib/phase1/clinical/results/percent_change.csv'
aud_clinical_data_fname = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/aud_fmri/pet/analysis/aud_pet_subjects.csv'
thalamic_atlas = '/d/gmi/1/karimmithani/utilities/thalamus_atlas_reading'
outdir = '/d/gmi/1/karimmithani/repos_for_publication/thalamostriatal_gating/test/pet'
sib_score = 'rbs_self_injurious_sub_score_percent_change'
aud_score = 'OCDS'

# Miscellaneous variables and analysis parameters
mni_template = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
template_img = nib.load(mni_template)
template_img_affine = template_img.affine
ROI_PROB_THRESHOLD = 0.10   # for probabilistic atlas masks
HEATMAP_MASK_THRESHOLD = 0.50
OUTCOME_BIN_THRESHOLD_Z = -0.5
MULTIPLE_COMPARISON_METHOD = "bonferroni"

if not os.path.exists(outdir):
    os.makedirs(outdir)

#%%
# =============================================================================
# Main
# =============================================================================

# Load and process clinical data
sib_clinical_data = pd.read_csv(sib_clinical_data_fname)
sib_clinical_data = sib_clinical_data[sib_clinical_data['study_id'] != 'ASD_DBS_001']  # First patient was excluded from PET analysis because they were unable to tolerate a pre-op scan
aud_clinical_data = pd.read_csv(aud_clinical_data_fname)

sib_clinical_data = sib_clinical_data[['study_id', sib_score]]
sib_clinical_data[sib_score] = zscore(sib_clinical_data[sib_score]) # Z-score within cohort to put on same scale as AUD scores
sib_clinical_data.rename(columns={sib_score: 'outcome_score'}, inplace=True)
aud_clinical_data = aud_clinical_data[['aud_id', aud_score]]
aud_clinical_data[aud_score] = zscore(aud_clinical_data[aud_score]) # Z-score within cohort to put on same scale as SIB scores
aud_clinical_data.rename(columns={'aud_id': 'study_id', aud_score: 'outcome_score'}, inplace=True)
# Concatenate clinical data
combined_clinical_data = pd.concat([sib_clinical_data, aud_clinical_data], ignore_index=True)
combined_clinical_data['image_index'] = np.arange(combined_clinical_data.shape[0]) # Images are in the same order as clinical data

#%% Load and aggregate data
sib_pet_img = nib.load(sib_pet_img_fname)
sib_pet_data = sib_pet_img.get_fdata()

aud_pet_img = nib.load(aud_pet_img_fname)
aud_pet_data = aud_pet_img.get_fdata()

# Combine images
combined_pet_data = np.concatenate((sib_pet_data, aud_pet_data), axis=-1)

# Save
combined_pet_img = nib.Nifti1Image(combined_pet_data, template_img_affine, template_img.header)
combined_pet_img_fname = os.path.join(outdir, 'all_pet_normalized_prepost_diff_combined.nii.gz')
nib.save(combined_pet_img, combined_pet_img_fname)

# One-sample t-test
tstat, p_val = ttest_1samp(combined_pet_data, 0, axis=-1)
# Zero out values outside the template brain
tstat[template_img.get_fdata() == 0] = 0
tstat_img = nib.Nifti1Image(tstat, template_img_affine, template_img.header)
tstat_fname = os.path.join(outdir, 'tstat_combined_pet.nii.gz')
nib.save(tstat_img, tstat_fname)

#%% Extract just thalamic data from the tstat image
aal_thalamic_mask_files = [x for x in os.listdir(thalamic_atlas) if x.endswith('.nii.gz') and not x.startswith('.') and 'Left-L.nii.gz' not in x and 'Right-L.nii.gz' not in x]
aal_thalamic_mask_data = np.zeros_like(tstat)
for f in aal_thalamic_mask_files:
    tmp = nib.load(os.path.join(thalamic_atlas, f))
    tmp_data = tmp.get_fdata()
    aal_thalamic_mask_data += tmp_data
tstat_thalamic = tstat * (aal_thalamic_mask_data > 0)
tstat_thalamic_img = nib.Nifti1Image(tstat_thalamic, template_img_affine, template_img.header)
tstat_thalamic_fname = os.path.join(outdir, 'tstat_combined_pet_thalamic.nii.gz')
nib.save(tstat_thalamic_img, tstat_thalamic_fname)

#%% Consider only specific thalamic nuclei; written this way to allow modular swapping of thalamic sub-region of interest

# Here, we focus on the central thalamus, but this can be modified by the user as desired
# Later we examine all sub-regions to contextualize CTh findings

thalamus_atlas_files = [
                        'Left-CM.nii.gz',
                        'Right-CM.nii.gz'
                        ]

thalamus_atlas_files = [os.path.join(thalamic_atlas, x) for x in thalamus_atlas_files]

for fidx, f in enumerate(thalamus_atlas_files):
    thalamus_mask_img = nib.load(f)
    if fidx == 0:
        thalamus_mask_data = thalamus_mask_img.get_fdata()
    else:
        thalamus_mask_data += thalamus_mask_img.get_fdata()
        
thalamus_roi_results = []
for subjidx in range(combined_pet_data.shape[-1]):
    subj_data = combined_pet_data[..., subjidx]
    subj_thalamus_data = subj_data[thalamus_mask_data > 0]
        
    thalamus_suvs = {
        'subject': subjidx,
        'mean_suv': np.mean(subj_thalamus_data),
        'std_suv': np.std(subj_thalamus_data)
    }
    
    thalamus_roi_results.append(thalamus_suvs)

thalamus_roi_results_df = pd.DataFrame(thalamus_roi_results)

# One-sample t-test for thalamus
tstat, p_val = ttest_1samp(thalamus_roi_results_df['mean_suv'], 0)
print(f'T-statistic for thalamus MEAN: {tstat}, p-value: {p_val}')

# Merge with clinical data
thalamus_clinical_data = pd.merge(combined_clinical_data, thalamus_roi_results_df, left_on='image_index', right_on='subject', how='left')
# Binarize as well into high and low responders (all subjects from both cohorts exhibited some benefit, but to varying degrees)
thalamus_clinical_data['outcome_binarized'] = thalamus_clinical_data['outcome_score'].apply(lambda x: 1 if x > -0.5 else 0)

# And plot
plt.figure(figsize=(8, 6), dpi=150)
sns.regplot(x='outcome_score', y='mean_suv', data=thalamus_clinical_data, 
            scatter_kws={'s': 50, 'alpha': 0.7}, 
            line_kws={'lw': 2, 'alpha': 0.7})
plt.xlabel('Outcome Score (Z-scored)')
plt.ylabel('Thalamus SUV (mean)')
plt.title('Thalamus SUV vs Outcome Score')
# Add labels for each point
for i, row in thalamus_clinical_data.iterrows():
    plt.text(row['outcome_score'], row['mean_suv'], row['study_id'], fontsize=8, ha='right', va='bottom')
plt.axhline(0, color='black', linestyle='--')

# Plot change in SUV
plotting_df = thalamus_clinical_data.copy()
plotting_df['baseline'] = 0
# plotting_df['mean_suv'] = -plotting_df['mean_suv']
plotting_df = plotting_df[['subject', 'baseline', 'mean_suv']]
plotting_df = plotting_df.sort_values(by='mean_suv', ascending=False)
plotting_df['hue_order'] = np.arange(plotting_df.shape[0])
plotting_df = pd.melt(plotting_df, id_vars=['subject', 'hue_order'], value_vars=['baseline', 'mean_suv'], var_name='timepoint', value_name='mean_suv')
plt.figure(figsize=(4, 6), dpi=150)
sns.stripplot(data=plotting_df, x='timepoint', y='mean_suv', hue='hue_order', s=10, dodge=False, jitter=False, alpha=0.5, palette='Blues_r', linewidth=1, edgecolor='black')
sns.lineplot(data=plotting_df, x='timepoint', y='mean_suv', hue='hue_order', alpha=0.5, legend=False, palette='Blues_r')
plt.axhline(0, color='black', linestyle='--')
plt.xlabel('Timepoint')
plt.ylabel('Mean SUV')
plt.legend().remove()
sns.despine()
plt.ylim(-0.1, 0.7)
plt.show()

#%% Consider all thalamic nuclei
thalamus_masks_to_extract = [os.path.join(thalamic_atlas, x) for x in os.listdir(thalamic_atlas) if x.endswith('.nii.gz') and not x.startswith('.') and 'Left-L.nii.gz' not in x and 'Right-L.nii.gz' not in x and 'CM_combined.nii.gz' not in x and 'bin' not in x]

thalamus_rois_aggregated = []
for roi_of_interest in thalamus_masks_to_extract:
    roi_base = os.path.basename(roi_of_interest).split('.')[0]
    print(f'Processing ROI: {roi_base}')
    
    thalamus_mask_img = nib.load(roi_of_interest)
    thalamus_mask_data = thalamus_mask_img.get_fdata()
    
    if np.max(thalamus_mask_data) < 0.1:
        print(f'Skipping {roi_base} as max value is less than threshold')
        continue
    
    thalamus_suvs = []
    for subjidx in range(combined_pet_data.shape[-1]):
        subj_data = combined_pet_data[..., subjidx]
        subj_thalamus_data = subj_data[thalamus_mask_data >= 0.1]
        thalamus_suvs.append({'subject': subjidx, 'roi': roi_base, 'mean_suv': np.max(subj_thalamus_data), 'std_suv': np.std(subj_thalamus_data)})
    
    thalamus_suvs_df = pd.DataFrame(thalamus_suvs)
    
    thalamus_rois_aggregated.append(thalamus_suvs_df)

# Concatenate all ROI dataframes into a single dataframe
thalamus_rois_aggregated = pd.concat(thalamus_rois_aggregated, ignore_index=True)

# Test each for significance
thalamus_rois_aggregated_nolaterality = thalamus_rois_aggregated.copy()
thalamus_rois_aggregated_nolaterality['roi'] = thalamus_rois_aggregated_nolaterality['roi'].apply(lambda x: x.split('-')[1])  # Remove the laterality part of the ROI name
thalamus_rois_aggregated_nolaterality = thalamus_rois_aggregated_nolaterality.groupby(['roi', 'subject']).agg({'mean_suv': 'mean', 'std_suv': 'std'}).reset_index()
thalamus_sig_df = []
for roi in thalamus_rois_aggregated_nolaterality['roi'].unique():
    roi_data = thalamus_rois_aggregated_nolaterality[thalamus_rois_aggregated_nolaterality['roi'] == roi]

    if roi_data['mean_suv'].abs().sum() == 0:
        print(f'Skipping {roi} as all mean SUV values are 0')
        continue
    
    w, p = wilcoxon(roi_data['mean_suv'])
    t, p_ttest = ttest_1samp(roi_data['mean_suv'], 0)
    
    thalamus_sig_df.append({
        'roi': roi,
        'wilcoxon_w': w,
        'wilcoxon_p': p,
        'ttest_t': t,
        'ttest_p': p_ttest
    })
thalamus_sig_df = pd.DataFrame(thalamus_sig_df)
thalamus_sig_df['wilcoxon_p_corrected'] = multipletests(thalamus_sig_df['wilcoxon_p'], method=MULTIPLE_COMPARISON_METHOD)[1]
thalamus_sig_df['ttest_p_corrected'] = multipletests(thalamus_sig_df['ttest_p'], method=MULTIPLE_COMPARISON_METHOD)[1]

#%% Publication quality figures

plotting_df = thalamus_clinical_data.copy()
plotting_df['outcome_binarized'] = plotting_df['outcome_binarized'].replace({0: 'Low Response', 1: 'High Response'})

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

# plt.figure(figsize=(8,14), dpi=300)
plt.figure(figsize=(12,10), dpi=300)
sns.stripplot(data=plotting_df, x='outcome_binarized', y='mean_suv', hue='outcome_binarized', jitter=False, dodge=False, s=25, edgecolor='black', linewidth=1, alpha=0.8)
sns.boxplot(data=plotting_df, x='outcome_binarized', y='mean_suv', color='white', showfliers=False, linewidth=2)
plt.axhline(y=0, linestyle='--', color='k')
plt.xlabel('')
plt.ylabel('Change in CM SUV')
sns.despine()
plt.ylim(-0.1, 0.7)
plt.show()

w, p = wilcoxon(thalamus_clinical_data[thalamus_clinical_data['outcome_binarized'] == 1]['mean_suv'])
print(f'Wilcoxon test for outcome high response: W={w}, p={p}')
t, p = ttest_1samp(thalamus_clinical_data[thalamus_clinical_data['outcome_binarized'] == 0]['mean_suv'], 0)
print(f'T-test for outcome low response: t={t}, p={p}')
u, p = mannwhitneyu(thalamus_clinical_data[thalamus_clinical_data['outcome_binarized'] == 1]['mean_suv'],
                     thalamus_clinical_data[thalamus_clinical_data['outcome_binarized'] == 0]['mean_suv'])
print(f'Mann-Whitney U test between high and low response: U={u}, p={p}')

# Plot change in SUV
plotting_df = thalamus_clinical_data.copy()
plotting_df['baseline'] = 0
# plotting_df['mean_suv'] = -plotting_df['mean_suv']
plotting_df = plotting_df[['subject', 'baseline', 'mean_suv']]
plotting_df = plotting_df.sort_values(by='mean_suv', ascending=False)
plotting_df['hue_order'] = np.arange(plotting_df.shape[0])
plotting_df = pd.melt(plotting_df, id_vars=['subject', 'hue_order'], value_vars=['baseline', 'mean_suv'], var_name='timepoint', value_name='mean_suv')
plotting_df['timepoint'] = plotting_df['timepoint'].replace({'baseline': 'Pre', 'mean_suv': 'Post'})
plt.figure(figsize=(12, 10), dpi=300)
sns.stripplot(data=plotting_df, x='timepoint', y='mean_suv', hue='hue_order', s=25, dodge=False, jitter=False, alpha=0.9, palette='Blues_r', linewidth=1, edgecolor='black')
sns.lineplot(data=plotting_df, x='timepoint', y='mean_suv', hue='hue_order', alpha=0.5, legend=False, palette='Blues_r')
plt.axhline(0, color='black', linestyle='--')
plt.xlabel('Timepoint')
plt.ylabel('Reduction in SUV')
plt.legend().remove()
sns.despine()
plt.ylim(-0.1, 0.7)
plt.show()
