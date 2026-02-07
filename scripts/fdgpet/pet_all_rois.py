#%%
####################################################################################################
# Examine ROI-wise changes in PET SUV across all AAL ROIs
#
#
# Karim Mithani
# June 2025
####################################################################################################

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import nibabel as nib

from scipy.stats import pearsonr, spearmanr, zscore, wilcoxon, ttest_1samp, ttest_ind, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from tqdm import tqdm

# User-defined variables
sib_pet_img_fname = '/d/gmi/1/karimmithani/sib/phase1/imaging/fdgpet/analysis/electrodes_removed/excluding_first_patient/prepost_paired_final/all_pet_normalized_prepost_diff.nii.gz'
aud_pet_img_fname = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/aud_fmri/pet/analysis/all_pet_normalized_prepost_diff.nii.gz'
sib_clinical_data_fname = '/d/gmi/1/karimmithani/sib/phase1/clinical/results/percent_change.csv'
aud_clinical_data_fname = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/aud_fmri/pet/analysis/aud_pet_subjects.csv'
# thalamic_atlas = '/d/gmi/1/karimmithani/utilities/thalamus_atlas_reading'
aal_atlas = '/d/gmi/1/karimmithani/utilities/aal/aal_parcellated_1mm'
# aal_atlas = '/d/gmi/1/karimmithani/utilities/aal_v3/aal_v3_parcellated'
outdir = '/d/gmi/1/karimmithani/thalamostriatal_network/analysis/pet_all_rois'
sib_score = 'rbs_self_injurious_sub_score_percent_change' # rbs_overall_score_percent_change, rbs_self_injurious_sub_score_percent_change, abc_total_score_percent_change
aud_score = 'OCDS' # 'BAI', 'ADS', 'AUD', 'ACQ_Total', 'TLFB_4wk', 'OCDS'
# atlas_mask_threshold = 0

mni_template = '/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz'
template_img = nib.load(mni_template)
template_img_affine = template_img.affine

if not os.path.exists(outdir):
    os.makedirs(outdir)


####################################################################################################
# Functions
####################################################################################################


def plot_3d_brain_inflated(plotting_df, outdir, prefix, weight_label='weight', symmetric_cmap=True, cmap='RdBu_r', threshold=0.01, vmax=None):
    '''
    Plot an inflated or skeletonized 3D brain using AAL regions and weights
    
    Parameters
    ----------
    plotting_df : pd.DataFrame
        DataFrame containing the following columns:
            - aal_region: AAL region name
            - weight: The weight to plot
            - loading_zscore: Weight of the connection between the two contacts
    subj_outdir : str
        Output directory for the plots
    prefix : str
        Prefix for the output files
        
    Returns
    -------
    None
    
    '''
    
    import nibabel as nib
    from nilearn import datasets, plotting
    from nilearn.surface import vol_to_surf
    
    roi_names = plotting_df['aal_region']
    
    weights = plotting_df[weight_label].values
    
    # roi_names = [roi.split('_2')[0] + r oi.split('2')[-1] if '_2_' in roi else roi for roi in roi_names]

    # Load the atlas image
    # atlas = nib.load('/d/gmi/1/karimmithani/utilities/aal_v3/AAL3v1_1mm.nii.gz')
    atlas = nib.load('/d/gmi/1/karimmithani/utilities/aal/ROI_MNI_V4_1mm.nii.gz')
    # atlas_labels = pd.read_csv('/d/gmi/1/karimmithani/utilities/aal_v3/AAL3v1_1mm.nii.txt', sep=' ', header=None)
    atlas_labels = pd.read_csv('/d/gmi/1/karimmithani/utilities/aal/aal_labels.csv', sep=',')
    atlas_labels = atlas_labels.rename(columns={'Gray-level': 'indices', 'Label': 'labels'})
    atlas_labels.rename(columns={2: 'indices', 1: 'labels'}, inplace=True)
    # atlas_labels = atlas_labels.drop(0, axis=1)
    atlas_data = atlas.get_fdata()

    # Find specific ROIs in the atlas
    # roi_indices = np.array([atlas_labels['indices'][atlas_labels['labels'].index(name)] for name in roi_names], dtype=int)
    roi_indices = [atlas_labels.loc[atlas_labels['labels'] == roi, 'indices'].values for roi in roi_names]

    # Set the values of atlas data not in the roi_indices array to 0
    for val in np.unique((atlas_data)):
        if val not in roi_indices:
            atlas_data[atlas_data == val] = 0

    for ri, roi_index in enumerate(roi_indices):
        if len(roi_index) == 0:
            continue
        aal_label = atlas_labels.loc[atlas_labels['indices'].values == roi_index, 'labels'].values[0]
        value = weights[ri]
        atlas_data[atlas_data == int(roi_index)] = value

    # # Assign a common vmax for all the plots
    # vmax = np.max(np.abs(loadings))

    new_atlas = nib.Nifti1Image(atlas_data, atlas.affine, atlas.header)
    big_fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    big_texture = vol_to_surf(new_atlas, big_fsaverage.white_right)
    # big_texture = np.round(big_texture)
    plot = plotting.view_surf(big_fsaverage.white_right, big_texture, cmap=cmap, bg_map=big_fsaverage.sulc_right, threshold=threshold, symmetric_cmap=symmetric_cmap, vmax=vmax)
    plot.save_as_html(os.path.join(outdir, f'{prefix}_right.html'))

    new_atlas = nib.Nifti1Image(atlas_data, atlas.affine, atlas.header)
    big_fsaverage = datasets.fetch_surf_fsaverage('fsaverage')
    big_texture = vol_to_surf(new_atlas, big_fsaverage.white_left)
    # big_texture = np.round(big_texture)
    plot = plotting.view_surf(big_fsaverage.white_left, big_texture, cmap=cmap, bg_map=big_fsaverage.sulc_left, threshold=threshold, symmetric_cmap=symmetric_cmap, vmax=vmax)
    plot.save_as_html(os.path.join(outdir, f'{prefix}_left.html'))

#%%
####################################################################################################
# Main
####################################################################################################

#%% Load and process clinical data
sib_clinical_data = pd.read_csv(sib_clinical_data_fname)
sib_clinical_data = sib_clinical_data[sib_clinical_data['study_id'] != 'ASD_DBS_001']  # First patient was excluded from PET analysis
aud_clinical_data = pd.read_csv(aud_clinical_data_fname)

sib_clinical_data = sib_clinical_data[['study_id', sib_score]]
sib_clinical_data[sib_score] = zscore(sib_clinical_data[sib_score])
sib_clinical_data.rename(columns={sib_score: 'outcome_score'}, inplace=True)
aud_clinical_data = aud_clinical_data[['aud_id', aud_score]]
aud_clinical_data[aud_score] = zscore(aud_clinical_data[aud_score])
aud_clinical_data.rename(columns={'aud_id': 'study_id', aud_score: 'outcome_score'}, inplace=True)
# Concatenate clinical data
combined_clinical_data = pd.concat([sib_clinical_data, aud_clinical_data], ignore_index=True)
combined_clinical_data['image_index'] = np.arange(combined_clinical_data.shape[0]) # Assuming images are in the same order as clinical data, which they should be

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
# pval_img = nib.Nifti1Image(p_val, template_img_affine, template_img.header)
tstat_fname = os.path.join(outdir, 'tstat_combined_pet.nii.gz')
# pval_fname = os.path.join(outdir, 'pval_combined_pet.nii.gz')
nib.save(tstat_img, tstat_fname)
# nib.save(pval_img, pval_fname)

#%% Loop through all AAL ROIs and aggregate SUVs

aal_rois = [x for x in os.listdir(aal_atlas) if x.endswith('.nii.gz') and not x.startswith('.')]
aal_suvs = []
for roi in tqdm(aal_rois):
    roi_img_fname = os.path.join(aal_atlas, roi)
    roi_img = nib.load(roi_img_fname)
    roi_data = roi_img.get_fdata()
    roi_base = roi.split('.')[0].split('aal_')[1]
    roi_mask = roi_data > 0
    roi_specific_df = []
    for subjidx in range(combined_pet_data.shape[-1]):
        subj_data = combined_pet_data[..., subjidx]
        subj_roi_data = subj_data[roi_mask]
        aal_suvs.append({
            'subject': subjidx,
            'roi': roi_base,
            'mean_suv': np.mean(subj_roi_data),
            'std_suv': np.std(subj_roi_data),
            'max_suv': np.max(np.abs(subj_roi_data)) * np.sign(subj_roi_data[np.argmax(np.abs(subj_roi_data))])
        })
aal_suvs_df = pd.DataFrame(aal_suvs)

#%%
aal_suvs_tstats = []
for roi in aal_suvs_df['roi'].unique():
    roi_data = aal_suvs_df[aal_suvs_df['roi'] == roi]
    tstat_mean, pval_mean = ttest_1samp(roi_data['mean_suv'], 0)
    tstat_mean_max, pval_max = ttest_1samp(roi_data['max_suv'], 0)
    aal_suvs_tstats.append({
        'roi': roi,
        'mean_suv': np.mean(roi_data['mean_suv']),
        'tstat_mean_suv': tstat_mean,
        'pval_mean_suv': pval_mean,
        'tstat_max_suv': tstat_mean_max,
        'pval_max_suv': pval_max
    })
aal_suvs_tstats = pd.DataFrame(aal_suvs_tstats)

#%% Also try averaging between hemispheres and re-calculating t-stats
aal_suvs_df_avg = aal_suvs_df.copy()
aal_suvs_df_avg['roi'] = aal_suvs_df_avg['roi'].apply(lambda x: x.replace('_L', '').replace('_R', ''))
aal_suvs_df_avg = aal_suvs_df_avg.groupby(['subject', 'roi']).mean().reset_index()

aal_suvs_tstats_avg = []
for roi in aal_suvs_df_avg['roi'].unique():
    roi_data = aal_suvs_df_avg[aal_suvs_df_avg['roi'] == roi]
    tstat_mean, pval_mean = ttest_1samp(roi_data['mean_suv'], 0)
    tstat_mean_max, pval_max = ttest_1samp(roi_data['max_suv'], 0)
    aal_suvs_tstats_avg.append({
        'roi': roi,
        'mean_suv': np.mean(roi_data['mean_suv']),
        'tstat_mean_suv': tstat_mean,
        'pval_mean_suv': pval_mean,
        'tstat_max_suv': tstat_mean_max,
        'pval_max_suv': pval_max
    })
aal_suvs_tstats_avg = pd.DataFrame(aal_suvs_tstats_avg)

#%% Plot on 3D brain
stat_to_plot = 'mean'

aal_suvs_tstats_sig = aal_suvs_tstats[aal_suvs_tstats[f'pval_{stat_to_plot}_suv'] < 0.05]
plot_3d_brain_inflated(aal_suvs_tstats_sig.rename(columns={'roi': 'aal_region', f'tstat_{stat_to_plot}_suv': 'weight'}), outdir, f'aal_{stat_to_plot}_suv_tstat', weight_label='weight', symmetric_cmap=False, cmap='Blues', threshold=0.1, vmax=None)

aal_suvs_tstats_avg_sig = aal_suvs_tstats_avg[aal_suvs_tstats_avg[f'pval_{stat_to_plot}_suv'] < 0.05]
# Left project for plotting
aal_suvs_tstats_avg_sig['roi'] = aal_suvs_tstats_avg_sig['roi'].apply(lambda x: x + '_L' if not x.endswith(('_L', '_R')) else x)
plot_3d_brain_inflated(aal_suvs_tstats_avg_sig.rename(columns={'roi': 'aal_region', f'tstat_{stat_to_plot}_suv': 'weight'}), outdir, f'aal_avg_{stat_to_plot}_suv_tstat', weight_label='weight', symmetric_cmap=False, cmap='Blues', threshold=0.1, vmax=None)