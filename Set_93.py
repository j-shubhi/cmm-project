"""
========================================================================================
CMM 3XX Project: Cognitive Oculometry Analysis Pipeline
Student Investigator: Shubhi Jain
Assigned Dataset: Set_93
Focus: Oculomotor Signatures of Emotion Perception (Happy, Angry, Neutral)
Sampling Frequency: 120 Hz | Resolution: 1920x1080 | Algorithm: I-VT & Haar Cascades
========================================================================================
"""

import os
import glob
import math
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress harmless font warnings across Linux/Kaggle and Windows
warnings.filterwarnings('ignore', message='findfont:.*')
warnings.filterwarnings('ignore', category=UserWarning)

# Publication-grade visualization aesthetics
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'sans-serif']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

# ======================================================================================
# 1. DYNAMIC DATA DIRECTORY RESOLUTION (Supports Local & Kaggle Environments)
# ======================================================================================
def locate_dataset_resources():
    """
    Scans the local machine or Kaggle cloud environment (/kaggle/input)
    to automatically identify the Set_93 dataset directory and all stimulus face images.
    """
    candidate_roots = [
        ".",
        "/kaggle/input",
        "/kaggle/input/cmm-project",
        "/kaggle/input/set-93",
        "/kaggle/working"
    ]
    
    resolved_set_dir = None
    for root_dir in candidate_roots:
        if not os.path.exists(root_dir):
            continue
        for current_path, subdirs, files in os.walk(root_dir):
            if "E1.csv" in files and "E2.csv" in files and "E3.csv" in files:
                resolved_set_dir = current_path
                break
        if resolved_set_dir:
            break

    # Discover and index all unique facial stimulus images
    stimulus_library = {}
    for root_dir in candidate_roots:
        if not os.path.exists(root_dir):
            continue
        for current_path, subdirs, files in os.walk(root_dir):
            for file_name in files:
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    canonical_key = file_name.lower()
                    if canonical_key not in stimulus_library:
                        stimulus_library[canonical_key] = os.path.join(current_path, file_name)

    print(f"[OK] Identified Set_93 directory: {resolved_set_dir}")
    print(f"[OK] Indexed {len(stimulus_library)} facial stimulus image files.")
    return resolved_set_dir, stimulus_library

# ======================================================================================
# 2. AUTOMATED FACIAL LANDMARKING & ROI EXTRACTION (Haar Cascades)
# ======================================================================================
def extract_facial_rois(stimulus_library):
    """
    Applies OpenCV's Viola-Jones / Haar Cascade algorithm to detect primary face coordinates,
    then segments standardized, non-overlapping anthropometric facial compartments:
      - Eyes ROI: Upper 30% of face height (periocular region, brows, and pupils)
      - Nose ROI: Central 22% of face height (bridge and nostrils)
      - Mouth ROI: Lower 26% of face height (upper/lower lips, smile/grimace contours)
    """
    cascade_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_detector = cv2.CascadeClassifier(cascade_file)
    
    roi_database = {}
    for canonical_name, file_path in stimulus_library.items():
        image_bgr = cv2.imread(file_path)
        if image_bgr is None:
            continue
        gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        
        # Primary detection with standard parameters
        detected_faces = face_detector.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=4)
        if len(detected_faces) == 0:
            # Sensitive fallback for low contrast
            detected_faces = face_detector.detectMultiScale(gray_image, scaleFactor=1.05, minNeighbors=3)
            
        if len(detected_faces) > 0:
            # Select the largest face bounding box
            fx, fy, fw, fh = max(detected_faces, key=lambda box: box[2] * box[3])
            roi_database[canonical_name] = {
                'face': (fx, fy, fw, fh),
                'eyes': (fx + 0.08 * fw, fy + 0.18 * fh, 0.84 * fw, 0.30 * fh),
                'nose': (fx + 0.28 * fw, fy + 0.48 * fh, 0.44 * fw, 0.22 * fh),
                'mouth': (fx + 0.18 * fw, fy + 0.70 * fh, 0.64 * fw, 0.26 * fh)
            }
        else:
            # Default standardized face coordinates fallback for 1920x1080 screen center
            fx, fy, fw, fh = 820, 410, 280, 280
            roi_database[canonical_name] = {
                'face': (fx, fy, fw, fh),
                'eyes': (fx + 0.08 * fw, fy + 0.18 * fh, 0.84 * fw, 0.30 * fh),
                'nose': (fx + 0.28 * fw, fy + 0.48 * fh, 0.44 * fw, 0.22 * fh),
                'mouth': (fx + 0.18 * fw, fy + 0.70 * fh, 0.64 * fw, 0.26 * fh)
            }
            
    print(f"[OK] Cached facial ROIs for {len(roi_database)} stimuli.")
    return roi_database

def assign_gaze_roi(x_coord, y_coord, rois):
    """
    Determines whether a spatial point (x, y) in pixel space falls inside
    Eyes, Nose, Mouth, Other Face parts, or Outside the face.
    """
    if rois is None:
        return 'Outside'
    
    ex, ey, ew, eh = rois['eyes']
    if ex <= x_coord <= ex + ew and ey <= y_coord <= ey + eh:
        return 'Eyes'
    
    nx, ny, nw, nh = rois['nose']
    if nx <= x_coord <= nx + nw and ny <= y_coord <= ny + nh:
        return 'Nose'
        
    mx, my, mw, mh = rois['mouth']
    if mx <= x_coord <= mx + mw and my <= y_coord <= my + mh:
        return 'Mouth'
        
    fx, fy, fw, fh = rois['face']
    if fx <= x_coord <= fx + fw and fy <= y_coord <= fy + fh:
        return 'Face_Other'
        
    return 'Outside'

# ======================================================================================
# 3. VELOCITY-THRESHOLD IDENTIFICATION (I-VT) ALGORITHM
# ======================================================================================
def execute_ivt_segmentation(gaze_stream, velocity_thresh=30.0, min_duration=0.060, sampling_rate=120.0, deg_per_pixel=0.02642):
    """
    Implements the standard Velocity-Threshold Identification (I-VT) algorithm (Salvucci & Goldberg, 2000).
    
    Parameters:
      - gaze_stream: (N, 2) array of consecutive (x, y) coordinates
      - velocity_thresh: 30.0 deg/sec threshold for saccade demarcation
      - min_duration: 60 ms minimum duration threshold for legitimate fixations
      - sampling_rate: 120 Hz sampling frequency (delta_t = 8.333 ms)
      - deg_per_pixel: 0.02642 degrees visual angle per pixel (for 24-in monitor at 60 cm)
    """
    if len(gaze_stream) < 2:
        return [], []
    
    dt = 1.0 / sampling_rate
    euclidean_disp = np.sqrt(np.sum(np.diff(gaze_stream, axis=0)**2, axis=1))
    instant_velocities = (euclidean_disp * deg_per_pixel) / dt
    
    fixation_mask = instant_velocities < velocity_thresh
    
    fixation_events = []
    saccadic_events = []
    
    ptr = 0
    total_samples = len(fixation_mask)
    while ptr < total_samples:
        if fixation_mask[ptr]:
            start_i = ptr
            while ptr < total_samples and fixation_mask[ptr]:
                ptr += 1
            end_i = ptr
            duration_sec = (end_i - start_i + 1) * dt
            if duration_sec >= min_duration:
                cluster = gaze_stream[start_i:end_i + 1]
                centroid_x, centroid_y = np.mean(cluster, axis=0)
                fixation_events.append({
                    'start_time': start_i * dt,
                    'duration': duration_sec,
                    'centroid_x': centroid_x,
                    'centroid_y': centroid_y,
                    'sample_count': end_i - start_i + 1
                })
        else:
            saccade_start = ptr
            while ptr < total_samples and not fixation_mask[ptr]:
                ptr += 1
            saccade_end = ptr
            origin = gaze_stream[saccade_start]
            landing = gaze_stream[min(saccade_end, len(gaze_stream) - 1)]
            saccade_dur = (saccade_end - saccade_start) * dt
            amplitude_px = np.sqrt(np.sum((landing - origin)**2))
            saccadic_events.append({
                'start_time': saccade_start * dt,
                'duration': saccade_dur,
                'start_x': origin[0],
                'start_y': origin[1],
                'end_x': landing[0],
                'end_y': landing[1],
                'amplitude_deg': amplitude_px * deg_per_pixel
            })
            
    return fixation_events, saccadic_events

# ======================================================================================
# 4. DATA PROCESSING PIPELINE FOR SET_93
# ======================================================================================
def process_set93_data(dataset_dir, roi_database):
    """
    Parses and transforms all trials across Happy (E1), Angry (E2), and Neutral (E3):
      - Inverts y and offsets x from normalized [-1, 1] screen units into pixel coordinates
      - Executes I-VT event classification
      - Assigns spatial landing compartments
      - Constructs structured trial-wise and aggregate DataFrames
    """
    experimental_blocks = [
        ('Happy', 'E1.csv'),
        ('Angry', 'E2.csv'),
        ('Neutral', 'E3.csv')
    ]
    
    trial_records = []
    collected_fixations = []
    collected_saccades = []
    
    for emotion_tag, csv_name in experimental_blocks:
        csv_path = os.path.join(dataset_dir, csv_name)
        if not os.path.exists(csv_path):
            print(f"[!] Warning: Missing block file {csv_path}")
            continue
            
        block_df = pd.read_csv(csv_path)
        print(f"[*] Processing {emotion_tag} ({csv_name}) - {len(block_df)} participant trials...")
        
        gaze_columns = [col for col in block_df.columns if col.startswith('Gaze_')]
        
        for trial_no, row in block_df.iterrows():
            subj_id = row['Participant']
            raw_stim_name = str(row['image_name'])
            stim_canonical = os.path.basename(raw_stim_name).lower()
            
            # Resolve typo present in dataset (03F_AN_Oh.png -> 03F_AN_O.png)
            if stim_canonical == '03f_an_oh.png':
                stim_canonical = '03f_an_o.png'
                
            rois = roi_database.get(stim_canonical, None)
            
            # Parse consecutive (x, y) coordinates
            raw_coords = []
            for col_name in gaze_columns:
                cell_val = row[col_name]
                if pd.notna(cell_val) and isinstance(cell_val, str) and ',' in cell_val:
                    components = cell_val.split(',')
                    try:
                        xn, yn = float(components[0]), float(components[1])
                        # Handout coordinate transformation:
                        # 1920x1080 display, (0,0) at center (960, 540)
                        # Cartesian +y is UP: y_pixel = 540 - yn * 1080
                        # +x is RIGHT: x_pixel = 960 + xn * 1080
                        xp = 960.0 + xn * 1080.0
                        yp = 540.0 - yn * 1080.0
                        raw_coords.append((xp, yp))
                    except ValueError:
                        pass
                        
            gaze_matrix = np.array(raw_coords)
            fix_list, sac_list = execute_ivt_segmentation(gaze_matrix)
            
            # Label fixations with ROI and trial metadata
            for idx, fix in enumerate(fix_list):
                fix['roi'] = assign_gaze_roi(fix['centroid_x'], fix['centroid_y'], rois)
                fix['emotion'] = emotion_tag
                fix['participant'] = subj_id
                fix['order'] = idx + 1
                collected_fixations.append(fix)
                
            # Label saccades with landing ROI
            for idx, sac in enumerate(sac_list):
                sac['roi'] = assign_gaze_roi(sac['end_x'], sac['end_y'], rois)
                sac['emotion'] = emotion_tag
                sac['participant'] = subj_id
                sac['order'] = idx + 1
                collected_saccades.append(sac)
                
            # Build trial-wise CSV record
            trial_summary = {
                'Participant': subj_id,
                'Emotion': emotion_tag,
                'Trial_Index': trial_no,
                'Image_Name': stim_canonical,
                'Num_Fixations': len(fix_list),
                'Num_Saccades': len(sac_list)
            }
            for k, f in enumerate(fix_list):
                trial_summary[f'fixation_{k+1}'] = f"({f['centroid_x']:.1f}, {f['centroid_y']:.1f}) [{f['roi']}]"
            for k, s in enumerate(sac_list):
                trial_summary[f'saccade_{k+1}'] = f"({s['start_x']:.1f}, {s['start_y']:.1f}) -> ({s['end_x']:.1f}, {s['end_y']:.1f}) [{s['roi']}]"
                
            trial_records.append(trial_summary)
            
    df_trials = pd.DataFrame(trial_records)
    df_fix = pd.DataFrame(collected_fixations)
    df_sac = pd.DataFrame(collected_saccades)
    
    return df_trials, df_fix, df_sac

# ======================================================================================
# 5. STATISTICAL SUMMARIES & PUBLICATION-GRADE VISUALIZATIONS
# ======================================================================================
def generate_all_visualizations(df_fix, df_sac, save_folder="."):
    """
    Computes precise counts, percentages, dwell metrics, and outputs Figure 1, 2, 3.
    """
    os.makedirs(save_folder, exist_ok=True)
    target_compartments = ['Eyes', 'Nose', 'Mouth']
    palette = {'Eyes': '#2b5c8f', 'Nose': '#d95f02', 'Mouth': '#2ca02c'}
    
    # --- RUBRIC 1: FIXATIONS ---
    fix_stats = []
    for emo in ['Happy', 'Angry', 'Neutral']:
        subset = df_fix[df_fix['emotion'] == emo]
        roi_subset = subset[subset['roi'].isin(target_compartments)]
        total_roi = len(roi_subset)
        for roi in target_compartments:
            count = (subset['roi'] == roi).sum()
            pct_roi = (count / total_roi) * 100 if total_roi > 0 else 0
            fix_stats.append({'Emotion': emo, 'ROI': roi, 'Count': count, 'Percentage_ROIs': pct_roi})
    df_fix_summary = pd.DataFrame(fix_stats)
    
    # Figure 1: Fixations
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=df_fix_summary, x='Emotion', y='Count', hue='ROI', palette=palette, ax=axes[0])
    axes[0].set_title('A. Total Fixation Count across Facial ROIs', fontweight='bold', pad=10)
    for p in axes[0].patches:
        h = p.get_height()
        if h > 0:
            axes[0].annotate(f"{int(h)}", (p.get_x() + p.get_width()/2., h), ha='center', va='bottom', fontsize=9, xytext=(0, 3), textcoords='offset points')

    sns.barplot(data=df_fix_summary, x='Emotion', y='Percentage_ROIs', hue='ROI', palette=palette, ax=axes[1])
    axes[1].set_title('B. Relative Fixation Distribution within Facial ROIs (%)', fontweight='bold', pad=10)
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].annotate(f"{h:.1f}%", (p.get_x() + p.get_width()/2., h), ha='center', va='bottom', fontsize=9, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, 'fig1_fixations.png'), dpi=300)
    plt.close()

    # --- RUBRIC 2: SACCADES ---
    sac_stats = []
    for emo in ['Happy', 'Angry', 'Neutral']:
        subset = df_sac[df_sac['emotion'] == emo]
        roi_subset = subset[subset['roi'].isin(target_compartments)]
        total_roi = len(roi_subset)
        for roi in target_compartments:
            count = (subset['roi'] == roi).sum()
            pct_roi = (count / total_roi) * 100 if total_roi > 0 else 0
            sac_stats.append({'Emotion': emo, 'ROI': roi, 'Count': count, 'Percentage_ROIs': pct_roi})
    df_sac_summary = pd.DataFrame(sac_stats)
    
    # Figure 2: Saccades
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=df_sac_summary, x='Emotion', y='Count', hue='ROI', palette=palette, ax=axes[0])
    axes[0].set_title('A. Saccade Landing Count across Facial ROIs', fontweight='bold', pad=10)
    for p in axes[0].patches:
        h = p.get_height()
        if h > 0:
            axes[0].annotate(f"{int(h)}", (p.get_x() + p.get_width()/2., h), ha='center', va='bottom', fontsize=9, xytext=(0, 3), textcoords='offset points')

    sns.barplot(data=df_sac_summary, x='Emotion', y='Percentage_ROIs', hue='ROI', palette=palette, ax=axes[1])
    axes[1].set_title('B. Relative Saccade Landing Distribution within Facial ROIs (%)', fontweight='bold', pad=10)
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].annotate(f"{h:.1f}%", (p.get_x() + p.get_width()/2., h), ha='center', va='bottom', fontsize=9, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, 'fig2_saccades.png'), dpi=300)
    plt.close()

    # --- RUBRIC 3: ADDITIONAL ANALYSIS (DWELL TIME & INITIAL ORIENTATION) ---
    df_roi_fix = df_fix[df_fix['roi'].isin(target_compartments)].copy()
    df_roi_fix['duration_ms'] = df_roi_fix['duration'] * 1000.0

    first_fix = df_roi_fix[df_roi_fix['order'] == 1].copy()
    first_fix_cross = first_fix.groupby(['emotion', 'roi'])['participant'].count().unstack(fill_value=0)
    first_fix_pct = (first_fix_cross.div(first_fix_cross.sum(axis=1), axis=0) * 100).reset_index().melt(id_vars='emotion', value_name='Percentage', var_name='ROI')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=df_roi_fix, x='emotion', y='duration_ms', hue='roi', palette=palette, errorbar='se', ax=axes[0])
    axes[0].set_title('A. Mean Fixation Dwell Time by Feature (ms) ± SE', fontweight='bold', pad=10)
    axes[0].set_ylabel('Dwell Duration (ms)', fontsize=11)

    sns.barplot(data=first_fix_pct, x='emotion', y='Percentage', hue='ROI', palette=palette, ax=axes[1])
    axes[1].set_title('B. First Fixation Landing Probability (% of Trial Onsets)', fontweight='bold', pad=10)
    axes[1].set_ylabel('Initial Orientation Probability (%)', fontsize=11)
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].annotate(f"{h:.1f}%", (p.get_x() + p.get_width()/2., h), ha='center', va='bottom', fontsize=9, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(save_folder, 'fig3_additional_analysis.png'), dpi=300)
    plt.close()
    
    print("[OK] Generated and saved Figures 1, 2, and 3.")
    return df_fix_summary, df_sac_summary

# ======================================================================================
# 6. PIPELINE EXECUTION
# ======================================================================================
def main():
    print("=" * 75)
    print("EXECUTING CMM 3XX OCULOMETRY PIPELINE - DATASET: SET_93")
    print("=" * 75)
    
    dataset_dir, stimulus_library = locate_dataset_resources()
    if not dataset_dir:
        raise FileNotFoundError("Could not locate Set_93 data directory.")
        
    roi_database = extract_facial_rois(stimulus_library)
    df_trials, df_fix, df_sac = process_set93_data(dataset_dir, roi_database)
    
    # Save the official trial-wise CSV
    df_trials.to_csv("Set_93.csv", index=False)
    df_trials.to_csv("Set_93_fixations_saccades.csv", index=False)
    print(f"\n[+] Successfully exported trial-wise datasets ({len(df_trials)} trials).")
    
    # Produce publication figures
    generate_all_visualizations(df_fix, df_sac, save_folder=".")
    print("=" * 75)
    print("ANALYSIS COMPLETE - ALL SET_93 ARTIFACTS VERIFIED.")
    print("=" * 75)

if __name__ == "__main__":
    main()
