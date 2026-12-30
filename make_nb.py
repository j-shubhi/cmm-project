import json

# Create a clean, self-contained Set_93.ipynb for Kaggle
notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# CMM 3XX Project - Emotion Eye Tracking Analysis\n",
    "**Assigned Dataset:** Set_93  \n",
    "**Research Question:** *How do patterns of fixations and saccadic eye movements across different facial regions (eyes, nose, and mouth) relate to the perception of different emotions?*  \n",
    "**Eye Tracker Sampling Rate:** 120 Hz  \n",
    "**Stimuli Resolution:** 1920 × 1080 (24-inch display, 60 cm viewing distance)  \n",
    "**Algorithm:** I-VT (Velocity-Threshold Identification; Salvucci & Goldberg, 2000) & Automated Haar Cascade Facial ROIs"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1. Setup & Environment Configuration"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import glob\n",
    "import math\n",
    "import warnings\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import cv2\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "warnings.filterwarnings('ignore', message='findfont:.*')\n",
    "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
    "plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']\n",
    "plt.rcParams['font.family'] = 'sans-serif'\n",
    "plt.rcParams['figure.dpi'] = 150"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Auto-Detect Input Paths (Works on Kaggle and Local Machines)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "possible_roots = ['.', '/kaggle/input', '/kaggle/working']\n",
    "set_dir = None\n",
    "for root in possible_roots:\n",
    "    if not os.path.exists(root): continue\n",
    "    for r, dirs, files in os.walk(root):\n",
    "        if 'E1.csv' in files and 'E2.csv' in files:\n",
    "            set_dir = r\n",
    "            break\n",
    "    if set_dir: break\n",
    "\n",
    "img_map = {}\n",
    "for root in possible_roots:\n",
    "    if not os.path.exists(root): continue\n",
    "    for r, dirs, files in os.walk(root):\n",
    "        for f in files:\n",
    "            if f.lower().endswith(('.png', '.jpg', '.jpeg')):\n",
    "                base = f.lower()\n",
    "                if base not in img_map:\n",
    "                    img_map[base] = os.path.join(r, f)\n",
    "\n",
    "print(f'[*] Set Directory: {set_dir}')\n",
    "print(f'[*] Found {len(img_map)} stimulus images.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3. Automated Face & Facial ROI Delineation (OpenCV Haar Cascade)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'\n",
    "face_cascade = cv2.CascadeClassifier(cascade_path)\n",
    "\n",
    "face_rois = {}\n",
    "for base_name, path in img_map.items():\n",
    "    img = cv2.imread(path)\n",
    "    if img is None: continue\n",
    "    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)\n",
    "    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)\n",
    "    if len(faces) == 0:\n",
    "        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3)\n",
    "    if len(faces) > 0:\n",
    "        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])\n",
    "        face_rois[base_name] = {\n",
    "            'face': (fx, fy, fw, fh),\n",
    "            'eyes': (fx + 0.08 * fw, fy + 0.18 * fh, 0.84 * fw, 0.30 * fh),\n",
    "            'nose': (fx + 0.28 * fw, fy + 0.48 * fh, 0.44 * fw, 0.22 * fh),\n",
    "            'mouth': (fx + 0.18 * fw, fy + 0.70 * fh, 0.64 * fw, 0.26 * fh)\n",
    "        }\n",
    "    else:\n",
    "        fx, fy, fw, fh = 820, 410, 280, 280\n",
    "        face_rois[base_name] = {\n",
    "            'face': (fx, fy, fw, fh),\n",
    "            'eyes': (fx + 0.08 * fw, fy + 0.18 * fh, 0.84 * fw, 0.30 * fh),\n",
    "            'nose': (fx + 0.28 * fw, fy + 0.48 * fh, 0.44 * fw, 0.22 * fh),\n",
    "            'mouth': (fx + 0.18 * fw, fy + 0.70 * fh, 0.64 * fw, 0.26 * fh)\n",
    "        }\n",
    "\n",
    "def classify_roi(x_pix, y_pix, rois):\n",
    "    if rois is None: return 'Outside'\n",
    "    ex, ey, ew, eh = rois['eyes']\n",
    "    if ex <= x_pix <= ex + ew and ey <= y_pix <= ey + eh: return 'Eyes'\n",
    "    nx, ny, nw, nh = rois['nose']\n",
    "    if nx <= x_pix <= nx + nw and ny <= y_pix <= ny + nh: return 'Nose'\n",
    "    mx, my, mw, mh = rois['mouth']\n",
    "    if mx <= x_pix <= mx + mw and my <= y_pix <= my + mh: return 'Mouth'\n",
    "    fx, fy, fw, fh = rois['face']\n",
    "    if fx <= x_pix <= fx + fw and fy <= y_pix <= fy + fh: return 'Face_Other'\n",
    "    return 'Outside'\n",
    "\n",
    "print(f'[*] Cached ROIs for {len(face_rois)} faces.')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4. Standard I-VT Detection Algorithm Implementation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def run_ivt_detection(pts, v_thresh_deg=30.0, min_fix_dur_sec=0.060, hz=120.0, deg_per_pix=0.02642):\n",
    "    if len(pts) < 2: return [], []\n",
    "    dt = 1.0 / hz\n",
    "    dists = np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1))\n",
    "    vels = (dists * deg_per_pix) / dt\n",
    "    is_fix = vels < v_thresh_deg\n",
    "    fixations, saccades = [], []\n",
    "    i = 0\n",
    "    N = len(is_fix)\n",
    "    while i < N:\n",
    "        if is_fix[i]:\n",
    "            start_idx = i\n",
    "            while i < N and is_fix[i]: i += 1\n",
    "            end_idx = i\n",
    "            dur = (end_idx - start_idx + 1) * dt\n",
    "            if dur >= min_fix_dur_sec:\n",
    "                fix_pts = pts[start_idx:end_idx + 1]\n",
    "                cx, cy = np.mean(fix_pts, axis=0)\n",
    "                fixations.append({\n",
    "                    'start_time': start_idx * dt,\n",
    "                    'duration': dur,\n",
    "                    'centroid_x': cx,\n",
    "                    'centroid_y': cy\n",
    "                })\n",
    "        else:\n",
    "            s_start = i\n",
    "            while i < N and not is_fix[i]: i += 1\n",
    "            s_end = i\n",
    "            start_pt = pts[s_start]\n",
    "            end_pt = pts[min(s_end, len(pts) - 1)]\n",
    "            amp_pix = np.sqrt(np.sum((end_pt - start_pt)**2))\n",
    "            saccades.append({\n",
    "                'start_time': s_start * dt,\n",
    "                'duration': (s_end - s_start) * dt,\n",
    "                'start_x': start_pt[0],\n",
    "                'start_y': start_pt[1],\n",
    "                'end_x': end_pt[0],\n",
    "                'end_y': end_pt[1],\n",
    "                'amplitude_deg': amp_pix * deg_per_pix\n",
    "            })\n",
    "    return fixations, saccades"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 5. Execute Pipeline & Process All Trials (Set_93)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "blocks = [('Happy', 'E1.csv'), ('Angry', 'E2.csv'), ('Neutral', 'E3.csv')]\n",
    "trial_records, all_fixations, all_saccades = [], [], []\n",
    "\n",
    "for emotion_label, filename in blocks:\n",
    "    filepath = os.path.join(set_dir, filename)\n",
    "    df = pd.read_csv(filepath)\n",
    "    gaze_cols = [c for c in df.columns if c.startswith('Gaze_')]\n",
    "    print(f'Processing {emotion_label} ({filename}): {len(df)} trials...')\n",
    "    \n",
    "    for trial_idx, row in df.iterrows():\n",
    "        participant = row['Participant']\n",
    "        base_name = os.path.basename(str(row['image_name'])).lower()\n",
    "        if base_name == '03f_an_oh.png': base_name = '03f_an_o.png'\n",
    "        rois = face_rois.get(base_name, None)\n",
    "        \n",
    "        pts = []\n",
    "        for col in gaze_cols:\n",
    "            v = row[col]\n",
    "            if pd.notna(v) and isinstance(v, str) and ',' in v:\n",
    "                try:\n",
    "                    xn, yn = map(float, v.split(','))\n",
    "                    xp = 960.0 + xn * 1080.0\n",
    "                    yp = 540.0 - yn * 1080.0\n",
    "                    pts.append((xp, yp))\n",
    "                except ValueError:\n",
    "                    pass\n",
    "        pts = np.array(pts)\n",
    "        fixations, saccades = run_ivt_detection(pts)\n",
    "        \n",
    "        for k, f in enumerate(fixations):\n",
    "            f['roi'] = classify_roi(f['centroid_x'], f['centroid_y'], rois)\n",
    "            f['emotion'] = emotion_label\n",
    "            f['participant'] = participant\n",
    "            f['order'] = k + 1\n",
    "            all_fixations.append(f)\n",
    "            \n",
    "        for k, s in enumerate(saccades):\n",
    "            s['roi'] = classify_roi(s['end_x'], s['end_y'], rois)\n",
    "            s['emotion'] = emotion_label\n",
    "            s['participant'] = participant\n",
    "            s['order'] = k + 1\n",
    "            all_saccades.append(s)\n",
    "            \n",
    "        rec = {\n",
    "            'Participant': participant,\n",
    "            'Emotion': emotion_label,\n",
    "            'Trial_Index': trial_idx,\n",
    "            'Image_Name': base_name,\n",
    "            'Num_Fixations': len(fixations),\n",
    "            'Num_Saccades': len(saccades)\n",
    "        }\n",
    "        for k, f in enumerate(fixations):\n",
    "            rec[f'fixation_{k+1}'] = f\"({f['centroid_x']:.1f}, {f['centroid_y']:.1f}) [{f['roi']}]\"\n",
    "        for k, s in enumerate(saccades):\n",
    "            rec[f'saccade_{k+1}'] = f\"({s['start_x']:.1f}, {s['start_y']:.1f}) -> ({s['end_x']:.1f}, {s['end_y']:.1f}) [{s['roi']}]\"\n",
    "        trial_records.append(rec)\n",
    "\n",
    "df_trials = pd.DataFrame(trial_records)\n",
    "df_fix = pd.DataFrame(all_fixations)\n",
    "df_sac = pd.DataFrame(all_saccades)\n",
    "\n",
    "# Export Required CSV\n",
    "df_trials.to_csv('Set_93_fixations_saccades.csv', index=False)\n",
    "print(f'[*] Exported Set_93_fixations_saccades.csv successfully ({len(df_trials)} trials).')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 6. Results: Fixation Analysis & Visualizations (Rubric 1)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "target_rois = ['Eyes', 'Nose', 'Mouth']\n",
    "fix_summary = []\n",
    "for emotion in ['Happy', 'Angry', 'Neutral']:\n",
    "    sub = df_fix[df_fix['emotion'] == emotion]\n",
    "    total_all = len(sub)\n",
    "    sub_roi = sub[sub['roi'].isin(target_rois)]\n",
    "    total_roi = len(sub_roi)\n",
    "    for roi in target_rois:\n",
    "        cnt = (sub['roi'] == roi).sum()\n",
    "        pct_roi = (cnt / total_roi) * 100 if total_roi > 0 else 0\n",
    "        fix_summary.append({\n",
    "            'Emotion': emotion,\n",
    "            'ROI': roi,\n",
    "            'Count': cnt,\n",
    "            'Percentage_ROIs': pct_roi\n",
    "        })\n",
    "df_fix_sum = pd.DataFrame(fix_summary)\n",
    "display(df_fix_sum)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
    "palette = {'Eyes': '#2b5c8f', 'Nose': '#d95f02', 'Mouth': '#2ca02c'}\n",
    "sns.barplot(data=df_fix_sum, x='Emotion', y='Count', hue='ROI', palette=palette, ax=axes[0])\n",
    "axes[0].set_title('A. Total Fixation Count across Facial ROIs', fontweight='bold')\n",
    "sns.barplot(data=df_fix_sum, x='Emotion', y='Percentage_ROIs', hue='ROI', palette=palette, ax=axes[1])\n",
    "axes[1].set_title('B. Relative Fixation Distribution within Facial ROIs (%)', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.savefig('fig1_fixations.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 7. Results: Saccade Analysis & Visualizations (Rubric 2)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "sac_summary = []\n",
    "for emotion in ['Happy', 'Angry', 'Neutral']:\n",
    "    sub = df_sac[df_sac['emotion'] == emotion]\n",
    "    sub_roi = sub[sub['roi'].isin(target_rois)]\n",
    "    total_roi = len(sub_roi)\n",
    "    for roi in target_rois:\n",
    "        cnt = (sub['roi'] == roi).sum()\n",
    "        pct_roi = (cnt / total_roi) * 100 if total_roi > 0 else 0\n",
    "        sac_summary.append({\n",
    "            'Emotion': emotion,\n",
    "            'ROI': roi,\n",
    "            'Count': cnt,\n",
    "            'Percentage_ROIs': pct_roi\n",
    "        })\n",
    "df_sac_sum = pd.DataFrame(sac_summary)\n",
    "display(df_sac_sum)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
    "sns.barplot(data=df_sac_sum, x='Emotion', y='Count', hue='ROI', palette=palette, ax=axes[0])\n",
    "axes[0].set_title('A. Saccade Landing Count across Facial ROIs', fontweight='bold')\n",
    "sns.barplot(data=df_sac_sum, x='Emotion', y='Percentage_ROIs', hue='ROI', palette=palette, ax=axes[1])\n",
    "axes[1].set_title('B. Relative Saccade Landing Distribution within Facial ROIs (%)', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.savefig('fig2_saccades.png', dpi=300)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 8. Meaningful Additional Analysis (Rubric 3: Dwell Duration & Initial Orientations)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "df_roi_fix = df_fix[df_fix['roi'].isin(['Eyes', 'Mouth', 'Nose'])].copy()\n",
    "df_roi_fix['duration_ms'] = df_roi_fix['duration'] * 1000.0\n",
    "\n",
    "first_fix = df_roi_fix[df_roi_fix['order'] == 1].copy()\n",
    "first_fix_prob = first_fix.groupby(['emotion', 'roi'])['participant'].count().unstack(fill_value=0)\n",
    "first_fix_pct = (first_fix_prob.div(first_fix_prob.sum(axis=1), axis=0) * 100).reset_index().melt(id_vars='emotion', value_name='Percentage', var_name='ROI')\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
    "sns.barplot(data=df_roi_fix, x='emotion', y='duration_ms', hue='roi', palette=palette, errorbar='se', ax=axes[0])\n",
    "axes[0].set_title('A. Mean Fixation Dwell Time (ms) ± SE', fontweight='bold')\n",
    "sns.barplot(data=first_fix_pct, x='emotion', y='Percentage', hue='ROI', palette=palette, ax=axes[1])\n",
    "axes[1].set_title('B. First Fixation Landing Probability (%)', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.savefig('fig3_additional_analysis.png', dpi=300)\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open('Set_93.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=2)

print('Wrote Set_93.ipynb successfully!')

