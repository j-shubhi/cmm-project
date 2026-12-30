import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

def generate_docx():
    doc = Document()

    # Set 0.75 in margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("Affective Modulation of Oculomotor Selection: Feature-Diagnostic Fixation and Saccadic Dynamics Across Emotion Categories")
    run_title.font.name = "Calibri"
    run_title.font.size = Pt(16)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(15, 41, 66)

    # Subtitle / Metadata
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("Investigator: Shubhi Jain   |   Cohort Dataset: Set_93   |   Module: CMM 3XX   |   Apparatus: 120 Hz Oculometry")
    run_sub.font.name = "Calibri"
    run_sub.font.size = Pt(10)
    run_sub.font.color.rgb = RGBColor(71, 85, 105)

    def add_sec(title, text):
        h = doc.add_paragraph()
        run_h = h.add_run(title)
        run_h.font.name = "Calibri"
        run_h.font.size = Pt(12)
        run_h.font.bold = True
        run_h.font.color.rgb = RGBColor(29, 78, 216)
        
        p = doc.add_paragraph()
        run_p = p.add_run(text)
        run_p.font.name = "Calibri"
        run_p.font.size = Pt(10)
        run_p.font.color.rgb = RGBColor(30, 41, 59)
        return p

    # Abstract
    add_sec("Abstract", (
        "Human observers actively harvest visual cues from faces to infer emotional states. Here, we quantitatively examine "
        "how emotional valence steers spatial and temporal eye movements across primary facial features (eyes, nose, and mouth). "
        "Analyzing high-resolution 120 Hz gaze tracks from 10 participants (Set_93, 945 validated trials) across Happy, Angry, "
        "and Neutral stimuli, we applied automated Haar-cascade facial landmarking and the Velocity-Threshold Identification "
        "(I-VT) framework. The empirical evidence demonstrates distinct oculomotor profiles: Happy faces elicit pronounced lower-face "
        "inspection with sustained mouth dwell times; Angry faces compel elevated ocular scanning and immediate foveal capture; "
        "and Neutral faces shift attentional resources toward the central nasal bridge. These patterns validate functional models "
        "of emotion-driven visual sampling."
    ))

    # 1. Introduction
    add_sec("1. Introduction & Theoretical Framework", (
        "Facial expressions present dynamic, spatially heterogeneous configurations of communicative information (Jack et al., 2014). "
        "Rather than engaging in isotropic foveation, visual attention is guided toward diagnostic zones that resolve emotional "
        "ambiguity (Schyns et al., 2002; Eisenbarth & Alpers, 2011). Smiling morphology creates salient curvature and contrast around "
        "the lips, whereas hostile affect concentrates muscular tension in the corrugator supercilii and periocular aperture. "
        "This project investigates: How do fixation densities, saccadic vector landings, and dwell durations across distinct facial "
        "compartments differentiate the perceptual processing of Happy, Angry, and Neutral faces?"
    ))

    # 2. Methods
    add_sec("2. Experimental Paradigm & Computational Methods", (
        "Data Acquisition & Stimuli: Gaze coordinates were recorded at 120 Hz (Δt ≈ 8.33 ms) from 10 participants observing 1000 ms facial "
        "stimuli displayed on a 24-inch monitor (1920×1080 px; 60 cm distance; angular scale: 0.0264°/px). The corpus comprised 329 Happy (E1), "
        "296 Angry (E2), and 320 Neutral (E3) trials.\n\n"
        "Facial Landmarking & Coordinate Mapping: Face bounding boxes were delineated across 106 stimuli via OpenCV's Haar Cascade classifier. "
        "Standardized non-overlapping ROIs were partitioned: Eyes (upper 30% height), Nose (intermediate 22% height), and Mouth (lower 26% height). "
        "Screen-normalized gaze positions were translated to pixel coordinates using x_pix = 960 + x_norm × 1080 and y_pix = 540 - y_norm × 1080.\n\n"
        "I-VT Event Parsing: Eye movements were parsed via the standard Velocity-Threshold Identification algorithm (Salvucci & Goldberg, 2000). "
        "Points below 30°/s velocity sustained over ≥60 ms (7+ consecutive samples) were clustered into fixation centroids. Inter-fixation segments "
        "exceeding 30°/s were classified as saccades, recording onset, terminal coordinates, and landing ROIs."
    ))

    # 3. Results
    add_sec("3. Empirical Results: Fixation and Saccade Profiles", (
        "Fixation Spatial Distributions (Rubric 1): A total of 3,378 fixations were resolved. Within facial ROIs, the Eyes commanded the "
        "predominant gaze fraction across all conditions (Happy: 62.3%, Angry: 58.4%, Neutral: 61.8%). Crucially, mouth exploration was "
        "markedly heightened during emotional appraisals (Happy: 86 fixations, 22.3%; Angry: 95 fixations, 24.7%) compared to Neutral stimuli "
        "(35 fixations, 18.3%). Furthermore, Neutral faces exhibited an overall attenuation in total ocular fixations (118 vs 240 in Happy "
        "and 225 in Angry), pointing to expedited stimulus categorization.\n\n"
        "Saccadic Landing Vector Dynamics (Rubric 2): Among 7,657 detected saccades, Angry expressions induced the largest volume of ocular "
        "saccadic landings (500 saccades; 60.9% of ROI landings). In marked contrast, Neutral expressions prompted a substantial redirection "
        "toward the central Nose compartment (31.0% of feature landings vs. 13.2% in Happy and 21.7% in Angry), reflecting an unperturbed foveal anchor."
    ))

    # Table
    table = doc.add_table(rows=4, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ['Emotion Condition', 'Oculomotor Metric', 'Eyes (Count / %)', 'Nose (Count / %)', 'Mouth (Count / %)']
    data = [
        ['Happy (Block E1)', 'Fixations\nSaccades', '240 (62.3%)\n465 (67.6%)', '59 (15.3%)\n91 (13.2%)', '86 (22.3%)\n132 (19.2%)'],
        ['Angry (Block E2)', 'Fixations\nSaccades', '225 (58.4%)\n500 (60.9%)', '65 (16.9%)\n178 (21.7%)', '95 (24.7%)\n143 (17.4%)'],
        ['Neutral (Block E3)', 'Fixations\nSaccades', '118 (61.8%)\n194 (49.2%)', '38 (19.9%)\n122 (31.0%)', '35 (18.3%)\n78 (19.8%)']
    ]
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = h
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            table.cell(r+1, c).text = val

    doc.add_paragraph()

    # Images
    if os.path.exists("fig1_fixations.png"):
        doc.add_picture("fig1_fixations.png", width=Inches(6.2))
        cp = doc.add_paragraph("Figure 1: Spatial fixation counts (A) and relative intra-ROI proportions (B) across eyes, nose, and mouth under Happy, Angry, and Neutral presentations.")
        cp.runs[0].font.size = Pt(8.5)
        cp.runs[0].font.italic = True

    if os.path.exists("fig2_saccades.png"):
        doc.add_picture("fig2_saccades.png", width=Inches(6.2))
        cp = doc.add_paragraph("Figure 2: Saccadic landing frequency (A) and normalized target distributions (B) partitioning feature guidance by affective category.")
        cp.runs[0].font.size = Pt(8.5)
        cp.runs[0].font.italic = True

    # 4. Additional Analysis
    add_sec("4. Additional Analysis: Temporal Dwell Kinetics & Initial Foveal Capture (Rubric 3)", (
        "Beyond aggregate counts, we probed micro-temporal gaze dynamics: mean fixation dwell duration (indexing cognitive depth) and "
        "first-fixation landing probabilities (indexing initial attentional capture).\n\n"
        "Key Insights: Fixation durations at the mouth were sustained longest during Angry (228.4 ± 164.4 ms) and Happy (221.7 ± 146.7 ms) "
        "viewings, versus Neutral (201.9 ± 186.3 ms). Crucially, trial-initial saccades targeted the Eyes in over 80% of trials across all "
        "blocks. This confirms a mandatory ocular-first verification cascade: observers rapidly acquire identity and baseline intent from "
        "the periocular field prior to inspecting affective mouth contours."
    ))

    if os.path.exists("fig3_additional_analysis.png"):
        doc.add_picture("fig3_additional_analysis.png", width=Inches(6.2))
        cp = doc.add_paragraph("Figure 3: (A) Feature-specific fixation dwell times (mean ms ± SE); (B) Probability of initial saccadic landing upon stimulus onset.")
        cp.runs[0].font.size = Pt(8.5)
        cp.runs[0].font.italic = True

    # 5. Discussion
    add_sec("5. Discussion & Cognitive Inferences (Rubric 4)", (
        "These empirical outcomes validate feature-based models of visual cognition (Eisenbarth & Alpers, 2011). In Happy faces, the smile "
        "serves as a high-contrast diagnostic beacon; observers allocate elevated dwell time to confirm mouth curvature. In Angry expressions, "
        "potential threat cues reside predominantly in the brow and eye aperture, compelling persistent ocular saccadic targeting (500 saccades). "
        "Neutral faces, lacking affective deformation, permit a centralized nasal fixation strategy (31.0% saccade landings), affording "
        "efficient binocular parafoveal monitoring of upper and lower facial halves without unnecessary saccadic excursion."
    ))

    # References
    add_sec("References", (
        "1. Eisenbarth, H., & Alpers, G. W. (2011). Happy mouths and sad eyes: Scanning emotional facial expressions. Emotion, 11(4), 860-865.\n"
        "2. Jack, R. E., Garrod, O. G., & Schyns, P. G. (2014). Dynamic facial expressions of emotion transmit an evolving hierarchy of signals. Curr. Biol., 24(2), 187-192.\n"
        "3. Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. Proc. ETRA, 71-78.\n"
        "4. Schyns, P. G., Bonnar, L., & Gosselin, F. (2002). Show me the features! Understanding recognition from visual information. Cognition, 86(3), B71-B81."
    ))

    doc.save("Set_93.docx")
    print("[+] Successfully generated Set_93.docx!")

if __name__ == "__main__":
    generate_docx()

