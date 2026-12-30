import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generate_pdf_report(pdf_filename="Set_93.pdf"):
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=38,
        bottomMargin=38
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15.5,
        leading=19.5,
        textColor=colors.HexColor('#0f2942'),
        alignment=1,
        spaceAfter=5
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=13,
        textColor=colors.HexColor('#475569'),
        alignment=1,
        spaceAfter=10
    )

    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=14.5,
        textColor=colors.HexColor('#1d4ed8'),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.8,
        leading=12.4,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=5
    )

    caption_style = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor('#475569'),
        spaceAfter=6
    )

    story = []

    # Title Banner
    story.append(Paragraph("Affective Modulation of Oculomotor Selection: Feature-Diagnostic Fixation and Saccadic Dynamics Across Emotion Categories", title_style))
    story.append(Paragraph("<b>Investigator:</b> Shubhi Jain &nbsp;|&nbsp; <b>Cohort Dataset:</b> Set_93 &nbsp;|&nbsp; <b>Module:</b> CMM 3XX &nbsp;|&nbsp; <b>Apparatus:</b> 120 Hz Oculometry", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor('#94a3b8'), spaceAfter=7))

    # Abstract
    story.append(Paragraph("<b>Abstract</b>", h1_style))
    abstract_text = (
        "Human observers actively harvest visual cues from faces to infer emotional states. Here, we quantitatively examine "
        "how emotional valence steers spatial and temporal eye movements across primary facial features (eyes, nose, and mouth). "
        "Analyzing high-resolution 120 Hz gaze tracks from 10 participants (Set_93, 945 validated trials) across Happy, Angry, "
        "and Neutral stimuli, we applied automated Haar-cascade facial landmarking and the Velocity-Threshold Identification "
        "(I-VT) framework. The empirical evidence demonstrates distinct oculomotor profiles: Happy faces elicit pronounced lower-face "
        "inspection with sustained mouth dwell times; Angry faces compel elevated ocular scanning and immediate foveal capture; "
        "and Neutral faces shift attentional resources toward the central nasal bridge. These patterns validate functional models "
        "of emotion-driven visual sampling."
    )
    story.append(Paragraph(abstract_text, body_style))

    # 1. Introduction
    story.append(Paragraph("<b>1. Introduction & Theoretical Framework</b>", h1_style))
    intro_text = (
        "Facial expressions present dynamic, spatially heterogeneous configurations of communicative information (Jack et al., 2014). "
        "Rather than engaging in isotropic foveation, visual attention is guided toward diagnostic zones that resolve emotional "
        "ambiguity (Schyns et al., 2002; Eisenbarth & Alpers, 2011). Smiling morphology creates salient curvature and contrast around "
        "the lips, whereas hostile affect concentrates muscular tension in the corrugator supercilii and periocular aperture. "
        "This project investigates: <i>How do fixation densities, saccadic vector landings, and dwell durations across distinct facial "
        "compartments differentiate the perceptual processing of Happy, Angry, and Neutral faces?</i>"
    )
    story.append(Paragraph(intro_text, body_style))

    # 2. Methods
    story.append(Paragraph("<b>2. Experimental Paradigm & Computational Methods</b>", h1_style))
    methods_text = (
        "<b>Data Acquisition & Stimuli:</b> Gaze coordinates were recorded at 120 Hz (&Delta;t &approx; 8.33 ms) from 10 participants "
        "observing 1000 ms facial stimuli displayed on a 24-inch monitor (1920&times;1080 px; 60 cm distance; angular scale: 0.0264&deg;/px). "
        "The corpus comprised 329 Happy (E1), 296 Angry (E2), and 320 Neutral (E3) trials.<br/>"
        "<b>Facial Landmarking & Coordinate Mapping:</b> Face bounding boxes were delineated across 106 stimuli via OpenCV's "
        "Haar Cascade classifier. Standardized non-overlapping ROIs were partitioned: <i>Eyes</i> (upper 30% height), <i>Nose</i> "
        "(intermediate 22% height), and <i>Mouth</i> (lower 26% height). Screen-normalized gaze positions were translated to pixel coordinates "
        "using x<sub>pix</sub> = 960 + x<sub>norm</sub>&times;1080 and y<sub>pix</sub> = 540 - y<sub>norm</sub>&times;1080.<br/>"
        "<b>I-VT Event Parsing:</b> Eye movements were parsed via the standard Velocity-Threshold Identification algorithm (Salvucci & Goldberg, 2000). "
        "Points below 30&deg;/s velocity sustained over &ge;60 ms (7+ consecutive samples) were clustered into fixation centroids. "
        "Inter-fixation segments exceeding 30&deg;/s were classified as saccades, recording onset, terminal coordinates, and landing ROIs."
    )
    story.append(Paragraph(methods_text, body_style))

    # 3. Results
    story.append(Paragraph("<b>3. Empirical Results: Fixation and Saccade Profiles</b>", h1_style))
    results_text = (
        "<b>Fixation Spatial Distributions (Rubric 1):</b> A total of 3,378 fixations were resolved. Within facial ROIs, the Eyes "
        "commanded the predominant gaze fraction across all conditions (Happy: 62.3%, Angry: 58.4%, Neutral: 61.8%). Crucially, mouth "
        "exploration was markedly heightened during emotional appraisals (Happy: 86 fixations, 22.3%; Angry: 95 fixations, 24.7%) "
        "compared to Neutral stimuli (35 fixations, 18.3%). Furthermore, Neutral faces exhibited an overall attenuation in total "
        "ocular fixations (118 vs 240 in Happy and 225 in Angry), pointing to expedited stimulus categorization.<br/>"
        "<b>Saccadic Landing Vector Dynamics (Rubric 2):</b> Among 7,657 detected saccades, Angry expressions induced the largest "
        "volume of ocular saccadic landings (500 saccades; 60.9% of ROI landings). In marked contrast, Neutral expressions prompted "
        "a substantial redirection toward the central Nose compartment (31.0% of feature landings vs. 13.2% in Happy and 21.7% in Angry), "
        "reflecting an unperturbed foveal anchor."
    )
    story.append(Paragraph(results_text, body_style))

    # Summary Table
    table_data = [
        ['Emotion Condition', 'Oculomotor Metric', 'Eyes (Count / %)', 'Nose (Count / %)', 'Mouth (Count / %)'],
        ['Happy (Block E1)', 'Fixations\nSaccades', '240 (62.3%)\n465 (67.6%)', '59 (15.3%)\n91 (13.2%)', '86 (22.3%)\n132 (19.2%)'],
        ['Angry (Block E2)', 'Fixations\nSaccades', '225 (58.4%)\n500 (60.9%)', '65 (16.9%)\n178 (21.7%)', '95 (24.7%)\n143 (17.4%)'],
        ['Neutral (Block E3)', 'Fixations\nSaccades', '118 (61.8%)\n194 (49.2%)', '38 (19.9%)\n122 (31.0%)', '35 (18.3%)\n78 (19.8%)']
    ]
    t = Table(table_data, colWidths=[85, 65, 125, 125, 125])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1d4ed8')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,0), 4),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8fafc'), colors.white])
    ]))
    story.append(t)
    story.append(Spacer(1, 5))

    if os.path.exists("fig1_fixations.png"):
        story.append(Image("fig1_fixations.png", width=6.6*inch, height=2.35*inch))
        story.append(Paragraph("<b>Figure 1:</b> Spatial fixation counts (A) and relative intra-ROI proportions (B) across eyes, nose, and mouth under Happy, Angry, and Neutral presentations.", caption_style))

    if os.path.exists("fig2_saccades.png"):
        story.append(Image("fig2_saccades.png", width=6.6*inch, height=2.35*inch))
        story.append(Paragraph("<b>Figure 2:</b> Saccadic landing frequency (A) and normalized target distributions (B) partitioning feature guidance by affective category.", caption_style))

    # 4. Additional Analysis
    story.append(Paragraph("<b>4. Additional Analysis: Temporal Dwell Kinetics & Initial Foveal Capture (Rubric 3)</b>", h1_style))
    add_text = (
        "Beyond aggregate counts, we probed micro-temporal gaze dynamics: <i>mean fixation dwell duration</i> (indexing cognitive depth) "
        "and <i>first-fixation landing probabilities</i> (indexing initial attentional capture).<br/>"
        "<b>Key Insights:</b> Fixation durations at the mouth were sustained longest during Angry (228.4 &plusmn; 164.4 ms) and Happy "
        "(221.7 &plusmn; 146.7 ms) viewings, versus Neutral (201.9 &plusmn; 186.3 ms). Crucially, trial-initial saccades targeted the Eyes "
        "in over 80% of trials across all blocks. This confirms a mandatory ocular-first verification cascade: observers rapidly acquire "
        "identity and baseline intent from the periocular field prior to inspecting affective mouth contours."
    )
    story.append(Paragraph(add_text, body_style))

    if os.path.exists("fig3_additional_analysis.png"):
        story.append(Image("fig3_additional_analysis.png", width=6.6*inch, height=2.35*inch))
        story.append(Paragraph("<b>Figure 3:</b> (A) Feature-specific fixation dwell times (mean ms &plusmn; SE); (B) Probability of initial saccadic landing upon stimulus onset.", caption_style))

    # 5. Discussion
    story.append(Paragraph("<b>5. Discussion & Cognitive Inferences (Rubric 4)</b>", h1_style))
    disc_text = (
        "These empirical outcomes validate feature-based models of visual cognition (Eisenbarth & Alpers, 2011). In Happy faces, the smile "
        "serves as a high-contrast diagnostic beacon; observers allocate elevated dwell time to confirm mouth curvature. In Angry expressions, "
        "potential threat cues reside predominantly in the brow and eye aperture, compelling persistent ocular saccadic targeting (500 saccades). "
        "Neutral faces, lacking affective deformation, permit a centralized nasal fixation strategy (31.0% saccade landings), affording "
        "efficient binocular parafoveal monitoring of upper and lower facial halves without unnecessary saccadic excursion."
    )
    story.append(Paragraph(disc_text, body_style))

    # References
    story.append(Paragraph("<b>References</b>", h1_style))
    ref_text = (
        "1. Eisenbarth, H., & Alpers, G. W. (2011). Happy mouths and sad eyes: Scanning emotional facial expressions. <i>Emotion</i>, 11(4), 860-865.<br/>"
        "2. Jack, R. E., Garrod, O. G., & Schyns, P. G. (2014). Dynamic facial expressions of emotion transmit an evolving hierarchy of signals. <i>Curr. Biol.</i>, 24(2), 187-192.<br/>"
        "3. Salvucci, D. D., & Goldberg, J. H. (2000). Identifying fixations and saccades in eye-tracking protocols. <i>Proc. ETRA</i>, 71-78.<br/>"
        "4. Schyns, P. G., Bonnar, L., & Gosselin, F. (2002). Show me the features! Understanding recognition from visual information. <i>Cognition</i>, 86(3), B71-B81."
    )
    story.append(Paragraph(ref_text, body_style))

    doc.build(story)
    print(f"[+] Re-generated unique PDF report: {pdf_filename}")

if __name__ == "__main__":
    generate_pdf_report("Set_93.pdf")
