"""Build a compact PDF research report from observed evidence."""
from pathlib import Path
import json

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/MatchVision_AI_Research_Report.pdf"


def build():
    xg = json.loads((ROOT / "models/xg/xg_metrics.json").read_text())
    cnn = json.loads((ROOT / "models/education_cnn/test_metrics.json").read_text())
    det = json.loads((ROOT / "models/detector_pilot_v3/results.json").read_text())
    followup = json.loads((ROOT / "models/detector_pilot_v4/results.json").read_text())
    corrected = json.loads((ROOT / "models/detector/results.json").read_text())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleMV", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=22, leading=27, textColor=colors.HexColor("#0B1F31"), spaceAfter=14))
    styles.add(ParagraphStyle(name="BodyMV", parent=styles["BodyText"], fontSize=10, leading=15, spaceAfter=8))
    styles.add(ParagraphStyle(name="SmallMV", parent=styles["BodyText"], fontSize=8, leading=11, spaceAfter=5))
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=(595,842), leftMargin=55, rightMargin=55,
                            topMargin=52, bottomMargin=50)
    story = [Paragraph("MatchVision AI", styles["TitleMV"]),
             Paragraph("Controlled football video analytics pilot", styles["Heading2"]),
             Paragraph("Faris Mohamed Kishtah | EED475 Deep Learning | Project 05 | 27 November 2026", styles["SmallMV"]),
             Spacer(1,18)]
    def section(title, text):
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(Paragraph(text, styles["BodyMV"]))
    section("Aim", "Build a transparent baseline for player and ball detection, tracking, team grouping, and possession estimation. Train a separate event-data expected-goals model. Report uncertainty where evidence is insufficient.")
    section("Data and split", "A 490-image football dataset from four source clips supplied Ball, Red_Team and White_Team polygon labels. Its original image splits mixed frames from every clip; the GPU pilot regrouped by clip: two train, one validation, one test. StatsBomb Open Data supplied 64 World Cup matches, split 40/11/13 by match for xG.")
    section("Educational model", f"A two-block PyTorch CNN trained on 800 jersey crops for three MPS epochs. Validation used 240 crops, and an independent source clip supplied {cnn['test_samples']} test crops. Validation accuracy was 0.9833; held-out clip accuracy was {cnn['metrics']['accuracy']:.4f}. The four clips show a narrow red/white setting, so transfer to other matches is unknown.")
    story.append(PageBreak())
    story.append(Paragraph("Measured results",styles["Heading2"]))
    rows=[['Metric','Observed value'],['Kaggle GPU','Tesla T4'],['Detector training','3 epochs; batch 8; 640 px'],
          ['Detector test mAP50',f"{det['test_map50']:.4f}"],['Detector test mAP50-95',f"{det['test_map50_95']:.4f}"],
          ['Ball class mAP50-95',f"{det['per_class_map50_95']['Ball']:.4f}"],
          ['v4 ball mAP50-95 (114 images)',f"{followup['per_class_map50_95']['Ball']:.4f}"],
          ['v5 mAP50 (126 images)',f"{corrected['test_map50']:.4f}"],
          ['v5 ball mAP50-95 / recall',f"{corrected['per_class_map50_95']['Ball']:.4f} / {corrected['ball_recall']:.4f}"],
          ['xG test shots / matches',f"{xg['test']['shots']} / {xg['test']['matches']}"],
          ['xG test Brier / baseline',f"{xg['test']['brier']:.5f} / {xg['test_constant_train_rate_brier']:.5f}"],
          ['xG test ROC AUC',f"{xg['test']['roc_auc']:.4f}"]]
    table=Table(rows,colWidths=[225,230],hAlign='LEFT')
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#0B1F31')),
                               ('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#CCD6DE')),
                               ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F4F8FA')]),
                               ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),
                               ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]))
    story.extend([table,Spacer(1,18)])
    section("Video smoke test", "The selected v5 checkpoint processed 375 sampled frames over 30 seconds. It detected a ball in three frames (0.8 percent) and returned unknown possession in all 375. No possession accuracy claim follows from this run.")
    section("Scope and limits", "The initial detector test found ball mAP50-95 of zero. Version 4 reached 0.0994 but skipped 12 mixed-format test labels. Corrected version 5 accepted all 126 images and reached ball mAP50-95 0.0607, recall 0.1935. The reused test clip makes both follow-ups exploratory. Tracking ID metrics, team transfer and possession agreement with human labels are N/A. Event-data xG is not automatic video xG.")
    section("Rights and provenance", "Kaggle metadata and the embedded Roboflow export give different license labels; underlying video rights remain unclear. Keep images, clips and model weights private pending review. StatsBomb is the event-data source and requires attribution and logo on published analysis. The public code package excludes all raw data and lecture slides.")
    story.append(Paragraph('Sources',styles['Heading2']))
    for url in ['https://www.kaggle.com/datasets/bishoykamel97/football-players-and-ball-detection',
                'https://github.com/hudl/open-data','https://www.soccer-net.org/data']:
        story.append(Paragraph(url,styles['SmallMV']))
    def footer(canvas, doc):
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(colors.HexColor('#688093'))
        canvas.drawString(55,30,'MatchVision AI | Research pilot')
        canvas.drawRightString(540,30,str(doc.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(OUTPUT)


if __name__ == '__main__':
    build()
