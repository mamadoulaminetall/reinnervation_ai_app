from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

def generate_patient_pdf(proba, pred):

    doc = SimpleDocTemplate("rapport_patient.pdf")
    styles = getSampleStyleSheet()

    content = []

    content.append(Paragraph("Rapport médical - Réinnervation cardiaque", styles["Title"]))
    content.append(Spacer(1,20))

    content.append(Paragraph(f"Probabilité : {round(proba,2)}", styles["Normal"]))
    content.append(Paragraph(f"Classe : {pred}", styles["Normal"]))

    doc.build(content)

def generate_global_pdf(df):

    doc = SimpleDocTemplate("rapport_global.pdf")
    styles = getSampleStyleSheet()

    content = []

    content.append(Paragraph("Rapport global patients", styles["Title"]))

    for i, row in df.iterrows():
        txt = f"Patient {i} - Probabilité {round(row['probabilité'],2)}"
        content.append(Paragraph(txt, styles["Normal"]))
        content.append(Spacer(1,10))

    doc.build(content)