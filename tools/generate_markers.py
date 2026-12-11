"""Generate printable ArUco tags and calibration sheet PDF for ACSFDM camera setup."""

from __future__ import annotations

from pathlib import Path
import cv2
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas


def generate_markers(out_dir: str | Path = "output/markers") -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    robot_tag = cv2.aruco.generateImageMarker(aruco_dict, 0, 600)
    robot_tag = cv2.copyMakeBorder(robot_tag, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    robot_png = out_path / "aruco_robot_id0.png"
    cv2.imwrite(str(robot_png), robot_tag)

    eol_tag = cv2.aruco.generateImageMarker(aruco_dict, 49, 600)
    eol_tag = cv2.copyMakeBorder(eol_tag, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    eol_png = out_path / "aruco_eol_id49.png"
    cv2.imwrite(str(eol_png), eol_tag)

    pdf_path = out_path / "ACSFDM_Printable_Markers.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    width, height = letter

    c.setFont("Helvetica-Bold", 15)
    c.drawString(2 * cm, height - 2 * cm, "ACSFDM Camera Vision - Printable Tracking Markers")
    c.setFont("Helvetica", 10)
    c.drawString(
        2 * cm,
        height - 2.7 * cm,
        "Print at 100% scale (no fit-to-page). Mount ID 0 flat on top of robot facing forward.",
    )

    c.drawImage(str(robot_png), 2.5 * cm, height - 15 * cm, width=10 * cm, height=10 * cm)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2.5 * cm, height - 15.6 * cm, "Robot Marker: DICT_4X4_50 - ID 0 (Top edge = Forward)")

    c.drawImage(str(eol_png), 2.5 * cm, height - 24.5 * cm, width=7 * cm, height=7 * cm)
    c.drawString(2.5 * cm, height - 25.1 * cm, "Optional End-of-Line Marker: ID 49 (or use red tape)")

    c.showPage()
    c.save()
    return pdf_path


if __name__ == "__main__":
    pdf = generate_markers()
    print(f"Generated markers and PDF at: {pdf.resolve()}")
