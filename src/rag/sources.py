"""Source registry for the RAG knowledge base: files, citations, licences."""
from __future__ import annotations

from src.data.paths import DATA_RAW

MANUALS_DIR = DATA_RAW / "manuals"

SOURCES = {
    "gwiazda_2021": {
        "file": "gwiazda_2021_iop_bearing_defects.pdf",
        "citation": (
            "Gwiazda A., Topolska S., Rakowska W. Analysis of defects arising during "
            "exploitating of elements of rolling bearings. IOP Conf. Series: Materials "
            "Science and Engineering 1182 (2021) 012028."
        ),
        "doi": "10.1088/1757-899X/1182/1/012028",
        "licence": "CC BY 3.0",
        "scope": "general; lubrication-related bearing damage",
    },
    "matania_2024": {
        "file": "matania_2024_sensors_vibration_tutorial.pdf",
        "citation": (
            "Matania O., Bachar L., Bechhoefer E., Bortman J. Signal Processing for the "
            "Condition-Based Maintenance of Rotating Machines via Vibration Analysis: "
            "A Tutorial. Sensors 24(2), 454 (2024)."
        ),
        "doi": "10.3390/s24020454",
        "licence": "CC BY 4.0",
        "scope": "general; vibration signal processing for bearings and gears",
    },
    "hou_2022": {
        "file": "hou_2022_applsci_governor_bearing.pdf",
        "citation": (
            "Hou X., Liu Y., Li T., Liu C., Zhang Z., Tao C. Root Cause Failure Analysis "
            "of Deep-Groove Ball Bearing Used in a Governor. Applied Sciences 2022, 12, 9658."
        ),
        "doi": "10.3390/app12199658",  # from the PDF's own citation line
        "licence": "CC BY 4.0",
        "scope": "ONE specific aeroengine governor bearing; do not generalise",
    },
}