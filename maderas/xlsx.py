"""Small XLSX readers used by the data preparation pipeline."""

from __future__ import annotations

from pathlib import Path
import re
from xml.etree import ElementTree
import zipfile

import pandas as pd


SPREADSHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _column_number(reference):
    letters = re.match(r"[A-Z]+", reference.upper())
    if not letters:
        raise ValueError(f"Invalid Excel cell reference: {reference}")
    result = 0
    for character in letters.group(0):
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def read_xlsx_sheet(path, sheet_name):
    """Read an XLSX sheet with the standard library, preserving text IDs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"EUTR workbook does not exist: {path}")
    main = {"m": SPREADSHEET_NS, "r": OFFICE_REL_NS}
    relationships_ns = {"p": PACKAGE_REL_NS}
    with zipfile.ZipFile(path) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relation_targets = {
            item.attrib["Id"]: item.attrib["Target"]
            for item in relationships.findall("p:Relationship", relationships_ns)
        }
        selected = next(
            (item for item in workbook.findall("m:sheets/m:sheet", main)
             if item.attrib["name"] == sheet_name),
            None,
        )
        if selected is None:
            available = [item.attrib["name"] for item in workbook.findall("m:sheets/m:sheet", main)]
            raise ValueError(f"Excel sheet {sheet_name!r} does not exist. Available sheets: {available}")
        target = relation_targets[selected.attrib[f"{{{OFFICE_REL_NS}}}id"]].replace("\\", "/")
        worksheet_path = target.lstrip("/") if target.startswith("/xl/") else f"xl/{target.lstrip('/')}"

        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(node.text or "" for node in item.findall(".//m:t", main))
                for item in shared.findall("m:si", main)
            ]
        worksheet = ElementTree.fromstring(archive.read(worksheet_path))

    rows = []
    for row in worksheet.findall("m:sheetData/m:row", main):
        values = {}
        for cell in row.findall("m:c", main):
            index = _column_number(cell.attrib["r"])
            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value = "".join(node.text or "" for node in cell.findall(".//m:t", main))
            else:
                node = cell.find("m:v", main)
                value = "" if node is None else node.text or ""
                if cell_type == "s" and value:
                    value = shared_strings[int(value)]
            values[index] = value
        if values:
            rows.append(values)
    if not rows:
        return pd.DataFrame()
    width = max(max(row) for row in rows) + 1
    header = [str(rows[0].get(index, "")) for index in range(width)]
    data = [[row.get(index, "") for index in range(width)] for row in rows[1:]]
    return pd.DataFrame(data, columns=header)


def species_ids_from_values(values):
    """Normalize simple and combined catalogue codes to four-digit IDs."""
    result = set()
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        if re.fullmatch(r"\d+(?:\.0+)?", text):
            result.add(str(int(float(text))).zfill(4))
            continue
        result.update(token.zfill(4) for token in re.findall(r"(?<!\d)\d{1,4}(?!\d)", text))
    return result


def load_species_ids(path, sheet_name, column="CODIGO"):
    """Load the EUTR allowlist from its catalogue workbook."""
    frame = read_xlsx_sheet(path, sheet_name)
    if column not in frame.columns:
        raise ValueError(
            f"EUTR workbook sheet {sheet_name!r} is missing column {column!r}; "
            f"found {list(frame.columns)}"
        )
    species = species_ids_from_values(frame[column])
    if not species:
        raise ValueError(f"EUTR workbook {path} does not contain usable species IDs in {column!r}.")
    return species
