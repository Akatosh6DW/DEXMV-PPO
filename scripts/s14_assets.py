"""Hash external files of the flat S14 XML, not just the XML itself."""

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


def model_assets(model):
    model = Path(model).resolve()
    root = ET.parse(model).getroot()
    compiler = root.find("compiler")
    directories = compiler is not None and any(
        compiler.get(key) for key in ("assetdir", "meshdir", "texturedir"))
    result = {}
    for node in root.iter():
        if "file" not in node.attrib:
            continue
        if node.tag not in ("mesh", "texture", "hfield"):
            raise ValueError("S14 asset audit requires a flat XML without includes or model attachments")
        path = Path(node.attrib["file"])
        if not path.is_absolute():
            if directories:
                raise ValueError("Resolve compiler asset directories before using the flat S14 audit")
            path = model.parent/path
        path = path.resolve()
        result[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(result.items()))
