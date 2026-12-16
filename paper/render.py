"""Typeset the reviewed manuscript. Requires Pandoc and the optional paper packages."""
import os
from pathlib import Path
import subprocess

from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from weasyprint import HTML

os.chdir(Path(__file__).resolve().parent)
base = ["pandoc", "REPORT.md", "--from=markdown", "--wrap=none"]
html = subprocess.check_output([*base, "-t", "html5"], text=True)
HTML(string='<html lang="zh-CN"><head><title>A 股宽基指数的收益率与波动率预测</title></head>'
            '<body>'+html+'</body></html>', base_url=str(Path.cwd()) + "/").write_pdf(
                "REPORT.pdf", stylesheets=["style.css"])
subprocess.run([*base, "-o", "REPORT.docx"], check=True)
doc = Document("REPORT.docx")
section = doc.sections[0]
section.page_width, section.page_height = Mm(210), Mm(297)
section.left_margin = section.right_margin = Mm(20)
section.top_margin = section.bottom_margin = Mm(20)
section.header.paragraphs[0].text = "MFM5110    /    GROUP 07                                        金融时间序列分析"
footer = section.footer.paragraphs[0]
footer.add_run("A 股宽基指数的收益率与波动率预测                                       ")
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)
styles = {s.name:s for s in doc.styles}
for name in ["Normal", "Body Text", "First Paragraph", "Heading 1", "Heading 2", "Heading 3"]:
    if name not in styles:
        continue
    style = styles[name]
    ishead = name.startswith("Heading")
    style.font.name = "Calibri"
    style.font.size = Pt({"Heading 1": 21, "Heading 2": 17, "Heading 3": 12}.get(name, 10.5))
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑" if ishead else "宋体")
    style.font.color.rgb = RGBColor.from_string("126C64" if ishead else "172E40")
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.space_before = Pt(5 if ishead else 0)
    style.paragraph_format.line_spacing = 1.15
styles["Heading 2"].paragraph_format.page_break_before = True
for table in doc.tables:
    for i, row in enumerate(table.rows):
        for cell in row.cells:
            tag = OxmlElement("w:shd")
            tag.set(qn("w:fill"), "164561" if not i else "EDF5F5" if i%2==0 else "FFFFFF")
            cell._tc.get_or_add_tcPr().append(tag)
            for p in cell.paragraphs:
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    run.font.size = Pt(9)
                    if not i:
                        run.font.color.rgb = RGBColor.from_string("FFFFFF")
for shape in doc.inline_shapes:
    shape.height = int(shape.height * Mm(134) / shape.width)
    shape.width = Mm(134)
doc.save("REPORT.docx")
