#!/usr/bin/env python3
"""Convert 回转窑时序模型方案.md to .docx with embedded architecture diagrams."""

import re
import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

MD_PATH = "/Users/keweizhao/Study/time-model-finetune/docs/回转窑时序模型方案.md"
DOCX_PATH = "/Users/keweizhao/Study/time-model-finetune/docs/回转窑时序模型方案.docx"
IMG_DIR = "/Users/keweizhao/Study/time-model-finetune/docs/images"

# Image insertion: after processing section N's content, insert this image
# Section "0" = after title, before section 1
# Section "3" = after section 3, before section 4
# Section "4" = after section 4, before section 5
# Section "5" = after section 5, at end of document
IMAGE_MAP = {
    "0": ("diagram1_overall_pipeline.png", "图 1：回转窑时序模型整体流程"),
    "3": ("diagram3_feature_engineering.png", "图 2：特征工程三大支柱"),
    "4": ("diagram2_model_architecture.png", "图 3：TimesFM 模型 CI 编码与 Late Fusion 解码架构"),
    "5": ("diagram4_evaluation_lag.png", "图 4：评估指标与滞后根治机制"),
}


def set_east_asian_font(run, font_name='Microsoft YaHei'):
    """Set East Asian font for a run."""
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:eastAsia'), font_name)


def parse_inline(paragraph, text):
    """Parse **bold** markers and add formatted runs to paragraph."""
    parts = re.split(r'(\*\*.*?\*\*)', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
            set_east_asian_font(run)
        else:
            run = paragraph.add_run(part)
            set_east_asian_font(run)


def add_image(doc, image_file, caption):
    """Add a centered image with italic caption."""
    img_path = os.path.join(IMG_DIR, image_file)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(img_path, width=Inches(6.0))

    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_run = cap_p.add_run(caption)
    cap_run.font.size = Pt(10)
    cap_run.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    cap_run.italic = True
    set_east_asian_font(cap_run)
    doc.add_paragraph()  # spacer


def main():
    with open(MD_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    doc = Document()

    # Default document font
    style = doc.styles['Normal']
    style.font.name = 'Microsoft YaHei'
    style.font.size = Pt(11)
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')

    # Page margins
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    current_section = "0"

    for line in lines:
        stripped = line.strip()

        # Skip empty lines and horizontal rules
        if not stripped or stripped == '---':
            continue

        # Document title: "# ..."
        if stripped.startswith('# ') and not stripped.startswith('## '):
            title_text = stripped[2:]
            h = doc.add_heading(level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = h.add_run(title_text)
            run.font.size = Pt(22)
            run.font.color.rgb = RGBColor(0x1a, 0x1a, 0x2e)
            set_east_asian_font(run)
            # Insert overall pipeline image after title
            add_image(doc, IMAGE_MAP["0"][0], IMAGE_MAP["0"][1])
            continue

        # Section heading: "## N. ..."
        if stripped.startswith('## ') and not stripped.startswith('### '):
            heading_text = stripped[3:]
            match = re.match(r'^(\d+)\.', heading_text)
            if match:
                new_section = match.group(1)
                # Before starting new section, insert image for previous section
                if current_section in IMAGE_MAP and current_section != "0":
                    add_image(doc, IMAGE_MAP[current_section][0], IMAGE_MAP[current_section][1])
                current_section = new_section

            h = doc.add_heading(level=1)
            run = h.add_run(heading_text)
            run.font.size = Pt(16)
            run.font.color.rgb = RGBColor(0x0C, 0x44, 0x7C)
            set_east_asian_font(run)
            continue

        # Subsection heading: "### ..."
        if stripped.startswith('### '):
            heading_text = stripped[4:]
            h = doc.add_heading(level=2)
            run = h.add_run(heading_text)
            run.font.size = Pt(13)
            run.font.color.rgb = RGBColor(0x2C, 0x2C, 0x2A)
            set_east_asian_font(run)
            continue

        # Bullet list items: "* ..." or "- ..."
        if re.match(r'^[\*\-]\s+', stripped):
            clean = re.sub(r'^[\*\-]\s+', '', stripped)
            p = doc.add_paragraph(style='List Bullet')
            parse_inline(p, clean)
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        parse_inline(p, stripped)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.5

    # Insert image for the last section
    if current_section in IMAGE_MAP:
        add_image(doc, IMAGE_MAP[current_section][0], IMAGE_MAP[current_section][1])

    doc.save(DOCX_PATH)
    size_kb = os.path.getsize(DOCX_PATH) / 1024
    print(f"Document saved: {DOCX_PATH}")
    print(f"File size: {size_kb:.1f} KB")


if __name__ == '__main__':
    main()
