#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
Convertit rapport.md en fichier Word (.docx) avec mise en forme académique.
Sortie : /Users/charifa/Desktop/Rapport_Deep_Learning_EMSI.docx
"""

import re
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

INPUT_MD  = "/Users/charifa/Desktop/deep/rapport.md"
OUTPUT_DOCX = "/Users/charifa/Desktop/deep/Rapport_Deep_Learning_EMSI.docx"

doc = Document()

# --- Page margins ---
section = doc.sections[0]
section.page_width  = Inches(8.27)   # A4
section.page_height = Inches(11.69)
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)
section.left_margin   = Cm(2.5)
section.right_margin  = Cm(2.5)

# --- Default paragraph style ---
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

def set_heading_style(paragraph, level):
    colors = {1: '1F3864', 2: '2E74B5', 3: '2E74B5', 4: '404040'}
    sizes  = {1: 20, 2: 16, 3: 13, 4: 12}
    for run in paragraph.runs:
        run.bold = True
        run.font.color.rgb = RGBColor.from_string(colors.get(level, '000000'))
        run.font.size = Pt(sizes.get(level, 11))

def add_horizontal_rule(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '2E74B5')
    pBdr.append(bottom)
    pPr.append(pBdr)
    p.paragraph_format.space_after = Pt(4)

def parse_inline(run_text):
    """Return list of (text, bold, italic, code) tuples."""
    parts = []
    # Split by bold+italic, bold, italic, code
    token_re = re.compile(r'(\*\*\*(.+?)\*\*\*|\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`)')
    last = 0
    for m in token_re.finditer(run_text):
        if m.start() > last:
            parts.append((run_text[last:m.start()], False, False, False))
        if m.group(1).startswith('***'):
            parts.append((m.group(2), True, True, False))
        elif m.group(1).startswith('**'):
            parts.append((m.group(3), True, False, False))
        elif m.group(1).startswith('*'):
            parts.append((m.group(4), False, True, False))
        elif m.group(1).startswith('`'):
            parts.append((m.group(5), False, False, True))
        last = m.end()
    if last < len(run_text):
        parts.append((run_text[last:], False, False, False))
    return parts

def add_inline_runs(paragraph, text):
    for (t, bold, italic, code) in parse_inline(text):
        run = paragraph.add_run(t)
        run.bold = bold
        run.italic = italic
        if code:
            run.font.name = 'Courier New'
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)

# --- Read & process markdown ---
with open(INPUT_MD, 'r', encoding='utf-8') as f:
    lines = f.readlines()

in_code_block = False
code_lines = []
in_table = False
table_obj = None
table_headers = []

i = 0
while i < len(lines):
    raw = lines[i].rstrip('\n')

    # Code block
    if raw.strip().startswith('```'):
        if not in_code_block:
            in_code_block = True
            code_lines = []
        else:
            in_code_block = False
            # Add code block as styled paragraph
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after  = Pt(4)
            run = p.add_run('\n'.join(code_lines))
            run.font.name = 'Courier New'
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x00, 0x00, 0x80)
            # Light grey shading
            pPr = p._p.get_or_add_pPr()
            shd = OxmlElement('w:shd')
            shd.set(qn('w:val'), 'clear')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:fill'), 'F0F0F0')
            pPr.append(shd)
        i += 1
        continue

    if in_code_block:
        code_lines.append(raw)
        i += 1
        continue

    # Horizontal rule
    if raw.strip() == '---':
        add_horizontal_rule(doc)
        i += 1
        continue

    # Table detection
    if '|' in raw and raw.strip().startswith('|'):
        cells = [c.strip() for c in raw.strip().strip('|').split('|')]
        # Check if next line is separator
        if i + 1 < len(lines) and re.match(r'[\s|:\-]+', lines[i+1]):
            # Header row
            table_headers = cells
            col_count = len(cells)
            table_obj = doc.add_table(rows=1, cols=col_count)
            table_obj.style = 'Table Grid'
            hdr_cells = table_obj.rows[0].cells
            for j, h in enumerate(cells):
                hdr_cells[j].text = h
                for run in hdr_cells[j].paragraphs[0].runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                tc = hdr_cells[j]._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement('w:shd')
                shd.set(qn('w:val'), 'clear')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:fill'), '2E74B5')
                tcPr.append(shd)
            in_table = True
            i += 2   # skip separator line
            continue
        elif in_table and table_obj is not None:
            # Data row
            row_cells = table_obj.add_row().cells
            for j, c in enumerate(cells[:len(table_headers)]):
                row_cells[j].text = c
            i += 1
            continue
        else:
            in_table = False
            table_obj = None
    else:
        in_table = False

    # Headings
    m = re.match(r'^(#{1,4})\s+(.*)', raw)
    if m:
        level = len(m.group(1))
        text  = m.group(2).strip()
        # Remove markdown links/anchors from headings
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        hstyle = {1: 'Heading 1', 2: 'Heading 2', 3: 'Heading 3', 4: 'Heading 4'}.get(level, 'Heading 4')
        p = doc.add_heading(text, level=level)
        set_heading_style(p, level)
        i += 1
        continue

    # Blockquote / callout (> [!TYPE])
    if raw.startswith('>'):
        content = raw.lstrip('> ').strip()
        m2 = re.match(r'\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]', content)
        if m2:
            i += 1
            continue   # skip callout marker line, next line is content
        p = doc.add_paragraph(style='Normal')
        p.paragraph_format.left_indent = Cm(1)
        run = p.add_run(content)
        run.italic = True
        run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        i += 1
        continue

    # Bullet list
    if raw.strip().startswith('- ') or raw.strip().startswith('* '):
        text = raw.strip().lstrip('-').lstrip('*').strip()
        p = doc.add_paragraph(style='List Bullet')
        add_inline_runs(p, text)
        i += 1
        continue

    # Numbered list
    m = re.match(r'^\s*\d+\.\s+(.*)', raw)
    if m:
        p = doc.add_paragraph(style='List Number')
        add_inline_runs(p, m.group(1))
        i += 1
        continue

    # Empty line
    if raw.strip() == '':
        i += 1
        continue

    # Normal paragraph
    p = doc.add_paragraph(style='Normal')
    p.paragraph_format.space_after = Pt(6)
    add_inline_runs(p, raw.strip())
    i += 1

doc.save(OUTPUT_DOCX)
print(f"✅ Document Word généré : {OUTPUT_DOCX}")
