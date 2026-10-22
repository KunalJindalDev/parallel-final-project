#!/usr/bin/env python3
"""Render a Markdown report to PDF with reportlab (no pandoc/LaTeX needed).

    python3 scripts/md2pdf.py REPORT.md REPORT.pdf

Supports the subset of Markdown the course reports use: #/##/### headings, paragraphs with
**bold**, *italic* and `code`, bullet lists, pipe tables, fenced code blocks, block quotes,
horizontal rules and images (relative paths resolved against the Markdown file's directory).
"""
import argparse
import html
import os
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle)

PAGE_W, PAGE_H = letter
MARGIN = 0.8 * inch
BODY_W = PAGE_W - 2 * MARGIN

ss = getSampleStyleSheet()
S = {
    'title': ParagraphStyle('t', parent=ss['Title'], fontSize=18, leading=22, spaceAfter=6, alignment=TA_LEFT),
    'h2': ParagraphStyle('h2', parent=ss['Heading2'], fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=4),
    'h3': ParagraphStyle('h3', parent=ss['Heading3'], fontSize=11.5, leading=14, spaceBefore=9, spaceAfter=3),
    'body': ParagraphStyle('b', parent=ss['BodyText'], fontSize=9.8, leading=13, spaceAfter=6),
    'quote': ParagraphStyle('q', parent=ss['BodyText'], fontSize=9.2, leading=12, leftIndent=14, textColor=colors.HexColor('#444444'), spaceAfter=6),
    'caption': ParagraphStyle('c', parent=ss['BodyText'], fontSize=8.6, leading=11, textColor=colors.HexColor('#333333'), spaceAfter=8),
    'cell': ParagraphStyle('cell', parent=ss['BodyText'], fontSize=7.9, leading=9.6),
    'cellh': ParagraphStyle('cellh', parent=ss['BodyText'], fontSize=7.9, leading=9.6, fontName='Helvetica-Bold'),
    'code': ParagraphStyle('code', parent=ss['Code'], fontSize=7.8, leading=9.6, leftIndent=6, backColor=colors.HexColor('#f4f4f4'), spaceAfter=6),
}


def inline(text):
    """Markdown inline -> reportlab mini-HTML."""
    text = html.escape(text, quote=False)
    text = re.sub(r'`([^`]+)`', r'<font face="Courier" size="8.6">\1</font>', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<i>\1</i>', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2" color="#1a4fa0">\1</a>', text)
    return text


def table_flowable(rows):
    cells = [[Paragraph(inline(c), S['cellh'] if i == 0 else S['cell']) for c in r] for i, r in enumerate(rows)]
    ncol = max(len(r) for r in rows)
    for r in cells:
        while len(r) < ncol:
            r.append(Paragraph('', S['cell']))
    # width: proportional to the longest cell text per column, capped
    lens = [max(len(rows[i][j]) if j < len(rows[i]) else 0 for i in range(len(rows))) for j in range(ncol)]
    lens = [min(max(l, 4), 34) for l in lens]
    tot = sum(lens)
    widths = [BODY_W * l / tot for l in lens]
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8edf5')),
        ('LINEBELOW', (0, 0), (-1, 0), 0.7, colors.HexColor('#5b6b85')),
        ('LINEBELOW', (0, 1), (-1, -1), 0.25, colors.HexColor('#c9ced8')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ]))
    return t


def image_flowable(path, alt):
    ir = ImageReader(path)
    w, h = ir.getSize()
    width = min(BODY_W, 6.4 * inch)
    img = Image(path, width=width, height=width * h / w)
    img.hAlign = 'LEFT'
    cap = Paragraph('<i>Figure: %s</i>' % inline(alt), S['caption']) if alt else Spacer(1, 4)
    return KeepTogether([img, cap])


def convert(md_path, pdf_path):
    base = os.path.dirname(os.path.abspath(md_path))
    lines = open(md_path, encoding='utf-8').read().split('\n')
    story, para, bullets, table, code, quote = [], [], [], [], None, []
    title = None

    def flush_para():
        if para:
            story.append(Paragraph(inline(' '.join(para)), S['body'])); para.clear()

    def flush_bullets():
        if bullets:
            items = [ListItem(Paragraph(inline(b), S['body']), leftIndent=12) for b in bullets]
            story.append(ListFlowable(items, bulletType='bullet', start='•', leftIndent=12, bulletFontSize=8)); bullets.clear()

    def flush_table():
        if table:
            rows = [[c.strip() for c in r.strip().strip('|').split('|')] for r in table]
            rows = [r for r in rows if not all(re.fullmatch(r':?-{2,}:?', c or '') for c in r)]
            story.append(table_flowable(rows)); story.append(Spacer(1, 4)); table.clear()

    def flush_quote():
        if quote:
            story.append(Paragraph(inline(' '.join(quote)), S['quote'])); quote.clear()

    def flush_all():
        flush_para(); flush_bullets(); flush_table(); flush_quote()

    for raw in lines:
        line = raw.rstrip()
        if code is not None:
            if line.startswith('```'):
                story.append(Preformatted('\n'.join(code), S['code'])); code = None
            else:
                code.append(raw)
            continue
        if line.startswith('```'):
            flush_all(); code = []; continue
        if not line.strip():
            flush_all(); continue
        m = re.match(r'^(#{1,3})\s+(.*)', line)
        if m:
            flush_all()
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and title is None:
                title = text; story.append(Paragraph(inline(text), S['title']))
            else:
                story.append(Paragraph(inline(text), S['h2' if level <= 2 else 'h3']))
            continue
        if line.strip() in ('---', '***'):
            flush_all(); story.append(PageBreak()); continue
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)', line.strip())
        if m:
            flush_all()
            path = os.path.join(base, m.group(2))
            if os.path.exists(path):
                story.append(image_flowable(path, m.group(1)))
            else:
                story.append(Paragraph('<i>[missing image %s]</i>' % html.escape(m.group(2)), S['caption']))
            continue
        if line.lstrip().startswith('|'):
            flush_para(); flush_bullets(); flush_quote(); table.append(line); continue
        if re.match(r'^\s*[-*]\s+', line):
            flush_para(); flush_table(); flush_quote(); bullets.append(re.sub(r'^\s*[-*]\s+', '', line)); continue
        if line.startswith('>'):
            flush_para(); flush_bullets(); flush_table(); quote.append(line.lstrip('> ')); continue
        if bullets and line.startswith('  '):
            bullets[-1] += ' ' + line.strip(); continue
        flush_bullets(); flush_table(); flush_quote(); para.append(line.strip())
    flush_all()

    def footer(canvas, doc):
        canvas.saveState(); canvas.setFont('Helvetica', 8); canvas.setFillColor(colors.HexColor('#666666'))
        canvas.drawRightString(PAGE_W - MARGIN, 0.5 * inch, 'Page %d' % doc.page)
        if title:
            canvas.drawString(MARGIN, 0.5 * inch, title[:90])
        canvas.restoreState()

    doc = SimpleDocTemplate(pdf_path, pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=0.7 * inch, bottomMargin=0.75 * inch, title=title or os.path.basename(md_path))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('markdown')
    ap.add_argument('pdf')
    a = ap.parse_args()
    print('wrote', convert(a.markdown, a.pdf))
