import os
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

def markdown_to_docx(md_path, docx_path):
    doc = Document()
    
    # Define styles and palette (Clinical Emerald/Teal look)
    PRIMARY_COLOR = RGBColor(5, 150, 105) # Emerald
    SECONDARY_COLOR = RGBColor(13, 148, 136) # Teal
    TEXT_COLOR = RGBColor(31, 41, 55) # Dark Grey
    
    # Configure Normal Style
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Arial'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = TEXT_COLOR
    
    # Add Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("DlModEva: Enterprise-Grade Medical AI Evaluation Platform")
    title_run.font.size = Pt(22)
    title_run.font.bold = True
    title_run.font.color.rgb = PRIMARY_COLOR
    
    # Add Subtitle
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle.add_run("Presentation & Technical Explanation Guide")
    sub_run.font.size = Pt(16)
    sub_run.font.italic = True
    sub_run.font.color.rgb = SECONDARY_COLOR
    
    doc.add_paragraph() # spacing
    
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Simple markdown parser
    lines = content.split('\n')
    in_code_block = False
    code_text = []
    
    for line in lines:
        stripped = line.strip()
        
        # Code block handler
        if stripped.startswith('```'):
            if in_code_block:
                # End of code block, write it
                in_code_block = False
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.5)
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(6)
                run = p.add_run('\n'.join(code_text))
                run.font.name = 'Courier New'
                run.font.size = Pt(9.5)
                run.font.color.rgb = RGBColor(75, 85, 99)
                code_text = []
            else:
                in_code_block = True
            continue
            
        if in_code_block:
            code_text.append(line)
            continue
            
        # Headers
        if stripped.startswith('# '):
            text = stripped[2:]
            # We already have title, skip main title if duplicated
            if "DlModEva" in text and "Presentation" in text:
                continue
            h = doc.add_heading(text, level=1)
            h.runs[0].font.color.rgb = PRIMARY_COLOR
            h.runs[0].font.bold = True
            h.paragraph_format.space_before = Pt(18)
            h.paragraph_format.space_after = Pt(6)
            continue
            
        if stripped.startswith('## '):
            text = stripped[3:]
            h = doc.add_heading(text, level=2)
            h.runs[0].font.color.rgb = SECONDARY_COLOR
            h.runs[0].font.bold = True
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(4)
            continue
            
        if stripped.startswith('### '):
            text = stripped[4:]
            h = doc.add_heading(text, level=3)
            h.runs[0].font.color.rgb = TEXT_COLOR
            h.runs[0].font.bold = True
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(2)
            continue
            
        if stripped.startswith('#### '):
            text = stripped[5:]
            h = doc.add_heading(text, level=4)
            h.runs[0].font.color.rgb = TEXT_COLOR
            h.runs[0].font.bold = True
            h.runs[0].font.italic = True
            h.paragraph_format.space_before = Pt(8)
            h.paragraph_format.space_after = Pt(2)
            continue
            
        # Lists
        if stripped.startswith('* ') or stripped.startswith('- ') or (stripped.startswith('1. ') or stripped.startswith('2. ') or stripped.startswith('3. ') or stripped.startswith('4. ') or stripped.startswith('5. ')):
            is_bullet = stripped.startswith('* ') or stripped.startswith('- ')
            text = stripped[2:] if is_bullet else stripped[3:]
            p = doc.add_paragraph(style='List Bullet' if is_bullet else 'List Number')
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, text)
            continue
            
        # Blockquotes
        if stripped.startswith('> '):
            text = stripped[2:]
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.4)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            run = p.add_run(text)
            run.font.italic = True
            run.font.color.rgb = RGBColor(107, 114, 128)
            continue
            
        # Dividers
        if stripped == '---':
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run("____________________________________________________")
            run.font.color.rgb = RGBColor(209, 213, 219)
            continue
            
        # Normal paragraphs
        if stripped:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            _add_formatted_runs(p, stripped)

    doc.save(docx_path)
    print(f"Successfully saved docx to {docx_path}")

def _add_formatted_runs(paragraph, text):
    # Process inline formatting like **bold** or `code` or [link](url)
    parts = re.split(r'(\*\*.*?\*\*|`.*?`|\[.*?\]\(.*?\))', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            run = paragraph.add_run(part[2:-2])
            run.font.bold = True
        elif part.startswith('`') and part.endswith('`'):
            run = paragraph.add_run(part[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(220, 38, 38) # Reddish monospace for code
        elif part.startswith('[') and ']' in part and '(' in part and part.endswith(')'):
            # Parse link [text](url)
            match = re.match(r'\[(.*?)\]\((.*?)\)', part)
            if match:
                link_text = match.group(1)
                run = paragraph.add_run(link_text)
                run.font.underline = True
                run.font.color.rgb = RGBColor(37, 99, 235) # Blue for link
        else:
            paragraph.add_run(part)

if __name__ == '__main__':
    md_file = r"C:\Users\nires\.gemini\antigravity\brain\9e207da6-823c-4d44-8150-f5b7d92bcda6\presentation_guide.md"
    docx_file = r"c:\Users\nires\Documents\mcamjor\presentation_guide.docx"
    markdown_to_docx(md_file, docx_file)
