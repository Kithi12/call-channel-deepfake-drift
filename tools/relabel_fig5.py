"""Fig. 5: replace only the y-axis label of the original vector figure (data untouched)."""
import sys, io, matplotlib
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter
src, dst = sys.argv[1:3]
pdfmetrics.registerFont(TTFont('DV', matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'))
r = PdfReader(src); p = r.pages[0]; W, H = float(p.mediabox.width), float(p.mediabox.height)
b = io.BytesIO(); c = canvas.Canvas(b, pagesize=(W, H)); c.setFillColorRGB(1, 1, 1); c.rect(5.5, H - 113, 11.6, 107, stroke=0, fill=1)
c.setFillColorRGB(0, 0, 0); t = 'Genuine rejected (%)'; z = 8.3
c.saveState(); c.translate(13.8, H - 59.4 - pdfmetrics.stringWidth(t, 'DV', z) / 2); c.rotate(90); c.setFont('DV', z); c.drawString(0, 0, t); c.restoreState(); c.save()
o = PdfReader(io.BytesIO(b.getvalue())).pages[0]; f = o['/Resources']['/Font']
for k in [k for k in f if f[k].get_object()['/BaseFont'] == '/Helvetica']: del f[k]  # unused reportlab default, not embedded
p.merge_page(o); w = PdfWriter(); w.add_page(p); w.write(dst)
