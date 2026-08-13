"""Print the deck to PDF, one plate per landscape page.

The page CSS already has a print block sizing each section to a fixed plate; this just drives a
headless browser over the file:// URL so the data-URI images and the real font stack are used.
The light palette is forced -- a PDF has no viewer theme to follow.
"""
import sys

from playwright.sync_api import sync_playwright

SRC = "/home/cvlab19/project/jaeho/elem2design/PIPELINE_NEW/examples/pipeline_deck.html"
DST = "/home/cvlab19/project/jaeho/elem2design/PIPELINE_NEW/examples/pipeline_deck.pdf"

with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 1000},
                    color_scheme="light")          # PDFs have no theme; pin the light palette
    pg.goto("file://" + SRC, wait_until="load")
    pg.wait_for_timeout(1500)                       # let the 51 data-URI images decode
    pg.emulate_media(media="print", color_scheme="light")
    pg.pdf(path=DST, width="1500px", height="1160px",
           print_background=True, prefer_css_page_size=True,
           margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    b.close()

import os
print(f"{DST}  ({os.path.getsize(DST)/1e6:.2f} MB)")
