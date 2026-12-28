# Ajji's Embroidery Book

Ajji filled a red book with embroidery patterns, in ink. Her granddaughter coloured them in.
This page sews them: every petal, vine and swan is laid down as separate stitches that you can zoom into.

- **The shapes** come from Ajji's ink, traced to vectors (`vectors/*.svg`).
- **The colours** come from Mom's colour versions (pages 3 to 38). Pages 39 to 57 have no colour version yet, so theirs are chosen in `tools/colour.py`.
- **The stitches** come from a generator. It looks at each shape and picks satin, long and short, fishbone, stem, chain, weave, French knots and so on, then lays them the way a hand would.

## See it

    python -m http.server 4173

then open <http://localhost:4173>, or <http://localhost:4173/phone.html> for the phone layout in a phone-sized frame. There is no build step for the page; three.js is in `vendor/`.

| Do this | To |
|---|---|
| Scroll, or ← → | go from cloth to cloth (each one sews itself) |
| Ctrl + scroll, pinch, or + − | zoom into the threads under the cursor, up to ×70 |
| Scroll or drag while zoomed in | move over the cloth; Esc shows it all again |
| Hover while zoomed in | see which stitch it is |
| Lamp, or L | put out the light and carry a lamp |
| Threads and stitches | light up one thread or one stitch, or drag the needle to unpick |

After the book come a monogram maker, two pages in Kasuti, and a last page by lamplight.

## Files

| | |
|---|---|
| `src/` | the page: `main.js`, `shaders.js` (thread, satin, linen, hoop), `pages.js` (titles and stitch names), `monogram.js` |
| `data/NN.bin` | the stitches, 16 bytes each: `x0 y0 x1 y1`, time, colour, kind, width, seed, motif |
| `data/index.json` | cloth colour, thread colours, counts, and where each motif goes on four screen shapes |
| `vectors/NN.svg` | Ajji's line art over flat colour shapes |
| `tools/` | `trace_page.py` traces and sews, `colour.py` colours pages 39 to 57, `arrange.py` fits the motifs to the screen, `alphabet.py`, `kasuti.py` and `night.py` make the pages after the book |
| `source/` | the scans and Mom's full-size pictures; **not in git** (large, and some reference books in it belong to others) |

## Sew the pages again

    pip install numpy opencv-python scipy scikit-image numba pymupdf
    python tools/build.py            # everything, 8 pages at a time, about 6 minutes
    python tools/build.py 08 20      # just these pages
    python tools/sampler.py          # the sixteen-stitch sampler, then: python tools/arrange.py sampler

## Publish

GitHub Pages serves the `gh-pages` branch, which is a copy of `main`:

    git push origin main && git push origin main:gh-pages

Fonts: Rozha One and Mukta, both under the SIL Open Font Licence (see `fonts/`). three.js is MIT licensed.
