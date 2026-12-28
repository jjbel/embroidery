# Ajji's Embroidery Book

Ajji filled a red book with embroidery patterns, in ink. Her granddaughter coloured them in.
This page sews them: every petal, vine and swan is laid down as separate stitches that you can zoom into.

- **The shapes** come from Ajji's ink, traced to vectors (`vectors/*.svg`).
- **The colours** come from Mom's colour versions.
- **The stitches** come from a generator. It looks at each shape and picks satin, long and short, fishbone, stem, chain, weave, French knots and so on, then lays them the way a hand would.

## See it

    python -m http.server 4173

then open <http://localhost:4173>. There is no build step for the page; three.js is in `vendor/`.

| Do this | To |
|---|---|
| Scroll, or ← → | go from cloth to cloth (each one sews itself) |
| Click, pinch, or Ctrl + wheel | zoom into the threads, up to ×70 |
| Hover while zoomed in | see which stitch it is |
| Drag the needle | sew or unpick |
| Point at a stitch name or a skein | light up only those threads |

## Files

| | |
|---|---|
| `src/` | the page: `main.js`, `shaders.js` (thread, linen, hoop), `pages.js` (titles and stitch names) |
| `data/NN.bin` | the stitches, 16 bytes each: `x0 y0 x1 y1`, time, colour, kind, width, seed, region |
| `data/index.json` | cloth colour, thread colours and counts for every page |
| `vectors/NN.svg` | Ajji's line art over flat colour shapes |
| `tools/` | the tracer and stitch generator |
| `source/` | the scans and Mom's full-size pictures; **not in git** (large, and some reference books in it belong to others) |

## Sew the pages again

    pip install numpy opencv-python scipy scikit-image numba pymupdf
    python tools/build.py            # everything, 8 pages at a time, about 3 minutes
    python tools/build.py 08 20      # just these pages
    python tools/sampler.py          # the sixteen-stitch sampler

Fonts: Rozha One and Mukta, both under the SIL Open Font Licence (see `fonts/`). three.js is MIT licensed.
