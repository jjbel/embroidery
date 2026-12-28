"""Build the stitch files.   python tools/build.py [--debug=DIR] [page ...]     (default: everything, several at once)"""
import sys, os, warnings, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def job(p, dbg):
    warnings.filterwarnings("ignore")
    import cv2, trace_page
    cv2.setNumThreads(1); t = time.time()
    if isinstance(p, str): import titles; r = trace_page.trace(p, dbg, *titles.picture(p))
    elif p > 38: import colour; r = colour.page(p, None, dbg)                # Mom hasn't coloured these yet
    else: r = trace_page.trace(p, dbg)
    return r + f"  {time.time() - t:.0f}s"


def merge():
    """one small file with every page's cloth, thread colours and counts"""
    import glob, json
    d = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/"
    m = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(d + "*.json")) if not f.endswith("index.json")}
    json.dump(m, open(d + "index.json", "w"), separators=(",", ":")); print(len(m), "pages,", sum(v["stitches"] for v in m.values()), "stitches")


if __name__ == "__main__":
    a = sys.argv[1:]; dbg = a.pop(0)[8:] if a and a[0].startswith("--debug=") else False
    pages = [int(x) if x.isdigit() else x for x in a] or ["cover", "title", "title-chain", "title-cross", "title-knot"] + list(range(3, 58))
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(min(int(os.environ.get("JOBS", 8)), len(pages))) as ex:
        fu = {ex.submit(job, p, dbg): p for p in pages}
        for f in as_completed(fu):
            try: print(f.result(), flush=True)
            except Exception as e: print("FAIL", fu[f], type(e).__name__, e, flush=True)
    import arrange                                                          # then fit the motifs to the screen
    with ProcessPoolExecutor(min(8, len(pages))) as ex:
        for s in ex.map(arrange.arrange, [p if isinstance(p, str) else f"{p:02d}" for p in pages]): print(s, flush=True)
    merge()
    if not a:                                                               # the pages after the book are made from the ones before
        import alphabet, kasuti, night
        alphabet.letters(); alphabet.wreaths(); kasuti.pair(); kasuti.sari(); night.page(); merge()
