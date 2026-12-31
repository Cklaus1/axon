#!/usr/bin/env python3
import argparse, zipfile, tempfile, os, sys
IOCS = ["pegasus","predator","graphite","com.apple.springboard","mvt"]
def scan_zip(path):
    hits=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            try: data=z.read(name).decode(errors="ignore").lower()
            except Exception: continue
            for ioc in IOCS:
                if ioc in data: hits.append((name,ioc))
    return hits
def self_test():
    with tempfile.TemporaryDirectory() as d:
        bad=os.path.join(d,"bad.zip"); clean=os.path.join(d,"clean.zip")
        with zipfile.ZipFile(bad,"w") as z: z.writestr("bugreport.txt","pegasus predator graphite detected")
        with zipfile.ZipFile(clean,"w") as z: z.writestr("bugreport.txt","clean device log")
        assert scan_zip(bad), "expected IOC hits"
        assert not scan_zip(clean), "clean zip flagged"
    print("WAVE_L6_ANDROID_MVT_PASS")
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--self-test",action="store_true"); ap.add_argument("--bugreport"); a=ap.parse_args()
    if a.self_test: self_test()
    elif a.bugreport:
        hits=scan_zip(a.bugreport); print(hits if hits else "CLEAN"); sys.exit(1 if hits else 0)
    else: ap.print_help(); sys.exit(2)
if __name__=="__main__": main()
