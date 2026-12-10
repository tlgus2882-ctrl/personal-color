import csv, glob, shutil, os, sys
from collections import Counter
from PIL import Image, ImageDraw
sys.path[:0] = [".", "web"]
from app import load_model
from fp.evaluate import top3, center_square, load_real_test, person_of

L1 = "eye nose mouth eyebrow eyebrow eyebrow nose mouth eye eye ear ear nose ear hair hair nose".split()
K = {"머리": "hair", "정수리": "hair", "귀": "ear", "눈썹": "eyebrow", "눈": "eye", "입": "mouth", "코": "nose"}
import unicodedata
KF = {"귀": "ear", "눈": "eye", "눈썹": "eyebrow", "머리카락": "hair", "입": "mouth", "코": "nose", "아님": "not_face"}
items = []
for i, f in enumerate(sorted(glob.glob("testdata/1/*.jpeg"))):
    items.append((1, f, L1[i]))
for f in sorted(glob.glob("testdata/2/*.jpg")):
    n = unicodedata.normalize("NFC", os.path.basename(f))
    items.append((2, f, next(v for k, v in K.items() if k in n)))
for p in (3, 4):  # 사람 3번부터는 사용자가 클래스 폴더로 분류해서 줌: testdata/<사람>/<한글 클래스>/*.jpeg
    for f in sorted(glob.glob(f"testdata/{p}/*/*.jpeg")):
        items.append((p, f, KF[unicodedata.normalize("NFC", os.path.basename(os.path.dirname(f)))]))

model = load_model("best.pt")
n, rows, thumbs = Counter(), [], []
for p, f, y in items:
    n[p, y] += 1
    dst = f"real_test/{y}/p{p}_{y}_{n[p, y]:02d}.jpg"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(f, dst)
    im = center_square(Image.open(dst))
    t = top3(model, im)
    rows.append([dst, f, p, y, t[0][0], round(t[0][1], 3), " ".join(c for c, _ in t), " ".join(f"{c}:{v:.1%}" for c, v in t)])
with open("real_test_results.csv", "w", newline="") as o:
    w = csv.writer(o); w.writerow("copy original person label pred prob top3 top3_pct".split()); w.writerows(rows)
assert len(load_real_test("real_test").samples) == len(items)
assert all(person_of(r[0]) == r[2] for r in rows)

def acc(rs, k=1):
    return f"{sum(r[3] in r[6].split()[:k] for r in rs)}/{len(rs)}"
print("all top1", acc(rows), "top3", acc(rows, 3))
for p in sorted({r[2] for r in rows}): print("p", p, acc([r for r in rows if r[2] == p]))
for c in sorted({r[3] for r in rows}): print(c, acc([r for r in rows if r[3] == c]))
kept = [r for r in rows if r[5] >= 0.9]; print("thr .9 answered", len(kept), "acc", acc(kept))
for i, r in enumerate(rows): print(i + 1, r[2], r[3], r[4], r[5], r[6], "" if r[3] == r[4] else "X")

# what the model sees, for checking cut-off parts
for p in sorted({r[2] for r in rows}):
    rs = [r for r in rows if r[2] == p]
    sh = Image.new("RGB", (6 * 160, ((len(rs) + 5) // 6) * 176), "white"); d = ImageDraw.Draw(sh)
    for i, r in enumerate(rs):
        x, y = i % 6 * 160, i // 6 * 176
        d.text((x + 4, y + 4), f"#{i+1} {r[3]}>{r[4]}", fill="black" if r[3] == r[4] else "red")
        sh.paste(center_square(Image.open(r[0])).resize((160, 160)), (x, y + 16))
    sh.save(f"{os.environ.get('S', '.')}/real_seen{p}.jpg", quality=55)
