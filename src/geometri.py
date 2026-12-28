"""geometri.py: normalisasi geometri dan penjajaran citra SIMUTEH (P10)."""
import json
import cv2
import numpy as np

PARAM_GEO = {
    "detektor": "SIFT",      # "SIFT" atau "ORB"
    "rasio_lowe": 0.75,      # uji rasio Lowe
    "ambang_ransac": 5.0,    # piksel
    "inlier_min": 15,        # syarat mutu: jumlah inlier minimum
    "rasio_inlier_min": 0.3, # syarat mutu: inlier / pasangan baik
    "ukuran_daun": (512, 256),
}


def sudut_daun(mask):
    """Sudut sumbu panjang daun (derajat) dari momen orde dua mask."""
    m = cv2.moments((mask > 0).astype(np.uint8), True)
    return 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def normalisasi_orientasi(img, mask, ukuran=None):
    """Memutar citra di pusat daun agar sumbu panjang daun mendatar, lalu memotong
    kotak pembatas dan mengubahnya ke ukuran tetap. Mengembalikan (citra, mask, sudut)."""
    ukuran = ukuran or PARAM_GEO["ukuran_daun"]
    m = cv2.moments((mask > 0).astype(np.uint8), True)
    pusat = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    a = sudut_daun(mask)
    h, w = mask.shape
    M = cv2.getRotationMatrix2D(pusat, a, 1.0)
    img_r = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask_r = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    x, y, bw, bh = cv2.boundingRect((mask_r > 0).astype(np.uint8))
    potong = lambda z, f: cv2.resize(z[y:y + bh, x:x + bw], ukuran, interpolation=f)
    return potong(img_r, cv2.INTER_AREA), potong(mask_r, cv2.INTER_NEAREST), a


def urutkan_sudut(p):
    """Urutan kiri atas, kanan atas, kanan bawah, kiri bawah."""
    p = p.reshape(4, 2).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def cari_nampan(foto):
    """Cari kuadrilateral nampan; gunakan garis tepi saat bayangan merusak Otsu."""
    hsv = cv2.cvtColor(foto, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    h, w = v.shape
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(v)
    masks = []
    for kanal in (v, clahe):
        halus = cv2.GaussianBlur(kanal, (7, 7), 0)
        _, otsu = cv2.threshold(
            halus, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        masks.append(otsu)
        masks.append(cv2.adaptiveThreshold(
            kanal, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 101, -5
        ))

    kandidat = []
    for mask in masks:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8)
        )
        kontur = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[-2]
        for c in kontur:
            if not 0.08 <= cv2.contourArea(c) / float(h * w) <= 0.98:
                continue
            hull = cv2.convexHull(c)
            perimeter = cv2.arcLength(hull, True)
            for epsilon in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = urutkan_sudut(approx)
                    kandidat.append((abs(cv2.contourArea(quad)), quad))

    def masuk_akal(quad):
        sisi = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        rasio = (sisi[0] + sisi[2]) / max(sisi[1] + sisi[3], 1e-6)
        luas = abs(cv2.contourArea(quad)) / float(h * w)
        return 1.14 <= rasio <= 1.9 and 0.39 <= luas <= 0.8

    if kandidat:
        quad = max(kandidat, key=lambda item: item[0])[1]
        if masuk_akal(quad):
            return quad

    # Pada bayangan, Otsu dapat membuang sisi nampan yang gelap. Cari empat
    # garis luar dari tepi intensitas dan gunakan perpotongannya.
    tepi = cv2.Canny(v, 25, 75, L2gradient=True)
    for ambang in (85, 65, 45):
        garis = cv2.HoughLinesP(
            tepi, 1, np.pi / 180, threshold=ambang,
            minLineLength=100, maxLineGap=50
        )
        if garis is None:
            continue
        horizontal, vertikal = [], []
        for seg in garis.reshape(-1, 4):
            x1, y1, x2, y2 = map(float, seg)
            panjang = np.hypot(x2 - x1, y2 - y1)
            sudut = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            sudut = min(sudut, 180 - sudut)
            if sudut <= 25 and panjang >= 0.3 * w:
                y_tengah = (
                    y1 + (y2 - y1) * (w / 2 - x1) / (x2 - x1)
                    if abs(x2 - x1) > 1e-6 else (y1 + y2) / 2
                )
                horizontal.append((y_tengah, seg.astype(float)))
            elif 65 <= sudut <= 90 and panjang >= 0.3 * h:
                x_tengah = (
                    x1 + (x2 - x1) * (h / 2 - y1) / (y2 - y1)
                    if abs(y2 - y1) > 1e-6 else (x1 + x2) / 2
                )
                vertikal.append((x_tengah, seg.astype(float)))

        atas = [g for g in horizontal if 0 < g[0] < 0.35 * h]
        bawah = [g for g in horizontal if 0.65 * h < g[0] < h]
        kiri = [g for g in vertikal if 0 < g[0] < 0.35 * w]
        kanan = [g for g in vertikal if 0.65 * w < g[0] < w]
        if not all((atas, bawah, kiri, kanan)):
            continue
        segmen = [
            min(atas, key=lambda g: g[0])[1],
            max(bawah, key=lambda g: g[0])[1],
            min(kiri, key=lambda g: g[0])[1],
            max(kanan, key=lambda g: g[0])[1],
        ]

        def potong_garis(a, b):
            x1, y1, x2, y2 = a
            x3, y3, x4, y4 = b
            matriks = np.array([
                [y2 - y1, x1 - x2],
                [y4 - y3, x3 - x4],
            ], dtype=float)
            nilai = np.array([
                x1 * y2 - y1 * x2,
                x3 * y4 - y3 * x4,
            ], dtype=float)
            try:
                return np.linalg.solve(matriks, nilai)
            except np.linalg.LinAlgError:
                return None

        titik = [
            potong_garis(segmen[0], segmen[2]),
            potong_garis(segmen[0], segmen[3]),
            potong_garis(segmen[1], segmen[3]),
            potong_garis(segmen[1], segmen[2]),
        ]
        if any(p is None for p in titik):
            continue
        quad = np.asarray(titik, dtype=np.float32)
        if np.any(quad[:, 0] < 0) or np.any(quad[:, 0] >= w):
            continue
        if np.any(quad[:, 1] < 0) or np.any(quad[:, 1] >= h):
            continue
        return quad
    return None


def luruskan_nampan(foto, sudut, ukuran=(640, 480)):
    w, h = ukuran
    H = cv2.getPerspectiveTransform(sudut, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(foto, H, (w, h)), H


def jajarkan(img1, img2, p=None):
    """Mencari H yang memetakan img1 ke img2: titik kunci, uji rasio Lowe, RANSAC.
    Mengembalikan kamus berisi H, jumlah pasangan, inlier, rasio inlier, dan status layak."""
    p = {**PARAM_GEO, **(p or {})}
    g1, g2 = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if i.ndim == 3 else i for i in (img1, img2)]
    if p["detektor"] == "ORB":
        det, norma = cv2.ORB_create(2000), cv2.NORM_HAMMING
    else:
        det, norma = cv2.SIFT_create(), cv2.NORM_L2
    k1, d1 = det.detectAndCompute(g1, None)
    k2, d2 = det.detectAndCompute(g2, None)
    hasil = {"H": None, "baik": 0, "inlier": 0, "rasio_inlier": 0.0, "layak": False,
             "kp1": k1, "kp2": k2, "pasangan": []}
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return hasil
    pasang = cv2.BFMatcher(norma).knnMatch(d1, d2, k=2)
    baik = [m for m, n in (q for q in pasang if len(q) == 2) if m.distance < p["rasio_lowe"] * n.distance]
    hasil.update(baik=len(baik), pasangan=baik)
    if len(baik) < 4:
        return hasil
    p1 = np.float32([k1[m.queryIdx].pt for m in baik])
    p2 = np.float32([k2[m.trainIdx].pt for m in baik])
    H, mk = cv2.findHomography(p1, p2, cv2.RANSAC, p["ambang_ransac"])
    if H is None:
        return hasil
    inlier = int(mk.sum())
    hasil.update(H=H, inlier=inlier, rasio_inlier=inlier / len(baik), mask_inlier=mk.ravel().astype(bool),
                 layak=inlier >= p["inlier_min"] and inlier / len(baik) >= p["rasio_inlier_min"])
    return hasil


def galat_reproyeksi(H, H_benar, w, h, n=9):
    """Rata-rata jarak (piksel) titik kisi yang dipetakan H dan H sebenarnya."""
    xs, ys = np.meshgrid(np.linspace(0, w, n), np.linspace(0, h, n))
    P = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    a, b = H_benar @ P, H @ P
    return float(np.sqrt(((a[:2] / a[2] - b[:2] / b[2]) ** 2).sum(0)).mean())


def simpan_param(p, path="../hasil/param_geometri.json"):
    with open(path, "w") as f:
        json.dump({**PARAM_GEO, **p}, f, indent=2)
