import numpy as np, cv2, os

np.random.seed(0)
os.makedirs("sample_data/real", exist_ok=True)
os.makedirs("sample_data/screen", exist_ok=True)

def make_real(i):
    h, w = 480, 640
    img = np.zeros((h, w, 3), np.uint8)
    # smooth natural-ish gradient + blobs + noise, no grid, no hard rectangle, no glare
    yy, xx = np.mgrid[0:h, 0:w]
    base = (np.sin(xx/80.0 + i) * 40 + np.cos(yy/60.0 + i) * 40 + 130)
    for c in range(3):
        ch = base + np.random.randn(h, w) * 8 + c * 10
        img[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    for _ in range(5):
        cx, cy, r = np.random.randint(50, w-50), np.random.randint(50, h-50), np.random.randint(20, 80)
        color = tuple(int(x) for x in np.random.randint(50, 200, 3))
        cv2.circle(img, (cx, cy), r, color, -1)
    img = cv2.GaussianBlur(img, (5,5), 1.2)
    noise = (np.random.randn(h, w, 3) * 6).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(f"sample_data/real/real_{i:02d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])

def make_screen(i):
    h, w = 480, 640
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (np.sin(xx/90.0 + i) * 40 + np.cos(yy/70.0 + i) * 40 + 130)
    for c in range(3):
        ch = base + np.random.randn(h, w) * 5 + c * 10
        img[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    # simulate pixel-grid / moire: fine periodic stripe pattern
    grid = (np.sin(xx * 1.9) * 15 + np.sin(yy * 2.3) * 15)
    img = np.clip(img.astype(np.int16) + grid[..., None].astype(np.int16), 0, 255).astype(np.uint8)
    # bezel: draw a big rectangle border (screen frame)
    margin = 25
    cv2.rectangle(img, (margin, margin), (w-margin, h-margin), (10, 10, 10), 8)
    # glare blob: bright near-white circular highlight
    cv2.circle(img, (int(w*0.7), int(h*0.3)), 35, (250, 250, 248), -1)
    img = cv2.GaussianBlur(img, (3,3), 0.6)
    noise = (np.random.randn(h, w, 3) * 3).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(f"sample_data/screen/screen_{i:02d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])

for i in range(12):
    make_real(i)
    make_screen(i)
print("done")
