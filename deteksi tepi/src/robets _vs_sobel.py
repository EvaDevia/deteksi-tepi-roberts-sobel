import imageio
import numpy as np
import matplotlib.pyplot as plt
import os

# === Path otomatis sesuai struktur folder ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image_path = os.path.join(BASE_DIR, "image", "eva devia_tepi.jpg")
output_folder = os.path.join(BASE_DIR, "result")

os.makedirs(output_folder, exist_ok=True)

# === Load Image ===
img = imageio.imread(image_path, pilmode='L')

# === Roberts Operator ===
roberts_x = np.array([[1, 0],
                      [0, -1]])

roberts_y = np.array([[0, 1],
                      [-1, 0]])

def apply_filter(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    out = np.zeros_like(image, dtype=float)

    for i in range(h - kh + 1):
        for j in range(w - kw + 1):
            region = image[i:i + kh, j:j + kw]
            out[i, j] = np.sum(region * kernel)
    return out

roberts_gx = apply_filter(img, roberts_x)
roberts_gy = apply_filter(img, roberts_y)
roberts_edge = np.sqrt(roberts_gx**2 + roberts_gy**2)

# === Sobel Operator ===
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])

sobel_y = np.array([[-1, -2, -1],
                    [0,   0,  0],
                    [1,   2,  1]])

sobel_gx = apply_filter(img, sobel_x)
sobel_gy = apply_filter(img, sobel_y)
sobel_edge = np.sqrt(sobel_gx**2 + sobel_gy**2)

# === Save Results ===
imageio.imwrite(os.path.join(output_folder, "roberts.png"), roberts_edge.astype(np.uint8))
imageio.imwrite(os.path.join(output_folder, "sobel.png"), sobel_edge.astype(np.uint8))

# === Comparison Visualization ===
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img, cmap='gray')
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Roberts Edge")
plt.imshow(roberts_edge, cmap='gray')
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Sobel Edge")
plt.imshow(sobel_edge, cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(output_folder, "comparison.png"))
plt.show()
