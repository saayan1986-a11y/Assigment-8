import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread("plane.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

chans = cv2.split(image)
colors = ("b", "g", "r")

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.axis("off")
plt.title("Image")

plt.subplot(1, 2, 2)
for chan, color in zip(chans, colors):
    hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    plt.fill_between(range(256), hist.flatten(), color=color, alpha=0.4)

plt.title("Normalized Color Histogram")
plt.xlim([0, 256])

plt.tight_layout()
plt.show()


