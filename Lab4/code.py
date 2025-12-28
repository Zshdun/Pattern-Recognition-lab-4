import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread('Photos/mountains.jpg', cv2.IMREAD_GRAYSCALE)
# добавление шума
def salt_and_pepper_noise(image, prob=0.02):
    noisy = np.copy(image)
    black = 0
    white = 255
    probs = np.random.rand(*image.shape[:2])
    noisy[probs < (prob / 2)] = black
    noisy[probs > 1 - (prob / 2)]= white
    return noisy
noisy_img =salt_and_pepper_noise(img, prob=0.05)
# 1. Применить гауссов фильтр (σ = 1.5).
gaussian = cv2.GaussianBlur(noisy_img, (5, 5), 1.5)

# 2. Сравнить медианный и максимальный фильтры на изображении с шумом.
median = cv2.medianBlur(noisy_img, 5)
kernel = np.ones((3,3),np.uint8)
dilated = cv2.dilate(noisy_img,kernel,iterations = 1)
# Максимальный фильтр помогает устранить черный шум, однако при наличии белого шума
# фильтр только усиливает его.

# 3. Выделить границы оператором Превитта
kernelPrewittX = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
kernelPrewittY = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
img_prewittX = cv2.filter2D(img, -1, kernelPrewittX)
img_prewittY = cv2.filter2D(img, -1, kernelPrewittY)
img_prewitt = img_prewittX + img_prewittY
img_prewitt_uint8 = cv2.convertScaleAbs(img_prewitt)
plt.figure(figsize=(8, 6))
plt.imshow(img_prewitt_uint8, cmap='gray')
plt.title('Prewitt Edge Detection no noise')
plt.axis('off')
plt.show()

#4. Реализовать unsharp masking для усиления резкости.
gaussian_no_noise = cv2.GaussianBlur(img, (0, 0), 2.0)
unsharp_image = cv2.addWeighted(img, 2.0, gaussian_no_noise, -1.0, 0)

#5. Реализовать гауссов LPF и полосовой фильтр в частотной области и сравнить их действие
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
rows, cols = img.shape
crow, ccol = rows//2, cols//2
x = np.arange(cols) - ccol
y = np.arange(rows) - crow
X, Y = np.meshgrid(x, y)
D = np.sqrt(X ** 2 + Y ** 2)
D0_low = 30
D0_high = 60

H_gausslow =  np.exp(-(D ** 2) / (2 * (D0_low ** 2)))
H_gausshigh = np.exp(-(D**2) / (2 * (D0_high**2)))
H_band=H_gausshigh*H_gausslow
H_band = np.clip(H_band, 0, 1)

fshift_filtered = fshift * H_gausslow
img_back = np.fft.ifft2(np.fft.ifftshift(fshift_filtered))
gauss_lpf = np.abs(img_back)

fshift_filtered = fshift * H_band
img_back = np.fft.ifft2(np.fft.ifftshift(fshift_filtered))
img_back = np.abs(img_back)
gauss_band = (img_back / img_back.max()) * 255

plt.figure(figsize=(12, 12))
plt.subplot(331), plt.imshow(img, cmap='gray'), plt.title('Исходное'), plt.axis('off')
plt.subplot(332), plt.imshow(noisy_img, cmap='gray'), plt.title('С добавлением шума'), plt.axis('off')
plt.subplot(333), plt.imshow(gaussian, cmap='gray'), plt.title('Гауссов'), plt.axis('off')
plt.subplot(334), plt.imshow(median, cmap='gray'), plt.title('Медианный'), plt.axis('off')
plt.subplot(335), plt.imshow(dilated, cmap='gray'), plt.title('Максимальный'), plt.axis('off')
plt.subplot(336), plt.imshow(img_prewitt_uint8, cmap='gray'), plt.title('оператор Превита'), plt.axis('off')
plt.subplot(337), plt.imshow(unsharp_image, cmap='gray'), plt.title('unsharp masking'), plt.axis('off')
plt.subplot(338), plt.imshow(gauss_lpf, cmap='gray'), plt.title('Гауссов LPF'), plt.axis('off')
plt.subplot(339), plt.imshow(gauss_band, cmap='gray'), plt.title('Гауссов Полосовой фильтр'), plt.axis('off')

plt.show()
cv2.waitKey(0)
cv2.destroyAllWindows()

