# Lesson 1 — Images are just arrays of numbers

## The idea
A computer doesn't "see" a leaf. It sees a grid of numbers.

- A color photo is a 3-D array: **height × width × 3**. The 3 is the **channels**: Red, Green, Blue.
- Each value is usually 0–255 (0 = none of that color, 255 = full).
- A 224×224 photo is therefore 224 × 224 × 3 = **150,528 numbers**. A vision model is a function that turns those numbers into "tomato early blight: 87%".

```
pixel at row 10, col 20  ->  img[10, 20]      = [ 34, 120,  45]   (a green-ish pixel)
                                                 R    G    B
```

So cropping, resizing, and flipping are just array operations. Slicing `img[0:100, 0:100]` is a crop. `img[:, ::-1]` is a horizontal flip. This matters because:
1. models need a **fixed input size** (we'll use 224×224), so every photo gets resized/cropped;
2. **augmentation** (random flips, crops, brightness changes) is how we teach the model that a leaf is still the same disease when the photo is taken differently;
3. the app on the phone must do **exactly** the same preprocessing as training, or accuracy silently collapses (lesson 11).

**NumPy** is the Python library for these arrays. **Pillow (PIL)** loads image files.

## Setup
Use Google Colab (free, nothing to install): https://colab.research.google.com → New notebook.
Save it as `ml/notebooks/01_images.ipynb` in this project when done (File → Download .ipynb).

Get one photo of a leaf: take one of a plant in your yard, or any leaf photo. Upload it in Colab with the 📁 panel on the left.

## Your task
In the notebook, write code that:
1. Loads the image with Pillow and converts it to a NumPy array. Print its `.shape` and `.dtype`.
2. Prints the RGB values of the center pixel.
3. Computes the **average** R, G, and B over the whole image. Is green the highest? Why or why not?
4. **Crops** the center square of the image using array slicing only (no Pillow crop function).
5. **Flips** it horizontally using slicing only.
6. Makes it **brighter** by multiplying by 1.5, then fixes the problem you'll hit (hint: what happens above 255? look at `np.clip` and `.astype`).
7. Resizes the cropped square to 224×224 (Pillow's `.resize` is fine here).
8. Shows the original and your 3 edited versions side by side with `matplotlib` (`plt.subplots(1, 4)`).

Useful pieces: `from PIL import Image`, `import numpy as np`, `np.array(img)`, `Image.fromarray(arr)`, `arr.mean(axis=(0, 1))`, `import matplotlib.pyplot as plt`, `plt.imshow`.

## Done when
- [ ] Shape prints as `(H, W, 3)` and you can explain each number.
- [ ] The 4-panel figure shows original / cropped / flipped / brightened.
- [ ] Your brightened image looks brighter, not like garbage colors (if it does, that's the step-6 bug — great, you found it!).

## Experiments (after it works)
- Swap the channels: `arr[:, :, ::-1]`. What happened to the colors, and why?
- Convert to grayscale with `img.convert("L")`. What's the new shape?
- Set the red and blue channels to 0. What does a "green-only" leaf look like? Do disease spots stand out more or less?

## My notes / reflections
_(write what surprised you, what confused you, questions for next time)_
