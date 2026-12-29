Answers & Design Decisions

1. The colour image has shape (height, width, 3) because each pixel holds 3 channels (Blue, Green, Red). The grayscale copy has shape (height, width) because each pixel stores 1 brightness intensity value.
2. In the colour image, img[100, 150] prints a 3-value array in **BGR** order (`[Blue, Green, Red]`, each `0–255`), not RGB. In the grayscale image, it prints a single integer from `0` (black) to `255` (white).
3. cv.imread()` returns `None` instead of raising an exception. The script checks `if img is None:` right after loading and raises a `FileNotFoundError` before calling any image operations.
4. 100×100 loses fine fur and facial detail, while `600×600` preserves the most detail at higher memory and compute cost (`4×` the pixels of `300×300`). I chose **`300×300`** for a model as a practical trade-off between feature clarity and speed.
5. Forcing a wide, short shape stretches the pet horizontally and squashes it vertically. Distorted proportions can hurt model accuracy when shapes and ratios (such as ear or snout geometry) matter.
6. As the kernel size grows, each pixel averages over a wider neighborhood. `(3, 3)` removes tiny speckles, `(9, 9)` smooths background texture while keeping the pet silhouette clear (chosen setting), and `(21, 21)` heavily blurs important boundaries.
7. Higher thresholds require stronger intensity gradients to count as edges. `(50, 100)` captures many noisy texture lines, `(100, 200)` balances outline detail and cleanliness (chosen setting), and `(200, 300)` keeps only the strongest edges and breaks weaker contours.
8. Running Canny on the `(9, 9)` blurred image gives cleaner edges because smoothing suppresses high-frequency fur and background noise before gradients are computed.
