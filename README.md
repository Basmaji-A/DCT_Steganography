# Smart Document Scanner

A high-performance desktop application built with Python that automatically detects, straightens, and enhances document photos taken by mobile phones. It turns distorted, shadow-heavy images into laser-sharp, clean, print-ready digital documents.

---

## 🌟 Key Features

* **Automatic Document Detection:** Instantly finds the boundaries of a piece of paper, even against complex backgrounds.
* **Perspective Correction (Unwarping):** Automatically straightens and flattens tilted or skewed images into a perfect, top-down 2D view.
* **Intelligent Shadow Removal:** Uses local adaptive filtering to completely wipe away dark phone shadows and uneven room lighting.
* **High-Contrast Text Enhancement:** Converts the document background to pure white while making the text sharp black for easy reading and printing.
* **User-Friendly Interface:** Built with a sleek desktop GUI that includes live sliders to manually tweak filter sharpness in real-time.
* **Unicode Support:** Safely imports and exports files containing non-English folders or character names.

---

## 🛠️ Built With

The project utilizes standard, robust Python libraries to ensure speed and accuracy:
* **Python** - Core programming language.
* **OpenCV** - Handles all computer vision, edge detection, image flattening, and filters.
* **NumPy** - Manages image matrices and geometric coordinate math.
* **PyQt5** - Powers the Graphical User Interface (GUI) and slider interactions.

---

## 📂 Project Structure

The project separates the user interface from the image processing backend for clean, modular code:

```text
├── main.py                 # Launches the complete PyQt5 desktop application
├── core_processing.py      # Contains OpenCV logic (Detection, Warping, Enhancement)
└── README.md               # Project documentation and guide
