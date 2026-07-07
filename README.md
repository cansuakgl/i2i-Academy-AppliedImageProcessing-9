# License Plate OCR with OpenCV

This project detects a visible license plate in a car image, crops the plate, runs OCR, and prints the recognized plate string in the terminal.

## Demo


![Demo](docs/demo.gif)


## Setup

Install the Python packages:

```powershell
pip install -r requirements.txt
```

If you want to use `pytesseract`, install the Tesseract OCR application and make sure it is available in your system `PATH`.

## Run

1. Put your car image in `docs/` and name it `sample.jpeg`, `sample.jpg`, `sample.png`, or `sample.bmp`.
2. Run:

```powershell
python src/main.py
```

If you want to force a specific OCR engine, change `OCR_ENGINE` at the top of [src/main.py](/C:/Users/PC1/Desktop/AppliedImageProcessing/src/main.py:1) to `"easyocr"` or `"pytesseract"`.

## What the script does

1. Loads the image with OpenCV.
2. Converts it to grayscale.
3. Applies blur to reduce noise.
4. Runs Canny edge detection for debugging output.
5. Builds a more standard plate mask using morphology and x-gradient emphasis.
6. Finds rectangular contours that look like license plate regions.
7. Crops the top candidate regions from the original image.
8. Tries OCR on several processed versions of each crop.
9. Chooses the region whose OCR result looks most like a license plate.
10. Prints the final recognized plate string to the terminal.

