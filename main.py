# Import required modules from PyQt5 for building the Graphical User Interface (GUI)
from PyQt5 import QtWidgets, QtGui, QtCore
import sys          # System-specific parameters and functions
import cv2          # OpenCV library for computer vision and image processing
import numpy as np  # NumPy for numerical and matrix operations
import os           # Operating system interface for file paths

def order_points(pts):
    """ Rearranges 4 corner points into a fixed order: Top-Left, Top-Right, Bottom-Right, Bottom-Left """
    pts = pts.reshape(4, 2)              # Reshape the input points array to a 4x2 matrix
    rect = np.zeros((4, 2), dtype="float32") # Initialize a 4x2 matrix with zeros to hold ordered points
    
    cx, cy = np.mean(pts, axis=0)        # Calculate the center (mean) X and Y coordinates of the 4 points
    
    # Loop through each point and classify its position relative to the center (cx, cy)
    for pt in pts:
        if pt[0] < cx and pt[1] < cy:
            rect[0] = pt # Top-Left point (X and Y are less than center)
        elif pt[0] > cx and pt[1] < cy:
            rect[1] = pt # Top-Right point (X is greater, Y is less than center)
        elif pt[0] > cx and pt[1] > cy:
            rect[2] = pt # Bottom-Right point (X and Y are greater than center)
        elif pt[0] < cx and pt[1] > cy:
            rect[3] = pt # Bottom-Left point (X is less, Y is greater than center)
            
    return rect # Return the correctly ordered coordinates

def four_point_transform(image, pts):
    """ Straightens/warps an image based on 4 detected corner points (Perspective Transform) """
    rect = order_points(pts)             # Order the 4 points consistently
    (tl, tr, br, bl) = rect              # Unpack the ordered corners

    # Calculate the distance between bottom-right and bottom-left points
    widthA = np.linalg.norm(br - bl)
    # Calculate the distance between top-right and top-left points
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))  # Use the maximum width to avoid distortion

    if maxWidth < 100: 
        maxWidth = image.shape[1]        # Fallback to original image width if calculated width is too small

    # Calculate the distance between top-right and bottom-right points
    heightA = np.linalg.norm(tr - br)
    # Calculate the distance between top-left and bottom-left points
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB)) # Use the maximum height to avoid distortion
    
    if maxHeight < 100: 
        maxHeight = image.shape[0]       # Fallback to original image height if calculated height is too small

    # Define the destination coordinates for a perfectly flat top-down view
    dst = np.array([
        [0, 0],                          # Top-Left target
        [maxWidth - 1, 0],               # Top-Right target
        [maxWidth - 1, maxHeight - 1],   # Bottom-Right target
        [0, maxHeight - 1]               # Bottom-Left target
    ], dtype="float32")

    # Calculate the transformation matrix map from source to destination
    M = cv2.getPerspectiveTransform(rect, dst)
    # Apply the perspective transformation to warp and straighten the document image
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), flags=cv2.INTER_CUBIC)
    return warped # Return the corrected/straightened document image

def auto_detect_document(image):
    """ Automatically detects paper contours using color masking and fits a 4-corner boundary """
    orig = image.copy()                  # Keep a copy of the original high-resolution image
    h_orig, w_orig = image.shape[:2]     # Get original image height and width
    
    target_width = 600                   # Set a standard width to resize for faster processing
    target_height = int(target_width * h_orig / w_orig) # Calculate aspect-ratio matched height
    img = cv2.resize(image, (target_width, target_height)) # Resize image for efficient detection
    
    # Calculate scaling ratios to map coordinates back to the original big image
    ratio_x = w_orig / float(target_width)
    ratio_y = h_orig / float(target_height)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) # Convert image color space from BGR to HSV
    lower_white = np.array([0, 0, 100])        # Lower bounds for detecting white/bright paper
    upper_white = np.array([180, 50, 255])     # Upper bounds for detecting white/bright paper
    mask = cv2.inRange(hsv, lower_white, upper_white) # Create a binary mask isolating white regions
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)) # Create a 5x5 structural kernel
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)     # Close small gaps/holes inside the mask

    # Find boundaries/contours of shapes within the binary mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True) # Sort contours by area size, largest first

    screenCnt = None # Initialize variable to hold document corners

    if len(contours) > 0:
        peri = cv2.arcLength(contours[0], True) # Calculate perimeter of the largest contour
        approx = cv2.approxPolyDP(contours[0], 0.02 * peri, True) # Simplify contour shape to a polygon
        
        if len(approx) == 4:
            screenCnt = approx            # If the polygon has 4 sides, we successfully found the paper corners
        else:
            # Fallback: if not exactly 4 sides, draw a tight bounding rectangle around it
            rect_box = cv2.minAreaRect(contours[0])
            box = cv2.boxPoints(rect_box) # Get the 4 corner coordinates of the rectangle
            screenCnt = np.int64(box)     # Save these corners

    if screenCnt is not None:
        pts = screenCnt.reshape(4, 2).astype("float32") # Reshape corners array to a 4x2 structure
        pts[:, 0] *= ratio_x              # Scale X coordinates back to the original large image size
        pts[:, 1] *= ratio_y              # Scale Y coordinates back to the original large image size
        
        warped = four_point_transform(orig, pts) # Apply the transformation to crop and straighten document
        
        # If the output image is wider than it is tall, rotate it to portrait mode
        if warped.shape[1] > warped.shape[0]:
            warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
        return warped # Return the auto-cropped and aligned document

    return orig # Return original image if detection failed

def enhance_document(image, block_size=25, C=10):
    """ Converts the document to a crisp, high-contrast black-and-white scan view """
    if block_size % 2 == 0:
        block_size += 1                  # Ensure block size is an odd number (required by OpenCV thresholding)
    if block_size < 3:
        block_size = 3                   # Ensure minimum block size is 3

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # Convert the document image to Grayscale
    # Apply Adaptive Thresholding to separate text cleanly from non-uniform backgrounds
    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Use Gaussian weighted average of neighborhood pixels
        cv2.THRESH_BINARY,               # Convert pixels to pure black or pure white
        block_size,                      # Neighborhood size used to calculate the local threshold
        C                                # Constant subtracted from the calculated mean/weighted mean
    )

    kernel = np.ones((2, 2), np.uint8)   # Create a 2x2 matrix filter
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel) # Remove small noise/dots using morphological opening
    return cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR) # Convert back to 3 channels to display correctly in GUI

# ---------- PyQt5 GUI ----------

class DocScannerApp(QtWidgets.QMainWindow):
    """ Main GUI Application Class using PyQt5 """
    def __init__(self):
        super().__init__()
        self.original = None             # Variable to store loaded original image
        self.doc_aligned = None           # Variable to store aligned/warped image
        self.processed = None            # Variable to store final enhanced image
        self.block_size = 25             # Initial default block size value for enhancement
        self.C = 10                      # Initial default C value for thresholding offset
        self.init_ui()                   # Initialize and build the user interface

    def init_ui(self):
        self.setWindowTitle("Smart Document Scanner - Large High-Res Display") # Set main window title
        
        self.resize(1400, 850)            # Set initial default size of the window

        central = QtWidgets.QWidget()    # Create a central container widget
        main_layout = QtWidgets.QHBoxLayout(central) # Use horizontal layout split into left and right sides

        view_layout = QtWidgets.QVBoxLayout() # Create vertical layout on the left to show the images
        
        self.lbl_orig = QtWidgets.QLabel("Original / Aligned View") # Create placeholder label for original image
        self.lbl_proc = QtWidgets.QLabel("Enhanced High-Res Output") # Create placeholder label for enhanced output
        
        self.lbl_orig.setAlignment(QtCore.Qt.AlignCenter) # Center-align original view label content
        self.lbl_proc.setAlignment(QtCore.Qt.AlignCenter) # Center-align enhanced view label content
        
        # Apply modern CSS styles to look sleek and readable
        self.lbl_orig.setStyleSheet("background-color: #1a1a1a; color: #8c8c8c; border: 2px solid #333; font-size: 16px;")
        self.lbl_proc.setStyleSheet("background-color: #1a1a1a; color: #8c8c8c; border: 2px solid #333; font-size: 16px;")

        # Allow the image viewing panels to dynamically expand and fill up available space
        self.lbl_orig.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.lbl_proc.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        # Assemble the viewing column with text titles and labels
        view_layout.addWidget(QtWidgets.QLabel("<b>Original / Aligned Result:</b>"))
        view_layout.addWidget(self.lbl_orig, 1) # Set equal stretch factor 1
        view_layout.addWidget(QtWidgets.QLabel("<b>Enhanced Filter Result:</b>"))
        view_layout.addWidget(self.lbl_proc, 1) # Set equal stretch factor 1

        ctrl_layout = QtWidgets.QVBoxLayout() # Create vertical layout on the right side for buttons/sliders
        
        button_style = "font-size: 14px; padding: 10px; font-weight: bold;" # Define styling rule for buttons
        
        # Instantiate utility control buttons
        btn_open = QtWidgets.QPushButton("Open Image")
        btn_detect = QtWidgets.QPushButton("Auto Detect & Align")
        btn_enhance = QtWidgets.QPushButton("Enhance Document")
        btn_reset = QtWidgets.QPushButton("Reset")

        # Apply standard styles across all the application buttons
        for btn in [btn_open, btn_detect, btn_enhance, btn_reset]:
            btn.setStyleSheet(button_style)

        # Link click events of buttons to their corresponding backend functions
        btn_open.clicked.connect(self.open_image)
        btn_detect.clicked.connect(self.auto_detect_page)
        btn_enhance.clicked.connect(self.apply_enhancement)
        btn_reset.clicked.connect(self.reset_all)

        # Append control buttons to the vertical layout side panel
        ctrl_layout.addWidget(btn_open)
        ctrl_layout.addWidget(btn_detect)
        ctrl_layout.addWidget(btn_enhance)
        ctrl_layout.addWidget(btn_reset)

        ctrl_layout.addSpacing(25)       # Add a blank spacing gap between components
        ctrl_layout.addWidget(QtWidgets.QLabel("Adaptive Threshold Block Size")) # Description label for block size slider

        # Configure horizontal UI slider to tweak the filter block size dynamically
        self.slider_block = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_block.setRange(3, 51)  # Set threshold scale range from minimum 3 to maximum 51
        self.slider_block.setValue(self.block_size) # Default placement matching preset attribute
        self.slider_block.setSingleStep(2) # Enforce increments by step of two to keep values odd
        self.slider_block.valueChanged.connect(self.update_block_size) # Event link triggered upon adjusting slider position
        ctrl_layout.addWidget(self.slider_block) # Add slider to layout

        ctrl_layout.addWidget(QtWidgets.QLabel("Adaptive Threshold C (offset)")) # Description label for offset slider
        
        # Configure horizontal UI slider to tweak the background noise filter offset parameter (C)
        self.slider_C = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_C.setRange(0, 20)      # Set offset range between 0 and 20
        self.slider_C.setValue(self.C)     # Default value matching preset attribute
        self.slider_C.valueChanged.connect(self.update_C) # Event link triggered upon adjusting slider position
        ctrl_layout.addWidget(self.slider_C) # Add slider to layout

        ctrl_layout.addStretch()         # Push up all components by adding an elastic empty space at the bottom
        
        # Merge views layout (taking 4 parts) and controls layout (taking 1 part) to build interface structure
        main_layout.addLayout(view_layout, 4)
        main_layout.addLayout(ctrl_layout, 1)
        self.setCentralWidget(central)   # Mount container onto primary main window layout

        # Setup conventional top system File Menu bar drop-down configurations
        file_menu = self.menuBar().addMenu("&File")
        act_open = QtWidgets.QAction("Open", self)
        act_save = QtWidgets.QAction("Save Processed As...", self)
        act_exit = QtWidgets.QAction("Exit", self)

        # Bind top system menu tray triggers to respective operational logic loops
        act_open.triggered.connect(self.open_image)
        act_save.triggered.connect(self.save_processed)
        act_exit.triggered.connect(self.close)

        # Assemble items sequentially under parent system File Menu option group
        file_menu.addAction(act_open)
        file_menu.addAction(act_save)
        file_menu.addSeparator()          # Horizontal divider bar line separation element
        file_menu.addAction(act_exit)

    def open_image(self):
        """ Handles launching OS File explorer dialog selection window to import images safely """
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if path:
            # Read image file safely using numpy to support folders named with non-English characters (Unicode support)
            self.original = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.doc_aligned = None       # Clean up previous operations references
            self.processed = None         # Clean up previous operations references
            self.show_image(self.lbl_orig, self.original) # Output newly loaded image inside display panel
            self.lbl_proc.clear()         # Clear opposite target placeholder text fields 
            self.lbl_proc.setText("Enhanced High-Res Output") # Reset string placeholder display state

    def show_image(self, label, img):
        """ Scales and renders OpenCV matrix data inside standard PyQt Label UI container handles """
        if img is None:
            return                       # Halt execution safety checkpoint validation
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Re-order OpenCV standard BGR to matching PyQt standard RGB
        h, w, ch = rgb.shape             # Extract physical dimension configurations data
        bytes_per_line = ch * w          # Compute data layout line allocation parameters
        # Wrap underlying matrix array structure directly inside native QImage raw buffer instance
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        
        # Calculate maximum display bounds fallback threshold limits
        target_w = label.width() if label.width() > 0 else 800
        target_h = label.height() if label.height() > 0 else 400
        
        # Convert QImage to QPixmap graphics asset container and scale it smoothly to fit the window panel
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            target_w,
            target_h,
            QtCore.Qt.KeepAspectRatio,   # Keep aspect ratio to prevent squeezed or stretched looking documents
            QtCore.Qt.SmoothTransformation, # Smooth scaling algorithm anti-aliasing interpolation filter flag
        )
        label.setPixmap(pix)             # Mount final prepared graphics element directly to UI container view

    def auto_detect_page(self):
        """ Connects trigger click to document detection algorithm process """
        if self.original is None:
            QtWidgets.QMessageBox.information(self, "Info", "Please open an image first.") # Warn if null empty target
            return
        self.doc_aligned = auto_detect_document(self.original) # Feed original image matrix asset array
        self.show_image(self.lbl_orig, self.doc_aligned) # Display cropped straightened result inside viewport

    def apply_enhancement(self):
        """ Fetches current state conditions and passes information matrix to digital scanner filter """
        base_img = None                  # Target base frame state variable assignment
        if self.doc_aligned is not None:
            base_img = self.doc_aligned  # Prefer processing the cropped document if detection was already run
        elif self.original is not None:
            base_img = self.original     # Fallback processing directly onto default frame source if detection omitted
        else:
            QtWidgets.QMessageBox.information(self, "Info", "Please open an image first.") # Safety alert check
            return

        # Fire high-contrast document optimizer filter calculation pass loop block module
        self.processed = enhance_document(base_img, self.block_size, self.C)
        self.show_image(self.lbl_proc, self.processed) # Render black and white enhanced document view

    def reset_all(self):
        """ Rolls back operational matrix tracking indicators to initial native baseline raw snapshot """
        if self.original is None:
            return                       # Quick bypass fallback protection safety guard
        self.doc_aligned = None          # Empty stored memory reference tracking points
        self.processed = None            # Empty stored memory reference tracking points
        self.show_image(self.lbl_orig, self.original) # Restore viewport display to original raw import state
        self.lbl_proc.clear()            # Clear display frame matrix cache layer
        self.lbl_proc.setText("Enhanced High-Res Output") # Re-apply initial text configuration mask string

    def update_block_size(self, value):
        """ Live slider adjustment adapter callback event loop for block size manipulation """
        if value % 2 == 0:
            value += 1                   # Keep values strictly odd numbered digits to avoid OpenCV math crash
        self.block_size = value          # Update internal variable memory configurations
        if self.processed is not None:
            self.apply_enhancement()     # Live update and re-render effect immediately on-screen if preview is open

    def update_C(self, value):
        """ Live slider adjustment adapter callback event loop for tuning offset values """
        self.C = int(value)              # Cache selected value parameter inside memory 
        if self.processed is not None:
            self.apply_enhancement()     # Live update and re-render effect immediately on-screen if preview is open

    def save_processed(self):
        """ Triggers standard operating system saving dialogues to export high resolution output scans """
        if self.processed is None:
            QtWidgets.QMessageBox.information(self, "Info", "No processed image to save.") # Guard action check
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Processed Image", "", "PNG Image (*.png);;JPEG Image (*.jpg)"
        )
        if path:
            ext = os.path.splitext(path)[1] # Isolate target chosen file format extensions string block
            # Encode image using OpenCV virtual converter stream buffer channel module
            _, img_encoded = cv2.imencode(ext, self.processed)
            img_encoded.tofile(path)     # Save output file safely to system disk (handles non-English file paths)

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv) # Initialize fundamental foundational framework application window loop instance
    win = DocScannerApp()                # Instantiate primary custom design class structure element
    win.show()                           # Make graphical layout system active window elements visible
    sys.exit(app.exec_())                # Start application execution loop thread safe termination handle