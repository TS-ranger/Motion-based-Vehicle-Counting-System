Here is a **`README.md`** that explains setup, execution, and our processing pipeline clearly. 

Vehicle Counting System 

This project implements a vehicle counting system using classical computer vision techniques, designed for traffic surveillance videos with complex Indian road conditions.

The solution processes a video file, tracks moving vehicles, and counts those traveling in the upward direction through a defined counting region.

 **Project Structure**

project-  
├── main.py \# Main solution file  
├── requirements.txt \# Python dependencies  
├── README.md

\#\#  Setup Instructions

\#\#\# 1️ Install Python Dependencies

Make sure Python 3.7+ is installed. Then install required packages:

\`\`\`bash  
pip install \-r requirements.txt

`requirements.txt` contains:

opencv-python  
numpy

 **Execution**

### **Option 1: Run as a Script (Local Testing)**

Place  test videos inside a folder named `test_videos/` and run :

python main.py

The script will:

* Process each video  
* Print vehicle counts  
* Save annotated output videos inside the `output/` folder


**Option 2: Use as a Function (Hackathon Evaluation)**

The evaluator will call the solution using:

from main import Solution  
count \= Solution().forward("video\_path.mp4")

The function:

* Accepts a video file path  
* Returns an **integer vehicle count**  
* Saves annotated output in the `output/` folder

 **Processing Pipeline**

The system follows a **classical vision pipeline**:

### **1️ Frame Preprocessing**

* Convert frame to grayscale  
* Apply Gaussian blur to reduce noise

### **2️ Foreground Detection**

* Uses **Background Subtraction (MOG2)** to isolate moving objects  
* Applies thresholding and morphological operations (close → open) to clean noise and shadows

### **3️ Contour Detection**

* Extracts connected components from the foreground mask  
* Filters blobs based on:  
  * Area (adaptive based on position)  
  * Aspect ratio  
  * Minimum width

This helps eliminate pedestrians, shadows, and irrelevant noise.

**4️ Object Tracking**

Each detected vehicle is tracked using:

* Centroid matching across frames  
* Distance-based association  
* Trajectory smoothing using recent history

Each tracked object stores:

* Unique ID  
* Centroid trail  
* Bounding box  
* Frame persistence counter

Also Objects are removed if they disappear for too long.

**5️ Region-Based Vehicle Counting**

Instead of a single counting line, a **counting region** is used (10%–40% of frame height).

A vehicle is counted when:

* It remains inside the region for multiple frames.  
* It shows consistent **upward motion.**  
* It has not been counted previously.

This method \-

* Handles tracking loss or flickering  
* Prevents duplicate counts when objects temporarily disappear  
* Works reliably with jittery cameras and occlusions

**6️ Visualization & Output**

* Bounding boxes and object IDs are drawn  
* Trajectories are visualized  
* Counting region is highlighted  
* Total vehicle count is overlaid  
* Annotated video is saved to the `output/` directory

 **Design Highlights**

Robust against:

* Pedestrians and bicycles  
* Camera jitter  
* Occlusions and shadow noise  
  \- Region-based logic avoids missed counts due to flickering.  
  \- Efficient and scalable for long surveillance videos.