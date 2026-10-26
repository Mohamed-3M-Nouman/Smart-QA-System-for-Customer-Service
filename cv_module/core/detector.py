import os
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

class FaceDetector:
    """
    A class to handle the initialization and inference of the YOLO face detection model.
    """
    def __init__(self, repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt"):
        try:
            print("Initializing Face Detector. Downloading weights if not present...")
            # TODO: Use hf_hub_download to get the model_path
            # Write your code here...
            model_path = hf_hub_download(repo_id=repo_id, filename=filename)
            
            # TODO: Load the YOLO model using the downloaded path
            self.model = YOLO(model_path)  # Replace with YOLO loading code
            
            print("Face Detector loaded successfully.")
            
        except Exception as e:
            print(f"Failed to load the face detection model: {e}")
            raise e

    def detect(self, frame):
        """
        Takes a BGR frame from OpenCV and returns the YOLO results.
        """
        try:
            # TODO: Pass the 'frame' to 'self.model' and return the results
            # Hint: results = self.model(frame, verbose=False) # verbose=False to hide terminal spam
            # Write your code here...
            results = self.model(frame, verbose=False)
            return results # Return the actual results
            
        except Exception as e:
            print(f"Error during detection: {e}")
            return None