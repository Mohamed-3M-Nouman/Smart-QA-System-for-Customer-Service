import cv2
import sys
from core.detector import FaceDetector
from core.preprocessor import FacePreprocessor


def main():
    """
    Main function to capture live video from the webcam.
    """
    detector = FaceDetector()
    face_preprocessor = FacePreprocessor()
    cam = cv2.VideoCapture(0) 
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cam.set(cv2.CAP_PROP_FPS,120)

    
    if cam is None or not cam.isOpened():
       print("Error: Could not open video device.")
       sys.exit(1)

    try:
        print("Camera initialized successfully. Press 'q' to exit.")
        
        while True:  
            
            ret, frame = cam.read() 

            
            if not ret:
                print("Error: Failed to grab frame.")
                break

            results = detector.detect(frame=frame)

            if results and results[0].boxes : 
                for box in results[0].boxes:
                    x1 , y1 , x2 , y2 = map(int,box.xyxy[0].tolist())

                    cv2.rectangle(frame , (x1,y1),(x2,y2),(0,255,0),2)

                    if y1 >= 0 and y2 <= frame.shape[0] and x1 >= 0 and x2 <= frame.shape[1]:
                        face_crop = frame[y1:y2,x1:x2]

                        if face_crop.size != 0:
                            final_face =face_preprocessor.preprocess(face_crop=face_crop)

                            if final_face is not None : 
                                cv2.imshow("Processed Face (224x224 to DL)" , final_face)

            cv2.imshow("Customer Service QA - Live Feed",frame)
            
          
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
                
    except Exception as e:
        # Handle any unexpected runtime errors gracefully
        print(f"An unexpected error occurred during video capture: {e}")
        
    finally:
        print("Cleaning up resources...")
        if cam is not None :
            cam.release()
        
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


