import cv2

class FacePreprocessor:
    """
    Handles image preprocessing tasks like resizing and normalization 
    before sending the face to the Deep Learning model.
    """
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

        self.clanhe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

    def preprocess(self, face_crop):
        try:
            if face_crop.size == 0 : 
                return None 
            
            
            resized_face =  cv2.resize(face_crop,self.target_size)

            lab_img = cv2.cvtColor(resized_face,cv2.COLOR_BGR2LAB)

            l,a,b = cv2.split(lab_img)

            l_equalized = self.clanhe.apply(l)

            merged_lab = cv2.merge((l_equalized,a,b))

            final_face = cv2.cvtColor(merged_lab,cv2.COLOR_LAB2BGR)


            return final_face
            
        except Exception as e:
            print(f"Error during preprocessing: {e}")
            return None