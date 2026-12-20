import cv2 as cv
import numpy as np
from pathlib import Path



def l2_normalize(v: np.ndarray, eps=1e-12):
    v = v.astype(np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + eps)

MODEL_DETECT_PATH = "../models/face_detection_yunet_2023mar.onnx"  # put the ONNX file here
MODEL_RECOGN_PATH = "../models/face_recognition_sface_2021dec.onnx"

detector  = cv.FaceDetectorYN.create(MODEL_DETECT_PATH,
                              "",
                              (640,480),
                              score_threshold=0.5,
                              nms_threshold=0.3,
                              top_k=1000)

recognizer = cv.FaceRecognizerSF.create(MODEL_RECOGN_PATH,"")

# univ_num = input("Enter you univ number : ")
embs = {}
# path_of_image = input("Enter a path of images: ")

folder = Path("./images")
for i,file in enumerate(folder.iterdir()):
    image = cv.imread("./images/"+file.name)
    h, w = image.shape[:2]
    print(h, w)
    if h >= 1500 or w >= 1500:
        image = cv.resize(image, (1280,int(1280*w/h)))
    h, w = image.shape[:2]

    detector.setInputSize((w, h))
    
    # YuNet needs the input size set to current frame size
    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        raise RuntimeError("No face detected. Lower score_threshold or check the image.")

    face = faces[0]
    

    align_croped_face = recognizer.alignCrop(image, face)
    cv.imwrite(f'./test/im{i}.jpg',align_croped_face)
    
    emb = recognizer.feature(align_croped_face)

    # embs.append(l2_normalize(emb))
    embs[file.name[:file.name.index('.')]] = l2_normalize(emb)


np.savez("student_emb_YuNet.npz", **embs)
