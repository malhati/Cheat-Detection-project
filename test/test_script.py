
import cv2 as cv
import numpy as np
from pathlib import Path

MODEL_DETECT_PATH = "../models/face_detection_yunet_2023mar.onnx"  

detector  = cv.FaceDetectorYN.create(MODEL_DETECT_PATH,
                              "",
                              (640,480),
                              score_threshold=0.8,
                              nms_threshold=0.3,
                              top_k=1000)

mat = np.zeros((8,3))
folder = Path("./test_video")
for i,file in enumerate(folder.iterdir()):

    num_of_no_face = 0
    num_of_more_faces = 0
    num_of_frame = 0

    cap = cv.VideoCapture(f"./test_video/{file.name}")

    # start caputer 
    while True:

        ret, frame = cap.read()
        
        # process one frame  for each 5 frames
        # frame_co += 1
        # if frame_co % 5 != 0:
        #     continue
        
        # if can't read 
        if not ret :
            break
        

        # YuNet needs you to set the input size to current frame size
        h, w = frame.shape[:2]
        detector.setInputSize((w, h))
        ret, faces = detector.detect(frame)


        # if no face 
        if faces is None:
            num_of_no_face += 1

        # if more than one face
        if len(faces) > 1:
            num_of_more_faces += 1
        
        num_of_frame += 1

    cap.release()

    mat[i][0] =  num_of_frame - num_of_no_face - num_of_more_faces
    mat[i][1] = num_of_no_face
    mat[i][2] = num_of_more_faces
    print(f"Finsh Test {i}")
print(mat)