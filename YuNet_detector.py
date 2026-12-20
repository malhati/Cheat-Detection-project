import cv2 as cv
import numpy as np
from collections import deque


EMB_DB = np.load("./db/student_emb_YuNet.npz")
MODEL_DETECT_PATH = "./models/face_detection_yunet_2023mar.onnx"
MODEL_RECOGN_PATH = "./models/face_recognition_sface_2021dec.onnx"

def l2_normalize(v: np.ndarray, eps=1e-12):
    v = v.astype(np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + eps)

def save_cheat_record():
    h, w = cheat_record[0].shape[:2]
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    filename = f"./CheatVideos/Cheat#{num_of_cheat_attempt}.mp4"
    out = cv.VideoWriter(filename, fourcc, 20, (w, h))
    
    for f in cheat_record:
        out.write(f)
    
    out.release()
    return filename
        
# create a models
detector  = cv.FaceDetectorYN.create(MODEL_DETECT_PATH,
                              "",
                              (640,480),
                              score_threshold=0.8,
                              nms_threshold=0.3,
                              top_k=1000)

recognizer = cv.FaceRecognizerSF.create(MODEL_RECOGN_PATH,"")

# cheating window
cheat_record = deque(maxlen=40)

# counter for recognize cheat 
num_of_cheat_attempt = 0
num_of_not_read = 0
num_of_no_face = 0
num_of_more_faces = 0
num_of_error_face = 0
num_of_yaw_face = 0

cap = cv.VideoCapture(0)

# save all record 
save_video = False 

if save_video:
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    filename = f"./outputs/out1.mp4"
    out = cv.VideoWriter(filename, fourcc, 30, (720, 1280))
    
# frame_co = 0

univ_num = input("Enter you univ number : ")

# start capture
while True:

    ret, frame = cap.read()
    
    # process one frame  for each 5 frames
    # frame_co += 1
    # if frame_co % 5 != 0:
    #     continue
    
    
    if not ret :
        num_of_not_read += 1
        if num_of_not_read > 40:
            print("i can't read a camera")
            break
        continue
    
    # add frame to cheat window for recording a cheat attempt
    cheat_record.append(frame)

    # YuNet needs you to set the input size to current frame size
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    
    ret, faces = detector.detect(frame)

    # flags
    no_face_f = False
    more_faces_f = False
    wrong_face_f = False
    yaw_face_f = False
    
    verify = True

    # if no face 
    if faces is None:
        num_of_no_face += 1
        if num_of_no_face > 40:
            num_of_no_face = 0
            num_of_cheat_attempt +=1
            print(f"cheat Attempt #{num_of_cheat_attempt}. \n\tthe reason : no faces.")
            filename = save_cheat_record()
            print(f"cheat Attempt #{num_of_cheat_attempt} record is save in {filename} file.")
        no_face_f = True
    # decrement a count if get face
    if not no_face_f and num_of_no_face:
        num_of_no_face -= 0.5  
    
    # if more than one face
    if not no_face_f and len(faces) > 1:
        num_of_more_faces += 1
        if num_of_more_faces > 40:
            num_of_more_faces = 0
            num_of_cheat_attempt += 1
            print(f"cheat Attempt #{num_of_cheat_attempt}. \n\tthe reason : more faces.")
            filename = save_cheat_record()
            print(f"cheat Attempt #{num_of_cheat_attempt} record is save in {filename} file.")
        more_faces_f = True
    # reset a count if get just one face 
    if not more_faces_f and num_of_more_faces>0:
        num_of_more_faces -= 0.5
        
    # if first two cheat condition not true 
    if not more_faces_f and not no_face_f:
        # get a face 
        face = faces[0]
        # do alignment and embedding
        align_croped_face = recognizer.alignCrop(frame, face)
        embedding_vec = recognizer.feature(align_croped_face)
        embedding_vec = l2_normalize(embedding_vec)
        # get a student embedding from stored data
        student_emb = emb_db["s"+univ_num]
        # computer a similarity
        cosine = np.dot(embedding_vec / np.linalg.norm(embedding_vec), student_emb/ np.linalg.norm(student_emb))
        
        threshold = 0.4 # is fine tuning using val data
        # print(cosine)
        
        if cosine < threshold:
            num_of_error_face += 1
            verify = False
            if num_of_error_face > 40:
                num_of_error_face = 0
                num_of_cheat_attempt +=1
                print(f"cheat Attempt #{num_of_cheat_attempt}. \n\tthe reason : wrong face.")
                # save cheating record for validation 
                filename = save_cheat_record()
                print(f"cheat Attempt #{num_of_cheat_attempt} record is save in {filename} file.")
            wrong_face_f = True
        
        if not wrong_face_f and num_of_error_face>0:
            num_of_error_face -= 0.5   
             
        if not wrong_face_f:
            f = face
            x, y, bw, bh = f[0:4].astype(int)

            # compute a head postion (right, center , left)
            reye_norm = ((f[4]-x)/bw,(f[5]-y)/bh)
            leye_norm = ((f[6]-x)/bw,(f[7]-y)/bh)
            nose_norm = ((f[8]-x)/bw,(f[9]-y)/bh)
            rmoth_norm = ((f[10]-x)/bw,(f[11]-y)/bh)
            lmoth_norm = ((f[12]-x)/bw,(f[13]-y)/bh)

            if (nose_norm[0] - rmoth_norm[0]  < 0.1) or (lmoth_norm[0] - nose_norm[0]  < 0.1):
                num_of_yaw_face += 1
                if num_of_yaw_face > 40:
                    num_of_yaw_face = 0
                    num_of_cheat_attempt +=1
                    print(f"cheat Attempt #{num_of_cheat_attempt}. \n\tthe reason : non-center looking.")
                    filename = save_cheat_record()
                    print(f"cheat Attempt #{num_of_cheat_attempt} record is save in {filename} file.")
                
                yaw_face_f = True
                            
            if not yaw_face_f and num_of_yaw_face>0:
                num_of_yaw_face -= 0.5 
                    
           
    
    # if find faces draw it 
    if faces is not None:
        for f in faces:
            x, y, bw, bh = f[0:4].astype(int)
            score = f[14]

            # bbox
            cv.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv.putText(frame, f"{score:.2f}", (x, y - 5),
                        cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
             
            # 5 landmarks
            for i in range(5):
                lx = int(f[4 + i*2])
                ly = int(f[5 + i*2])
                
                cv.circle(frame, (lx, ly), 2, (0, 0, 255), -1)
            
            # if no voilation in cheating condetion make verifcation test
            if not no_face_f and not more_faces_f :
                if verify:
                    cv.putText(frame, "verfied", (x + bw - 50, y - 5),
                            cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else :
                    cv.putText(frame, "not verfied", (x + bw - 50, y - 5),
                            cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                 
                
    cv.imshow("YuNet Face Detection", frame)
    # if save flag : write a frames
    if save_video:
        out.write(frame)
    # if need to exit press ESC
    if cv.waitKey(1) & 0xFF == 27:  # ESC
        break
    
    
# free resourses 
if save_video :
    out.release()       
cap.release()
cv.destroyAllWindows()
    
    
    
