import os
import cv2 
import torch 
from scipy.optimize import curve_fit 
import object_detection 
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils
from object_detection.builders import model_builder
from object_detection.utils import config_util
import tensorflow as tf 
import numpy as np
import customtkinter as ctkint 
import tkinter as tk 
from PIL import Image, ImageTk 
from pygrabber.dshow_graph import FilterGraph 





model = torch.hub.load('ultralytics/yolov5', 'custom', path='configs/best640.pt', verbose=False)

configs = config_util.get_configs_from_pipeline_file('configs/pipeline.config')  
detection_model = model_builder.build(model_config=configs['model'], is_training=False)  


ckpt = tf.compat.v2.train.Checkpoint(model=detection_model)
ckpt.restore('configs/ckpt-52').expect_partial()


@tf.function
def detect_fn(image):
    image, shapes = detection_model.preprocess(image)
    prediction_dict = detection_model.predict(image, shapes)
    detections = detection_model.postprocess(prediction_dict, shapes)
    return detections


category_index = label_map_util.create_category_index_from_labelmap('configs/label_map.pbtxt')



crown_areas_molar = np.array([0.3, 0.35, 0.3, 0.36, 0.25, 0.42, 0.2, 0.25])
root_lengths_molar = np.array([1.1, 0.9, 1.1, 1, 1, 1.4, 1, 1])


crown_areas_premolar = np.array([0.16, 0.12, 0.15, 0.15, 0.16, 0.2])
root_lengths_premolar = np.array([1.4, 1.4, 1.5, 1.5, 1.5, 1.4])


crown_areas_canine = np.array([0.16, 0.2, 0.25, 0.12])
root_lengths_canine = np.array([1.2, 1.5, 1.4, 1.2])


crown_areas_lateral_incisor = np.array([0.2, 0.2, 0.12, 0.12])
root_lengths_lateral_incisor = np.array([1.2, 1.2, 1, 1])


crown_areas_central_incisor = np.array([0.16, 0.16, 0.08, 0.08])
root_lengths_central_incisor = np.array([1.5, 1.5, 1, 1])


def model_func(x, a, b, c):
    return a * x ** 2 + b * x + c


def fit_curve(crown_areas, root_lengths):
    if crown_areas.size > 0 and root_lengths.size > 0:
        params, _ = curve_fit(model_func, crown_areas, root_lengths)
        return params
    return None


curve_params = {
    'Molar': fit_curve(crown_areas_molar, root_lengths_molar),
    'Premolar': fit_curve(crown_areas_premolar, root_lengths_premolar),
    'Canine': fit_curve(crown_areas_canine, root_lengths_canine),
    'LateralIncisor': fit_curve(crown_areas_lateral_incisor, root_lengths_lateral_incisor),
    'CentralIncisor': fit_curve(crown_areas_central_incisor, root_lengths_central_incisor)
}


PIXEL_TO_CM = 0.00000000005  

def predict_root_length(classification, crown_area):
    params = curve_params.get(classification)
    if params is None:
        raise ValueError(f"No curve parameters available for tooth type: {classification}")
    
    a, b, c = params
    predicted_length_pixels = model_func(crown_area, a, b, c)
    predicted_length_cm = predicted_length_pixels * PIXEL_TO_CM
    
    
    predicted_length_cm = max(0.91, min(predicted_length_cm, 1.6))
    
    return predicted_length_cm




class Main(ctkint.CTk):
    def __init__(self):
        super().__init__()

        self.title("Main Menu")
        self.geometry(f"{1280}x{720}")

        
        self.grid_columnconfigure((0, 1, 2), weight=1)
        self.grid_rowconfigure((0, 1, 2), weight=1)

        
        self.mainframe = ctkint.CTkFrame(self, width=200, height=200, corner_radius=10)
        self.mainframe.grid(row=0, column=0, columnspan=3, rowspan=3, padx=20, pady=20, sticky="nsew")
        self.logo_label = ctkint.CTkLabel(self.mainframe, text="Dental Diseases Detection", font=("gill sans bold", 40, 'bold'))
        self.logo_label.place(relx=0.5, rely=0.07, anchor="center")
        self.button_1 = ctkint.CTkButton(self.mainframe, text="Scan and Capture", width=500, height=100, font=("gill sans", 20, "bold"), corner_radius=30, command=self.start_scan_and_capture)
        self.button_1.place(relx=0.5, rely=0.25, anchor="center")
        self.button_2 = ctkint.CTkButton(self.mainframe, text="Logs", width=500, height=100, font=("gill sans", 20, "bold"), corner_radius=30, command=self.open_logs_window)
        self.button_2.place(relx=0.5, rely=0.48, anchor="center")
        self.button_options = ctkint.CTkButton(self.mainframe, text="Stitching", width=500, height=100, font=("gill sans", 20, "bold"), corner_radius=30, command=self.start_stitching)
        self.button_options.place(relx=0.5, rely=0.70, anchor="center")
        self.button_exit = ctkint.CTkButton(self.mainframe, text="Exit", width=100, height=50, font=("gill sans", 20, "bold"), corner_radius=30, command=self.exit_program)
        self.button_exit.place(relx=0.5, rely=0.90, anchor="center")

    def stitch_jaw_images(self,jaw_select):
        
        stitched_image = self.capture_and_stitch_images()
        
        
        if stitched_image is not None:
            folder_path = "test"  
            os.makedirs(folder_path, exist_ok=True)
            filename = os.path.join(folder_path, f"{jaw_select}_stitched.jpg")
            cv2.imwrite(filename, stitched_image)
            print(f"Stitched image saved as {filename}")
        else:
            print("Stitching failed.")

    def capture_and_stitch_images(self, camera_index,jaw_select):
        images = []
        stitched_images = []
        camera = cv2.VideoCapture(camera_index)  

        while True:
            ret, frame = camera.read()
            if not ret:
                print("Failed to capture image")
                break

            
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            cv2.imshow("Press the spacebar to capture images. Press 'q' to quit.", frame)

            key = cv2.waitKey(1)
            if key == 32:  
                images.append(frame)
                print(f"Captured image {len(images)}")
                

                if len(images) > 1:
                    last_stitched_image = stitched_images[-1] if stitched_images else images[0]
                    new_stitched_image = self.stitch_images([last_stitched_image, images[-1]])

                    if new_stitched_image is not None:
                        if len(stitched_images) >= 2:
                            stitched_images.pop(0)
                        stitched_images.append(new_stitched_image)
                        resized_stitched_image = self.resize_image(new_stitched_image)
                        cv2.imshow("Stitched Image", resized_stitched_image)
                        print("Stitching successful! Press 'TAB' to continue, 'R' to recapture, or 'Z' to reset. 'S' to save")

                        while True:
                            key = cv2.waitKey(1)
                            if key == 0x09:  
                                cv2.destroyWindow("Stitched Image")
                                break
                            elif key == ord('r'):  
                                if len(stitched_images) > 0:
                                    last_stitched_image = stitched_images[-1]
                                    stitched_images.pop()

                                    new_image = self.capture_single_image(camera)
                                    if new_image is not None:
                                        images.append(new_image)
                                        new_stitched_image = self.stitch_images([last_stitched_image, new_image])

                                        if new_stitched_image is not None:
                                            stitched_images.append(new_stitched_image)
                                            resized_stitched_image = self.resize_image(new_stitched_image)
                                            cv2.imshow("Stitched Image", resized_stitched_image)
                                        else:
                                            print("Stitching failed. Please try capturing again.")
                                else:
                                    print("Need at least one stitched image to recapture.")
                                break
                            elif key == ord('z'):  
                                images.clear()
                                stitched_images.clear()
                                cv2.destroyAllWindows()
                                return self.capture_and_stitch_images()
                            elif key == ord('s'):  
                                if stitched_images:
                                    last_stitched_image = stitched_images[-1]
                                    folder_path = "test"  
                                    os.makedirs(folder_path, exist_ok=True)
                                    filename = os.path.join(folder_path, f"{jaw_select}_stitched.jpg")
                                    cv2.imwrite(filename, last_stitched_image)
                                    print(f"Stitched image saved as {filename}")
                                else:
                                    print("No stitched image available to save.")
                            elif key == ord('q'):
                                break

                    else:
                        print("Stitching failed. Please recapture the last image.")
                        images.pop()

                else:
                    resized_first_image = self.resize_image(images[-1])
                    cv2.imshow("Stitched Image", resized_first_image)
                    print("Press 'TAB' to continue.")
                    while True:
                        if cv2.waitKey(1) & 0xFF == 0x09:  
                            cv2.destroyWindow("Stitched Image")
                            break

            elif key == ord('q'):
                break

        camera.release()
        cv2.destroyAllWindows()

        if stitched_images:
            return stitched_images[-1]
        return None

    def capture_single_image(self, camera):
        ret, frame = camera.read()
        if not ret:
            print("Failed to capture image")
            return None
        return frame

    def stitch_images(self, images):
        sift = cv2.SIFT_create()
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        keypoints_list = []
        descriptors_list = []

        for img in images:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = sift.detectAndCompute(gray_img, None)
            keypoints_list.append(keypoints)
            descriptors_list.append(descriptors)

        if len(images) > 1:
            matches = bf.knnMatch(descriptors_list[0], descriptors_list[1], k=2)
            good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]

            if len(good_matches) > 5:
                src_pts = np.float32([keypoints_list[0][m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([keypoints_list[1][m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)
                h1, w1 = images[0].shape[:2]
                h2, w2 = images[1].shape[:2]
                points = np.float32([[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(points, H)

                all_points = np.concatenate((dst.reshape(-1, 2), np.float32([[0, 0], [0, h2 - 1], [w2 - 1, h2 - 1], [w2 - 1, 0]])), axis=0)

                [x_min, y_min] = np.int32(all_points.min(axis=0).flatten()) - 5
                [x_max, y_max] = np.int32(all_points.max(axis=0).flatten()) + 5

                translation_dist = [-x_min, -y_min]
                H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]])

                result_img = cv2.warpPerspective(images[0], H_translation @ H, (x_max - x_min, y_max - y_min))
                result_img[translation_dist[1]:h2 + translation_dist[1], translation_dist[0]:w2 + translation_dist[0]] = images[1]

                return result_img
        return None

    def resize_image(self, image, height=700):
        (h, w) = image.shape[:2]
        ratio = height / float(h)
        resized = cv2.resize(image, (int(w * ratio), height))
        return resized
    
    def start_stitching(self):
        camera_index = self.open_dialog()  
        jaw_select = self.ask_jaw_choice()  
        self.withdraw()  
        self.capture_and_stitch_images(camera_index, jaw_select)  
        self.deiconify()  
    

    def start_scan_and_capture(self):
        camera_index = self.open_dialog()  
        jaw_select = self.ask_jaw_choice()  
        self.withdraw()  
        self.scan_and_capture(camera_index, jaw_select)  
        self.deiconify()  

    def open_logs_window(self):
        self.withdraw()
        self.logs_window = LogsWindow(self)  

    def exit_program(self):
        self.destroy()

    def ask_jaw_choice(self):
        dialog = ctkint.CTkInputDialog(text="Upper or Lower Jaw Capture? (Type 'upper' or 'lower')", title="Jaw Selection")
        jaw_select = dialog.get_input().lower()  
        if jaw_select in ['upper', 'lower']:
            self.set_jaw_select(jaw_select)
            return jaw_select
        else:
            print("Invalid input. Please choose 'upper' or 'lower'.")
            return self.ask_jaw_choice()  

    def set_jaw_select(self, jaw):
        self.jaw_sel = jaw  

    
    def open_dialog(self):
        available_cameras = self.detect_cameras()
        camera_list_text = "Available Cameras:\n"
        for idx, name in available_cameras.items():
            camera_list_text += f"{idx}: {name}\n"
        
        dialog = ctkint.CTkInputDialog(text=f"{camera_list_text}\nType in the Camera Index", title="Camera Index Selection")
        camera_number = int(dialog.get_input())
        self.set_camera_index(camera_number)
        return camera_number

    def detect_cameras(self):
        graph = FilterGraph()
        devices = graph.get_input_devices()
        return {idx: name for idx, name in enumerate(devices)}

    def set_camera_index(self, camera_number):
        self.camera_index = camera_number
    
    
    def scan_and_capture(self, camera_index, jaw_choice):
        cap = cv2.VideoCapture(camera_index)  

        image_count = 0  
        last_captured_image = None  
        captured_images = []  

        image_folder = 'test'  

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break
            

            
            frame = cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)

            
            results = model(frame)

            
            if len(results.xyxy[0]) > 0:
                
                cv2.putText(frame, 'Teeth detected', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                pass  

            
            if last_captured_image is not None:
                
                resized_last_image = cv2.resize(last_captured_image, (frame.shape[1], frame.shape[0]))
            else:
                
                resized_last_image = 255 * np.ones_like(frame)

            
            combined_frame = np.hstack((resized_last_image, frame))

            
            cv2.imshow('Live Feed and Previous Image', combined_frame)

            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  
                if image_count < 16:
                    
                    image_filename = os.path.join(image_folder, f'{jaw_choice}_{image_count + 1}.jpg')
                    cv2.imwrite(image_filename, frame)
                    print(f'Image {image_filename} captured!')

                    
                    captured_images.append(frame.copy())

                    
                    last_captured_image = frame.copy()  

                    image_count += 1
                else:
                    print('Maximum of 16 images have been captured.')
            elif key == ord('q'):
                
                break

        cap.release()
        cv2.destroyAllWindows()


import os
from PIL import Image
import customtkinter as ctkint

class LogsWindow(ctkint.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)

        self.title("Capture Image Menu")
        self.geometry(f"{1280}x{720}")

        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure((0, 1, 2), weight=1)

        
        self.sidebar_frame = ctkint.CTkFrame(self, width=200, corner_radius=20)
        self.sidebar_frame.grid(row=0, column=0, rowspan=5, sticky="nsew", padx=10, pady=10)
        self.sidebar_frame.grid_rowconfigure(4, weight=1)

        
        self.main_frame = ctkint.CTkScrollableFrame(self, width=1080, corner_radius=20,fg_color="#bdb9b9")
        self.main_frame.grid(row=0, column=1, rowspan=5, sticky="nsew", padx=10, pady=10)

        
        self.top_label = ctkint.CTkLabel(self.main_frame, text="Upper Jaw", font=("gill sans", 20, "bold"))
        self.top_label.grid(row=0, column=0, padx=20, pady=20)

        
        self.tjframe = ctkint.CTkScrollableFrame(self.main_frame, height=250, width=1080, orientation="horizontal")
        self.tjframe.grid(row=1, column=0, columnspan=4, padx=10, pady=10)

        
        for i in range(16):
            frame = ctkint.CTkFrame(self.tjframe, width=200, height=200)
            frame.grid(row=0, column=i, padx=10, pady=10)
            setattr(self, f"upper_frame{i + 1}", frame)

        
        self.bott_label = ctkint.CTkLabel(self.main_frame, text="Lower Jaw", font=("gill sans", 20, "bold"))
        self.bott_label.grid(row=2, column=0, padx=20, pady=20)

        
        self.bjframe = ctkint.CTkScrollableFrame(self.main_frame, height=250, width=1080, orientation="horizontal")
        self.bjframe.grid(row=3, column=0, columnspan=4, padx=10, pady=10)

        
        for i in range(16):
            frame = ctkint.CTkFrame(self.bjframe, width=200, height=200)
            frame.grid(row=0, column=i, padx=10, pady=10)
            setattr(self, f"lower_frame{i + 1}", frame)

        
        img_path1 = "test/upper_stitched.jpg"
        img_path2 = "test/lower_stitched.jpg"

        
        self.image_frame_1 = ctkint.CTkFrame(self.main_frame, width=600, height=800)
        self.image_frame_1.grid(row=4, column=0, padx=10, pady=10)

        self.image_frame_2 = ctkint.CTkFrame(self.main_frame, width=600, height=800)
        self.image_frame_2.grid(row=4, column=1, padx=10, pady=10)

        
        if os.path.exists(img_path1):
            img1 = ctkint.CTkImage(Image.open(img_path1), size=(600, 800))
            self.image_label_1 = ctkint.CTkLabel(self.image_frame_1, image=img1, text="")
        else:
            self.image_label_1 = ctkint.CTkLabel(self.image_frame_1, text="Not Available", font=("gill sans", 20, "bold"))
        self.image_label_1.pack()

        
        if os.path.exists(img_path2):
            img2 = ctkint.CTkImage(Image.open(img_path2), size=(600, 800))
            self.image_label_2 = ctkint.CTkLabel(self.image_frame_2, image=img2, text="")
        else:
            self.image_label_2 = ctkint.CTkLabel(self.image_frame_2, text="Not Available", font=("gill sans", 20, "bold"))
        self.image_label_2.pack()

        
        self.logo_label = ctkint.CTkLabel(self.sidebar_frame, text="Dental Chart Log", font=("gill sans", 20, "bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.processimg = ctkint.CTkButton(self.sidebar_frame, text="Process Images", width=200, height=50, command=self.process_image_button_click)
        self.processimg.grid(row=1, column=0, padx=20, pady=10)

        self.refdent_button = ctkint.CTkButton(self.sidebar_frame, text="Reference Dental Chart", width=200, height=50, command=self.show_cv2_image)
        self.refdent_button.grid(row=2, column=0, padx=20, pady=10)

        self.create_logs = ctkint.CTkButton(self.sidebar_frame, text="Create Logs", width=200, height=50, command=self.create_logs_button_click)
        self.create_logs.grid(row=3, column=0, padx=20, pady=10)

        self.return_button = ctkint.CTkButton(self.sidebar_frame, text="Return to Main Menu", width=200, height=50, command=self.return_to_main)
        self.return_button.grid(row=5, column=0, padx=20, pady=10)

        self.textbox = ctkint.CTkTextbox(self.sidebar_frame, width=250, height=550)
        self.textbox.grid(row=4, column=0, padx=10, pady=10)
        self.textbox.insert("0.0", "Dental Summary\n\n")
        self.textbox.configure(state="disabled")


    def process_image_button_click(self):
        folder_path = 'test'  
        
        self.display_processed_images(folder_path, 'upper')
        
        self.display_processed_images(folder_path, 'lower')


    def process_frame_with_tf(self, frame):
        
        image_tensor = tf.convert_to_tensor(np.expand_dims(frame, 0), dtype=tf.float32)
        detections = detect_fn(image_tensor)
    
        
        num_detections = int(detections.pop('num_detections'))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
        detections['num_detections'] = num_detections
        detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
    
        
        image_with_boxes = frame.copy()
        viz_utils.visualize_boxes_and_labels_on_image_array(
            image_with_boxes,
            detections['detection_boxes'],
            detections['detection_classes'] + 1,
            detections['detection_scores'],
            category_index,
            use_normalized_coordinates=True,
            max_boxes_to_draw=5,
            min_score_thresh=0.4,  
            agnostic_mode=False
        )
    
        return image_with_boxes

    def process_frame_with_yolov5(self, frame, image_name):
        results = model(frame)
        text_output = f"Processing {image_name}\n"

        for det in results.xyxy[0]:
            xmin, ymin, xmax, ymax, conf, class_id = det[:6]
            classification = model.names[int(class_id)]
            crown_area = (xmax - xmin) * (ymax - ymin)
            try:
                predicted_root_length = predict_root_length(classification, crown_area)
                text_output += f"Predicted Root Length: {predicted_root_length:.4f} cm\n"
            except ValueError as e:
                text_output += f"Error: {str(e)}\n"

    
        self.textbox.configure(state="normal")
        self.textbox.insert("end", text_output + "\n")  
        self.textbox.configure(state="disabled")

        return text_output


    def display_processed_images(self, folder_path, prefix):
        image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]

        for image_file in image_files:
            if prefix in image_file:
                try:
                    number = int(image_file.split(f"{prefix}_")[1].split('.')[0])

                    if 1 <= number <= 16:
                        image_path = os.path.join(folder_path, image_file)

                        
                        image = cv2.imread(image_path)
                        if image is None:
                            continue

                        
                        self.process_frame_with_yolov5(image, image_file)

                        
                        processed_frame = self.process_frame_with_tf(image)

                        
                        img_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(img_rgb)
                        pil_img = pil_img.resize((200, 200))
                        img_tk = ImageTk.PhotoImage(pil_img)

                        
                        frame = getattr(self, f"{prefix}_frame{number}")
                        label = ctkint.CTkLabel(frame, image=img_tk, text="")
                        label.image = img_tk  
                        label.pack()

                except (IndexError, ValueError):
                    print(f"Filename {image_file} does not match expected format or contains invalid number.")

    def display_image_in_frame(self, image_path, frame):
        image = cv2.imread(image_path)
        if image is None:
            return

        processed_frame = self.process_frame(image, os.path.basename(image_path))

    
        img_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        pil_img = pil_img.resize((200, 200))
        img_tk = ImageTk.PhotoImage(pil_img)

    
        label = ctkint.CTkLabel(frame, image=img_tk, text="")
        label.image = img_tk  
        label.pack()

    def show_cv2_image(self):
        image_path = 'sourceimg/dentalchart.jpg'  
        image = cv2.imread(image_path)

        if image is not None:
            resized_image = cv2.resize(image, (1280, 720))
            cv2.imshow('Reference Dental Chart', resized_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("Failed to load image.")
    
    def create_logs_button_click(self):
        
        input_dialog = ctkint.CTkInputDialog(title="Patient Name", text="Enter the patient's name:")
        patient_name = input_dialog.get_input()

        if not patient_name:
            return  

        # Create folder with the patient's name inside the 'Patients' folder
        patients_folder = "Patients"
        patient_folder = os.path.join(patients_folder, patient_name)

        if not os.path.exists(patients_folder):
            os.makedirs(patients_folder)
        if not os.path.exists(patient_folder):
            os.makedirs(patient_folder)

        
        self.save_processed_data(patient_folder)

    def resize_and_rotate_image(self, image, max_width=800, max_height=600):
        
        rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        height, width = rotated_image.shape[:2]
        if width > max_width or height > max_height:
            scaling_factor = min(max_width / width, max_height / height)
            new_size = (int(width * scaling_factor), int(height * scaling_factor))
            resized_image = cv2.resize(rotated_image, new_size, interpolation=cv2.INTER_AREA)
            return resized_image
        return rotated_image
    
    def stitch_images(self, images):
        
        if len(images) == 0:
            print("No images available for stitching")
            return None

        
        num_images = min(len(images), 16)

        
        stitched_image = images[0]

        
        for image in images[1:num_images]:
            
            stitched_height = stitched_image.shape[0]
            current_image_height = image.shape[0]

            if stitched_height != current_image_height:
                
                current_image_width = image.shape[1]
                image = cv2.resize(image, (current_image_width, stitched_height), interpolation=cv2.INTER_AREA)

            
            stitched_image = np.hstack((stitched_image, image))

        return stitched_image

    def save_processed_data(self, patient_folder):
        folder_path = 'test'  
        image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]

        
        processed_images = {'upper': {}, 'lower': {}}

        
        for image_file in image_files:
            for prefix in ['upper', 'lower']:
                if prefix in image_file:
                    try:
                        number = int(image_file.split(f"{prefix}_")[1].split('.')[0])
                        if 1 <= number <= 16:
                            image_path = os.path.join(folder_path, image_file)
                            image = cv2.imread(image_path)

                            if image is None:
                                continue

                            
                            prediction_text = self.process_frame_with_yolov5(image, image_file)

                            
                            processed_frame = self.process_frame_with_tf(image)

                            
                            processed_images[prefix][number] = processed_frame

                            
                            output_text_path = os.path.join(patient_folder, "root_length_predictions.txt")
                            with open(output_text_path, 'a') as text_file:
                                text_file.write(f"Root length prediction for {image_file}:\n")
                                text_file.write(prediction_text + "\n\n")

                    except (IndexError, ValueError):
                        print(f"Filename {image_file} does not match expected format or contains an invalid number.")

        for prefix in ['upper', 'lower']:
            stitched_image_name = f"{prefix}_stitched.jpg"
            stitched_image_path = os.path.join('test', stitched_image_name)  
        
            if os.path.exists(stitched_image_path):
                destination_path = os.path.join(patient_folder, stitched_image_name)
                os.rename(stitched_image_path, destination_path)
                print(f"Moved {stitched_image_name} to {patient_folder}")

        
        for prefix in ['upper', 'lower']:
            images_to_stitch = []
            for number in range(1, 17):  
                if number in processed_images[prefix]:
                    
                    processed_image = processed_images[prefix][number]
                    processed_image = self.resize_and_rotate_image(processed_image)
                    images_to_stitch.append(processed_image)

            if images_to_stitch:
                
                stitched_image = self.stitch_images(images_to_stitch)

                if stitched_image is not None:
                    
                    output_image_path = os.path.join(patient_folder, f"{prefix}_stitched_processed.jpg")
                    cv2.imwrite(output_image_path, stitched_image)
                    print(f"Saved {prefix} stitched processed image to {output_image_path}")
                else:
                    print(f"Stitching failed for {prefix} images.")

    def return_to_main(self):
        self.destroy()  
        self.master.deiconify()  

if __name__ == "__main__":
    app = Main()
    app.mainloop()
