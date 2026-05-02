import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import numpy as np
import os
import time
import json
import paho.mqtt.client as mqtt
from collections import deque

# ==================== CONFIGURATION ====================
class Config:
    # Path Model (Pastikan file .pth ada di sini atau sesuaikan)
    MODEL_PATH = 'models/fer_model_v1.2_fusion_colab.pth'
    
    # Haarcascade
    CASCADE_PATH = 'haarcascades/haarcascade_frontalface_default.xml'
    if not os.path.exists(CASCADE_PATH):
        CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

    # Model Settings
    NUM_CLASSES = 5 
    EMOTION_LABELS = ['Upset', 'Shocked', 'Happy', 'Sad', 'Neutral']
    INPUT_SIZE = 112
    
    # UI & Logic
    WINDOW_SIZE = 15            
    CONFIDENCE_THRESHOLD = 0.50 
    
    # MQTT Settings
    MQTT_BROKER = "localhost" 
    MQTT_PORT = 1883
    MQTT_TOPIC = "robot/fer_emotion"

    # Mapping FER emotion labels → FaceRenderer expression states
    EMOTION_TO_EXPRESSION = {
        "Happy":   "happier",
        "Neutral": "idle",
        "Sad":     "sad",
        "Shocked": "shock",
        "Upset":   "cry",
    }
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================== MODEL DEFINITION ====================
class EmotionRecognitionModel(nn.Module):
    def __init__(self, num_classes=5, architecture='resnet34'):
        super(EmotionRecognitionModel, self).__init__()
        self.backbone = models.resnet34(weights=None)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.backbone(x)

# ==================== UTILS ====================
class TemporalAveraging:
    def __init__(self, window_size=15, confidence_threshold=0.5):
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.buffer = deque(maxlen=window_size)
    
    def add_prediction(self, probabilities):
        self.buffer.append(probabilities)
    
    def get_averaged_emotion(self):
        if len(self.buffer) < 2: return "Collecting...", 0.0
        avg_probs = np.mean(self.buffer, axis=0)
        idx = np.argmax(avg_probs)
        conf = np.max(avg_probs)
        if conf >= self.confidence_threshold:
            return Config.EMOTION_LABELS[idx], conf
        else:
            return "UNCERTAIN", conf
    
    def reset(self): self.buffer.clear()

# ==================== MAIN SYSTEM ====================
class IntelPublisherSystem:
    def __init__(self):
        print(f"--- FER PUBLISHER (INTEL/PYTORCH) ---")
        print(f"Device: {Config.DEVICE}")
        
        # 1. Setup MQTT
        self.setup_mqtt()
        
        # 2. Load Model
        self.model = EmotionRecognitionModel(num_classes=Config.NUM_CLASSES).to(Config.DEVICE)
        if os.path.exists(Config.MODEL_PATH):
            print(f"Loading model: {Config.MODEL_PATH}")
            checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
        else:
            print(f"❌ Model not found at {Config.MODEL_PATH}")
            exit()

        # 3. Setup Camera
        self.face_cascade = cv2.CascadeClassifier(Config.CASCADE_PATH)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((Config.INPUT_SIZE, Config.INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.temporal_avg = TemporalAveraging(Config.WINDOW_SIZE, Config.CONFIDENCE_THRESHOLD)
        self.no_face_counter = 0
        self.prev_frame_time = 0
        self.fps = 0

    def setup_mqtt(self):
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            self.client.connect(Config.MQTT_BROKER, Config.MQTT_PORT, 60)
            self.client.loop_start()
            print("✅ MQTT Connected")
        except Exception as e:
            print(f"⚠️ MQTT Error: {e}")

    def publish_emotion(self, emotion, confidence):
        if emotion not in ["UNCERTAIN", "Collecting...", "Analyzing..."]:
            expression = Config.EMOTION_TO_EXPRESSION.get(emotion, "idle")
            payload = {
                "timestamp": time.time(),
                "emotion": emotion,
                "expression": expression,
                "confidence": round(float(confidence), 2)
            }
            try:
                self.client.publish(Config.MQTT_TOPIC, json.dumps(payload))
            except: pass

    def draw_ui(self, frame, x, y, w, h, emotion, conf):
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{emotion} ({conf:.2f})", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame

    def run(self):
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # FPS
            curr = time.time()
            self.fps = 1 / (curr - self.prev_frame_time) if (curr - self.prev_frame_time) > 0 else 0
            self.prev_frame_time = curr
            
            frame_flip = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame_flip, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            
            if len(faces) > 0:
                self.no_face_counter = 0
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                face_roi = frame_flip[y:y+h, x:x+w]
                
                try:
                    # Preprocess PyTorch
                    roi_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                    input_tensor = self.transform(roi_rgb).unsqueeze(0).to(Config.DEVICE)
                    
                    with torch.no_grad():
                        output = self.model(input_tensor)
                        probs = torch.nn.functional.softmax(output, dim=1).cpu().numpy()[0]
                    
                    self.temporal_avg.add_prediction(probs)
                    emo, conf = self.temporal_avg.get_averaged_emotion()
                    
                    self.publish_emotion(emo, conf)
                    self.draw_ui(frame_flip, x, y, w, h, emo, conf)
                    
                except Exception as e: print(e)
            else:
                self.no_face_counter += 1
                if self.no_face_counter > 10: self.temporal_avg.reset()

            cv2.putText(frame_flip, f"FPS: {self.fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('FER Publisher (Intel)', frame_flip)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        cap.release()
        cv2.destroyAllWindows()
        self.client.disconnect()

if __name__ == "__main__":
    app = IntelPublisherSystem()
    app.run()