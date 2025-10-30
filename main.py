import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
import json
import pickle
from pathlib import Path

class FaceRecognitionAttendanceSystem:
    def __init__(self):
        self.confidence_threshold = 0.6
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # File paths
        self.faces_dir = "images/employees"
        self.temp_dir = "images/temp"
        self.data_dir = "data"
        self.model_file = "data/face_model.yml"
        self.labels_file = "data/face_labels.json"
        self.attendance_file = "data/attendance_log.csv"
        self.employee_db_file = "data/employee_database.csv"
        
        # Create directories if they don't exist
        self.create_directories()
        
        # Load existing model and labels
        self.face_labels = {}
        self.label_to_name = {}
        self.load_model_and_labels()
        
    def create_directories(self):
        """Create necessary directories"""
        directories = [self.faces_dir, self.temp_dir, self.data_dir, "reports", "backups", "logs"]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def load_model_and_labels(self):
        """Load existing face recognition model and labels"""
        try:
            if os.path.exists(self.labels_file):
                with open(self.labels_file, 'r') as f:
                    self.face_labels = json.load(f)
                    # Create reverse mapping
                    self.label_to_name = {v: k for k, v in self.face_labels.items()}
                    
            if os.path.exists(self.model_file) and self.face_labels:
                self.face_recognizer.read(self.model_file)
                print(f"Loaded model with {len(self.face_labels)} registered faces")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.face_labels = {}
            self.label_to_name = {}
    
    def save_model_and_labels(self):
        """Save face recognition model and labels"""
        try:
            with open(self.labels_file, 'w') as f:
                json.dump(self.face_labels, f)
            self.face_recognizer.save(self.model_file)
            print("Model and labels saved successfully")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def detect_faces(self, image):
        """Detect faces in an image"""
        if isinstance(image, str):
            # If image is a file path
            img = cv2.imread(image)
        else:
            # If image is already loaded
            img = image
            
        if img is None:
            return []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces, gray
    
    def extract_face_features(self, image_path):
        """Extract face features from an image"""
        faces, gray = self.detect_faces(image_path)
        
        if len(faces) == 0:
            print(f"No faces detected in {image_path}")
            return None
        
        # Use the largest face detected
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        face_roi = gray[y:y+h, x:x+w]
        
        # Resize face to standard size
        face_roi = cv2.resize(face_roi, (200, 200))
        return face_roi
    
    def register_face(self, image_path, name, employee_id=None, department=None):
        """Register a new face from image file"""
        try:
            # Extract face features
            face_features = self.extract_face_features(image_path)
            if face_features is None:
                return False
            
            # Create employee directory if it doesn't exist
            employee_dir = os.path.join(self.faces_dir, name.replace(' ', '_'))
            os.makedirs(employee_dir, exist_ok=True)
            
            # Save the processed face image
            face_filename = f"{name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            face_path = os.path.join(employee_dir, face_filename)
            cv2.imwrite(face_path, face_features)
            
            # Update employee database
            self.update_employee_database(name, employee_id, department)
            
            # Retrain the model
            self.train_model()
            
            print(f"Face registered successfully for {name}")
            return True
            
        except Exception as e:
            print(f"Error registering face: {e}")
            return False
    
    def update_employee_database(self, name, employee_id=None, department=None):
        """Update or create employee database entry"""
        try:
            # Load existing database or create new
            if os.path.exists(self.employee_db_file):
                df = pd.read_csv(self.employee_db_file)
            else:
                df = pd.DataFrame(columns=['id', 'name', 'department', 'position'])
            
            # Check if employee already exists
            if not df[df['name'] == name].empty:
                # Update existing entry
                df.loc[df['name'] == name, 'id'] = employee_id or df.loc[df['name'] == name, 'id'].iloc[0]
                df.loc[df['name'] == name, 'department'] = department or df.loc[df['name'] == name, 'department'].iloc[0]
            else:
                # Add new entry
                new_row = pd.DataFrame({
                    'id': [employee_id or f"EMP{len(df)+1:03d}"],
                    'name': [name],
                    'department': [department or "General"],
                    'position': ["Employee"]
                })
                df = pd.concat([df, new_row], ignore_index=True)
            
            df.to_csv(self.employee_db_file, index=False)
            
        except Exception as e:
            print(f"Error updating employee database: {e}")
    
    def train_model(self):
        """Train the face recognition model with all registered faces"""
        faces = []
        labels = []
        
        # Clear existing labels
        self.face_labels = {}
        current_label = 0
        
        # Load all face images
        for person_dir in os.listdir(self.faces_dir):
            person_path = os.path.join(self.faces_dir, person_dir)
            if os.path.isdir(person_path):
                person_name = person_dir.replace('_', ' ')
                self.face_labels[person_name] = current_label
                
                for image_file in os.listdir(person_path):
                    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(person_path, image_file)
                        face_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                        if face_img is not None:
                            faces.append(face_img)
                            labels.append(current_label)
                
                current_label += 1
        
        if len(faces) > 0:
            # Train the recognizer
            self.face_recognizer.train(faces, np.array(labels))
            
            # Update label mapping
            self.label_to_name = {v: k for k, v in self.face_labels.items()}
            
            # Save model and labels
            self.save_model_and_labels()
            print(f"Model trained with {len(faces)} face samples from {len(self.face_labels)} people")
        else:
            print("No faces found for training")
    
    def recognize_faces(self, frame):
        """Recognize faces in a frame"""
        faces, gray = self.detect_faces(frame)
        recognized_faces = []
        
        if len(faces) == 0 or not self.face_labels:
            return recognized_faces
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))
            
            # Recognize face
            label, confidence = self.face_recognizer.predict(face_roi)
            
            # Convert confidence to similarity (lower confidence = higher similarity)
            confidence_percentage = 1.0 - (confidence / 100.0)
            confidence_percentage = max(0, min(1, confidence_percentage))
            
            if confidence_percentage >= self.confidence_threshold and label in self.label_to_name:
                name = self.label_to_name[label]
                recognized_faces.append((name, confidence_percentage))
                
                # Draw rectangle and name on frame
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ({confidence_percentage:.2f})", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                # Unknown face
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        return recognized_faces
    
    def mark_attendance(self, name):
        """Mark attendance for a person"""
        try:
            current_date = date.today().strftime('%Y-%m-%d')
            current_time = datetime.now().strftime('%H:%M:%S')
            
            # Load existing attendance or create new
            if os.path.exists(self.attendance_file):
                df = pd.read_csv(self.attendance_file)
            else:
                df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
            
            # Check if already marked for today
            today_attendance = df[(df['Name'] == name) & (df['Date'] == current_date)]
            if not today_attendance.empty:
                print(f"Attendance already marked for {name} today")
                return False
            
            # Determine status based on time
            status = 'Present'
            current_hour = datetime.now().hour
            current_minute = datetime.now().minute
            
            if current_hour > 9 or (current_hour == 9 and current_minute > 15):
                status = 'Late'
            
            # Add new attendance record
            new_record = pd.DataFrame({
                'Name': [name],
                'Date': [current_date],
                'Time': [current_time],
                'Status': [status]
            })
            
            df = pd.concat([df, new_record], ignore_index=True)
            df.to_csv(self.attendance_file, index=False)
            
            print(f"Attendance marked for {name} at {current_time} - Status: {status}")
            return True
            
        except Exception as e:
            print(f"Error marking attendance: {e}")
            return False
    
    def get_daily_attendance(self, date_str):
        """Get attendance records for a specific date"""
        try:
            if os.path.exists(self.attendance_file):
                df = pd.read_csv(self.attendance_file)
                daily_attendance = df[df['Date'] == date_str]
                return daily_attendance
            else:
                return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
        except Exception as e:
            print(f"Error getting daily attendance: {e}")
            return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
    
    def export_attendance(self, filename, start_date=None, end_date=None):
        """Export attendance records to Excel"""
        try:
            if os.path.exists(self.attendance_file):
                df = pd.read_csv(self.attendance_file)
                
                if start_date and end_date:
                    df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
                
                df.to_excel(filename, index=False)
                return True
            return False
        except Exception as e:
            print(f"Error exporting attendance: {e}")
            return False
    
    def generate_attendance_report(self, start_date=None, end_date=None):
        """Generate attendance report"""
        try:
            if not os.path.exists(self.attendance_file):
                return pd.DataFrame()
            
            df = pd.read_csv(self.attendance_file)
            
            if start_date and end_date:
                df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
            
            # Generate summary report
            report = df.groupby('Name').agg({
                'Date': 'count',
                'Status': lambda x: (x == 'Present').sum()
            }).rename(columns={'Date': 'Total_Days', 'Status': 'Present_Days'})
            
            report['Late_Days'] = df[df['Status'] == 'Late'].groupby('Name').size().fillna(0)
            report['Attendance_Rate'] = (report['Present_Days'] / report['Total_Days'] * 100).round(2)
            
            return report
            
        except Exception as e:
            print(f"Error generating report: {e}")
            return pd.DataFrame()

if __name__ == "__main__":
    # Test the system
    system = FaceRecognitionAttendanceSystem()
    print("Face Recognition Attendance System initialized successfully")