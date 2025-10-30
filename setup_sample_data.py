import os
import cv2
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json
from pathlib import Path

def create_project_structure():
    """Create necessary folders for the project"""
    folders = [
        'images/employees',
        'images/temp',
        'data',
        'reports',
        'backups',
        'logs',
        'config'
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✓ Created folder: {folder}")

def install_requirements():
    """Check and install required packages"""
    required_packages = [
        'opencv-python',
        'opencv-contrib-python',
        'pandas',
        'numpy',
        'pillow',
        'openpyxl'
    ]
    
    print("Checking required packages...")
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
            elif package == 'opencv-contrib-python':
                # Check if face recognition is available
                try:
                    cv2.face.LBPHFaceRecognizer_create()
                except AttributeError:
                    missing_packages.append(package)
            elif package == 'pandas':
                import pandas
            elif package == 'numpy':
                import numpy
            elif package == 'pillow':
                import PIL
            elif package == 'openpyxl':
                import openpyxl
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing packages: {', '.join(missing_packages)}")
        print("Please install them using:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    else:
        print("✓ All required packages are installed")
        return True

def create_config_file():
    """Create configuration file"""
    config = {
        "system": {
            "confidence_threshold": 0.6,
            "auto_mark_attendance": True,
            "recognition_interval": 5,
            "camera_index": 0
        },
        "paths": {
            "faces_dir": "images/employees",
            "temp_dir": "images/temp",
            "data_dir": "data",
            "model_file": "data/face_model.yml",
            "labels_file": "data/face_labels.json",
            "attendance_file": "data/attendance_log.csv",
            "employee_db_file": "data/employee_database.csv"
        },
        "attendance": {
            "work_start_time": "09:00",
            "late_threshold_minutes": 15,
            "work_days": [0, 1, 2, 3, 4]  # Monday to Friday
        }
    }
    
    with open('config/config.json', 'w') as f:
        json.dump(config, f, indent=4)
    print("✓ Created configuration file: config/config.json")

def capture_sample_photos():
    """Capture photos for registration using webcam"""
    print("\n" + "="*50)
    print("PHOTO CAPTURE UTILITY")
    print("="*50)
    print("Instructions:")
    print("- Position yourself in front of the camera")
    print("- Press SPACE to capture photo")
    print("- Press ESC to exit")
    print("- Take multiple photos from different angles")
    print("="*50 + "\n")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return False
    
    photo_count = 0
    current_person = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Could not read from camera")
            break
        
        # Add instructions overlay
        cv2.putText(frame, "Press SPACE to capture, ESC to exit", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if current_person:
            cv2.putText(frame, f"Current: {current_person} (Photo {photo_count})", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow('Photo Capture - Face Recognition System', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE key
            if not current_person:
                current_person = input("\nEnter person's name: ").strip()
                if not current_person:
                    continue
                # Create person directory
                person_dir = os.path.join("images/employees", current_person.replace(' ', '_'))
                os.makedirs(person_dir, exist_ok=True)
                photo_count = 0
            
            photo_count += 1
            filename = f"images/employees/{current_person.replace(' ', '_')}/{current_person.replace(' ', '_')}_{photo_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"✓ Photo {photo_count} saved: {filename}")
            
            # Ask if user wants to continue with same person
            if photo_count >= 3:
                choice = input(f"Continue with {current_person}? (y/n): ").lower()
                if choice != 'y':
                    current_person = None
                    photo_count = 0
                    
        elif key == 27:  # ESC key
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✓ Photo capture session completed")
    return True

def create_employee_database():
    """Create a sample employee database"""
    employees = [
        {"id": "EMP001", "name": "John Doe", "department": "IT", "position": "Developer", "email": "john.doe@company.com"},
        {"id": "EMP002", "name": "Jane Smith", "department": "HR", "position": "Manager", "email": "jane.smith@company.com"},
        {"id": "EMP003", "name": "Mike Johnson", "department": "Finance", "position": "Analyst", "email": "mike.johnson@company.com"},
        {"id": "EMP004", "name": "Sarah Wilson", "department": "Marketing", "position": "Coordinator", "email": "sarah.wilson@company.com"},
        {"id": "EMP005", "name": "David Brown", "department": "IT", "position": "System Admin", "email": "david.brown@company.com"},
        {"id": "EMP006", "name": "Lisa Garcia", "department": "Sales", "position": "Representative", "email": "lisa.garcia@company.com"},
        {"id": "EMP007", "name": "Tom Wilson", "department": "Operations", "position": "Supervisor", "email": "tom.wilson@company.com"}
    ]
    
    df = pd.DataFrame(employees)
    df.to_csv('data/employee_database.csv', index=False)
    print(f"✓ Employee database created with {len(employees)} employees: data/employee_database.csv")
    return df

def generate_sample_attendance():
    """Generate sample attendance data for testing reports"""
    employees = ["John Doe", "Jane Smith", "Mike Johnson", "Sarah Wilson", "David Brown", "Lisa Garcia", "Tom Wilson"]
    
    # Generate 30 days of sample data
    start_date = datetime.now() - timedelta(days=30)
    attendance_records = []
    
    for i in range(30):
        current_date = start_date + timedelta(days=i)
        
        # Skip weekends (Saturday=5, Sunday=6)
        if current_date.weekday() >= 5:
            continue
            
        for employee in employees:
            # 85% attendance rate (more realistic)
            if random.random() < 0.85:
                # Random arrival time between 8:00 and 10:00
                hour = random.randint(8, 9)
                minute = random.randint(0, 59)
                
                # Sometimes people arrive late
                if random.random() < 0.15:  # 15% chance of being late
                    hour = 9
                    minute = random.randint(16, 59)
                
                attendance_records.append({
                    'Name': employee,
                    'Date': current_date.strftime('%Y-%m-%d'),
                    'Time': f"{hour:02d}:{minute:02d}:00",
                    'Status': 'Present' if (hour < 9 or (hour == 9 and minute <= 15)) else 'Late'
                })
    
    df = pd.DataFrame(attendance_records)
    df.to_csv('data/attendance_log.csv', index=False)
    print(f"✓ Generated {len(attendance_records)} sample attendance records")

def test_camera():
    """Test camera functionality"""
    print("\nTesting camera...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Camera test failed: Could not open camera")
        return False
    
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera test failed: Could not read from camera")
        cap.release()
        return False
    
    print("✓ Camera test passed")
    cap.release()
    return True

def test_face_detection():
    """Test face detection functionality"""
    print("Testing face detection...")
    
    try:
        # Initialize face cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Test with camera
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                print(f"✓ Face detection test passed - Detected {len(faces)} faces")
            cap.release()
        else:
            print("⚠ Could not test face detection with camera")
        
        return True
    except Exception as e:
        print(f"❌ Face detection test failed: {e}")
        return False

def test_face_recognition():
    """Test face recognition functionality"""
    print("Testing face recognition...")
    
    try:
        # Test if face recognition is available
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        print("✓ Face recognition test passed")
        return True
    except Exception as e:
        print(f"❌ Face recognition test failed: {e}")
        print("Note: You may need to install opencv-contrib-python")
        return False

def create_sample_face_data():
    """Create sample face data for testing"""
    print("Creating sample face data...")
    
    # Create some dummy face data
    sample_faces = []
    sample_labels = []
    
    for i in range(3):
        # Create a random face-like image (for testing purposes)
        face_img = np.random.randint(0, 255, (200, 200), dtype=np.uint8)
        sample_faces.append(face_img)
        sample_labels.append(i)
    
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(sample_faces, np.array(sample_labels))
        recognizer.save('data/test_model.yml')
        print("✓ Sample face recognition model created")
        
        # Clean up test file
        os.remove('data/test_model.yml')
        return True
    except Exception as e:
        print(f"❌ Failed to create sample face data: {e}")
        return False

def run_system_tests():
    """Run comprehensive system tests"""
    print("\n" + "="*50)
    print("RUNNING SYSTEM TESTS")
    print("="*50)
    
    tests = [
        ("Package Requirements", install_requirements),
        ("Camera Functionality", test_camera),
        ("Face Detection", test_face_detection),
        ("Face Recognition", test_face_recognition),
        ("Sample Face Data", create_sample_face_data)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
    
    print(f"\n{'='*50}")
    print(f"SYSTEM TEST RESULTS: {passed}/{total} tests passed")
    print(f"{'='*50}")
    
    return passed == total

def main():
    print("="*60)
    print("FACE RECOGNITION ATTENDANCE SYSTEM SETUP")
    print("="*60)
    
    # Step 1: Create project structure
    print("\n1. Creating project structure...")
    create_project_structure()
    
    # Step 2: Create configuration
    print("\n2. Creating configuration...")
    create_config_file()
    
    # Step 3: Run system tests
    if run_system_tests():
        print("\n✅ All system tests passed!")
    else:
        print("\n⚠ Some system tests failed. Please check the requirements.")
        return
    
    # Step 4: Create sample data
    print("\n3. Creating sample data...")
    create_employee_database()
    generate_sample_attendance()
    
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    
    print("\nNext steps:")
    print("1. Run 'python setup_enhanced.py --capture' to capture employee photos")
    print("2. Run 'python attendance_improved.py' to start the main application")
    print("3. Use the Registration tab to register employee faces")
    print("4. Test the face recognition system")
    
    print("\nOptional:")
    print("- Edit 'config/config.json' to customize system settings")
    print("- Check 'data/' folder for sample data files")

def capture_photos_only():
    """Run only the photo capture utility"""
    create_project_structure()
    capture_sample_photos()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--capture":
        capture_photos_only()
    else:
        main()