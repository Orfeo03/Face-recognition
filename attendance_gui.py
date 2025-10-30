import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
from datetime import datetime, date
import cv2
from PIL import Image, ImageTk
import threading
import os
from main import FaceRecognitionAttendanceSystem  # Import your main class

class AttendanceGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize the attendance system
        self.attendance_system = FaceRecognitionAttendanceSystem()
        
        # Video capture variables
        self.video_capture = None
        self.is_recognizing = False
        self.current_frame = None
        
        # GUI variables
        self.selected_photo_path = None
        
        self.setup_gui()
        
    def setup_gui(self):
        """Setup the main GUI interface"""
        # Create main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill='both', expand=True)
        
        # Create tabs
        self.create_registration_tab()
        self.create_recognition_tab()
        self.create_attendance_tab()
        self.create_reports_tab()
        self.create_settings_tab()
        
    def create_registration_tab(self):
        """Create face registration tab"""
        reg_frame = ttk.Frame(self.notebook)
        self.notebook.add(reg_frame, text="Register Faces")
        
        # Title
        title = ttk.Label(reg_frame, text="Face Registration", font=('Arial', 16, 'bold'))
        title.pack(pady=10)
        
        # Main container
        main_container = ttk.Frame(reg_frame)
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left side - Form
        form_frame = ttk.LabelFrame(main_container, text="Employee Information", padding=20)
        form_frame.pack(side='left', fill='y', padx=(0, 10))
        
        ttk.Label(form_frame, text="Employee Name:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.name_entry = ttk.Entry(form_frame, width=25)
        self.name_entry.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(form_frame, text="Employee ID:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
        self.id_entry = ttk.Entry(form_frame, width=25)
        self.id_entry.grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(form_frame, text="Department:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.dept_entry = ttk.Entry(form_frame, width=25)
        self.dept_entry.grid(row=2, column=1, padx=5, pady=5)
        
        # Buttons
        button_frame = ttk.Frame(form_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=20)
        
        ttk.Button(button_frame, text="Select Photo", command=self.select_photo).pack(pady=5, fill='x')
        ttk.Button(button_frame, text="Take Photo", command=self.take_photo).pack(pady=5, fill='x')
        ttk.Button(button_frame, text="Register Face", command=self.register_face, 
                  style='Accent.TButton').pack(pady=10, fill='x')
        ttk.Button(button_frame, text="Clear Form", command=self.clear_registration_form).pack(pady=5, fill='x')
        
        # Right side - Photo preview
        photo_frame = ttk.LabelFrame(main_container, text="Photo Preview", padding=20)
        photo_frame.pack(side='right', fill='both', expand=True)
        
        self.photo_label = ttk.Label(photo_frame, text="No photo selected", 
                                   background='white', relief='sunken')
        self.photo_label.pack(fill='both', expand=True)
        
        # Status bar
        self.reg_status_var = tk.StringVar(value="Ready to register new employee")
        status_label = ttk.Label(reg_frame, textvariable=self.reg_status_var, 
                               font=('Arial', 9), foreground='blue')
        status_label.pack(side='bottom', pady=5)
        
    def create_recognition_tab(self):
        """Create face recognition tab"""
        rec_frame = ttk.Frame(self.notebook)
        self.notebook.add(rec_frame, text="Face Recognition")
        
        # Title
        title = ttk.Label(rec_frame, text="Real-time Face Recognition", font=('Arial', 16, 'bold'))
        title.pack(pady=10)
        
        # Main container
        main_container = ttk.Frame(rec_frame)
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left side - Video display
        video_frame = ttk.LabelFrame(main_container, text="Camera Feed", padding=10)
        video_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        self.video_label = ttk.Label(video_frame, text="Camera not started", 
                                   background='black', foreground='white')
        self.video_label.pack(fill='both', expand=True)
        
        # Control buttons
        control_frame = ttk.Frame(video_frame)
        control_frame.pack(pady=10)
        
        self.start_button = ttk.Button(control_frame, text="Start Recognition", 
                                     command=self.start_recognition, style='Accent.TButton')
        self.start_button.pack(side='left', padx=5)
        
        self.stop_button = ttk.Button(control_frame, text="Stop Recognition", 
                                    command=self.stop_recognition, state='disabled')
        self.stop_button.pack(side='left', padx=5)
        
        ttk.Button(control_frame, text="Refresh Model", 
                  command=self.refresh_model).pack(side='left', padx=5)
        
        # Right side - Status and logs
        status_frame = ttk.LabelFrame(main_container, text="Recognition Log", padding=10)
        status_frame.pack(side='right', fill='y')
        
        # Status display with scrollbar
        text_frame = ttk.Frame(status_frame)
        text_frame.pack(fill='both', expand=True)
        
        self.status_text = tk.Text(text_frame, height=20, width=40, wrap='word')
        scrollbar = ttk.Scrollbar(text_frame, orient='vertical', command=self.status_text.yview)
        self.status_text.configure(yscrollcommand=scrollbar.set)
        
        self.status_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Clear log button
        ttk.Button(status_frame, text="Clear Log", 
                  command=lambda: self.status_text.delete(1.0, tk.END)).pack(pady=5)
        
    def create_attendance_tab(self):
        """Create attendance viewing tab"""
        att_frame = ttk.Frame(self.notebook)
        self.notebook.add(att_frame, text="View Attendance")
        
        # Title
        title = ttk.Label(att_frame, text="Attendance Records", font=('Arial', 16, 'bold'))
        title.pack(pady=10)
        
        # Controls frame
        controls_frame = ttk.Frame(att_frame)
        controls_frame.pack(pady=10, padx=20, fill='x')
        
        # Date selection
        date_frame = ttk.LabelFrame(controls_frame, text="Date Selection", padding=10)
        date_frame.pack(side='left', padx=(0, 10))
        
        ttk.Label(date_frame, text="Select Date:").pack()
        self.date_var = tk.StringVar(value=date.today().strftime("%Y-%m-%d"))
        self.date_entry = ttk.Entry(date_frame, textvariable=self.date_var, width=12)
        self.date_entry.pack(pady=5)
        
        ttk.Button(date_frame, text="Today", 
                  command=lambda: self.date_var.set(date.today().strftime("%Y-%m-%d"))).pack(pady=2)
        ttk.Button(date_frame, text="View Attendance", 
                  command=self.view_attendance, style='Accent.TButton').pack(pady=5)
        
        # Export frame
        export_frame = ttk.LabelFrame(controls_frame, text="Export Options", padding=10)
        export_frame.pack(side='left')
        
        ttk.Button(export_frame, text="Export to Excel", 
                  command=self.export_attendance).pack(pady=5)
        ttk.Button(export_frame, text="Export PDF", 
                  command=self.export_pdf).pack(pady=5)
        
        # Attendance table
        table_frame = ttk.Frame(att_frame)
        table_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        # Create treeview with scrollbars
        tree_frame = ttk.Frame(table_frame)
        tree_frame.pack(fill='both', expand=True)
        
        self.attendance_tree = ttk.Treeview(tree_frame, columns=('Name', 'Time', 'Status'), 
                                          show='headings', height=15)
        self.attendance_tree.heading('Name', text='Employee Name')
        self.attendance_tree.heading('Time', text='Time')
        self.attendance_tree.heading('Status', text='Status')
        
        # Configure column widths
        self.attendance_tree.column('Name', width=200)
        self.attendance_tree.column('Time', width=100)
        self.attendance_tree.column('Status', width=100)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(tree_frame, orient='vertical', command=self.attendance_tree.yview)
        h_scrollbar = ttk.Scrollbar(tree_frame, orient='horizontal', command=self.attendance_tree.xview)
        self.attendance_tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        self.attendance_tree.pack(side='left', fill='both', expand=True)
        v_scrollbar.pack(side='right', fill='y')
        h_scrollbar.pack(side='bottom', fill='x')
        
    def create_reports_tab(self):
        """Create reports tab"""
        rep_frame = ttk.Frame(self.notebook)
        self.notebook.add(rep_frame, text="Reports")
        
        # Title
        title = ttk.Label(rep_frame, text="Attendance Reports", font=('Arial', 16, 'bold'))
        title.pack(pady=10)
        
        # Controls
        controls_frame = ttk.LabelFrame(rep_frame, text="Report Parameters", padding=15)
        controls_frame.pack(pady=10, padx=20, fill='x')
        
        # Date range selection
        range_frame = ttk.Frame(controls_frame)
        range_frame.pack()
        
        ttk.Label(range_frame, text="From:").grid(row=0, column=0, padx=5, pady=5)
        self.start_date_var = tk.StringVar()
        ttk.Entry(range_frame, textvariable=self.start_date_var, width=12).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(range_frame, text="To:").grid(row=0, column=2, padx=5, pady=5)
        self.end_date_var = tk.StringVar()
        ttk.Entry(range_frame, textvariable=self.end_date_var, width=12).grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Button(range_frame, text="Generate Report", 
                  command=self.generate_report, style='Accent.TButton').grid(row=0, column=4, padx=10, pady=5)
        ttk.Button(range_frame, text="Clear Dates", 
                  command=self.clear_date_range).grid(row=0, column=5, padx=5, pady=5)
        
        # Report display
        report_frame = ttk.Frame(rep_frame)
        report_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        self.report_text = tk.Text(report_frame, height=20, width=100, wrap='none')
        
        # Scrollbars for report
        v_scroll = ttk.Scrollbar(report_frame, orient='vertical', command=self.report_text.yview)
        h_scroll = ttk.Scrollbar(report_frame, orient='horizontal', command=self.report_text.xview)
        self.report_text.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        
        self.report_text.pack(side='left', fill='both', expand=True)
        v_scroll.pack(side='right', fill='y')
        h_scroll.pack(side='bottom', fill='x')
        
    def create_settings_tab(self):
        """Create settings tab"""
        set_frame = ttk.Frame(self.notebook)
        self.notebook.add(set_frame, text="Settings")
        
        # Title
        title = ttk.Label(set_frame, text="System Settings", font=('Arial', 16, 'bold'))
        title.pack(pady=10)
        
        # Settings form
        settings_form = ttk.LabelFrame(set_frame, text="Recognition Settings", padding=20)
        settings_form.pack(pady=20, padx=20, fill='x')
        
        ttk.Label(settings_form, text="Confidence Threshold:").grid(row=0, column=0, padx=10, pady=5, sticky='w')
        self.confidence_var = tk.DoubleVar(value=self.attendance_system.confidence_threshold)
        confidence_scale = ttk.Scale(settings_form, from_=0.1, to=1.0, variable=self.confidence_var, 
                                   orient='horizontal', length=200)
        confidence_scale.grid(row=0, column=1, padx=10, pady=5)
        self.confidence_label = ttk.Label(settings_form, text=f"{self.confidence_var.get():.2f}")
        self.confidence_label.grid(row=0, column=2, padx=5, pady=5)
        
        # Update label when scale changes
        confidence_scale.configure(command=self.update_confidence_label)
        
        ttk.Label(settings_form, text="Auto Mark Attendance:").grid(row=1, column=0, padx=10, pady=5, sticky='w')
        self.auto_mark_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(settings_form, text="Enable automatic attendance marking", 
                       variable=self.auto_mark_var).grid(row=1, column=1, padx=10, pady=5, sticky='w')
        
        ttk.Label(settings_form, text="Recognition Interval:").grid(row=2, column=0, padx=10, pady=5, sticky='w')
        self.interval_var = tk.IntVar(value=5)
        ttk.Spinbox(settings_form, from_=1, to=60, textvariable=self.interval_var, 
                   width=10).grid(row=2, column=1, padx=10, pady=5, sticky='w')
        ttk.Label(settings_form, text="seconds").grid(row=2, column=2, padx=5, pady=5, sticky='w')
        
        # System info
        info_frame = ttk.LabelFrame(set_frame, text="System Information", padding=20)
        info_frame.pack(pady=20, padx=20, fill='x')
        
        registered_count = len(self.attendance_system.face_labels)
        ttk.Label(info_frame, text=f"Registered Faces: {registered_count}").pack(anchor='w', pady=2)
        
        if os.path.exists(self.attendance_system.attendance_file):
            df = pd.read_csv(self.attendance_system.attendance_file)
            total_records = len(df)
            ttk.Label(info_frame, text=f"Total Attendance Records: {total_records}").pack(anchor='w', pady=2)
        
        # Action buttons
        button_frame = ttk.Frame(settings_form)
        button_frame.grid(row=3, column=0, columnspan=3, pady=20)
        
        ttk.Button(button_frame, text="Save Settings", 
                  command=self.save_settings, style='Accent.TButton').pack(side='left', padx=5)
        ttk.Button(button_frame, text="Reset to Default", 
                  command=self.reset_settings).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Retrain Model", 
                  command=self.retrain_model).pack(side='left', padx=5)
        
    def update_confidence_label(self, value):
        """Update confidence threshold label"""
        self.confidence_label.config(text=f"{float(value):.2f}")
        
    def select_photo(self):
        """Select photo from file system"""
        file_path = filedialog.askopenfilename(
            title="Select Employee Photo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.selected_photo_path = file_path
            self.display_selected_photo(file_path)
            self.reg_status_var.set(f"Selected: {os.path.basename(file_path)}")
            
    def display_selected_photo(self, image_path):
        """Display selected photo in the preview"""
        try:
            # Load and resize image
            img = Image.open(image_path)
            img.thumbnail((300, 300), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            self.photo_label.configure(image=photo, text="")
            self.photo_label.image = photo  # Keep a reference
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {str(e)}")
            
    def take_photo(self):
        """Take photo using webcam"""
        def capture():
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
                
            ret, frame = cap.read()
            if ret:
                # Ensure temp directory exists
                os.makedirs("images/temp", exist_ok=True)
                filename = f"images/temp/photo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                self.selected_photo_path = filename
                self.display_selected_photo(filename)
                self.reg_status_var.set(f"Photo captured: {os.path.basename(filename)}")
            else:
                messagebox.showerror("Error", "Could not capture photo")
            
            cap.release()
            
        threading.Thread(target=capture, daemon=True).start()
        
    def register_face(self):
        """Register a new face"""
        if not self.selected_photo_path:
            messagebox.showerror("Error", "Please select or take a photo first")
            return
            
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Error", "Please enter employee name")
            return
        
        employee_id = self.id_entry.get().strip()
        department = self.dept_entry.get().strip()
        
        self.reg_status_var.set("Registering face...")
        self.root.update()
        
        success = self.attendance_system.register_face(
            self.selected_photo_path, name, employee_id, department
        )
        
        if success:
            messagebox.showinfo("Success", f"Face registered successfully for {name}")
            self.clear_registration_form()
            self.reg_status_var.set("Registration completed successfully")
        else:
            messagebox.showerror("Error", "Failed to register face. Please check if face is clearly visible.")
            self.reg_status_var.set("Registration failed")
            
    def clear_registration_form(self):
        """Clear the registration form"""
        self.name_entry.delete(0, tk.END)
        self.id_entry.delete(0, tk.END)
        self.dept_entry.delete(0, tk.END)
        self.photo_label.configure(image="", text="No photo selected")
        self.photo_label.image = None
        self.selected_photo_path = None
        self.reg_status_var.set("Form cleared - Ready for new registration")
        
    def start_recognition(self):
        """Start face recognition"""
        self.is_recognizing = True
        self.start_button.config(state='disabled')
        self.stop_button.config(state='normal')
        
        def recognition_loop():
            self.video_capture = cv2.VideoCapture(0)
            
            if not self.video_capture.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                self.stop_recognition()
                return
            
            last_recognition_time = {}
            
            while self.is_recognizing:
                ret, frame = self.video_capture.read()
                if not ret:
                    break
                
                self.current_frame = frame.copy()
                
                # Recognize faces
                recognized_faces = self.attendance_system.recognize_faces(frame)
                
                # Update status
                current_time = datetime.now()
                if recognized_faces:
                    for name, confidence in recognized_faces:
                        status_msg = f"{current_time.strftime('%H:%M:%S')} - Recognized: {name} (Confidence: {confidence:.2f})\n"
                        self.status_text.insert(tk.END, status_msg)
                        self.status_text.see(tk.END)
                        
                        # Auto mark attendance with cooldown
                        if (self.auto_mark_var.get() and confidence > 0.7 and 
                            (name not in last_recognition_time or 
                             (current_time - last_recognition_time[name]).seconds > self.interval_var.get())):
                            
                            if self.attendance_system.mark_attendance(name):
                                self.status_text.insert(tk.END, f"    → Attendance marked for {name}\n")
                                last_recognition_time[name] = current_time
                            else:
                                self.status_text.insert(tk.END, f"    → Attendance already marked for {name}\n")
                            self.status_text.see(tk.END)
                
                # Convert frame for display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_pil = frame_pil.resize((640, 480))
                frame_tk = ImageTk.PhotoImage(frame_pil)
                
                self.video_label.config(image=frame_tk, text="")
                self.video_label.image = frame_tk
                
            if self.video_capture:
                self.video_capture.release()
            
        threading.Thread(target=recognition_loop, daemon=True).start()
        
    def stop_recognition(self):
        """Stop face recognition"""
        self.is_recognizing = False
        self.start_button.config(state='normal')
        self.stop_button.config(state='disabled')
        self.video_label.config(image="", text="Camera stopped")
        self.video_label.image = None
        
    def refresh_model(self):
        """Refresh the face recognition model"""
        self.attendance_system.train_model()
        messagebox.showinfo("Success", "Model refreshed successfully")
        
    def view_attendance(self):
        """View attendance for selected date"""
        selected_date = self.date_var.get()
        try:
            datetime.strptime(selected_date, '%Y-%m-%d')  # Validate date format
        except ValueError:
            messagebox.showerror("Error", "Invalid date format. Use YYYY-MM-DD")
            return
            
        attendance = self.attendance_system.get_daily_attendance(selected_date)
        
        # Clear existing data
        for item in self.attendance_tree.get_children():
            self.attendance_tree.delete(item)
            
        # Add new data
        if not attendance.empty:
            for _, row in attendance.iterrows():
                self.attendance_tree.insert('', 'end', values=(row['Name'], row['Time'], row['Status']))
        else:
            self.attendance_tree.insert('', 'end', values=("No records found", "", ""))
            
    def export_attendance(self):
        """Export attendance to Excel"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv")]
        )
        if filename:
            try:
                start_date = self.start_date_var.get() or None
                end_date = self.end_date_var.get() or None
                
                if self.attendance_system.export_attendance(filename, start_date, end_date):
                    messagebox.showinfo("Success", f"Attendance exported to {filename}")
                else:
                    messagebox.showerror("Error", "Failed to export attendance")
            except Exception as e:
                messagebox.showerror("Error", f"Export failed: {str(e)}")
    
    def export_pdf(self):
        """Export attendance to PDF (placeholder)"""
        messagebox.showinfo("Info", "PDF export feature will be implemented in future version")
        
    def generate_report(self):
        """Generate attendance report"""
        start_date = self.start_date_var.get() or None
        end_date = self.end_date_var.get() or None
        
        try:
            if start_date:
                datetime.strptime(start_date, '%Y-%m-%d')
            if end_date:
                datetime.strptime(end_date, '%Y-%m-%d')
        except ValueError:
            messagebox.showerror("Error", "Invalid date format. Use YYYY-MM-DD")
            return
        
        report = self.attendance_system.generate_attendance_report(start_date, end_date)
        
        # Display report
        self.report_text.delete(1.0, tk.END)
        if not report.empty:
            report_str = "ATTENDANCE REPORT\n"
            report_str += "=" * 50 + "\n\n"
            if start_date and end_date:
                report_str += f"Period: {start_date} to {end_date}\n\n"
            report_str += report.to_string()
        else:
            report_str = "No attendance data found for the specified period."
            
        self.report_text.insert(tk.END, report_str)
        
    def clear_date_range(self):
        """Clear date range inputs"""
        self.start_date_var.set("")
        self.end_date_var.set("")
        
    def save_settings(self):
        """Save system settings"""
        self.attendance_system.confidence_threshold = self.confidence_var.get()
        messagebox.showinfo("Success", "Settings saved successfully")
        
    def reset_settings(self):
        """Reset settings to default"""
        self.confidence_var.set(0.6)
        self.auto_mark_var.set(True)
        self.interval_var.set(5)
        self.update_confidence_label(0.6)
        
    def retrain_model(self):
        """Retrain the face recognition model"""
        try:
            self.attendance_system.train_model()
            messagebox.showinfo("Success", "Model retrained successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to retrain model: {str(e)}")
    
    def on_closing(self):
        """Handle application closing"""
        if self.is_recognizing:
            self.stop_recognition()
        self.root.destroy()

def main():
    root = tk.Tk()
    
    # Configure style
    style = ttk.Style()
    style.theme_use('clam')
    
    # Create custom styles
    style.configure('Accent.TButton', foreground='white', background='#0078d4')
    style.map('Accent.TButton', background=[('active', '#106ebe')])
    
    app = AttendanceGUI(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    root.mainloop()

if __name__ == "__main__":
    main()