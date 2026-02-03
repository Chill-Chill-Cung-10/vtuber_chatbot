#!/usr/bin/env python3
"""
VTuber AI Chatbot - Main Application
=====================================
A PyQt5-based application for autistic users featuring a Vtuber AI companion.
Displays a split-screen view with the user's webcam and VTube Studio avatar.

Technical Stack:
- PyQt5 for GUI with high-DPI scaling and dark theme
- OpenCV for video capture
- VTube Studio for avatar rendering (via virtual webcam)
- BlackHole 2ch for audio routing (lip-sync)

Author: VTuber Chatbot Project
Date: 2025
"""

import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, 
    QVBoxLayout, QLabel, QFrame, QSplitter, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Application configuration settings."""
    
    # Camera indices (adjust these based on your system)
    USER_CAMERA_INDEX = 0          # Physical webcam (typically 0)
    AVATAR_CAMERA_INDEX = 1        # VTube Studio virtual webcam (typically 1 or 2)
    
    # Video capture settings
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30
    TIMER_INTERVAL = int(1000 / FPS)  # milliseconds between frame updates
    
    # Window settings
    WINDOW_TITLE = "VTuber AI Chatbot - For You 💜"
    WINDOW_MIN_WIDTH = 1200
    WINDOW_MIN_HEIGHT = 600
    
    # VTube Studio Steam App ID
    VTUBE_STUDIO_APP_ID = "1325860"
    
    # =========================================================================
    # AUDIO CONFIGURATION (Placeholder for future integration)
    # =========================================================================
    # Virtual audio device for TTS output -> VTube Studio lip-sync
    VIRTUAL_AUDIO_DEVICE = "BlackHole 2ch"
    # TTS engine settings will go here
    # TTS_ENGINE = "pyttsx3"  # or "edge-tts", "coqui", etc.
    # TTS_VOICE = "default"
    # TTS_RATE = 150


# =============================================================================
# DARK THEME STYLESHEET
# =============================================================================

DARK_THEME_STYLESHEET = """
/* Main Application Background */
QMainWindow, QWidget {
    background-color: #1e1e1e;
    color: #e0e0e0;
    font-family: 'SF Pro Display', 'Helvetica Neue', Arial, sans-serif;
}

/* Frame for camera views */
QFrame#userCameraFrame {
    background-color: #2b2b2b;
    border: 3px solid #4a9eff;
    border-radius: 12px;
    padding: 8px;
}

QFrame#avatarCameraFrame {
    background-color: #2b2b2b;
    border: 3px solid #ff6b9d;
    border-radius: 12px;
    padding: 8px;
}

/* Labels for camera titles */
QLabel#cameraTitle {
    color: #ffffff;
    font-size: 18px;
    font-weight: bold;
    padding: 8px;
    margin-bottom: 4px;
}

QLabel#userCameraTitle {
    color: #4a9eff;
    font-size: 18px;
    font-weight: bold;
    padding: 8px;
}

QLabel#avatarCameraTitle {
    color: #ff6b9d;
    font-size: 18px;
    font-weight: bold;
    padding: 8px;
}

/* Video display labels */
QLabel#videoLabel {
    background-color: #1a1a1a;
    border-radius: 8px;
    min-width: 320px;
    min-height: 240px;
}

/* Status bar styling */
QStatusBar {
    background-color: #252525;
    color: #888888;
    border-top: 1px solid #3a3a3a;
}

/* Splitter handle */
QSplitter::handle {
    background-color: #3a3a3a;
    width: 4px;
}

QSplitter::handle:hover {
    background-color: #5a5a5a;
}

/* Scrollbar styling for future use */
QScrollBar:vertical {
    background-color: #2b2b2b;
    width: 12px;
    border-radius: 6px;
}

QScrollBar::handle:vertical {
    background-color: #5a5a5a;
    border-radius: 6px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: #6a6a6a;
}
"""


# =============================================================================
# CAMERA WIDGET
# =============================================================================

class CameraWidget(QFrame):
    """
    A widget that displays a live camera feed using OpenCV and PyQt5.
    Handles frame capture, color conversion, and aspect ratio preservation.
    """
    
    def __init__(self, camera_index: int, title: str, frame_name: str, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.title = title
        self.cap = None
        self.is_active = False
        
        # Set object name for styling
        self.setObjectName(frame_name)
        
        # Setup UI
        self._setup_ui()
        
    def _setup_ui(self):
        """Initialize the widget's UI components."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        
        # Title label
        self.title_label = QLabel(self.title)
        self.title_label.setObjectName(
            "userCameraTitle" if "user" in self.objectName().lower() else "avatarCameraTitle"
        )
        self.title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.title_label)
        
        # Video display label
        self.video_label = QLabel()
        self.video_label.setObjectName("videoLabel")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(320, 240)
        self.video_label.setText("Connecting to camera...")
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                color: #666666;
                font-size: 14px;
                border-radius: 8px;
            }
        """)
        layout.addWidget(self.video_label, 1)  # Stretch factor of 1
        
        # Status label
        self.status_label = QLabel("Initializing...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.status_label)
        
    def start_capture(self) -> bool:
        """
        Initialize video capture from the camera.
        Returns True if successful, False otherwise.
        """
        try:
            # Try to open the camera
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                self.status_label.setText(f"❌ Camera {self.camera_index} not available")
                self.video_label.setText(f"Camera {self.camera_index} not found.\nPlease check connection.")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, Config.FPS)
            
            self.is_active = True
            self.status_label.setText(f"✅ Camera {self.camera_index} active")
            return True
            
        except Exception as e:
            self.status_label.setText(f"❌ Error: {str(e)}")
            return False
    
    def read_frame(self) -> bool:
        """
        Read a frame from the camera and display it.
        Returns True if successful, False otherwise.
        """
        if not self.cap or not self.is_active:
            return False
            
        ret, frame = self.cap.read()
        
        if not ret:
            self.status_label.setText("⚠️ Frame read error")
            return False
        
        # Convert BGR (OpenCV) to RGB (Qt)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get the dimensions
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        
        # Create QImage from the frame
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale the image to fit the label while maintaining aspect ratio
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.video_label.setPixmap(scaled_pixmap)
        return True
    
    def stop_capture(self):
        """Release the camera resource."""
        self.is_active = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.status_label.setText("⏹️ Camera stopped")
        self.video_label.clear()
        self.video_label.setText("Camera disconnected")


# =============================================================================
# MAIN WINDOW
# =============================================================================

class VTuberChatbotWindow(QMainWindow):
    """
    Main application window for the VTuber AI Chatbot.
    Features a split-screen layout with user webcam and AI avatar displays.
    """
    
    def __init__(self):
        super().__init__()
        
        # Initialize UI
        self._setup_window()
        self._setup_ui()
        self._apply_styling()
        
        # Initialize cameras
        self._setup_cameras()
        
        # Start the frame update timer
        self._setup_timer()
        
    def _setup_window(self):
        """Configure the main window properties."""
        self.setWindowTitle(Config.WINDOW_TITLE)
        self.setMinimumSize(Config.WINDOW_MIN_WIDTH, Config.WINDOW_MIN_HEIGHT)
        
        # Center the window on screen
        screen = QApplication.primaryScreen().geometry()
        x = (screen.width() - Config.WINDOW_MIN_WIDTH) // 2
        y = (screen.height() - Config.WINDOW_MIN_HEIGHT) // 2
        self.setGeometry(x, y, Config.WINDOW_MIN_WIDTH, Config.WINDOW_MIN_HEIGHT)
        
    def _setup_ui(self):
        """Create and arrange the UI components."""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)
        
        # Create splitter for 50/50 split
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        
        # Left panel - User Camera
        self.user_camera = CameraWidget(
            camera_index=Config.USER_CAMERA_INDEX,
            title="👤 User Camera",
            frame_name="userCameraFrame"
        )
        splitter.addWidget(self.user_camera)
        
        # Right panel - AI Avatar (VTube Studio)
        self.avatar_camera = CameraWidget(
            camera_index=Config.AVATAR_CAMERA_INDEX,
            title="🤖 AI Companion",
            frame_name="avatarCameraFrame"
        )
        splitter.addWidget(self.avatar_camera)
        
        # Set equal sizes for 50/50 split
        splitter.setSizes([500, 500])
        
        main_layout.addWidget(splitter)
        
        # Status bar
        self.statusBar().showMessage("Welcome! Initializing cameras...")
        
    def _apply_styling(self):
        """Apply the dark theme stylesheet."""
        self.setStyleSheet(DARK_THEME_STYLESHEET)
        
    def _setup_cameras(self):
        """Initialize both camera feeds."""
        user_ok = self.user_camera.start_capture()
        avatar_ok = self.avatar_camera.start_capture()
        
        # Update status bar
        status_parts = []
        if user_ok:
            status_parts.append("User camera: Active")
        else:
            status_parts.append("User camera: Not found")
            
        if avatar_ok:
            status_parts.append("AI avatar: Active")
        else:
            status_parts.append("AI avatar: Waiting for VTube Studio")
            
        self.statusBar().showMessage(" | ".join(status_parts))
        
    def _setup_timer(self):
        """Setup the frame update timer."""
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self._update_frames)
        self.frame_timer.start(Config.TIMER_INTERVAL)
        
    def _update_frames(self):
        """Called by timer to update both camera frames."""
        self.user_camera.read_frame()
        self.avatar_camera.read_frame()
        
    def closeEvent(self, event):
        """Handle application close - release camera resources."""
        self.frame_timer.stop()
        self.user_camera.stop_capture()
        self.avatar_camera.stop_capture()
        event.accept()


# =============================================================================
# AUDIO PROCESSING PLACEHOLDER
# =============================================================================

class AudioProcessor:
    """
    Placeholder class for future audio processing integration.
    
    This class will handle:
    - Text-to-Speech (TTS) conversion
    - Audio output routing to 'BlackHole 2ch' for VTube Studio lip-sync
    - Voice recognition (optional)
    - Audio level monitoring
    
    TODO: Implement the following methods:
    - initialize_audio_devices()
    - text_to_speech(text: str)
    - set_output_device(device_name: str)
    - get_audio_level() -> float
    """
    
    def __init__(self):
        # TODO: Initialize audio devices
        # self.tts_engine = None
        # self.output_device = Config.VIRTUAL_AUDIO_DEVICE
        pass
    
    def speak(self, text: str):
        """
        Convert text to speech and output to BlackHole 2ch.
        
        TODO: Implement TTS with output routing:
        1. Convert text to audio using TTS engine (pyttsx3, edge-tts, etc.)
        2. Route audio output to 'BlackHole 2ch' virtual audio device
        3. VTube Studio will pick up this audio for lip-sync
        
        Example implementation:
        ```python
        import pyttsx3
        engine = pyttsx3.init()
        # Set output device to BlackHole 2ch (platform-specific)
        engine.say(text)
        engine.runAndWait()
        ```
        """
        pass
    
    def set_voice(self, voice_id: str):
        """Set the TTS voice."""
        # TODO: Implement voice selection
        pass


# =============================================================================
# CHAT LOGIC PLACEHOLDER
# =============================================================================

class ChatEngine:
    """
    Placeholder class for future AI chat integration.
    
    This class will handle:
    - Local LLM integration (llama.cpp, Ollama, etc.)
    - Conversation history management
    - Context-aware responses
    - Emotion/mood tracking for avatar expressions
    
    TODO: Implement the following methods:
    - load_model(model_path: str)
    - generate_response(user_input: str) -> str
    - set_personality(personality: dict)
    - get_emotion() -> str  # For VTube Studio expression triggers
    """
    
    def __init__(self):
        # TODO: Initialize local LLM
        # self.model = None
        # self.conversation_history = []
        pass
    
    def generate_response(self, user_input: str) -> str:
        """
        Generate an AI response to user input.
        
        TODO: Implement local LLM integration:
        1. Load a local model (e.g., Llama, Mistral)
        2. Process user input with context
        3. Generate and return response
        4. Update conversation history
        """
        return "Hello! I'm your AI companion. (Placeholder response)"


# =============================================================================
# APPLICATION LAUNCHER
# =============================================================================

def launch_vtube_studio():
    """
    Attempt to launch VTube Studio via Steam.
    This runs before the main application window is created.
    """
    print("🎭 Launching VTube Studio...")
    try:
        # Launch VTube Studio via Steam
        os.system(f"open steam://rungameid/{Config.VTUBE_STUDIO_APP_ID}")
        print("✅ VTube Studio launch command sent")
    except Exception as e:
        print(f"⚠️ Could not launch VTube Studio: {e}")
        print("   Please launch VTube Studio manually")


def main():
    """Main application entry point."""
    
    # Launch VTube Studio first
    launch_vtube_studio()
    
    # Enable high-DPI scaling for macOS Retina displays
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    # Create the application
    app = QApplication(sys.argv)
    app.setApplicationName("VTuber AI Chatbot")
    app.setOrganizationName("VTuberChatbot")
    
    # Set application-wide font
    font = QFont("SF Pro Display", 12)
    app.setFont(font)
    
    # Create and show main window
    window = VTuberChatbotWindow()
    window.show()
    
    # Run the application
    print("🚀 VTuber AI Chatbot is running!")
    print("   Press Ctrl+C in terminal or close the window to exit.")
    print("\n📌 Tips:")
    print("   - Make sure VTube Studio's Virtual Webcam is enabled")
    print("   - Adjust Config.AVATAR_CAMERA_INDEX if avatar doesn't appear")
    print("   - Audio will be routed through 'BlackHole 2ch' (future feature)")
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
