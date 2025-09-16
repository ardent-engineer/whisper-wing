import os
import sys
import shutil
import torch
import torchaudio
from moviepy.editor import VideoFileClip
from datetime import timedelta
from pydub import AudioSegment
from pathlib import PurePath
import whisper
import qdarkstyle

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QMessageBox,
    QFileDialog, QProgressBar, QGroupBox, QGridLayout, QFrame, QStackedWidget,
    QSizePolicy
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QFont, QPixmap

from analysis_windows import (LlmAnalysisDialog, SentimentAnalysisWindow, 
                              StatisticalAnalysisWindow, TimestampsAnalysisWindow)

class ProcessingThread(QThread):
    progress_updated = pyqtSignal(int)
    log_message = pyqtSignal(str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, file_path, output_folder, model_name, language, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.output_folder = output_folder
        self.model_name = model_name
        self.language = language

    def run(self):
        temp_folder = os.path.join(self.output_folder, 'temp_files')
        try:
            results_folder = os.path.join(self.output_folder, 'results')
            os.makedirs(temp_folder, exist_ok=True)
            os.makedirs(results_folder, exist_ok=True)

            output_text_file = os.path.join(results_folder, 'transcription.txt')
            output_timestamp_file = os.path.join(results_folder, 'timestamps.txt')
            output_subtitle_file = os.path.join(results_folder, 'subtitles.srt')
            audio_path = os.path.join(temp_folder, 'audio.wav')

            self.progress_updated.emit(5)
            if os.path.isdir(self.file_path):
                # --- MODIFIED LOGIC ---
                self.log_message.emit("Merging audio files from directory...")
                audio_files = self.collect_audio_files(self.file_path)
                if not audio_files: raise FileNotFoundError("No supported audio files found in the directory.")
                self.merge_audio_files_to_wav(audio_files, audio_path)
                input_audio_path = audio_path
            else:
                if self.file_path.lower().endswith(('.mp4', '.mpeg', '.avi', '.mov')):
                    self.log_message.emit("Extracting audio from video...")
                    extract_audio(self.file_path, audio_path)
                else:
                    self.log_message.emit("Converting audio to WAV format...")
                    AudioSegment.from_file(self.file_path).export(audio_path, format="wav")
                input_audio_path = audio_path
            self.progress_updated.emit(30)

            self.log_message.emit("Converting to mono...")
            mono_audio_path = os.path.join(temp_folder, 'audio_mono.wav')
            if convert_to_mono(input_audio_path, mono_audio_path):
                transcribe_input_path = mono_audio_path
            else:
                transcribe_input_path = input_audio_path
            self.progress_updated.emit(50)

            self.log_message.emit(f"Transcribing with '{self.model_name}' model...")
            transcribe_and_save(transcribe_input_path, output_text_file, output_timestamp_file, output_subtitle_file, self.model_name, self.language)
            self.progress_updated.emit(100)
            
            self.finished.emit("Processing completed successfully!")
        except Exception as e:
            self.error.emit(f"An error occurred: {str(e)}")
        finally:
            if os.path.exists(temp_folder):
                self.log_message.emit("Cleaning up temporary files...")
                shutil.rmtree(temp_folder)

    # --- MODIFIED FUNCTION ---
    def collect_audio_files(self, base_directory):
        supported_extensions = ('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.wma')
        audio_files = [os.path.join(root, file) for root, _, files in os.walk(base_directory) 
                       for file in files if file.lower().endswith(supported_extensions)]
        audio_files.sort()
        return audio_files

    # --- MODIFIED FUNCTION ---
    def merge_audio_files_to_wav(self, audio_files, output_file):
        combined = AudioSegment.empty()
        for i, audio_file in enumerate(audio_files):
            # pydub auto-detects format, so no 'format' parameter is needed
            combined += AudioSegment.from_file(audio_file)
            self.progress_updated.emit(int(5 + (25 * (i + 1) / len(audio_files))))
        combined.export(output_file, format="wav")

def extract_audio(video_path, audio_path):
    with VideoFileClip(video_path) as video:
        video.audio.write_audiofile(audio_path, logger=None)

def to_srt_time(seconds):
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

def convert_to_mono(audio_path, mono_audio_path):
    wav, sr = torchaudio.load(audio_path)
    if wav.shape[0] > 1:
        wav_mono = torch.mean(wav, dim=0, keepdim=True)
        torchaudio.save(mono_audio_path, wav_mono, sr)
        return True
    return False

def transcribe_and_save(audio_path, txt_path, ts_path, srt_path, model_name, lang):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)
    result = model.transcribe(audio_path, language=lang, fp16=torch.cuda.is_available())
    with open(txt_path, "w", encoding='utf-8') as f: f.write(result["text"])
    with open(ts_path, "w", encoding='utf-8') as f:
        for seg in result["segments"]: f.write(f"{seg['start']:.2f}-{seg['end']:.2f}: {seg['text'].strip()}\n")
    with open(srt_path, "w", encoding='utf-8') as f:
        for i, seg in enumerate(result["segments"]):
            f.write(f"{i+1}\n{to_srt_time(seg['start'])} --> {to_srt_time(seg['end'])}\n{seg['text'].strip()}\n\n")

class WhisperWingApp(QWidget):
    def __init__(self):
        super().__init__()
        self.model_values = ["tiny", "base", "small", "medium", "large"]
        self.model_selection = self.model_values[3]
        self.processing_thread = None
        self.analysis_window = None

        self.setWindowTitle("WhisperWing - Radio Communication Transcription Suite")
        
        screen_geometry = QApplication.desktop().availableGeometry()
        self.setGeometry(0, 0, int(screen_geometry.width() * 0.7), int(screen_geometry.height() * 0.8))

        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(15, 15, 15, 15)
        self.layout.setSpacing(15)

        self.create_sidebar()
        self.content_area = QStackedWidget()
        self.layout.addWidget(self.content_area)

        self.create_file_and_folder_page()
        self.create_main_action_page()
        self.create_analysis_page()

        self.setLayout(self.layout)
        self.center()
        self.file_path = ""
        self.output_folder = ""

    def create_sidebar(self):
        self.sidebar = QFrame()
        self.sidebar.setStyleSheet("background-color: #333; border-radius: 12px;")
        self.sidebar.setFixedWidth(450)
        
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(20, 20, 20, 20)
        sidebar_layout.setSpacing(15)

        self.nav_buttons = {
            "I/O Selection": QPushButton("📁 I/O Selection"),
            "Start Transcription": QPushButton("🚀 Start Transcription"),
            "Analysis": QPushButton("📊 Analysis")
        }

        for button_text, button in self.nav_buttons.items():
            button.setStyleSheet(self.nav_button_style())
            button.clicked.connect(self.change_page)
            sidebar_layout.addWidget(button)
        
        sidebar_layout.addStretch(1)

        self.logo_label = QLabel()
        logo_path = "assets/logo_left.png"
        if os.path.exists(logo_path):
            pixmap = QPixmap(logo_path).scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.logo_label.setPixmap(pixmap)
        self.logo_label.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(self.logo_label)

        self.nav_buttons["I/O Selection"].setChecked(True)
        self.layout.addWidget(self.sidebar)
    
    def create_file_and_folder_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("📁 Input & Output Selection")
        group.setStyleSheet(self.group_style("#FF9800"))
        layout.addWidget(group)

        content_layout = QGridLayout()
        self.file_button = QPushButton("📂 Select Input File or Directory")
        self.file_button.clicked.connect(self.select_input)
        self.file_label = QLabel("No input selected.")
        self.output_button = QPushButton("📂 Select Output Folder")
        self.output_button.clicked.connect(self.select_folder)
        self.output_label = QLabel("No output folder selected.")
        
        for widget in [self.file_button, self.file_label, self.output_button, self.output_label]:
            widget.setFont(QFont("Arial", 11))
            if isinstance(widget, QPushButton): widget.setStyleSheet(self.button_style(small=True))
            else: widget.setStyleSheet("color: #FFFFFF; padding: 5px;")
        
        content_layout.addWidget(self.file_button, 0, 0); content_layout.addWidget(self.file_label, 1, 0)
        content_layout.addWidget(self.output_button, 0, 1); content_layout.addWidget(self.output_label, 1, 1)
        group.setLayout(content_layout)
        self.content_area.addWidget(page)
    
    def create_main_action_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("🚀 Transcription Controls")
        group.setStyleSheet(self.group_style("#FF9800"))
        layout.addWidget(group)
        content_layout = QVBoxLayout()
        model_layout = QHBoxLayout()
        self.medium_button = QPushButton("Medium Model")
        self.medium_button.setCheckable(True); self.medium_button.setChecked(True)
        self.medium_button.clicked.connect(self.on_medium_button_clicked)
        self.large_button = QPushButton("Large Model")
        self.large_button.setCheckable(True)
        self.large_button.clicked.connect(self.on_large_button_clicked)
        for btn in [self.medium_button, self.large_button]:
            btn.setStyleSheet(self.toggle_button_style())
            model_layout.addWidget(btn)
        content_layout.addLayout(model_layout)
        
        self.start_button = QPushButton("🚀 Start Transcription")
        self.start_button.setStyleSheet(self.button_style(small=True))
        self.start_button.clicked.connect(self.start_processing_thread)
        content_layout.addWidget(self.start_button)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet(self.progress_style())
        content_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("Status: Idle")
        self.status_label.setStyleSheet("color: #CCCCCC; font-size: 11pt;")
        content_layout.addWidget(self.status_label)
        
        content_layout.addStretch(1)
        group.setLayout(content_layout)
        self.content_area.addWidget(page)

    def create_analysis_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("📊 Analysis Options")
        group.setStyleSheet(self.group_style("#FF9800"))
        layout.addWidget(group)
        content_layout = QGridLayout()
        content_layout.setSpacing(25)
        
        buttons = {
            "📝 Communication \n Summary": self.open_summarization,
            "😊 SRT Sentiment": self.open_sentiment_analysis,
            "📈 Statistics": self.open_statistical_analysis,
            "⏱️ Timestamps": self.open_timestamp_analysis
        }
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

        for (text, method), pos in zip(buttons.items(), positions):
            btn = QPushButton(text)
            btn.clicked.connect(method)
            btn.setStyleSheet(self.button_style())
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            content_layout.addWidget(btn, pos[0], pos[1])
            
        group.setLayout(content_layout)
        self.content_area.addWidget(page)

    def change_page(self):
        clicked_button = self.sender()
        for btn_text, btn in self.nav_buttons.items():
            is_current = (btn == clicked_button)
            btn.setChecked(is_current)
            if is_current:
                self.content_area.setCurrentIndex(list(self.nav_buttons.keys()).index(btn_text))

    def select_input(self):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Choose Input Type")
        # --- MODIFIED TEXT ---
        msg_box.setText("Select a single media file or a directory of audio files?")
        file_button = msg_box.addButton("Single File", QMessageBox.AcceptRole)
        dir_button = msg_box.addButton("Directory", QMessageBox.AcceptRole)
        msg_box.exec_()
        
        path = ""
        if msg_box.clickedButton() == file_button:
            path, _ = QFileDialog.getOpenFileName(self, "Select Media File", "", "Media Files (*.mp4 *.mp3 *.wav *.flac *.m4a *.avi *.mov)")
        elif msg_box.clickedButton() == dir_button:
            path = QFileDialog.getExistingDirectory(self, "Select Directory")
        if path: self.file_path = path; self.file_label.setText(f"Input: ...{os.path.basename(path)[-40:]}")

    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_path: self.output_folder = folder_path; self.output_label.setText(f"Output: ...{os.path.basename(folder_path)[-40:]}")

    def on_medium_button_clicked(self):
        self.large_button.setChecked(False); self.medium_button.setChecked(True)
        self.model_selection = self.model_values[3]
        
    def on_large_button_clicked(self):
        self.medium_button.setChecked(False); self.large_button.setChecked(True)
        self.model_selection = self.model_values[4]

    def start_processing_thread(self):
        if not self.file_path or not self.output_folder:
            QMessageBox.warning(self, "Input Error", "Please select both an input and an output folder.")
            return
        self.start_button.setEnabled(False); self.start_button.setText("Processing...")
        self.progress_bar.setValue(0); self.status_label.setText("Status: Starting...")
        self.processing_thread = ProcessingThread(self.file_path, self.output_folder, self.model_selection, "en")
        self.processing_thread.progress_updated.connect(self.progress_bar.setValue)
        self.processing_thread.log_message.connect(self.status_label.setText)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.start()

    def on_processing_finished(self, message):
        self.start_button.setEnabled(True); self.start_button.setText("🚀 Start Transcription")
        self.progress_bar.setValue(100); self.status_label.setText("Status: Finished")
        QMessageBox.information(self, "Success", message)

    def on_processing_error(self, error_message):
        self.start_button.setEnabled(True); self.start_button.setText("🚀 Start Transcription")
        self.progress_bar.setValue(0); self.status_label.setText("Status: Error")
        QMessageBox.critical(self, "Error", error_message)

    def open_summarization(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Transcription File", "", "Text Files (*.txt)")
        if path:
            prompt = "The following is a radio communication transcript. Provide a concise, factual summary of key events and exchanges.\n\nTranscript: {text}"
            self.analysis_window = LlmAnalysisDialog(path, prompt, "Communication Summary", self)
            
    def open_sentiment_analysis(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Subtitles File", "", "Subtitles (*.srt)")
        if path: self.analysis_window = SentimentAnalysisWindow(path, self)

    def open_statistical_analysis(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Subtitles File", "", "Subtitles (*.srt)")
        if path: self.analysis_window = StatisticalAnalysisWindow(path); self.analysis_window.exec_()

    def open_timestamp_analysis(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Subtitles File", "", "Subtitles (*.srt)")
        if path: self.analysis_window = TimestampsAnalysisWindow(path); self.analysis_window.exec_()

    def center(self):
        qr = self.frameGeometry()
        cp = QApplication.desktop().availableGeometry().center()
        qr.moveCenter(cp); self.move(qr.topLeft())

    def nav_button_style(self):
        return """
            QPushButton {
                font-size: 13pt; padding: 15px; border: 1px solid #555; border-radius: 8px;
                background-color: #444; color: #EEE; font-weight: bold;
            }
            QPushButton:hover { background-color: #555; }
            QPushButton:pressed { background-color: #666; }
            QPushButton:checked { background-color: #007ACC; border-color: #005A9E; }
        """
    def group_style(self, color):
        return f"""
            QGroupBox {{
                font-size: 13pt; border: 2px solid {color}; border-radius: 12px;
                padding-top: 30px; margin-top: 12px; background-color: #2D2D2D;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin; subcontrol-position: top center;
                padding: 5px 20px; background-color: {color}; color: #222;
                border-radius: 8px; font-weight: bold;
            }}
        """
    def button_style(self, small=False):
        min_height = "50px" if small else "160px"
        font_size = "12pt" if small else "16pt"
        return f"""
            QPushButton {{
                font-size: {font_size}; padding: 15px; border: 2px solid #FF9800;
                border-radius: 12px; background-color: #333; color: #FF9800;
                font-weight: bold; min-height: {min_height};
            }}
            QPushButton:hover {{ background-color: #FF9800; color: #333; }}
            QPushButton:pressed {{ background-color: #E68900; }}
            QPushButton:disabled {{ background-color: #555; color: #888; border-color: #666; }}
        """
    def toggle_button_style(self):
        return """
            QPushButton {
                font-size: 12pt; padding: 12px; border: 1px solid #777; border-radius: 8px;
                background-color: #555; color: #FFF; font-weight: bold; min-height: 45px;
            }
            QPushButton:checked { background-color: #FF9800; color: #222; border-color: #E68900; }
            QPushButton:hover { border-color: #FF9800; }
        """
    def progress_style(self):
        return """
            QProgressBar {
                height: 30px; border: 2px solid #555; border-radius: 10px;
                background-color: #333; text-align: center; color: #FFF; font-size: 10pt;
            }
            QProgressBar::chunk { background-color: #FF9800; border-radius: 8px; }
        """

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    window = WhisperWingApp()
    window.show()
    app.exec_()
    sys.exit()