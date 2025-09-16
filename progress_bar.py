
from PyQt5.QtWidgets import QDialog, QProgressBar, QVBoxLayout, QLabel, QDesktopWidget
from PyQt5.QtCore import Qt

class ProgressBar(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Processing...")
        self.setWindowModality(Qt.ApplicationModal)
        self.setFixedSize(450, 150)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint & ~Qt.WindowCloseButtonHint)

        layout = QVBoxLayout(self)
        
        self.label = QLabel("Please wait...", self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("font-size: 11pt; color: #EEEEEE;")
        layout.addWidget(self.label)

        self.progressBar = QProgressBar(self)
        self.progressBar.setRange(0, 100)
        self.progressBar.setStyleSheet(self.progress_style())
        layout.addWidget(self.progressBar)
        
        self.center()

    def progress_style(self):
        # --- UI SCALING CHANGE ---
        return """
            QProgressBar {
                height: 30px;
                border: 1px solid #555555;
                border-radius: 8px;
                background-color: #2D2D2D;
                text-align: center;
                color: white;
                font-size: 10pt;
            }
            QProgressBar::chunk {
                background-color: #FF9800;
                border-radius: 8px;
            }
        """

    def setValue(self, value):
        self.progressBar.setValue(value)

    def setText(self, text):
        self.label.setText(text)

    def center(self):
        qr = self.frameGeometry()
        cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())