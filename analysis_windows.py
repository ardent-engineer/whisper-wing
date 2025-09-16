import numpy as np
import matplotlib.pyplot as plt
import srt
import nltk
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from langchain_community.llms import Ollama

from PyQt5.QtWidgets import (QApplication, QDialog, QVBoxLayout, QTextEdit, QDesktopWidget, QMessageBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from progress_bar import ProgressBar
from statistical_analysis import StatisticalAnalysisWindow, TimestampsAnalysisWindow

class LlmAnalysisThread(QThread):
    finished = pyqtSignal(str); error = pyqtSignal(str)
    progress = pyqtSignal(int); progress_text = pyqtSignal(str)
    def __init__(self, prompt, text, parent=None):
        super().__init__(parent); self.prompt = prompt; self.text = text
    def run(self):
        try:
            self.progress.emit(25); self.progress_text.emit("Initializing LLM...")
            llm = Ollama(model="llama3")
            full_prompt = self.prompt.format(text=self.text)
            self.progress.emit(50); self.progress_text.emit("Processing request...")
            result = llm.invoke(full_prompt)
            self.progress.emit(100); self.finished.emit(result)
        except Exception as e:
            self.error.emit(f"LLM processing failed: {e}\n\nEnsure Ollama is running.")

class LlmAnalysisDialog(QDialog):
    def __init__(self, file_path, prompt_template, window_title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(window_title)
        screen_geometry = QApplication.desktop().availableGeometry()
        # --- UI SCALING CHANGE ---
        self.resize(int(screen_geometry.width() * 0.5), int(screen_geometry.height() * 0.7))
        self.setStyleSheet("background-color: #242424; color: #FFFFFF; font-family: Arial;")
        try:
            with open(file_path, 'r', encoding='utf-8') as f: text = f.read().encode("ascii", "ignore").decode()
        except FileNotFoundError:
            QMessageBox.critical(self, "File Error", f"File not found: {file_path}"); return
        self.initUI(); self.center()
        self.progress_dialog = ProgressBar(self); self.progress_dialog.show()
        self.worker = LlmAnalysisThread(prompt_template, text, self)
        self.worker.progress.connect(self.progress_dialog.setValue)
        self.worker.progress_text.connect(self.progress_dialog.setText)
        self.worker.finished.connect(self.display_result)
        self.worker.error.connect(self.display_error)
        self.worker.start()
    def initUI(self):
        layout = QVBoxLayout(self)
        self.textEdit = QTextEdit()
        # --- UI SCALING CHANGE ---
        self.textEdit.setFont(QFont("Arial", 12))
        self.textEdit.setReadOnly(True)
        layout.addWidget(self.textEdit)
        self.setLayout(layout)
    def display_result(self, summary_text):
        self.progress_dialog.close()
        warning = "ATTENTION: LLM-generated content may be inaccurate. Verify critical information.\n\nRESULT:\n"
        self.textEdit.setPlainText(warning + summary_text)
        self.show()
    def display_error(self, error_msg):
        self.progress_dialog.close(); QMessageBox.critical(self, "Processing Error", error_msg); self.close()
    def center(self):
        qr = self.frameGeometry(); cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp); self.move(qr.topLeft())

class SentimentAnalysisThread(QThread):
    finished = pyqtSignal(tuple); error = pyqtSignal(str)
    progress = pyqtSignal(int); progress_text = pyqtSignal(str)
    def __init__(self, filepath, parent=None):
        super().__init__(parent); self.filepath = filepath
    def run(self):
        try:
            self.progress.emit(10); self.progress_text.emit("Loading sentiment model...")
            model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
            tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
            self.progress.emit(50); self.progress_text.emit("Analyzing subtitles...")
            with open(self.filepath, "r", encoding='utf-8') as file: subtitles = list(srt.parse(file.read()))
            if not subtitles: self.error.emit("SRT file is empty or could not be parsed."); return
            sentiment = self.analyze_sentiment([sub.content for sub in subtitles], tokenizer, model)
            self.progress.emit(100); self.finished.emit(sentiment)
        except Exception as e: self.error.emit(f"Sentiment analysis failed: {e}")
    def analyze_sentiment(self, texts, tokenizer, model):
        try: nltk.data.find('tokenizers/punkt')
        except nltk.downloader.DownloadError: nltk.download('punkt')
        sentences = nltk.sent_tokenize(" ".join(texts))
        all_scores = []
        for i, sentence in enumerate(sentences):
            encoded = tokenizer(sentence, return_tensors='pt', truncation=True, max_length=512)
            scores = model(**encoded).logits[0].softmax(dim=0).detach().numpy()
            all_scores.append(scores)
            self.progress.emit(50 + int(50 * (i + 1) / len(sentences)))
        return tuple(np.mean(all_scores, axis=0)) if all_scores else (0.0, 1.0, 0.0)

class SentimentAnalysisWindow(QDialog):
    def __init__(self, filepath, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Sentiment Analysis')
        screen_geometry = QApplication.desktop().availableGeometry()
        # --- UI SCALING CHANGE ---
        self.resize(int(screen_geometry.width() * 0.6), int(screen_geometry.height() * 0.6))
        self.setStyleSheet("background-color: #242424; font-family: Arial;"); self.center()
        layout = QVBoxLayout(self); self.canvas = FigureCanvas(plt.Figure(facecolor='#242424'))
        layout.addWidget(self.canvas); self.setLayout(layout)
        self.progress_dialog = ProgressBar(self); self.progress_dialog.show()
        self.worker = SentimentAnalysisThread(filepath, self)
        self.worker.progress.connect(self.progress_dialog.setValue)
        self.worker.progress_text.connect(self.progress_dialog.setText)
        self.worker.finished.connect(self.plot_sentiment)
        self.worker.error.connect(self.display_error)
        self.worker.start()
    def plot_sentiment(self, result_tuple):
        self.progress_dialog.close()
        neg, neu, pos = result_tuple
        ax = self.canvas.figure.add_subplot(111); ax.set_facecolor('#DDDDDD')
        labels, probs, colors = ['Negative', 'Neutral', 'Positive'], [neg, neu, pos], ['#FF6347', '#6495ED', '#3CB371']
        bars = ax.bar(labels, probs, color=colors)
        # --- UI SCALING CHANGE ---
        ax.set_title('Overall Communication Sentiment', color='white', fontsize=18)
        ax.set_ylabel('Probability', color='white', fontsize=14)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', colors='white', labelsize=12)
        ax.tick_params(axis='y', colors='white', labelsize=12)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.2%}', va='bottom', ha='center', color='black', fontsize=11)
        self.canvas.figure.tight_layout(); self.canvas.draw(); self.show()
    def display_error(self, error_msg):
        self.progress_dialog.close(); QMessageBox.critical(self, "Processing Error", error_msg); self.close()
    def center(self):
        qr = self.frameGeometry(); cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp); self.move(qr.topLeft())