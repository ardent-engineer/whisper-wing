import re
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import srt
import nltk

from PyQt5.QtWidgets import (QApplication, QDialog, QVBoxLayout, QPushButton, QInputDialog, 
                             QHBoxLayout, QMessageBox, QWidget)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

def download_nltk_resources():
    for res in ['punkt', 'stopwords']:
        try: nltk.data.find(f'tokenizers/{res}' if res=='punkt' else f'corpora/{res}')
        except LookupError: nltk.download(res)
download_nltk_resources()

STOP_WORDS = set(nltk.corpus.stopwords.words('english'))
plt.style.use('dark_background')

def word_preprocessor(content):
    tokens = nltk.word_tokenize(re.sub(r'[^\w\s]', ' ', content.lower()))
    return [w for w in tokens if w not in STOP_WORDS and len(w) > 1]

def parse_subtitles(file_path):
    try:
        with open(file_path, "r", encoding='utf-8') as f: return list(srt.parse(f.read()))
    except Exception as e: print(f"Error parsing SRT: {e}"); return []

def create_figure():
    fig, ax = plt.subplots(figsize=(12, 6)) # Larger figure size
    fig.patch.set_facecolor('#2D2D2D'); ax.set_facecolor('#3C3C3C')
    return fig, ax

# --- UI SCALING CHANGE: Increased font sizes in all plotting functions ---
def plot_top_words(subtitles, num_top_words=10):
    fig, ax = create_figure()
    word_freq = Counter(t for s in subtitles for t in word_preprocessor(s.content))
    top = dict(word_freq.most_common(num_top_words))
    ax.bar(top.keys(), top.values(), color='#007ACC')
    ax.set_title(f'Top {num_top_words} Word Frequencies', fontsize=18)
    ax.set_ylabel('Frequency', fontsize=14)
    ax.tick_params(axis='x', rotation=45, labelsize=12); ax.tick_params(axis='y', labelsize=12)
    plt.tight_layout(); return fig

def plot_quarterly_frequencies(subtitles, words_to_plot):
    fig, ax = create_figure()
    if not subtitles or not words_to_plot or subtitles[-1].end.total_seconds() == 0:
        ax.text(0.5, 0.5, "Not enough data to plot.", ha='center', va='center'); return fig
    q_dur = subtitles[-1].end.total_seconds() / 4
    quarters = [Counter() for _ in range(4)]
    for sub in subtitles: quarters[min(int(sub.start.total_seconds() / q_dur), 3)].update(word_preprocessor(sub.content))
    colors = plt.cm.viridis(np.linspace(0, 1, len(words_to_plot)))
    for word, color in zip(words_to_plot, colors): ax.plot(range(1, 5), [q.get(word, 0) for q in quarters], 'o-', label=word, color=color)
    ax.set_title('Word Frequencies per Quarter', fontsize=18)
    ax.set_xlabel('Quarter', fontsize=14); ax.set_ylabel('Frequency', fontsize=14)
    ax.tick_params(labelsize=12); ax.set_xticks(range(1, 5)); ax.legend(fontsize=12); plt.tight_layout(); return fig

def plot_words_vs_time(subtitles, words_to_plot):
    fig, ax = create_figure()
    if not subtitles or not words_to_plot:
        ax.text(0.5, 0.5, "Not enough data to plot.", ha='center', va='center'); return fig
    word_times = {w: [s.start.total_seconds() for s in subtitles if w in word_preprocessor(s.content)] for w in words_to_plot}
    colors = plt.cm.viridis(np.linspace(0, 1, len(words_to_plot)))
    for i, (word, color) in enumerate(zip(words_to_plot, colors)): ax.scatter(word_times[word], [i] * len(word_times[word]), label=word, alpha=0.8, color=color)
    ax.set_title('Word Occurrences Over Time', fontsize=18)
    ax.set_xlabel('Time (seconds)', fontsize=14)
    ax.set_yticks(range(len(words_to_plot))); ax.set_yticklabels(words_to_plot, fontsize=12)
    ax.tick_params(axis='x', labelsize=12); ax.grid(axis='x', linestyle='--', alpha=0.5); plt.tight_layout(); return fig

class BaseAnalysisWindow(QDialog):
    def __init__(self, filepath, title):
        super().__init__()
        self.setWindowTitle(title)
        screen_geometry = QApplication.desktop().availableGeometry()
        # --- UI SCALING CHANGE ---
        self.resize(int(screen_geometry.width() * 0.8), int(screen_geometry.height() * 0.85))
        self.setStyleSheet("background-color: #2D2D2D;")
        self.subtitles = parse_subtitles(filepath)
        if not self.subtitles: QMessageBox.warning(self, "Data Error", "Could not parse subtitles or file is empty."); self.close(); return
        self.main_layout = QVBoxLayout(self)
        self.plot_container = QWidget(); self.plot_layout = QVBoxLayout(self.plot_container)
        self.main_layout.addWidget(self.plot_container)
        control_layout = QHBoxLayout()
        for text, method in [("Analyze Specific Words", self.analyze_specific_words), ("Analyze Top Words", self.analyze_top_words)]:
            btn = QPushButton(text); btn.setStyleSheet("font-size: 11pt; padding: 10px;"); btn.clicked.connect(method); control_layout.addWidget(btn)
        self.main_layout.addLayout(control_layout)
    def get_words_from_user(self, title, label):
        text, ok = QInputDialog.getText(self, title, label); return [w.strip().lower() for w in text.split(',')] if ok and text else None
    def clear_plots(self):
        while self.plot_layout.count(): self.plot_layout.takeAt(0).widget().deleteLater()
    def analyze_specific_words(self): raise NotImplementedError
    def analyze_top_words(self): raise NotImplementedError

class StatisticalAnalysisWindow(BaseAnalysisWindow):
    def __init__(self, filepath):
        super().__init__(filepath, 'Statistical Word Analysis')
        if self.subtitles: self.analyze_top_words(num_words=10)
    def analyze_specific_words(self):
        words = self.get_words_from_user("Specific Words", "Enter words (comma-separated):")
        if words:
            self.clear_plots()
            word_freq = Counter(t for s in self.subtitles for t in word_preprocessor(s.content))
            specific_word_counts = {w: word_freq.get(w, 0) for w in words}
            self.plot_layout.addWidget(FigureCanvas(plot_top_words_custom(specific_word_counts, "Specific Word Frequencies")))
            self.plot_layout.addWidget(FigureCanvas(plot_quarterly_frequencies(self.subtitles, words)))
    def analyze_top_words(self, num_words=None):
        num = num_words or QInputDialog.getInt(self, "Top Words", "Enter number of top words:", 10, 1, 50)[0]
        if not num: return
        word_freq = Counter(t for s in self.subtitles for t in word_preprocessor(s.content))
        top_words = [w for w, _ in word_freq.most_common(num)]
        self.clear_plots()
        self.plot_layout.addWidget(FigureCanvas(plot_top_words(self.subtitles, num_top_words=num)))
        self.plot_layout.addWidget(FigureCanvas(plot_quarterly_frequencies(self.subtitles, top_words)))
def plot_top_words_custom(word_dict, title): # Helper for specific words
    fig, ax = create_figure(); ax.bar(word_dict.keys(), word_dict.values(), color='#007ACC')
    ax.set_title(title, fontsize=18); ax.set_ylabel('Frequency', fontsize=14)
    ax.tick_params(axis='x', rotation=45, labelsize=12); ax.tick_params(axis='y', labelsize=12)
    plt.tight_layout(); return fig

class TimestampsAnalysisWindow(BaseAnalysisWindow):
    def __init__(self, filepath):
        super().__init__(filepath, 'Timestamp & Word Occurrence Analysis')
        if self.subtitles: self.analyze_top_words(num_words=10)
    def analyze_specific_words(self):
        words = self.get_words_from_user("Specific Words", "Enter words (comma-separated):")
        if words: self.clear_plots(); self.plot_layout.addWidget(FigureCanvas(plot_words_vs_time(self.subtitles, words)))
    def analyze_top_words(self, num_words=None):
        num = num_words or QInputDialog.getInt(self, "Top Words", "Enter number of top words:", 10, 1, 50)[0]
        if not num: return
        word_freq = Counter(t for s in self.subtitles for t in word_preprocessor(s.content))
        top_words = [w for w, _ in word_freq.most_common(num)]
        self.clear_plots(); self.plot_layout.addWidget(FigureCanvas(plot_words_vs_time(self.subtitles, top_words)))