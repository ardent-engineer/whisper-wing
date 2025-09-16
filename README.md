# WhisperWing: A Desktop Tool for Transcription and Analysis of Radio Communications

## Abstract

WhisperWing is a desktop application designed to address the challenge of analyzing unstructured audio data, particularly from radio communications. The system provides a streamlined workflow for high-fidelity speech-to-text conversion and subsequent textual analysis. It leverages local AI models to ensure data privacy and operational effectiveness in offline environments, transforming raw audio into structured, analyzable data formats.

![alt text](<illustrations/main.png>)

## Core Workflow and Analysis

The application provides an end-to-end workflow for processing audio communications. It ingests standard audio and video files, either individually or in batches from a directory, performs local speech-to-text conversion, and exports the results as structured text (`.txt`), subtitle (`.srt`), and timestamp files. Subsequent analysis is supported through integrated modules for AI-driven summarization, sentiment visualization, and statistical analysis of word usage.

## Technical Implementation

The system is implemented in Python with a graphical user interface built on PyQt5. Speech recognition is handled by OpenAI's Whisper models (`medium` and `large`). Advanced NLP tasks, such as summarization, are performed by a local instance of the **Llama 3 8B model**, served via Ollama. Sentiment analysis utilizes a fine-tuned RoBERTa model from the Hugging Face Transformers library, and data visualization is rendered using Matplotlib. Heavy computational tasks are offloaded to background threads to maintain UI responsiveness.

## Installation

A local environment requires **Python 3.9+**, **Git**, and **FFmpeg**.

1.  **Clone the repository and create a virtual environment:**
    ```bash
    git clone https://github.com/your-username/WhisperWing.git
    cd WhisperWing
    python -m venv venv && source venv/bin/activate
    ```
    *(On Windows, use `venv\Scripts\activate`)*

2.  **Install Python dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: For optimal performance on systems with an NVIDIA GPU, install a CUDA-enabled version of PyTorch by following the instructions on the [official PyTorch website](https://pytorch.org/get-started/locally/).*

3.  **Set up the local LLM:**
    Install [Ollama](https://ollama.com/), then pull the required model from your terminal:
    ```bash
    ollama pull llama3:8b
    ```
    The Ollama server application must be running in the background to use the summarization feature.

## Usage

1.  Launch the application: `python WhisperWing_main.py`
2.  Specify input/output paths in the "I/O Selection" tab.
3.  Select a model and initiate transcription from the "Start Transcription" tab.

    **💡 Note on Model Selection:** While the `large` model is powerful, the **`medium` model is highly recommended for noisy audio sources**, such as aircraft black box recordings or radio chatter. It often provides superior accuracy and is less prone to hallucination when dealing with background noise, offering the best overall performance for this type of content.

4.  Use the "Analysis" tab to process the generated output files from the `results` folder.

## License

This project is distributed under the MIT License.