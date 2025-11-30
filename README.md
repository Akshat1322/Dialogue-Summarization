# Dialogue Summarization App (T5-SAMSum)

This project is designed for Abstractive Text Summarization. It demonstrates the fine-tuning and deployment of a Hugging Face T5 Transformer model to generate concise summaries from chat and dialogue data (the SAMSum dataset).

The core application is built using Streamlit, allowing users to paste a conversation and instantly receive a concise summary of the key points.

# Key Features

Abstractive Summarization: The model generates novel sentences and phrases, not just extracting existing ones.

Transformer Architecture: The core is the powerful T5 (Text-to-Text Transfer Transformer) model.

Efficient Inference: The app uses Beam Search decoding and utilizes GPU acceleration (if available) for fast summary generation.

Web Interface: Provides a simple, interactive deployment via Streamlit.

# Technology Stack

Model: Fine-tuned t5-small from Hugging Face Transformers.

Task: Sequence-to-Sequence (Dialogue to Summary).

Framework: PyTorch.

Web App: Streamlit.

Evaluation: ROUGE Metric.