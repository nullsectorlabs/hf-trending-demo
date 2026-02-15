# HuggingFace Trending Model Demo

A Python script that fetches and analyzes today's top trending model from HuggingFace Hub, displaying key metadata, architecture details, and estimated parameter counts.

## Features

- Fetches the top trending model by daily downloads
- Displays model metadata (author, tags, pipeline type)
- Downloads and parses model configuration
- Estimates model parameter count from config
- Beautiful terminal output with emojis

## Quick Start

```bash
# Clone the repository
git clone https://github.com/your-username/hf-trending-demo.git
cd hf-trending-demo

# Install dependencies
pip install -r requirements.txt

# Run the demo
python hf_demo.py
```

## Requirements

- Python 3.8+
- `huggingface_hub` library

Install all requirements:

```bash
pip install -r requirements.txt
```

## Usage

Simply run the script:

```bash
python hf_demo.py
```

The script will:
1. Connect to HuggingFace Hub API
2. Find today's top trending model (by downloads)
3. Display model metadata and configuration
4. Analyze and estimate model parameters

## Results

Sample output:

```
============================================================
🤗 HuggingFace Hub - Top Trending Model Demo
============================================================

📊 Finding today's top trending model...

🏆 Top Trending Model: sentence-transformers/all-MiniLM-L6-v2
   Downloads today: 159,084,214
   Last modified: 2025-03-06T13:37:44Z

📦 Additional Info:
   Author: sentence-transformers
   Pipeline: sentence-similarity

⚙️ Downloading model config (config.json)...

📄 Model Config:
----------------------------------------
   architectures: ['BertModel']
   model_type: bert
   hidden_size: 384
   num_hidden_layers: 6
   num_attention_heads: 12
   intermediate_size: 1536
   vocab_size: 30522

🧠 Model Analysis:
----------------------------------------
   Architecture: BertModel
   Estimated Parameters: ~22.35M

============================================================
✅ Demo complete!
============================================================
```

## Project Structure

```
hf-trending-demo/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── hf_demo.py
```

## License

MIT License - see LICENSE file for details.

## Author

Built with 🤗 by HuggingFace and the open-source community.
