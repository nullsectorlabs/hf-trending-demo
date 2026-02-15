#!/usr/bin/env python3
"""
HuggingFace Hub Demo - Find trending models and inspect their metadata.
"""

import json
from huggingface_hub import HfApi, hf_hub_download


def get_top_trending_model():
    """Fetch today's top trending model from HuggingFace."""
    api = HfApi()
    
    # Get trending models (sorted by downloads today)
    models = list(api.list_models(
        sort="downloads",
        limit=1,
        full=True
    ))
    
    if not models:
        raise Exception("No trending models found")
    
    return models[0]


def get_model_config(model_id):
    """Download model config (JSON) without downloading weights."""
    try:
        config_path = hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            repo_type="model"
        )
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        return {"error": str(e)}


def estimate_parameters(config):
    """Estimate model parameters from config."""
    # Common architecture parameter estimation
    hidden_size = config.get("hidden_size", 0)
    num_layers = config.get("num_hidden_layers", 0)
    num_attention_heads = config.get("num_attention_heads", 0)
    intermediate_size = config.get("intermediate_size", 0)
    vocab_size = config.get("vocab_size", 0)
    
    # Try common fields
    if not hidden_size:
        hidden_size = config.get("n_embd", config.get("n_positions", 0))
    if not num_layers:
        num_layers = config.get("n_layer", 0)
    if not num_attention_heads:
        num_attention_heads = config.get("n_head", 0)
    if not vocab_size:
        vocab_size = config.get("vocab_size", config.get("n_vocab", 0))
    
    # Rough transformer parameter estimation
    # Attention: 4 * hidden_size^2
    # FFN: 2 * hidden_size * intermediate_size
    # Embedding: vocab_size * hidden_size
    if hidden_size and num_layers:
        attention_params = 4 * (hidden_size ** 2) * num_layers
        if intermediate_size:
            ffn_params = 2 * hidden_size * intermediate_size * num_layers
        else:
            ffn_params = 0
        embed_params = vocab_size * hidden_size if vocab_size else 0
        
        # LayerNorm params
        layernorm_params = 2 * hidden_size * num_layers * 2
        
        total = attention_params + ffn_params + embed_params + layernorm_params
        return total
    
    return None


def main():
    print("=" * 60)
    print("🤗 HuggingFace Hub - Top Trending Model Demo")
    print("=" * 60)
    
    # Step 1: Find today's top trending model
    print("\n📊 Finding today's top trending model...")
    model = get_top_trending_model()
    model_id = model.id
    
    print(f"\n🏆 Top Trending Model: {model_id}")
    print(f"   Downloads today: {model.downloads:,}")
    print(f"   Last modified: {model.last_modified}")
    
    # Step 2: Print model card metadata
    print("\n📋 Model Card Metadata:")
    print("-" * 40)
    metadata = model.card_data or {}
    if metadata:
        for key, value in metadata.items():
            print(f"   {key}: {value}")
    else:
        print("   (No card metadata available)")
    
    # Additional model info
    print("\n📦 Additional Info:")
    print(f"   Author: {model.author or 'N/A'}")
    print(f"   Tags: {', '.join(model.tags) if model.tags else 'None'}")
    print(f"   Pipeline: {model.pipeline_tag or 'Unknown'}")
    
    # Step 3: Download model config
    print("\n⚙️ Downloading model config (config.json)...")
    config = get_model_config(model_id)
    
    print("\n📄 Model Config:")
    print("-" * 40)
    # Print key config fields
    important_keys = [
        "architectures", "model_type", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "intermediate_size", "vocab_size",
        "max_position_embeddings", "attention_probs_dropout_prob",
        "hidden_dropout_prob", "torch_dtype"
    ]
    
    for key in important_keys:
        if key in config:
            print(f"   {key}: {config[key]}")
    
    # Step 4: Report parameter count and architecture
    print("\n🧠 Model Analysis:")
    print("-" * 40)
    
    # Architecture
    architectures = config.get("architectures", [])
    if architectures:
        print(f"   Architecture: {', '.join(architectures)}")
    else:
        model_type = config.get("model_type", "Unknown")
        print(f"   Model Type: {model_type}")
    
    # Parameter count
    param_count = estimate_parameters(config)
    if param_count:
        if param_count >= 1_000_000_000:
            params_str = f"{param_count / 1_000_000_000:.2f}B"
        elif param_count >= 1_000_000:
            params_str = f"{param_count / 1_000_000:.2f}M"
        else:
            params_str = f"{param_count:,}"
        print(f"   Estimated Parameters: ~{params_str}")
    else:
        print("   Parameter Count: Unable to estimate from config")
    
    print("\n" + "=" * 60)
    print("✅ Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
