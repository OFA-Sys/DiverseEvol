"""Shared pytest fixtures for the diverse_evol project."""

import os
import tempfile
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from typing import Dict, Any, List


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config():
    """Provide a sample configuration for testing."""
    return {
        "model": {
            "name": "test_model",
            "max_length": 512,
            "temperature": 0.7
        },
        "training": {
            "batch_size": 8,
            "learning_rate": 1e-4,
            "num_epochs": 3
        },
        "data": {
            "train_path": "data/train.json",
            "eval_path": "data/eval.json"
        }
    }


@pytest.fixture
def config_file(temp_dir, sample_config):
    """Create a temporary config file."""
    config_path = temp_dir / "test_config.yml"
    import yaml
    with open(config_path, 'w') as f:
        yaml.dump(sample_config, f)
    return config_path


@pytest.fixture
def sample_alpaca_data():
    """Provide sample Alpaca-style training data."""
    return [
        {
            "instruction": "Write a short story about a robot.",
            "input": "",
            "output": "Once upon a time, there was a helpful robot named AI-1."
        },
        {
            "instruction": "Explain what is {topic}",
            "input": "machine learning",
            "output": "Machine learning is a subset of artificial intelligence..."
        },
        {
            "instruction": "Translate the following text to French",
            "input": "Hello, how are you?",
            "output": "Bonjour, comment allez-vous?"
        }
    ]


@pytest.fixture
def sample_test_data():
    """Provide sample test data in JSONL format."""
    return [
        {"question": "What is AI?", "expected": "AI stands for Artificial Intelligence..."},
        {"question": "How does ML work?", "expected": "Machine learning works by..."},
        {"question": "What is deep learning?", "expected": "Deep learning is a subset of ML..."}
    ]


@pytest.fixture
def mock_model():
    """Mock model for testing without actual model loading."""
    mock = MagicMock()
    mock.generate.return_value = ["Generated response for testing"]
    mock.config.return_value = {"model_type": "test"}
    return mock


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    mock = MagicMock()
    mock.encode.return_value = [1, 2, 3, 4, 5]
    mock.decode.return_value = "decoded text"
    mock.vocab_size = 50000
    return mock


@pytest.fixture
def mock_wandb():
    """Mock wandb for testing without actual logging."""
    with patch('wandb.init') as mock_init, \
         patch('wandb.log') as mock_log, \
         patch('wandb.finish') as mock_finish:
        yield {
            'init': mock_init,
            'log': mock_log,
            'finish': mock_finish
        }


@pytest.fixture
def mock_openai():
    """Mock OpenAI API calls."""
    with patch('openai.ChatCompletion.create') as mock_create:
        mock_create.return_value = {
            'choices': [{
                'message': {
                    'content': 'Mocked OpenAI response'
                }
            }]
        }
        yield mock_create


@pytest.fixture
def sample_evol_data():
    """Provide sample evolutionary data for testing."""
    return {
        "iteration": 1,
        "samples": [
            {
                "id": 1,
                "instruction": "Original instruction",
                "evolved_instruction": "Evolved instruction with more complexity",
                "score": 0.85
            },
            {
                "id": 2,
                "instruction": "Another instruction",
                "evolved_instruction": "Another evolved instruction",
                "score": 0.92
            }
        ],
        "metrics": {
            "diversity": 0.75,
            "complexity": 0.68,
            "quality": 0.88
        }
    }


@pytest.fixture
def mock_gpu_available():
    """Mock GPU availability for testing."""
    with patch('torch.cuda.is_available', return_value=True), \
         patch('torch.cuda.device_count', return_value=1):
        yield


@pytest.fixture
def mock_no_gpu():
    """Mock no GPU availability for testing."""
    with patch('torch.cuda.is_available', return_value=False), \
         patch('torch.cuda.device_count', return_value=0):
        yield


@pytest.fixture
def sample_metrics():
    """Provide sample training metrics."""
    return {
        "loss": [2.5, 2.1, 1.8, 1.5],
        "accuracy": [0.45, 0.62, 0.71, 0.78],
        "perplexity": [12.2, 8.7, 6.1, 4.5],
        "bleu_score": [0.15, 0.23, 0.31, 0.38]
    }


@pytest.fixture
def environment_variables():
    """Set up environment variables for testing."""
    test_env = {
        'CUDA_VISIBLE_DEVICES': '0',
        'PYTHONPATH': '/workspace',
        'TEST_MODE': 'true'
    }
    
    original_env = {}
    for key, value in test_env.items():
        original_env[key] = os.environ.get(key)
        os.environ[key] = value
    
    yield test_env
    
    # Restore original environment
    for key, value in original_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds for reproducible testing."""
    import random
    random.seed(42)
    
    try:
        import numpy as np
        np.random.seed(42)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass


@pytest.fixture
def capture_logs(caplog):
    """Capture logs for testing."""
    import logging
    caplog.set_level(logging.INFO)
    yield caplog


# Test markers for different test categories
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow running tests"
    )