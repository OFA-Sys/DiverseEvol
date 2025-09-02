"""Validation tests to ensure the testing infrastructure is working correctly."""

import pytest
import sys
import os
from pathlib import Path


class TestSetupValidation:
    """Test class to validate the testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_python_version(self):
        """Test that we're running Python 3.10+."""
        assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version_info}"
    
    @pytest.mark.unit
    def test_project_structure(self):
        """Test that the project structure is correct."""
        project_root = Path.cwd()
        
        # Check essential directories and files exist
        assert (project_root / "evol_schedules").exists()
        assert (project_root / "evol_schedules" / "__init__.py").exists()
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "__init__.py").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        assert (project_root / "pyproject.toml").exists()
    
    @pytest.mark.unit
    def test_pytest_markers(self):
        """Test that custom pytest markers are working."""
        # This test itself uses the @pytest.mark.unit marker
        # If pytest is configured correctly, this should work
        assert True
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, sample_config):
        """Test that custom fixtures are available and working."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_config fixture
        assert isinstance(sample_config, dict)
        assert "model" in sample_config
        assert "training" in sample_config
    
    @pytest.mark.unit
    def test_evol_schedules_importable(self):
        """Test that the evol_schedules package can be imported."""
        try:
            import evol_schedules
            assert evol_schedules is not None
        except ImportError as e:
            pytest.fail(f"Could not import evol_schedules: {e}")
    
    @pytest.mark.unit 
    def test_individual_modules_importable(self):
        """Test that individual modules in evol_schedules can be imported."""
        modules_to_test = [
            "evol_schedules.entropy_sampling",
            "evol_schedules.kcenter_sampling", 
            "evol_schedules.least_confidence",
            "evol_schedules.margin_sampling",
            "evol_schedules.random_sampling",
            "evol_schedules.vendi_sampling"
        ]
        
        for module_name in modules_to_test:
            try:
                __import__(module_name)
            except ImportError as e:
                pytest.fail(f"Could not import {module_name}: {e}")
    
    @pytest.mark.integration
    def test_main_modules_importable(self):
        """Test that main project modules can be imported."""
        main_modules = ["train", "eval", "utils", "consts"]
        
        # Add project root to Python path if not already there
        project_root = str(Path.cwd())
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        
        for module_name in main_modules:
            try:
                __import__(module_name)
            except ImportError as e:
                pytest.fail(f"Could not import {module_name}: {e}")
    
    @pytest.mark.unit
    def test_core_dependencies_available(self):
        """Test that core dependencies are available."""
        critical_deps = [
            "numpy",
            "torch", 
            "transformers",
            "datasets",
            "yaml",
            "json"
        ]
        
        for dep in critical_deps:
            try:
                __import__(dep)
            except ImportError as e:
                pytest.fail(f"Critical dependency {dep} not available: {e}")
    
    @pytest.mark.slow
    def test_torch_functionality(self):
        """Test basic torch functionality (marked as slow)."""
        try:
            import torch
            
            # Test basic tensor operations
            x = torch.tensor([1, 2, 3])
            y = torch.tensor([4, 5, 6])
            result = x + y
            
            assert result.tolist() == [5, 7, 9]
            
            # Test CUDA availability (don't fail if not available)
            cuda_available = torch.cuda.is_available()
            print(f"CUDA available: {cuda_available}")
            
        except Exception as e:
            pytest.fail(f"Torch functionality test failed: {e}")
    
    @pytest.mark.unit
    def test_config_loading_capability(self, temp_dir, sample_config):
        """Test that YAML config loading works."""
        try:
            import yaml
            
            # Create a test config file
            config_file = temp_dir / "test.yml"
            with open(config_file, 'w') as f:
                yaml.dump(sample_config, f)
            
            # Load it back
            with open(config_file, 'r') as f:
                loaded_config = yaml.safe_load(f)
            
            assert loaded_config == sample_config
            
        except Exception as e:
            pytest.fail(f"Config loading test failed: {e}")
    
    @pytest.mark.unit
    def test_environment_variables_fixture(self, environment_variables):
        """Test that environment variables fixture works."""
        assert environment_variables["TEST_MODE"] == "true"
        assert os.environ.get("TEST_MODE") == "true"


def test_simple_assertion():
    """Simple test to verify basic pytest functionality."""
    assert True


def test_basic_math():
    """Test basic mathematical operations."""
    assert 2 + 2 == 4
    assert 10 / 2 == 5.0
    assert 3 * 3 == 9